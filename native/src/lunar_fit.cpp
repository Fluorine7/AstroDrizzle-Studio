#include <optional>
#include "lunar_registration.hpp"
#include "math.hpp"

namespace astro::lunar {
namespace {

cv::Mat halfSize(const cv::Mat &plane) {
    cv::Mat result(plane.rows / 2, plane.cols / 2, CV_32F);
    for (int y = 0; y < result.rows; ++y) {
        const float *a = plane.ptr<float>(2 * y);
        const float *b = plane.ptr<float>(2 * y + 1);
        float *out = result.ptr<float>(y);
        for (int x = 0; x < result.cols; ++x)
            out[x] = .25f * (a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1]);
    }
    return result;
}

struct Template {
    int pad, width;
    cv::Mat signal, inverse, weights;
    double weightSum = 0, signalMean = 0, power = 0;

    Template(const cv::Mat &reference, int margin)
        : pad(margin), width(reference.cols - 2 * pad),
          signal(reference(cv::Rect(pad, pad, width, width)).clone()), inverse(3, width * width, CV_32F),
          weights(width, width, CV_32F) {
        std::vector<double> window(width);
        for (int i = 0; i < width; ++i)
            window[i] = hann(i, width);
        cv::Mat jac(3, width * width, CV_32F), weighted(3, width * width, CV_32F);
        for (int y = 0; y < width; ++y) {
            const int ry = pad + y;
            const float *r = reference.ptr<float>(ry);
            const float *up = reference.ptr<float>(ry - 1);
            const float *down = reference.ptr<float>(ry + 1);
            for (int x = 0; x < width; ++x) {
                const int col = pad + x, i = y * width + x;
                const float w = float(window[y] * window[x]);
                weights.at<float>(y, x) = w;
                jac.at<float>(0, i) = -.5f * (r[col + 1] - r[col - 1]);
                jac.at<float>(1, i) = -.5f * (down[col] - up[col]);
                jac.at<float>(2, i) = 1.f;
                for (int j = 0; j < 3; ++j)
                    weighted.at<float>(j, i) = w * jac.at<float>(j, i);
                weightSum += w;
                signalMean += w * r[col];
            }
        }
        signalMean /= std::max(weightSum, 1e-9);
        for (int i = 0; i < width * width; ++i) {
            double d = signal.ptr<float>()[i] - signalMean;
            power += weights.ptr<float>()[i] * d * d;
        }

        cv::Mat h, h64, hInv;
        cv::gemm(weighted, jac, 1, cv::noArray(), 0, h, cv::GEMM_2_T);
        h.convertTo(h64, CV_64F);
        for (int i = 0; i < 3; ++i)
            h64.at<double>(i, i) += 1e-6;
        // Only the 3x3 normal matrix needs to be inverted. Apply it directly to
        // the three weight rows without two image-sized double work buffers.
        if (!cv::invert(h64, hInv, cv::DECOMP_LU))
            throw std::runtime_error("月面局部配准的法方程不可解");
        const auto *a = weighted.ptr<float>(0), *b = weighted.ptr<float>(1), *c = weighted.ptr<float>(2);
        for (int j = 0; j < 3; ++j) {
            const auto *v = hInv.ptr<double>(j);
            auto *out = inverse.ptr<float>(j);
            for (int i = 0; i < width * width; ++i)
                out[i] = float(v[0] * a[i] + v[1] * b[i] + v[2] * c[i]);
        }
    }
};

struct Observation {
    int index;
    cv::Point2f seed;
    cv::Mat patch, coarse;
    cv::Vec3f correction{};
};

void warp(const cv::Mat &patch, cv::Mat &destination, int pad, cv::Point2f position,
          const cv::Mat &signal = {}, float bias = 0) {
    // Clamping alone propagates NaN into the integer address calculation.
    if (!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(bias))
        throw std::runtime_error("月面局部配准遇到无效的位移或亮度");
    const double x = std::clamp(double(position.x), -pad + .001, pad - 1.001);
    const double y = std::clamp(double(position.y), -pad + .001, pad - 1.001);
    const int ix = int(std::floor(x)), iy = int(std::floor(y));
    const float wx = float(x - ix), wy = float(y - iy);
    const float tl = (1.f - wy) * (1.f - wx), tr = (1.f - wy) * wx;
    const float bl = wy * (1.f - wx), br = wy * wx;
    for (int row = 0; row < destination.rows; ++row) {
        const float *a = patch.ptr<float>(row + pad + iy) + pad + ix;
        const float *b = patch.ptr<float>(row + pad + iy + 1) + pad + ix;
        float *out = destination.ptr<float>(row);
        const float *ref = signal.empty() ? nullptr : signal.ptr<float>(row);
        for (int col = 0; col < destination.cols; ++col) {
            const float sample = tl * a[col] + tr * a[col + 1] + bl * b[col] + br * b[col + 1];
            out[col] = ref ? (sample - ref[col]) - bias : sample;
        }
    }
}

void refine(const Template &model, std::vector<Observation> &batch, bool coarse) {
    const float stepLimit = coarse ? .8f : .9f;
    const float shiftLimit = coarse ? 2.f : 4.f;
    const float seedScale = coarse ? .5f : 1.f;
    // Consume one residual while it is still in cache. Only three dot
    // products are needed per observation, independently of the batch size.
    cv::Mat residual(model.width, model.width, CV_32F);
    const auto flat = residual.reshape(1, 1);
    const auto dx = model.inverse.row(0), dy = model.inverse.row(1), bias = model.inverse.row(2);
    for (int pass = 0; pass < (coarse ? 3 : 4); ++pass) {
        float maxStep = 0;
        for (auto &obs : batch) {
            auto &p = obs.correction;
            warp(coarse ? obs.coarse : obs.patch, residual, model.pad,
                 obs.seed * seedScale + cv::Point2f(p[0], p[1]), model.signal, p[2]);
            const cv::Vec3f update(float(flat.dot(dx)), float(flat.dot(dy)), float(flat.dot(bias)));
            for (int axis = 0; axis < 2; ++axis) {
                float step = std::clamp(update[axis], -stepLimit, stepLimit);
                p[axis] = std::clamp(p[axis] + step, -shiftLimit, shiftLimit);
                maxStep = std::max(maxStep, std::abs(step));
            }
            p[2] += update[2];
        }
        if (maxStep < (coarse ? .005f : .002f))
            break;
    }
}

bool accept(const Template &model, const Observation &observation, cv::Mat &warped) {
    auto p = observation.correction;
    warp(observation.patch, warped, model.pad, observation.seed + cv::Point2f(p[0], p[1]));
    const int count = model.width * model.width;
    const float *weights = model.weights.ptr<float>();
    const float *values = warped.ptr<float>();
    double mean = 0;
    for (int i = 0; i < count; ++i)
        mean += weights[i] * values[i];
    mean /= std::max(model.weightSum, 1e-9);
    double covariance = 0, power = 0;
    for (int i = 0; i < count; ++i) {
        double diff = values[i] - mean;
        double w = diff * weights[i];
        power += w * diff;
        covariance += w * (model.signal.ptr<float>()[i] - model.signalMean);
    }
    return covariance >= .5 * std::sqrt(std::max(power, 1e-12) * std::max(model.power, 1e-12));
}
} // namespace

void fitLocal(AP &ap, const Sequence &sequence, const cv::Mat &reference, const std::string &pattern,
              int side, const std::vector<int> &included, const std::vector<Point> &drift,
              const std::vector<double> &alphas, const std::vector<Point> &rotation) {
    auto &accepted = ap.fittedFrames;
    accepted.clear();
    ap.rejectedShift = ap.rejectedCorrelation = 0;
    const int half = side / 2;
    const Point offset = ap.center - Point(reference.cols * .5, reference.rows * .5);
    auto position = [&](int k) {
        return ap.center + drift[k] + (rotation.empty() ? Point{} : displacement(rotation[k], offset));
    };
    std::vector<int> visible;
    for (int k : included) {
        Point center = position(k);
        if (center.x >= half + 4 && center.y >= half + 4 && center.x <= reference.cols - half - 4 &&
            center.y <= reference.rows - half - 4)
            visible.push_back(k);
    }
    if (visible.size() < 2)
        return;
    cv::Rect rect(int(ap.center.x) - half, int(ap.center.y) - half, side, side);
    auto ref = reference(rect);
    Template fine(ref, std::min(7, (side - 4) / 2));
    const int coarsePad = half >= 16 ? 4 : 3;
    std::optional<Template> coarse;
    if (half - 2 * coarsePad >= 6)
        coarse.emplace(halfSize(ref), coarsePad);
    const int count = int(visible.size());
    const int chunk = count > 128 ? 64 : count;
    Point sum;
    for (int first = 0; first < count; first += chunk) {
        std::vector<Observation> batch;
        batch.reserve(std::min(chunk, count - first));
        for (int j = first; j < std::min(first + chunk, count); ++j) {
            int k = visible[j];
            Point start = position(k) - Point(half, half);
            rect.x = std::clamp(int(std::nearbyint(start.x)) / 2 * 2, 0, reference.cols - side);
            rect.y = std::clamp(int(std::nearbyint(start.y)) / 2 * 2, 0, reference.rows - side);
            Observation obs{k, cv::Point2f(float(start.x - rect.x), float(start.y - rect.y)), {}, {}, {}};
            cv::Mat rawGreen = green(sequence.frames[k].raw(rect), pattern);
            rawGreen.convertTo(obs.patch, CV_32F, float(1. / std::max(alphas[k], .001)));
            if (coarse)
                obs.coarse = halfSize(obs.patch);
            batch.push_back(std::move(obs));
        }
        if (coarse) {
            refine(*coarse, batch, true);
            for (auto &obs : batch) {
                obs.correction[0] *= 2.f;
                obs.correction[1] *= 2.f;
            }
        }
        refine(fine, batch, false);
        cv::Mat warped(fine.width, fine.width, CV_32F);
        for (auto &obs : batch) {
            Point p(obs.correction[0], obs.correction[1]);
            if (std::hypot(p.x, p.y) > 3.9) {
                ++ap.rejectedShift;
                continue;
            }
            if (!accept(fine, obs, warped)) {
                ++ap.rejectedCorrelation;
                continue;
            }
            ap.shifts[obs.index] = p;
            sum += p;
            accepted.push_back(obs.index);
        }
    }
    if (!accepted.empty()) {
        Point mean = sum / double(accepted.size());
        for (int k : accepted)
            ap.shifts[k] -= mean;
    }
}
} // namespace astro::lunar
