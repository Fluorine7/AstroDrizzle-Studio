#include "math.hpp"
#include <optional>

namespace astro {
namespace {
std::optional<Point> patchShift(const cv::Mat &reference, const cv::Mat &moving, Point shift) {
    constexpr int margin = 7;
    cv::Rect inner(margin, margin, reference.cols - 2 * margin, reference.rows - 2 * margin);
    cv::Mat ref = reference(inner);
    cv::Scalar mean, sigma;
    cv::meanStdDev(ref, mean, sigma);
    if (sigma[0] <= 1e-12)
        return {};
    cv::Mat target = (ref - mean[0]) / sigma[0];
    cv::Mat sampled(ref.size(), CV_64F), gx(ref.size(), CV_64F), gy(ref.size(), CV_64F);
    for (int iteration = 0; iteration < 16; ++iteration) {
        if (std::max(std::abs(shift.x), std::abs(shift.y)) > margin - 2)
            return {};
        const int ix = int(std::floor(shift.x)), iy = int(std::floor(shift.y));
        const double fx = shift.x - ix, fy = shift.y - iy;
        for (int y = 0; y < ref.rows; y++) {
            const double *a = moving.ptr<double>(margin + iy + y) + margin + ix;
            const double *c = moving.ptr<double>(margin + iy + y + 1) + margin + ix;
            double *s = sampled.ptr<double>(y), *dx = gx.ptr<double>(y), *dy = gy.ptr<double>(y);
            for (int x = 0; x < ref.cols; x++) {
                s[x] =
                    (1 - fy) * ((1 - fx) * a[x] + fx * a[x + 1]) + fy * ((1 - fx) * c[x] + fx * c[x + 1]);
                dx[x] = (1 - fy) * (a[x + 1] - a[x]) + fy * (c[x + 1] - c[x]);
                dy[x] = (1 - fx) * (c[x] - a[x]) + fx * (c[x + 1] - a[x + 1]);
            }
        }
        cv::meanStdDev(sampled, mean, sigma);
        if (sigma[0] <= 1e-12)
            return {};
        sampled = (sampled - mean[0]) / sigma[0];
        double count = double(sampled.total());
        gx = (gx - cv::mean(gx)[0] - sampled * (sampled.dot(gx) / count)) / sigma[0];
        gy = (gy - cv::mean(gy)[0] - sampled * (sampled.dot(gy) / count)) / sigma[0];
        double xx = gx.dot(gx) / count, xy = gx.dot(gy) / count, yy = gy.dot(gy) / count;
        double det = xx * yy - xy * xy;
        if (det <= 1e-8)
            return {};
        cv::Mat residual = target - sampled;
        double bx = gx.dot(residual) / count, by = gy.dot(residual) / count;
        Point step((yy * bx - xy * by) / det, (xx * by - xy * bx) / det);
        if (cv::norm(step) < .004) {
            if (target.dot(sampled) / count >= .94)
                return shift;
            return {};
        }
        shift += Point(std::clamp(step.x, -1.5, 1.5), std::clamp(step.y, -1.5, 1.5));
    }
    return {};
}

cv::Mat filteredSite(const cv::Mat &raw, cv::Point tile, cv::Point site, int side, int pad,
                     const cv::Mat &band) {
    cv::Mat cell(side, side, CV_64F), padded, spectrum;
    for (int y = 0; y < side; y++) {
        const float *src = raw.ptr<float>(2 * (tile.y + y) + site.y) + 2 * tile.x + site.x;
        auto *row = cell.ptr<double>(y);
        for (int x = 0; x < side; x++)
            row[x] = src[2 * x];
    }
    cv::copyMakeBorder(cell, padded, pad, pad, pad, pad, cv::BORDER_REFLECT_101);
    cv::dft(padded, spectrum, cv::DFT_COMPLEX_OUTPUT);
    for (int y = 0; y < band.rows; y++) {
        auto *row = spectrum.ptr<cv::Vec2d>(y);
        const auto *factor = band.ptr<double>(y);
        for (int x = 0; x < band.cols; x++)
            row[x] *= factor[x];
    }
    cv::dft(spectrum, padded, cv::DFT_INVERSE | cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);
    return padded(cv::Rect(pad, pad, side, side));
}

struct Vote {
    Point position, shift;
};
Point medianPoint(const std::vector<Vote> &votes, Point Vote::*member) {
    std::vector<double> x, y;
    for (const auto &vote : votes) {
        x.push_back((vote.*member).x);
        y.push_back((vote.*member).y);
    }
    return {percentile(x, .5), percentile(y, .5)};
}
std::pair<Point, double> fitScale(std::vector<Vote> votes) {
    auto translation = std::make_pair(medianPoint(votes, &Vote::shift), 1.);
    for (int attempt = 0; attempt < 2; attempt++) {
        if (votes.size() < 6)
            return translation;
        Point pos{}, shift{}, low = votes.front().position, high = low;
        for (auto &v : votes) {
            pos += v.position;
            shift += v.shift;
            low.x = std::min(low.x, v.position.x);
            high.x = std::max(high.x, v.position.x);
            low.y = std::min(low.y, v.position.y);
            high.y = std::max(high.y, v.position.y);
        }
        if (std::min(high.x - low.x, high.y - low.y) < 32)
            return translation;
        pos *= 1. / votes.size();
        shift *= 1. / votes.size();
        Point energy{}, product{};
        for (auto &v : votes) {
            Point p = v.position - pos, d = v.shift - shift;
            energy += Point(p.x * p.x, p.y * p.y);
            product += Point(p.x * d.x, p.y * d.y);
        }
        double slope = (product.x + product.y) / (energy.x + energy.y);
        std::vector<double> error;
        for (auto &v : votes)
            error.push_back(cv::norm((v.shift - shift) - (v.position - pos) * slope));
        if (attempt == 0) {
            double median = percentile(error, .5);
            std::vector<double> mad = error;
            for (auto &e : mad)
                e = std::abs(e - median);
            double limit = median + std::max(.025, 4 * percentile(mad, .5));
            std::vector<Vote> kept;
            for (size_t i = 0; i < votes.size(); i++)
                if (error[i] <= limit)
                    kept.push_back(votes[i]);
            votes = std::move(kept);
        } else {
            double variance =
                std::inner_product(error.begin(), error.end(), error.begin(), 0.) / (2 * votes.size() - 3);
            double noise = std::max(.0075, std::sqrt(variance));
            if (std::abs(slope) <= 3 * noise / std::sqrt(energy.x + energy.y) || std::abs(slope) > .01 ||
                std::abs(product.x / energy.x - product.y / energy.y) >
                    3 * noise * std::sqrt(1 / energy.x + 1 / energy.y))
                return translation;
            return {shift - pos * slope, 1 + slope};
        }
    }
    return translation;
}
} // namespace

void estimateChromatic(const Sequence &seq, const Settings &settings, Alignment &ar,
                       const Progress &progress) {
    auto rawSize = seq.frames.front().raw.size();
    const int h = rawSize.height / 2, w = rawSize.width / 2, side = std::min({64, h, w}), pad = 8,
              n = side + 2 * pad;
    if (side < 24)
        return;
    auto starts = [&](int length) {
        int count = std::min(9, 1 + int(std::ceil((length - side) / (.7 * side))));
        std::vector<int> positions;
        for (int i = 0; i < count; i++)
            positions.push_back(int(std::nearbyint(i * double(length - side) / std::max(1, count - 1))));
        return positions;
    };
    std::vector<cv::Point> tiles;
    for (int y : starts(h))
        for (int x : starts(w))
            tiles.emplace_back(x, y);
    cv::Mat band(n, n, CV_64F);
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) {
            double fx = double(std::min(x, n - x)) / n, fy = double(std::min(y, n - y)) / n;
            double t = -2 * pi * pi * (fx * fx + fy * fy);
            band.at<double>(y, x) = std::exp(t * 1.35 * 1.35) - std::exp(t * 5.5 * 5.5);
        }
    auto grid = sites(settings.pattern);
    std::vector<std::array<std::vector<Vote>, 2>> votes(tiles.size());
    std::vector<size_t> included;
    for (size_t k = 0; k < seq.frames.size(); k++)
        if (seq.frames[k].included)
            included.push_back(k);
    int samples = int(std::min<size_t>(11, included.size()));
    for (int j = 0; j < samples; j++) {
        const Frame &frame = seq.frames[included[j * (included.size() - 1) / std::max(1, samples - 1)]];
        cv::Mat raw = asFloat(frame.raw);
        std::vector<double> brightness;
        for (int y = 0; y < raw.rows; y += 16)
            for (int x = 0; x < raw.cols; x += 16)
                brightness.push_back(raw.at<float>(y, x));
        double minTexture = std::max(1e-7 * seq.rawMax, .008 * percentile(std::move(brightness), .95));
        report(progress, 93 + 4 * j / samples, QStringLiteral("测量原始 CFA 位移与倍率"));
        auto measureTile = [&](int t) {
            const auto tile = tiles[t];
            std::array<cv::Mat, 4> planes;
            for (int g : {1, 2})
                planes[g] = filteredSite(raw, tile, grid[g], side, pad, band);
            double mean = (cv::mean(planes[1])[0] + cv::mean(planes[2])[0]) * .5;
            double second = (planes[1].dot(planes[1]) + planes[2].dot(planes[2])) / (2. * side * side);
            if (std::sqrt(std::max(0., second - mean * mean)) < minTexture)
                return;
            Point center(2 * tile.x + side - .5 - seq.sensor.width * .5,
                         2 * tile.y + side - .5 - seq.sensor.height * .5);
            for (int c : {0, 3}) {
                planes[c] = filteredSite(raw, tile, grid[c], side, pad, band);
                std::vector<Point> shifts;
                for (int g : {1, 2}) {
                    Point delta = grid[c] - grid[g];
                    auto result = patchShift(planes[g], planes[c], delta * (-.5));
                    if (!result)
                        break;
                    shifts.push_back(*result * 2. + delta);
                }
                if (shifts.size() == 2 && cv::norm(shifts[0] - shifts[1]) <= .18)
                    votes[t][c / 3].push_back({center + frame.origin, (shifts[0] + shifts[1]) * .5});
            }
        };
        cv::parallel_for_(cv::Range(0, int(tiles.size())), [&](const cv::Range &range) {
            for (int t = range.start; t < range.end; ++t)
                measureTile(t);
        }, std::min(8, int(tiles.size())));
    }
    for (int c : {0, 2}) {
        std::vector<Vote> regional;
        for (auto &v : votes) {
            auto &region = v[c / 2];
            if (!region.empty())
                regional.push_back(
                    {medianPoint(region, &Vote::position), medianPoint(region, &Vote::shift)});
        }
        if (!regional.empty())
            std::tie(ar.colorOffset[c], ar.colorScale[c]) = fitScale(regional);
    }
}
} // namespace astro
