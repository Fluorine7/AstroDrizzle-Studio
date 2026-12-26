#include <optional>
#include "lunar_registration.hpp"
#include "math.hpp"
#include <opencv2/imgproc.hpp>

namespace astro {
namespace {
int chooseSide(cv::Size size, int requested) {
    const int dim = std::min(size.width, size.height);
    if (requested <= 0) {
        if (dim <= 640)
            requested = 64;
        else if (dim <= 1200)
            requested = 96;
        else if (dim <= 2000)
            requested = 128;
        else if (dim <= 3000)
            requested = 192;
        else
            requested = 256;
    }
    return std::min(dim / 2 * 2, std::max(32, std::min(requested / 2 * 2, (dim - 8) / 2 * 2)));
}

std::vector<int> gridAxis(int length, int side) {
    const int end = length - side / 2, step = std::max(16, side / 4 * 2);
    std::vector<int> result;
    for (int x = side / 2; x <= end; x += step)
        result.push_back(x);
    if (result.empty() || result.back() != end)
        result.push_back(end);
    return result;
}

cv::Mat skyRegions(const cv::Mat &reference, int stride, double &upper) {
    const int h = (reference.rows - 1) / stride + 1, w = (reference.cols - 1) / stride + 1;
    std::vector<double> samples, border;
    samples.reserve(size_t(w) * h);
    for (int y = 0; y < h; ++y) {
        const float *row = reference.ptr<float>(y * stride);
        for (int x = 0; x < w; ++x) {
            double value = row[x * stride];
            samples.push_back(value);
            if (y == 0 || y == h - 1)
                border.push_back(value);
            if (x == 0 || x == w - 1)
                border.push_back(value);
        }
    }
    double level = percentile(border, .5);
    for (auto &p : border)
        p = std::abs(p - level);
    double sigma = 1.4826 * percentile(border, .5);
    double contrast = percentile(samples, .98) - level;
    upper = level + std::max(5 * sigma, .025 * contrast);
    if (contrast <= std::max(12 * sigma, 1e-9))
        return {};
    // The one-pixel exterior connects all four perimeter segments before the flood.
    cv::Mat padded(h + 2, w + 2, CV_8U, cv::Scalar(1));
    for (int y = 0; y < h; ++y) {
        auto *row = padded.ptr<uchar>(y + 1) + 1;
        for (int x = 0; x < w; ++x)
            row[x] = samples[size_t(y) * w + x] <= upper;
    }
    cv::floodFill(padded, cv::Point(0, 0), 2, nullptr, cv::Scalar(), cv::Scalar(), 4);
    return padded(cv::Rect(1, 1, w, h));
}

// Probe both directions of the local gradient. A bright straight limb alone
// constrains motion across the edge but says little about motion along it.
int autoSide(const cv::Mat &smooth, const cv::Mat &sky, int stride, double noise) {
    constexpr std::array<int, 6> presets{48, 64, 96, 128, 192, 256};
    const int nominal = chooseSide(smooth.size(), 0);
    const auto current = std::lower_bound(presets.begin(), presets.end(), nominal);
    if (current == presets.begin() || current == presets.end() || *current != nominal)
        return nominal;
    const int smaller = *(current - 1), half = smaller / 2;
    cv::Rect subject({}, smooth.size());
    if (!sky.empty()) {
        int left = sky.cols, right = -1, top = sky.rows, bottom = -1;
        for (int y = 0; y < sky.rows; ++y) {
            const auto *row = sky.ptr<uchar>(y);
            for (int x = 0; x < sky.cols; ++x)
                if (row[x] != 2) {
                    left = std::min(left, x);
                    right = std::max(right, x);
                    top = std::min(top, y);
                    bottom = y;
                }
        }
        if (right < left)
            return nominal;
        subject &= cv::Rect(left * stride, top * stride, (right - left + 1) * stride,
                            (bottom - top + 1) * stride);
    }
    int probes = 0, strong = 0, usable = 0;
    const double variance = std::max(noise * noise, 1e-18);
    for (int j = 0; j < 7; ++j)
        for (int i = 0; i < 7; ++i) {
            const int cx = subject.x + (2 * i + 1) * subject.width / 14;
            const int cy = subject.y + (2 * j + 1) * subject.height / 14;
            if (!sky.empty() && sky.at<uchar>(cy / stride, cx / stride) == 2)
                continue;
            double xx = 0, xy = 0, yy = 0;
            for (int y = std::max(1, cy - half); y < std::min(smooth.rows - 1, cy + half); y += 2) {
                const float *row = smooth.ptr<float>(y), *up = smooth.ptr<float>(y - 1),
                            *down = smooth.ptr<float>(y + 1);
                for (int x = std::max(1, cx - half); x < std::min(smooth.cols - 1, cx + half); x += 2) {
                    const double dx = .5 * (row[x + 1] - row[x - 1]), dy = .5 * (down[x] - up[x]);
                    xx += dx * dx;
                    xy += dx * dy;
                    yy += dy * dy;
                }
            }
            const double weakAxis = .5 * (xx + yy - std::hypot(xx - yy, 2 * xy));
            ++probes;
            strong += weakAxis > 64 * variance;
            usable += weakAxis > 9 * variance;
        }
    if (probes >= 3 && 3 * strong >= 2 * probes)
        return smaller;
    if (probes >= 3 && 3 * usable < probes && current + 1 != presets.end())
        return chooseSide(smooth.size(), *(current + 1));
    return nominal;
}

std::vector<AP> placeAPs(const cv::Mat &reference, int &side, int frames) {
    std::array<float, 5> taps{.0625f, .25f, .375f, .25f, .0625f};
    cv::Mat kernel(1, 5, CV_32F, taps.data());
    cv::Mat smooth;
    cv::sepFilter2D(reference, smooth, -1, kernel, kernel, {-1, -1}, 0, cv::BORDER_REPLICATE);
    cv::sepFilter2D(smooth, smooth, -1, kernel, kernel, {-1, -1}, 0, cv::BORDER_REPLICATE);
    double noise = 0;
    if (reference.rows >= 7 && reference.cols >= 7) {
        std::vector<double> lap;
        lap.reserve(size_t(reference.rows / 2) * size_t(reference.cols / 2));
        for (int y = 2; y + 2 < reference.rows; y += 2) {
            const float *a = reference.ptr<float>(y - 2), *b = reference.ptr<float>(y),
                        *c = reference.ptr<float>(y + 2);
            for (int x = 2; x + 2 < reference.cols; x += 2)
                lap.push_back(std::abs(4. * b[x] - a[x] - c[x] - b[x - 2] - b[x + 2]));
        }
        noise = .14 * 1.4826 * percentile(std::move(lap), .5) / std::sqrt(20.);
    }
    const int stride = std::max(1, std::max(reference.rows, reference.cols) / 512);
    double upper = 0;
    cv::Mat sky = skyRegions(reference, stride, upper);
    side = side > 0 ? chooseSide(reference.size(), side) : autoSide(smooth, sky, stride, noise / .14);
    cv::Mat energy(reference.size(), CV_32F, cv::Scalar(0));
    for (int y = 1; y < smooth.rows - 1; ++y) {
        const float *a = smooth.ptr<float>(y - 1), *b = smooth.ptr<float>(y), *c = smooth.ptr<float>(y + 1);
        auto *out = energy.ptr<float>(y);
        for (int x = 1; x < smooth.cols - 1; ++x) {
            float dx = .5f * (b[x + 1] - b[x - 1]), dy = .5f * (c[x] - a[x]);
            out[x] = dx * dx + dy * dy;
        }
    }
    smooth.release();
    std::vector<double> texture, positive;
    std::vector<AP> aps;
    auto xs = gridAxis(reference.cols, side);
    for (int y : gridAxis(reference.rows, side)) {
        for (int x : xs) {
            AP ap;
            ap.center = Point(x, y);
            ap.valid.resize(frames);
            ap.scores.resize(frames);
            ap.shifts.resize(frames);
            cv::Rect rect(x - side / 2, y - side / 2, side, side);
            if (!sky.empty() && sky.at<uchar>(y / stride, x / stride) == 2) {
                double maximum = 0;
                cv::minMaxLoc(reference(rect), nullptr, &maximum);
                ap.sky = maximum <= upper;
            }
            const cv::Rect inner(rect.x + 2, rect.y + 2, side - 4, side - 4);
            const double score = std::sqrt(cv::mean(energy(inner))[0]);
            texture.push_back(score);
            if (score > 0)
                positive.push_back(score);
            aps.push_back(std::move(ap));
        }
    }
    double top = 0;
    if (!positive.empty()) {
        const int count = std::min(int(positive.size()), std::max(3, int(std::ceil(.02 * aps.size()))));
        std::sort(positive.begin(), positive.end());
        top = std::accumulate(positive.end() - count, positive.end(), 0.) / count;
    }
    double threshold = std::max({.06 * top, 3 * noise, 1e-9});
    bool found = false;
    int best = -1;
    for (int i = 0; i < int(aps.size()); ++i) {
        if (aps[i].sky)
            continue;
        aps[i].textured = texture[i] >= threshold;
        found |= aps[i].textured;
        if (texture[i] > 0 && (best < 0 || texture[i] > texture[best]))
            best = i;
    }
    if (!found && best >= 0)
        aps[best].textured = true;
    return aps;
}

template <class Sample>
void scoreFrame(std::vector<AP> &aps, int k, const cv::Mat &plane, const std::string &pattern, Point drift,
                int side, double rawMax, Point rotation) {
    const bool color = !pattern.empty();
    const int bin = color ? 2 : 1;
    const int w = plane.cols / bin, h = plane.rows / bin, qsize = side / bin;
    cv::Mat values(h, w, CV_32F, cv::Scalar(0));
    std::array<cv::Point, 4> lattice{};
    if (color)
        lattice = sites(pattern);
    if (color && w >= 2 && h >= 2) {
        const auto g1 = lattice[1], g2 = lattice[2];
        // Measure both diagonals of each green sublattice. Comparing only
        // like sites cancels any constant G1/G2 offset. The scale keeps the
        // mean response to a linear ramp in the original score units.
        for (int y = 0; y < h - 1; ++y) {
            const auto *a = plane.ptr<Sample>(2 * y + g1.y) + g1.x;
            const auto *b = plane.ptr<Sample>(2 * y + g2.y) + g2.x;
            const auto *c = plane.ptr<Sample>(2 * y + g1.y + 2) + g1.x;
            const auto *d = plane.ptr<Sample>(2 * y + g2.y + 2) + g2.x;
            float *v = values.ptr<float>(y);
            for (int x = 0; x < w - 1; ++x) {
                const int i = 2 * x;
                const float p = a[i] - c[i + 2], q = a[i + 2] - c[i];
                const float r = b[i] - d[i + 2], s = b[i + 2] - d[i];
                v[x] = .1875f * ((p * p + q * q) + (r * r + s * s));
            }
            v[w - 1] = v[w - 2];
        }
        values.row(h - 2).copyTo(values.row(h - 1));
    } else if (!color) {
        for (int y = 1; y < h - 1; ++y) {
            const float *a = plane.ptr<float>(y - 1), *b = plane.ptr<float>(y),
                        *c = plane.ptr<float>(y + 1);
            auto *v = values.ptr<float>(y);
            for (int x = 1; x < w - 1; ++x) {
                float dx = b[x + 1] - b[x - 1], dy = c[x] - a[x];
                v[x] = dx * dx + dy * dy;
            }
        }
    }
    cv::Mat integral;
    cv::integral(values, integral, CV_64F);
    std::vector<cv::Rect> bounds;
    bounds.reserve(aps.size());
    auto regionSum = [&](cv::Rect rect) {
        const auto *top = integral.ptr<double>(rect.y);
        const auto *bottom = integral.ptr<double>(rect.y + rect.height);
        int x0 = rect.x, x1 = rect.x + rect.width;
        return bottom[x1] - top[x1] - bottom[x0] + top[x0];
    };
    for (auto &ap : aps) {
        Point center = ap.center + drift +
                       lunar::displacement(rotation, ap.center - Point(plane.cols * .5, plane.rows * .5));
        ap.valid[k] = center.x > -side * .5 && center.y > -side * .5 && center.x < plane.cols + side * .5 &&
                      center.y < plane.rows + side * .5;
        const int x0 = int(std::floor(std::nearbyint(center.x - side * .5) / bin));
        const int y0 = int(std::floor(std::nearbyint(center.y - side * .5) / bin));
        const int left = std::clamp(x0, 0, w), top = std::clamp(y0, 0, h);
        cv::Rect rect(left, top, std::clamp(x0 + qsize, 0, w) - left, std::clamp(y0 + qsize, 0, h) - top);
        bounds.push_back(rect);
        if (ap.valid[k]) {
            double fraction = double(rect.area()) / (qsize * qsize);
            ap.scores[k] = std::sqrt(std::max(0., regionSum(rect)) * fraction);
        }
    }
    if (color) {
        for (int y = 0; y < h; ++y) {
            const auto *a = plane.ptr<Sample>(2 * y + lattice[1].y) + lattice[1].x;
            const auto *b = plane.ptr<Sample>(2 * y + lattice[2].y) + lattice[2].x;
            float *v = values.ptr<float>(y);
            for (int x = 0; x < w; ++x)
                v[x] = a[2 * x] + b[2 * x];
        }
    } else
        cv::max(plane, 0, values);
    cv::integral(values, integral, CV_64F);
    for (size_t m = 0; m < aps.size(); ++m) {
        if (aps[m].valid[k])
            aps[m].scores[k] = aps[m].scores[k] / std::max(regionSum(bounds[m]), 1e-6 * rawMax) * 1e3;
    }
}

// NumPy's scalar argpartition uses introselect. Retain the same tie choice on an
// equidistant ring of textured APs; choosing a different fourth point moves the image.
std::vector<int> nearest(const std::vector<int> &indices, const std::vector<AP> &aps, Point center) {
    auto order = indices;
    if (order.size() < 4)
        return order;
    auto distance = [&](int i) {
        Point d = aps[i].center - center;
        return d.dot(d);
    };
    const int kth = 3;
    int lo = 0, hi = int(order.size()) - 1;
    auto less = [&](int a, int b) { return distance(order[a]) < distance(order[b]); };
    while (lo + 1 < hi) {
        int mid = lo + (hi - lo) / 2;
        if (less(hi, mid))
            std::swap(order[hi], order[mid]);
        if (less(hi, lo))
            std::swap(order[hi], order[lo]);
        if (less(lo, mid))
            std::swap(order[lo], order[mid]);
        std::swap(order[mid], order[lo + 1]);
        const double pivot = distance(order[lo]);
        int left = lo + 1, right = hi;
        while (true) {
            do {
                ++left;
            } while (distance(order[left]) < pivot);
            do {
                --right;
            } while (pivot < distance(order[right]));
            if (right < left)
                break;
            std::swap(order[left], order[right]);
        }
        std::swap(order[lo], order[right]);
        if (right >= kth)
            hi = right - 1;
        if (right <= kth)
            lo = left;
    }
    if (hi == lo + 1 && less(hi, lo))
        std::swap(order[lo], order[hi]);
    order.resize(4);
    return order;
}

// placeAPs emits sorted rows, including a potentially shorter final step.
// Search outwards in y and x and stop once the next row or column cannot
// improve the fourth distance. No per-query copy of the complete AP list.
class TextureIndex {
    const std::vector<AP> &aps;
    const std::vector<int> &indices;
    struct Row {
        double y;
        int begin, end;
    };
    std::vector<Row> rows;

  public:
    TextureIndex(const std::vector<AP> &grid, const std::vector<int> &textured)
        : aps(grid), indices(textured) {
        for (int i = 0; i < int(indices.size()); ++i) {
            double y = aps[indices[i]].center.y;
            if (rows.empty() || rows.back().y != y)
                rows.push_back({y, i, i});
            rows.back().end = i + 1;
        }
    }

    std::vector<int> query(Point center, double limit) const {
        // Keep the reference argpartition tie order on small grids.
        if (indices.size() <= 256)
            return nearest(indices, aps, center);
        std::array<std::pair<double, int>, 4> best;
        int count = 0;
        auto visit = [&](const Row &row) {
            const double dy = row.y - center.y;
            if (dy * dy > limit)
                return false;
            int right = int(std::lower_bound(indices.begin() + row.begin, indices.begin() + row.end,
                                             center.x, [&](int i, double x) { return aps[i].center.x < x; }) -
                            indices.begin());
            auto consider = [&](int i) {
                const Point d = aps[i].center - center;
                const double distance = d.dot(d);
                if (distance > limit)
                    return false;
                const auto entry = std::make_pair(distance, i);
                const auto pos = std::lower_bound(best.begin(), best.begin() + count, entry);
                if (pos != best.end()) {
                    count = std::min(4, count + 1);
                    std::move_backward(pos, best.begin() + count - 1, best.begin() + count);
                    *pos = entry;
                    if (count == 4)
                        limit = best.back().first;
                }
                return true;
            };
            for (int j = right; j < row.end && consider(indices[j]); ++j) {}
            for (int j = right - 1; j >= row.begin && consider(indices[j]); --j) {}
            return true;
        };
        int below = int(std::lower_bound(rows.begin(), rows.end(), center.y,
                                         [](const Row &r, double y) { return r.y < y; }) - rows.begin());
        int above = below - 1;
        while (below < int(rows.size()) || above >= 0) {
            if (below < int(rows.size()) && !visit(rows[below++]))
                below = int(rows.size());
            if (above >= 0 && !visit(rows[above--]))
                above = -1;
        }
        std::vector<int> found;
        found.reserve(count);
        for (int i = 0; i < count; ++i)
            found.push_back(best[i].second);
        return found;
    }
};

std::pair<double, double> robustScale(const std::vector<double> &samples) {
    const double median = percentile(samples, .5);
    double scale = percentile(samples, .75) - percentile(samples, .25);
    if (scale <= 1e-9) {
        double mean = std::accumulate(samples.begin(), samples.end(), 0.) / samples.size(), variance = 0;
        for (double x : samples)
            variance += (x - mean) * (x - mean);
        scale = std::max(1e-9, std::sqrt(variance / samples.size()));
    }
    return {median, scale};
}

} // namespace

void lunar::linkNeighbors(Alignment &result, const std::vector<int> &textured,
                          const std::vector<int> &included, const Progress &progress) {
    if (textured.empty())
        return;
    const int side = result.apSize;
    const TextureIndex index(result.aps, textured);
    for (size_t i = 0; i < result.aps.size(); ++i) {
        if (i % 64 == 0)
            report(progress, 90 + int(2 * i / result.aps.size()), QStringLiteral("匹配邻近 AP"));
        auto &ap = result.aps[i];
        if (ap.textured) {
            if (ap.fittedFrames.size() < included.size()) {
                for (int m : index.query(ap.center, 2.25 * side * side)) {
                    const auto &other = result.aps[m];
                    const auto d = other.center - ap.center;
                    if (&other != &ap && d.dot(d) <= 2.25 * side * side && other.fittedFrames.size() >= 2)
                        ap.support.push_back(m);
                }
            }
            continue;
        }
        auto neighbors = index.query(ap.center, std::numeric_limits<double>::infinity());
        double total = 0;
        for (int m : neighbors) {
            const auto &p = result.aps[m];
            Point d = p.center - ap.center;
            double w = 1. / (d.dot(d) + .25 * side * side);
            ap.neighbors.emplace_back(m, w);
            for (int k : included)
                ap.shifts[k] += w * p.shifts[k];
            total += w;
        }
        for (int k : included)
            ap.shifts[k] /= total;
        for (auto &neighbor : ap.neighbors)
            neighbor.second /= total;
    }
}

Alignment alignLunar(const Sequence &sequence, const Settings &settings, const Progress &progress) {
    const int n = int(sequence.frames.size());
    std::vector<int> included;
    Alignment result;
    result.alphas.assign(n, 1.);
    for (int k = 0; k < n; ++k) {
        if (sequence.frames[k].included)
            included.push_back(k);
        result.shifts.push_back(sequence.frames[k].centroid);
    }
    if (included.empty())
        throw std::invalid_argument("没有有效帧可供配准");
    const int trim = int(included.size()) / 5;
    const int ref = *std::max_element(included.begin() + trim, included.end() - trim, [&](int a, int b) {
        return sequence.frames[a].lap < sequence.frames[b].lap;
    });
    result.reference = ref;
    const auto &first = sequence.frames[ref];
    const auto size = first.raw.size();
    const std::string pattern = first.raw.channels() == 1 ? settings.pattern : "";
    const int bin = std::max(size.width, size.height) <= 2048 ? 2 : 4;
    cv::Mat refBin = binMean(first.raw, bin, false);
    std::vector<Point> drift(n);
    cv::Rect cachedOverlap;
    std::optional<PhaseReference> prepared;
    const Point cropCenter(size.width * .5, size.height * .5);
    std::vector<double> alphas;
    const int batchSize = PhaseReference::batchSize(first.raw, bin);
    auto estimate = [&](int k) {
        const auto &frame = sequence.frames[k];
        return (frame.centroid - frame.origin) - (first.centroid - first.origin);
    };
    auto rounded = [&](Point guess) {
        return cv::Point(int(std::nearbyint(guess.x / bin)), int(std::nearbyint(guess.y / bin)));
    };
    for (int start = 0; start < int(included.size());) {
        const int k = included[start];
        int end = start + 1;
        if (k != ref) {
            const Point guess = estimate(k);
            const cv::Point delta = rounded(guess);
            int left = std::max(0, -delta.x), top = std::max(0, -delta.y);
            int width = refBin.cols - std::abs(delta.x), height = refBin.rows - std::abs(delta.y);
            if (width >= 24 && height >= 24) {
                cv::Rect overlap(left, top, width, height);
                cv::Mat a = refBin(overlap);
                if (!prepared || overlap != cachedOverlap) {
                    prepared.emplace(a);
                    cachedOverlap = overlap;
                }
                // Adjacent frames with identical overlap share one immutable reference FFT.
                while (end < int(included.size()) && end - start < batchSize && included[end] != ref &&
                       rounded(estimate(included[end])) == delta)
                    ++end;
                const float ma = float(cv::mean(a)[0]);
                const auto measure = [&](int index) {
                    auto b = binMean(sequence.frames[index].raw, bin, false)(overlap + delta);
                    drift[index] = (Point(delta) + prepared->measure(b, end - start == 1)) * bin;
                    const float mb = float(cv::mean(b)[0]);
                    result.alphas[index] = std::clamp(mb / std::max(double(ma), 1e-6), .35, 2.5);
                };
                if (end - start == 1)
                    measure(k);
                else
                    cv::parallel_for_(
                        cv::Range(start, end),
                        [&](const cv::Range &range) {
                            for (int j = range.start; j < range.end; ++j)
                                measure(included[j]);
                        },
                        end - start);
            } else
                drift[k] = guess;
        }
        for (int j = start; j < end; ++j) {
            const int index = included[j];
            result.shifts[index] = sequence.frames[index].origin + cropCenter + drift[index];
            alphas.push_back(result.alphas[index]);
        }
        report(progress, 8 + int(18 * end / included.size()), QStringLiteral("锁定全画幅漂移"));
        start = end;
    }
    prepared.reset();
    refBin.release();
    const double median = std::max(.001, percentile(std::move(alphas), .5));
    for (auto &a : result.alphas)
        a /= median;
    cv::Mat reference = green(first.raw, pattern);
    // A mono float plane can be a view into the original (possibly mapped) sensor data.
    if (reference.data == first.raw.data)
        reference = reference.clone();
    const float divisor = float(std::max(.001, result.alphas[ref]));
    for (int y = 0; y < reference.rows; ++y) {
        auto *row = reference.ptr<float>(y);
        for (int x = 0; x < reference.cols; ++x)
            row[x] /= divisor;
    }
    int side = settings.apSize;
    result.aps = placeAPs(reference, side, n);
    result.apSize = side;
    lunar::prepareMotion(sequence, settings, result, drift, included, progress);
    // On an 8/16-bit CFA the green sums/differences are exact integers.
    // Read those sites directly and retain only the half-size energy and integral.
    const bool nativeCfa = !pattern.empty() && first.raw.channels() == 1 &&
                           (first.raw.depth() == CV_8U || first.raw.depth() == CV_16U);
    const size_t bytesPerScore = first.raw.total() * (pattern.empty() ? 16 : nativeCfa ? 3 : 7);
    const int scoreWorkers = int(std::clamp<size_t>((160u << 20) / std::max<size_t>(1, bytesPerScore), 1,
                                                    std::clamp(cv::getNumThreads(), 1, 8)));
    for (int start = 0; start < int(included.size()); start += scoreWorkers) {
        const int end = std::min(start + scoreWorkers, int(included.size()));
        cv::parallel_for_(cv::Range(start, end), [&](const cv::Range &range) {
            for (int j = range.start; j < range.end; ++j) {
                const int k = included[j];
                const auto &raw = sequence.frames[k].raw;
                const auto rotation = result.lunarRotation.empty() ? Point{} : result.lunarRotation[k];
                if (nativeCfa && raw.type() == CV_16UC1)
                    scoreFrame<uint16_t>(result.aps, k, raw, pattern, drift[k], side, sequence.rawMax,
                                         rotation);
                else if (nativeCfa && raw.type() == CV_8UC1)
                    scoreFrame<uchar>(result.aps, k, raw, pattern, drift[k], side, sequence.rawMax, rotation);
                else
                    scoreFrame<float>(result.aps, k, asFloat(trackingPlane(raw)), pattern, drift[k], side,
                                      sequence.rawMax, rotation);
            }
        }, end - start);
        report(progress, 36 + int(14 * end / included.size()), QStringLiteral("评估各 AP 局部锐度"));
    }

    std::vector<int> textured;
    for (int m = 0; m < int(result.aps.size()); ++m)
        if (result.aps[m].textured)
            textured.push_back(m);
    // Limit the number of simultaneously resident frame batches on large sensors.
    const size_t batch = std::min<size_t>(included.size(), included.size() > 128 ? 64 : 128);
    const size_t workerBytes = size_t(side) * side * batch * 10;
    const int workers = int(std::clamp<size_t>((160u << 20) / std::max<size_t>(workerBytes, 1), 1, 8));
    for (int firstAP = 0; firstAP < int(textured.size()); firstAP += workers) {
        int end = std::min(int(textured.size()), firstAP + workers);
        cv::parallel_for_(
            cv::Range(firstAP, end),
            [&](const cv::Range &r) {
                for (int a = r.start; a < r.end; ++a)
                    lunar::fitLocal(result.aps[textured[a]], sequence, reference, pattern, side, included,
                                    drift, result.alphas, result.lunarRotation);
            },
            end - firstAP);
        report(progress, 52 + int(38 * end / textured.size()), QStringLiteral("拟合局部视宁度位移"));
    }
    reference.release();
    lunar::linkNeighbors(result, textured, included, progress);
    std::vector<double> local(n), lap;
    std::vector<int> counts(n);
    for (size_t i = 0; i < result.aps.size(); ++i) {
        if (i % 64 == 0)
            report(progress, 92, QStringLiteral("汇总 AP 质量评分"));
        const auto &ap = result.aps[i];
        std::vector<double> scores;
        for (int k : included) {
            if (ap.valid[k]) {
                scores.push_back(ap.scores[k]);
                ++counts[k];
            }
        }
        if (scores.size() < 3)
            continue;
        auto [center, scale] = robustScale(scores);
        for (int k : included)
            if (ap.valid[k])
                local[k] += (ap.scores[k] - center) / scale;
    }
    for (int k : included)
        lap.push_back(sequence.frames[k].lap);
    auto [center, scale] = robustScale(lap);
    result.scores.resize(n);
    for (int k = 0; k < n; ++k)
        result.scores[k] =
            .65 * local[k] / std::max(1, counts[k]) + .35 * (sequence.frames[k].lap - center) / scale;
    if (!pattern.empty())
        estimateChromatic(sequence, settings, result, progress);
    report(progress, 100, QStringLiteral("月面多点 AP 配准完成"));
    return result;
}
} // namespace astro
