#include "compact_internal.hpp"
#include <optional>

namespace astro {
using namespace compact;
namespace {
struct WeightedCenter {
    double m00 = 0, m10 = 0, m01 = 0;
};
WeightedCenter weightedCenter(const cv::Mat &src) {
    WeightedCenter sum;
    for (int y = 0; y < src.rows; y++)
        for (int x = 0; x < src.cols; x++) {
            double v = src.at<double>(y, x);
            sum.m00 += v;
            sum.m10 += x * v;
            sum.m01 += y * v;
        }
    return sum;
}
using Rects = std::vector<cv::Rect>;

Rects timestamps(const cv::Mat &image, double rawMax) {
    Rects boxes;
    int h = image.rows, w = image.cols, depth = std::min(96, h / 6);
    if (depth < 12)
        return boxes;
    for (bool bottom : {false, true}) {
        auto row = [&](int i) { return image.ptr<double>(bottom ? h - 1 - i : i); };
        auto dark = [&](int x) {
            int count = 0;
            for (int i = 0; i < 4; i++)
                count += row(i)[x] <= .002 * rawMax;
            return count >= 3;
        };
        for (int x = 0; x < w;) {
            int x0 = x;
            while (x < w && dark(x))
                ++x;
            int x1 = x;
            if (x == x0) {
                ++x;
                continue;
            }
            if (x1 - x0 < 32)
                continue;
            int consecutive = 0, height = -1;
            for (int y = 0; y < depth; y++) {
                int count = 0;
                for (int j = x0; j < x1; j++)
                    count += row(y)[j] <= .002 * rawMax;
                consecutive = count * 4 < x1 - x0 ? consecutive + 1 : 0;
                if (consecutive == 3) {
                    height = y - 2;
                    break;
                }
            }
            if (height < 8 || x1 - x0 < 4 * height)
                continue;
            std::vector<bool> glyphCol(x1 - x0);
            int glyphRows = 0;
            for (int y = 0; y < height; y++) {
                bool found = false;
                for (int j = x0; j < x1; j++)
                    if (row(y)[j] > .55 * rawMax) {
                        found = true;
                        glyphCol[j - x0] = true;
                    }
                glyphRows += found;
            }
            int runs = 0;
            for (size_t j = 0; j < glyphCol.size(); j++)
                if (glyphCol[j] && (j == 0 || !glyphCol[j - 1]))
                    ++runs;
            if (runs >= 4 && glyphRows >= 5)
                boxes.emplace_back(x0, bottom ? h - height : 0, x1 - x0, height);
        }
    }
    return boxes;
}

cv::Mat statistic(const std::vector<cv::Mat> &sample, bool lower, const Progress &progress) {
    cv::Mat out(sample[0].size(), CV_64F);

    // In full-frame recordings only one strip from each sampled exposure needs
    // conversion to double at a time. The source remains in its sensor format.
    for (int top = 0; top < out.rows; top += 32) {
        report(progress, 6, QStringLiteral("采样背景或行星轮廓"));
        int bottom = std::min(out.rows, top + 32);
        std::vector<cv::Mat> tiles;
        for (const auto &frame : sample)
            tiles.push_back(doubles(trackingPlane(frame.rowRange(top, bottom))));
        cv::parallel_for_(cv::Range(top, bottom), [&](const cv::Range &range) {
            std::vector<double> pixel(sample.size());
            std::vector<const double *> rows(sample.size());
            for (int y = range.start; y < range.end; ++y) {
                for (size_t i = 0; i < tiles.size(); ++i)
                    rows[i] = tiles[i].ptr<double>(y - top);
                for (int x = 0; x < out.cols; x++) {
                    for (size_t i = 0; i < rows.size(); i++)
                        pixel[i] = rows[i][x];
                    const size_t mid = lower ? (pixel.size() - 1) / 2 : pixel.size() / 2;
                    std::nth_element(pixel.begin(), pixel.begin() + mid, pixel.end());
                    double a = pixel[mid];
                    if (!lower && pixel.size() % 2 == 0)
                        a = (a + *std::max_element(pixel.begin(), pixel.begin() + mid)) * .5;
                    out.at<double>(y, x) = a;
                }
            }
        });
    }
    return out;
}

cv::Mat hotPixels(const cv::Mat &bg, double rawMax, bool bayer, const Progress &progress) {
    // A different black level at one CFA site is not a field of hot pixels.
    // Keep the two green sites independent as well, in sensor coordinates.
    cv::Mat hot(bg.size(), CV_8U);
    const int stride = bayer ? 2 : 1;
    for (int row = 0; row < stride; ++row)
        for (int col = 0; col < stride; ++col) {
            report(progress, 8, QStringLiteral("检测固定亮点"));
            std::vector<double> samples;
            samples.reserve(size_t(bg.rows / stride + 1) * (bg.cols / stride + 1));
            for (int y = row; y < bg.rows; y += stride) {
                const auto *src = bg.ptr<double>(y);
                for (int x = col; x < bg.cols; x += stride)
                    samples.push_back(src[x]);
            }
            const double sky = percentile(samples, .5);
            for (double &value : samples)
                value = std::abs(value - sky);
            const double cutoff = sky + std::max(10 * percentile(std::move(samples), .5), .004 * rawMax);
            for (int y = row; y < bg.rows; y += stride) {
                const auto *src = bg.ptr<double>(y);
                auto *dst = hot.ptr<uchar>(y);
                for (int x = col; x < bg.cols; x += stride)
                    dst[x] = src[x] > cutoff ? 255 : 0;
            }
        }
    return hot;
}

cv::Mat binned(const cv::Mat &image, cv::Rect r, int size, const Rects &excluded, bool planet) {
    r.width = r.width / size * size;
    r.height = r.height / size * size;
    cv::Mat result;
    cv::resize(doubles(image(r)), result, {r.width / size, r.height / size}, 0, 0, cv::INTER_AREA);
    if (planet)
        result -= median(result);
    for (cv::Rect overlap : excluded) {
        overlap &= r;
        if (overlap.empty())
            continue;
        cv::Point a = overlap.tl() - r.tl(), b = overlap.br() - r.tl();
        result(cv::Range(a.y / size, (b.y + size - 1) / size),
               cv::Range(a.x / size, (b.x + size - 1) / size))
            .setTo(planet ? 0 : -std::numeric_limits<double>::infinity());
    }
    return result;
}
cv::Point brightest(const cv::Mat &image, cv::Rect box, const Rects &blocked) {
    cv::Point point;
    cv::minMaxLoc(binned(image, box, 2, blocked, false), nullptr, nullptr, nullptr, &point);
    return box.tl() + point * 2;
}
struct Guide {
    cv::Mat reference;
    cv::Point peak;
    cv::Rect bounds;
    double signal;
};
std::optional<Guide> guideFor(const Sequence &data, const Rects &blocked, int cropSide,
                              const Progress &progress) {
    if (data.frames.size() < 2 || std::min(data.sensor.width, data.sensor.height) < 4)
        return {};
    cv::Rect area({}, data.sensor);
    std::vector<cv::Mat> samples;
    for (int k : uniform(data.frames.size(), 15)) {
        report(progress, int(samples.size() / 3), QStringLiteral("采样行星轮廓"));
        samples.push_back(binned(doubles(trackingPlane(data.frames[k].raw)), area, 4, blocked, true));
    }
    auto persistent = statistic(samples, true, progress);
    cv::Mat smooth;
    cv::blur(persistent, smooth, {3, 3}, {-1, -1}, cv::BORDER_REPLICATE);
    cv::Point peak;
    double strength;
    cv::minMaxLoc(smooth, nullptr, &strength, nullptr, &peak);
    std::vector<double> noise;
    for (int y = 0; y < persistent.rows; y += 2)
        for (int x = 0; x < persistent.cols; x += 2)
            noise.push_back(std::abs(persistent.at<double>(y, x)));
    if (strength < std::max(6 * percentile(noise, .5), .004 * data.rawMax))
        return {};
    int radius = std::clamp(cropSide / 24, 6, 12);
    cv::Rect region(peak.x - radius, peak.y - radius, 2 * radius + 1, 2 * radius + 1);
    region &= cv::Rect({}, persistent.size());
    // Keep sky in the matching box. A local median taken entirely on the disk
    // removes the planet itself, even if the full-frame guide has high S/N.
    // Leave headroom for seeing and small center shifts, including on a limb.
    while (cv::countNonZero(persistent(region) > .08 * strength) > .38 * region.area()) {
        radius *= 2;
        const auto expanded = cv::Rect(peak.x - radius, peak.y - radius, 2 * radius + 1, 2 * radius + 1) &
                              cv::Rect({}, persistent.size());
        if (expanded == region)
            break;
        region = expanded;
    }
    const auto present = std::count_if(samples.begin(), samples.end(), [&](const cv::Mat &s) {
        return maximum(s(region)) >= .35 * strength;
    });
    // A momentary tracking jump or a dropped exposure must not disable
    // template tracking for the rest of a long sequence.
    if (present * 5 < int(samples.size()) * 4)
        return {};
    cv::Mat templ = persistent(region), reference;
    double signal = maximum(templ);
    cv::sqrt(cv::max(templ - .08 * signal, 0), reference);
    return Guide{reference,
                 peak * 4 + cv::Point(2, 2),
                 {region.x * 4, region.y * 4, region.width * 4, region.height * 4},
                 signal};
}
std::optional<cv::Point> findPlanet(const cv::Mat &img, const Guide &guide, const Rects &mask) {
    auto shape = [&](cv::Rect box) {
        auto obs = binned(img, box, 4, mask, true);
        cv::sqrt(cv::max(cv::min(obs, 1.6 * guide.signal) - .08 * guide.signal, 0), obs);
        return obs;
    };
    const auto obs = shape(guide.bounds);
    const auto shift = phaseShift(guide.reference, obs);
    cv::Point p = guide.peak;
    auto bounds = guide.bounds;
    if (cv::norm(shift) < std::min(obs.rows, obs.cols) / 3.0 &&
        cv::norm(obs) > .3 * cv::norm(guide.reference)) {
        p += cv::Point(evenRound(4 * shift.x), evenRound(4 * shift.y));
    } else {
        // A large phase shift can wrap. Search for the whole disk/rings
        // within one template width, never chase an isolated bright pixel.
        const auto pad = bounds.size();
        bounds = cv::Rect(bounds.x - pad.width, bounds.y - pad.height, 3 * pad.width, 3 * pad.height) &
                 cv::Rect({}, img.size());
        cv::Mat scene, templ, scores;
        shape(bounds).convertTo(scene, CV_32F);
        guide.reference.convertTo(templ, CV_32F);
        if (cv::norm(scene) < .3 * cv::norm(templ))
            return {};
        cv::matchTemplate(scene, templ, scores, cv::TM_CCOEFF_NORMED);
        double correlation = 0;
        cv::Point match;
        cv::minMaxLoc(scores, nullptr, &correlation, nullptr, &match);
        if (correlation < .65)
            return {};
        p += bounds.tl() + 4 * match - guide.bounds.tl();
    }
    p.x = std::clamp(p.x, bounds.x, bounds.br().x - 2);
    p.y = std::clamp(p.y, bounds.y, bounds.br().y - 2);
    return brightest(img, bounds & cv::Rect(p.x - 10, p.y - 10, 22, 22), mask);
}
Point transitCenter(const cv::Mat &img, cv::Point p, cv::Size crop) {
    const int rx = std::min(crop.width, 256), ry = std::min(crop.height, 256);
    cv::Rect r = cv::Rect(p.x - rx, p.y - ry, rx * 2 + 1, ry * 2 + 1) & cv::Rect({}, img.size());
    cv::Mat weights;
    cv::sqrt(cv::max(img(r) - .10 * maximum(img(r)), 0), weights);
    auto m = weightedCenter(weights);
    return m.m00 > 0 ? Point(r.x + m.m10 / m.m00, r.y + m.m01 / m.m00) : Point(p);
}
cv::Mat borderMask(const cv::Mat &raw, const cv::Mat &valid) {
    cv::Mat mask(raw.size(), CV_8U, cv::Scalar(255));
    cv::Point margin(std::min(12, raw.cols / 6), std::min(12, raw.rows / 6));
    if (margin.x && margin.y)
        mask(cv::Rect(margin, raw.size() - cv::Size(2 * margin.x, 2 * margin.y))).setTo(0);
    if (!valid.empty()) {
        cv::Mat good = mask & valid;
        if (cv::countNonZero(good) >= 40)
            return good;
    }
    return mask;
}
void measure(Frame &f, const cv::Mat &crop, const cv::Mat &detection, cv::Point local, bool transit,
             const std::string &pattern, double rawMax) {
    auto border = borderMask(crop, f.mask);
    auto ids = siteIds(pattern);
    std::array<std::vector<double>, 4> samples;
    for (int y = 0; y < crop.rows; y++)
        for (int x = 0; x < crop.cols; x++)
            if (border.at<uchar>(y, x))
                samples[ids[(y % 2) * 2 + x % 2]].push_back(crop.at<double>(y, x));
    int n = pattern.empty() ? 1 : 4;
    double bg = 0;
    for (int i = 0; i < n; i++) {
        if (samples[i].empty()) {
            for (int y = 0; y < crop.rows; y++)
                for (int x = 0; x < crop.cols; x++)
                    if (ids[(y % 2) * 2 + x % 2] == i)
                        samples[i].push_back(crop.at<double>(y, x));
        }
        f.background[i] = percentile(std::move(samples[i]), .5);
    }
    // Sum in sensor order so a permutation of the colors cannot change photometry.
    for (int i = 0; i < n; ++i)
        bg += f.background[ids[i]] / n;
    if (f.raw.channels() == 3) {
        for (int c = 0; c < 3; c++) {
            cv::Mat plane;
            cv::extractChannel(f.raw, plane, c);
            f.rgbBackground[c] = percentile(values(plane, border), .5);
        }
    }
    int halfW = std::max(8, std::min(28, crop.cols / 2 - 4) / 2 * 2),
        halfH = std::max(8, std::min(28, crop.rows / 2 - 4) / 2 * 2);
    int x0 = std::max(0, std::min(crop.cols - 2 * halfW, (local.x - halfW) / 2 * 2));
    int y0 = std::max(0, std::min(crop.rows - 2 * halfH, (local.y - halfH) / 2 * 2));
    cv::Rect sharp = cv::Rect(x0, y0, 2 * halfW, 2 * halfH) & cv::Rect({}, crop.size());
    cv::Mat signal = cv::max(crop(sharp) - bg, 0.);
    if (!f.mask.empty())
        signal.setTo(0, f.mask(sharp) == 0);
    measureSharpness(f, signal, pattern, rawMax, false);
    cv::Rect r = cv::Rect(local.x - 32, local.y - 32, 64, 64) & cv::Rect({}, crop.size());
    cv::Mat subject;
    if (transit)
        subject = detection(r);
    else {
        subject = crop(r) - bg;
        if (!f.mask.empty())
            subject.setTo(0, f.mask(r) == 0);
    }
    f.peak = maximum(subject);
    double floor = rawMax <= 300 ? std::max(.008 * rawMax, 3 * std::min(1., rawMax / 255))
                                 : std::max(.0015 * rawMax, 25.);
    auto moment = weightedCenter(cv::max(subject - floor, 0));
    f.flux = moment.m00;
    if (!transit && f.flux > 0)
        f.centroid = f.origin + Point(r.x + moment.m10 / f.flux, r.y + moment.m01 / f.flux);
}
} // namespace
cv::Rect planetPreview(const Frame &frame, double rawMax) {
    cv::Rect full({}, frame.raw.size());
    if ((full.width <= 320 && full.height <= 320) || std::min(full.width, full.height) < 2)
        return full;
    auto plane = doubles(trackingPlane(frame.raw));
    auto blocked = timestamps(plane, rawMax);
    cv::Mat signal = cv::max(plane - median(plane), 0.);
    auto peak = brightest(signal, full, blocked);
    int x = std::clamp(peak.x - 96, 0, std::max(0, (full.width - 192) / 2 * 2));
    int y = std::clamp(peak.y - 96, 0, std::max(0, (full.height - 192) / 2 * 2));
    return cv::Rect(x, y, std::min(192, full.width), std::min(192, full.height));
}
void extractCompact(Sequence &data, const Settings &s, const Progress &progress) {
    if (data.frames.empty())
        throw std::invalid_argument("没有输入帧");
    cv::Rect sensor({}, data.sensor);
    int w = sensor.width / 2 * 2, h = sensor.height / 2 * 2, maxSide = std::min(w, h);
    if (maxSide < 2)
        throw std::invalid_argument("传感器宽高至少为 2 像素");
    int side = s.crop <= 0 ? maxSide : std::min(maxSide, std::max(32, s.crop / 2 * 2));
    cv::Size shape = s.crop == -2 ? cv::Size(w, h) : cv::Size(side, side);
    const bool transit = s.mode == Mode::Transit;
    data.scanPattern = data.frames[0].raw.channels() == 3 ? "" : s.pattern;
    const auto &pattern = data.scanPattern;
    Rects overlay;
    cv::Mat bg, blocked;
    std::optional<Guide> guide;
    if (transit) {
        std::vector<cv::Mat> sample;
        for (int i : uniform(data.frames.size(), 31))
            sample.push_back(data.frames[i].raw);
        bg = statistic(sample, false, progress);
        sample.clear();
        overlay = timestamps(bg, data.rawMax);
        cv::Mat hot = hotPixels(bg, data.rawMax, !pattern.empty(), progress);
        for (auto &r : overlay)
            hot(r).setTo(0);
        cv::Mat count, extended;
        cv::boxFilter(hot, count, CV_32F, {3, 3}, {-1, -1}, false, cv::BORDER_CONSTANT);
        extended = hot & (count >= 5 * 255);
        cv::dilate(extended, blocked, cv::getStructuringElement(cv::MORPH_RECT, {29, 29}));
        cv::bitwise_or(blocked, hot, blocked);
    } else {
        overlay = timestamps(doubles(trackingPlane(data.frames.front().raw)), data.rawMax);
        guide = guideFor(data, overlay, side, progress);
    }
    if (!overlay.empty() && blocked.empty())
        blocked = cv::Mat::zeros(sensor.size(), CV_8U);
    for (auto &r : overlay)
        blocked(r).setTo(255);
    // All frames share the sensor mask. A frame-specific planet mask must
    // detach before writing so that overlapping crops remain independent.
    cv::Mat valid = std::move(blocked);
    if (!valid.empty())
        cv::bitwise_not(valid, valid);
    for (size_t k = 0; k < data.frames.size(); k++) {
        auto &f = data.frames[k];
        // A locked guide needs only its template and the final crop in double precision.
        auto plane = trackingPlane(f.raw);
        if (!guide)
            plane = doubles(plane);
        cv::Mat detection;
        if (transit) {
            detection = plane - bg;
            for (auto &r : overlay)
                detection(r).setTo(0);
        } else {
            detection = plane;
        }
        cv::Point peak;
        if (guide) {
            auto found = findPlanet(detection, *guide, overlay);
            peak = found.value_or(guide->peak);
            if (!found) {
                f.included = false;
                f.rejection = QStringLiteral("未找到可信的行星轮廓");
            }
        } else {
            peak = brightest(detection, sensor, overlay);
        }
        f.centroid = transit ? transitCenter(detection, peak, shape) : Point(peak);
        cv::Point seed(int(std::nearbyint(f.centroid.x)), int(std::nearbyint(f.centroid.y)));
        cv::Point origin(std::clamp((seed.x - shape.width / 2) / 2 * 2, 0, w - shape.width),
                         std::clamp((seed.y - shape.height / 2) / 2 * 2, 0, h - shape.height));
        cv::Rect r(origin, shape);
        f.origin = origin;
        if (shape != f.raw.size())
            f.raw = f.raw(r).clone();
        if (!valid.empty())
            f.mask = valid(r);
        const auto crop = doubles(plane(r));
        if (guide) {
            double peakAdu = cv::mean(detection(cv::Rect(peak, cv::Size(2, 2))))[0];
            if (peakAdu > 0) {
                cv::Mat binnedCrop;
                cv::resize(crop, binnedCrop, {shape.width / 2, shape.height / 2}, 0, 0, cv::INTER_AREA);
                cv::Mat bright = binnedCrop > 2 * peakAdu;
                if (cv::countNonZero(bright)) {
                    cv::dilate(bright, bright, cv::getStructuringElement(cv::MORPH_RECT, {15, 15}));
                    cv::resize(bright, bright, shape, 0, 0, cv::INTER_NEAREST);
                    if (f.mask.empty())
                        cv::bitwise_not(bright, f.mask);
                    else {
                        f.mask = f.mask.clone();
                        f.mask.setTo(0, bright);
                    }
                }
            }
        }
        measure(f, crop, transit ? detection(r) : crop, seed - origin, transit, pattern, data.rawMax);
        if (transit) {
            cv::Mat sig = detection(r);
            double cut = std::max(.05 * f.peak, .01 * data.rawMax);
            f.included =
                f.flux > 0 && !(r.y == 0 && maximum(sig.rowRange(0, 2)) > cut) &&
                !(r.br().y >= sensor.height - 1 && maximum(sig.rowRange(sig.rows - 2, sig.rows)) > cut) &&
                !(r.x == 0 && maximum(sig.colRange(0, 2)) > cut) &&
                !(r.br().x >= sensor.width - 1 && maximum(sig.colRange(sig.cols - 2, sig.cols)) > cut);
            if (!f.included)
                f.rejection =
                    f.flux > 0 ? QStringLiteral("目标被传感器边缘截断") : QStringLiteral("未检测到目标");
        }
        report(progress, 15 + int(80 * (k + 1) / data.frames.size()), QStringLiteral("提取目标与测量光度"));
    }
    if (transit && data.frames.size() >= 3) {
        std::vector<double> flux;
        for (auto &f : data.frames)
            if (f.included)
                flux.push_back(f.flux);
        if (!flux.empty()) {
            double cutoff = .20 * percentile(std::move(flux), .5);
            for (auto &f : data.frames)
                if (f.included && f.flux < cutoff) {
                    f.included = false;
                    f.rejection = QStringLiteral("目标光度过低");
                }
        }
    }
}
} // namespace astro
