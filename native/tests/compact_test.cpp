#include "compact.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
void testCrossingStation() {
    // A structured moving source crosses a stationary, brighter background object.
    // Golden values were measured with the Python v1.3.18 extraction/align/drizzle entry points.
    astro::Sequence data;
    data.sensor = {220, 84};
    data.rawMax = 4095;
    for (int k = 0; k < 9; k++) {
        astro::Frame frame;
        frame.seconds = k / 120.;
        frame.raw.create(data.sensor, CV_16U);
        for (int y = 0; y < data.sensor.height; y++)
            for (int x = 0; x < data.sensor.width; x++) {
                int sx = x - 24 - 21 * k, sy = y - 39 - k % 3;
                int value = 67 + (x * 11 + y * 7 + k * 3) % 9;
                if (std::abs(x - 110) < 7 && std::abs(y - 40) < 7)
                    value += 1800;
                if ((std::abs(sx) < 2 && std::abs(sy) < 12) || (std::abs(sy - 4) < 2 && std::abs(sx) < 10))
                    value += 1500 + k * 123 % 390;
                if ((sx + 6) * (sx + 6) + (sy + 5) * (sy + 5) < 11)
                    value += 700;
                frame.raw.at<uint16_t>(y, x) = static_cast<uint16_t>(value);
            }
        data.frames.push_back(std::move(frame));
    }
    astro::Settings settings;
    settings.pattern.clear();
    settings.mode = astro::Mode::Transit;
    settings.crop = 48;
    settings.keep = .60;
    astro::extractCompact(data, settings, {});
    const int masked[]{0, 0, 0, 818, 1638, 1105, 285, 0, 0};
    for (int k = 0; k < 9; k++) {
        auto &f = data.frames[k];
        check(f.included && f.background[0] == 71., "sensor photometry");
        check(cv::countNonZero(f.mask == 0) == masked[k], "stationary object mask");
    }
    auto alignment = astro::alignCompact(data, settings, {});
    check(std::abs(alignment.shifts[4].x - 106.56527358) < 2.e-4, "masked crossing alignment");
    check(std::abs(alignment.scores[8] - .14019137) < 2.e-4, "visibility in later frames");
    auto image = astro::projectCompact(data, alignment, settings, {});
    check(image.used == 5 && std::abs(image.planes[0].at<float>(48, 48) - .42130086) < 2.e-5,
          "selected image");
    check(std::abs(cv::sum(image.weights[0])[0] - 66766.55931) < .2, "coverage weights");
}
void testTimestampPreview() {
    astro::Frame frame;
    frame.raw = cv::Mat(128, 400, CV_16U, cv::Scalar(100));
    frame.raw(cv::Rect(0, 0, 80, 12)).setTo(0);
    for (int x = 3; x < 78; x += 7)
        frame.raw(cv::Rect(x, 4, 3, 7)).setTo(4095);
    frame.raw(cv::Rect(270, 68, 8, 8)).setTo(1200);
    auto view = astro::planetPreview(frame, 4095);
    check(view.width == 192 && view.x % 2 == 0 && view.contains(cv::Point(270, 68)) &&
              !view.contains(cv::Point(20, 8)),
          "timestamp preview");
}
} // namespace
int main() {
    try {
        testCrossingStation();
        testTimestampPreview();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
