#pragma once
#include "astro.hpp"
#include <QImage>
#include <stdexcept>

namespace astro {
class FrameCacheError : public std::runtime_error {
  public:
    explicit FrameCacheError(const QString &message) : std::runtime_error(message.toStdString()) {}
};
constexpr qint64 frameCacheReserve = 512LL << 20;
qint64 frameCacheAvailable(const QString &directory);
class NoFitsFrames : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};
struct DisplayOptions {
    std::string stretch = "gamma";
    double gamma = 0.55, arcsinh = 12.0;
    std::array<float, 3> gains{1, 1, 1};
};
QImage renderPreview(const std::vector<cv::Mat> &planes, const DisplayOptions &display = {});
void saveImage(const QString &, const Image &, const Settings &, const DisplayOptions &display = {},
               const Progress &progress = {});
} // namespace astro
