#pragma once

#include <opencv2/core.hpp>
#include <QString>
#include <QStringList>
#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace astro {
using Point = cv::Point2d;
// Calling the progress observer can throw to cancel. No partial result is published.
using Progress = std::function<void(int, const QString &)>;
enum class Mode { Lunar, Planet, Transit };
enum class GridMode { Auto, On, Off };
inline const char *gridModeName(GridMode mode) {
    return mode == GridMode::Auto ? "AUTO" : mode == GridMode::On ? "ON" : "OFF";
}
enum class RotationMode { Off, Auto, Manual, AltAz };

struct Settings {
    Mode mode = Mode::Lunar;
    std::string pattern = "RGGB"; // Empty for mono or decoded RGB.
    int crop = -2;                // Full sensor, -1 maximum square, otherwise side length.
    int apSize = 0;
    double scale = 2, keep = 0.6, kernelWidth = 0.50;
    std::string kernel = "gaussian";
    bool normalize = true, qualityWeights = false, correctColor = true;
    bool preserveDetail = false, smoothChroma = false;
    bool recenterBayer = true;
    GridMode gridMode = GridMode::Auto;
    size_t gridCacheBytes = 0; // Optional budget for retaining the unfiltered lunar projection.
    RotationMode rotationMode = RotationMode::Off;
    double rotationRate = 0, epochOffset = 0;
    // Forward correction in top-down image coordinates. Rate is in degrees per minute.
    double correctionDegrees(double seconds, double midpoint) const {
        return epochOffset - (rotationRate / 60.) * (seconds - midpoint);
    }
    cv::Size outputSize;
    // Workers can poll this thread-safe flag without invoking the UI progress callback.
    std::function<bool()> cancelled;
};
struct Frame {
    cv::Mat raw; // Sensor ADUs, top down; RGB channel order if decoded.
    Point origin{}, centroid{};
    double seconds = 0, lap = 0, flux = 0, peak = 0;
    bool included = true;
    QString rejection;
    QString name;
    cv::Mat mask;
    std::array<double, 4> background{};
    std::array<double, 3> rgbBackground{};
    // The two possible green lattices are indexed by the first row's green column.
    std::array<double, 2> bayerLap{};
    double monoLap = 0;
};
struct Sequence {
    std::vector<Frame> frames;
    cv::Size sensor;
    double rawMax = 255;
    std::string detectedPattern;
    std::shared_ptr<void> storage; // Keeps memory mapped sensor planes alive across sequence copies.
    qint64 cacheBytes = 0; // Excludes direct read-only mappings of the input.
    QStringList skippedFiles;
    std::string scanPattern; // Effective pattern, independent of the input header.
};
struct AP {
    Point center{};
    bool textured = false, sky = false;
    std::vector<Point> shifts;
    std::vector<double> scores;
    std::vector<unsigned char> valid;
    // fitLocal centres shifts on just the accepted fits. Other APs interpolate
    // those shifts from (AP index, normalized weight) pairs.
    std::vector<int> fittedFrames;
    std::vector<int> support; // Adjacent measured APs, only for missing fits.
    int rejectedShift = 0, rejectedCorrelation = 0;
    std::vector<std::pair<int, double>> neighbors;
};
struct RotationEstimate {
    double rate = 0, total = 0, duration = 0, correlation = 0;
    bool usable = false;
    QString reason;
};
struct Alignment {
    int reference = 0, apSize = 0;
    std::vector<Point> shifts; // Absolute sensor coordinates, like Python shifts_xy.
    std::vector<double> alphas, scores;
    std::array<Point, 3> colorOffset{}; // Forward translation in raw sensor pixels.
    std::array<double, 3> colorScale{1, 1, 1};
    std::vector<AP> aps;
    // Motion already accounted for when fitting APs, relative to the reference frame.
    // Complex rotation minus identity, in top-down sensor coordinates.
    std::vector<Point> lunarRotation;
    std::optional<RotationEstimate> automaticRotation;
};
struct WeightStats {
    double min = 0, mean = 0, cv = 0;
    size_t zeros = 0;
};
struct Image {
    std::vector<cv::Mat> planes, weights; // Float32 linear planes in RGB order.
    int used = 0;
    int detailFrames = 0;
    bool chromaSmoothed = false;
    std::vector<int> selectedFrames; // Actual compact accumulation order.
    std::vector<double> projectionAngles;
    std::vector<cv::Mat> unfiltered; // Read-only source for grid mode changes. Weights are shared.
    std::vector<WeightStats> coverageStats;
    double fwhm = 0;
    QString fwhmMethod;
    QString fwhmDetail;
    bool gridSuppressed = false;
    bool colorGrid = false, checkerGrid = false;
    int gridTiles = 0, colorTiles = 0, checkerTiles = 0;
    double gridSeconds = 0;
    QString gridInfo;
    bool bayerRecentered = false;
};
struct Window {
    int frame;
    Point center; // Projection anchor, excluding motion handled by field rotation.
    cv::Point origin; // Even sensor crop origin following the measured motion.
    double weight;
    bool borrowed = false;
};
struct Patch {
    Point offset;
    std::vector<Window> windows;
    size_t apIndex = 0; // Stable index in the complete alignment, including for sampled advice.
};
struct Sampling {
    int side;
    std::vector<Patch> patches;
    std::vector<double> angles;
    std::array<double, 3> colorScale{1, 1, 1};
    std::array<std::vector<Point>, 3> colorOffset;
};
inline void report(const Progress &observer, int percent, const QString &message) {
    if (observer)
        observer(percent, message);
}
struct FrameCacheOptions {
    QString directory; // Empty uses the system temporary directory.
    qint64 memoryLimit = 1200000000;
    std::function<void(qint64, qint64)> onSpill; // Estimated bytes and available bytes before writing.
};
Sequence load(const QString &source, const Progress &progress = {}, const std::atomic_bool *stop = nullptr,
              const FrameCacheOptions &cache = {});
double rotationMidpoint(const Sequence &);
cv::Size automaticOutputSize(cv::Size crop, double scale);
int retainedFrameCount(int available, double fraction);
void retainTopFrames(std::vector<int> &indices, const Sequence &, const Alignment *, double fraction);
void extract(Sequence &data, const Settings &, const Progress & = {});
// For an already extracted sequence with unchanged target and crop. Returns
// false if the new sensor interpretation requires different detection masks.
bool updateScanPattern(Sequence &, const Settings &);
Alignment align(const Sequence &, const Settings &, const Progress & = {});
Sampling select(const Sequence &, const Alignment &, const Settings &, const Progress & = {});
Image project(const Sequence &, const Alignment &, const Sampling &, const Settings &,
              const Progress & = {});
Image reprocessGrid(const Image &, const Settings &, const Progress & = {});
void saveImage(const QString &, const Image &);
} // namespace astro
