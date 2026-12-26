#include "image_io.hpp"
#include "analysis.hpp"
#include <algorithm>
#include <cmath>
#include <QCommandLineParser>
#include <QCoreApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QTemporaryDir>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <iostream>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace {
qint64 peakBytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
        throw std::runtime_error("GetProcessMemoryInfo failed");
    return counters.PeakWorkingSetSize;
#else
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage))
        throw std::runtime_error("getrusage failed");
#ifdef __APPLE__
    return usage.ru_maxrss;
#else
    return 1024LL * usage.ru_maxrss;
#endif
#endif
}
void writeFile(const QString &path, const QByteArray &bytes) {
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly) || file.write(bytes) != bytes.size() || !file.flush())
        throw std::runtime_error(file.errorString().toStdString());
}
void savePlanes(const QString &path, const std::vector<cv::Mat> &planes) {
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly))
        throw std::runtime_error(file.errorString().toStdString());
    for (const auto &plane : planes) {
        for (int y = 0; y < plane.rows; y++) {
            auto bytes = qint64(plane.cols * sizeof(float));
            if (file.write(reinterpret_cast<const char *>(plane.ptr<float>(y)), bytes) != bytes)
                throw std::runtime_error(file.errorString().toStdString());
        }
    }
    if (!file.flush())
        throw std::runtime_error(file.errorString().toStdString());
}
QJsonArray pt(astro::Point p) { return {p.x, p.y}; }
template <class Range, class Encode> QJsonArray asArray(const Range &range, Encode encode) {
    QJsonArray array;
    for (const auto &value : range)
        array.append(encode(value));
    return array;
}
void saveDetails(const QDir &dir, const astro::Sequence &data, const astro::Alignment &ar,
                 const astro::Sampling &plan, const astro::Image &image) {
    QJsonArray patches;
    for (size_t i = 0; i < ar.aps.size(); i++) {
        const auto &ap = ar.aps[i];
        const auto &windows = plan.patches.at(i).windows;
        int borrowed = 0, global = 0;
        for (const auto &w : windows) {
            borrowed += w.borrowed;
            if (ap.textured && !w.borrowed &&
                !std::binary_search(ap.fittedFrames.begin(), ap.fittedFrames.end(), w.frame))
                ++global;
        }
        patches.append(QJsonObject{
            {"neighbor_count", borrowed},
            {"global_fallback_count", global},
            {"rejected_shift", ap.rejectedShift},
            {"rejected_correlation", ap.rejectedCorrelation},
            {"window_centers", asArray(windows, [](const auto &w) { return pt(w.center); })},
            {"window_weights", asArray(windows, [](const auto &w) { return w.weight; })},
            {"center", pt(ap.center)},
            {"local_xy", asArray(ap.shifts, pt)},
            {"quality", asArray(ap.scores, [](double x) { return x; })},
            {"valid", asArray(ap.valid, [](unsigned char x) { return x != 0; })},
            {"fits", asArray(ap.fittedFrames, [](int i) { return i; })},
            {"texture", ap.textured},
            {"sky", ap.sky},
            {"selected", asArray(plan.patches.at(i).windows, [](const auto &win) { return win.frame; })}});
    }
    const auto &angles = image.projectionAngles.empty() ? plan.angles : image.projectionAngles;
    QJsonObject details{
        {"global_xy", asArray(ar.shifts, pt)},
        {"frames", asArray(data.frames,
                           [](const auto &f) {
                               return QJsonObject{
                                   {"name", QFileInfo(f.name).fileName()},
                                   {"seconds", f.seconds},
                                   {"included", f.included},
                                   {"reason", f.rejection},
                                   {"masked",
                                    f.mask.empty() ? 0 : int(f.mask.total()) - cv::countNonZero(f.mask)}};
                           })},
        {"scores", asArray(ar.scores, [](double x) { return x; })},
        {"selected", asArray(image.selectedFrames, [](int i) { return i; })},
        {"angles", asArray(angles, [](double a) { return a; })},
        {"alpha", asArray(ar.alphas, [](double x) { return x; })},
        {"color_shift", asArray(ar.colorOffset, pt)},
        {"color_scale", asArray(ar.colorScale, [](double x) { return x; })},
        {"origin", asArray(data.frames, [](const auto &f) { return pt(f.origin); })},
        {"aps", patches}};
    writeFile(dir.filePath("alignment.json"), QJsonDocument(details).toJson(QJsonDocument::Compact));
    savePlanes(dir.filePath("image.f32"), image.planes);
    savePlanes(dir.filePath("weights.f32"), image.weights);
}
} // namespace

int main(int argc, char **argv) {
    QCoreApplication app(argc, argv);
    QCommandLineParser parser;
    parser.addHelpOption();
    parser.addPositionalArgument("source", "AVI, SER or directory of FITS frames");
    parser.addPositionalArgument("output",
                                 "Directory for linear planes, weights, alignment and measurements");
    parser.addOptions(
        {{"pattern", "Override sensor pattern (RGGB, GRBG, GBRG, BGGR or mono)", "CFA"},
         {"mode", "Target mode: lunar, planet or transit", "mode", "lunar"},
         {"ap", "AP side length, or 0 for automatic", "px", "0"},
         {"crop", "Crop side, -2 for full frame, -1 for largest square", "px", "-2"},
         {"keep", "Fraction of frames", "fraction", "0.6"},
         {"scale", "Output scale", "scale", "2"},
         {"sigma", "Gaussian kernel width in raw pixels", "sigma", "0.5"},
         {"threads", "Set the processing thread limit for this benchmark", "count"},
         {"rotation", "Field rotation: off, auto or degrees per minute", "rate", "off"},
         {"epoch", "Angle at the time midpoint (degrees)", "degrees", "0"},
         {"kernel", "Projection kernel: gaussian or square (width from --sigma)", "type", "gaussian"},
         {"weighted", "Use frame quality weights"},
         {"no-normalize", "Disable photometric normalization"},
         {"detail", "Preserve transit detail"},
         {"smooth-chroma", "Suppress transit color artifacts"},
         {"recommend", "Apply the suggested fraction and kernel width after alignment"},
         {"timing-only", "Skip writing image, weights and alignment"},
         {"measure-fits", "Measure a temporary linear FITS export on the output drive"},
         {"grid", "Lunar Bayer filtering: auto, on or off", "mode", "auto"},
         {"no-recenter", "Disable Gaussian Bayer sampling center correction"},
         {"no-grid-suppression", "Disable lunar Bayer recentering, color and brightness grid suppression"},
         {"no-color-correction", "Disable sensor chromatic correction"}});
    parser.process(app);
    auto args = parser.positionalArguments();
    if (args.size() != 2)
        parser.showHelp(2);
    try {
        if (parser.isSet("threads")) {
            bool ok = false;
            int threads = parser.value("threads").toInt(&ok);
            if (!ok || threads < 1 || threads > cv::getNumberOfCPUs())
                throw std::invalid_argument("Thread count must be between 1 and the available CPU count");
            cv::setNumThreads(threads);
        }
        astro::Settings s;
        s.apSize = parser.value("ap").toInt();
        s.crop = parser.value("crop").toInt();
        s.scale = parser.value("scale").toDouble();
        s.keep = parser.value("keep").toDouble();
        s.kernelWidth = parser.value("sigma").toDouble();
        s.kernel = parser.value("kernel").toStdString();
        if (s.kernel != "square" && s.kernel != "gaussian")
            throw std::invalid_argument("Expected --kernel gaussian or square");
        s.qualityWeights = parser.isSet("weighted");
        s.normalize = !parser.isSet("no-normalize");
        s.preserveDetail = parser.isSet("detail");
        s.smoothChroma = parser.isSet("smooth-chroma");
        bool ok = false;
        s.epochOffset = parser.value("epoch").toDouble(&ok);
        if (!ok || !std::isfinite(s.epochOffset))
            throw std::invalid_argument("Invalid --epoch");
        const auto rotation = parser.value("rotation");
        if (rotation == "auto")
            s.rotationMode = astro::RotationMode::Auto;
        else if (rotation != "off") {
            s.rotationMode = astro::RotationMode::Manual;
            s.rotationRate = rotation.toDouble(&ok);
            if (!ok || !std::isfinite(s.rotationRate) || std::abs(s.rotationRate) > 30)
                throw std::invalid_argument("Expected --rotation off, auto or a rate from -30 to 30");
        } else if (s.epochOffset != 0)
            throw std::invalid_argument("--epoch requires --rotation auto or an explicit rate");
        s.correctColor = !parser.isSet("no-color-correction");
        const bool legacy = parser.isSet("no-grid-suppression");
        if (legacy && parser.isSet("grid") && parser.value("grid") != "off")
            throw std::invalid_argument("--no-grid-suppression conflicts with --grid auto/on");
        s.recenterBayer = !legacy && !parser.isSet("no-recenter");
        const QString grid = parser.value("grid");
        if (legacy || grid == "off")
            s.gridMode = astro::GridMode::Off;
        else if (grid == "on")
            s.gridMode = astro::GridMode::On;
        else if (grid != "auto")
            throw std::invalid_argument("Expected --grid auto, on or off");
        QString mode = parser.value("mode");
        if (mode == "planet")
            s.mode = astro::Mode::Planet;
        else if (mode == "transit")
            s.mode = astro::Mode::Transit;
        else if (mode != "lunar")
            throw std::invalid_argument("Unknown target mode");
        QElapsedTimer timer;
        timer.start();
        auto data = astro::load(args[0]);
        const double loadTime = timer.nsecsElapsed() * 1.e-9;
        s.pattern = parser.isSet("pattern") ? parser.value("pattern").toUpper().toStdString()
                                            : data.detectedPattern;
        if (s.pattern == "MONO" || data.frames.front().raw.channels() == 3)
            s.pattern.clear();
        astro::extract(data, s);
        auto extractTime = timer.nsecsElapsed() * 1.e-9;
        auto alignment = astro::align(data, s);
        auto alignTime = timer.nsecsElapsed() * 1.e-9;
        if (s.rotationMode == astro::RotationMode::Auto) {
            if (!alignment.automaticRotation)
                alignment.automaticRotation = astro::estimateRotation(data, alignment, s);
            const auto &r = *alignment.automaticRotation;
            s.rotationRate = r.usable ? r.rate : 0.;
        }
        if (parser.isSet("recommend")) {
            s.keep = astro::recommendKeep(data, alignment, s).percent * .01;
            s.kernelWidth = astro::recommendKernel(data, alignment, s).width;
        }
        const double adviceTime = timer.nsecsElapsed() * 1.e-9;
        auto plan = astro::select(data, alignment, s);
        const double selectTime = timer.nsecsElapsed() * 1.e-9;
        auto image = astro::project(data, alignment, plan, s);
        auto total = timer.nsecsElapsed() * 1.e-9;
        const QString buildInfo = QString::fromStdString(cv::getBuildInformation());
        const QString backend = buildInfo.section("Parallel framework:", 1, 1).section('\n', 0, 0).trimmed();
        QJsonObject timings{
            {"threads", cv::getNumThreads()},
            {"parallel_backend", backend},
            {"ap_size", alignment.apSize},
            {"load_s", loadTime},
            {"scan_s", extractTime - loadTime},
            {"extract_s", extractTime},
            {"advice_s", adviceTime - alignTime},
            {"select_s", selectTime - adviceTime},
            {"project_s", total - selectTime},
            {"rotation", rotation},
            {"rate", s.rotationRate},
            {"epoch", s.epochOffset},
            {"rotation_usable", alignment.automaticRotation ? alignment.automaticRotation->usable : false},
            {"rotation_info", alignment.automaticRotation ? alignment.automaticRotation->reason : QString()},
            {"pattern", QString::fromStdString(s.pattern)},
            {"keep", s.keep},
            {"scale", s.scale},
            {"sigma", s.kernelWidth},
            {"detail_requested", s.preserveDetail},
            {"detail", image.detailFrames > 0},
            {"grid_mode", astro::gridModeName(s.gridMode)},
            {"grid_s", image.gridSeconds},
            {"grid_info", image.gridInfo},
            {"grid_valid_tiles", image.gridTiles},
            {"grid_color_tiles", image.colorTiles},
            {"grid_checker_tiles", image.checkerTiles},
            {"kernel", QString::fromStdString(s.kernel)},
            {"weighted", s.qualityWeights},
            {"normalize", s.normalize},
            {"detail_frames", image.detailFrames},
            {"smooth_chroma_requested", s.smoothChroma},
            {"smooth_chroma", image.chromaSmoothed},
            {"color_correction_requested", s.correctColor},
            {"color_correction", s.correctColor && !s.pattern.empty()},
            {"mode", mode},
            {"align_s", alignTime - extractTime},
            {"reconstruct_s", total - adviceTime},
            {"processing_s", total},
            {"peak_rss_bytes", peakBytes()},
            {"frames", int(data.frames.size())},
            {"used", image.used},
            {"width", data.frames.front().raw.cols},
            {"height", data.frames.front().raw.rows},
            {"channels", int(image.planes.size())},
            {"grid_suppressed", image.gridSuppressed},
            {"bayer_recentered", image.bayerRecentered},
            {"output_width", image.planes.front().cols},
            {"output_height", image.planes.front().rows},
            {"fwhm", image.fwhm},
            {"method", image.fwhmMethod},
            {"reference", alignment.reference},
            {"aps", int(alignment.aps.size())}};
        QDir dir(args[1]);
        if (!dir.mkpath("."))
            throw std::runtime_error("Cannot create results directory");
        if (parser.isSet("measure-fits")) {
            QTemporaryDir temp(dir.absoluteFilePath("fits-bench-XXXXXX"));
            if (!temp.isValid())
                throw std::runtime_error(temp.errorString().toStdString());
            auto path = temp.filePath("linear.fit");
            timer.restart();
            astro::saveImage(path, image, s);
            timings.insert("fits_export_s", timer.nsecsElapsed() * 1.e-9);
            timings.insert("fits_bytes", QFileInfo(path).size());
        }
        writeFile(dir.filePath("timings.json"), QJsonDocument(timings).toJson());
        std::cout << QJsonDocument(timings).toJson(QJsonDocument::Compact).constData() << std::endl;
        if (!parser.isSet("timing-only"))
            saveDetails(dir, data, alignment, plan, image);
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
