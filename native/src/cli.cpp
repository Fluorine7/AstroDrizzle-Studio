#include "image_io.hpp"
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
        patches.append(QJsonObject{
            {"center", pt(ap.center)},
            {"local_xy", asArray(ap.shifts, pt)},
            {"quality", asArray(ap.scores, [](double x) { return x; })},
            {"valid", asArray(ap.valid, [](unsigned char x) { return x != 0; })},
            {"texture", ap.textured},
            {"sky", ap.sky},
            {"selected", asArray(plan.patches.at(i).windows, [](const auto &win) { return win.frame; })}});
    }
    QJsonObject details{{"global_xy", asArray(ar.shifts, pt)},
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
    parser.addOptions({{"pattern", "Override sensor pattern (RGGB, GRBG, GBRG, BGGR or mono)", "CFA"},
                       {"mode", "Target mode: lunar, planet or transit", "mode", "lunar"},
                       {"ap", "AP side length, or 0 for automatic", "px", "0"},
                       {"crop", "Crop side, -2 for full frame, -1 for largest square", "px", "-2"},
                       {"keep", "Fraction of frames", "fraction", "0.6"},
                       {"scale", "Output scale", "scale", "2"},
                       {"sigma", "Gaussian kernel width in raw pixels", "sigma", "0.5"},
                       {"threads", "Set the processing thread limit for this benchmark", "count"},
                       {"timing-only", "Skip writing image, weights and alignment"},
                       {"measure-fits", "Measure a temporary linear FITS export on the output drive"},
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
        s.correctColor = !parser.isSet("no-color-correction");
        s.suppressBayerGrid = !parser.isSet("no-grid-suppression");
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
        s.pattern = parser.isSet("pattern") ? parser.value("pattern").toUpper().toStdString()
                                            : data.detectedPattern;
        if (s.pattern == "MONO" || data.frames.front().raw.channels() == 3)
            s.pattern.clear();
        astro::extract(data, s);
        auto extractTime = timer.nsecsElapsed() * 1.e-9;
        auto alignment = astro::align(data, s);
        auto alignTime = timer.nsecsElapsed() * 1.e-9;
        auto plan = astro::select(data, alignment, s);
        auto image = astro::project(data, alignment, plan, s);
        auto total = timer.nsecsElapsed() * 1.e-9;
        const QString buildInfo = QString::fromStdString(cv::getBuildInformation());
        const QString backend = buildInfo.section("Parallel framework:", 1, 1).section('\n', 0, 0).trimmed();
        QJsonObject timings{{"threads", cv::getNumThreads()},
                            {"parallel_backend", backend},
                            {"ap_size", alignment.apSize},
                            {"extract_s", extractTime},
                            {"align_s", alignTime - extractTime},
                            {"reconstruct_s", total - alignTime},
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
