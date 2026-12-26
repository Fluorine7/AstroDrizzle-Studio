#include "image_io.hpp"
#include "io_p.hpp"
#include <QDataStream>
#include <QFileInfo>
#include <QImageWriter>
#include <QSaveFile>
#include <QtEndian>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace astro {
namespace {
cv::Size validatePlanes(const std::vector<cv::Mat> &planes) {
    if (planes.size() != 1 && planes.size() != 3)
        io::fail(QStringLiteral("图像通道数应为 1 或 3"));
    const auto size = planes.front().size();
    for (const auto &plane : planes)
        if (plane.type() != CV_32FC1 || plane.empty() || plane.size() != size)
            io::fail(QStringLiteral("输出需要尺寸一致的 32 位浮点图像平面"));
    return size;
}

void writeFits(QIODevice &file, const Image &image, const Settings *s, const Progress &observer) {
    const auto size = image.planes.front().size();
    QByteArray header;
    auto card = [&](QByteArray key, QByteArray value) {
        auto record = key.leftJustified(8) + "= " + value;
        header += record.leftJustified(80, ' ', true);
    };
    auto num = [&](const char *key, auto value) {
        card(key, QByteArray::number(value).rightJustified(20));
    };
    auto str = [&](const char *key, QByteArray val) { card(key, "'" + val.replace("'", "''") + "'"); };
    card("SIMPLE", QByteArray("T").rightJustified(20));
    num("BITPIX", -32);
    num("NAXIS", image.planes.size() == 3 ? 3 : 2);
    num("NAXIS1", size.width);
    num("NAXIS2", size.height);
    if (image.planes.size() == 3)
        num("NAXIS3", 3);
    card("EXTEND", QByteArray("T").rightJustified(20));
    str("ROWORDER", "BOTTOM-UP");
    if (image.planes.size() == 3)
        str("CTYPE3", "RGB");
    num("DATAMIN", 0);
    num("DATAMAX", 1);
    str("SWCREATE", "AstroDrizzle Studio");
    str("SWVER", ASTRODRIZZLE_VERSION);
    num("NFRAMES", image.used);
    if (image.detailFrames > 0)
        num("DRZDET", image.detailFrames);
    if (s) {
        constexpr std::array<const char *, 3> modes{"LUNAR", "PLANET", "TRANSIT"};
        constexpr std::array<const char *, 4> rotationModes{"OFF", "AUTO", "MANUAL", "ALTAZ"};
        str("DRZMODE", modes.at(static_cast<size_t>(s->mode)));
        str("ROTMODE", rotationModes.at(static_cast<size_t>(s->rotationMode)));
        // Use the reconstruction's rate, including its sign and sub-display precision.
        card("ROTRATE", QByteArray::number(s->rotationRate, 'f', 12).rightJustified(20) +
                            " / [deg/min] Field drift, positive CW (top down)");
        card("ROTOFF", QByteArray::number(s->epochOffset, 'f', 12).rightJustified(20) +
                           " / [deg] Midpoint correction, +CW (top down)");
        if (s->mode == Mode::Lunar && s->apSize > 0)
            num("APSIZE", s->apSize);
        num("DRZSCALE", s->scale);
        num("DRZPARAM", s->kernelWidth);
        str("DRZKERN", QByteArray::fromStdString(s->kernel).toUpper());
        num("KEEPPCT", int(std::nearbyint(100 * s->keep)));
        if (image.planes.size() == 3 && !s->pattern.empty()) {
            str("BAYERIN", QByteArray::fromStdString(s->pattern));
            if (s->mode == Mode::Lunar) {
                str("DRZGMODE", gridModeName(s->gridMode));
                str("DRZCOLOR", image.colorGrid ? "ON" : "OFF");
                str("DRZCHECK", image.checkerGrid ? "ON" : "OFF");
                str("DRZGRID", image.gridSuppressed ? "ON" : "OFF");
                str("DRZCENTR", image.bayerRecentered ? "ON" : "OFF");
            }
        }
    }
    header += QByteArray("END").leftJustified(80);
    header += QByteArray((2880 - header.size() % 2880) % 2880, ' ');
    io::writeAll(file, header.constData(), header.size());
    const qsizetype rowBytes = qsizetype(size.width) * sizeof(float);
    const int blockRows = int(std::clamp<qsizetype>((512 * 1024) / rowBytes, 1, size.height));
    QByteArray block(blockRows * rowBytes, Qt::Uninitialized);
    qint64 rowsDone = 0;
    for (const auto &plane : image.planes) {
        for (int end = size.height; end > 0;) {
            const int count = std::min(end, blockRows);
            for (int row = 0; row < count; ++row)
                qToBigEndian<quint32>(plane.ptr<float>(end - 1 - row), size.width, block.data() + row * rowBytes);
            io::writeAll(file, block.constData(), count * rowBytes);
            end -= count;
            rowsDone += count;
            report(observer, int(99 * rowsDone / (size.height * image.planes.size())),
                   QStringLiteral("导出线性 FITS"));
        }
    }
    const auto pad = QByteArray((2880 - file.pos() % 2880) % 2880, '\0');
    io::writeAll(file, pad.constData(), pad.size());
}

void writeTiff(QIODevice &file, const std::vector<cv::Mat> &planes, const Progress &observer) {
    const auto size = planes.front().size();
    const quint16 channels = quint16(planes.size());
    const quint32 entries = 13;
    const quint32 afterIFD = 8 + 2 + entries * 12 + 4;
    const quint32 xResolution = afterIFD + (channels == 3 ? 6 : 0);
    const quint32 yResolution = xResolution + 8, dataOffset = yResolution + 8;
    const auto bytes = io::checkedSize(io::checkedSize(size.height, size.width), channels * 2);
    if (bytes > std::numeric_limits<quint32>::max() - dataOffset)
        io::fail(QStringLiteral("图像超出标准 TIFF 的 4 GiB 容量，请导出为 FITS"));
    QByteArray header;
    QDataStream data(&header, QIODevice::WriteOnly);
    data.setByteOrder(QDataStream::LittleEndian);
    data.writeRawData("II", 2);
    data << quint16(42) << quint32(8) << quint16(entries);
    auto entry = [&](quint16 tag, quint16 type, quint32 count, quint32 value) {
        data << tag << type << count << value;
    };
    entry(256, 4, 1, size.width);
    entry(257, 4, 1, size.height);
    entry(258, 3, channels, channels == 3 ? afterIFD : 16);
    entry(259, 3, 1, 1);
    entry(262, 3, 1, channels == 3 ? 2 : 1);
    entry(273, 4, 1, dataOffset);
    entry(277, 3, 1, channels);
    entry(278, 4, 1, size.height);
    entry(279, 4, 1, quint32(bytes));
    entry(282, 5, 1, xResolution);
    entry(283, 5, 1, yResolution);
    entry(284, 3, 1, 1);
    entry(296, 3, 1, 2);
    data << quint32(0);
    if (channels == 3)
        data << quint16(16) << quint16(16) << quint16(16);
    data << quint32(72) << quint32(1) << quint32(72) << quint32(1);
    io::writeAll(file, header.constData(), header.size());
    QByteArray row(qsizetype(size.width) * channels * 2, Qt::Uninitialized);
    for (int y = 0; y < size.height; ++y) {
        char *dest = row.data();
        for (int x = 0; x < size.width; ++x)
            for (auto &plane : planes) {
                auto sample = plane.at<float>(y, x);
                if (std::isnan(sample))
                    sample = 0;
                auto level = std::nearbyint(65535.f * std::clamp(sample, 0.f, 1.f));
                qToLittleEndian<quint16>(quint16(level), dest);
                dest += 2;
            }
        io::writeAll(file, row.constData(), row.size());
        if ((y % 32) == 0)
            report(observer, int(99LL * (y + 1) / size.height), QStringLiteral("导出线性 TIFF"));
    }
}

float peakLevel(const std::vector<cv::Mat> &planes, const DisplayOptions &display) {
    if (display.stretch == "none")
        return 1;
    const auto area = planes.front().total();
    const int stride = area > 1000000 ? std::max(1, int(std::sqrt(double(area) / 400000.))) : 1;
    std::vector<float> samples;
    for (size_t c = 0; c < planes.size(); ++c) {
        const auto &plane = planes[c];
        for (int y = 0; y < plane.rows; y += stride) {
            const float *row = plane.ptr<float>(y);
            for (int x = 0; x < plane.cols; x += stride)
                if (std::isfinite(row[x]))
                    samples.push_back(std::max(row[x], 0.f) * display.gains[c]);
        }
    }
    const bool extreme = display.stretch == "extreme";
    if (samples.empty())
        return extreme ? 1e-5f : 1e-6f;
    const double rank = (samples.size() - 1) * (extreme ? .9998 : .9999);
    const auto lo = size_t(rank), hi = size_t(std::ceil(rank));
    std::nth_element(samples.begin(), samples.begin() + lo, samples.end());
    const float lower = samples[lo];
    const float upper = lo != hi ? *std::min_element(samples.begin() + hi, samples.end()) : lower;
    auto value = float(lower + (rank - double(lo)) * (upper - lower));
    return extreme ? std::max(1e-5f, .025f * value) : std::max(1e-6f, value);
}

void writeImage(const QString &path, const Image &image, const Settings *settings,
                const DisplayOptions &display, const Progress &observer) {
    validatePlanes(image.planes);
    QSaveFile output(path);
    if (!output.open(QIODevice::WriteOnly))
        io::fail(output.errorString());
    const auto suffix = QFileInfo(path).suffix().toLower();
    report(observer, 0, QStringLiteral("写入结果"));
    if (suffix == "fits" || suffix == "fit" || suffix == "fts")
        writeFits(output, image, settings, observer);
    else if (suffix == "tiff" || suffix == "tif")
        writeTiff(output, image.planes, observer);
    else if (suffix == "png") {
        QImageWriter writer(&output, "png");
        if (!writer.write(renderPreview(image.planes, display)))
            io::fail(writer.errorString());
    } else
        io::fail(QStringLiteral("不支持的导出格式：") + suffix);
    report(observer, 99, QStringLiteral("保存结果"));
    if (!output.commit())
        io::fail(output.errorString());
}
} // namespace

QImage renderPreview(const std::vector<cv::Mat> &planes, const DisplayOptions &display) {
    const auto size = validatePlanes(planes);
    bool color = planes.size() == 3;
    auto result =
        QImage(size.width, size.height, color ? QImage::Format_RGB888 : QImage::Format_Grayscale8);
    if (result.isNull())
        throw std::bad_alloc();
    const float peak = peakLevel(planes, display);
    const bool arcsinh = display.stretch == "arcsinh", gamma = display.stretch == "gamma",
               extreme = display.stretch == "extreme";
    const float a = float(display.arcsinh), denom = std::asinh(a);
    auto *pixels = result.bits();
    const auto bytesPerLine = result.bytesPerLine();
    auto renderRows = [&](const cv::Range &rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            auto *dest = pixels + y * bytesPerLine;
            for (int x = 0; x < size.width; ++x) {
                float values[3]{};
                for (size_t c = 0; c < planes.size(); ++c) {
                    float value = planes[c].ptr<float>(y)[x];
                    values[c] = std::isfinite(value)
                                    ? std::clamp(std::max(value, 0.f) * display.gains[c] / peak, 0.f, 1.f)
                                    : 0;
                }
                if (arcsinh) {
                    float lum =
                        color ? .2126f * values[0] + .7152f * values[1] + .0722f * values[2] : values[0];
                    float gain = lum > 1e-9f ? std::asinh(a * lum) / (denom * lum) : a / denom;
                    for (size_t c = 0; c < planes.size(); ++c)
                        values[c] = std::pow(std::clamp(values[c] * gain, 0.f, 1.f), .90f);
                } else if (gamma || extreme) {
                    for (size_t c = 0; c < planes.size(); ++c)
                        values[c] = std::pow(values[c], extreme ? .65f : float(display.gamma));
                }
                for (size_t c = 0; c < planes.size(); ++c)
                    *dest++ = uchar(std::nearbyint(255.f * values[c]));
            }
        }
    };
    const cv::Range rows(0, size.height);
    const double stripes = std::clamp(planes.front().total() / 65536., 1., 16.);
    cv::parallel_for_(rows, renderRows, stripes);
    return result;
}

void saveImage(const QString &path, const Image &image) { writeImage(path, image, nullptr, {}, {}); }
void saveImage(const QString &path, const Image &image, const Settings &settings,
               const DisplayOptions &display, const Progress &observer) {
    writeImage(path, image, &settings, display, observer);
}
} // namespace astro
