// Regression fixtures are generated here, without astronomy libraries or external media.
#include "image_io.hpp"
#include "io_p.hpp"
#include <QCoreApplication>
#include <QDir>
#include <QTemporaryDir>
#include <QtEndian>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
void expect(bool condition, const char *msg) {
    if (!condition)
        throw std::runtime_error(msg);
}
template <typename T> QByteArray little(T value) {
    QByteArray bytes(sizeof(T), Qt::Uninitialized);
    qToLittleEndian<T>(value, bytes.data());
    return bytes;
}
void writeFile(const QString &path, const QByteArray &data) {
    QFile file(path);
    expect(file.open(QIODevice::WriteOnly) && file.write(data) == data.size(), "Fixture write failed");
}
QByteArray readFile(const QString &path) {
    QFile file(path);
    expect(file.open(QIODevice::ReadOnly), "Fixture read failed");
    return file.readAll();
}
QByteArray chunk(QByteArray id, const QByteArray &body) {
    return id + little<quint32>(quint32(body.size())) + body + QByteArray(body.size() % 2, 0);
}

void cancelAt(const QString &path, const QString &stage) {
    std::atomic_bool stop{false};
    try {
        astro::load(path, [&](int, const QString &message) {
            expect(!stop.load(), "Import continued after cancellation");
            if (message == stage)
                stop = true;
        }, &stop);
        throw std::logic_error("Import cancellation was ignored");
    } catch (const astro::io::LoadCancelled &) {
        expect(stop.load(), "Unexpected import cancellation");
    }
}

// Force the real loader to spill tiny fixtures, including paths with spaces and Unicode.
astro::Sequence loadCached(const QString &source, const QDir &root) {
    const QString folder = root.filePath(QStringLiteral("用户 帧缓存"));
    expect(root.mkpath(folder), "Cannot create test cache");
    auto seq = astro::load(source, {}, nullptr, {folder, 1});
    expect(bool(seq.storage), "Missing frame mapping");
    const auto file = std::static_pointer_cast<QFile>(seq.storage);
    expect(QFileInfo(file->fileName()).absoluteDir() == QDir(folder) &&
               QFileInfo(file->fileName()).fileName().startsWith("astrodrizzle-"),
           "Decoder ignored the selected cache volume");
    return seq;
}

void testPalettedAvi(const QDir &root, int width, bool topDown) {
    // Two 4-byte-stride pal8 DIB frames. The gray palette is intentionally inverted:
    // Bayer ADUs must retain the indices even when the displayed gray values differ.
    auto u16 = [](quint16 x) { return little(x); };
    auto u32 = [](quint32 x) { return little(x); };
    const QByteArray hd = u32(50000) + u32(160) + u32(0) + u32(0) + u32(2) + u32(0) + u32(1) + u32(8) +
                          u32(width) + u32(2) + QByteArray(16, 0);
    const QByteArray sh = QByteArray("vidsDIB ") + u32(0) + u16(0) + u16(0) + u32(0) + u32(1) + u32(20) +
                          u32(0) + u32(2) + u32(8) + u32(0xffffffff) + u32(0) + u16(0) + u16(0) + u16(width) +
                          u16(2);
    QByteArray fmt = u32(40) + u32(width) + u32(topDown ? -2 : 2) + u16(1) + u16(8) + u32(0) + u32(8) +
                     u32(0) + u32(0) + u32(256) + u32(0);
    for (int c = 255; c >= 0; --c)
        fmt += QByteArray(3, char(c)) + QByteArray(1, 0);
    auto streams = chunk("LIST", "strl" + chunk("strh", sh) + chunk("strf", fmt));
    auto headers = chunk("LIST", "hdrl" + chunk("avih", hd) + streams);
    auto frames = chunk("LIST", "movi" + chunk("00db", QByteArray::fromHex("0506070801020304")) +
                                    chunk("00db", QByteArray::fromHex("0d0e0f10090a0b0c")));
    auto path = root.filePath(QStringLiteral("月亮.avi"));
    writeFile(path, chunk("RIFF", "AVI " + headers + frames));
    cancelAt(path, "解码 AVI");
    auto seq = loadCached(path, root);
    expect(seq.frames.size() == 2 && seq.frames[0].raw.type() == CV_8UC1, "PAL8 channel/depth");
    for (int k = 0; k < 2; k++) {
        for (int y = 0; y < 2; y++)
            for (int x = 0; x < width; x++)
                expect(seq.frames[k].raw.at<uchar>(y, x) == 1 + 8 * k + 4 * (topDown ? 1 - y : y) + x,
                       "PAL8 flipped or palette-mapped");
        expect(std::abs(seq.frames[k].seconds - double(k) / 20) < 1e-12, "AVI time");
    }
}

void testSer(const QDir &root) {
    auto path = root.filePath(QStringLiteral("原始.ser"));
    for (quint32 flag : {0u, 1u}) {
        QByteArray header(178, 0);
        header.replace(0, 14, "LUCAM-RECORDER");
        const quint32 fields[] = {9, flag, 2, 2, 16, 2};
        for (int i = 0; i < 6; i++)
            qToLittleEndian(fields[i], header.data() + 18 + 4 * i);
        quint16 pixels[] = {0x1234, 0xabcd, 0xff00, 0x1af, 0xfee, 0x1001, 0xfebe, 0x9385};
        QByteArray payload(sizeof(pixels), Qt::Uninitialized);
        if (flag)
            qToBigEndian<quint16>(pixels, 8, payload.data());
        else
            qToLittleEndian<quint16>(pixels, 8, payload.data());
        writeFile(path, header + payload + little<quint64>(638151122333234123ULL) +
                            little<quint64>(638151122333324125ULL));
        cancelAt(path, "读取 SER");
        const bool swap = bool(flag) != (Q_BYTE_ORDER == Q_BIG_ENDIAN);
        auto seq = swap ? loadCached(path, root)
                        : astro::load(path, {}, nullptr, {root.filePath("missing-cache"), 1});
        expect(seq.frames.size() == 2 && seq.detectedPattern == "GRBG" && seq.rawMax == 65535,
               "SER metadata");
        expect(std::abs(seq.frames[1].seconds - 0.0090002) < 1e-12,
               "SER timestamps are always little endian");
        cv::Mat second = seq.frames[1].raw;
        seq = {}; // Simulate a preview outliving the worker that imported its mapping.
        for (int i = 0; i < 4; i++)
            expect(second.at<quint16>(i / 2, i % 2) == pixels[4 + i], "SER endianness or dangling view");
    }
}

QByteArray card(QByteArray key, QByteArray value) {
    return (key.leftJustified(8) + "= " + value).leftJustified(80);
}
void testFits(const QDir &root) {
    QDir dir(root.filePath("fits"));
    expect(dir.mkpath("."), "mkdir");
    auto header = card("SIMPLE", "T") + card("BITPIX", "16") + card("NAXIS", "2") + card("NAXIS1", "3") +
                  card("NAXIS2", "2") + card("BSCALE", "1") + card("BZERO", "32768") +
                  card("BAYERPAT", "'GBRG'") + card("DATAMAX", "4.095D+03");
    const quint16 pixels[] = {1, 16000, 2345, 32199, 40000, 65000};
    for (int k = 0; k < 3; ++k) {
        QByteArray payload(12, Qt::Uninitialized);
        for (int i = 0; i < 6; i++) {
            const auto value = pixels[k == 0 ? (i + 3) % 6 : i];
            qToBigEndian(qint16(int(value) - 32768), payload.data() + i * 2);
        }
        auto meta = header + card("ROWORDER", k == 0 ? "'BOTTOM-UP'" : "'TOP-DOWN'");
        if (k != 1)
            meta +=
                card("DATE-OBS", k == 0 ? "'2026-12-09T23:59:59.25Z'" : "'2026-12-10T01:00:03.25+01:00'");
        writeFile(dir.filePath(QString::number(k) + ".fit"), (meta + "END").leftJustified(2880) + payload);
    }
    writeFile(dir.filePath("truncated.fts"), "bad");
    cancelAt(dir.path(), "检查 FITS 序列");
    cancelAt(dir.path(), "读取 FITS");
    auto sequence = loadCached(dir.path(), root);
    expect(sequence.frames.size() == 3 && sequence.rawMax == 4095 && sequence.skippedFiles.size() == 1,
           "FITS sequence selection");
    for (int k = 0; k < 3; k++) {
        auto &frame = sequence.frames[k];
        expect(frame.seconds == k * 2, "FITS missing timestamp interpolation");
        for (int i = 0; i < 6; i++)
            expect(frame.raw.at<quint16>(i / 3, i % 3) == pixels[i], "FITS row order or unsigned scaling");
    }
}

void writeFitsRow(const QString &path, int bits, const QByteArray &fields, const QByteArray &pixels) {
    const auto width = pixels.size() / (std::abs(bits) / 8);
    const auto header = card("SIMPLE", "T") + card("BITPIX", QByteArray::number(bits)) + card("NAXIS", "2") +
                        card("NAXIS1", QByteArray::number(width)) + card("NAXIS2", "1") + fields + "END";
    writeFile(path, header.leftJustified(2880) + pixels.leftJustified(2880, '\0'));
}

void testFitsScaling(const QDir &root) {
    const auto path = root.filePath("scaled.fit");
    const auto codes = QByteArray::fromHex("8000c00000007fff");
    writeFitsRow(path, 16, {}, codes);
    expect(astro::load(path).rawMax == 65535, "unscaled 16-bit convention changed");
    for (bool reverse : {false, true}) {
        const auto fields = card("BSCALE", reverse ? "-1D-5" : "1D-5") +
                            card("BZERO", reverse ? "0.32767" : "0.32768");
        writeFitsRow(path, 16, fields, codes);
        auto data = astro::load(path);
        expect(std::abs(data.rawMax - .65535) < 1e-10, "FITS physical upper bound");
        astro::Image image;
        data.frames[0].raw.convertTo(image.planes.emplace_back(), CV_32F, 1. / data.rawMax);
        const auto file = root.filePath("scaled.tif");
        astro::saveImage(file, image);
        const auto strip = readFile(file).right(8);
        const int samples[]{0, 16384, 32768, 65535};
        for (int i = 0; i < 4; ++i)
            expect(qFromLittleEndian<quint16>(strip.constData() + 2 * i) ==
                       (reverse ? 65535 - samples[i] : samples[i]),
                   "scaled FITS lost tonal range in TIFF");
    }
    writeFitsRow(path, 8, card("BSCALE", "-0.01") + card("BZERO", "2.55"), QByteArray::fromHex("00ff"));
    expect(astro::load(path).rawMax == 2.55, "FITS negative 8-bit scale");
}

void testScaledLunarExport(const QDir &root) {
    QDir dir(root.filePath("scaled-lunar"));
    expect(dir.mkpath("."), "mkdir");
    const auto header = card("SIMPLE", "T") + card("BITPIX", "16") + card("NAXIS", "2") +
                        card("NAXIS1", "96") + card("NAXIS2", "96") +
                        card("BZERO", "0.32768") + card("BSCALE", "1D-5") + "END";
    for (int k = 0; k < 5; ++k) {
        QByteArray pixels(96 * 96 * 2, Qt::Uninitialized);
        for (int y = 0; y < 96; ++y)
            for (int x = 0; x < 96; ++x) {
                const int col = (x - k + 96) % 96;
                const double signal = 15000 * std::sin(.17 * col + .11 * y) +
                                      14000 * std::cos(.13 * col - .09 * y);
                qToBigEndian<qint16>(qint16(signal), pixels.data() + 2 * (y * 96 + x));
            }
        writeFile(dir.filePath(QString::number(k) + ".fit"),
                  header.leftJustified(2880) + pixels.leftJustified(7 * 2880, '\0'));
    }
    astro::Settings s;
    s.pattern.clear();
    s.keep = 1;
    auto data = astro::load(dir.path());
    astro::extract(data, s);
    auto a = astro::align(data, s);
    const auto result = astro::project(data, a, astro::select(data, a, s), s);
    const auto file = root.filePath("lunar.tif");
    astro::saveImage(file, result);
    const auto pixels = readFile(file).right(192 * 192 * 2);
    std::vector<bool> levels(65536);
    for (int i = 0; i < pixels.size(); i += 2)
        levels[qFromLittleEndian<quint16>(pixels.constData() + i)] = true;
    expect(std::count(levels.begin(), levels.end(), true) > 10000, "Scaled lunar TIFF lost dynamic range");
}

void testInvalidFitsPixels(const QDir &root) {
    QDir dir(root.filePath("invalid"));
    expect(dir.mkpath("."), "mkdir");
    writeFitsRow(dir.filePath("nan.fit"), -32, card("DATAMAX", "999"), QByteArray::fromHex("7fc00000"));
    try {
        astro::load(dir.path());
        throw std::logic_error("all-invalid FITS accepted");
    } catch (const astro::NoFitsFrames &e) {
        const auto message = QString::fromUtf8(e.what());
        expect(message.contains("nan.fit") && message.contains("NaN"), "missing bad FITS filename or reason");
    }
    writeFitsRow(dir.filePath("inf.fit"), -32, {}, QByteArray::fromHex("7f800000"));
    writeFitsRow(dir.filePath("valid.fit"), -32, {}, QByteArray::fromHex("40000000"));
    const auto data = astro::load(dir.path());
    expect(data.frames.size() == 1 && data.frames[0].name == "valid.fit" && data.rawMax == 2. &&
               data.skippedFiles.size() == 2,
           "invalid FITS pixels or DATAMAX leaked into the sequence");
    const auto path = root.filePath("blank.fit");
    for (bool scaled : {false, true}) {
        const auto fields = card("BLANK", "-32768") + (scaled ? card("BZERO", "32768") : QByteArray());
        writeFitsRow(path, 16, fields, QByteArray::fromHex("00008000"));
        try {
            astro::load(path);
            throw std::logic_error("FITS BLANK accepted");
        } catch (const astro::NoFitsFrames &e) {
            expect(QString::fromUtf8(e.what()).contains("BLANK"), "BLANK not tested before scaling");
        }
    }
}

void testFitsGroups(const QDir &root) {
    QDir dir(root.filePath("groups"));
    expect(dir.mkpath("."), "mkdir");
    const auto rggb = card("BAYERPAT", "'RGGB'"), bggr = card("BAYERPAT", "'BGGR'");
    for (int i = 0; i < 8; ++i)
        writeFitsRow(dir.filePath(QString("a%1.fit").arg(i)), 8, i < 4 ? rggb : bggr, "1234");
    for (int i = 0; i < 7; ++i)
        writeFitsRow(dir.filePath(QString("b%1.fit").arg(i)), 8, i ? rggb : QByteArray(), "123456");
    auto data = astro::load(dir.path());
    expect(data.frames.size() == 7 && data.sensor.width == 6 && data.detectedPattern == "RGGB" &&
               data.skippedFiles.size() == 8,
           "FITS selection must count compatible Bayer frames including untagged ones");
    for (int i = 0; i < 4; ++i)
        writeFitsRow(dir.filePath(QString("b%1.fit").arg(i)), 8, card("BLANK", "49") + rggb, "123456");
    data = astro::load(dir.path());
    expect(data.frames.size() == 4 && data.sensor.width == 4 && data.detectedPattern == "RGGB" &&
               data.skippedFiles.size() == 11,
           "FITS group selection did not account for invalid samples");
}

void testFitsProvenance(const QDir &dir) {
    const auto path = dir.filePath("provenance.fit");
    astro::Image image;
    image.planes.emplace_back(2, 2, CV_32F, cv::Scalar(.25));
    astro::saveImage(path, image);
    const auto plain = readFile(path).first(2880);
    expect(plain.contains(card("SWCREATE", "'AstroDrizzle Studio'")) &&
               plain.contains(card("SWVER", "'" ASTRODRIZZLE_VERSION "'")) && !plain.contains("ROTMODE"),
           "FITS without settings must identify the writer without inventing rotation metadata");

    astro::Settings settings;
    settings.apSize = 128;
    settings.rotationMode = astro::RotationMode::Auto;
    astro::saveImage(path, image, settings);
    const auto automatic = readFile(path).first(2880);
    expect(automatic.contains(card("SWVER", "'" ASTRODRIZZLE_VERSION "'")) &&
               automatic.contains(card("DRZMODE", "'LUNAR'")) && automatic.contains(card("ROTMODE", "'AUTO'")) &&
               automatic.contains(card("APSIZE", QByteArray("128").rightJustified(20))),
           "FITS should retain automatic rotation at zero rate and the actual lunar AP size");

    settings.mode = astro::Mode::Planet;
    settings.rotationMode = astro::RotationMode::Manual;
    settings.rotationRate = -.157012345678;
    settings.epochOffset = 1.23456789;
    astro::saveImage(path, image, settings);
    const auto manual = readFile(path).first(2880);
    expect(manual.contains(card("DRZMODE", "'PLANET'")) && manual.contains(card("ROTMODE", "'MANUAL'")) &&
               !manual.contains("APSIZE"),
           "FITS should omit lunar AP metadata outside lunar mode");
    auto rotationCard = [&](const QByteArray &key, double value, const QByteArray &unit) {
        const auto i = manual.indexOf(key.leftJustified(8) + "= ");
        expect(i >= 0 && i % 80 == 0, "Misaligned or missing FITS rotation card");
        bool ok = false;
        const auto number = manual.mid(i + 10, 20).toDouble(&ok);
        expect(ok && std::abs(number - value) < 1.e-12 && manual.mid(i + 30, 50).contains(unit),
               "FITS rotation parameters lost sign, precision or units");
    };
    rotationCard("ROTRATE", settings.rotationRate, "[deg/min]");
    rotationCard("ROTOFF", settings.epochOffset, "[deg]");
}

void testOutputs(const QDir &dir) {
    astro::Image image;
    image.detailFrames = 3;
    for (int c = 0; c < 3; c++) {
        cv::Mat plane(9, 13, CV_32F);
        for (int y = 0; y < 9; ++y)
            for (int x = 0; x < 13; ++x)
                plane.at<float>(y, x) = float(y * 13 + x + c * 9) / 147.f;
        image.planes.push_back(plane);
    }
    auto fits = dir.filePath("rgb.fit"), tiff = dir.filePath("rgb.tif"), png = dir.filePath("rgb.png");
    astro::Settings settings;
    astro::DisplayOptions display;
    display.stretch = "none";
    astro::saveImage(fits, image, settings, display);
    astro::saveImage(tiff, image, settings, display);
    astro::saveImage(png, image, settings, display);
    auto cube = readFile(fits), strip = readFile(tiff);
    expect(cube.first(2880).contains("SWCREATE") && cube.size() % 2880 == 0, "FITS provenance or padding");
    expect(cube.first(2880).contains("DRZDET  =                    3"), "FITS detail-fusion metadata");
    expect(strip.startsWith("II"), "TIFF endian");
    quint32 start = 0;
    const int n = qFromLittleEndian<quint16>(strip.constData() + 8);
    for (int k = 0; k < n; k++)
        if (qFromLittleEndian<quint16>(strip.constData() + 10 + k * 12) == 273)
            start = qFromLittleEndian<quint32>(strip.constData() + 18 + k * 12);
    expect(start > 0, "TIFF strip missing");
    QImage preview(png);
    expect(preview.size() == QSize(13, 9), "PNG size");
    for (int y = 0; y < 9; y++)
        for (int x = 0; x < 13; x++) {
            const auto color = preview.pixelColor(x, y);
            int levels[] = {color.red(), color.green(), color.blue()};
            for (int c = 0; c < 3; c++) {
                float value = image.planes[c].at<float>(y, x);
                auto bits =
                    qFromBigEndian<quint32>(cube.constData() + 2880 + 4 * ((c * 9 + 8 - y) * 13 + x));
                float decoded;
                std::memcpy(&decoded, &bits, 4);
                expect(value == decoded, "FITS float sample or plane order");
                auto integer =
                    qFromLittleEndian<quint16>(strip.constData() + start + 2 * ((y * 13 + x) * 3 + c));
                expect(integer == std::nearbyint(value * 65535.f), "TIFF RGB16 value");
                expect(levels[c] == std::nearbyint(255.f * value), "PNG preview value");
            }
        }
    // Changing only preview gains affects PNG but must leave both linear formats intact.
    display.gains = {1.25f, 1.f, .75f};
    for (const auto &file : {fits, tiff, png})
        astro::saveImage(file, image, settings, display);
    expect(readFile(fits) == cube && readFile(tiff) == strip, "Preview gains leaked into linear output");
    const auto corrected = QImage(png).pixelColor(6, 4);
    const auto raw = preview.pixelColor(6, 4);
    expect(corrected.red() > raw.red() && corrected.green() == raw.green() && corrected.blue() < raw.blue(),
           "PNG did not follow the preview gains");
    display.gains = {1.f, 1.f, 1.f};
    writeFile(fits, "previous completed image");
    try {
        astro::saveImage(fits, image, settings, display, [](int pct, const QString &) {
            if (pct == 99)
                throw std::runtime_error("cancel requested");
        });
        throw std::logic_error("Export ignored cancellation");
    } catch (const std::runtime_error &) {
    }
    expect(readFile(fits) == "previous completed image", "Cancelled export replaced existing content");
    // Exercise a partial final export block and the transition to the next plane.
    astro::Image tall;
    constexpr int w = 1024, h = 131;
    for (int c = 0; c < 3; ++c) {
        cv::Mat plane(h, w, CV_32F);
        for (int y = 0; y < h; ++y)
            plane.row(y).setTo(float(1000 * c + y));
        tall.planes.push_back(plane);
    }
    astro::saveImage(fits, tall);
    const auto blocks = readFile(fits);
    expect(blocks.size() >= 2880 + 3 * h * w * 4, "Truncated multi-block FITS export");
    for (int c = 0; c < 3; ++c)
        for (int row : {0, 127, 128, h - 1}) {
            quint32 bits = qFromBigEndian<quint32>(blocks.constData() + 2880 + 4 * w * (c * h + row));
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            expect(value == float(1000 * c + h - 1 - row), "FITS row missing across an export block");
        }
}

void testSpill(const QDir &dir) {
    constexpr qint64 mib = 1LL << 20;
    astro::io::requireCacheSpace(dir.path(), 23880 * mib, 24392 * mib);
    for (qint64 free : {-1LL, 20379LL * mib}) {
        try {
            astro::io::requireCacheSpace(dir.path(), 23880 * mib, free);
            throw std::logic_error("Unknown or insufficient free space accepted");
        } catch (const astro::FrameCacheError &e) {
            const auto msg = QString::fromUtf8(e.what());
            expect(msg.contains(free < 0 ? "无法确认" : "4013 MiB"), "Incorrect cache warning or deficit");
        }
    }
    astro::Sequence seq;
    seq.sensor = cv::Size(4, 4);
    auto append = [&](astro::io::FrameSink &sink, uchar value) {
        astro::Frame f;
        f.raw = cv::Mat(seq.sensor, CV_8U, cv::Scalar(value));
        sink.append(std::move(f));
    };
    // A missing custom volume must not redirect data to the system drive.
    try {
        const auto missing = dir.filePath("missing-cache");
        astro::io::FrameSink sink(seq, 2, {}, {missing, 16});
        append(sink, 0);
        throw std::logic_error("Missing cache directory silently fell back to system temp");
    } catch (const astro::FrameCacheError &e) {
        expect(QString::fromUtf8(e.what()).contains("missing-cache"), "Cache failure omitted the path");
    }
    // Scale the RAM budget down to 16-byte frames; both sides of the
    // 47/48 boundary follow the same integer test as 4096 x 3072 x 2.
    for (int estimate : {1, 47, 48}) {
        seq.frames.clear();
        astro::io::FrameSink sink(seq, estimate, {}, {{}, 47 * 16});
        for (int i = 0; i < 47; ++i)
            append(sink, uchar(i));
        expect(seq.frames.front().raw.empty() == (estimate == 48), "Wrong predicted spill boundary");
        if (estimate != 48)
            append(sink, 47);
        sink.finish();
        expect(seq.storage && seq.frames.front().raw.at<uchar>(0, 0) == 0 &&
                   seq.frames.back().raw.at<uchar>(2, 2) == seq.frames.size() - 1,
               "Late spill or short recording lost a cached frame");
        seq = {};
        seq.sensor = {4, 4};
    }
    cv::Mat detached;
    QString cache;
    {
        int estimates = 0;
        astro::io::FrameSink sink(seq, 2, {}, {dir.path(), 20, [&](qint64 required, qint64 free) {
            ++estimates;
            expect(required == 32 && free >= astro::frameCacheReserve + 32, "Incorrect cache estimate");
        }});
        append(sink, 11);
        append(sink, 13);
        sink.finish();
        expect(seq.storage && seq.cacheBytes == 32 && estimates == 1, "Expected disk-backed frames");
        cache = std::static_pointer_cast<QTemporaryFile>(seq.storage)->fileName();
        expect(QFileInfo(cache).absoluteDir() == dir, "Unexpected spool location");
        detached = seq.frames[1].raw(cv::Rect(1, 1, 2, 2));
    }
    seq = {};
    expect(QFile::exists(cache) && detached.at<uchar>(1, 1) == 13, "Released mapping while ROI in use");
    detached.release();
    expect(!QFile::exists(cache), "Mapping survived last reference");
    // Force the real spool path on the very first decoded frame. A cancellation
    // before finish() must not leave a temporary recording on disk.
    seq.sensor = cv::Size(4, 4);
    auto cacheNames = [&] { return dir.entryList({"astrodrizzle-*.raw"}, QDir::Files | QDir::Hidden); };
    const auto before = cacheNames();
    // Exaggerate only the header count. A single 16-byte frame suffices to
    // verify that preflight happens before any cache payload is written.
    try {
        astro::Sequence large;
        large.sensor = seq.sensor;
        astro::io::FrameSink sink(large, std::numeric_limits<qint64>::max() / 16, {}, {dir.path(), 20});
        append(sink, 19);
        throw std::logic_error("unavailable cache space was not detected");
    } catch (const std::runtime_error &e) {
        const auto error = QString::fromUtf8(e.what());
        expect(error.contains("MiB") && error.contains(QDir::toNativeSeparators(dir.absolutePath())),
               "Missing space requirement or wrong cache directory");
    }
    expect(cacheNames() == before, "preflight failure left a cache file");
    try {
        std::atomic_bool stop{false};
        astro::io::FrameSink sink(seq, 100, {&stop}, {dir.path(), 20});
        append(sink, 21);
        expect(seq.frames[0].raw.empty(), "Large sequence was first buffered in RAM");
        stop = true;
        append(sink, 22);
        throw std::logic_error("Cancelled import still wrote to the spool");
    } catch (const astro::io::LoadCancelled &) {
        expect(seq.frames.size() == 1, "Cancelled frame appended");
    }
    expect(cacheNames() == before, "Cancelled import left staging data");
}
} // namespace

int main(int argc, char **argv) {
    QCoreApplication app(argc, argv);
    try {
        QTemporaryDir work;
        expect(work.isValid(), "Could not create temporary directory");
        QDir dir(work.path());
        qputenv("TMPDIR", QFile::encodeName(work.path()));
        qputenv("TEMP", QFile::encodeName(work.path()));
        qputenv("TMP", QFile::encodeName(work.path()));
        testPalettedAvi(dir, 4, false);
        testPalettedAvi(dir, 4, true);
        testPalettedAvi(dir, 3, false);
        testSer(dir);
        testFits(dir);
        testFitsScaling(dir);
        testScaledLunarExport(dir);
        testInvalidFitsPixels(dir);
        testFitsGroups(dir);
        testFitsProvenance(dir);
        testOutputs(dir);
        testSpill(QDir(dir.filePath(QStringLiteral("用户 帧缓存"))));
        std::cout << "AVI, SER, FITS, linear export, cancellation and mapped lifetime checks passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
