#include "io_p.hpp"
#include "image_io.hpp"
#include <QDateTime>
#include <QDir>
#include <QDirIterator>
#include <QFileInfo>
#include <QHash>
#include <QRegularExpression>
#include <QStorageInfo>
#include <QtEndian>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <tuple>

qint64 astro::frameCacheAvailable(const QString &directory) {
    const QDir dir(directory.isEmpty() ? QDir::tempPath() : directory);
    if (!dir.isAbsolute() || !dir.exists())
        return -1;
    const QStorageInfo volume(dir.absolutePath());
    return volume.isValid() && volume.isReady() ? volume.bytesAvailable() : -1;
}

namespace astro::io {

// Retain the QFile even if a preview or worker holds just an ROI of the mapped
// Mat after the originating Sequence is destroyed. The standard Mat allocator
// releases its reference-counted descriptor but does not free user storage.
static cv::Mat mappedPlane(cv::Size size, int type, uchar *address, std::shared_ptr<QFile> owner) {
    cv::Mat view(size, type, address);
    int dims[2] = {size.height, size.width};
    size_t strides[2] = {view.step[0], view.elemSize()};
    view.u = cv::Mat::getStdAllocator()->allocate(2, dims, type, address, strides, cv::ACCESS_READ,
                                                  cv::USAGE_DEFAULT);
    view.u->allocatorContext = std::move(owner);
    view.addref();
    return view;
}

void requireCacheSpace(const QString &path, qint64 required, qint64 available) {
    constexpr qint64 mib = 1LL << 20;
    if (available < 0)
        throw FrameCacheError(QStringLiteral("无法确认 %1 的可用空间，已停止写入帧缓存。请检查磁盘连接或更换目录。")
                                  .arg(QDir::toNativeSeparators(path)));
    if (available - frameCacheReserve < required) {
        // The decoded size can approach INT64_MAX for an invalid video header.
        const quint64 missing = quint64(required) + frameCacheReserve - available;
        throw FrameCacheError(QStringLiteral("帧缓存目录 %1 空间不足。还需写入 %2 MiB，可用 %3 MiB，"
                                             "预留 %4 MiB 后还差 %5 MiB。")
                                  .arg(QDir::toNativeSeparators(path))
                                  .arg(1 + (required - 1) / mib)
                                  .arg(available / mib)
                                  .arg(frameCacheReserve / mib)
                                  .arg(1 + (missing - 1) / mib));
    }
}

void FrameSink::checkSpace(qint64 frameBytes) {
    if (frameBytes > bytesUntilCheck) {
        const QString path = QFileInfo(file->fileName()).absolutePath();
        const qint64 available = frameCacheAvailable(path);
        const qint64 required = std::max(frameBytes, expectedBytes - file->pos());
        requireCacheSpace(path, required, available);
        if (file->pos() == 0 && cache.onSpill)
            cache.onSpill(required, available);
        bytesUntilCheck = std::min<qint64>(64LL << 20, available - frameCacheReserve);
    }
    bytesUntilCheck -= frameBytes;
}

void FrameSink::spill(Frame &frame) {
    stop.check();
    const cv::Mat &mat = frame.raw;
    const qint64 rowBytes = checkedSize(mat.cols, mat.elemSize());
    const qint64 frameBytes = checkedSize(mat.rows, rowBytes);
    checkSpace(frameBytes);
    layout.emplace_back(file->pos(), mat.type());
    auto write = [&](const char *data, qint64 bytes) {
        if (file->write(data, bytes) != bytes)
            throw FrameCacheError(QStringLiteral("写入帧缓存失败：") + file->errorString());
    };
    if (mat.isContinuous()) {
        constexpr qint64 chunk = 4LL << 20;
        for (qint64 offset = 0; offset < frameBytes; offset += chunk) {
            stop.check();
            write(reinterpret_cast<const char *>(mat.data) + offset, std::min(chunk, frameBytes - offset));
        }
    } else {
        for (int y = 0; y < mat.rows; ++y) {
            stop.check();
            write(mat.ptr<char>(y), rowBytes);
        }
    }
    frame.raw.release();
}

void FrameSink::append(Frame frame) {
    stop.check();
    if (frame.raw.empty() || frame.raw.size() != sequence.sensor)
        fail(QStringLiteral("帧尺寸与序列不一致"));
    const qint64 bytes = checkedSize(frame.raw.total(), frame.raw.elemSize());
    if (!file && (bytes > cache.memoryLimit - stored || estimatedFrames > cache.memoryLimit / bytes)) {
        // Estimate with decoded storage, including promoted FITS doubles.
        expectedBytes = stored + bytes;
        if (estimatedFrames > 0)
            expectedBytes = std::max(expectedBytes, checkedSize(estimatedFrames, bytes));
        const QDir dir = cache.directory.isEmpty() ? QDir::temp() : QDir(cache.directory);
        const auto path = QDir::toNativeSeparators(dir.path());
        if (!dir.isAbsolute() || !dir.exists())
            throw FrameCacheError(QStringLiteral("帧缓存目录不可用：%1。请检查磁盘连接或重新选择目录。").arg(path));
        file = std::make_shared<QTemporaryFile>(dir.filePath("astrodrizzle-XXXXXX.raw"));
        if (!file->open())
            throw FrameCacheError(QStringLiteral("无法在 %1 创建帧缓存。%2").arg(path, file->errorString()));
        for (auto &old : sequence.frames)
            spill(old);
    }
    if (file)
        spill(frame);
    else
        stored += bytes;
    sequence.frames.push_back(std::move(frame));
}

void FrameSink::finish() {
    stop.check();
    if (!file)
        return;
    if (!file->flush())
        throw FrameCacheError(QStringLiteral("写入帧缓存失败：") + file->errorString());
    auto mapped = file->map(0, file->size());
    if (!mapped)
        throw FrameCacheError(QStringLiteral("无法映射临时帧文件：") + file->errorString());
    sequence.cacheBytes = file->size();
    sequence.storage = file;
    for (size_t i = 0; i < layout.size(); ++i) {
        stop.check();
        auto [offset, type] = layout[i];
        sequence.frames[i].raw = mappedPlane(sequence.sensor, type, mapped + offset, file);
    }
}

static Sequence readSer(const QString &path, const Progress &observer, StopToken stop,
                        const FrameCacheOptions &cache) {
    auto file = std::make_shared<QFile>(path);
    if (!file->open(QIODevice::ReadOnly))
        fail(file->errorString());
    const auto header = file->read(178);
    if (header.size() != 178 || !header.startsWith("LUCAM-RECORDER"))
        fail(QStringLiteral("SER 文件头无效或已截断"));
    auto field = [&](int offset) { return qFromLittleEndian<quint32>(header.constData() + offset); };
    const quint32 color = field(18), endian = field(22), width = field(26), height = field(30);
    const quint32 depth = field(34), count = field(38);
    if (endian > 1 || depth < 1 || depth > 16 || count < 1 || width > INT_MAX || height > INT_MAX ||
        !width || !height)
        fail(QStringLiteral("SER 文件头的字节序、尺寸、位深或帧数无效"));
    static const std::array<std::string, 4> patterns{"RGGB", "GRBG", "GBRG", "BGGR"};
    if (color && (color < 8 || color > 11))
        fail(QStringLiteral("只支持未 Debayer 的原始 Bayer/Mono SER"));
    const int bytes = depth > 8 ? 2 : 1;
    const qint64 perFrame = checkedSize(checkedSize(width, height), bytes);
    const qint64 total = checkedSize(count, perFrame);
    if (total > file->size() - 178)
        fail(QStringLiteral("SER 像元数据已截断"));
    const qint64 trailer = 178 + total;
    const bool hasTimes = file->size() - trailer >= qint64(count) * 8;
    // A read-only view needs no copy-on-write commit reservation on Windows.
    uchar *mapped = file->map(0, hasTimes ? trailer + qint64(count) * 8 : trailer);
    if (!mapped)
        fail(QStringLiteral("无法映射 SER：") + file->errorString());
    Sequence sequence;
    sequence.sensor = cv::Size(int(width), int(height));
    sequence.rawMax = (1u << depth) - 1;
    if (color)
        sequence.detectedPattern = patterns[color - 8];
    sequence.frames.reserve(count);
    const bool swap = bytes == 2 && (bool(endian) != (Q_BYTE_ORDER == Q_BIG_ENDIAN));
    FrameSink sink(sequence, count, stop, cache);
    const quint64 firstTick = hasTimes ? qFromLittleEndian<quint64>(mapped + trailer) : 0;
    for (quint32 i = 0; i < count; ++i) {
        stop.check();
        auto data = mapped + 178 + qint64(i) * perFrame;
        Frame frame;
        frame.name = videoFrameName(i);
        if (hasTimes) {
            auto tick = qFromLittleEndian<quint64>(mapped + trailer + qint64(i) * 8);
            frame.seconds =
                (tick >= firstTick ? double(tick - firstTick) : -double(firstTick - tick)) * 1e-7;
        } else
            frame.seconds = double(i) / 30;
        if (swap) {
            frame.raw.create(sequence.sensor, CV_16U);
            qbswap<2>(data, qint64(width) * height, frame.raw.data);
            sink.append(std::move(frame));
        } else {
            frame.raw = mappedPlane(sequence.sensor, bytes == 2 ? CV_16U : CV_8U, data, file);
            sequence.frames.push_back(std::move(frame));
        }
        if (!(i % 32) || i + 1 == count)
            report(observer, int(100LL * (i + 1) / count), QStringLiteral("读取 SER"));
    }
    if (swap)
        sink.finish();
    else
        sequence.storage = std::move(file);
    return sequence;
}

using Header = QHash<QByteArray, QByteArray>;
using Layout = std::tuple<int, int, int, double, double>;
struct FitsFile {
    QString path;
    Header header;
    qint64 offset;
    Layout layout;
    QByteArray pattern;
    QString error;
};

static double fitsNumber(QByteArray text) {
    bool ok;
    const double value = text.toUpper().replace('D', 'E').trimmed().toDouble(&ok);
    if (!ok || !std::isfinite(value))
        fail(QStringLiteral("FITS 数值无效"));
    return value;
}

static std::optional<FitsFile> inspectFits(const QString &path, StopToken stop) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        fail(file.errorString());
    Header header;
    bool ended = false;
    while (!ended) {
        stop.check();
        auto block = file.read(2880);
        if (block.size() != 2880)
            fail(QStringLiteral("FITS 文件头已截断"));
        for (int pos = 0; pos < 2880; pos += 80) {
            auto key = block.mid(pos, 8).trimmed();
            if (key == "END") {
                ended = true;
                break;
            }
            if (block[pos + 8] != '=')
                continue;
            auto value = block.mid(pos + 10, 70).trimmed();
            if (value.startsWith('\'')) {
                value = value.mid(1);
                value = value.first(value.indexOf('\'') < 0 ? value.size() : value.indexOf('\'')).trimmed();
            } else {
                const auto slash = value.indexOf('/');
                if (slash >= 0)
                    value.truncate(slash);
                value = value.trimmed();
            }
            header.insert(key, value);
        }
    }
    if (header.value("SWCREATE") == "AstroDrizzle Studio")
        return std::nullopt;
    const int w = header.value("NAXIS1").toInt(), h = header.value("NAXIS2").toInt();
    const int bitpix = header.value("BITPIX").toInt();
    if (header.value("NAXIS").toInt() != 2 || w < 1 || h < 1 ||
        (bitpix != 8 && bitpix != 16 && bitpix != 32 && bitpix != -32))
        fail(QStringLiteral("FITS 的维度或 BITPIX 不受支持"));
    const double zero = fitsNumber(header.value("BZERO", "0"));
    const double scale = fitsNumber(header.value("BSCALE", "1"));
    if (scale == 0)
        fail(QStringLiteral("FITS 像素标度为零"));
    if (checkedSize(checkedSize(w, h), std::abs(bitpix) / 8) > file.size() - file.pos())
        fail(QStringLiteral("FITS 像元数据已截断"));
    QByteArray pattern = header.value("BAYERPAT").toUpper();
    if (pattern != "RGGB" && pattern != "GRBG" && pattern != "BGGR" && pattern != "GBRG")
        pattern.clear();
    return FitsFile{path, header, file.pos(), {w, h, bitpix, zero, scale}, pattern, {}};
}

static double fitsTime(QString text) {
    // QDateTime stores milliseconds. Decode the fractional part separately to
    // retain sub-millisecond timing for field derotation.
    static const QRegularExpression iso(
        R"(^([0-9]{4}-[0-9]{2}-[0-9]{2})[Tt ]([0-9]{2}:[0-9]{2}:[0-9]{2})(?:[.,]([0-9]+))?([Zz]|[+-][0-9]{2}:?[0-9]{2})?$)");
    auto match = iso.match(text.trimmed());
    if (!match.hasMatch())
        return std::numeric_limits<double>::quiet_NaN();
    QString zone = match.captured(4).toUpper();
    if (zone.isEmpty())
        zone = "Z";
    if (zone.size() == 5)
        zone.insert(3, ':');
    const auto instant =
        QDateTime::fromString(match.captured(1) + "T" + match.captured(2) + zone, Qt::ISODate);
    if (!instant.isValid())
        return std::numeric_limits<double>::quiet_NaN();
    return double(instant.toSecsSinceEpoch()) + ("0." + match.captured(3)).toDouble();
}

static void relativeTimes(std::vector<Frame> &frames) {
    std::vector<size_t> observed;
    for (size_t i = 0; i < frames.size(); ++i)
        if (std::isfinite(frames[i].seconds))
            observed.push_back(i);
    if (observed.empty()) {
        for (size_t i = 0; i < frames.size(); ++i)
            frames[i].seconds = double(i) / 30;
        return;
    }
    const auto first = observed.front(), last = observed.back();
    const double start = frames[first].seconds;
    for (auto i : observed)
        frames[i].seconds -= start;
    std::vector<double> periods;
    for (size_t j = 1; j < observed.size(); ++j) {
        const auto a = observed[j - 1], b = observed[j];
        double slope = (frames[b].seconds - frames[a].seconds) / double(b - a);
        if (slope > 0)
            periods.push_back(slope);
        for (size_t i = a + 1; i < b; ++i)
            frames[i].seconds = frames[a].seconds + double(i - a) * slope;
    }
    std::sort(periods.begin(), periods.end());
    const double period =
        periods.empty() ? 1. / 30 : (periods[periods.size() / 2] + periods[(periods.size() - 1) / 2]) / 2;
    for (size_t i = 0; i < first; ++i)
        frames[i].seconds = -double(first - i) * period;
    for (size_t i = last + 1; i < frames.size(); ++i)
        frames[i].seconds = frames[last].seconds + double(i - last) * period;
    const double zero = frames.front().seconds;
    for (auto &frame : frames)
        frame.seconds -= zero;
}

static Frame readFitsFrame(const FitsFile &src, StopToken stop) {
    stop.check();
    auto [w, h, bitpix, zero, scale] = src.layout;
    QFile file(src.path);
    if (!file.open(QIODevice::ReadOnly) || !file.seek(src.offset))
        fail(file.errorString());
    Frame out;
    out.name = QFileInfo(src.path).fileName();
    out.seconds = fitsTime(QString::fromLatin1(src.header.value("DATE-OBS")));
    // BLANK is an integer *storage* code, before applying BZERO/BSCALE.
    std::optional<qint64> blank;
    if (bitpix > 0 && src.header.contains("BLANK")) {
        bool ok;
        blank = src.header.value("BLANK").toLongLong(&ok);
        const qint64 low = bitpix == 8 ? 0 : -(1LL << (bitpix - 1));
        const qint64 high = bitpix == 8 ? 255 : (1LL << (bitpix - 1)) - 1;
        if (!ok || *blank < low || *blank > high)
            fail(QStringLiteral("FITS BLANK 标记无效"));
    }
    const bool isU16 = bitpix == 16 && zero == 32768 && scale == 1;
    int type = isU16                       ? CV_16U
               : (zero != 0 || scale != 1) ? CV_64F
               : bitpix == 8               ? CV_8U
               : bitpix == 16              ? CV_16S
               : bitpix == 32              ? CV_32S
                                           : CV_32F;
    out.raw.create(h, w, type);
    const bool top = src.header.value("ROWORDER").toUpper() == "TOP-DOWN";
    const int bpp = std::abs(bitpix) / 8;
    const qint64 bytes = checkedSize(w, bpp);
    QByteArray buf(bytes, Qt::Uninitialized);
    for (int i = 0; i < h; ++i) {
        if (i % 64 == 0)
            stop.check();
        if (file.read(buf.data(), bytes) != bytes)
            fail(QStringLiteral("读取帧失败：") + out.name);
        auto dest = out.raw.ptr(top ? i : h - 1 - i);
        const char *source = buf.constData();
        if (isU16 || (zero == 0 && scale == 1)) {
            if (bpp == 1)
                std::memcpy(dest, source, bytes);
            else if (bpp == 2)
                qFromBigEndian<quint16>(source, w, dest);
            else
                qFromBigEndian<quint32>(source, w, dest);
            if (bitpix == -32) {
                const auto *row = reinterpret_cast<const float *>(dest);
                if (std::any_of(row, row + w, [](float v) { return !std::isfinite(v); }))
                    fail(QStringLiteral("FITS 像素含 NaN 或无穷大"));
            } else if (blank) {
                const auto containsBlank = [width = w, code = *blank](const auto *row) {
                    return std::find(row, row + width, code) != row + width;
                };
                if (bitpix == 8    ? containsBlank(dest)
                    : bitpix == 16 ? containsBlank(reinterpret_cast<const qint16 *>(dest))
                                   : containsBlank(reinterpret_cast<const qint32 *>(dest)))
                    fail(QStringLiteral("FITS 含 BLANK 缺失像素"));
            }
            if (isU16) {
                // BITPIX=16, BZERO=32768 maps signed to unsigned exactly.
                auto *row = reinterpret_cast<quint16 *>(dest);
                for (int x = 0; x < w; ++x)
                    row[x] ^= 0x8000;
            }
            continue;
        }
        for (int x = 0; x < w; ++x) {
            double value;
            if (bitpix == 8)
                value = static_cast<uchar>(source[x]);
            else if (bitpix == 16)
                value = qFromBigEndian<qint16>(source + x * 2LL);
            else if (bitpix == 32)
                value = qFromBigEndian<qint32>(source + x * 4LL);
            else {
                const quint32 bits = qFromBigEndian<quint32>(source + x * 4LL);
                float sample;
                std::memcpy(&sample, &bits, sizeof(sample));
                value = sample;
            }
            if (blank && value == *blank)
                fail(QStringLiteral("FITS 含 BLANK 缺失像素"));
            value = value * scale + zero;
            if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
                fail(QStringLiteral("FITS 像素含 NaN、无穷大或超出浮点范围"));
            reinterpret_cast<double *>(dest)[x] = value;
        }
    }
    return out;
}

static double defaultMax(const Layout &layout, double firstPeak) {
    const auto [w, h, bits, zero, scale] = layout;
    if (bits != 8 && bits != 16)
        return std::max(1., firstPeak);
    // Keep the historical full-depth scale for untransformed sensor ADUs.
    if (zero == 0 && scale == 1)
        return bits == 8 ? 255. : 65535.;
    // Normalize in the same physical units as readFitsFrame. The highest
    // physical sample is at the low code when BSCALE is negative.
    const double a = (bits == 8 ? 0. : -32768.) * scale + zero;
    const double b = (bits == 8 ? 255. : 32767.) * scale + zero;
    const double upper = std::max(a, b);
    return upper > 0 ? upper : -std::min(a, b);
}

struct FitsGroup {
    Layout layout;
    QByteArray pattern;
    int count = 0;
    bool accepts(const FitsFile &file) const {
        return file.error.isEmpty() && file.layout == layout &&
               (file.pattern.isEmpty() || file.pattern == pattern);
    }
};

static FitsGroup largestGroup(const std::vector<FitsFile> &files) {
    std::map<Layout, std::map<QByteArray, int>> counts;
    for (const auto &file : files)
        if (file.error.isEmpty())
            ++counts[file.layout][file.pattern];
    // Untagged frames fit any CFA of the same layout. Only count them once
    // per candidate group. Lexicographic file order breaks ties as before.
    FitsGroup chosen;
    for (const auto &file : files) {
        if (!file.error.isEmpty())
            continue;
        auto &patterns = counts.at(file.layout);
        int count = patterns.at(file.pattern);
        if (!file.pattern.isEmpty())
            count += patterns[QByteArray{}];
        if (count > chosen.count)
            chosen = {file.layout, file.pattern, count};
    }
    return chosen;
}

static Sequence readFits(const QString &path, const Progress &observer, StopToken stop,
                         const FrameCacheOptions &cache) {
    Sequence seq;
    QStringList paths;
    if (QFileInfo(path).isDir()) {
        QDirIterator files(QDir(path).absolutePath(), {"*.fit", "*.fits", "*.fts"}, QDir::Files);
        while (files.hasNext()) {
            stop.check();
            paths.push_back(files.next());
        }
        std::sort(paths.begin(), paths.end());
    } else
        paths.push_back(path);
    std::vector<FitsFile> candidates;
    for (qsizetype i = 0; i < paths.size(); ++i) {
        stop.check();
        try {
            auto info = inspectFits(paths[i], stop);
            if (info)
                candidates.push_back(std::move(*info));
        } catch (const std::runtime_error &e) {
            seq.skippedFiles << QFileInfo(paths[i]).fileName() + ": " + QString::fromUtf8(e.what());
        }
        if (!(i % 32))
            report(observer, int(10 * (i + 1) / paths.size()), QStringLiteral("检查 FITS 序列"));
    }
    if (candidates.empty())
        throw NoFitsFrames(
            (QStringLiteral("没有可用的原始 FITS 帧。") + seq.skippedFiles.value(0)).toStdString());
    auto oldExport = [](const FitsFile &c) {
        return QFileInfo(c.path).fileName().startsWith("AstroDrizzle_");
    };
    if (std::any_of(candidates.begin(), candidates.end(), [&](const FitsFile &c) { return !oldExport(c); }))
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(), oldExport), candidates.end());
    auto chosen = largestGroup(candidates);
    for (;;) {
        seq.detectedPattern = chosen.pattern.toStdString();
        seq.sensor = {std::get<0>(chosen.layout), std::get<1>(chosen.layout)};
        double maxADU = 0, firstPeak = 0;
        FrameSink sink(seq, chosen.count, stop, cache);
        int attempted = 0;
        for (auto &c : candidates) {
            if (!chosen.accepts(c))
                continue;
            report(observer, 10 + 90 * attempted++ / chosen.count, QStringLiteral("读取 FITS"));
            Frame frame;
            try {
                frame = readFitsFrame(c, stop);
            } catch (const std::runtime_error &e) {
                c.error = QString::fromUtf8(e.what());
                seq.skippedFiles << QFileInfo(c.path).fileName() + ": " + c.error;
                continue;
            }
            bool ok;
            const double declared = c.header.value("DATAMAX").toUpper().replace('D', 'E').toDouble(&ok);
            if (ok && std::isfinite(declared))
                maxADU = std::max(maxADU, declared);
            if (seq.frames.empty() && std::abs(std::get<2>(chosen.layout)) == 32 && maxADU <= 0)
                cv::minMaxLoc(frame.raw, nullptr, &firstPeak);
            sink.append(std::move(frame));
        }
        // A frame with invalid pixels can change the winning group. Re-evaluate
        // only after a rejection and discard any stale cache before retrying.
        if (int(seq.frames.size()) != chosen.count) {
            const auto next = largestGroup(candidates);
            if (!next.count)
                throw NoFitsFrames((QStringLiteral("没有可用的原始 FITS 帧。") +
                                    seq.skippedFiles.last()).toStdString());
            if (next.layout != chosen.layout || next.pattern != chosen.pattern) {
                chosen = next;
                seq.frames.clear();
                continue;
            }
        }
        seq.rawMax = maxADU > 0 ? maxADU : defaultMax(chosen.layout, firstPeak);
        sink.finish();
        break;
    }
    for (const auto &c : candidates)
        if (c.error.isEmpty() && !chosen.accepts(c))
            seq.skippedFiles << QFileInfo(c.path).fileName() +
                                    QStringLiteral("：尺寸、像素标度或拜耳阵型与主要序列不同");
    report(observer, 100, QStringLiteral("读取 FITS"));
    relativeTimes(seq.frames);
    return seq;
}
} // namespace astro::io

namespace astro {
Sequence load(const QString &path, const Progress &observer, const std::atomic_bool *flag,
              const FrameCacheOptions &cache) {
    io::StopToken stop{flag};
    stop.check();
    const auto info = QFileInfo(path);
    const auto suffix = info.suffix().toLower();
    if (info.isDir() || suffix == "fits" || suffix == "fit" || suffix == "fts")
        return io::readFits(path, observer, stop, cache);
    if (suffix == "ser")
        return io::readSer(path, observer, stop, cache);
    if (suffix == "avi")
        return io::readAvi(path, observer, stop, cache);
    io::fail(QStringLiteral("不支持的输入源：") + path);
}
} // namespace astro
