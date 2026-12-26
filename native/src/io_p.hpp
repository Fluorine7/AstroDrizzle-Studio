#pragma once
#include "astro.hpp"
#include <QFile>
#include <QTemporaryFile>
#include <limits>
#include <stdexcept>

namespace astro::io {
// A cancellation must bypass the per-file runtime_error handler for bad FITS.
struct LoadCancelled : std::exception {
    const char *what() const noexcept override { return "Import cancelled"; }
};
struct StopToken {
    const std::atomic_bool *flag = nullptr;
    bool requested() const noexcept { return flag && flag->load(std::memory_order_relaxed); }
    void check() const {
        if (requested())
            throw LoadCancelled{};
    }
};
[[noreturn]] inline void fail(const QString &message) { throw std::runtime_error(message.toStdString()); }
inline QString videoFrameName(qsizetype index) {
    return QString("f%1").arg(index + 1, 5, 10, QLatin1Char('0'));
}
inline qint64 checkedSize(qint64 count, qint64 bytes) {
    if (count <= 0 || bytes <= 0 || count > std::numeric_limits<qint64>::max() / bytes)
        fail(QStringLiteral("图像尺寸或帧数超出范围"));
    return count * bytes;
}
inline void writeAll(QIODevice &file, const char *data, qint64 length) {
    if (length && file.write(data, length) != length)
        fail(QStringLiteral("写入文件失败：") + file.errorString());
}
// Decoded videos and scaled/endian-converted FITS can exceed RAM. Buffer small
// runs in typed Mats, then spill to a private mapping with the same layout.
void requireCacheSpace(const QString &path, qint64 required, qint64 available);
class FrameSink {
  public:
    explicit FrameSink(Sequence &sequence, qint64 estimatedFrames = 0, StopToken stop = {},
                       const FrameCacheOptions &cache = {})
        : sequence(sequence), stop(stop), estimatedFrames(estimatedFrames), cache(cache) {}
    void append(Frame frame);
    void finish();

  private:
    void checkSpace(qint64 frameBytes);
    void spill(Frame &frame);
    Sequence &sequence;
    StopToken stop;
    qint64 estimatedFrames;
    FrameCacheOptions cache;
    qint64 stored = 0;
    qint64 expectedBytes = 0, bytesUntilCheck = 0;
    std::shared_ptr<QTemporaryFile> file;
    std::vector<std::pair<qint64, int>> layout;
};
Sequence readAvi(const QString &, const Progress &, StopToken, const FrameCacheOptions &);
} // namespace astro::io
