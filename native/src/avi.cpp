#include "io_p.hpp"
#include <QRegularExpression>
#include <QtEndian>
#include <algorithm>
#include <cmath>
#include <cstring>
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/error.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

namespace astro::io {
namespace {
struct Decoder {
    Decoder(const QString &path, StopToken stop) : file(path), stop(stop) {}
    QFile file;
    StopToken stop;
    AVFormatContext *input = nullptr;
    AVIOContext *io = nullptr;
    AVCodecContext *codec = nullptr;
    AVFrame *frame = nullptr;
    AVPacket *packet = nullptr;
    SwsContext *scaler = nullptr;
    ~Decoder() {
        sws_freeContext(scaler);
        av_frame_free(&frame);
        av_packet_free(&packet);
        avcodec_free_context(&codec);
        avformat_close_input(&input);
        if (io)
            av_freep(&io->buffer);
        avio_context_free(&io);
    }
};
void avCheck(int code, const QString &action) {
    if (code >= 0)
        return;
    char message[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(code, message, sizeof(message));
    fail(action + QStringLiteral("：") + QString::fromUtf8(message));
}
// FFmpeg can read many packets while probing, before the first frame callback.
// Return an error to C rather than throwing through the AVIO stack.
int interrupted(void *device) {
    return static_cast<Decoder *>(device)->stop.requested();
}
int readPacket(void *device, uint8_t *buf, int size) {
    if (interrupted(device))
        return AVERROR_EXIT;
    const auto count = static_cast<Decoder *>(device)->file.read(reinterpret_cast<char *>(buf), size);
    return count > 0 ? int(count) : count == 0 ? AVERROR_EOF : AVERROR(EIO);
}
int64_t seekPacket(void *device, int64_t offset, int flags) {
    if (interrupted(device))
        return AVERROR_EXIT;
    auto file = &static_cast<Decoder *>(device)->file;
    switch (flags & ~AVSEEK_FORCE) {
    case AVSEEK_SIZE:
        return file->size();
    case SEEK_SET:
        break;
    case SEEK_CUR:
        offset += file->pos();
        break;
    case SEEK_END:
        offset += file->size();
        break;
    default:
        return AVERROR(EINVAL);
    }
    return file->seek(offset) ? offset : AVERROR(EIO);
}
bool grayPalette(const uint8_t *palette) {
    if (!palette)
        fail(QStringLiteral("AVI 调色板缺失"));
    for (int c = 0; c < 256; ++c) {
        quint32 color;
        std::memcpy(&color, palette + 4 * c, 4);
        if (((color >> 16) & 255) != ((color >> 8) & 255) || ((color >> 8) & 255) != (color & 255))
            return false;
    }
    return true;
}
struct Pixels {
    AVPixelFormat format = AV_PIX_FMT_NONE;
    bool raw = false, paletted = false, color = false, bigEndian = false;
    int depth = 0;
    std::string pattern;
};
Pixels describe(const AVFrame *frame) {
    Pixels info;
    info.format = static_cast<AVPixelFormat>(frame->format);
    const auto desc = av_pix_fmt_desc_get(info.format);
    if (!desc || !desc->name)
        fail(QStringLiteral("AVI 像素格式未知"));
    const QString name = QString::fromLatin1(desc->name);
    static const QRegularExpression bayer(R"(^bayer_(rggb|grbg|gbrg|bggr)(8|16(?:be|le))$)");
    static const QRegularExpression gray(R"(^gray(?:8|(?:9|10|12|14|16)(?:be|le))?$)");
    const auto match = bayer.match(name);
    info.raw = match.hasMatch() || gray.match(name).hasMatch();
    info.paletted = info.format == AV_PIX_FMT_PAL8;
    info.color = !info.raw && (!info.paletted || !grayPalette(frame->data[1]));
    info.bigEndian = (desc->flags & AV_PIX_FMT_FLAG_BE) != 0;
    if (match.hasMatch()) {
        info.pattern = match.captured(1).toUpper().toStdString();
        info.depth = match.captured(2) == "8" ? 8 : 16;
    } else if (info.paletted)
        info.depth = 8;
    else {
        for (int i = 0; i < desc->nb_components; i++)
            info.depth = std::max(info.depth, desc->comp[i].depth);
        if (!info.raw)
            info.depth = info.depth > 8 ? 16 : 8;
    }
    return info;
}
cv::Mat unpack(Decoder &d, const Pixels &info) {
    const auto f = d.frame;
    const int type = CV_MAKETYPE(info.depth <= 8 ? CV_8U : CV_16U, info.color ? 3 : 1);
    cv::Mat result(f->height, f->width, type);
    if (info.paletted || info.raw) {
        if (info.paletted && !info.color && !grayPalette(f->data[1]))
            fail(QStringLiteral("AVI 视频途中从灰度调色板切换成了彩色调色板"));
        const bool swap = info.depth > 8 && (info.bigEndian != (Q_BYTE_ORDER == Q_BIG_ENDIAN));
        const auto size = checkedSize(f->width, info.depth > 8 ? 2 : 1);
        if (!f->data[0] || std::abs(qint64(f->linesize[0])) < size)
            fail(QStringLiteral("AVI 行长度无效"));
        for (int y = 0; y < f->height; y++) {
            auto source = f->data[0] + qint64(y) * f->linesize[0];
            auto dest = result.ptr(y);
            if (!info.color) {
                if (swap)
                    qbswap<2>(source, f->width, dest);
                else
                    std::memcpy(dest, source, size);
            } else {
                if (!f->data[1])
                    fail(QStringLiteral("AVI 调色板缺失"));
                for (int x = 0; x < f->width; ++x) {
                    quint32 color;
                    std::memcpy(&color, f->data[1] + 4 * source[x], 4);
                    *dest++ = uchar(color >> 16);
                    *dest++ = uchar(color >> 8);
                    *dest++ = uchar(color);
                }
            }
        }
    } else {
        const auto output = info.depth > 8 ? AV_PIX_FMT_RGB48 : AV_PIX_FMT_RGB24;
        d.scaler = sws_getCachedContext(d.scaler, f->width, f->height, info.format, f->width, f->height,
                                        output, SWS_BICUBIC, nullptr, nullptr, nullptr);
        if (!d.scaler)
            fail(QStringLiteral("无法转换 AVI 彩色图像"));
        if (result.step[0] > INT_MAX)
            fail(QStringLiteral("AVI 行长度超出范围"));
        uint8_t *out[4] = {result.data};
        int stride[4] = {int(result.step[0])};
        if (sws_scale(d.scaler, f->data, f->linesize, 0, f->height, out, stride) != f->height)
            fail(QStringLiteral("AVI 彩色帧转换失败"));
    }
    return result;
}
} // namespace

Sequence readAvi(const QString &path, const Progress &progress, StopToken stop,
                 const FrameCacheOptions &cache) {
    // A QFile-backed AVIOContext works for Unicode and long paths on Windows
    // and prevents the demuxer treating a local filename as a URL.
    Decoder decoder(path, stop);
    if (!decoder.file.open(QIODevice::ReadOnly))
        fail(decoder.file.errorString());
    constexpr int bufSize = 65536;
    auto buf = static_cast<unsigned char *>(av_malloc(bufSize));
    if (!buf)
        throw std::bad_alloc();
    decoder.io = avio_alloc_context(buf, bufSize, 0, &decoder, readPacket, nullptr, seekPacket);
    if (!decoder.io) {
        av_free(buf);
        throw std::bad_alloc();
    }
    decoder.input = avformat_alloc_context();
    if (!decoder.input)
        throw std::bad_alloc();
    decoder.input->pb = decoder.io;
    decoder.input->interrupt_callback = {interrupted, &decoder};
    decoder.input->flags |= AVFMT_FLAG_CUSTOM_IO;
    avCheck(avformat_open_input(&decoder.input, nullptr, nullptr, nullptr), QStringLiteral("打开录像失败"));
    if (std::strcmp(decoder.input->iformat->name, "avi") != 0)
        fail(QStringLiteral("不是 AVI 容器"));
    avCheck(avformat_find_stream_info(decoder.input, nullptr), QStringLiteral("读取 AVI 流信息失败"));
    AVStream *stream = nullptr;
    for (unsigned i = 0; i < decoder.input->nb_streams; i++) {
        auto s = decoder.input->streams[i];
        if (s->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            stream = s;
            break;
        }
    }
    if (!stream)
        fail(QStringLiteral("AVI 中没有视频流"));
    const auto codec = avcodec_find_decoder(stream->codecpar->codec_id);
    if (!codec)
        fail(QStringLiteral("缺少 AVI 解码器"));
    decoder.codec = avcodec_alloc_context3(codec);
    if (!decoder.codec)
        throw std::bad_alloc();
    avCheck(avcodec_parameters_to_context(decoder.codec, stream->codecpar),
            QStringLiteral("读取视频参数失败"));
    avCheck(avcodec_open2(decoder.codec, codec, nullptr), QStringLiteral("打开视频解码器失败"));
    decoder.frame = av_frame_alloc();
    decoder.packet = av_packet_alloc();
    if (!decoder.frame || !decoder.packet)
        throw std::bad_alloc();
    const double rate = av_q2d(av_guess_frame_rate(decoder.input, stream, nullptr));
    const double fps = std::isfinite(rate) && rate > 0 ? rate : 30.;
    Sequence seq;
    FrameSink sink(seq, stream->nb_frames, stop, cache);
    Pixels info;
    int64_t firstPts = 0;
    auto append = [&](cv::Mat raw, int64_t pts) {
        Frame decoded;
        decoded.raw = std::move(raw);
        decoded.name = videoFrameName(seq.frames.size());
        decoded.seconds = pts == AV_NOPTS_VALUE ? seq.frames.size() / fps
                                                : double(pts - firstPts) * av_q2d(stream->time_base);
        sink.append(std::move(decoded));
        if ((seq.frames.size() % 8) == 1) {
            int pct =
                stream->nb_frames > 0 ? std::min(99, int(100. * seq.frames.size() / stream->nb_frames)) : 0;
            report(progress, pct, QStringLiteral("解码 AVI"));
        }
    };
    // FFmpeg decodes the first DIB to establish the palette, row order and timestamps.
    // For tightly packed 8-bit grayscale frames the sensor samples are the indices
    // themselves. Copy whole rows instead of unpacking every index through rawvideo.
    bool direct = false, bottomUp = false;
    auto packed = [&](const AVPacket *packet) {
        return packet->data && packet->flags == AV_PKT_FLAG_KEY &&
               packet->size == qint64(seq.sensor.width) * seq.sensor.height &&
               packet->pts != AV_NOPTS_VALUE && packet->pts == packet->dts;
    };
    auto receive = [&]() {
        for (;;) {
            stop.check();
            int status = avcodec_receive_frame(decoder.codec, decoder.frame);
            if (status == AVERROR(EAGAIN) || status == AVERROR_EOF)
                return;
            avCheck(status, QStringLiteral("解码 AVI 帧失败"));
            const auto frame = decoder.frame;
            if (seq.frames.empty()) {
                info = describe(frame);
                seq.sensor = {frame->width, frame->height};
                seq.detectedPattern = info.pattern;
                seq.rawMax = (1u << info.depth) - 1;
                firstPts =
                    frame->best_effort_timestamp == AV_NOPTS_VALUE ? 0 : frame->best_effort_timestamp;
                direct = decoder.codec->codec_id == AV_CODEC_ID_RAWVIDEO && !decoder.codec->codec_tag &&
                         decoder.codec->bits_per_coded_sample == 8 && info.paletted && !info.color &&
                         frame->width % 4 == 0 && packed(decoder.packet) && decoder.packet->pts == firstPts;
                bottomUp = frame->linesize[0] < 0;
            }
            if (frame->width != seq.sensor.width || frame->height != seq.sensor.height ||
                frame->format != info.format)
                fail(QStringLiteral("AVI 视频途中改变了尺寸或像素格式"));
            append(unpack(decoder, info), frame->best_effort_timestamp);
            av_frame_unref(frame);
        }
    };
    int status;
    while ((status = av_read_frame(decoder.input, decoder.packet)) >= 0) {
        stop.check();
        if (decoder.packet->stream_index == stream->index) {
            const auto packet = decoder.packet;
            if (direct && !packet->side_data_elems && packed(packet)) {
                const cv::Mat indices(seq.sensor, CV_8UC1, packet->data);
                cv::Mat raw;
                if (bottomUp)
                    cv::flip(indices, raw, 0);
                else
                    indices.copyTo(raw);
                append(std::move(raw), packet->pts);
            } else {
                // A palette update, padding or unusual timing restores normal decoding.
                direct = false;
                avCheck(avcodec_send_packet(decoder.codec, packet), QStringLiteral("读取 AVI 数据包失败"));
                receive();
            }
        }
        av_packet_unref(decoder.packet);
    }
    stop.check();
    if (status != AVERROR_EOF)
        avCheck(status, QStringLiteral("AVI 数据提前结束"));
    avCheck(avcodec_send_packet(decoder.codec, nullptr), QStringLiteral("结束 AVI 解码失败"));
    receive();
    if (seq.frames.empty())
        fail(QStringLiteral("AVI 没有可解码的视频帧"));
    if (stream->nb_frames > 0 && qint64(seq.frames.size()) < stream->nb_frames)
        fail(QStringLiteral("AVI 视频帧数少于文件头声明值"));
    sink.finish();
    report(progress, 100, QStringLiteral("AVI 已读取"));
    return seq;
}
} // namespace astro::io
