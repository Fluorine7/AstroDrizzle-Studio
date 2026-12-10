#!/bin/bash
# Build the self-contained release with the official Qt SDK and local AVI decoding.
set -euo pipefail
if [[ $# != 1 || ! -f "$1/lib/cmake/Qt6/Qt6Config.cmake" ]]; then
    echo "Usage: $0 /path/to/Qt/6.11.1/macos" >&2
    exit 2
fi
qt_sdk=$(cd "$1" && pwd)
root=$(cd "$(dirname "$0")/../.." && pwd)
deps="$root/build/macos-sdk"
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-6}
mkdir -p "$deps"
cd "$root"

checkout() {
    local url=$1 tag=$2 revision=$3 dest=$4
    if [[ ! -d "$dest" ]]; then
        git clone --depth 1 --branch "$tag" "$url" "$dest"
    fi
    if [[ $(git -C "$dest" rev-parse HEAD) != "$revision" ]]; then
        echo "Unexpected dependency revision in $dest (expected $revision)" >&2
        exit 1
    fi
}

checkout https://github.com/FFmpeg/FFmpeg.git n8.1.2 38b88335f99e76ed89ff3c93f877fdefce736c13 "$deps/ffmpeg-src"
checkout https://github.com/opencv/opencv.git 5.0.0 40738fb16ceddb5fb3fea747585f7ce6abb0605b "$deps/opencv-src"

xz_prefix=$(brew --prefix xz)
mkdir -p "$deps/ffmpeg-build"
(
    cd "$deps/ffmpeg-build"
    "$deps/ffmpeg-src/configure" --prefix="$deps/ffmpeg" \
        --extra-cflags="-I$xz_prefix/include" --extra-ldflags="-L$xz_prefix/lib" \
        --enable-shared --disable-static --disable-debug --disable-doc --disable-programs \
        --disable-avdevice --disable-avfilter --disable-encoders --disable-muxers --disable-network \
        --disable-protocols --disable-demuxers --enable-demuxer=avi --disable-autodetect \
        --enable-libdav1d --enable-libvpx --enable-zlib --enable-bzlib --enable-lzma \
        --enable-videotoolbox --enable-audiotoolbox
    make -j"$jobs"
    make install
)
cmake -S "$deps/opencv-src" -B "$deps/opencv-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$deps/opencv" -DCMAKE_INSTALL_NAME_DIR="$deps/opencv/lib" \
    -DBUILD_LIST=core,imgproc -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
    -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF -DBUILD_DOCS=OFF -DWITH_TBB=ON \
    -DOPENCV_LAPACK_FIND_PACKAGE_ONLY=ON -DBLA_VENDOR=Apple -DBUILD_SHARED_LIBS=ON
cmake --build "$deps/opencv-build" --parallel "$jobs"
cmake --install "$deps/opencv-build"

export PKG_CONFIG_PATH="$deps/ffmpeg/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
cmake -S . -B build/native-release -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DQt6_DIR="$qt_sdk/lib/cmake/Qt6" -DCMAKE_PREFIX_PATH="$qt_sdk" \
    -DOpenCV_DIR="$deps/opencv/lib/cmake/opencv5"
cmake --build build/native-release --parallel "$jobs"
ctest --test-dir build/native-release --output-on-failure
cmake --install build/native-release --prefix "$root/dist/native-macOS"
