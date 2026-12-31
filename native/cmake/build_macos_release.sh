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
# Build the app and its dependencies for macOS Sonoma.
# Homebrew bottles may require the producer's OS even when the app targets an older one.
export MACOSX_DEPLOYMENT_TARGET=14.0
arch=$(uname -m)
prefix="$deps/$arch-$MACOSX_DEPLOYMENT_TARGET"
cmake_flags=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOSX_DEPLOYMENT_TARGET"
    -DCMAKE_OSX_ARCHITECTURES="$arch")
mkdir -p "$prefix"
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
checkout https://github.com/videolan/dav1d.git 1.5.3 b546257f770768b2c88258c533da38b91a06f737 "$deps/dav1d-src"
checkout https://github.com/webmproject/libvpx.git v1.16.0 1024874c5919305883187e2953de8fcb4c3d7fa6 "$deps/vpx-src"
checkout https://github.com/tukaani-project/xz.git v5.8.4 d3e650e63c110e830fd5391e7f8b45df0b91d3da "$deps/xz-src"
checkout https://github.com/uxlfoundation/oneTBB.git v2023.0.0 ea2f73b591993e1bd0433a50a2fcfac0a78e0f73 "$deps/tbb-src"

# Build decoder dependencies as static libraries for the private FFmpeg build.
codecs="$prefix/codecs"
cmake -S "$deps/xz-src" -B "$prefix/xz-build" "${cmake_flags[@]}" \
    -DCMAKE_INSTALL_PREFIX="$codecs" -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF \
    -DXZ_NLS=OFF -DXZ_TOOL_XZ=OFF -DXZ_TOOL_XZDEC=OFF -DXZ_TOOL_LZMADEC=OFF -DXZ_TOOL_LZMAINFO=OFF
cmake --build "$prefix/xz-build" --parallel "$jobs"
cmake --install "$prefix/xz-build"
meson setup "$prefix/dav1d-build" "$deps/dav1d-src" --prefix="$codecs" --libdir=lib \
    --default-library=static --buildtype=release -Denable_tools=false -Denable_tests=false
meson compile -C "$prefix/dav1d-build" -j "$jobs"
meson install -C "$prefix/dav1d-build"
mkdir -p "$prefix/vpx-build"
(
    cd "$prefix/vpx-build"
    "$deps/vpx-src/configure" --prefix="$codecs" --target="$arch-darwin22-gcc" \
        --enable-pic --disable-examples --disable-tools --disable-docs --disable-unit-tests \
        --disable-vp8-encoder --disable-vp9-encoder --enable-vp9-highbitdepth
    make -j"$jobs"
    make install
)
mkdir -p "$prefix/ffmpeg-build"
(
    cd "$prefix/ffmpeg-build"
    export PKG_CONFIG_LIBDIR="$codecs/lib/pkgconfig" PKG_CONFIG_PATH=""
    "$deps/ffmpeg-src/configure" --prefix="$prefix/ffmpeg" \
        --extra-cflags="-I$codecs/include" --extra-ldflags="-L$codecs/lib" \
        --enable-shared --disable-static --disable-debug --disable-doc --disable-programs \
        --disable-avdevice --disable-avfilter --disable-encoders --disable-muxers --disable-network \
        --disable-protocols --disable-demuxers --enable-demuxer=avi --disable-autodetect \
        --enable-libdav1d --enable-libvpx --enable-zlib --enable-bzlib --enable-lzma \
        --enable-videotoolbox --enable-audiotoolbox
    make -j"$jobs"
    make install
)

cmake -S "$deps/tbb-src" -B "$prefix/tbb-build" "${cmake_flags[@]}" \
    -DCMAKE_INSTALL_PREFIX="$prefix/tbb" -DCMAKE_INSTALL_NAME_DIR="$prefix/tbb/lib" \
    -DTBB_TEST=OFF -DTBB_STRICT=OFF -DTBBMALLOC_BUILD=OFF -DTBB_DISABLE_HWLOC_AUTOMATIC_SEARCH=ON
cmake --build "$prefix/tbb-build" --parallel "$jobs"
cmake --install "$prefix/tbb-build"
cmake -S "$deps/opencv-src" -B "$prefix/opencv-build" "${cmake_flags[@]}" \
    -DCMAKE_INSTALL_PREFIX="$prefix/opencv" -DCMAKE_INSTALL_NAME_DIR="$prefix/opencv/lib" \
    -DBUILD_LIST=core,imgproc -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
    -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF -DBUILD_DOCS=OFF -DWITH_TBB=ON \
    -DTBB_DIR="$prefix/tbb/lib/cmake/TBB" -DCMAKE_IGNORE_PREFIX_PATH=/opt/homebrew \
    -DOPENCV_LAPACK_FIND_PACKAGE_ONLY=ON -DBLA_VENDOR=Apple -DBUILD_SHARED_LIBS=ON
cmake --build "$prefix/opencv-build" --parallel "$jobs"
cmake --install "$prefix/opencv-build"

export PKG_CONFIG_PATH="$prefix/ffmpeg/lib/pkgconfig"
cmake -S . -B build/native-release "${cmake_flags[@]}" \
    -DQt6_DIR="$qt_sdk/lib/cmake/Qt6" -DCMAKE_PREFIX_PATH="$qt_sdk" \
    -DOpenCV_DIR="$prefix/opencv/lib/cmake/opencv5"
cmake --build build/native-release --parallel "$jobs"
ctest --test-dir build/native-release --output-on-failure
cmake --install build/native-release --prefix "$root/dist/native-macOS"
