#!/usr/bin/env bash
# Build the official whisper.cpp CLI for a connected Android phone.
#
# This is the only native artifact the phone runs. It is built here (not on the phone), pinned to a tag, and
# pushed by scripts/whisper_cpp_bench.py --target android. No Android Studio project or APK is involved.
#
# Runs on macOS and Linux. The SDK/NDK are found where Android Studio installs them unless you say otherwise:
#
#   export ANDROID_HOME=$HOME/Library/Android/sdk   # macOS default; Linux default is $HOME/Android/Sdk
#   export ANDROID_NDK=$ANDROID_HOME/ndk/28.2.13676358   # or any r26+ NDK (default: newest under $ANDROID_HOME/ndk)
#   scripts/build_android_whisper.sh
#   # -> build/android/bin/whisper-cli
#
# Optional:
#   ANDROID_ABI=arm64-v8a  ANDROID_PLATFORM=android-28  WHISPER_CPP_VERSION=v1.9.6  JOBS=8
#   WHISPER_CPP_SRC=/path/to/whisper.cpp  BUILD_DIR=/path/to/build
#   GGML_CPU_ARM_ARCH=armv8.2-a+dotprod   # only when you know the phone supports it; record it with results
#
# The portable default (GGML_NATIVE=OFF, no -march) runs on every arm64 Android phone. NDK's feature probes
# may still enable FMA/F16 where the target ABI allows it; the binary and its SHA-256 are part of every result.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OS="$(uname -s)"
VERSION="${WHISPER_CPP_VERSION:-v1.9.6}"
ANDROID_HOME="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [[ -z "$ANDROID_HOME" ]]; then
  if [[ "$OS" == "Darwin" ]]; then ANDROID_HOME="$HOME/Library/Android/sdk"; else ANDROID_HOME="$HOME/Android/Sdk"; fi
fi
ANDROID_ABI="${ANDROID_ABI:-arm64-v8a}"
ANDROID_PLATFORM="${ANDROID_PLATFORM:-android-28}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build/android}"
SRC="${WHISPER_CPP_SRC:-$BUILD_DIR/whisper.cpp}"
NDK="${ANDROID_NDK:-}"

# macOS has no nproc/sha256sum, and BSD sort has no -V:
JOBS="${JOBS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)}"
sha256() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

if [[ -z "$NDK" ]]; then
  # ndk/<major>.<minor>.<patch>: numeric field sort works with both GNU and BSD sort.
  NDK="$(find "$ANDROID_HOME/ndk" -mindepth 1 -maxdepth 1 -type d 2>/dev/null \
    | sort -t. -k1,1n -k2,2n -k3,3n | tail -n 1 || true)"
fi
if [[ -z "$NDK" || ! -f "$NDK/build/cmake/android.toolchain.cmake" ]]; then
  echo "Android NDK not found. Set ANDROID_NDK, or install one under $ANDROID_HOME/ndk/." >&2
  if [[ "$OS" == "Darwin" ]]; then
    echo "r28c: https://dl.google.com/android/repository/android-ndk-r28c-darwin.zip" >&2
  else
    echo "r28c: https://dl.google.com/android/repository/android-ndk-r28c-linux.zip" >&2
  fi
  exit 1
fi

if [[ ! -d "$SRC/.git" ]]; then
  mkdir -p "$(dirname "$SRC")"
  git clone --depth 1 --branch "$VERSION" https://github.com/ggml-org/whisper.cpp.git "$SRC"
fi
if [[ "$(git -C "$SRC" describe --tags --always 2>/dev/null || true)" != "$VERSION" ]]; then
  echo "warning: $SRC is at $(git -C "$SRC" describe --tags --always 2>/dev/null); expected $VERSION" >&2
fi

CMAKE_ARGS=(
  -S "$SRC" -B "$BUILD_DIR"
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake"
  -DANDROID_ABI="$ANDROID_ABI"
  -DANDROID_PLATFORM="$ANDROID_PLATFORM"
  -DCMAKE_BUILD_TYPE=Release
  -DBUILD_SHARED_LIBS=OFF
  -DGGML_NATIVE=OFF
  -DGGML_OPENMP=OFF
  -DWHISPER_BUILD_TESTS=OFF
  -DWHISPER_BUILD_EXAMPLES=ON
  -DWHISPER_BUILD_SERVER=OFF
)
if [[ -n "${GGML_CPU_ARM_ARCH:-}" ]]; then
  CMAKE_ARGS+=("-DGGML_CPU_ARM_ARCH=$GGML_CPU_ARM_ARCH")
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build "$BUILD_DIR" --target whisper-cli -j"$JOBS"

BIN="$BUILD_DIR/bin/whisper-cli"
file "$BIN"
sha256 "$BIN"
echo "push and run with:"
echo "  python -m scripts.whisper_cpp_bench --target android --dataset librispeech-test-clean --binary $BIN --model data/models/ggml-tiny.bin"
