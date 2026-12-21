#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Locate prebuilt MLX C++ headers & libmlx.dylib
MLX_ROOT="${MLX_ROOT:-$ROOT_DIR/experiments/qwen3-asr-refine/.venv/lib/python3.12/site-packages/mlx}"
if [ ! -f "$MLX_ROOT/lib/libmlx.dylib" ]; then
    MLX_ROOT="$HOME/Library/Application Support/Idiolect/runtime/.venv/lib/python3.12/site-packages/mlx"
fi
if [ ! -f "$MLX_ROOT/lib/libmlx.dylib" ]; then
    echo "error: libmlx.dylib not found (set MLX_ROOT)" >&2
    exit 1
fi

OUT_DIR="$ROOT_DIR/target/release"
mkdir -p "$OUT_DIR"

echo "[Native MLX] Building libidiolect_mlx.dylib..."
clang++ -std=c++20 -O3 -shared -fPIC \
    -Inative/idiolect-mlx/include \
    -I"$MLX_ROOT/include" \
    native/idiolect-mlx/src/qwen3_asr_mlx.cpp \
    native/idiolect-mlx/src/ko_gec_mlx.cpp \
    -L"$MLX_ROOT/lib" \
    -Wl,-install_name,@rpath/libidiolect_mlx.dylib \
    -Wl,-rpath,@loader_path \
    -lmlx \
    -o "$OUT_DIR/libidiolect_mlx.dylib"

# Stage native runtime (rm -f first to avoid Apple Silicon vnode CS-cache SIGKILL on Mach-O overwrite)
RUNTIME_MLX="$HOME/Library/Application Support/Idiolect/runtime/mlx"
mkdir -p "$RUNTIME_MLX"
rm -f "$RUNTIME_MLX/libidiolect_mlx.dylib"
cp "$OUT_DIR/libidiolect_mlx.dylib" "$RUNTIME_MLX/libidiolect_mlx.dylib"
if [ ! -f "$RUNTIME_MLX/libmlx.dylib" ]; then
    cp "$MLX_ROOT/lib/libmlx.dylib" "$RUNTIME_MLX/libmlx.dylib"
fi
if [ -f "$MLX_ROOT/lib/libjaccl.dylib" ] && [ ! -f "$RUNTIME_MLX/libjaccl.dylib" ]; then
    cp "$MLX_ROOT/lib/libjaccl.dylib" "$RUNTIME_MLX/libjaccl.dylib"
fi
if [ ! -f "$RUNTIME_MLX/mlx.metallib" ]; then
    cp "$MLX_ROOT/lib/mlx.metallib" "$RUNTIME_MLX/mlx.metallib"
fi

echo "[Native MLX] Built & staged:"
ls -lh "$RUNTIME_MLX/libidiolect_mlx.dylib" "$RUNTIME_MLX/libmlx.dylib" "$RUNTIME_MLX/libjaccl.dylib" "$RUNTIME_MLX/mlx.metallib"
