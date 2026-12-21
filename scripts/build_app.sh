#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/4] Testing & building Rust core (idiolect-core)..."
cargo test --workspace
cargo build --release

echo "[2/4] Building Swift 6 release binary (IdiolectApp)..."
SDK_FLAGS=()
if [ -d "/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk" ] && [ ! -d "/Applications/Xcode.app" ]; then
    SDK_FLAGS=(--sdk /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk)
fi

swift build -c release ${SDK_FLAGS[@]+"${SDK_FLAGS[@]}"}

BIN_PATH="$(swift build -c release ${SDK_FLAGS[@]+"${SDK_FLAGS[@]}"} --show-bin-path)/IdiolectApp"
if [ ! -x "$BIN_PATH" ]; then
    echo "Error: Built binary not found at $BIN_PATH" >&2
    exit 1
fi

echo "[3/4] Assembling dist/Idiolect.app bundle..."
APP_DIR="$ROOT_DIR/dist/Idiolect.app"
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"

cp "$BIN_PATH" "$APP_DIR/Contents/MacOS/IdiolectApp"
chmod +x "$APP_DIR/Contents/MacOS/IdiolectApp"

cat > "$APP_DIR/Contents/Info.plist" << 'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>ko</string>
    <key>CFBundleExecutable</key>
    <string>IdiolectApp</string>
    <key>CFBundleIdentifier</key>
    <string>com.leejongmin.idiolect</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Idiolect</string>
    <key>CFBundleDisplayName</key>
    <string>Idiolect</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.6.9</string>
    <key>CFBundleVersion</key>
    <string>15</string>
    <key>LSMinimumSystemVersion</key>
    <string>15.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>누르고 말하기(Push-to-Talk) 동안 사용자의 음성을 로컬에서 인식하기 위해 마이크 접근 권한이 필요합니다.</string>
    <key>NSSpeechRecognitionUsageDescription</key>
    <string>기기에 내장된 온디바이스 음성 인식 엔진으로 발화를 실시간 텍스트로 변환하기 위해 사용됩니다.</string>
    <key>NSAudioCaptureUsageDescription</key>
    <string>맥북 스피커에서 재생 중인 소리를 끄지 않고 마이크 입력에서만 실시간으로 제거(에코 캔슬링)하기 위해 시스템 오디오 참조 권한이 필요합니다.</string>
</dict>
</plist>
PLIST

mkdir -p "$APP_DIR/Contents/Resources"
if [ -f "$ROOT_DIR/scripts/idiolect_asr_daemon.py" ]; then
    cp "$ROOT_DIR/scripts/idiolect_asr_daemon.py" "$APP_DIR/Contents/Resources/idiolect_asr_daemon.py"
fi
if [ -f "$ROOT_DIR/training/idiolect-asr/checkpoints/qwen_two_tower_v0.3.npz" ]; then
    cp "$ROOT_DIR/training/idiolect-asr/checkpoints/qwen_two_tower_v0.3.npz" "$APP_DIR/Contents/Resources/qwen_two_tower_v0.3.npz"
elif [ -f "$ROOT_DIR/training/idiolect-asr/checkpoints/qwen_two_tower_v0.1.npz" ]; then
    cp "$ROOT_DIR/training/idiolect-asr/checkpoints/qwen_two_tower_v0.1.npz" "$APP_DIR/Contents/Resources/qwen_two_tower_v0.1.npz"
fi
if [ -f "$ROOT_DIR/scripts/idiolect_nano_tcpgen.py" ]; then
    cp "$ROOT_DIR/scripts/idiolect_nano_tcpgen.py" "$APP_DIR/Contents/Resources/idiolect_nano_tcpgen.py"
fi
NATIVE_MLX_DYLIB="$HOME/Library/Application Support/Idiolect/runtime/mlx/libidiolect_mlx.dylib"
if [ -f "$NATIVE_MLX_DYLIB" ]; then
    cp "$NATIVE_MLX_DYLIB" "$APP_DIR/Contents/Resources/libidiolect_mlx.dylib"
fi
if [ -f "$ROOT_DIR/training/idiolect-asr/checkpoints/lora_verbatim_v0.8.safetensors" ]; then
    cp "$ROOT_DIR/training/idiolect-asr/checkpoints/lora_verbatim_v0.8.safetensors" "$APP_DIR/Contents/Resources/verbatim_lora.safetensors"
fi
if [ -f "$ROOT_DIR/assets/AppIcon.icns" ]; then
    cp "$ROOT_DIR/assets/AppIcon.icns" "$APP_DIR/Contents/Resources/AppIcon.icns"
fi

echo "[4/4] Code signing & verification..."
SIGN_IDENTITY="${CODESIGN_IDENTITY:-}"
if [ -z "$SIGN_IDENTITY" ] && security find-identity -v -p codesigning 2>/dev/null | grep -q '"Idiolect Dev"'; then
    SIGN_IDENTITY="Idiolect Dev"
elif [ -z "$SIGN_IDENTITY" ] && security find-identity -p codesigning 2>/dev/null | grep -q '"Idiolect Dev"'; then
    echo "WARNING: 'Idiolect Dev' exists in Keychain but is NOT trusted yet (CSSMERR_TP_NOT_TRUSTED)."
    echo "         Open Keychain Access -> double-click 'Idiolect Dev' -> Trust -> 'Always Trust'."
fi
if [ -n "$SIGN_IDENTITY" ]; then
    echo "Signing with identity: $SIGN_IDENTITY"
    codesign --force --deep --sign "$SIGN_IDENTITY" "$APP_DIR"
else
    echo "Signing ad-hoc (-)"
    codesign --force --deep --sign - "$APP_DIR"
fi
codesign --verify --verbose "$APP_DIR"

echo "Built bundle successfully: $APP_DIR"
du -sh "$APP_DIR"
