#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DMG="${1:-$ROOT_DIR/dist/Idiolect-macos-arm64.dmg}"
APP_PATH="${2:-$ROOT_DIR/dist/Idiolect.app}"

if [ ! -d "$APP_PATH" ]; then
  echo "error: app bundle not found at $APP_PATH (run ./scripts/build_app.sh first)" >&2
  exit 1
fi

STAGING_DIR="$(mktemp -d "${TMPDIR:-/tmp}/idiolect-dmg.XXXXXX")"
trap 'rm -rf "$STAGING_DIR"' EXIT

ditto "$APP_PATH" "$STAGING_DIR/Idiolect.app"
ln -s /Applications "$STAGING_DIR/Applications"

mkdir -p "$(dirname "$OUT_DMG")"
rm -f "$OUT_DMG"

hdiutil create \
  -volname "Idiolect" \
  -srcfolder "$STAGING_DIR" \
  -ov \
  -format UDZO \
  -imagekey zlib-level=9 \
  "$OUT_DMG"

echo "Built DMG: $OUT_DMG ($(du -h "$OUT_DMG" | awk '{print $1}'))"
