#!/usr/bin/env bash
set -euo pipefail

REPO="CREE1116/idiolect"
INSTALL_DIR="/Applications"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: Idiolect is a macOS application." >&2
  exit 1
fi

echo "Fetching latest Idiolect release from github.com/$REPO..."
TAG="${IDIOLECT_VERSION:-$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" | sed -n 's/.*"tag_name": "\([^"]*\)".*/\1/p' | head -n 1)}"

if [[ -z "$TAG" ]]; then
  echo "Error: Could not resolve latest release tag." >&2
  exit 1
fi

VER="${TAG#v}"
ASSET="Idiolect-${VER}-macos-arm64.zip"
URL="https://github.com/${REPO}/releases/download/${TAG}/${ASSET}"

echo "Downloading ${ASSET}..."
curl -fL --progress-bar "$URL" -o "$TMP_DIR/$ASSET"

echo "Extracting to ${INSTALL_DIR}/Idiolect.app..."
ditto -xk "$TMP_DIR/$ASSET" "$TMP_DIR/extracted"
pkill -x IdiolectApp 2>/dev/null || true
rm -rf "${INSTALL_DIR}/Idiolect.app"
mv "$TMP_DIR/extracted/Idiolect.app" "${INSTALL_DIR}/Idiolect.app"
xattr -dr com.apple.quarantine "${INSTALL_DIR}/Idiolect.app" 2>/dev/null || true

echo "Installed Idiolect ${TAG} to ${INSTALL_DIR}/Idiolect.app"
echo "Launching Idiolect..."
open "${INSTALL_DIR}/Idiolect.app"
