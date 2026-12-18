#!/usr/bin/env bash
# build-macos-app.sh — build the self-contained Kiro Gateway menu bar app.
#
# Produces (Apple Silicon only, macOS 13+):
#   build/macos/KiroGateway.app        the app (embedded Python 3.14 + gateway)
#   dist/KiroGateway-<version>-arm64.dmg
#
# Usage:
#   scripts/build-macos-app.sh              # build the .app and the .dmg
#   scripts/build-macos-app.sh --no-dmg     # build the .app only
#   scripts/build-macos-app.sh --install    # also replace /Applications/KiroGateway.app
#
# Needs: an arm64 Mac, Xcode or the Command Line Tools (swift, codesign,
# hdiutil) and a recent uv (`uv self update`; an old uv only knows Python 3.14
# pre-releases). UV="uvx uv@latest" uses a newer uv without updating yours.
# Network access is needed to download Python, the locked dependencies and the
# tiktoken cl100k_base encoding.
#
# kiro-cli is NOT bundled (see COMPLIANCE.md): every user installs it and runs
# `kiro-cli login` once. The app is ad-hoc signed only.

set -euo pipefail

info() { printf '\033[0;34m[info]\033[0m  %s\n' "$*"; }
ok()   { printf '\033[0;32m[ ok ]\033[0m  %s\n' "$*"; }
die()  { printf '\033[0;31m[err ]\033[0m  %s\n' "$*" >&2; exit 1; }

MAKE_DMG=true
INSTALL=false
for arg in "$@"; do
  case "$arg" in
    --no-dmg) MAKE_DMG=false ;;
    --install) INSTALL=true ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) die "Unknown option: $arg" ;;
  esac
done

PYTHON_VERSION="${KIRO_APP_PYTHON_VERSION:-3.14}"
read -r -a UV_CMD <<< "${UV:-uv}"
BUNDLE_ID="com.rahools.kirogateway"
APP_NAME="KiroGateway"
DISPLAY_NAME="Kiro Gateway"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$REPO_ROOT/build/macos"
DIST_DIR="$REPO_ROOT/dist"
APP="$BUILD_DIR/$APP_NAME.app"
CONTENTS="$APP/Contents"
RES="$CONTENTS/Resources"
WORK="$BUILD_DIR/work"

# ── 1. Preconditions ─────────────────────────────────────────────────────────
[[ "$(uname -s)" == "Darwin" ]] || die "macOS only."
[[ "$(uname -m)" == "arm64" ]] || die "Apple Silicon (arm64) only."
for tool in swift "${UV_CMD[0]}" codesign hdiutil ditto plutil; do
  command -v "$tool" >/dev/null || die "$tool not found."
done
cd "$REPO_ROOT"

info "Cleaning $BUILD_DIR"
rm -rf "$BUILD_DIR"
mkdir -p "$WORK" "$CONTENTS/MacOS" "$RES/gateway" "$DIST_DIR"

# ── 2. Gateway wheel (hatch-vcs derives the version from the git tag) ────────
info "Building the kiro-gateway wheel"
"${UV_CMD[@]}" build --wheel --out-dir "$WORK/wheel" >/dev/null
WHEEL="$(ls "$WORK"/wheel/kiro_gateway-*.whl | head -1)"
[[ -f "$WHEEL" ]] || die "Wheel not built."
VERSION="$(basename "$WHEEL" | sed -E 's/^kiro_gateway-([^-]+)-.*/\1/')"
SHORT_VERSION="$(printf '%s' "$VERSION" | grep -oE '^[0-9]+(\.[0-9]+){0,2}' || true)"
[[ -n "$SHORT_VERSION" ]] || SHORT_VERSION="0.0.0"
info "Version $VERSION (bundle $SHORT_VERSION)"

# ── 3. Relocatable CPython (python-build-standalone via uv) ──────────────────
info "Installing CPython $PYTHON_VERSION (arm64)"
"${UV_CMD[@]}" python install "$PYTHON_VERSION" --install-dir "$WORK/pythons" >/dev/null
PY_SRC="$(find "$WORK/pythons" -maxdepth 1 -type d -name "cpython-${PYTHON_VERSION}*-macos-aarch64-none" | sort | tail -1)"
[[ -n "$PY_SRC" && -x "$PY_SRC/bin/python3" ]] || die "CPython $PYTHON_VERSION not found under $WORK/pythons."
ditto "$PY_SRC" "$RES/python"
PY="$RES/python/bin/python3"
"$PY" -c 'import sys; sys.exit(sys.version_info.releaselevel != "final")' \
  || die "uv installed a pre-release Python ($("$PY" -V 2>&1)). Update uv (\`uv self update\`) or set UV=\"uvx uv@latest\"."
PY_LIB="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["stdlib"])')"
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
# python-build-standalone marks itself externally managed; this copy is ours.
rm -f "$PY_LIB/EXTERNALLY-MANAGED"

# ── 4. Locked dependencies, then the gateway itself ──────────────────────────
info "Installing locked dependencies"
"${UV_CMD[@]}" export --frozen --no-dev --no-emit-project --format requirements-txt -o "$WORK/requirements.txt" >/dev/null
"${UV_CMD[@]}" pip install --python "$PY" --no-cache --require-hashes -r "$WORK/requirements.txt" >/dev/null
"${UV_CMD[@]}" pip install --python "$PY" --no-cache --no-deps "$WHEEL" >/dev/null
cp "$REPO_ROOT/main.py" "$RES/gateway/main.py"

# ── 5. tiktoken cache (avoids a download on first token count) ───────────────
info "Pre-fetching the tiktoken cl100k_base encoding"
mkdir -p "$RES/tiktoken"
TIKTOKEN_CACHE_DIR="$RES/tiktoken" "$PY" -s -c 'import tiktoken; tiktoken.get_encoding("cl100k_base")'
[[ -n "$(ls -A "$RES/tiktoken")" ]] || die "tiktoken cache is empty."

# ── 6. Trim the runtime ──────────────────────────────────────────────────────
info "Trimming unused parts of the runtime"
rm -rf "$PY_LIB"/{test,idlelib,tkinter,turtledemo,ensurepip,lib2to3} \
       "$RES/python/share" "$RES/python/include" \
       "$RES"/python/lib/{tcl,tk,itcl,thread,tdbc,sqlite}[0-9]* \
       "$RES/python/lib/pkgconfig"
rm -f "$PY_LIB"/lib-dynload/_tkinter*.so "$RES"/python/lib/lib{tcl,tk}*.dylib
rm -rf "$RES/python/bin/idle"* "$RES/python/bin/pydoc"* "$RES/python/bin/2to3"* "$RES/python/bin/pip"*
find "$RES/python" -type d -name "__pycache__" -prune -exec rm -rf {} +
find "$SITE" -maxdepth 2 -type d \( -name tests -o -name test \) -prune -exec rm -rf {} +

# ── 7. Precompile (unchecked-hash: valid regardless of file mtimes) ──────────
info "Precompiling Python bytecode"
"$PY" -s -m compileall -q -j 0 --invalidation-mode unchecked-hash "$PY_LIB" "$SITE" "$RES/gateway" >/dev/null

# ── 8. Swift menu bar app ────────────────────────────────────────────────────
info "Building the Swift app (release, arm64)"
swift build -c release --arch arm64 --package-path "$REPO_ROOT/macos" >/dev/null
BIN_DIR="$(swift build -c release --arch arm64 --package-path "$REPO_ROOT/macos" --show-bin-path)"
cp "$BIN_DIR/KiroGatewayApp" "$CONTENTS/MacOS/$APP_NAME"

# ── 9. Bundle metadata and icons ─────────────────────────────────────────────
cp "$REPO_ROOT/macos/Resources/AppIcon.icns" "$RES/AppIcon.icns"
cp "$REPO_ROOT/macos/Resources/MenuBarIcon.pdf" "$RES/MenuBarIcon.pdf"
cat > "$CONTENTS/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key><string>$BUNDLE_ID</string>
    <key>CFBundleName</key><string>$DISPLAY_NAME</string>
    <key>CFBundleDisplayName</key><string>$DISPLAY_NAME</string>
    <key>CFBundleExecutable</key><string>$APP_NAME</string>
    <key>CFBundleIconFile</key><string>AppIcon</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$SHORT_VERSION</string>
    <key>CFBundleVersion</key><string>$SHORT_VERSION</string>
    <key>KiroGatewayVersion</key><string>$VERSION</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>LSMinimumSystemVersion</key><string>13.0</string>
    <key>LSArchitecturePriority</key><array><string>arm64</string></array>
    <key>LSUIElement</key><true/>
    <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
    <key>NSHighResolutionCapable</key><true/>
    <key>NSHumanReadableCopyright</key><string>Kiro Gateway is licensed under AGPL-3.0.</string>
</dict>
</plist>
EOF
plutil -lint "$CONTENTS/Info.plist" >/dev/null
printf 'APPL????' > "$CONTENTS/PkgInfo"

# ── 10. Smoke test the embedded gateway ──────────────────────────────────────
info "Smoke-testing the embedded gateway"
SMOKE="$(cd /tmp && env -i HOME="$HOME" PATH=/usr/bin:/bin NO_COLOR=1 PYTHONDONTWRITEBYTECODE=1 \
  KIRO_GATEWAY_ENV_FILE=/dev/null/none TIKTOKEN_CACHE_DIR="$RES/tiktoken" \
  "$PY" -s -B "$RES/gateway/main.py" --version 2>/dev/null)" || die "Embedded gateway failed to start: run it by hand to see why."
[[ "$SMOKE" == *"$VERSION"* ]] || die "Unexpected version output: $SMOKE"
(cd /tmp && env -i HOME="$HOME" TIKTOKEN_CACHE_DIR="$RES/tiktoken" "$PY" -s -B -c '
import sys, tiktoken, uvloop, httptools, pydantic_core, pypdf
assert tiktoken.get_encoding("cl100k_base").encode("hello"), "tiktoken"
from kiro.config import APP_VERSION
assert APP_VERSION != "dev", "package metadata missing"
') || die "Embedded dependency check failed."
if find "$RES" -name "__pycache__" -newer "$CONTENTS/Info.plist" -type d | grep -q .; then
  die "The smoke test wrote __pycache__ into the bundle."
fi
ok "Embedded gateway $SMOKE"

# ── 11. Ad-hoc signing: nested Mach-O first, then the app ────────────────────
info "Ad-hoc signing"
while IFS= read -r -d '' file; do
  if file -b "$file" | grep -q "Mach-O"; then
    codesign --force --sign - --timestamp=none "$file" 2>/dev/null || die "codesign failed: $file"
  fi
done < <(find "$RES/python" -type f \( -perm -u+x -o -name "*.so" -o -name "*.dylib" \) -print0)
codesign --force --sign - --timestamp=none --identifier "$BUNDLE_ID" "$APP"
codesign --verify --deep --strict "$APP" || die "Signature verification failed."
ok "Built $APP ($(du -sh "$APP" | cut -f1))"

# ── 12. Disk image ───────────────────────────────────────────────────────────
if [[ "$MAKE_DMG" == true ]]; then
  SAFE_VERSION="${VERSION//+/-}"
  DMG="$DIST_DIR/$APP_NAME-$SAFE_VERSION-arm64.dmg"
  STAGE="$WORK/dmg"
  rm -rf "$STAGE" "$DMG"
  mkdir -p "$STAGE"
  ditto "$APP" "$STAGE/$APP_NAME.app"
  ln -s /Applications "$STAGE/Applications"
  hdiutil create -volname "$DISPLAY_NAME" -srcfolder "$STAGE" -fs HFS+ -format UDZO -ov "$DMG" >/dev/null
  hdiutil verify "$DMG" >/dev/null || die "Disk image verification failed."
  ok "Built $DMG ($(du -sh "$DMG" | cut -f1))"
fi

# ── 13. Optional local install ───────────────────────────────────────────────
if [[ "$INSTALL" == true ]]; then
  TARGET="/Applications/$APP_NAME.app"
  if pgrep -f "$TARGET/Contents/MacOS/$APP_NAME" >/dev/null; then
    info "Quitting the running app (it stops its gateway first)"
    osascript -e "tell application id \"$BUNDLE_ID\" to quit" >/dev/null 2>&1 || true
    for _ in $(seq 1 30); do
      pgrep -f "$TARGET/Contents/MacOS/$APP_NAME" >/dev/null || break
      sleep 0.5
    done
    pgrep -f "$TARGET/Contents/MacOS/$APP_NAME" >/dev/null && die "The running app did not quit; quit it from its menu and retry."
  fi
  rm -rf "$TARGET"
  ditto "$APP" "$TARGET"
  ok "Installed $TARGET"
  info "Open it with: open -a \"$TARGET\""
fi
