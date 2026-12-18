#!/usr/bin/env bash
# Regenerate the committed icon assets from kiro-wordmark.svg.
#
#   MenuBarIcon.pdf  vector template image for the menu bar (alpha only)
#   AppIcon.icns     Finder / Launchpad icon (white wordmark on a dark tile)
#
# Source SVG: https://cdn.jsdelivr.net/gh/glincker/thesvg@main/public/icons/kiro/wordmark-dark.svg
# Needs rsvg-convert (brew install librsvg) and the Xcode command line tools.
# The build script uses the committed outputs, so CI never runs this.
set -euo pipefail
cd "$(dirname "$0")"
command -v rsvg-convert >/dev/null || { echo "rsvg-convert not found (brew install librsvg)" >&2; exit 1; }

rsvg-convert -f pdf -o MenuBarIcon.pdf kiro-wordmark.svg

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
iconset="$work/AppIcon.iconset"
mkdir -p "$iconset"

# 1024px master: rounded dark tile with the wordmark (inlined as a nested
# <svg>; rsvg-convert does not load external <image> files) at 61% width.
inner="$(sed -e 's/^<svg[^>]*>//' -e 's|</svg>$||' kiro-wordmark.svg | tr -d '\n')"
cat > "$work/tile.svg" <<EOF
<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#2b2140"/>
      <stop offset="1" stop-color="#120d1c"/>
    </linearGradient>
  </defs>
  <rect x="100" y="100" width="824" height="824" rx="185" fill="url(#bg)"/>
  <svg x="200" y="419" width="624" height="186" viewBox="0 0 336 100">${inner}</svg>
</svg>
EOF
rsvg-convert -w 1024 -h 1024 "$work/tile.svg" -o "$work/master.png"

for size in 16 32 128 256 512; do
  sips -z "$size" "$size" "$work/master.png" --out "$iconset/icon_${size}x${size}.png" >/dev/null
  double=$((size * 2))
  sips -z "$double" "$double" "$work/master.png" --out "$iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$iconset" -o AppIcon.icns
echo "Wrote MenuBarIcon.pdf and AppIcon.icns"
