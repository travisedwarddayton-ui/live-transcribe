#!/usr/bin/env bash
# Install Live Transcribe into the GNOME app grid for the current user.
#
# Per-user, no root, no packaging: the app runs from this checkout, so the
# desktop entry points straight at bin/live-transcribe. Re-run it after moving
# the checkout or changing the icon.
set -euo pipefail

APP_ID="ai.realtimedata.LiveTranscribe"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ICONS="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"

mkdir -p "$APPS" "$ICONS/scalable/apps"
install -m644 "$PROJECT/icons/$APP_ID.svg" "$ICONS/scalable/apps/$APP_ID.svg"

# Raster sizes too: the shell prefers a PNG at small sizes, and a missing one
# is why an app can show as a generic cog in the grid while looking fine in the
# dock.
if command -v rsvg-convert >/dev/null; then
    for s in 32 48 64 128 256 512; do
        mkdir -p "$ICONS/${s}x${s}/apps"
        rsvg-convert -w "$s" -h "$s" "$PROJECT/icons/$APP_ID.svg" \
            -o "$ICONS/${s}x${s}/apps/$APP_ID.png"
    done
fi

sed "s|^Exec=.*|Exec=$PROJECT/bin/live-transcribe|" \
    "$PROJECT/desktop/$APP_ID.desktop" > "$APPS/$APP_ID.desktop"
chmod 644 "$APPS/$APP_ID.desktop"

command -v gtk-update-icon-cache >/dev/null && \
    gtk-update-icon-cache -f -t "$ICONS" >/dev/null 2>&1 || true
command -v update-desktop-database >/dev/null && \
    update-desktop-database "$APPS" >/dev/null 2>&1 || true

echo "installed $APPS/$APP_ID.desktop"
desktop-file-validate "$APPS/$APP_ID.desktop" && echo "desktop entry valid"
