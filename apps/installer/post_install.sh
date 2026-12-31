#!/bin/bash
# Runs after the conda packages are installed in $PREFIX (e.g. ~/Library/hierscope).
set -euo pipefail
"$PREFIX/bin/python" -m pip install --no-deps --no-index --no-cache-dir --disable-pip-version-check \
    "$PREFIX"/hierscope_wheels/*.whl

# Licence files of all components, collected while the extracted packages are still in $PREFIX/pkgs
"$PREFIX/bin/python" "$PREFIX/hierscope_wheels/collect_licenses.py" "$PREFIX" || echo "warning: licences not collected"

# A small app in ~/Applications that starts napari with the hierscope panels.
case "$PREFIX" in
  */Library/hierscope*) HOMEDIR="${PREFIX%/Library/hierscope*}" ;;
  *) HOMEDIR="$HOME" ;;
esac
APP="$HOMEDIR/Applications/hierscope.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$PREFIX/hierscope_wheels/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"
cat > "$APP/Contents/MacOS/hierscope" <<SH
#!/bin/bash
exec "$PREFIX/bin/hierscope-napari" "\$@"
SH
chmod +x "$APP/Contents/MacOS/hierscope"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>hierscope</string>
  <key>CFBundleDisplayName</key><string>hierscope</string>
  <key>CFBundleIdentifier</key><string>io.github.hierscope.napari</string>
  <key>CFBundleExecutable</key><string>hierscope</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>${INSTALLER_VER:-0.1.0}</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
# when the installer runs as root, give the app and the environment to the user who owns the home folder
if [ "$(id -u)" = "0" ]; then
  OWNER="$(stat -f %Su "$HOMEDIR")"
  chown -R "$OWNER" "$APP" "$PREFIX" || true
fi
