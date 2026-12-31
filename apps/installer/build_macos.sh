#!/bin/sh
# Build the installers on a Mac.
#   ./build_macos.sh            macOS installer (.pkg) for this Mac's architecture
#   ./build_macos.sh windows    Windows installer (.exe, x86-64), cross-built; test it on Windows before use
# Needs conda-forge's `constructor` (e.g. conda create -n constructor_env -c conda-forge constructor).
# The Windows target also needs pillow, setuptools and wheel in that environment, and NSIS for macOS
# (brew install makensis, or set MAKENSIS to the program and NSISDIR to its share/nsis folder).
# Output and cache go outside the synced project folder: $HIERSCOPE_DIST (default ~/hierscope-dist).
set -eu
cd "$(dirname "$0")"
HERE="$(pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
TARGET="${1:-macos}"
OUT="${HIERSCOPE_DIST:-$HOME/hierscope-dist}"
CONSTRUCTOR="${CONSTRUCTOR:-$HOME/miniforge3/envs/constructor_env/bin/constructor}"
PKGS="${CONDA_PKGS_DIRS:-$HOME/miniforge3/pkgs}"   # reuse the local conda download cache when there is one
case "$TARGET" in
  macos)   RECIPE="$HERE";         PY="${PYTHON:-python3}" ;;
  windows) RECIPE="$HERE/windows"; PY="${PYTHON:-$(dirname "$CONSTRUCTOR")/python}" ;;
  *) echo "usage: $0 [macos|windows]" >&2; exit 2 ;;
esac

# 1. the web app inside the plugin is a copy of webapp/hierscope_fpr.html: refresh it
"$PY" "$ROOT/webapp/build.py"
cp "$ROOT/webapp/hierscope_fpr.html" "$ROOT/apps/napari/src/napari_hierscope/resources/"
# 2. wheels of hierscope and the plugin (no download)
WHEELS="$RECIPE/wheels"
rm -rf "$WHEELS" && mkdir "$WHEELS"
"$PY" -m pip wheel --no-deps --no-build-isolation --no-index -w "$WHEELS" "$ROOT" "$ROOT/apps/napari" >/dev/null
ls "$WHEELS"
mkdir -p "$OUT"

# 3. the installer
if [ "$TARGET" = macos ]; then
  CONDA_PKGS_DIRS="$PKGS" "$CONSTRUCTOR" "$RECIPE" --output-dir "$OUT"
  ls -lh "$OUT"/*.pkg
  exit 0
fi

# Windows: icon, conda.exe for Windows, and NSIS (Windows plug-ins from conda-forge, compiler for macOS)
for w in "$WHEELS"/*.whl; do   # construct.yaml names the wheel files: stop if a version changed without it
  grep -qF "$(basename "$w")" "$RECIPE/construct.yaml" || { echo "construct.yaml does not list $w" >&2; exit 1; }
done
"$PY" -c "import sys; from PIL import Image; Image.open(sys.argv[1]).save(sys.argv[2], sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])" \
  "$ROOT/docs/logo/symbol_512.png" "$WHEELS/hierscope.ico"
MAKENSIS="${MAKENSIS:-$(command -v makensis || true)}"
[ -x "$MAKENSIS" ] || { echo "makensis not found (brew install makensis)" >&2; exit 1; }
CONDA="${CONDA_EXE:-$HOME/miniforge3/bin/conda}"
STANDALONE="26.10.0"
TOOLS="$OUT/cross-tools"
if [ ! -f "$TOOLS/standalone_conda/conda.exe" ] || [ ! -d "$TOOLS/NSIS" ]; then
  CONDA_SUBDIR=win-64 CONDA_OVERRIDE_WIN=10 "$CONDA" create -y -p "$TOOLS" -c conda-forge --override-channels \
    --no-deps "conda-standalone=$STANDALONE" nsis=3.13 >/dev/null
fi
# constructor calls <its environment>/NSIS/makensis.exe
PREFIX="$("$PY" -c 'import sys; print(sys.prefix)')"
rm -rf "$PREFIX/NSIS" && cp -R "$TOOLS/NSIS" "$PREFIX/NSIS"
printf '#!/bin/sh\nexport NSISDIR="%s"\nexec "%s" "$@"\n' "${NSISDIR:-$PREFIX/NSIS}" "$MAKENSIS" > "$PREFIX/NSIS/makensis.exe"
chmod +x "$PREFIX/NSIS/makensis.exe"
# constructor asks conda.exe for its version and options by running it, which a Mac cannot do: state them here
# CONDA_SUBDIR: without it the solver takes the macOS/Unix variants of noarch packages (e.g. pyopengl, ipython)
CACHE="$OUT/conda-cache"
rm -rf "$CACHE"
CONDA_REMOTE_MAX_RETRIES=8 CONDA_FETCH_THREADS=4 CONDA_SUBDIR=win-64 CONDA_OVERRIDE_WIN=10 CONDA_SOLVER="${CONDA_SOLVER:-libmamba}" "$PY" -c '
import sys
from constructor import main as m
recipe, out, exe, version = sys.argv[1:]
m.identify_conda_exe = lambda *a: (m.StandaloneExe.CONDA, version)
m._conda_exe_supports_logging = lambda *a: True
m._win_install_needs_python_exe = lambda *a: True
sys.argv = ["constructor", recipe, "--platform", "win-64", "--conda-exe", exe, "--output-dir", out, "--cache-dir", out + "/conda-cache"]
sys.exit(m.main())
' "$RECIPE" "$OUT" "$TOOLS/standalone_conda/conda.exe" "$STANDALONE"
"$PY" -c '
import glob, json, sys
n, bad = 0, []
for f in glob.glob(sys.argv[1] + "/win-64/*/info/index.json"):
    j = json.load(open(f, encoding="utf-8"))
    n += 1
    if any(d.split()[0] in ("__unix", "__osx", "__linux") for d in j.get("depends", [])):
        bad.append(j["name"])
print(n, "packages; variants for another system:", bad)
sys.exit(1 if bad or not n else 0)
' "$CACHE" || { echo "wrong package variants: do not use this installer" >&2; exit 1; }
ls -lh "$OUT"/*.exe
