#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FRAMEWORK="${MINIMLX_PYTHON_FRAMEWORK:-/Library/Frameworks/Python.framework/Versions/3.13}"
SITE_PACKAGES="${MINIMLX_SITE_PACKAGES:-$ROOT/.venv/lib/python3.13/site-packages}"
OUTPUT="${MINIMLX_PACKAGE_OUTPUT:-$ROOT/dist}"
APP_OUTPUT="${MINIMLX_APP_OUTPUT:-}"
IDENTITY="${MINIMLX_SIGN_IDENTITY:--}"
VERSION="$("$ROOT/.venv/bin/python" "$ROOT/tools/version.py")"
if [[ "$IDENTITY" == "-" ]]; then
    IMAGE="$OUTPUT/MiniMLX-$VERSION-test-arm64.dmg"
else
    IMAGE="$OUTPUT/MiniMLX-$VERSION-arm64.dmg"
fi
[[ ! -e "$IMAGE" ]] || { echo "Refusing to overwrite existing image: $IMAGE" >&2; exit 1; }
WORK="$(mktemp -d "${TMPDIR:-/tmp}/minimlx-package.XXXXXXXX")"
trap 'rm -rf "$WORK"' EXIT
sign_with_retry() {
    local attempt
    for attempt in 1 2 3; do
        codesign "$@" && return 0
        [[ "$attempt" == 3 ]] || sleep 2
    done
    return 1
}
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo 'Apple Silicon macOS is required.' >&2; exit 1; }
[[ -f "$FRAMEWORK/Python" && -d "$SITE_PACKAGES" ]] || { echo 'Python framework or site-packages not found.' >&2; exit 1; }
[[ -f "$ROOT/licenses/MLX-VLM-MIT.txt" ]] || { echo 'Required third-party license text is missing.' >&2; exit 1; }
mkdir -p "$OUTPUT" "$WORK/python/bin" "$WORK/python/lib"
cp "$FRAMEWORK/Python" "$WORK/python/Python"
cp "$FRAMEWORK/Resources/Python.app/Contents/MacOS/Python" "$WORK/python/bin/python3.13"
cp -R "$FRAMEWORK/lib/python3.13" "$WORK/python/lib/"
cp -R "$FRAMEWORK/lib/"*.dylib "$WORK/python/lib/"
# Tk is not used by the application and otherwise pulls in a separate GUI framework.
rm -f "$WORK/python/lib/python3.13/lib-dynload/"_tkinter*.so
rm -rf "$WORK/python/lib/python3.13/site-packages"
cp -R "$SITE_PACKAGES" "$WORK/python/lib/python3.13/site-packages"
# Python bytecode is mutable and would invalidate the signed app's resource
# seal when the embedded interpreter imports a module. Ship source only.
find "$WORK/python" -type d -name __pycache__ -prune -exec rm -rf {} +
find "$WORK/python" -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
# The development environment may contain optional packages that are absent
# from requirements-runtime.txt. Strip the legacy VLM package from the staged
# release runtime instead of shipping it or requiring developers to mutate
# their working virtual environment.
PACKAGED_SITE_PACKAGES="$WORK/python/lib/python3.13/site-packages"
for legacy_vlm_path in \
    "$PACKAGED_SITE_PACKAGES/mlx_vlm" \
    "$PACKAGED_SITE_PACKAGES"/mlx_vlm-*.dist-info \
    "$PACKAGED_SITE_PACKAGES"/mlx_vlm-*.egg-info; do
    [[ -e "$legacy_vlm_path" || -L "$legacy_vlm_path" ]] || continue
    rm -rf "$legacy_vlm_path"
done
# A framework installation embeds absolute load commands. Rewrite them relative
# to each binary so the copied runtime does not depend on /Library/Frameworks.
/usr/bin/python3 "$ROOT/packaging/relocate_python.py" "$WORK/python" "$FRAMEWORK"
cat > "$WORK/python/bin/python3" <<'WRAPPER'
#!/bin/bash
RUNTIME="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONHOME="$RUNTIME"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
exec "$RUNTIME/bin/python3.13" "$@"
WRAPPER
chmod +x "$WORK/python/bin/python3"
PYTHONNOUSERSITE=1 "$WORK/python/bin/python3" - <<'PY'
import importlib.metadata
import importlib.util
import platform
import re
import ssl
import sys

assert sys.version_info[:2] == (3, 13)
assert platform.machine() == "arm64"
assert all(importlib.util.find_spec(name) for name in ("mlx", "mlx_lm"))
assert importlib.util.find_spec("mlx_vlm") is None
try:
    importlib.metadata.distribution("mlx-vlm")
except importlib.metadata.PackageNotFoundError:
    pass
else:
    raise AssertionError("mlx-vlm distribution metadata remains in the release runtime")
for distribution in importlib.metadata.distributions():
    for requirement in distribution.requires or ():
        if re.match(r"^\s*mlx[-_]vlm(?:\s|[<>=!~;\[]|$)", requirement, re.IGNORECASE):
            raise AssertionError(
                f"{distribution.metadata.get('Name')} still requires mlx-vlm: {requirement}"
            )
PY
(cd "$ROOT" && XDG_CACHE_HOME="$WORK/cache" CLANG_MODULE_CACHE_PATH="$WORK/clang-cache" cargo build --release -p minimlx-gpui)
APP="$WORK/MiniMLX.app"
RES="$APP/Contents/Resources"
mkdir -p "$APP/Contents/MacOS" "$RES/tools" "$RES/Resources"
cp "$ROOT/target/release/minimlx-gpui" "$APP/Contents/MacOS/MiniMLX"
cp "$ROOT/crates/minimlx-gpui/assets/brand/AppIcon.icns" "$RES/AppIcon.icns"
cp "$ROOT/LICENSE" "$ROOT/NOTICE" "$RES/"
cp -R "$ROOT/licenses" "$RES/licenses"
[[ -f "$RES/licenses/MLX-VLM-MIT.txt" ]] || {
    echo 'Required third-party license text is missing from the app bundle.' >&2
    exit 1
}
cp -R "$WORK/python" "$RES/runtime"
# Package committed runtime sources only, excluding unrelated local experiments.
mkdir -p "$RES/python"
while IFS= read -r -d '' source_file; do
    mkdir -p "$RES/$(dirname "$source_file")"
    cp "$ROOT/$source_file" "$RES/$source_file"
done < <(git -C "$ROOT" ls-files -z -- python)
cp -R "$ROOT/Resources/BenchmarkCorpus" "$RES/Resources/BenchmarkCorpus"
cp "$ROOT/tools/benchmark_context_matrix.py" "$RES/tools/"
find "$RES/python" -type d -name __pycache__ -prune -exec rm -rf {} +
if find "$RES/runtime" \( -type d -name __pycache__ -o -type f \( -name '*.pyc' -o -name '*.pyo' \) \) -print -quit | grep -q .; then
    echo 'Python bytecode remains in the signed runtime bundle.' >&2
    exit 1
fi
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>MiniMLX</string>
<key>CFBundleDisplayName</key><string>MiniMLX</string>
<key>CFBundleIdentifier</key><string>com.minimlx.app</string>
<key>CFBundleExecutable</key><string>MiniMLX</string>
<key>CFBundleIconFile</key><string>AppIcon</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>$VERSION</string>
<key>CFBundleVersion</key><string>$VERSION</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
plutil -lint "$APP/Contents/Info.plist"
if [[ "$IDENTITY" == "-" ]]; then
    codesign --force --deep --sign - "$APP"
else
    # Sign nested Mach-O code before sealing the application bundle.
    while IFS= read -r -d '' item; do
        if file -b "$item" | grep -q 'Mach-O'; then
            sign_with_retry --force --sign "$IDENTITY" --timestamp --options runtime \
                --entitlements "$ROOT/packaging/runtime.entitlements" "$item"
        fi
    done < <(find "$RES/runtime" -type f -print0)
    sign_with_retry --force --sign "$IDENTITY" --timestamp --options runtime \
        --entitlements "$ROOT/packaging/runtime.entitlements" "$APP"
fi
codesign --verify --deep --strict "$APP"
if [[ -n "$APP_OUTPUT" ]]; then
    [[ ! -e "$APP_OUTPUT" ]] || {
        echo "Refusing to overwrite existing app bundle: $APP_OUTPUT" >&2
        exit 1
    }
    mkdir -p "$(dirname "$APP_OUTPUT")"
    ditto "$APP" "$APP_OUTPUT"
    codesign --verify --deep --strict "$APP_OUTPUT"
    echo "App bundle: $APP_OUTPUT"
fi
mkdir "$WORK/dmg"
ditto "$APP" "$WORK/dmg/MiniMLX.app"
codesign --verify --deep --strict "$WORK/dmg/MiniMLX.app"
ln -s /Applications "$WORK/dmg/Applications"
hdiutil create -volname MiniMLX -srcfolder "$WORK/dmg" -format UDZO "$IMAGE"
if [[ "$IDENTITY" != "-" ]]; then
    sign_with_retry --force --sign "$IDENTITY" --timestamp "$IMAGE"
fi
(cd "$(dirname "$IMAGE")" && shasum -a 256 "$(basename "$IMAGE")") > "$IMAGE.sha256"
echo "Image: $IMAGE"
echo 'Not notarized: this image is not ready for public release.'
