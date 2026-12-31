#!/bin/sh
# Called by the launcher. Python packages and the upstream MLX-LM snapshot
# are installed outside the tracked sources.
set -eu
cd "$ENGINE"
command -v uv >/dev/null || { echo "Install uv first." >&2; exit 1; }
command -v python3.12 >/dev/null || { echo "Python 3.12 is required." >&2; exit 1; }
xcrun --find clang++ >/dev/null
mkdir -p "$RUNTIME"
if [ ! -x "$PY" ]; then
    python3.12 -m venv --without-pip "$RUNTIME/venv"
fi
if [ ! -e "$RUNTIME/.packages-ready" ]; then
    test ! -e "$RUNTIME/packages" || { echo "Partial installation. Use a new TASOR_HOME." >&2; exit 1; }
    uv pip install --no-cache --python "$PY" --target "$RUNTIME/packages" --no-deps --only-binary :all: -r fast/requirements.lock
    cp fast/requirements.lock "$RUNTIME/.packages-ready"
fi
cmp -s fast/requirements.lock "$RUNTIME/.packages-ready" || { echo "Package versions changed. Use a new TASOR_HOME." >&2; exit 1; }
rev=bd0c171d51c5791b9640688ae23b915cf3fdf4b5
expected=77fb91d0de3ca9c5016ff1dc64231a86c897639896464fbf2a27946be4e328dd
if [ ! -e "$RUNTIME/mlx-lm-src" ]; then
    archive="$RUNTIME/mlx-lm-$rev.tar.gz"
    curl --retry 3 -fLsS "https://codeload.github.com/ml-explore/mlx-lm/tar.gz/$rev" -o "$archive"
    printf '%s  %s\n' "$expected" "$archive" | shasum -a 256 -c -
    mkdir "$RUNTIME/mlx-lm-src"
    tar -xzf "$archive" -C "$RUNTIME/mlx-lm-src" --strip-components=1
    if [ ! -e "$RUNTIME/mlx-lm-src/mlx_lm/_version.py" ]; then
        echo '__version__="0.32.2.dev0+bd0c171"' > "$RUNTIME/mlx-lm-src/mlx_lm/_version.py"
    fi
    echo "$rev" > "$RUNTIME/.mlx-lm-revision"
fi
test "$(cat "$RUNTIME/.mlx-lm-revision")" = "$rev"
test -f "$RUNTIME/mlx-lm-src/mlx_lm/models/lfm3/model.py"
sh fast/scripts/build_metal.sh
