#!/bin/sh
# Build Sky from the reviewed source revision. No sudo or shell profile edits.
set -eu
usage() { echo 'Usage: sh install.sh [cpu|cuda|core]  (default: cpu)'; }
case "${1:-cpu}" in
    cpu) backend=cpu-ref ;;
    cuda) backend=cuda ;;
    core) backend= ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
[ "$#" -le 1 ] || { usage >&2; exit 2; }
die() { echo "Sky: $*" >&2; exit 1; }
[ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || die 'Linux x86-64 is required.'
for tool in git make "${CXX:-g++}" install; do
    command -v "$tool" >/dev/null || die "Missing tool: $tool"
done
if [ "$backend" = cuda ]; then
    command -v nvcc >/dev/null || die 'CUDA Toolkit (nvcc) is required.'
fi
revision=54ebb90b5ebc4cd1f220cd4268cc58bc73e54c74
bin="$HOME/.local/bin/apinfer"
root="${APINFER_PLUGINS:-$HOME/.local/share/apinfer/plugins}"
if [ -n "$backend" ] && [ -e "$root/$backend" ]; then
    die "$backend already exists in $root. Remove it explicitly before reinstalling."
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
git clone --no-checkout https://github.com/Summer110622/Sky.git "$tmp/src"
git -C "$tmp/src" checkout --quiet --detach "$revision"
if [ ! -e "$bin" ] && [ ! -L "$bin" ]; then
    make -C "$tmp/src" core
    mkdir -p "$HOME/.local/bin"
    install -m 755 "$tmp/src/build/apinfer" "$bin"
else
    [ -x "$bin" ] || die "Cannot execute $bin"
    echo "Using existing runtime: $bin"
fi
if [ -n "$backend" ]; then
    make -C "$tmp/src" "$backend"
    "$bin" install "$tmp/src/build/packages/$backend" --root "$root"
fi
echo "Runtime: $bin"
"$bin" list --root "$root"
