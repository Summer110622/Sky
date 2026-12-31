#!/bin/sh
# Install, run, remove one package against a fixed host binary.
# usage: core/e2e.sh APINFER PACKAGE_DIR MODEL_DIR EXPECTED_TXT EXPECTED_ID
# Prints "e2e PASS" only if every step held. Run it where no other plugin is installed.
set -eu
bin=$1 pkg=$2 model=$3 expected=$4
field() { sed -n "s/^$1  *//p" "$pkg/plugin.manifest" | tr -d ' \r'; }
id=$(field id) version=$(field version) device=$(field device)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
root=$tmp/plugins; mkdir "$root"
fail() { echo "e2e FAIL plugin=$id: $1"; exit 1; }
case "$5:$id:$device" in
    cpu-ref:cpu-ref:cpu|cuda:cuda:cuda) ;;
    *) fail "unexpected package or device for $5" ;;
esac
hash() { sha256sum "$bin" | cut -d' ' -f1; }
refuse() {   # $1: when, $2: expected reason, then options
    when=$1 reason=$2; shift 2
    if "$bin" run "$model" --root "$root" "$@" >"$tmp/out" 2>"$tmp/err"; then fail "$when: ran without a plugin"; fi
    test ! -s "$tmp/out" || fail "$when: printed output"
    grep -q "$reason" "$tmp/err" || fail "$when: $(cat "$tmp/err")"
    echo "refused $when: $(cat "$tmp/err")"
}
infer() {    # $1: label, then options
    label=$1; shift
    "$bin" run "$model" --root "$root" --expect "$expected" "$@" >"$tmp/out" 2>&1 || { cat "$tmp/out"; fail "$label run"; }
    sed "s/^/[$label] /" "$tmp/out"
    grep -q '^expect ok ' "$tmp/out" || fail "$label expectation missing"
    awk '/^output / {n++; if ($2!="logits" || $3!="shape=8,2" || NF!=19) exit 1}
         END {if (n!=1) exit 1}' "$tmp/out" || fail "$label logits"
    sed -n 's/^node=[^ ]* //p' "$tmp/out" >"$tmp/got"
    for op in linear relu linear; do
        echo "op=$op plugin=$id version=$version device=$device layout=dense dtype=f32 copies=0"
    done >"$tmp/want"
    cmp -s "$tmp/got" "$tmp/want" || fail "$label providers"
    test "$(sed -n 's/^node=\([^ ]*\) .*/\1/p' "$tmp/out" | sort -u | wc -l)" = 3 || fail "$label node names"
}
before=$(hash)
echo "host sha256=$before plugin=$id version=$version device=$device"
if ldd "$bin" | grep -Ei 'cuda|nvidia|python'; then fail "host links a device or Python library"; fi
refuse "before install, auto" "none is installed"
refuse "before install, named" "$id is not installed" --plugin "$id"
"$bin" install "$pkg" --root "$root"
"$bin" doctor --root "$root" || fail doctor
infer auto
infer named --plugin "$id" --bench
"$bin" remove "$id" --root "$root"
test -z "$(ls -A "$root")" || fail "files left after remove"
refuse "after remove, auto" "none is installed"
refuse "after remove, named" "$id is not installed" --plugin "$id"
test "$(hash)" = "$before" || fail "host changed"
echo "e2e PASS plugin=$id device=$device host sha256=$before"
