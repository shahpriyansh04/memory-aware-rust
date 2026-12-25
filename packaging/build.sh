#!/bin/sh
# Build a redistributable, per-user package on the target platform.
set -eu
umask 077
cd "$(dirname "$0")/.."
out=${1:-target/packages}
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
host=$(rustc -vV | sed -n 's/^host: //p')
case "$host" in *-linux-*|*-apple-darwin) ;; *) echo "Use build.ps1 on Windows" >&2; exit 1;; esac
cargo build --locked --release --bins
target=${CARGO_TARGET_DIR:-target}/release
version=$("$target/memory-aware" version)
pkg="memory-aware-$version-$host"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
stage=$work/$pkg
mkdir -p "$stage/bin"
for name in memory-aware acceptance gate proof; do
    install -m 755 "$target/$name" "$stage/bin/$name"
    if [ -n "${MAC_SIGN_ID:-}" ]; then codesign --force --options runtime --timestamp --sign "$MAC_SIGN_ID" "$stage/bin/$name"; fi
done
cp packaging/install.sh packaging/check.sh README.md docs/acceptance.md "$stage/"
cargo tree --locked --prefix none --target "$host" --format '{p} {l}' --edges normal,build --no-dedupe | LC_ALL=C sort -u > "$stage/dependencies.txt"
cp Cargo.lock "$stage/"
sha() {
    if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi
}
(cd "$stage" && sha bin/* README.md acceptance.md install.sh check.sh dependencies.txt Cargo.lock > SHA256SUMS)
if [ -z "${GPG_SIGN_KEY:-}" ]; then archive=$pkg-UNSIGNED.tar.gz; else archive=$pkg.tar.gz; fi
tar -C "$work" -czf "$out/$archive" "$pkg"
(cd "$out" && sha "$archive" > "$archive.sha256")
if [ -n "${GPG_SIGN_KEY:-}" ]; then gpg --batch --yes --armor --local-user "$GPG_SIGN_KEY" --detach-sign "$out/$archive"; fi
echo "$out/$archive"
