#!/bin/sh
# Atomic replacement of individual files. Never delete an unowned executable.
set -eu
umask 077
cd "$(dirname "$0")"
prefix=${MA_PREFIX:-"$HOME/.local"}
case "$prefix" in /*) ;; *) echo "MA_PREFIX must be absolute" >&2; exit 2;; esac
action=${1:-install}
case "$action" in install|remove) ;; *) echo "Use install or remove" >&2; exit 2;; esac
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
bin=$prefix/bin
state=$prefix/share/memory-aware-rust
mkdir -p "$bin" "$state"
if [ -L "$state" ]; then echo "Refusing redirected install state" >&2; exit 1; fi
mkdir "$state/lock" || { echo "Another install is active" >&2; exit 1; }
temp=$(mktemp -d "$bin/.memory-aware-XXXXXXXX")
trap 'rm -rf -- "$temp"; rmdir "$state/lock"' EXIT
if [ -f "$state/installed" ]; then
    (cd "$prefix" && if command -v sha256sum >/dev/null; then sha256sum -c "$state/installed"; else shasum -a 256 -c "$state/installed"; fi)
else
    for file in bin/*; do
        if [ -e "$prefix/$file" ] || [ -L "$prefix/$file" ]; then echo "Existing unowned $file" >&2; exit 1; fi
    done
fi
for name in memory-aware acceptance proof gate; do
    if [ -L "$bin/$name" ] || [ -d "$bin/$name" ]; then echo "Unexpected destination" >&2; exit 1; fi
    # BSD fuser can exit successfully with no matching process. Only PID
    # output is evidence of an open executable. Allow short-lived readers.
    attempts=0
    while [ -f "$bin/$name" ]; do
        if command -v lsof >/dev/null; then
            owners=$(lsof -nP -t "$bin/$name" 2>/dev/null || true)
        elif command -v fuser >/dev/null; then
            owners=$(fuser "$bin/$name" 2>/dev/null || true)
        else
            break
        fi
        case "$owners" in *[0-9]*) ;; *) break;; esac
        if [ "$attempts" -ge 3 ]; then echo "Stop processes using $name first" >&2; exit 1; fi
        attempts=$((attempts+1))
        sleep 1
    done
done
if [ "$action" = remove ]; then
    for name in memory-aware acceptance proof gate; do rm -f -- "$bin/$name"; done
    rm -f -- "$state/installed"
    echo "Removed executables. Models, credentials and settings are retained."
    exit 0
fi
for name in memory-aware acceptance proof gate; do install -m 755 "bin/$name" "$temp/$name"; done
"$temp/memory-aware" version
for name in memory-aware acceptance proof gate; do mv -f "$temp/$name" "$bin/$name"; done
grep '  bin/' SHA256SUMS > "$state/installed"
echo "Installed under $bin"
