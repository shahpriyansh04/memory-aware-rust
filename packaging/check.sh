#!/bin/sh
# Run only inside an extracted package. Optional argument is a previous extracted folder.
set -eu
umask 077
cd "$(dirname "$0")"
trial=$(mktemp -d)
trap 'rm -rf -- "$trial"' EXIT
export HOME="$trial/home" MA_PREFIX="$trial/install" XDG_DATA_HOME="$trial/data"
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
case "$(uname)" in Darwin) data="$HOME/Library/Application Support/memory-aware";; *) data="$XDG_DATA_HOME/memory-aware";; esac
mkdir -p "$HOME" "$data/models"
echo preserve > "$data/models/marker"
if [ "$#" = 1 ]; then sh "$1/install.sh"; fi
sh ./install.sh
"$MA_PREFIX/bin/memory-aware" version
"$MA_PREFIX/bin/memory-aware" catalog >/dev/null
"$MA_PREFIX/bin/acceptance" --quick --out "$trial/check" --parts g2_service memory
sh ./install.sh remove
test ! -e "$MA_PREFIX/bin/memory-aware"
test "$(cat "$data/models/marker")" = preserve
echo "Isolated service and package lifecycle passed"
