#!/bin/bash
# Xcode ships llvm-nm but not llvm-objcopy. Extract just that tool from
# Rust's standalone LLVM 21 tools package. No Rust installation is needed.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
case "$(uname -m)" in
    arm64)
        arch=aarch64
        sha=c4ec87d184c806582cde0314698f88b60ac4f63dbc8857a16314726e1d43585a ;;
    x86_64)
        arch=x86_64
        sha=8b701394bbb3d47160e42237fb00365b7a3cbd3f5aec152a1d7abd315ceccd47 ;;
    *) echo "Unsupported Mac host architecture" >&2; exit 1 ;;
esac
target=$arch-apple-darwin
package=llvm-tools-1.93.0-$target
cache="$root/local/apple/$package"
if [[ ! -x "$cache/llvm-objcopy" ]]; then
    mkdir -p "$cache"
    tmp=$(mktemp -d "$cache/download.XXXXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    curl -fsSL --retry 3 "https://static.rust-lang.org/dist/2026-01-22/$package.tar.xz" -o "$tmp/tools.tar.xz"
    echo "$sha  $tmp/tools.tar.xz" | shasum -a 256 -c - >&2
    tar -xOf "$tmp/tools.tar.xz" "$package/llvm-tools-preview/lib/rustlib/$target/bin/llvm-objcopy" > "$tmp/tool"
    chmod 700 "$tmp/tool"
    mv "$tmp/tool" "$cache/llvm-objcopy"
    rm -rf "$tmp"
    trap - EXIT
fi
exec "$cache/llvm-objcopy" "$@"
