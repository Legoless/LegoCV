#!/bin/bash
# Xcode ships llvm-nm but not llvm-objcopy. Extract just that tool from
# Rust's standalone LLVM 21 tools package. No Rust installation is needed.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
case "$(uname -m)" in
    arm64)
        arch=aarch64
        tool_sha=278983145c8028326b21a6ee602cf66f216bfc1bae35e9bc44d496f0b2a8b679
        sha=c4ec87d184c806582cde0314698f88b60ac4f63dbc8857a16314726e1d43585a ;;
    x86_64)
        arch=x86_64
        tool_sha=332f28f227512d0d2fa921165f938c5902075184c4e63b1729aa2fee160262a6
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
echo "$tool_sha  $cache/llvm-objcopy" | shasum -a 256 -c --quiet -
exec "$cache/llvm-objcopy" "$@"
