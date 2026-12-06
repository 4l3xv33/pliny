#!/usr/bin/env bash
# Install the pinned Linux x86-64 Qwen model and runtime into this checkout.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cache="$root/.local-llm"
release=b7300
model=Qwen3-4B-Instruct-2507-Q4_K_M.gguf
revision=a06e946bb6b655725eafa393f4a9745d460374c9
repo=unsloth/Qwen3-4B-Instruct-2507-GGUF
archive="llama-$release-bin-ubuntu-vulkan-x64.tar.gz"
runtime="$cache/runtime-$release"

if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "The bundled runtime targets Linux x86-64." >&2
    exit 1
fi
mkdir -p "$cache"/{bin,build} "$root/models/llm"
exec 9>"$cache/setup.lock"
flock 9

# Keep interrupted downloads resumable. Install each file only after validating it.
matches_hash() {
    local actual
    [[ -f $1 ]] || return 1
    actual=$(sha256sum < "$1")
    [[ ${actual%% *} == "$2" ]]
}

fetch() {
    local url=$1 path=$2 digest=$3
    if matches_hash "$path" "$digest"; then
        return
    fi
    if matches_hash "$path.partial" "$digest"; then
        mv -f -- "$path.partial" "$path"
        return
    fi
    echo "Downloading $(basename "$path")"
    curl --fail --location --show-error --silent --retry 3 --continue-at - \
        --output "$path.partial" "$url"
    if ! matches_hash "$path.partial" "$digest"; then
        # Preserve the bad transfer for inspection and restart cleanly next time.
        mv -f -- "$path.partial" "$path.failed"
        echo "Checksum mismatch for $(basename "$path"). Rerun setup to download again." >&2
        exit 1
    fi
    mv -f -- "$path.partial" "$path"
}

if [[ ! -x "$runtime/llama-server" ]]; then
    fetch "https://github.com/ggml-org/llama.cpp/releases/download/$release/$archive" \
        "$cache/build/$archive" 10b61a9588bcbf1860ec227d996b885be351db2feaa490bdeacab5e13da69a68
    stage=$(mktemp -d "$cache/build/unpack.XXXXXXXX")
    tar -xzf "$cache/build/$archive" --no-same-owner -C "$stage"
    "$stage/llama-$release/llama-server" --version >/dev/null
    mv -- "$stage/llama-$release" "$runtime"
    rmdir -- "$stage"
fi
ln -sfn "../runtime-$release/llama-server" "$cache/bin/llama-server"

fetch "https://huggingface.co/$repo/resolve/$revision/$model?download=true" \
    "$root/models/llm/$model" 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
echo "Qwen weights ready in $root/models/llm; llama.cpp runtime ready in $cache"
