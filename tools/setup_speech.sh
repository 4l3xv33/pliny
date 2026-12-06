#!/usr/bin/env bash
# Install PLINY's local English speech models and CPU inference environment.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
env_dir="$root/.local-llm/speech-venv"
mkdir -p "$root/.local-llm" "$root/models"
exec 9>"$root/.local-llm/speech-setup.lock"
flock 9

packages=(faster-whisper==1.2.1 piper-tts==1.9.0)
if command -v uv >/dev/null; then
    if [[ ! -x "$env_dir/bin/python" ]]; then
        uv venv --python python3 "$env_dir"
    fi
    uv pip install --python "$env_dir/bin/python" "${packages[@]}"
else
    python3 -m venv "$env_dir"
    "$env_dir/bin/python" -m pip install "${packages[@]}"
fi

fetch() {
    local url=$1 target=$2 digest=$3
    mkdir -p "$(dirname -- "$target")"
    if [[ -f "$target" ]] && echo "$digest  $target" | sha256sum --check --status; then
        return
    fi
    curl --fail --location --retry 3 --show-error --silent --output "$target.partial" "$url"
    echo "$digest  $target.partial" | sha256sum --check --status || {
        echo "Checksum mismatch for $target" >&2
        return 1
    }
    mv -- "$target.partial" "$target"
}

whisper=https://huggingface.co/Systran/faster-whisper-base.en/resolve/3d3d5dee26484f91867d81cb899cfcf72b96be6c
piper=https://huggingface.co/rhasspy/piper-voices/resolve/a6a610ca99eea18a5730d7db5b46ad129b80d5ac/en/en_US/lessac/medium
fetch "$whisper/config.json?download=true" "$root/models/stt/whisper-base.en/config.json" f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb
fetch "$whisper/model.bin?download=true" "$root/models/stt/whisper-base.en/model.bin" 2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef
fetch "$whisper/tokenizer.json?download=true" "$root/models/stt/whisper-base.en/tokenizer.json" 929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df
fetch "$whisper/vocabulary.txt?download=true" "$root/models/stt/whisper-base.en/vocabulary.txt" ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf
fetch "$piper/MODEL_CARD?download=true" "$root/models/tts/piper-lessac/MODEL_CARD" ce49eb457742208166d399a40cdec2c7fa9db77960930031564ab56f12882645
fetch "$piper/en_US-lessac-medium.onnx?download=true" "$root/models/tts/piper-lessac/en_US-lessac-medium.onnx" 5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f
fetch "$piper/en_US-lessac-medium.onnx.json?download=true" "$root/models/tts/piper-lessac/en_US-lessac-medium.onnx.json" efe19c417bed055f2d69908248c6ba650fa135bc868b0e6abb3da181dab690a0
echo "Whisper and Piper ready in $root/models"
