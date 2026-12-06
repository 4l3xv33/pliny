"""Local speech subprocess entry point, run with PLINY's isolated speech Python."""

import sys
import wave
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"


def main():
    action, filename = sys.argv[1:]
    if action == "transcribe":
        from faster_whisper import WhisperModel

        model = WhisperModel(str(MODELS / "stt" / "whisper-base.en"), device="cpu",
                             compute_type="int8", local_files_only=True)
        segments, _ = model.transcribe(filename, language="en", vad_filter=True,
                                       vad_parameters={"min_speech_duration_ms": 80,
                                                       "speech_pad_ms": 150},
                                       condition_on_previous_text=False)
        print(" ".join(segment.text.strip() for segment in segments).strip())
    elif action == "speak":
        from piper_tts import PiperVoice

        voice = PiperVoice.load(str(MODELS / "tts" / "piper-lessac" / "en_US-lessac-medium.onnx"))
        with wave.open(filename, "wb") as audio:
            voice.synthesize_wav(sys.stdin.read(), audio)
    else:
        raise ValueError(f"Unknown speech action {action}")


if __name__ == "__main__":
    main()
