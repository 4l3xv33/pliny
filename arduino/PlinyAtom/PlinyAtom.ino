#include <M5Unified.h>
#include "greeting_audio.h"

constexpr uint32_t sampleRate = 16000;
constexpr size_t chunkSize = 320;
int16_t samples[2][chunkSize];
size_t oldest = 0;
bool ready = false;
bool sending = false;

void startMicrophone() {
  oldest = 0;
  ready = M5.Mic.begin()
       && M5.Mic.record(samples[0], chunkSize, sampleRate)
       && M5.Mic.record(samples[1], chunkSize, sampleRate);
}

// Host sends 16-bit little-endian mono PCM only after the board grants a block.
void playHostAudio() {
  const String command = Serial.readStringUntil('\n');
  unsigned int rate = 0, bytes = 0;
  if (sscanf(command.c_str(), "PLAY %u %u", &rate, &bytes) != 2 ||
      !bytes || (bytes & 1) || bytes > 4 * 1024 * 1024 || rate < 8000 || rate > 48000) {
    Serial.println("AUDIO ERROR invalid request");
    return;
  }
  int16_t* pcm = static_cast<int16_t*>(ps_malloc(bytes));
  if (!pcm) {
    Serial.println("AUDIO ERROR no playback memory");
    return;
  }
  if (sending) Serial.print("PLINY-WAV-1 END\n");
  sending = ready = false;
  M5.Mic.end();
  size_t offset = 0;
  while (offset < bytes) {
    const size_t count = min(static_cast<size_t>(bytes) - offset, size_t(1024));
    Serial.println("AUDIO NEXT");
    if (Serial.readBytes(reinterpret_cast<uint8_t*>(pcm) + offset, count) != count) break;
    offset += count;
  }
  const bool played = offset == bytes && M5.Speaker.begin() &&
      M5.Speaker.playRaw(pcm, bytes / 2, rate);
  if (played) while (M5.Speaker.isPlaying()) delay(2);
  M5.Speaker.end();
  free(pcm);
  startMicrophone();
  Serial.println(played && ready ? "AUDIO DONE" : "AUDIO ERROR transfer or codec");
}

void setup() {
  Serial.setRxBufferSize(4096);
  Serial.begin(921600);
  M5.begin();
  Serial.setTimeout(4000);
  M5.Speaker.setVolume(100);
  delay(300);
  M5.Speaker.playWav(plinyVoice, sizeof(plinyVoice));
  while (M5.Speaker.isPlaying()) delay(5);
  M5.Speaker.end();

  // Keep the codec warm. Only button-held audio is sent to the laptop.
  startMicrophone();
}

void loop() {
  if (Serial.available()) {
    playHostAudio();
    return;
  }
  if (!ready || M5.Mic.isRecording() == 2) {
    delay(1);
    return;
  }

  M5.update();
  const bool pressed = M5.BtnA.isPressed() && Serial;
  if (sending && pressed) {
    for (auto& sample : samples[oldest]) {
      sample = constrain(static_cast<int>(sample) * 2, -32768, 32767);
    }
    Serial.print("PCM\n");
    Serial.write(reinterpret_cast<const uint8_t*>(samples[oldest]), sizeof(samples[oldest]));
  } else if (pressed) {
    Serial.print("PLINY-WAV-1 BEGIN\n");
  } else if (sending && Serial) {
    Serial.print("PLINY-WAV-1 END\n");
  }
  sending = pressed;

  // The other buffer is filling while this one is being sent over USB.
  ready = M5.Mic.record(samples[oldest], chunkSize, sampleRate);
  oldest ^= 1;
  if (!ready && sending) Serial.print("PLINY-WAV-1 ERROR\n");
}
