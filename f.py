
#!/usr/bin/env python3

"""
Real-time speech-to-text with Vosk (CPU-only, offline).

Usage:
  python realtime_vosk.py --model /path/to/vosk-model  [--device 0] [--samplerate 16000] [--list-devices]

Tips:
- Download a Vosk acoustic model and unzip it, e.g.:
    English small:  vosk-model-small-en-us-0.15
    English full:   vosk-model-en-us-0.22
    Arabic:         vosk-model-ar-0.22
- Choose 16 kHz mono models for lowest CPU usage if possible.

Dependencies:
  pip install vosk sounddevice

Tested on Linux/macOS/Windows.

Press Ctrl+C to stop.
"""

import argparse
import json
import queue
import sys
import time

import pyttsx3

import sounddevice as sd
from vosk import Model, KaldiRecognizer

# Initialize arguments with default values
arg_model = "./small-model"
arg_device = 6
arg_samplerate = 16000
arg_blocksize = 8000
arg_list_devices = False
arg_print_partials = False
arg_vad_silence_ms = 800
arg_max_utterance_ms = 15000

# Initialize text-to-speech engine
engine = pyttsx3.init()
engine.setProperty("rate", 100)      # words per minute
engine.setProperty("volume", 1.0)    # 0.0 to 1.0

def list_devices_and_exit():
    print(sd.query_devices())
    sys.exit(0)
    
def main():
    if arg_list_devices:
        list_devices_and_exit()

    # Prepare audio queue
    audio_q = queue.Queue()

    # Configure input stream
    device_info = sd.query_devices(arg_device, 'input')
    samplerate = int(device_info['default_samplerate']) if arg_samplerate <= 0 else arg_samplerate

    # Load model
    print(f"Loading Vosk model from: {arg_model}")
    model = Model(arg_model)
    rec = KaldiRecognizer(model, samplerate)
    rec.SetWords(True)

    # Simple VAD/endpointing helpers
    SILENCE_THRESHOLD = 1e-4  # energy threshold (simple RMS-based)
    SILENCE_MS = arg_vad_silence_ms
    MAX_UTTER_MS = arg_max_utterance_ms

    last_voice_ts = time.time()
    utter_start_ts = None

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"[sounddevice] {status}", file=sys.stderr)
        # Convert to bytes for recognizer
        audio_q.put(bytes(indata))

    # Compute simple energy to detect silence
    import numpy as np
    def is_silence(block_bytes, dtype='int16'):
        if not block_bytes:
            return True
        # Convert raw bytes to numpy array (assuming default sounddevice dtype)
        arr = np.frombuffer(block_bytes, dtype=np.int16)
        if arr.size == 0:
            return True
        rms = np.sqrt(np.mean(arr.astype(np.float32)**2)) / 32768.0
        return rms < SILENCE_THRESHOLD

    try:
        with sd.RawInputStream(samplerate=samplerate,
                               blocksize=arg_blocksize,
                               device=arg_device,
                               dtype='int16',
                               channels=1,
                               callback=audio_callback):
            print("🎙️  Listening... (Ctrl+C to stop)")
            partial_text = ""
            while True:
                try:
                    data = audio_q.get(timeout=1.0)
                except queue.Empty:
                    data = b""

                if utter_start_ts is None and data:
                    utter_start_ts = time.time()

                if rec.AcceptWaveform(data):
                    # Final result for chunk
                    result = json.loads(rec.Result())
                    text = (result.get("text") or "").strip()
                    if text:
                        print(f"\nFINAL: {text}")
                        engine.say(text)
                        engine.runAndWait()
                    partial_text = ""
                    utter_start_ts = None
                    last_voice_ts = time.time()
                else:
                    # Partial result
                    partial = json.loads(rec.PartialResult()).get("partial", "").strip()
                    if arg_print_partials and partial and partial != partial_text:
                        partial_text = partial
                        print(f"\rPARTIAL: {partial_text}", end="", flush=True)

                # Endpointing: finalize on prolonged silence
                now = time.time()
                if data and not is_silence(data):
                    last_voice_ts = now

                if utter_start_ts is not None:
                    # Force finalize if utterance too long
                    if (now - utter_start_ts) * 1000 >= MAX_UTTER_MS:
                        # Flush partial as final-ish
                        final_json = json.loads(rec.FinalResult())
                        text = (final_json.get("text") or "").strip()
                        if text:
                            print(f"\nFORCED FINAL: {text}")
                        utter_start_ts = None
                        partial_text = ""
                        continue

                    # Finalize on silence
                    if (now - last_voice_ts) * 1000 >= SILENCE_MS:
                        final_json = json.loads(rec.FinalResult())
                        text = (final_json.get("text") or "").strip()
                        if text:
                            print(f"\nFINAL: {text}")
                            engine.say(text)
                            engine.runAndWait()
                        utter_start_ts = None
                        partial_text = ""

    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
