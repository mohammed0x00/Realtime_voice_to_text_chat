import subprocess
from piper import PiperVoice

voice = PiperVoice.load("en_US-danny-low.onnx")
text = "Welcome to the world of real-time speech synthesis using Piper!"

gen = voice.synthesize(text)

# Grab the first chunk to learn sample rate / channels
first = next(gen)
sr = first.sample_rate           # e.g., 22050 or 16000
ch = first.sample_channels       # usually 1 (mono)
sw = first.sample_width          # bytes per sample; Piper is typically 2 (16-bit)

# Map sample width to ffplay sample format
fmt = {1: "u8", 2: "s16le", 3: "s24le", 4: "s32le"}[sw]

# Start ffplay with the right raw-audio params
ff = subprocess.Popen(
    ["ffplay", "-nodisp", "-autoexit",
     "-f", fmt, "-ar", str(sr), "-ac", str(ch),
     "-i", "pipe:0"],
    stdin=subprocess.PIPE,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)

# Feed audio: the first chunk we already have, then the rest
ff.stdin.write(first.audio_int16_bytes)
for chunk in gen:
    ff.stdin.write(chunk.audio_int16_bytes)

ff.stdin.close()
ff.wait()
