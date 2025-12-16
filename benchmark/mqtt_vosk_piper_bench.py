#!/usr/bin/env python3
"""
MQTT (Mosquitto) benchmark comparing:
  1) Send TEXT as text (text->text network one-way)
  2) Send AUDIO as audio (speech->speech raw network one-way)
  3) Convert AUDIO->TEXT (Vosk) then send text then TEXT->AUDIO (Piper lib)
     => speech->speech via text = STT + text network + TTS

Outputs a CSV with:
  - stt_time_us
  - tts_time_us
  - text_to_text_oneway_us
  - speech_to_speech_raw_oneway_us
  - speech_to_speech_via_text_us
  - payload sizes

Assumptions:
  - You have Mosquitto broker reachable at --broker (default 98.70.27.108)
  - dataset_dir contains pairs: X.wav and X.txt
  - Vosk model directory is available
  - Piper Python library is installed and you have an ONNX voice model

Install:
  pip install paho-mqtt vosk piper-tts
"""

import os
import io
import csv
import json
import time
import wave
import audioop
import random
import string
import threading
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import paho.mqtt.client as mqtt
from vosk import Model, KaldiRecognizer
from piper import PiperVoice


# ----------------------------
# Time utilities
# ----------------------------

def now_us() -> int:
    # Common microsecond timestamp embedded in payload
    return time.time_ns() // 1000


def rand_id(prefix="id") -> str:
    return prefix + "_" + "".join(random.choice(string.ascii_lowercase + string.digits) for _ in range(10))


# ----------------------------
# WAV utilities (stdlib only)
# ----------------------------

def read_file_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def wav_to_pcm16_mono_16k(wav_bytes: bytes) -> bytes:
    """
    Convert WAV bytes of arbitrary channels/rate/width -> PCM16 mono 16kHz suitable for Vosk.
    Uses stdlib wave + audioop.
    """
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        fr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    # Force 16-bit
    if sampwidth != 2:
        raw = audioop.lin2lin(raw, sampwidth, 2)
        sampwidth = 2

    # Mono
    if n_channels > 1:
        raw = audioop.tomono(raw, 2, 1.0, 1.0)

    # Resample to 16k
    if fr != 16000:
        raw, _ = audioop.ratecv(raw, 2, 1, fr, 16000, None)

    return raw


def pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int, channels: int, sample_width: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


# ----------------------------
# STT (Vosk)
# ----------------------------

class VoskSTT:
    def __init__(self, model_dir: str):
        self.model = Model(model_dir)

    def transcribe_wav_bytes(self, wav_bytes: bytes) -> Tuple[str, int]:
        """
        Returns (text, stt_time_us)
        """
        t0 = now_us()
        pcm16 = wav_to_pcm16_mono_16k(wav_bytes)
        rec = KaldiRecognizer(self.model, 16000)
        rec.AcceptWaveform(pcm16)
        result = json.loads(rec.FinalResult())
        text = (result.get("text") or "").strip()
        t1 = now_us()
        return text, (t1 - t0)


# ----------------------------
# TTS (Piper Python library)
# ----------------------------

class PiperTTS:
    def __init__(self, onnx_path: str):
        self.voice = PiperVoice.load(onnx_path)

    def synth_to_wav_bytes(self, text: str) -> Tuple[bytes, int]:
        """
        Returns (wav_bytes, tts_time_us)
        Uses PiperVoice.synthesize generator and packs raw PCM into WAV bytes.
        """
        t0 = now_us()

        gen = self.voice.synthesize(text)

        # First chunk gives format
        first = next(gen)
        sr = first.sample_rate
        ch = first.sample_channels
        sw = first.sample_width  # bytes per sample (usually 2)

        pcm = bytearray()
        pcm += first.audio_int16_bytes

        for chunk in gen:
            pcm += chunk.audio_int16_bytes

        wav_bytes = pcm_to_wav_bytes(bytes(pcm), sr, ch, sw)

        t1 = now_us()
        return wav_bytes, (t1 - t0)


# ----------------------------
# MQTT Harness
# ----------------------------

TOPIC_TEXT = "bench/text"
TOPIC_AUDIO = "bench/audio"
TOPIC_ACK = "bench/ack"

@dataclass
class AckWait:
    event: threading.Event
    ack: Optional[dict] = None


class BenchMQTT:
    """
    Emulates two clients:
      - Client A: sends payloads, waits for ACK
      - Client B: receives payloads, immediately publishes ACK with receive timestamp

    Measures one-way A->B as (rx_us - send_us) using embedded timestamps.
    """
    def __init__(self, broker_host: str, broker_port: int = 1883, qos: int = 0):
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.qos = qos

        self.client_a = mqtt.Client(client_id=rand_id("A"), clean_session=True)
        self.client_b = mqtt.Client(client_id=rand_id("B"), clean_session=True)

        self._lock = threading.Lock()
        self._waiters: Dict[str, AckWait] = {}

        self.client_a.on_message = self._on_a_message
        self.client_b.on_message = self._on_b_message

    def connect(self):
        self.client_a.connect(self.broker_host, self.broker_port, keepalive=60)
        self.client_b.connect(self.broker_host, self.broker_port, keepalive=60)

        self.client_a.loop_start()
        self.client_b.loop_start()

        # A listens for ACKs
        self.client_a.subscribe(TOPIC_ACK, qos=self.qos)

        # B listens for inbound data
        self.client_b.subscribe(TOPIC_TEXT, qos=self.qos)
        self.client_b.subscribe(TOPIC_AUDIO, qos=self.qos)

    def close(self):
        try:
            self.client_a.loop_stop()
            self.client_b.loop_stop()
        finally:
            try:
                self.client_a.disconnect()
                self.client_b.disconnect()
            except Exception:
                pass

    def _on_b_message(self, client, userdata, msg):
        rx_us = now_us()

        # TEXT payload: JSON
        if msg.topic == TOPIC_TEXT:
            obj = json.loads(msg.payload.decode("utf-8"))
            msg_id = obj["id"]
            send_us = obj["send_us"]
            ack = {"id": msg_id, "kind": "text", "send_us": send_us, "rx_us": rx_us}

            self.client_b.publish(TOPIC_ACK, json.dumps(ack).encode("utf-8"), qos=self.qos)
            return

        # AUDIO payload: header JSON + b"\n\n" + wav_bytes
        if msg.topic == TOPIC_AUDIO:
            header_b, wav_bytes = msg.payload.split(b"\n\n", 1)
            obj = json.loads(header_b.decode("utf-8"))
            msg_id = obj["id"]
            send_us = obj["send_us"]
            ack = {"id": msg_id, "kind": "audio", "send_us": send_us, "rx_us": rx_us}

            self.client_b.publish(TOPIC_ACK, json.dumps(ack).encode("utf-8"), qos=self.qos)
            return

    def _on_a_message(self, client, userdata, msg):
        if msg.topic != TOPIC_ACK:
            return
        ack = json.loads(msg.payload.decode("utf-8"))
        msg_id = ack["id"]

        with self._lock:
            waiter = self._waiters.get(msg_id)
            if waiter:
                waiter.ack = ack
                waiter.event.set()

    def send_text_oneway(self, text: str, timeout_s: float = 15.0) -> Tuple[int, int]:
        """
        Returns (one_way_us, payload_bytes)
        """
        msg_id = rand_id("m")
        send_us = now_us()

        obj = {"id": msg_id, "kind": "text", "send_us": send_us, "text": text}
        payload = json.dumps(obj).encode("utf-8")

        waiter = AckWait(event=threading.Event())
        with self._lock:
            self._waiters[msg_id] = waiter

        self.client_a.publish(TOPIC_TEXT, payload, qos=self.qos)

        if not waiter.event.wait(timeout=timeout_s):
            with self._lock:
                self._waiters.pop(msg_id, None)
            raise TimeoutError("No ACK for text message (check broker / topics / firewall).")

        with self._lock:
            self._waiters.pop(msg_id, None)

        one_way_us = waiter.ack["rx_us"] - waiter.ack["send_us"]
        return one_way_us, len(payload)

    def send_audio_oneway(self, wav_bytes: bytes, timeout_s: float = 15.0) -> Tuple[int, int]:
        """
        Returns (one_way_us, payload_bytes)
        """
        msg_id = rand_id("m")
        send_us = now_us()

        header = {"id": msg_id, "kind": "audio", "send_us": send_us}
        header_b = json.dumps(header).encode("utf-8")
        payload = header_b + b"\n\n" + wav_bytes

        waiter = AckWait(event=threading.Event())
        with self._lock:
            self._waiters[msg_id] = waiter

        self.client_a.publish(TOPIC_AUDIO, payload, qos=self.qos)

        if not waiter.event.wait(timeout=timeout_s):
            with self._lock:
                self._waiters.pop(msg_id, None)
            raise TimeoutError("No ACK for audio message (check broker / topics / firewall).")

        with self._lock:
            self._waiters.pop(msg_id, None)

        one_way_us = waiter.ack["rx_us"] - waiter.ack["send_us"]
        return one_way_us, len(payload)


# ----------------------------
# Dataset pairing
# ----------------------------

def pair_wav_txt(dataset_dir: str) -> List[Tuple[str, str, str]]:
    wavs = {}
    txts = {}
    for fn in os.listdir(dataset_dir):
        p = os.path.join(dataset_dir, fn)
        base, ext = os.path.splitext(fn)
        ext = ext.lower()
        if ext == ".wav":
            wavs[base] = p
        elif ext == ".txt":
            txts[base] = p

    keys = sorted(set(wavs.keys()) & set(txts.keys()))
    return [(k, wavs[k], txts[k]) for k in keys]


# ----------------------------
# Main benchmark
# ----------------------------

def run_benchmark(
    broker: str,
    dataset_dir: str,
    vosk_model_dir: str,
    piper_onnx: str,
    out_csv: str,
    qos: int = 0,
    limit: Optional[int] = None,
    fallback_to_ref_text_if_stt_empty: bool = True,
):
    stt = VoskSTT(vosk_model_dir)
    tts = PiperTTS(piper_onnx)

    mqtt_bench = BenchMQTT(broker, 1883, qos=qos)
    mqtt_bench.connect()

    rows = []
    try:
        pairs = pair_wav_txt(dataset_dir)
        if limit is not None:
            pairs = pairs[:limit]

        for base, wav_path, txt_path in pairs:
            ref_text = open(txt_path, "r", encoding="utf-8").read().strip()
            wav_bytes = read_file_bytes(wav_path)

            # (1) TEXT -> TEXT (network one-way)
            text_to_text_us, text_payload_bytes = mqtt_bench.send_text_oneway(ref_text)

            # (2) AUDIO -> AUDIO raw send (network one-way)
            speech_raw_us, audio_payload_bytes = mqtt_bench.send_audio_oneway(wav_bytes)

            # (3) AUDIO -> TEXT (STT)
            stt_text, stt_us = stt.transcribe_wav_bytes(wav_bytes)
            if (not stt_text) and fallback_to_ref_text_if_stt_empty:
                stt_text = ref_text

            # (3a) Send STT text over network
            stt_text_net_us, stt_text_payload_bytes = mqtt_bench.send_text_oneway(stt_text)

            # (3b) TEXT -> AUDIO (TTS) using Piper library
            synth_wav, tts_us = tts.synth_to_wav_bytes(stt_text)

            # End-to-end "speech->speech via text" (compute + net)
            speech_via_text_us = stt_us + stt_text_net_us + tts_us

            rows.append({
                "sample": base,

                "ref_text_len_bytes": len(ref_text.encode("utf-8")),
                "wav_len_bytes": len(wav_bytes),

                "text_to_text_oneway_us": text_to_text_us,
                "text_payload_bytes": text_payload_bytes,

                "speech_to_speech_raw_oneway_us": speech_raw_us,
                "audio_payload_bytes": audio_payload_bytes,

                "stt_time_us": stt_us,
                "stt_text_len_bytes": len(stt_text.encode("utf-8")),

                "stt_text_to_text_oneway_us": stt_text_net_us,
                "stt_text_payload_bytes": stt_text_payload_bytes,

                "tts_time_us": tts_us,
                "tts_wav_len_bytes": len(synth_wav),

                "speech_to_speech_via_text_us": speech_via_text_us,
            })

    finally:
        mqtt_bench.close()

    if not rows:
        raise RuntimeError("No (X.wav, X.txt) pairs found in dataset_dir.")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote CSV: {out_csv} ({len(rows)} rows)")
    print("Interpretation tips:")
    print("  - Compare audio_payload_bytes vs text_payload_bytes")
    print("  - Compare speech_to_speech_raw_oneway_us vs speech_to_speech_via_text_us")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--broker", default="98.70.27.108")
    ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--vosk_model_dir", required=True)
    ap.add_argument("--piper_onnx", required=True)
    ap.add_argument("--out_csv", default="results.csv")
    ap.add_argument("--qos", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)

    args = ap.parse_args()

    run_benchmark(
        broker=args.broker,
        dataset_dir=args.dataset_dir,
        vosk_model_dir=args.vosk_model_dir,
        piper_onnx=args.piper_onnx,
        out_csv=args.out_csv,
        qos=args.qos,
        limit=args.limit,
    )
