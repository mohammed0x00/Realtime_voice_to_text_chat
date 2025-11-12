#!/usr/bin/env python3
"""
Threaded RTP Chat Client with:
  - Piper Speech Synthesis (receive)
  - Vosk Speech Recognition (send)  [microphone OR MP3 file]
  - Periodic Keep-Alive packets
  - **Per-op microsecond timing** for STT, TTS, send, and receive
  - Logs a fixed-width, column-aligned table of events to a text file (see --logfile)
    with a final 'message' column containing the human-readable text.

Adds CLI feature flags:
  --no-tts   Disable speaking received messages
  --no-stt   Disable microphone/MP3 transcription
  --no-send  Disable sending messages (keyboard + STT)
  --no-recv  Disable receiving/printing incoming messages

Defaults: everything enabled unless you pass the corresponding --no-* flag.
"""

import argparse, base64, hmac, hashlib, os, socket, struct, threading, time, sys, random, subprocess, json, queue, shutil
from dataclasses import dataclass
from piper import PiperVoice
import sounddevice as sd
import numpy as np
from vosk import Model, KaldiRecognizer
from datetime import datetime  # <-- used for logging timestamps

# -------------------- Time Helpers --------------------
_now_us = lambda: time.time_ns() // 1_000

# -------------------- RTP Constants --------------------
RTP_VERSION = 2
RTP_PT_TEXT = 96
RTP_HEADER_LEN = 12
_defBB = ">BB"
_defHEAD = ">BBHII"

# -------------------- ### LOGGING: Aligned Table Logger --------------------
class TableLogger:
    """
    Thread-safe aligned logger that writes a single header and appends rows.

    Columns (fixed, last one is the message text):
      wall_time_iso, event, name, seq, ts_ms, duration_us, build_send_us, stt_us,
      elapsed_us, text_len, payload_len, source, note, extra_json, message

    Notes
    -----
    - The file is formatted as a fixed-width table for easy reading in any
      monospaced editor. Overly-long values are truncated with '…'.
    - The `extra_json` field still captures any extra keys you pass to .log().
    - The new `message` column stores human-readable text (body, STT result, etc.).
    """

    COLUMNS = [
        "wall_time_iso","event","name","seq","ts_ms","duration_us",
        "build_send_us","stt_us","elapsed_us","text_len","payload_len",
        "source","note","extra_json","message"
    ]

    # Reasonable fixed widths; last column is big for readability.
    WIDTHS = {
        "wall_time_iso": 24,  # e.g. 2025-11-12T14:32:10.123Z
        "event":        10,
        "name":         12,
        "seq":           6,
        "ts_ms":        13,
        "duration_us":  12,
        "build_send_us":12,
        "stt_us":       12,
        "elapsed_us":   12,
        "text_len":      8,
        "payload_len":   11,
        "source":       10,
        "note":         16,
        "extra_json":   24,
        "message":      96,
    }

    SEP = " | "

    def __init__(self, path="client_metrics.log"):
        self.path = path
        self.lock = threading.Lock()
        self._ensure_header()

    def _ensure_header(self):
        need_header = not os.path.exists(self.path) or os.path.getsize(self.path) == 0
        if need_header:
            with open(self.path, "w", encoding="utf-8") as f:
                header = self._format_row({c: c for c in self.COLUMNS}, header=True)
                rule = self._rule_line()
                f.write(header + "\n")
                f.write(rule + "\n")

    # ---------- formatting helpers ----------
    @staticmethod
    def _sanitize(val):
        if val is None:
            return ""
        s = str(val)
        # make single-line & tab-safe for alignment
        s = s.replace("\t", " ").replace("\n", "↵")
        return s

    def _truncate(self, s, width):
        if len(s) <= width:
            return s
        if width <= 1:
            return s[:width]
        return s[: max(0, width - 1)] + "…"

    def _format_field(self, col, val, header=False):
        width = self.WIDTHS[col]
        s = self._sanitize(val if not header else col)
        s = self._truncate(s, width)
        return f"{s:<{width}}"

    def _format_row(self, row_dict, header=False):
        parts = [self._format_field(col, row_dict.get(col, ""), header=header)
                 for col in self.COLUMNS]
        return self.SEP.join(parts)

    def _rule_line(self):
        total_width = sum(self.WIDTHS[c] for c in self.COLUMNS) + len(self.SEP) * (len(self.COLUMNS) - 1)
        return "-" * total_width

    def log(self, event, **kwargs):
        # Set up row with defaults
        row = {k: "" for k in self.COLUMNS}
        row["wall_time_iso"] = datetime.utcnow().isoformat(timespec="milliseconds") + "Z"
        row["event"] = event

        # Common pass-through fields (stringify)
        for k in [
            "name","seq","ts_ms","duration_us","build_send_us","stt_us",
            "elapsed_us","text_len","payload_len","source","note"
        ]:
            if k in kwargs and kwargs[k] is not None:
                row[k] = str(kwargs[k])

        # Message text goes in the last column
        if "message" in kwargs and kwargs["message"] is not None:
            row["message"] = self._sanitize(kwargs["message"])

        # Anything else captured into extra_json (excluding defined columns)
        extra = {k: v for k, v in kwargs.items() if k not in row}
        row["extra_json"] = json.dumps(extra, ensure_ascii=False) if extra else ""

        line = self._format_row(row, header=False)

        with self.lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

# Global (set in main)
LOGGER = None

# -------------------- Piper Voice (Receive) --------------------
try:
    voice = PiperVoice.load("en_US-danny-low.onnx")
except Exception as e:
    voice = None
    print(f"[Warning] PiperVoice could not be loaded: {e}")

def piper_speak(text: str, *, logger: TableLogger | None = None, who: str | None = None):
    """Speak text asynchronously using Piper TTS and ffplay and log TTS duration in microseconds."""
    if not voice or not text.strip():
        return
    def _worker(txt):
        t_start_us = _now_us()
        try:
            gen = voice.synthesize(txt)
            first = next(gen)
            sr, ch, sw = first.sample_rate, first.sample_channels, first.sample_width
            fmt = {1:"u8", 2:"s16le", 3:"s24le", 4:"s32le"}[sw]
            ff = subprocess.Popen(
                ["ffplay", "-nodisp", "-autoexit", "-f", fmt, "-ar", str(sr), "-ac", str(ch), "-i", "pipe:0"],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            ff.stdin.write(first.audio_int16_bytes)
            for chunk in gen:
                ff.stdin.write(chunk.audio_int16_bytes)
            ff.stdin.close(); ff.wait()
        except Exception as e:
            print(f"[TTS Error] {e}")
        finally:
            t_end_us = _now_us()
            dur = t_end_us - t_start_us
            print(f"[TTS] duration_us={dur} text_len={len(txt)}")
            if logger:
                logger.log("TTS", name=who, duration_us=dur, text_len=len(txt), message=txt)
    threading.Thread(target=_worker, args=(text,), daemon=True).start()

# -------------------- Vosk Speech-to-Text (Send) --------------------
class SpeechToTextThread(threading.Thread):
    """
    STT source can be:
      - source='mic' (default): use sounddevice microphone stream
      - source='mp3': decode MP3 via ffmpeg to 16kHz mono s16le and stream to recognizer
    """
    def __init__(self, client, model_path="./small-model", device=None, samplerate=16000,
                 source="mic", mp3_path=None):
        super().__init__(daemon=True)
        self.client = client
        self.model = Model(model_path)
        self.device = device
        self.samplerate = samplerate
        self.rec = KaldiRecognizer(self.model, samplerate)
        self.rec.SetWords(True)
        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self._in_utt = False
        self._utt_start_us = None
        self.source = source
        self.mp3_path = mp3_path

    def _process_chunk(self, data_bytes, silence_timeout_s=1.0, last_voice_state=None):
        """
        Feed a PCM chunk to Vosk, handle endpointing + timing, and send results.
        last_voice_state: tuple (last_voice_time, buffer_data)
        Returns updated (last_voice_time, buffer_data)
        """
        last_voice, buffer_data = last_voice_state
        buffer_data += data_bytes

        # Start timing at first bytes after an idle gap
        if not self._in_utt:
            self._in_utt = True
            self._utt_start_us = _now_us()

        if self.rec.AcceptWaveform(data_bytes):
            result = json.loads(self.rec.Result())
            text = result.get("text", "").strip()
            if text:
                dur_us = _now_us() - (self._utt_start_us or _now_us())
                print(f"[STT] Final: {text} (stt_us={dur_us})")
                if self.client.logger:
                    self.client.logger.log(
                        "STT_FINAL",
                        name=self.client.name,
                        stt_us=dur_us,
                        text_len=len(text),
                        source=self.source,
                        note="accept",
                        message=text
                    )
                self.client.send_voice_text(text, stt_us=dur_us)
            buffer_data = b""
            self._in_utt = False
            self._utt_start_us = None
            last_voice = time.time()
        else:
            # Silence endpointing
            if time.time() - last_voice > silence_timeout_s and buffer_data:
                final_json = json.loads(self.rec.FinalResult())
                text = final_json.get("text", "").strip()
                if text:
                    dur_us = _now_us() - (self._utt_start_us or _now_us())
                    print(f"[STT] Final (silence): {text} (stt_us={dur_us})")
                    if self.client.logger:
                        self.client.logger.log(
                            "STT_FINAL",
                            name=self.client.name,
                            stt_us=dur_us,
                            text_len=len(text),
                            source=self.source,
                            note="silence_endpoint",
                            message=text
                        )
                    self.client.send_voice_text(text, stt_us=dur_us)
                buffer_data = b""
                self._in_utt = False
                self._utt_start_us = None
                last_voice = time.time()

        return (last_voice, buffer_data)

    def _run_from_mic(self):
        def callback(indata, frames, time_info, status):
            if status:
                print(f"[Audio] {status}", file=sys.stderr)
            self.q.put(bytes(indata))

        with sd.RawInputStream(samplerate=self.samplerate, blocksize=8000,
                               device=self.device, dtype='int16', channels=1, callback=callback):
            print("[STT] 🎙️ Listening (Ctrl+C to stop voice input)")
            last_voice = time.time()
            state = (last_voice, b"")
            while not self.stop_event.is_set():
                try:
                    data = self.q.get(timeout=1)
                except queue.Empty:
                    continue
                state = self._process_chunk(data, last_voice_state=state)

    def _run_from_mp3(self):
        if not self.mp3_path or not os.path.isfile(self.mp3_path):
            print(f"[STT] MP3 file not found: {self.mp3_path}")
            return
        if shutil.which("ffmpeg") is None:
            print("[STT] ffmpeg not found in PATH. Please install ffmpeg to use --mp3 mode.")
            return

        # Decode MP3 -> raw PCM s16le, mono, 16kHz
        cmd = [
            "ffmpeg", "-v", "error",
            "-i", self.mp3_path,
            "-f", "s16le", "-acodec", "pcm_s16le",
            "-ac", "1", "-ar", str(self.samplerate), "pipe:1"
        ]
        print(f"[STT] 🔊 Decoding MP3 via ffmpeg: {self.mp3_path}")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)

        # 0.25s chunks at 16kHz mono s16le = 16000 * 2 * 0.25 = 8000 bytes
        chunk_bytes = 8000
        last_voice = time.time()
        state = (last_voice, b"")

        try:
            while not self.stop_event.is_set():
                chunk = proc.stdout.read(chunk_bytes)
                if not chunk:
                    # EOF: flush any final partial
                    final_json = json.loads(self.rec.FinalResult())
                    text = final_json.get("text", "").strip()
                    if text:
                        dur_us = _now_us() - (self._utt_start_us or _now_us())
                        print(f"[STT] Final (EOF): {text} (stt_us={dur_us})")
                        if self.client.logger:
                            self.client.logger.log(
                                "STT_FINAL",
                                name=self.client.name,
                                stt_us=dur_us,
                                text_len=len(text),
                                source=self.source,
                                note="eof",
                                message=text
                            )
                        self.client.send_voice_text(text, stt_us=dur_us)
                    break
                state = self._process_chunk(chunk, last_voice_state=state)
        finally:
            try:
                proc.stdout.close()
            except: pass
            try:
                proc.kill()
            except: pass

    def run(self):
        if self.source == "mp3":
            self._run_from_mp3()
        else:
            self._run_from_mic()

    def stop(self):
        self.stop_event.set()

# -------------------- Keep-Alive Thread --------------------
class KeepAliveThread(threading.Thread):
    def __init__(self, client, interval=10.0):
        super().__init__(daemon=True)
        self.client = client
        self.interval = interval
        self.stop_event = threading.Event()

    def run(self):
        while not self.stop_event.is_set():
            try:
                self.client.rtp.send_rtp(self.client.server, b"\x00")
                # Optional: could log keepalive if you care
                # if self.client.logger:
                #     self.client.logger.log("KEEPALIVE", name=self.client.name, note="sent")
            except Exception as e:
                print(f"[KeepAlive] Error: {e}")
            time.sleep(self.interval)

    def stop(self):
        self.stop_event.set()

# -------------------- RTP Helpers --------------------
def pack_vpxcc_mpt(version, padding, extension, csrc_count, marker, payload_type):
    b0 = ((version & 0x3) << 6) | ((padding & 0x1) << 5) | ((extension & 0x1) << 4) | (csrc_count & 0xF)
    b1 = ((marker & 0x1) << 7) | (payload_type & 0x7F)
    return struct.pack(_defBB, b0, b1)

def unpack_vpxcc_mpt(b0, b1):
    version = (b0 >> 6) & 0x3; padding = (b0 >> 5) & 0x1
    extension = (b0 >> 4) & 0x1; csrc_count = b0 & 0xF
    marker = (b1 >> 7) & 0x1; payload_type = b1 & 0x7F
    return version, padding, extension, csrc_count, marker, payload_type

@dataclass
class RtpPacket:
    seq: int; timestamp: int; ssrc: int; payload: bytes
    marker: int = 0; pt: int = RTP_PT_TEXT
    def pack(self):
        b0b1 = pack_vpxcc_mpt(RTP_VERSION,0,0,0,self.marker,self.pt)
        header = b0b1 + struct.pack(">HII", self.seq&0xFFFF, self.timestamp&0xFFFFFFFF, self.ssrc&0xFFFFFFFF)
        return header + self.payload
    @staticmethod
    def unpack(data: bytes):
        if len(data) < RTP_HEADER_LEN:
            raise ValueError("RTP packet too short")
        b0,b1,seq,ts,ssrc = struct.unpack(_defHEAD, data[:RTP_HEADER_LEN])
        version,padding,extension,csrc_count,marker,pt = unpack_vpxcc_mpt(b0,b1)
        return RtpPacket(seq,ts,ssrc,data[RTP_HEADER_LEN:],marker,pt)

# -------------------- RTP Socket --------------------
class RtpSocket:
    def __init__(self, bind_addr=None, ssrc=None):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if bind_addr: self.sock.bind(bind_addr)
        self.ssrc = ssrc if ssrc is not None else random.getrandbits(32)
        self.seq = random.randint(0,65535)
        self.lock = threading.Lock()
    def send_rtp(self, addr, payload, marker=0, pt=RTP_PT_TEXT):
        with self.lock:
            self.seq = (self.seq+1)&0xFFFF
            ts_ms = int(time.time()*1000)&0xFFFFFFFF
            pkt = RtpPacket(self.seq, ts_ms, self.ssrc, payload, marker, pt)
        self.sock.sendto(pkt.pack(), addr)
        return pkt
    def recv_rtp(self, bufsize=4096):
        data,addr = self.sock.recvfrom(bufsize)
        return RtpPacket.unpack(data), addr
    def close(self):
        try: self.sock.close()
        except: pass

# -------------------- Simple Crypto --------------------
def _kdf(psk): return hashlib.sha256(psk.encode()).digest()
def _hmac(key,data): return hmac.new(key,data,hashlib.sha256).digest()
def _xor(a,b): return bytes(x^y for x,y in zip(a,b))
def _keystream(key,nonce,nbytes):
    out=bytearray(); counter=0
    while len(out)<nbytes:
        out.extend(_hmac(key,nonce+counter.to_bytes(8,'big')))
        counter+=1
    return bytes(out[:nbytes])

def encrypt(psk,plaintext):
    key=_kdf(psk); nonce=os.urandom(12)
    ks=_keystream(key,nonce,len(plaintext))
    ct=_xor(plaintext,ks); tag=_hmac(key,nonce+ct)[:16]
    return b"E"+tag+nonce+ct

def decrypt(psk,blob):
    key=_kdf(psk); tag=blob[1:17]; nonce=blob[17:29]; ct=blob[29:]
    exp=_hmac(key,nonce+ct)[:16]
    if not hmac.compare_digest(tag,exp): raise ValueError("Auth fail")
    ks=_keystream(key,nonce,len(ct)); return _xor(ct,ks)

# -------------------- Chat Client --------------------
class ChatClient:
    def __init__(self, server_host, server_port, name, psk, mp3_path=None, samplerate=16000, logger: TableLogger | None = None,
                 enable_tts=True, enable_stt=True, enable_send=True, enable_recv=True):
        self.server=(server_host,server_port)
        self.rtp=RtpSocket(bind_addr=("0.0.0.0",0))
        self.name=name; self.psk=psk
        self.running=threading.Event(); self.running.set()
        self.rx_thread=threading.Thread(target=self._rx_loop,daemon=True)
        self.print_lock=threading.Lock()
        self.stt_thread=None
        self.keepalive_thread=None
        self.mp3_path = mp3_path
        self.samplerate = samplerate
        self.logger = logger  # ### LOGGING

        # Feature switches
        self.enable_tts = enable_tts
        self.enable_stt = enable_stt
        self.enable_send = enable_send
        self.enable_recv = enable_recv

    def start(self):
        # JOIN
        join_pkt = self.rtp.send_rtp(self.server,f"JOIN:{self.name}".encode())
        print(f"[Client] Connected to {self.server[0]}:{self.server[1]} as {self.name}")
        print(f"[SEND] JOIN seq={join_pkt.seq} ts_ms={join_pkt.timestamp} sent_us={_now_us()}")
        if self.psk: print("[Client] PSK enabled (encrypted messages).")
        print("Type messages or speak. Type /quit to exit.")
        if self.logger:
            self.logger.log("JOIN", name=self.name, seq=join_pkt.seq, ts_ms=join_pkt.timestamp)

        # Start receive loop if enabled
        if self.enable_recv:
            self.rx_thread.start()
            print("[Client] Receive loop enabled.")
        else:
            print("[Client] Receive loop DISABLED (--no-recv).")

        # Start Vosk speech recognition thread
        if self.enable_stt:
            try:
                source = "mp3" if self.mp3_path else "mic"
                self.stt_thread = SpeechToTextThread(
                    self,
                    samplerate=self.samplerate,
                    source=source,
                    mp3_path=self.mp3_path
                )
                self.stt_thread.start()
                if source == "mp3":
                    print(f"[Client] STT is reading from MP3: {self.mp3_path}")
                else:
                    print("[Client] STT is using the microphone.")
            except Exception as e:
                print(f"[Client] STT startup failed: {e}")
        else:
            print("[Client] STT DISABLED (--no-stt).")

        # Start keep-alive thread
        try:
            self.keepalive_thread = KeepAliveThread(self, interval=10)
            self.keepalive_thread.start()
            print("[Client] Keep-alive thread running.")
        except Exception as e:
            print(f"[Client] Failed to start keep-alive: {e}")

        # Keyboard loop (only if sending enabled)
        if not self.enable_send:
            print("[Client] SEND DISABLED (--no-send). Keyboard input will be ignored.")
            try:
                while self.running.is_set():
                    time.sleep(0.5)
            except KeyboardInterrupt:
                pass
            finally:
                self._cleanup()
            return

        try:
            for line in sys.stdin:
                msg=line.rstrip("\n")
                if not msg: continue
                if msg.lower() in {"/quit","/exit"}: break
                t0_us = _now_us()
                payload=self._build_payload(msg)
                pkt = self.rtp.send_rtp(self.server,payload)
                t1_us = _now_us()
                build_send = t1_us - t0_us
                print(f"[SEND] seq={pkt.seq} ts_ms={pkt.timestamp} build_send_us={build_send}")
                if self.logger:
                    self.logger.log(
                        "SEND",
                        name=self.name,
                        seq=pkt.seq,
                        ts_ms=pkt.timestamp,
                        build_send_us=build_send,
                        text_len=len(msg),
                        payload_len=len(payload),
                        source="keyboard",
                        message=msg
                    )
        except KeyboardInterrupt:
            pass
        finally:
            self._cleanup()

    def send_voice_text(self, text, stt_us=None):
        """Send recognized speech as chat message with optional STT timing."""
        if not self.enable_send:
            print("[SEND] (voice) suppressed (--no-send).")
            if self.logger:
                self.logger.log(
                    "SEND_SUPPRESSED",
                    name=self.name,
                    stt_us=stt_us,
                    text_len=len(text),
                    source="voice",
                    message=text
                )
            return
        t0_us = _now_us()
        payload = self._build_payload(text)
        pkt = self.rtp.send_rtp(self.server, payload)
        t1_us = _now_us()
        build_send = t1_us - t0_us
        stt_str = f" stt_us={stt_us}" if stt_us is not None else ""
        print(f"[SEND] (voice) seq={pkt.seq} ts_ms={pkt.timestamp} build_send_us={build_send}{stt_str}")
        if self.logger:
            self.logger.log(
                "SEND",
                name=self.name,
                seq=pkt.seq,
                ts_ms=pkt.timestamp,
                build_send_us=build_send,
                stt_us=stt_us,
                text_len=len(text),
                payload_len=len(payload),
                source="voice",
                message=text
            )

    def _build_payload(self, body):
        if not self.psk:
            return f"MSG:{self.name}:{body}".encode()
        blob=encrypt(self.psk,body.encode())
        b64=base64.b64encode(blob).decode()
        return f"MSGENC:{self.name}:{b64}".encode()

    def _rx_loop(self):
        while self.running.is_set():
            try:
                pkt,_=self.rtp.recv_rtp()
                recv_us = _now_us()
                elapsed_us = None
                if pkt.timestamp is not None:
                    elapsed_us = max(0, recv_us - (pkt.timestamp * 1000))
                text=pkt.payload.decode('utf-8',errors='replace')
                with self.print_lock:
                    if elapsed_us is not None:
                        print(f"[RECV] seq={pkt.seq} ts_ms={pkt.timestamp} elapsed_us={elapsed_us}")
                    # hand off for parsing + logging with plaintext/decrypted message
                    self._handle_text(text, seq=pkt.seq, ts_ms=pkt.timestamp, elapsed_us=elapsed_us); sys.stdout.flush()
            except OSError: break
            except Exception as e:
                with self.print_lock: print(f"[Client] Error: {e}")

    def _handle_text(self, text, seq=None, ts_ms=None, elapsed_us=None):
        if text == "\x00":
            return
        if text.startswith("SYSTEM:"):
            msg=text.split(':',1)[1]
            print(f"* {msg}")
            if self.logger:
                self.logger.log(
                    "RECV",
                    name=self.name,
                    seq=seq, ts_ms=ts_ms, elapsed_us=elapsed_us,
                    payload_len=len(text.encode('utf-8', 'replace')),
                    source="system",
                    message=msg
                )
            if self.enable_tts:
                piper_speak(msg, logger=self.logger, who="SYSTEM")
            return
        if text.startswith("MSG:"):
            try:
                _,name,body=text.split(":",2)
                print(f"{name}: {body}")
                if self.logger:
                    self.logger.log(
                        "RECV",
                        name=self.name,
                        seq=seq, ts_ms=ts_ms, elapsed_us=elapsed_us,
                        payload_len=len(text.encode('utf-8','replace')),
                        source=name,
                        message=body,
                        note="plain"
                    )
                if self.enable_tts:
                    piper_speak(f"{body}", logger=self.logger, who=name)
            except:
                print(text)
            return
        if text.startswith("MSGENC:"):
            try:
                _,name,b64=text.split(":",2)
                if not self.psk:
                    print(f"{name} (encrypted): <no PSK>")
                    if self.logger:
                        self.logger.log(
                            "RECV",
                            name=self.name,
                            seq=seq, ts_ms=ts_ms, elapsed_us=elapsed_us,
                            payload_len=len(text.encode('utf-8','replace')),
                            source=name,
                            message="<encrypted: no PSK>",
                            note="encrypted"
                        )
                    return
                blob=base64.b64decode(b64.encode())
                pt=decrypt(self.psk,blob).decode('utf-8',errors='replace')
                print(f"{name}: {pt}")
                if self.logger:
                    self.logger.log(
                        "RECV",
                        name=self.name,
                        seq=seq, ts_ms=ts_ms, elapsed_us=elapsed_us,
                        payload_len=len(pt.encode('utf-8','replace')),
                        source=name,
                        message=pt,
                        note="decrypted"
                    )
                if self.enable_tts:
                    piper_speak(f"{pt}", logger=self.logger, who=name)
            except Exception as e:
                print(f"[Decrypt Error] {e}")
                if self.logger:
                    self.logger.log(
                        "RECV",
                        name=self.name,
                        seq=seq, ts_ms=ts_ms, elapsed_us=elapsed_us,
                        payload_len=len(text.encode('utf-8','replace')),
                        source="decrypt",
                        note=f"error: {e}",
                        message="<decrypt error>"
                    )
            return
        # Fallback: unknown line
        print(text)
        if self.logger:
            self.logger.log(
                "RECV",
                name=self.name,
                seq=seq, ts_ms=ts_ms, elapsed_us=elapsed_us,
                payload_len=len(text.encode('utf-8','replace')),
                source="raw",
                message=text
            )

    def _cleanup(self):
        self.running.clear()
        if self.stt_thread:
            self.stt_thread.stop()
        if self.keepalive_thread:
            self.keepalive_thread.stop()
        try:
            leave_pkt = self.rtp.send_rtp(self.server,f"LEAVE:{self.name}".encode())
            print(f"[SEND] LEAVE seq={leave_pkt.seq} ts_ms={leave_pkt.timestamp} sent_us={_now_us()}")
            if self.logger:
                self.logger.log("LEAVE", name=self.name, seq=leave_pkt.seq, ts_ms=leave_pkt.timestamp)
        except: pass
        time.sleep(0.05)
        self.rtp.close()
        print("[Client] Bye!")

# -------------------- Entry --------------------

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--server',default='98.70.27.108')
    ap.add_argument('--port',type=int,default=5004)
    ap.add_argument('--name',default=None)
    ap.add_argument('--psk',default=None)
    ap.add_argument('--mp3',default=None, help="Path to an MP3 file to transcribe instead of microphone input")
    ap.add_argument('--samplerate',type=int,default=16000, help="STT sample rate (Hz); MP3 will be resampled via ffmpeg")
    ap.add_argument('--logfile',default='client_metrics.log', help="Path to aligned text log file (fixed-width columns)")

    # Feature switches (defaults = enabled)
    ap.add_argument('--no-tts', action='store_true', help="Disable TTS (do not speak received messages)")
    ap.add_argument('--no-stt', action='store_true', help="Disable STT (no microphone/MP3 transcription)")
    ap.add_argument('--no-send', action='store_true', help="Disable sending messages (keyboard and STT)")
    ap.add_argument('--no-recv', action='store_true', help="Disable receiving/printing incoming messages")

    args=ap.parse_args()

    global LOGGER
    LOGGER = TableLogger(args.logfile)

    name=args.name or f"user{random.randint(1000,9999)}"
    ChatClient(
        args.server,args.port,name,args.psk,
        mp3_path=args.mp3,
        samplerate=args.samplerate,
        logger=LOGGER,
        enable_tts=not args.no_tts,
        enable_stt=not args.no_stt,
        enable_send=not args.no_send,
        enable_recv=not args.no_recv
    ).start()

if __name__=="__main__":
    main()
