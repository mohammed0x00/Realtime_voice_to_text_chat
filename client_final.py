#!/usr/bin/env python3
"""
Threaded RTP Chat Client with:
  - Piper Speech Synthesis (receive)
  - Vosk Speech Recognition (send)
  - Periodic Keep-Alive packets
"""

import argparse, base64, hmac, hashlib, os, socket, struct, threading, time, sys, random, subprocess, json, queue
from dataclasses import dataclass
from piper import PiperVoice
import sounddevice as sd
import numpy as np
from vosk import Model, KaldiRecognizer

# -------------------- RTP Constants --------------------
RTP_VERSION = 2
RTP_PT_TEXT = 96
RTP_HEADER_LEN = 12
_defBB = ">BB"
_defHEAD = ">BBHII"

# -------------------- Piper Voice (Receive) --------------------
try:
    voice = PiperVoice.load("en_US-danny-low.onnx")
except Exception as e:
    voice = None
    print(f"[Warning] PiperVoice could not be loaded: {e}")

def piper_speak(text: str):
    """Speak text asynchronously using Piper TTS and ffplay."""
    if not voice or not text.strip():
        return
    def _worker(txt):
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
    threading.Thread(target=_worker, args=(text,), daemon=True).start()

# -------------------- Vosk Speech-to-Text (Send) --------------------
class SpeechToTextThread(threading.Thread):
    def __init__(self, client, model_path="./small-model", device=None, samplerate=16000):
        super().__init__(daemon=True)
        self.client = client
        self.model = Model(model_path)
        self.device = device
        self.samplerate = samplerate
        self.rec = KaldiRecognizer(self.model, samplerate)
        self.rec.SetWords(True)
        self.q = queue.Queue()
        self.stop_event = threading.Event()

    def run(self):
        def callback(indata, frames, time_info, status):
            if status:
                print(f"[Audio] {status}", file=sys.stderr)
            self.q.put(bytes(indata))

        with sd.RawInputStream(samplerate=self.samplerate, blocksize=8000,
                               device=self.device, dtype='int16', channels=1, callback=callback):
            print("[STT] 🎙️ Listening (Ctrl+C to stop voice input)")
            last_voice = time.time()
            silence_limit = 1.0  # seconds
            buffer_data = b""

            while not self.stop_event.is_set():
                try:
                    data = self.q.get(timeout=1)
                except queue.Empty:
                    continue
                buffer_data += data

                if self.rec.AcceptWaveform(data):
                    result = json.loads(self.rec.Result())
                    text = result.get("text", "").strip()
                    if text:
                        print(f"[STT] Final: {text}")
                        self.client.send_voice_text(text)
                    buffer_data = b""
                    last_voice = time.time()
                else:
                    # Check silence endpointing
                    if time.time() - last_voice > silence_limit and buffer_data:
                        final_json = json.loads(self.rec.FinalResult())
                        text = final_json.get("text", "").strip()
                        if text:
                            print(f"[STT] Final (silence): {text}")
                            self.client.send_voice_text(text)
                        buffer_data = b""
                        last_voice = time.time()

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
            ts = int(time.time()*1000)&0xFFFFFFFF
            pkt = RtpPacket(self.seq, ts, self.ssrc, payload, marker, pt)
        self.sock.sendto(pkt.pack(), addr)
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
    def __init__(self, server_host, server_port, name, psk):
        self.server=(server_host,server_port)
        self.rtp=RtpSocket(bind_addr=("0.0.0.0",0))
        self.name=name; self.psk=psk
        self.running=threading.Event(); self.running.set()
        self.rx_thread=threading.Thread(target=self._rx_loop,daemon=True)
        self.print_lock=threading.Lock()
        self.stt_thread=None
        self.keepalive_thread=None

    def start(self):
        self.rtp.send_rtp(self.server,f"JOIN:{self.name}".encode())
        self.rx_thread.start()
        print(f"[Client] Connected to {self.server[0]}:{self.server[1]} as {self.name}")
        if self.psk: print("[Client] PSK enabled (encrypted messages).")
        print("Type messages or speak. Type /quit to exit.")
        # Start Vosk speech recognition thread
        try:
            self.stt_thread = SpeechToTextThread(self)
            self.stt_thread.start()
        except Exception as e:
            print(f"[Client] STT startup failed: {e}")
        # Start keep-alive thread
        try:
            self.keepalive_thread = KeepAliveThread(self, interval=10)
            self.keepalive_thread.start()
            print("[Client] Keep-alive thread running.")
        except Exception as e:
            print(f"[Client] Failed to start keep-alive: {e}")
        # Keyboard loop
        try:
            for line in sys.stdin:
                msg=line.rstrip("\n")
                if not msg: continue
                if msg.lower() in {"/quit","/exit"}: break
                payload=self._build_payload(msg)
                self.rtp.send_rtp(self.server,payload)
        except KeyboardInterrupt:
            pass
        finally:
            self._cleanup()

    def send_voice_text(self, text):
        """Send recognized speech as chat message"""
        payload = self._build_payload(text)
        self.rtp.send_rtp(self.server, payload)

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
                text=pkt.payload.decode('utf-8',errors='replace')
                with self.print_lock:
                    self._handle_text(text); sys.stdout.flush()
            except OSError: break
            except Exception as e:
                with self.print_lock: print(f"[Client] Error: {e}")

    def _handle_text(self,text):
        if text == "\x00":  # Ignore keep-alive
            return
        if text.startswith("SYSTEM:"):
            msg=text.split(':',1)[1]
            print(f"* {msg}"); piper_speak(msg); return
        if text.startswith("MSG:"):
            try:
                _,name,body=text.split(":",2)
                print(f"{name}: {body}")
                piper_speak(f"{body}")
            except: print(text)
            return
        if text.startswith("MSGENC:"):
            try:
                _,name,b64=text.split(":",2)
                if not self.psk:
                    print(f"{name} (encrypted): <no PSK>")
                    return
                blob=base64.b64decode(b64.encode())
                pt=decrypt(self.psk,blob).decode('utf-8',errors='replace')
                print(f"{name}: {pt}")
                piper_speak(f"{pt}")
            except Exception as e:
                print(f"[Decrypt Error] {e}")
            return
        print(text)

    def _cleanup(self):
        self.running.clear()
        if self.stt_thread:
            self.stt_thread.stop()
        if self.keepalive_thread:
            self.keepalive_thread.stop()
        try:
            self.rtp.send_rtp(self.server,f"LEAVE:{self.name}".encode())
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
    args=ap.parse_args()
    name=args.name or f"user{random.randint(1000,9999)}"
    ChatClient(args.server,args.port,name,args.psk).start()

if __name__=="__main__":
    main()
