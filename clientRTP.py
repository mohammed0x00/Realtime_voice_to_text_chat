#!/usr/bin/env python3
"""
Threaded RTP Chat Client (UDP)
- Sends/receives RTP packets to/from a chat server.
- Optional pre-shared key (PSK) to encrypt message bodies client-to-client.
  * JOIN/LEAVE remain plaintext so the server can maintain roster.
  * If --psk is set, messages are wrapped in MSGENC:<name>:<base64(blob)>.
  * Encryption uses an educational stream-XOR (HMAC-SHA256-derived keystream)
    plus HMAC-SHA256 for integrity. This is NOT production-grade crypto.

Run:
  python client.py --server 127.0.0.1 --port 5004 --name Alice [--psk secret]
"""
from __future__ import annotations

import argparse
import base64
import hmac
import hashlib
import os
import socket
import struct
import threading
import time
import sys
import random
from dataclasses import dataclass

import subprocess
from piper import PiperVoice
voice = PiperVoice.load("en_US-danny-low.onnx")

RTP_VERSION = 2
RTP_PT_TEXT = 96
RTP_HEADER_LEN = 12

_defBB = ">BB"
_defHEAD = ">BBHII"


def pack_vpxcc_mpt(version:int, padding:int, extension:int, csrc_count:int, marker:int, payload_type:int) -> bytes:
    b0 = ((version & 0x3) << 6) | ((padding & 0x1) << 5) | ((extension & 0x1) << 4) | (csrc_count & 0xF)
    b1 = ((marker & 0x1) << 7) | (payload_type & 0x7F)
    return struct.pack(_defBB, b0, b1)


def unpack_vpxcc_mpt(b0:int, b1:int):
    version = (b0 >> 6) & 0x3
    padding = (b0 >> 5) & 0x1
    extension = (b0 >> 4) & 0x1
    csrc_count = b0 & 0xF
    marker = (b1 >> 7) & 0x1
    payload_type = b1 & 0x7F
    return version, padding, extension, csrc_count, marker, payload_type


@dataclass
class RtpPacket:
    seq: int
    timestamp: int
    ssrc: int
    payload: bytes
    marker: int = 0
    pt: int = RTP_PT_TEXT

    def pack(self) -> bytes:
        b0b1 = pack_vpxcc_mpt(RTP_VERSION, 0, 0, 0, self.marker, self.pt)
        header = b0b1 + struct.pack(">HII", self.seq & 0xFFFF, self.timestamp & 0xFFFFFFFF, self.ssrc & 0xFFFFFFFF)
        return header + self.payload

    @staticmethod
    def unpack(data: bytes) -> "RtpPacket":
        if len(data) < RTP_HEADER_LEN:
            raise ValueError("RTP packet too short")
        b0, b1, seq, ts, ssrc = struct.unpack(_defHEAD, data[:RTP_HEADER_LEN])
        version, padding, extension, csrc_count, marker, pt = unpack_vpxcc_mpt(b0, b1)
        if version != RTP_VERSION or csrc_count != 0 or padding != 0 or extension != 0:
            raise ValueError("Unsupported RTP header features")
        return RtpPacket(seq=seq, timestamp=ts, ssrc=ssrc, payload=data[RTP_HEADER_LEN:], marker=marker, pt=pt)


class RtpSocket:
    def __init__(self, bind_addr: tuple[str,int] | None = None, ssrc: int | None = None):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if bind_addr:
            self.sock.bind(bind_addr)
        self.ssrc = ssrc if ssrc is not None else random.getrandbits(32)
        self.seq = random.randint(0, 65535)
        self.lock = threading.Lock()

    def send_rtp(self, addr: tuple[str,int], payload: bytes, marker: int = 0, pt: int = RTP_PT_TEXT):
        with self.lock:
            self.seq = (self.seq + 1) & 0xFFFF
            ts = int(time.time() * 1000) & 0xFFFFFFFF
            pkt = RtpPacket(seq=self.seq, timestamp=ts, ssrc=self.ssrc, payload=payload, marker=marker, pt=pt)
        self.sock.sendto(pkt.pack(), addr)

    def recv_rtp(self, bufsize: int = 4096) -> tuple[RtpPacket, tuple[str,int]]:
        data, addr = self.sock.recvfrom(bufsize)
        return RtpPacket.unpack(data), addr

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


# ----------------- Toy crypto (educational only) -----------------

def _kdf(psk: str) -> bytes:
    return hashlib.sha256(psk.encode('utf-8')).digest()


def _hmac(key: bytes, data: bytes) -> bytes:
    return hmac.new(key, data, hashlib.sha256).digest()


def _xor(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


def _keystream(key: bytes, nonce: bytes, nbytes: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < nbytes:
        block = _hmac(key, nonce + counter.to_bytes(8, 'big'))
        out.extend(block)
        counter += 1
    return bytes(out[:nbytes])


def encrypt(psk: str, plaintext: bytes) -> bytes:
    key = _kdf(psk)
    nonce = os.urandom(12)
    ks = _keystream(key, nonce, len(plaintext))
    ct = _xor(plaintext, ks)
    tag = _hmac(key, nonce + ct)[:16]
    return b"E" + tag + nonce + ct  # leading 'E' for format identification


def decrypt(psk: str, blob: bytes) -> bytes:
    if not blob or blob[0:1] != b"E":
        raise ValueError("Bad blob format")
    key = _kdf(psk)
    tag = blob[1:17]
    nonce = blob[17:29]
    ct = blob[29:]
    exp = _hmac(key, nonce + ct)[:16]
    if not hmac.compare_digest(tag, exp):
        raise ValueError("Auth failed")
    ks = _keystream(key, nonce, len(ct))
    return _xor(ct, ks)


# --------------------------- Client ---------------------------
class ChatClient:
    def __init__(self, server_host: str, server_port: int, name: str, psk: str | None):
        self.server = (server_host, server_port)
        self.rtp = RtpSocket(bind_addr=("0.0.0.0", 0))
        self.name = name
        self.psk = psk
        self.running = threading.Event(); self.running.set()
        self.rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self.print_lock = threading.Lock()

    def start(self):
        # announce join (plaintext)
        self.rtp.send_rtp(self.server, f"JOIN:{self.name}".encode())
        self.rx_thread.start()
        print(f"[Client] Connected to {self.server[0]}:{self.server[1]} as {self.name}")
        if self.psk:
            print("[Client] PSK enabled: messages are end-to-end encrypted (educational).")
        print("Type messages and press Enter. Type /quit to exit.")
        try:
            for line in sys.stdin:
                msg = line.rstrip("\n")
                if not msg:
                    continue
                if msg.strip().lower() in {"/quit", "/exit"}:
                    break
                payload = self._build_payload(msg)
                self.rtp.send_rtp(self.server, payload)
        except KeyboardInterrupt:
            pass
        finally:
            self._cleanup()

    def _build_payload(self, body: str) -> bytes:
        if not self.psk:
            return f"MSG:{self.name}:{body}".encode()
        blob = encrypt(self.psk, body.encode('utf-8'))
        blob_b64 = base64.b64encode(blob).decode('ascii')
        # keep sender name in clear so recipients know who spoke
        return f"MSGENC:{self.name}:{blob_b64}".encode()

    def _rx_loop(self):
        while self.running.is_set():
            try:
                pkt, _ = self.rtp.recv_rtp()
                text = pkt.payload.decode('utf-8', errors='replace')
                with self.print_lock:
                    self._handle_text(text)
                    sys.stdout.flush()
            except OSError:
                break
            except Exception as e:
                with self.print_lock:
                    print(f"[Client] Error: {e}")

    def _handle_text(self, text: str):
        if text.startswith("SYSTEM:"):
            print(f"* {text.split(':',1)[1]}")
            return
        if text.startswith("MSG:"):
            try:
                _, name, body = text.split(":", 2)
                gen = voice.synthesize(body)
                print(f"{name}: {body}")
                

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
            except ValueError:
                print(text)
            return
        if text.startswith("MSGENC:"):
            try:
                _, name, b64 = text.split(":", 2)
                if not self.psk:
                    print(f"{name} (encrypted): <no PSK set>")
                    return
                blob = base64.b64decode(b64.encode('ascii'))
                pt = decrypt(self.psk, blob).decode('utf-8', errors='replace')
                print(f"{name}: {pt}")
            except Exception as e:
                print(f"[Client] Decrypt fail: {e}")
            return
        # unknown
        print(text)

    def _cleanup(self):
        self.running.clear()
        try:
            self.rtp.send_rtp(self.server, f"LEAVE:{self.name}".encode())
        except Exception:
            pass
        time.sleep(0.05)
        self.rtp.close()
        print("[Client] Bye!")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--server', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=5004)
    ap.add_argument('--name', default=None)
    ap.add_argument('--psk', default=None, help='Pre-shared key for E2E (educational)')
    args = ap.parse_args()
    name = args.name or f"user{random.randint(1000,9999)}"
    ChatClient('98.70.27.108', 5004, name, args.psk).start()
    #ChatClient(args.server, args.port, name, args.psk).start()


if __name__ == '__main__':
    main()
