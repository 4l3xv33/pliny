"""Bridge the Atom's push-to-talk recordings and speaker over one USB connection."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from queue import Empty, Queue
import socket
import subprocess
import sys
from threading import Thread
import time
import tty
import wave

PORT = Path(os.environ.get("PLINY_ATOM_PORT", "/dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_7C:E8:B1:E2:C9:0C-if00"))
OUTPUT = Path.home() / "Music" / "PLINY recordings"
SOCKET = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")) / "pliny-atom.sock"


def record(stream, folder):
    name = datetime.now().strftime("PLINY-%Y-%m-%d_%H-%M-%S-%f")
    pending = folder / (name + ".part")
    try:
        with wave.open(str(pending), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", ""))
            while True:
                line = stream.readline(128)
                if line == b"PLINY-WAV-1 END\n":
                    break
                if line != b"PCM\n":
                    raise ValueError("Interrupted recording")
                chunk = stream.read(640)
                if len(chunk) != 640:
                    raise EOFError
                audio.writeframesraw(chunk)
        saved = pending.with_suffix(".wav")
        pending.rename(saved)
        print(saved, flush=True)
    finally:
        pending.unlink(missing_ok=True)


class Link:
    def __init__(self):
        self.connected = None

    def listen(self):
        while True:
            replies = Queue()
            try:
                with open(PORT, "rb+", buffering=0) as port:
                    tty.setraw(port.fileno())
                    with os.fdopen(os.dup(port.fileno()), "rb") as stream:
                        self.connected = (port, replies)
                        while True:
                            line = stream.readline(128)
                            if not line:
                                raise EOFError
                            if line == b"PLINY-WAV-1 BEGIN\n":
                                record(stream, OUTPUT)
                            elif line.startswith(b"AUDIO "):
                                replies.put(line.strip())
            except (OSError, EOFError, ValueError):
                pass
            finally:
                self.connected = None
                replies.put(b"AUDIO ERROR disconnected")
            time.sleep(0.5)

    def play(self, path):
        connection = self.connected
        if connection is None:
            raise ValueError(f"Atom unavailable at {PORT}")
        port, replies = connection
        with wave.open(path, "rb") as audio:
            rate = audio.getframerate()
            length = audio.getnframes() * 2
            if (audio.getnchannels() != 1 or audio.getsampwidth() != 2 or
                    not 8000 <= rate <= 48000 or not 0 < length <= 4 * 1024 * 1024):
                raise ValueError("Use a 16-bit mono PCM WAV at 8–48 kHz, up to 4 MiB")
            while not replies.empty():
                replies.get_nowait()
            port.write(f"PLAY {rate} {length}\n".encode())
            for offset in range(0, length, 1024):
                await_reply(replies, b"AUDIO NEXT", 6)
                count = min(1024, length - offset)
                chunk = audio.readframes(count // 2)
                if len(chunk) != count:
                    raise ValueError("Truncated WAV")
                view = memoryview(chunk)
                while view:
                    view = view[port.write(view):]
            await_reply(replies, b"AUDIO DONE", length / (2 * rate) + 6)


def await_reply(replies, expected, timeout):
    try:
        message = replies.get(timeout=timeout)
    except Empty:
        raise RuntimeError("Atom playback timed out; check its USB connection and firmware") from None
    if message != expected:
        raise RuntimeError(message.decode(errors="replace"))


def serve():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    link = Link()
    with socket.socket(socket.AF_UNIX) as server:
        SOCKET.unlink(missing_ok=True)
        server.bind(str(SOCKET))
        SOCKET.chmod(0o600)
        server.listen(4)
        Thread(target=link.listen, daemon=True).start()
        while True:
            client, _ = server.accept()
            with client:
                try:
                    with client.makefile("rb") as reader:
                        request = json.loads(reader.readline(8192))
                    if "play" in request:
                        link.play(request["play"])
                    elif link.connected is None:
                        raise ValueError(f"Atom unavailable at {PORT}")
                    result = "OK"
                except (ValueError, OSError, RuntimeError, EOFError, wave.Error) as error:
                    result = str(error) or "Invalid audio"
                try:
                    client.sendall(result.encode())
                except BrokenPipeError:
                    pass


def request(payload):
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(320)
        client.connect(str(SOCKET))
        client.sendall(json.dumps(payload).encode() + b"\n")
        with client.makefile("rb") as response:
            result = response.read().decode()
        if result != "OK":
            raise RuntimeError(result or "Receiver disconnected")


def ensure():
    try:
        request({"ping": True})
        return
    except (FileNotFoundError, ConnectionRefusedError):
        subprocess.run(["systemd-run", "--user", "--collect", "--unit=pliny-atom-recorder",
                        sys.executable, str(Path(__file__).resolve())], check=True)
    for _ in range(20):
        try:
            request({"ping": True})
            return
        except (FileNotFoundError, ConnectionRefusedError, RuntimeError):
            time.sleep(0.25)
    request({"ping": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--play", type=Path, metavar="WAV")
    mode.add_argument("--ensure", action="store_true")
    args = parser.parse_args()
    try:
        if args.play:
            request({"play": str(args.play.resolve())})
        elif args.ensure:
            ensure()
        else:
            serve()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
