"""Microstar in a browser: stand up, walk, hop, dance, sit down, and see what every joint does.

    python3 panel.py --star ./star walking=upright.net rising=rise.net hopping=hop.net
    python3 panel.py password        sets a new password and signs everybody out

run.sh starts it on the robot. It needs nothing but Python. The page can only be used with a
password. Until there is one, only a browser on this same computer may choose it.

star runs as a program of its own. While the robot rests it only reads, and the servos have no power.
When the page goes quiet the robot stops within half a second, and when the panel ends it sits down.
"""

import argparse
import getpass
import gzip
import hashlib
import hmac
import ipaddress
import json
import math
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEEP = Path(os.environ.get("STAR_HOME", Path.home() / ".microstar")) / "panel.json"
FAR = (0.3, 0.1, 0.9)       # the most a page may ask for: m/s forward, m/s to the side, rad/s
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".json": "application/json", ".bin": "application/octet-stream", ".woff2": "font/woff2", ".svg": "image/svg+xml"}
SAFE = {"Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cross-Origin-Resource-Policy": "same-origin"}


class Password:
    def __init__(self):
        self.lock = threading.Lock()
        self.sessions, self.wrong = {}, {}
        self.seen, self.read = None, None

    @property
    def kept(self):
        """Looked at again when the file is new: `panel.py password` may run beside this one."""
        when = KEEP.stat().st_mtime_ns if KEEP.exists() else None
        if when != self.seen:
            self.seen, self.read = when, json.loads(KEEP.read_text()) if when else None
            self.sessions.clear()
        return self.read

    @staticmethod
    def mix(word, salt):
        return hashlib.scrypt(word.encode(), salt=salt, n=2**14, r=8, p=1).hex()

    def choose(self, word):
        if len(word) < 8:
            raise ValueError("Use at least 8 characters.")
        salt = secrets.token_bytes(16)
        kept = {"salt": salt.hex(), "mix": self.mix(word, salt)}
        KEEP.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        new = KEEP.with_suffix(".new")
        with open(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            json.dump(kept, f)
        new.replace(KEEP)
        assert self.kept        # read back now, which signs everybody out

    def wait(self, who):
        """Seconds until this computer may try again."""
        count, last = self.wrong.get(who, (0, 0))
        return max(0, last + min(60, 2 ** (count - 4)) - time.monotonic()) if count >= 5 else 0

    def fits(self, word, who):
        with self.lock:         # one at a time, so guessing in parallel wins nothing
            if self.wait(who):
                return False
            kept = self.kept
            good = bool(kept) and hmac.compare_digest(self.mix(word, bytes.fromhex(kept["salt"])), kept["mix"])
            if good:
                self.wrong.pop(who, None)
            else:
                if len(self.wrong) > 500:
                    self.wrong.clear()
                self.wrong[who] = (self.wrong.get(who, (0, 0))[0] + 1, time.monotonic())
            return good

    def enter(self):
        now = time.time()
        self.sessions = {k: t for k, t in self.sessions.items() if t > now}
        key = secrets.token_urlsafe(32)
        self.sessions[hashlib.sha256(key.encode()).hexdigest()] = now + 12 * 3600
        return key

    def knows(self, key):
        return bool(key and self.kept) and self.sessions.get(hashlib.sha256(key.encode()).hexdigest(), 0) > time.time()

    def leave(self, key):
        self.sessions.pop(hashlib.sha256((key or "").encode()).hexdigest(), None)


class Star:
    """The program that has the servos: reading only while the robot rests, and with power once it is asked to stand."""

    def __init__(self, command):
        self.command, self.process, self.talk = command, None, None
        self.wants_up = self.over = False
        self.note, self.said = "", ""
        self.change = threading.Condition()
        self.state, self.count, self.heard = {"mode": "away", "note": ""}, 0, 0.0
        self.thread = threading.Thread(target=self.live, daemon=True)
        self.thread.start()

    def show(self, **state):
        with self.change:
            self.state = dict(state, note=self.note)
            self.count += 1
            self.change.notify_all()

    def live(self):
        while not self.over:
            up = self.wants_up
            ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            env = dict(os.environ, STAR_TALK=str(theirs.fileno()))
            env.pop("STAR_LOOK", None)
            if not up:
                env["STAR_LOOK"] = "1"
            self.said = ""
            self.process = subprocess.Popen(self.command, env=env, pass_fds=[theirs.fileno()], stdin=subprocess.DEVNULL,
                                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, start_new_session=True)
            theirs.close()
            reader = threading.Thread(target=self.listen, args=(self.process,), daemon=True)
            reader.start()
            ours.settimeout(0.3)
            self.talk = ours
            asked = False
            while self.process.poll() is None:
                if (self.over or self.wants_up != up) and not asked:
                    asked = True
                    self.process.send_signal(signal.SIGINT)
                try:
                    self.read(ours.recv(1024).decode(), up, asked)
                except socket.timeout:
                    if time.monotonic() - self.heard > 1:
                        self.show(mode="sitting" if up and asked else "away")
                except (OSError, ValueError):
                    time.sleep(0.02)
            self.talk = None
            ours.close()
            if asked and up:
                self.show(mode="sitting")
            reader.join(1)
            if not asked:       # it ended by itself, and says why
                self.wants_up = False
                self.note = self.said or "The program stopped."
                self.show(mode="away")
                time.sleep(2)
            elif not self.over and up:
                time.sleep(0.6)     # the other half of star lowers the robot now

    def listen(self, process):
        for line in process.stderr:
            print(line, end="", file=sys.stderr, flush=True)
            if m := re.match(r"(?:error|star): (.+)", line.strip()):
                self.said = m[1][0].upper() + m[1][1:].rstrip(".") + "."

    def read(self, line, up, asked):
        n = [float(x) for x in line.split()]
        if len(n) != 22 or not all(map(math.isfinite, n)):
            return
        self.heard = time.monotonic()
        mode = "resting" if not up else "sitting" if asked else "up" if n[3] else "rising"
        self.show(mode=mode, volts=n[0], heat=n[1], faces=n[4], down=n[5:8], at=n[8:])

    def tell(self, line):
        talk = self.talk
        if talk and self.wants_up:
            try:
                talk.send(line.encode(), socket.MSG_DONTWAIT)
            except OSError:
                pass

    def stand(self, up):
        self.note = ""
        self.wants_up = up

    def end(self):
        self.over = True
        self.thread.join(5)


class Page(BaseHTTPRequestHandler):
    protocol_version, server_version, sys_version = "HTTP/1.1", "microstar", ""
    timeout = 60
    star = password = files = None

    def log_message(self, *a):
        pass

    def answer(self, code, body=b"", kind="application/json", **more):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        for k, v in {"Content-Type": kind, "Content-Length": len(body), "Cache-Control": "no-store", **SAFE, **more}.items():
            self.send_header(k.replace("_", "-"), str(v))
        self.end_headers()
        self.wfile.write(body)

    @property
    def key(self):
        m = re.search(r"(?:^|;\s*)star=([\w-]+)", self.headers.get("Cookie", ""))
        return m[1] if m else None

    def here(self):
        """Asked for by address or by a name of this network. Another site that points its own name here gets nothing."""
        name = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        try:
            ipaddress.ip_address(name)
            return True
        except ValueError:
            return name == "localhost" or name.endswith(".local") or name == socket.gethostname().lower()

    def local(self):
        return ipaddress.ip_address(self.client_address[0]).is_loopback

    def do_GET(self):
        path = self.path.split("?")[0]
        if not self.here():
            return self.answer(403, {"error": "wrong address"})
        if path == "/me":
            return self.answer(200, {"in": self.password.knows(self.key), "new": not self.password.kept, "local": self.local()})
        if path == "/state":
            return self.stream() if self.password.knows(self.key) else self.answer(401, {"error": "sign in"})
        if path not in self.files:
            return self.answer(404, {"error": "not found"})
        kind, body, tag = self.files[path]
        if self.headers.get("If-None-Match") == tag:
            return self.answer(304, b"", kind, ETag=tag)
        self.answer(200, body, kind, Content_Encoding="gzip", ETag=tag, Cache_Control="no-cache")

    def stream(self):
        self.send_response(200)
        for k, v in {"Content-Type": "text/event-stream", "Cache-Control": "no-store", "Connection": "close", **SAFE}.items():
            self.send_header(k, v)
        self.end_headers()
        self.close_connection = True
        star, seen = self.star, -1
        try:
            while self.password.knows(self.key):
                with star.change:
                    star.change.wait_for(lambda: star.count != seen, 5)
                    seen, state = star.count, star.state
                self.wfile.write(b"data: " + json.dumps(state).encode() + b"\n\n")
        except OSError:
            pass

    def do_POST(self):
        size = self.headers.get("Content-Length", "")
        if not size.isdigit() or int(size) > 2000:
            self.close_connection = True
            return self.answer(413, {"error": "too long"})
        raw = self.rfile.read(int(size))
        origin = self.headers.get("Origin", "")
        if not self.here() or origin.split("://")[-1] != self.headers.get("Host") or self.headers.get("Content-Type") != "application/json":
            return self.answer(403, {"error": "wrong address"})
        try:
            asked = json.loads(raw)
            assert isinstance(asked, dict)
        except (ValueError, AssertionError):
            return self.answer(400, {"error": "not understood"})
        path, word, who = self.path, str(asked.get("password", "")), self.client_address[0]
        cookie = "star={}; Path=/; HttpOnly; SameSite=Strict; Max-Age={}"
        if path == "/password":
            if self.password.kept or not self.local():
                return self.answer(403, {"error": "The password is set on the robot itself: ./run.sh password"})
            try:
                self.password.choose(word)
            except ValueError as e:
                return self.answer(400, {"error": str(e)})
            return self.answer(200, {}, Set_Cookie=cookie.format(self.password.enter(), 12 * 3600))
        if path == "/login":
            if left := self.password.wait(who):
                return self.answer(429, {"error": f"Too many tries. Wait {math.ceil(left)} s."})
            if not self.password.fits(word, who):
                return self.answer(401, {"error": "That is not the password."})
            return self.answer(200, {}, Set_Cookie=cookie.format(self.password.enter(), 12 * 3600))
        if not self.password.knows(self.key):
            return self.answer(401, {"error": "sign in"})
        if path == "/logout":
            self.password.leave(self.key)
            return self.answer(200, {}, Set_Cookie=cookie.format("", 0))
        if path in ("/stand", "/sit"):
            self.star.stand(path == "/stand")
            return self.answer(200, {})
        try:
            if path == "/go":
                go = [float(asked[k]) for k in ("forward", "left", "turn")]
                assert all(map(math.isfinite, go))
                self.star.tell("go " + " ".join(f"{max(-m, min(m, v)):.3f}" for v, m in zip(go, FAR)))
                return self.answer(200, {})
            if path == "/act":
                act = int(asked["act"])
                assert 1 <= act <= 11
                self.star.tell(f"act {act}")
                return self.answer(200, {})
            if path == "/beat":     # of the music that the page plays, or -1 when it stopped
                beat, pace = float(asked["beat"]), float(asked["pace"])
                assert -1 <= beat < 1e6 and 60 <= pace <= 160
                self.star.tell(f"beat {beat:.3f} {pace:.2f}")
                return self.answer(200, {})
        except (KeyError, TypeError, ValueError, AssertionError):
            return self.answer(400, {"error": "not understood"})
        self.answer(404, {"error": "not found"})


def address():
    """Of this robot on its network. Nothing is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.168.0.1", 9))
            return s.getsockname()[0]
        except OSError:
            return socket.gethostname()


def gather():
    vendor = HERE / "vendor" if (HERE / "vendor").exists() else HERE.parents[1] / "src/microstar/web/static/vendor"
    files = {"/" + f.relative_to(HERE / "page").as_posix(): f for f in (HERE / "page").rglob("*") if f.suffix in TYPES}
    files |= {f"/vendor/{n}": vendor / n for n in ("three.module.js", "three.core.js", "THREE-LICENSE.txt")}
    out = {}
    for path, f in files.items():
        raw = f.read_bytes()
        out[path] = (TYPES.get(f.suffix, "text/plain; charset=utf-8"), gzip.compress(raw, 6), '"' + hashlib.sha256(raw).hexdigest()[:20] + '"')
    out["/"] = out["/index.html"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8088)
    p.add_argument("--star", nargs=argparse.REMAINDER, help="the program and its settings")
    p.add_argument("what", nargs="?", choices=["password"])
    a = p.parse_args()
    if a.what:
        word = getpass.getpass("New password for the panel: ")
        if word != getpass.getpass("Once more: "):
            raise SystemExit("These two are not the same.")
        try:
            Password().choose(word)
        except ValueError as e:
            raise SystemExit(str(e))
        print("Saved.")
        return
    if not a.star:
        p.error("--star is missing")
    Page.password, Page.files = Password(), gather()
    if not Page.password.kept and not ipaddress.ip_address(a.host).is_loopback:
        print("There is no password yet, so nobody can use the page. ./run.sh password sets one", flush=True)

    class Server(ThreadingHTTPServer):
        daemon_threads, allow_reuse_address, request_queue_size = True, True, 32

        def handle_error(self, *a):
            if not isinstance(sys.exc_info()[1], OSError):
                super().handle_error(*a)

    server = Server((a.host, a.port), Page)

    def stop(*_):
        threading.Thread(target=server.shutdown).start()
    # before star starts, which would pass on a signal that is ignored here
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    Page.star = star = Star(a.star)
    print(f"Microstar is on http://{'localhost' if a.host == '127.0.0.1' else address()}:{a.port}", flush=True)
    server.serve_forever()
    star.end()


if __name__ == "__main__":
    main()
