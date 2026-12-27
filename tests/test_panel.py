"""Who may steer the robot from a browser, and what may be asked of it."""

import http.client
import importlib.util
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

PANEL = Path(__file__).parents[1] / "real/panel/panel.py"
WORD = "a word for the test"


class Robot:
    def __init__(self):
        self.told = []

    def tell(self, line):
        self.told.append(line)

    def stand(self, up):
        self.told.append("stand" if up else "sit")


@pytest.fixture
def ask(tmp_path, monkeypatch):
    monkeypatch.setenv("STAR_HOME", str(tmp_path / "home"))
    spec = importlib.util.spec_from_file_location("panel", PANEL)
    panel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(panel)
    robot = Robot()
    page = type("P", (panel.Page,), {"star": robot, "password": panel.Password(), "files": {"/": ("text/html", b"", '"x"')}})
    server = ThreadingHTTPServer(("127.0.0.1", 0), page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host = f"127.0.0.1:{server.server_port}"

    def ask(path, body=None, cookie=None, **more):
        c = http.client.HTTPConnection(host, timeout=5)
        head = {"Origin": f"http://{host}", "Content-Type": "application/json", **({"Cookie": cookie} if cookie else {}), **more}
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), {k.replace("_", "-"): v for k, v in head.items()})
        r = c.getresponse()
        r.read()
        c.close()
        return r.status, (r.headers["Set-Cookie"] or "").split(";")[0]

    ask.robot, ask.keep = robot, panel.KEEP
    yield ask
    server.shutdown()
    server.server_close()


def test_nothing_without_the_password(ask):
    for path in ("/stand", "/sit", "/go", "/act", "/logout"):
        assert ask(path, {"act": 4, "forward": 1, "left": 0, "turn": 0})[0] == 401
    assert ask("/state")[0] == 401
    assert ask("/stand", {}, "star=made-up")[0] == 401
    assert ask.robot.told == []


def test_the_password_is_chosen_once_and_not_kept_readable(ask):
    assert ask("/password", {"password": "short"})[0] == 400
    code, cookie = ask("/password", {"password": WORD})
    assert code == 200 and ask("/stand", {}, cookie)[0] == 200
    assert ask("/password", {"password": "another long one"})[0] == 403
    assert WORD not in ask.keep.read_text() and ask.keep.stat().st_mode & 0o777 == 0o600


def test_other_sites_get_nothing(ask):
    cookie = ask("/password", {"password": WORD})[1]
    assert ask("/stand", {}, cookie, Origin="http://elsewhere.example")[0] == 403
    assert ask("/stand", {}, cookie, Content_Type="text/plain")[0] == 403
    assert ask("/me", None, cookie, Host="elsewhere.example")[0] == 403
    assert ask.robot.told == []


def test_only_so_fast_and_only_known_moves(ask):
    cookie = ask("/password", {"password": WORD})[1]
    assert ask("/go", {"forward": 50, "left": -50, "turn": 0.5}, cookie)[0] == 200
    assert ask.robot.told == ["go 0.300 -0.100 0.500"]
    for bad in ({"act": 0}, {"act": 12}, {"act": "4; stop"}, {}):
        assert ask("/act", bad, cookie)[0] == 400
    assert ask("/go", {"forward": float("nan"), "left": 0, "turn": 0}, cookie)[0] == 400


def test_the_beat_of_the_music(ask):
    assert ask("/beat", {"beat": 3, "pace": 110})[0] == 401
    cookie = ask("/password", {"password": WORD})[1]
    assert ask("/beat", {"beat": 3.25, "pace": 110}, cookie)[0] == 200
    assert ask("/beat", {"beat": -1, "pace": 110}, cookie)[0] == 200
    assert ask.robot.told == ["beat 3.250 110.00", "beat -1.000 110.00"]
    for bad in ({"beat": 3, "pace": 900}, {"beat": float("nan"), "pace": 110}, {"beat": 3}, {"beat": "x", "pace": 110}):
        assert ask("/beat", bad, cookie)[0] == 400


def test_guessing_is_slowed_down(ask):
    ask("/password", {"password": WORD})
    assert [ask("/login", {"password": f"wrong {i}"})[0] for i in range(5)] == [401] * 5
    assert ask("/login", {"password": WORD})[0] == 429


def test_signing_out(ask):
    cookie = ask("/password", {"password": WORD})[1]
    assert ask("/logout", {}, cookie)[0] == 200
    assert ask("/stand", {}, cookie)[0] == 401
