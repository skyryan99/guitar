import numpy as np
from termloop import config
from termloop.app import App
from termloop.engine import Engine
from termloop.model import estimate_lag, render_block

SR, LAT, B = 48000, 1920, 480  # 40 ms simulated round trip


def run(engine, seconds):
    """Simulated duplex stream: the mic hears the speaker output delayed by LAT."""
    n = int(seconds * SR)
    buf = np.zeros(n + LAT + B, np.float32)
    for i in range(0, n, B):
        od = np.zeros((B, 2), np.float32)
        engine.callback(buf[i:i + B, None].copy(), od, B, None, None)
        buf[i + LAT:i + LAT + B] += od[:, 0]


def test_calibration_recovers_latency(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "cfg.json")
    e = Engine(SR); app = App(e, {}, 10.0); app.handle("c")
    run(e, 5)
    app.tick()
    assert abs(app.cfg["calibrated_ms"] - LAT * 1000 / SR) < 0.1, app.msg


def test_overdub_lines_up_with_first_take(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "cfg.json")
    e = Engine(SR)
    app = App(e, {"calibrated_ms": LAT * 1000 / SR, "trim_ms": 0.0}, 10.0)
    click = np.zeros(2 * SR, np.float32); click[SR // 2] = 1
    app.handle(" ")
    for i in range(0, 2 * SR, B):
        e.callback(click[i:i + B, None].copy(), np.zeros((B, 2), np.float32), B, None, None)
    app.handle(" "); e.callback(np.zeros((B, 1), np.float32), np.zeros((B, 2), np.float32), B, None, None); app.tick()
    app.handle(" "); run(e, 2.2)
    app.handle(" "); run(e, 0.05); app.tick()
    t1, t2 = app.tracks
    assert t1.offset + int(np.argmax(t1.audio)) == t2.offset + int(np.argmax(t2.audio))


def test_loop_wrap():
    out = np.zeros(400, np.float32)
    p = render_block(out, [(np.ones(100, np.float32), 250, 1.0)], 100, 300, True)
    assert out[150] == 1 and out[199] == 1 and out[200] == 0 and p == 200


def test_edit_undo_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "cfg.json")
    app = App(Engine(SR), {}, 10.0)
    from termloop.model import Track
    app.tracks = [Track(1, "Take 1", np.zeros(SR, np.float32), 0)]
    app.handle("e"); app.handle("RIGHT"); app.handle("]")
    assert app.tracks[0].offset == 960 and app.tracks[0].in_pt == 480
    app.handle("\x1b"); app.handle("u")
    assert app.tracks[0].offset == 0 and app.tracks[0].in_pt == 0
    app.handle("x"); assert not app.tracks
    app.handle("u"); assert len(app.tracks) == 1
