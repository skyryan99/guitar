import numpy as np
from termloop import config
from termloop.app import App
from termloop.engine import Engine
from termloop.model import estimate_lag, render_block, placements, timeline, snapshot, Track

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
    app.tracks = [Track(1, "Take 1", np.zeros(SR, np.float32), 0)]
    app.handle("e"); app.handle("."); app.handle(".")       # shift track later by 2 x 100 ms
    assert app.tracks[0].offset == 9600
    app.handle("\x1b"); app.handle("u")
    assert app.tracks[0].offset == 0                          # one undo reverts the whole edit
    app.handle("x"); assert not app.tracks
    app.handle("u"); assert len(app.tracks) == 1


def _base_app(tmp_path, monkeypatch, frames_s=1.0):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "cfg.json")
    app = App(Engine(SR), {"calibrated_ms": 0.0, "trim_ms": 0.0}, 0.0)
    n = int(frames_s * SR)
    app.tracks = [Track(1, "Take 1", np.ones(n, np.float32), 0)]
    app.selected = {1}; app.next_id = 2; app.refresh()
    return app


def test_repeat_extends_timeline(tmp_path, monkeypatch):
    app = _base_app(tmp_path, monkeypatch)
    app.handle("r")
    for ch in "4\r":
        app.handle(ch)
    assert timeline(app.tracks) == (SR, 4, 4 * SR) and app.e.loop_len == 4 * SR


def test_frame_selection_plays_only_chosen_frames(tmp_path, monkeypatch):
    app = _base_app(tmp_path, monkeypatch)
    app.tracks[0].repeat = 4
    t2 = Track(2, "Take 2", np.ones(SR, np.float32), 0, repeat=4)   # one frame long, x4
    app.tracks.append(t2); app.selected.add(2)
    app.cursor = 1
    app.handle("f")
    for ch in "2,4\r":
        app.handle(ch)
    assert t2.frames == frozenset({2, 4})
    spans = [(a0 // SR, a1 // SR) for _, a0, a1 in placements(t2, 4 * SR, SR)]
    assert spans == [(1, 2), (3, 4)]


def test_other_tracks_clipped_to_track_one(tmp_path, monkeypatch):
    app = _base_app(tmp_path, monkeypatch)
    long = Track(2, "Take 2", np.ones(3 * SR, np.float32), 0)
    assert placements(long, SR, SR) == [(0, 0, SR)]


def test_pause_keeps_playhead_and_marks_use_playhead(tmp_path, monkeypatch):
    app = _base_app(tmp_path, monkeypatch, frames_s=2.0)
    e = app.e
    app.handle("e")                                   # edit mode (solo)
    for _ in range(3):
        app.handle("RIGHT")                           # 3 x 100 ms
    assert e.pos == int(0.3 * SR)
    app.handle("p"); assert e.playing
    run(e, 0.2)
    app.handle("p"); assert not e.playing
    pos = e.pos; assert pos > int(0.3 * SR)
    app.handle("["); t = app.tracks[0]
    assert t.offset == pos and t.in_pt == pos          # start moved to the playhead
    e.seek(int(1.5 * SR)); app.handle("]")
    assert t.end == int(1.5 * SR)


def _drive(e, seconds, mic):
    """Feed `mic(i)` samples (callable taking absolute sample index array) while the engine runs."""
    n = int(seconds * SR); done = 0
    while done < n:
        idx = done + np.arange(B)
        od = np.zeros((B, 2), np.float32)
        e.callback(mic(idx)[:, None].astype(np.float32), od, B, None, None)
        done += B


def test_record_mid_loop_keeps_only_the_window(tmp_path, monkeypatch):
    app = _base_app(tmp_path, monkeypatch, frames_s=1.0)   # 1 s timeline, silent base audio is ones
    e = app.e
    app.handle("l")                                        # loop on
    app.handle("p"); _drive(e, 0.30, lambda i: np.zeros(len(i)))   # playhead now ~0.3 s into the loop
    app.handle(" ")                                        # start recording mid-loop
    # mic hears a value equal to the (absolute) elapsed sample count marker; 2.5 laps of recording
    _drive(e, 2.5, lambda i: np.ones(len(i)) * 0.5)
    app.handle(" "); _drive(e, 0.05, lambda i: np.zeros(len(i))); app.tick()
    t = app.tracks[1]
    assert t.offset == 0 and t.length == SR                # wrapped -> whole window
    assert np.all(t.audio[:SR] == 0.5)                      # every part of the window got recorded


def test_partial_window_trims_to_touched_frames(tmp_path, monkeypatch):
    app = _base_app(tmp_path, monkeypatch, frames_s=1.0)
    app.tracks[0].repeat = 4; app.refresh()                # 4 frames
    e = app.e
    e.seek(int(1.2 * SR))                                   # inside frame 2
    app.handle(" ")
    _drive(e, 0.5, lambda i: np.ones(len(i)) * 0.25)       # stays inside frame 2 (1.2 s -> 1.7 s)
    app.handle(" "); _drive(e, 0.05, lambda i: np.zeros(len(i))); app.tick()
    t = app.tracks[1]
    assert (t.offset, t.length) == (SR, SR)                 # snapped to frame 2
    assert t.audio[int(1.3 * SR)] == 0.25 and t.audio[int(1.1 * SR)] == 0


def test_no_loop_stops_at_end_of_timeline(tmp_path, monkeypatch):
    app = _base_app(tmp_path, monkeypatch, frames_s=1.0)
    e = app.e
    e.seek(int(0.5 * SR)); app.handle(" ")
    _drive(e, 2.0, lambda i: np.ones(len(i)) * 0.5)         # would run 2 s, timeline ends after 0.5 s
    assert not e.want_rec
    app.tick(); t = app.tracks[1]
    assert t.in_pt == 0 and t.out_pt == SR and t.audio[SR - 1] == 0.5


def test_draw_rows_align(tmp_path, monkeypatch):
    import re
    app = _base_app(tmp_path, monkeypatch)
    app.tracks[0].repeat = 4; app.refresh(); app.handle("e")
    out = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", app.draw())
    assert all(len(l) <= 120 for l in out.splitlines())
