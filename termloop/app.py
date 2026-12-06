"""Application state, key handling and rendering."""
from __future__ import annotations
import json, shutil, wave
from datetime import datetime
import numpy as np
from . import config
from .config import APP_NAME, TAGLINE, STEPS_MS, MAX_UNDO
from .engine import Engine
from .model import Track, copy_tracks, snapshot, timeline, placements, estimate_lag

MAX_REPEAT = 64
LEVELS = " ▁▂▃▄▅▆▇█"


def fmt_frames(fs):
    if fs is None:
        return "all"
    if not fs:
        return "none"
    s, parts = sorted(fs), []
    a = b = s[0]
    for f in s[1:] + [None]:
        if f is not None and f == b + 1:
            b = f
            continue
        parts.append(str(a) if a == b else f"{a}-{b}")
        if f is not None:
            a = b = f
    return ",".join(parts)


def parse_frames(text):
    text = text.strip().lower()
    if text in ("", "all", "a"):
        return None
    if text == "none":
        return frozenset()
    out = set()
    for part in text.replace(" ", ",").split(","):
        if not part:
            continue
        if "-" in part:
            x, y = part.split("-", 1)
            x, y = int(x), int(y)
            out.update(range(min(x, y), max(x, y) + 1))
        else:
            out.add(int(part))
    if any(f < 1 or f > 999 for f in out):
        raise ValueError
    return frozenset(out)


class App:
    def __init__(self, engine: Engine, cfg: dict, est_ms: float):
        self.e, self.sr, self.cfg, self.est_ms = engine, engine.sr, cfg, est_ms
        self.tracks: list[Track] = []
        self.selected: set[int] = set()
        self.cursor = 0
        self.undo_stack, self.redo_stack, self._tag = [], [], None
        self.edit_mode, self.step_i = False, 2          # step 100 ms
        self.prompt = None
        self._env_cache = {}
        self.next_id, self.msg, self.quit, self.calibrating = 1, "", False, False

    # -- helpers ---------------------------------------------------------------
    def cur(self):
        return self.tracks[self.cursor] if self.tracks else None

    def step(self):
        return max(1, int(STEPS_MS[self.step_i] * self.sr / 1000))

    def latency_ms(self):
        base = self.cfg.get("calibrated_ms")
        return (self.est_ms if base is None else base) + self.cfg.get("trim_ms", 0.0)

    def latency_samples(self):
        return int(round(self.latency_ms() * self.sr / 1000))

    def refresh(self):
        """Rebuild what the audio callback plays. In edit mode only the edited track is heard (solo)."""
        self.cursor = min(self.cursor, max(0, len(self.tracks) - 1))
        fl, n, total = timeline(self.tracks)
        if self.edit_mode and self.cur():
            play = [self.cur()]
        else:
            play = [t for t in self.tracks if t.id in self.selected]
        self.e.set_snapshot(snapshot(play, total, fl), total)
        if not self.e.playing and self.e.pos > total:
            self.e.seek(total)

    def checkpoint(self, tag=None):
        if tag is not None and tag == self._tag:
            return
        self._tag = tag
        self.undo_stack.append(copy_tracks(self.tracks))
        del self.undo_stack[:-MAX_UNDO]
        self.redo_stack.clear()

    def save_cfg(self):
        try:
            config.CONFIG_PATH.write_text(json.dumps(self.cfg, indent=2))
        except OSError:
            pass

    # -- periodic work ---------------------------------------------------------------
    def tick(self):
        f = self.e.take_finished()
        if f:
            self.on_take(f)
        if self.calibrating and self.e.cal is None and self.e.cal_result is not None:
            self.calibrating = False
            e, gap = self.e, self.e.cal_gap
            lags, ratios = [], []
            for k in range(e.CAL_BURSTS):
                win = e.cal_result[k * gap:(k + 1) * gap]
                lag, ratio = estimate_lag(win, e.cal_burst)
                if ratio >= 15 and lag < 0.5 * self.sr:
                    lags.append(lag)
                    ratios.append(ratio)
            if len(lags) < 3:
                self.msg = (f"Calibration failed ({len(lags)}/{e.CAL_BURSTS} bursts heard). Use speakers, "
                            f"raise the volume, keep the room quiet, and try again.")
                return
            med = float(np.median(lags))
            spread_ms = (max(lags) - min(lags)) * 1000 / self.sr
            self.cfg["calibrated_ms"] = round(med * 1000 / self.sr, 2)
            self.save_cfg()
            self.msg = (f"Calibrated: {self.cfg['calibrated_ms']} ms (median of {len(lags)} bursts, "
                        f"spread {spread_ms:.1f} ms)"
                        + ("" if spread_ms < 3 else " - unstable: close other audio apps / try --block 512"))

    def on_take(self, take):
        audio, win = take["audio"], take["window"]
        if not self.e.loop:
            self.e.playing = False
            self.e.seek(0)
        fl, _, total = timeline(self.tracks)
        if win is None:                                    # first take: it defines the frame length
            if len(audio) < self.sr * 0.05:
                self.msg = "Take too short - discarded."
                return
            t = Track(self.next_id, f"Take {self.next_id}", audio, offset=0)
            note = " - this track now sets the frame length. R = repeat it (x4 etc.)"
        else:                                              # window take: whatever landed inside the timeline
            written = win["written"]
            if written.sum() < self.sr * 0.05:
                self.msg = "Nothing recorded inside the window - discarded."
                return
            if win["wrapped"] or written.all():
                a, b = 0, total
            else:                                          # whole frames that were touched, so x N stays in phase
                idx = np.flatnonzero(written)
                a = (int(idx[0]) // fl) * fl
                b = min(total, -(-(int(idx[-1]) + 1) // fl) * fl)
            t = Track(self.next_id, f"Take {self.next_id}", audio, offset=a, in_pt=a, out_pt=b)
            note = f" (frames {a // fl + 1}-{-(-b // fl)})"
        self.checkpoint()
        self.next_id += 1
        self.tracks.append(t)
        self.selected.add(t.id)
        self.cursor = len(self.tracks) - 1
        self.refresh()
        self.msg = f"Recorded {t.name}, {t.length / self.sr:.2f}s{note}"

    # -- prompt (typed input) ---------------------------------------------------------
    def start_prompt(self, kind, label):
        self.prompt = {"kind": kind, "label": label, "buf": ""}

    def prompt_key(self, k):
        p = self.prompt
        if k == "\x1b":
            self.prompt = None
            self.msg = "Cancelled."
        elif k == "\r":
            self.prompt = None
            self.apply_prompt(p["kind"], p["buf"])
        elif k in ("\x08", "\x7f"):
            p["buf"] = p["buf"][:-1]
        elif len(k) == 1 and k.isprintable() and len(p["buf"]) < 24:
            p["buf"] += k

    def apply_prompt(self, kind, text):
        t = self.cur()
        if not t:
            return
        try:
            if kind == "repeat":
                n = int(text)
                if not 1 <= n <= MAX_REPEAT:
                    raise ValueError
                self.checkpoint()
                t.repeat = n
                self.refresh()
                if t is self.tracks[0]:
                    fl, nn, total = timeline(self.tracks)
                    self.msg = f"Timeline is now {nn} frame(s) x {fl / self.sr:.2f}s = {total / self.sr:.2f}s"
                else:
                    self.msg = f"{t.name} plays x{n}"
            else:
                fs = parse_frames(text)
                self.checkpoint()
                t.frames = fs
                self.refresh()
                self.msg = f"{t.name} plays in frames: {fmt_frames(fs)}"
        except ValueError:
            self.msg = ("Enter a whole number from 1 to %d." % MAX_REPEAT) if kind == "repeat" else \
                       "Frames: e.g. 2,4  or  1-3  or  all"

    # -- key handling ---------------------------------------------------------------
    def seek_by(self, n):
        _, _, total = timeline(self.tracks)
        self.e.seek(int(np.clip(self.e.pos + n, 0, max(0, total - 1))))

    def handle(self, k: str):
        e = self.e
        if e.cal is not None or self.calibrating:
            return
        if self.prompt:
            self.prompt_key(k)
            return
        if e.recording or e.want_rec:                    # keep the take safe while recording
            if k == " ":
                e.want_rec = False
                self.msg = "Recording stopped."
            elif k in ("l", "L"):
                e.loop = not e.loop
            elif k in ("m", "M"):
                e.monitor = not e.monitor
            return
        t = self.cur()
        fl, nframes, total = timeline(self.tracks)
        if k in ("q", "Q", "\x03"):
            self.quit = True
        elif k == " ":                                   # record from the playhead
            if self.edit_mode:
                self.edit_mode, self._tag = False, None
                self.refresh()
            if not e.playing and e.pos >= e.loop_len:
                e.seek(0)
            e.rec_comp = self.latency_samples()
            e.playing, e.want_rec = True, True
            self.msg = ("Recording into the loop window: everything inside it is kept, each lap overwrites "
                        "the last. Space to finish." if e.loop_len else "Recording...")
            if e.loop_len and not e.loop:
                self.msg = "Recording to the end of the timeline (press L to keep going across laps). Space to finish."
        elif k in ("p", "P"):                            # play / pause (keeps the playhead)
            if e.playing:
                e.playing = False
                self.msg = "Paused."
            elif e.snap:
                if e.pos >= e.loop_len:
                    e.seek(0)
                e.playing = True
                self.msg = "Playing" + (f" {t.name} only (edit mode)." if self.edit_mode and t else ".")
            else:
                self.msg = "Nothing to play here (Enter or 1-9 selects tracks; frames/trim may be silent)."
        elif k in ("0", "HOME"):
            e.seek(0)
        elif k == "END":
            e.seek(max(0, total - 1))
        elif k == "LEFT":
            self.seek_by(-self.step())
        elif k == "RIGHT":
            self.seek_by(self.step())
        elif k == "PGUP":
            self.seek_by(-fl)
        elif k == "PGDN":
            self.seek_by(fl)
        elif k == "\t":
            self.step_i = (self.step_i + 1) % len(STEPS_MS)
        elif k in ("l", "L"):
            e.loop = not e.loop
        elif k in ("m", "M"):
            e.monitor = not e.monitor
        elif k == "UP":
            if self.edit_mode:
                self.step_i = min(len(STEPS_MS) - 1, self.step_i + 1)
            else:
                self.cursor = max(0, self.cursor - 1)
        elif k == "DOWN":
            if self.edit_mode:
                self.step_i = max(0, self.step_i - 1)
            else:
                self.cursor = min(len(self.tracks) - 1, self.cursor + 1) if self.tracks else 0
        elif k == "\r" or k == "\x1b":
            if self.edit_mode:
                self.edit_mode, self._tag = False, None
                self.refresh()
            elif k == "\r" and t:
                self.selected ^= {t.id}
                self.refresh()
        elif len(k) == 1 and k in "123456789":
            i = int(k) - 1
            if i < len(self.tracks):
                self.selected ^= {self.tracks[i].id}
                self.refresh()
        elif k in ("a", "A"):
            ids = {x.id for x in self.tracks}
            self.selected = set() if self.selected == ids else ids
            self.refresh()
        elif k in ("e", "E"):
            if t:
                self.edit_mode = not self.edit_mode
                self._tag = None
                self.refresh()
                if self.edit_mode:
                    self.msg = ("Edit: move the playhead with ←/→, press P to listen, then [ = start here, "
                                "] = end here.")
        elif self.edit_mode and t and k in ("[", "]", ",", "."):
            self.checkpoint(("edit", t.id))
            n = self.step()
            if k == "[":
                t.trim_head(e.pos - t.offset)            # new start = playhead
            elif k == "]":
                t.trim_tail(e.pos - t.end)               # new end = playhead
            elif k == ",":
                t.move(-n)
            else:
                t.move(n)
            self.refresh()
        elif k in ("r", "R") and t:
            self.start_prompt("repeat", f"Play {t.name} how many times (x)? ")
        elif k in ("f", "F") and t:
            self.start_prompt("frames", f"{t.name} plays in which frames? (e.g. 2,4  1-3  all) ")
        elif k in ("x", "X", "DEL") and t:
            self.checkpoint()
            self.tracks.remove(t)
            self.selected.discard(t.id)
            self.edit_mode = False
            self.refresh()
            self.msg = f"Deleted {t.name} (U to undo)"
        elif k in ("u", "U", "y", "Y"):
            undo = k in ("u", "U")
            src, dst = (self.undo_stack, self.redo_stack) if undo else (self.redo_stack, self.undo_stack)
            if src:
                dst.append(copy_tracks(self.tracks))
                self.tracks = src.pop()
                self._tag = None
                self.selected &= {x.id for x in self.tracks}
                self.refresh()
                self.msg = "Undo" if undo else "Redo"
            else:
                self.msg = "Nothing to undo." if undo else "Nothing to redo."
        elif k in ("-", "=", "+") and t:
            self.checkpoint(("gain", t.id))
            t.gain = round(float(np.clip(t.gain + (-0.1 if k == "-" else 0.1), 0.0, 2.0)), 2)
            self.refresh()
        elif k in ("<", ">"):
            self.cfg["trim_ms"] = round(self.cfg.get("trim_ms", 0.0) + (-1.0 if k == "<" else 1.0), 1)
            self.save_cfg()
            self.msg = f"Latency trim {self.cfg['trim_ms']:+.1f} ms (applies to new takes)"
        elif k in ("c", "C"):
            self.calibrating = True
            self.msg = "Calibrating: playing noise bursts through the speakers - stay quiet..."
            e.start_calibration()
        elif k in ("w", "W"):
            self.export(only_cursor=(k == "W"))

    # -- export ---------------------------------------------------------------------
    def export(self, only_cursor=False):
        fl, _, total = timeline(self.tracks)
        trk = [self.cur()] if only_cursor else [x for x in self.tracks if x.id in self.selected]
        snap = snapshot([x for x in trk if x], total, fl)
        if not snap:
            self.msg = "Nothing to export."
            return
        mix = np.zeros(total, np.float32)
        for a, s, g in snap:
            mix[s:s + len(a)] += a * g
        pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
        config.OUT_DIR.mkdir(exist_ok=True)
        label = trk[0].name.replace(" ", "_") if only_cursor else "mix"
        path = config.OUT_DIR / f"{label}_{datetime.now():%Y%m%d_%H%M%S}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sr)
            w.writeframes(pcm.tobytes())
        self.msg = f"Saved {path}"

    # -- rendering ---------------------------------------------------------------------
    def envelope(self, t, W, span):
        """Peak height (0..1) of the track's full audio per screen column (cached)."""
        base = t.offset - t.in_pt                       # timeline position of audio[0]
        key = (t.id, id(t.audio), W, span, base)
        env = self._env_cache.get(key)
        if env is None:
            if len(self._env_cache) > 40:
                self._env_cache.clear()
            mx = float(np.abs(t.audio).max(initial=0.0)) or 1.0
            env = np.zeros(W)
            for c in range(W):
                a = max(0, int(c * span / W) - base)
                b = min(len(t.audio), int((c + 1) * span / W) - base)
                if b > a:
                    env[c] = np.abs(t.audio[a:b]).max() / mx
            self._env_cache[key] = env
        return env

    def draw(self) -> str:
        e, sr = self.e, self.sr
        cols = max(100, shutil.get_terminal_size((120, 30)).columns)
        fl, nfr, total = timeline(self.tracks)
        span = max(total, sr)
        fmt = lambda s: f"{int(s // 60):02d}:{s % 60:05.2f}"
        if e.recording or e.want_rec:
            state = "\x1b[1;31m● REC  \x1b[0m"
        elif e.playing:
            state = "\x1b[1;32m▶ PLAY \x1b[0m"
        elif e.pos > 0:
            state = "\x1b[1;33m❚❚ PAUSE\x1b[0m"
        else:
            state = "■ STOP "
        db = 20 * np.log10(max(e.peak, 1e-5))
        fill = int(np.clip((db + 60) / 60, 0, 1) * 20)
        meter = "█" * fill + "░" * (20 - fill)
        src = "measured" if self.cfg.get("calibrated_ms") is not None else "estimated"
        curframe = min(nfr, e.pos // fl + 1) if fl else 0
        L = [
            f"\x1b[1m {APP_NAME}\x1b[0m  ·  {TAGLINE}",
            " " + "─" * (cols - 2),
            f" {state} {fmt(e.pos / sr)} / {fmt(total / sr)}   Frame {curframe}/{nfr} ({fl / sr:.2f}s each)   "
            f"Loop: {'ON ' if e.loop else 'off'}   Monitor: {'ON ' if e.monitor else 'off'}   Xruns: {e.xruns}",
            f" Input [{meter}] {db:6.1f} dB   Latency comp: {self.latency_ms():.1f} ms "
            f"({src}, trim {self.cfg.get('trim_ms', 0.0):+.1f})   Step: {STEPS_MS[self.step_i]} ms (Tab)",
            "",
        ]
        head = (f"   {'#':>2} {'Sel':<3} {'Name':<8} {'Start':>8} {'Length':>8} {'x':>3} "
                f"{'Frames':<9} {'Gain':>5} ")
        pre = len(head)
        W = max(12, cols - pre - 1)
        col = lambda s, w=W: min(w - 1, max(0, int(s / span * w)))

        ruler = [" "] * W
        for f in range(nfr):
            c, label = col(f * fl), str(f + 1)
            if all(ruler[j] == " " for j in range(c, min(W, c + len(label) + 1))) and c + len(label) <= W:
                ruler[c:c + len(label)] = label
        L.append(head + "".join(ruler))
        for i, t in enumerate(self.tracks):
            sel = t.id in self.selected
            row = ["·"] * W
            for _, a0, a1 in placements(t, total, fl):
                for j in range(col(a0), min(W, max(col(a0) + 1, int(np.ceil(a1 / span * W))))):
                    row[j] = "█" if sel else "▒"
            row[col(e.pos)] = "│"
            line = (f" {'>' if i == self.cursor else ' '}{i + 1:>2} [{'x' if sel else ' '}] "
                    f"{t.name:<8.8} {t.offset / sr:>7.3f}s {t.length / sr:>7.3f}s {t.repeat:>3} "
                    f"{fmt_frames(t.frames):<9.9} {int(t.gain * 100):>4d}% " + "".join(row))
            if i == self.cursor:
                line = ("\x1b[33;7m" if self.edit_mode else "\x1b[7m") + line + "\x1b[0m"
            L.append(line)
        if e.recording and e.rec_written is not None:
            wr, row = e.rec_written, ["·"] * W
            for c in range(W):
                if wr[int(c * span / W):max(int(c * span / W) + 1, int((c + 1) * span / W))].any():
                    row[c] = "▓"
            row[col(e.pos)] = "│"
            L.append("\x1b[31m" + ("   ● recording (live)").ljust(pre) + "".join(row) + "\x1b[0m")
        if not self.tracks:
            L.append("   (no tracks yet - press SPACE to record your first take; it sets the frame length)")
        L.append("")

        t = self.cur()
        if self.edit_mode and t:
            W2 = cols - 4
            col2 = lambda s: min(W2 - 1, max(0, int(s / span * W2)))
            env = self.envelope(t, W2, span)
            wave_row, marks = [], [" "] * W2
            ph = col2(e.pos)
            for c in range(W2):
                h = env[c]
                idx = 0 if h <= 0 else max(1, min(8, int(np.sqrt(h) * 8)))
                ch = LEVELS[idx] if idx else "·"
                tc = (c + 0.5) * span / W2
                active = t.offset <= tc < t.end
                if c == ph:
                    wave_row.append("\x1b[7m" + (ch if idx else " ") + "\x1b[0m")
                elif active:
                    wave_row.append(ch)
                else:
                    wave_row.append("\x1b[2m" + ch + "\x1b[0m")
            marks[col2(t.offset)] = "["
            marks[col2(max(t.offset, t.end - 1))] = "]"
            marks[ph] = "▲"
            r2 = [" "] * W2
            for f in range(nfr):
                c, label = col2(f * fl), str(f + 1)
                if c + len(label) <= W2 and all(r2[j] == " " for j in range(c, min(W2, c + len(label) + 1))):
                    r2[c:c + len(label)] = label
            L.append(f"\x1b[33m EDIT {t.name} (solo)  start {fmt(t.offset / sr)}  end {fmt(t.end / sr)}  "
                     f"playhead {fmt(e.pos / sr)}\x1b[0m")
            L.append("  " + "".join(r2))
            L.append("  " + "".join(wave_row))
            L.append("  " + "".join(marks))
            L.append("\x1b[33m ←/→ playhead (Tab: step)  P play/pause  [ start here  ] end here  "
                     ", . shift track  Esc done\x1b[0m")
        else:
            L.extend(["", "", "", "", ""])
        if self.prompt:
            L.append(f"\x1b[1;36m {self.prompt['label']}{self.prompt['buf']}_\x1b[0m")
        else:
            L.append(f" {self.msg}")
        L.append("")
        L.append(" SPACE rec/stop  P play/pause  ←/→ playhead  0 rewind  L loop  ↑/↓ track  Enter/1-9 select  E edit")
        L.append(" R repeat x4  F frames 2,4  U undo  Y redo  X delete  -/= gain  A select all  M monitor")
        L.append(" C calibrate  < > latency trim  W export mix  Shift+W export track  Q quit")
        return "\x1b[H" + "".join(l + "\x1b[K\n" for l in L) + "\x1b[J"
