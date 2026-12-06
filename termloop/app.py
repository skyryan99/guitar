"""Application state, key handling and rendering."""
from __future__ import annotations
import json, shutil, wave
from datetime import datetime
import numpy as np
from . import config
from .config import APP_NAME, TAGLINE, STEPS_MS, MAX_UNDO
from .engine import Engine
from .model import Track, copy_tracks, snapshot, estimate_lag

class App:
    def __init__(self, engine: Engine, cfg: dict, est_ms: float):
        self.e, self.sr, self.cfg, self.est_ms = engine, engine.sr, cfg, est_ms
        self.tracks: list[Track] = []
        self.selected: set[int] = set()
        self.cursor = 0
        self.undo_stack, self.redo_stack, self._tag = [], [], None
        self.edit_mode, self.step_i = False, 1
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
        self.cursor = min(self.cursor, max(0, len(self.tracks) - 1))
        self.e.set_snapshot(snapshot([t for t in self.tracks if t.id in self.selected]))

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
            self.on_take(*f)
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

    def on_take(self, audio, start, heard, loop_len):
        if not self.e.loop:
            self.e.playing, self.e.pos = False, 0
        if len(audio) < self.sr * 0.05:
            self.msg = "Take too short - discarded."
            return
        comp = self.latency_samples() if heard else 0   # nothing to sync to for a first take
        self.checkpoint()
        t = Track(self.next_id, f"Take {self.next_id}", audio, offset=start - comp)
        if loop_len > 0:                                # overdub in a loop: don't stretch the loop
            t.out_pt = int(max(1, min(len(audio), loop_len - t.offset)))
        self.next_id += 1
        self.tracks.append(t)
        self.selected.add(t.id)
        self.cursor = len(self.tracks) - 1
        self.refresh()
        self.msg = f"Recorded {t.name} ({len(audio) / self.sr:.2f}s, comp {comp * 1000 / self.sr:.1f} ms)"

    # -- key handling ---------------------------------------------------------------
    def handle(self, k: str):
        e = self.e
        if e.cal is not None or self.calibrating:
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
        if k in ("q", "Q", "\x03"):
            self.quit = True
        elif k == " ":
            if not e.playing:
                e.pos, e.playing = 0, True
            e.want_rec = True
            self.msg = "Recording..."
        elif k in ("p", "P"):
            if e.playing:
                e.playing, e.pos = False, 0
            elif e.loop_len > 0:
                e.pos, e.playing = 0, True
            else:
                self.msg = "Nothing selected to play (Enter or 1-9 toggles a track)."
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
        elif k == "\r":
            if self.edit_mode:
                self.edit_mode, self._tag = False, None
            elif t:
                self.selected ^= {t.id}
                self.refresh()
        elif k == "\x1b":
            self.edit_mode, self._tag = False, None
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
        elif self.edit_mode and t and k in ("LEFT", "RIGHT", "[", "]", ",", "."):
            self.checkpoint(("edit", t.id))
            n = self.step()
            {"LEFT": lambda: t.move(-n), "RIGHT": lambda: t.move(n),
             "[": lambda: t.trim_head(-n), "]": lambda: t.trim_head(n),
             ",": lambda: t.trim_tail(-n), ".": lambda: t.trim_tail(n)}[k]()
            self.refresh()
        elif k in ("x", "X", "DEL") and t:
            self.checkpoint()
            self.tracks.remove(t)
            self.selected.discard(t.id)
            self.edit_mode = False
            self.refresh()
            self.msg = f"Deleted {t.name} (U to undo)"
        elif k in ("u", "U"):
            if self.undo_stack:
                self.redo_stack.append(copy_tracks(self.tracks))
                self.tracks = self.undo_stack.pop()
                self._tag = None
                self.selected &= {x.id for x in self.tracks}
                self.refresh()
                self.msg = "Undo"
            else:
                self.msg = "Nothing to undo."
        elif k in ("y", "Y"):
            if self.redo_stack:
                self.undo_stack.append(copy_tracks(self.tracks))
                self.tracks = self.redo_stack.pop()
                self._tag = None
                self.selected &= {x.id for x in self.tracks}
                self.refresh()
                self.msg = "Redo"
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
            self.msg = "Calibrating: playing a noise burst through the speakers - stay quiet..."
            e.start_calibration()
        elif k in ("w", "W"):
            self.export(only_cursor=(k == "W"))

    # -- export ---------------------------------------------------------------------
    def export(self, only_cursor=False):
        trk = [self.cur()] if only_cursor else [x for x in self.tracks if x.id in self.selected]
        snap = snapshot([x for x in trk if x])
        if not snap:
            self.msg = "Nothing to export."
            return
        mix = np.zeros(max(s + len(a) for a, s, _ in snap), np.float32)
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
    def draw(self) -> str:
        e, sr = self.e, self.sr
        cols = max(90, shutil.get_terminal_size((110, 30)).columns)
        fmt = lambda s: f"{int(s // 60):02d}:{s % 60:05.2f}"
        if e.recording or e.want_rec:
            state = "\x1b[1;31m● REC \x1b[0m"
        elif e.playing:
            state = "\x1b[1;32m▶ PLAY\x1b[0m"
        else:
            state = "■ STOP"
        db = 20 * np.log10(max(e.peak, 1e-5))
        fill = int(np.clip((db + 60) / 60, 0, 1) * 20)
        meter = "█" * fill + "░" * (20 - fill)
        src = "measured" if self.cfg.get("calibrated_ms") is not None else "estimated"
        L = [
            f"\x1b[1m {APP_NAME}\x1b[0m  ·  {TAGLINE}",
            " " + "─" * (cols - 2),
            f" {state}  {fmt(e.pos / sr)} / {fmt(e.loop_len / sr)}   "
            f"Loop: {'ON ' if e.loop else 'off'}   Monitor: {'ON ' if e.monitor else 'off'}   "
            f"Rate: {sr} Hz   Xruns: {e.xruns}",
            f" Input [{meter}] {db:6.1f} dB   Latency comp: {self.latency_ms():.1f} ms "
            f"({src}, trim {self.cfg.get('trim_ms', 0.0):+.1f})",
            "",
            f"   #  Sel  {'Name':<8} {'Start':>8} {'Length':>8} {'Gain':>5}  Timeline",
        ]
        span = max([t.end for t in self.tracks] + [e.loop_len, sr])
        W = max(12, cols - 50)
        col = lambda s: min(W - 1, max(0, int(s / span * W)))
        for i, t in enumerate(self.tracks):
            sel = t.id in self.selected
            row = ["·"] * W
            a = col(max(0, t.offset))
            b = min(W, max(a + 1, int(np.ceil(max(0, t.end) / span * W))))
            for j in range(a, b):
                row[j] = "█" if sel else "▒"
            if e.playing:
                row[col(e.pos)] = "│"
            line = (f" {'>' if i == self.cursor else ' '}{i + 1:>2} [{'x' if sel else ' '}] "
                    f"{t.name:<8.8} {t.offset / sr:>7.3f}s {t.length / sr:>7.3f}s {int(t.gain * 100):>4d}%  "
                    + "".join(row))
            if i == self.cursor:
                line = ("\x1b[33;7m" if self.edit_mode else "\x1b[7m") + line + "\x1b[0m"
            L.append(line)
        if not self.tracks:
            L.append("   (no tracks yet - press SPACE to record your first take)")
        L.append("")
        if self.edit_mode:
            L.append(f"\x1b[33m EDIT {self.cur().name}: step {STEPS_MS[self.step_i]} ms (↑/↓)   "
                     f"←/→ move   [ ] head edge   , . tail edge   Enter/Esc done\x1b[0m")
        else:
            L.append("")
        L.append(f" {self.msg}")
        L.append("")
        L.append(" SPACE record/stop   P play/stop   L loop   ↑/↓ cursor   Enter or 1-9 select   A all   E edit")
        L.append(" U undo   Y redo   X delete   -/= gain   C calibrate latency   < > latency trim   "
                 "M monitor   W export mix   Shift+W export track   Q quit")
        return "\x1b[H" + "".join(l + "\x1b[K\n" for l in L) + "\x1b[J"

