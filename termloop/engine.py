"""Full-duplex audio callback engine."""
from __future__ import annotations
import numpy as np
from .model import render_block

class Engine:
    def __init__(self, sr: int):
        self.sr = sr
        self.snap, self.loop_len = [], 0
        self.pos = 0
        self.playing = self.loop = self.monitor = False
        self.want_rec = self.recording = False
        self.finished = None            # dict, see callback
        self.rec_comp = 0               # latency compensation (samples), set by the UI
        self.rec_written = None         # live bool mask of the window being recorded
        self.peak = 0.0
        self._seek = None
        self.xruns = 0
        self.cal = None
        self.cal_result = None
        self.cal_burst = None
        self._chunks, self._rec_start, self._rec_heard = [], 0, False
        self._win, self._wrapped, self._prev, self._comp = None, False, 0, 0

    # -- called from the UI thread -------------------------------------------
    def set_snapshot(self, snap, total):
        self.loop_len = total
        self.snap = snap

    def seek(self, p):
        p = max(0, int(p))
        self._seek = p
        if not self.playing:
            self.pos = p

    def take_finished(self):
        f, self.finished = self.finished, None
        return f

    CAL_BURSTS, CAL_GAP_S = 5, 0.6

    def start_calibration(self):
        """Play a train of identical noise bursts; the UI measures each one separately."""
        rng = np.random.default_rng(1)
        n = int(0.15 * self.sr)
        self.cal_burst = (rng.uniform(-1, 1, n) * np.hanning(n) * 0.7).astype(np.float32)
        self.cal_gap = int(self.CAL_GAP_S * self.sr)
        total = self.cal_gap * self.CAL_BURSTS + int(0.4 * self.sr)
        train = np.zeros(total, np.float32)
        for k in range(self.CAL_BURSTS):
            train[k * self.cal_gap: k * self.cal_gap + n] = self.cal_burst
        self.cal_result = None
        self.playing, self.pos = False, 0
        self.cal = {"i": 0, "in": [], "got": 0, "train": train}

    # -- audio callback ----------------------------------------------------------
    def callback(self, indata, outdata, frames, time_info, status):
        if status:
            self.xruns += 1
        if self._seek is not None:
            self.pos, self._seek = self._seek, None
        x = indata[:, 0] if indata.shape[1] == 1 else indata.mean(axis=1)
        self.peak = max(float(np.abs(x).max(initial=0.0)), self.peak * 0.92)
        out = np.zeros(frames, np.float32)

        if self.cal is not None:
            c = self.cal
            train = c["train"]
            if c["i"] < len(train):
                m = min(frames, len(train) - c["i"])
                out[:m] = train[c["i"]:c["i"] + m]
                c["i"] += m
            c["in"].append(x.copy())
            c["got"] += frames
            if c["got"] >= len(train):
                self.cal_result = np.concatenate(c["in"])
                self.cal = None
        else:
            if self.want_rec and not self.recording:                     # start take
                self.recording, self._chunks = True, []
                self._rec_start = self.pos
                self._rec_heard = self.playing and bool(self.snap)
                self._comp = self.rec_comp if self._rec_heard else 0
                if self.loop_len > 0:        # window mode: write into a buffer aligned to the timeline
                    self._win = np.zeros(self.loop_len, np.float32)
                    self.rec_written = np.zeros(self.loop_len, bool)
                    self._wrapped, self._prev = False, self.pos
                else:                        # first take: plain linear recording
                    self._win = None
            elif self.recording and not self.want_rec:                   # finish take
                self.recording = False
                if self._win is not None:
                    self.finished = {"audio": self._win, "start": self._rec_start, "heard": self._rec_heard,
                                     "window": {"written": self.rec_written, "wrapped": self._wrapped}}
                else:
                    audio = np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)
                    self.finished = {"audio": audio, "start": self._rec_start, "heard": self._rec_heard,
                                     "window": None}
                self._chunks, self._win, self.rec_written = [], None, None
            if self.recording:
                if self._win is not None:
                    self._write_window(x)
                else:
                    self._chunks.append(x.copy())
            if self.playing:
                self.pos = render_block(out, self.snap, self.pos, self.loop_len, self.loop)
                if not self.loop and self.loop_len > 0:
                    if self.recording:
                        if self.pos >= self.loop_len + self._comp:
                            self.want_rec = False      # end of the timeline reached
                    elif self.pos >= self.loop_len:
                        self.playing, self.pos = False, 0
            if self.monitor:
                out += x

        np.clip(out, -1.0, 1.0, out=out)
        outdata[:] = out[:, None]

    def _write_window(self, x):
        """Record into the timeline-aligned window; each lap overwrites what it covers."""
        win, T, n = self._win, len(self._win), len(x)
        if self.pos < self._prev:
            self._wrapped = True
        self._prev = self.pos
        idx = self.pos - self._comp + np.arange(n)          # timeline position each sample belongs to
        if self.loop:
            if self._wrapped:
                keep = np.ones(n, bool)
            else:
                keep = idx >= 0                              # nothing exists before the start of lap 1
            idx = idx % T
        else:
            keep = (idx >= 0) & (idx < T)
        win[idx[keep]] = x[keep]
        self.rec_written[idx[keep]] = True
