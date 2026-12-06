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
        self.finished = None            # (audio, start_pos, heard_playback, loop_len)
        self.peak = 0.0
        self.xruns = 0
        self.cal = None
        self.cal_result = None
        self.cal_burst = None
        self._chunks, self._rec_start, self._rec_heard, self._rec_loop = [], 0, False, 0

    # -- called from the UI thread -------------------------------------------
    def set_snapshot(self, snap):
        self.loop_len = max((s + len(a) for a, s, _ in snap), default=0)
        self.snap = snap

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
                self._rec_loop = self.loop_len if (self.loop and self.playing) else 0
            elif self.recording and not self.want_rec:                   # finish take
                chunks, self._chunks, self.recording = self._chunks, [], False
                audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
                self.finished = (audio, self._rec_start, self._rec_heard, self._rec_loop)
            if self.recording:
                self._chunks.append(x.copy())
            if self.playing:
                self.pos = render_block(out, self.snap, self.pos, self.loop_len, self.loop)
                if not self.loop and not self.recording and self.pos >= self.loop_len:
                    self.playing, self.pos = False, 0
            if self.monitor:
                out += x

        np.clip(out, -1.0, 1.0, out=out)
        outdata[:] = out[:, None]

