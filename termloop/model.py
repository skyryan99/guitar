"""Pure data model + DSP helpers (no audio device, no terminal)."""
from __future__ import annotations
import dataclasses
from dataclasses import dataclass
import numpy as np

@dataclass
class Track:
    id: int
    name: str
    audio: np.ndarray          # float32 mono; never mutated in place
    offset: int                # timeline position (samples) of audio[in_pt]
    in_pt: int = 0
    out_pt: int = -1
    gain: float = 1.0

    def __post_init__(self):
        if self.out_pt < 0:
            self.out_pt = len(self.audio)

    @property
    def length(self) -> int:
        return self.out_pt - self.in_pt

    @property
    def end(self) -> int:
        return self.offset + self.length

    def move(self, n: int):
        self.offset += n

    def trim_head(self, n: int):
        """Move the head edge by n samples (audio stays fixed in time)."""
        new_in = int(np.clip(self.in_pt + n, 0, self.out_pt - 1))
        self.offset += new_in - self.in_pt
        self.in_pt = new_in

    def trim_tail(self, n: int):
        self.out_pt = int(np.clip(self.out_pt + n, self.in_pt + 1, len(self.audio)))


def copy_tracks(tracks):
    return [dataclasses.replace(t) for t in tracks]  # audio arrays shared (immutable by convention)


def snapshot(tracks):
    """-> list of (audio_view, start>=0, gain) for the audio callback."""
    snap = []
    for t in tracks:
        a, s = t.audio[t.in_pt:t.out_pt], t.offset
        if s < 0:
            a, s = a[-s:], 0
        if len(a):
            snap.append((a, s, t.gain))
    return snap


def render_block(out, snap, pos, loop_len, loop):
    """Add `len(out)` samples of the timeline starting at `pos` into `out`. Returns new pos."""
    n, done, p = len(out), 0, pos
    while done < n:
        if loop and loop_len > 0:
            p %= loop_len
            seg = min(n - done, loop_len - p)
        else:
            seg = n - done
        for a, s, g in snap:
            a0, a1 = max(p, s), min(p + seg, s + len(a))
            if a1 > a0:
                out[done + a0 - p: done + a1 - p] += a[a0 - s: a1 - s] * g
        done += seg
        p += seg
    if loop and loop_len > 0:
        p %= loop_len
    return p


def estimate_lag(rec, burst):
    """Cross-correlate; returns (lag_samples, peak/noise-floor ratio)."""
    n = 1 << int(np.ceil(np.log2(len(rec) + len(burst))))
    c = np.fft.irfft(np.fft.rfft(rec, n) * np.conj(np.fft.rfft(burst, n)), n)[:len(rec)]
    c = np.abs(c)
    k = int(np.argmax(c))
    return k, float(c[k] / (np.median(c) + 1e-12))

