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
    repeat: int = 1                    # plays this many times back-to-back
    frames: frozenset | None = None    # frame numbers (1-based) it is audible in; None = all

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


def timeline(tracks):
    """Track 1 dictates the timeline: frame length = its trimmed length, frame count = its repeat."""
    if not tracks:
        return 0, 0, 0
    fl, n = tracks[0].length, max(1, tracks[0].repeat)
    return fl, n, fl * n


def placements(t, total, frame_len):
    """[(src_start, a0, a1)]: where copies of t sound on the timeline after repeat, frame gating, clipping."""
    out, length = [], t.length
    if length <= 0 or total <= 0:
        return out
    if t.frames is None:
        wins = [(0, total)]
    else:
        wins = [((f - 1) * frame_len, f * frame_len) for f in sorted(t.frames)
                if f >= 1 and f * frame_len <= total]
    for r in range(t.repeat):
        s0 = t.offset + r * length
        for w0, w1 in wins:
            a0, a1 = max(s0, w0, 0), min(s0 + length, w1, total)
            if a1 > a0:
                out.append((s0, a0, a1))
    return out


def snapshot(tracks, total, frame_len):
    """-> list of (audio_view, start, gain) for the audio callback."""
    snap = []
    for t in tracks:
        audio = t.audio[t.in_pt:t.out_pt]
        for s0, a0, a1 in placements(t, total, frame_len):
            snap.append((audio[a0 - s0:a1 - s0], a0, t.gain))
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

