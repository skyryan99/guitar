# guitar / TermLoop

Windows terminal guitar recorder + looper + layering tool (personal use).

    py -m venv .venv && .venv\Scripts\activate
    pip install -r requirements.txt
    python -m termloop            # --list, --input N, --output N, --exclusive

Press **C** once to calibrate round-trip latency (speakers + mic, quiet room).
Keys are listed at the bottom of the screen. Tests: `pip install pytest && pytest`.

## Concepts
- **Track 1 dictates the timeline.** Its trimmed length is one *frame*; its repeat count (`R`, e.g. 4)
  is the number of frames. Other tracks are clipped to that total length.
- **Playhead**: `←/→` move it (`Tab` changes the step), `P` plays/pauses from it, `0` rewinds,
  `Space` records starting at the playhead. New takes snap to whole frames so repeats stay in phase.
- **Edit (`E`)**: plays the edited track solo and shows its waveform. Move the playhead, then
  `[` = start here, `]` = end here, `, .` shift the track in time. Trims are non-destructive.
- **Repeat (`R`)**: play a track N times back to back. **Frames (`F`)**: e.g. `2,4`, `1-3`, `all`.
- **Recording over a timeline** is window-based: audio is written into a buffer aligned to the timeline
  (latency-compensated). With Loop on, each lap overwrites the last; stop any time and whatever fell inside
  the window is kept. With Loop off, recording ends automatically at the end of the timeline.
