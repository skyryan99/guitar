# guitar / TermLoop

Windows terminal guitar recorder + looper + layering tool (personal use).

    py -m venv .venv && .venv\Scripts\activate
    pip install -r requirements.txt
    python -m termloop            # --list, --input N, --output N, --exclusive

Press **C** once to calibrate round-trip latency (speakers + mic, quiet room).
Keys are listed at the bottom of the screen. Tests: `pip install pytest && pytest`.
