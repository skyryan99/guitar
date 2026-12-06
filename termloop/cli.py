"""Terminal + device plumbing and entry point."""
from __future__ import annotations
import argparse, json, os, sys, time
from . import config
from .app import App
from .engine import Engine
APP_NAME, TAGLINE, CONFIG_PATH = config.APP_NAME, config.TAGLINE, config.CONFIG_PATH

def enable_vt():
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h, mode = k32.GetStdHandle(-11), ctypes.c_uint32()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            k32.SetConsoleMode(h, mode.value | 0x0004)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def read_key():
    import msvcrt
    if not msvcrt.kbhit():
        return None
    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0"):
        return {"H": "UP", "P": "DOWN", "K": "LEFT", "M": "RIGHT", "S": "DEL",
                "G": "HOME", "O": "END", "I": "PGUP", "Q": "PGDN"}.get(msvcrt.getwch(), "?")
    return ch


def open_stream(sd, args, engine_factory):
    hostapis = sd.query_hostapis()
    wasapi = next((h for h in hostapis if "WASAPI" in h["name"]), None)
    if wasapi is None:
        print("WARNING: WASAPI host API not found; using default devices.")
    di = args.input if args.input is not None else (wasapi["default_input_device"] if wasapi else sd.default.device[0])
    do = args.output if args.output is not None else (wasapi["default_output_device"] if wasapi else sd.default.device[1])
    din, dout = sd.query_devices(di), sd.query_devices(do)
    sr = args.rate or int(dout["default_samplerate"])
    extra = None
    if wasapi:
        try:
            ws = sd.WasapiSettings(exclusive=args.exclusive, auto_convert=not args.exclusive)
        except TypeError:
            ws = sd.WasapiSettings(exclusive=args.exclusive)
        extra = (ws, ws)
    engine = engine_factory(sr)
    out_ch = 2 if dout["max_output_channels"] >= 2 else 1
    last = None
    for in_ch in (1, min(2, din["max_input_channels"])):
        try:
            stream = sd.Stream(samplerate=sr, blocksize=args.block, device=(di, do), dtype="float32",
                               channels=(in_ch, out_ch), latency="low", extra_settings=extra,
                               callback=engine.callback)
            li, lo = stream.latency
            info = f"in: {din['name']} | out: {dout['name']} | {'exclusive' if args.exclusive else 'shared'}"
            return stream, engine, (li + lo) * 1000.0, info
        except sd.PortAudioError as ex:
            last = ex
    raise SystemExit(f"Could not open audio stream: {last}\n"
                     f"Try --list to pick devices, or drop --exclusive.")


def main():
    ap = argparse.ArgumentParser(description=f"{APP_NAME} - {TAGLINE}")
    ap.add_argument("--list", action="store_true", help="list audio devices and exit")
    ap.add_argument("--input", type=int, help="input device index")
    ap.add_argument("--output", type=int, help="output device index")
    ap.add_argument("--rate", type=int, help="sample rate (default: output device default)")
    ap.add_argument("--block", type=int, default=0, help="block size (0 = let WASAPI choose)")
    ap.add_argument("--exclusive", action="store_true", help="WASAPI exclusive mode (lowest latency, may fail on built-in mic)")
    args = ap.parse_args()

    import sounddevice as sd
    if args.list:
        apis = sd.query_hostapis()
        for i, d in enumerate(sd.query_devices()):
            print(f"{i:3d} [{apis[d['hostapi']]['name']}] {d['name']}  in:{d['max_input_channels']} out:{d['max_output_channels']}")
        return

    stream, engine, est_ms, info = open_stream(sd, args, Engine)
    cfg = {"calibrated_ms": None, "trim_ms": 0.0}
    try:
        cfg.update(json.loads(CONFIG_PATH.read_text()))
    except (OSError, ValueError):
        pass
    app = App(engine, cfg, est_ms)
    app.msg = f"{info}. Press C once to calibrate latency."

    enable_vt()
    sys.stdout.write("\x1b[2J\x1b[?25l")
    try:
        with stream:
            while not app.quit:
                while (k := read_key()) is not None:
                    app.handle(k)
                app.tick()
                sys.stdout.write(app.draw())
                sys.stdout.flush()
                time.sleep(0.03)
    finally:
        sys.stdout.write("\x1b[?25h\x1b[0m\n")


if __name__ == "__main__":
    main()
