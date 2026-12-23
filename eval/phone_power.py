"""Whole-phone power from an Xcode Power Profiler recording of an unplugged iPhone.

    xcrun xctrace record --instrument "Power Profiler" --device <UDID> --all-processes --time-limit 2400s --output run.trace
    eval/phone_power.py run.trace name=start,end ...      (wall clock, seconds since 1970; "idle..." windows give the baseline)

SystemPowerLevel is the battery drain in %/h, about one reading a second. Watts = %/h x WH / 100 with the battery's capacity
(env WH, default 19 for the iPhone 17 Pro Max, approximate). Net = window minus the mean of the idle windows.
"""
import os, re, subprocess, sys, datetime as dt
WH = float(os.environ.get("WH", 19))


def export(trace, *a): return subprocess.run(["xcrun", "xctrace", "export", "--input", trace, *a], capture_output=True, text=True, check=True).stdout


def load(trace):
    t0 = dt.datetime.fromisoformat(re.search(r"<start-date>([^<]+)</start-date>", export(trace, "--toc")).group(1).replace("Z", "+00:00")).timestamp()
    x = export(trace, "--xpath", '/trace-toc/run[@number="1"]/data/table[@schema="SystemPowerLevel"]'); seen, S = {}, []
    for r in re.findall(r"<row>(.*?)</row>", x, re.S):
        st = int(re.search(r"<start-time[^>]*>(\d+)", r).group(1)) / 1e9; d = re.search(r"<duration[^>]*>(\d+)", r)
        m = re.search(r'<percent-per-hour id="(\d+)"[^>]*>([\d.]+)', r)
        if m: v = seen[m.group(1)] = float(m.group(2))
        else: v = seen[re.search(r'<percent-per-hour ref="(\d+)"', r).group(1)]
        S.append((t0 + st, int(d.group(1)) / 1e9 if d else 1, v))
    return S


def mean(S, a, b):
    n = d = 0
    for st, du, v in S:
        o = min(st + du, b) - max(st, a)
        if o > 0: n += v * o; d += o
    return n / d if d else float("nan")


if __name__ == "__main__":
    S = load(sys.argv[1]); W = [(k, *map(float, v.split(","))) for k, v in (a.split("=") for a in sys.argv[2:])]
    print(len(S), "readings"); P = {k: mean(S, a, b) for k, a, b in W}; idle = [v for k, v in P.items() if k.startswith("idle")]; base = sum(idle) / len(idle) if idle else 0
    for k, a, b in W:
        w = P[k] * WH / 100
        print(f"{k:14s} {b - a:5.0f} s  {P[k]:6.1f} %/h  {w:5.2f} W" + ("" if k.startswith("idle") else f"  net {w - base * WH / 100:5.2f} W"))
