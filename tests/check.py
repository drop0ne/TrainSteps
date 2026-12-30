"""Cross-language state interchange, schedule boundaries and local benchmark."""
import json
import math
import random
import statistics
import subprocess
import sys
import time

from trainsteps import Accumulator, MAX_COUNT, MAX_SIZE, learning_rate

PREFIX = "san" if sys.argv[1:] == ["--sanitize"] else "check"
NATIVE = [f"build/{PREFIX}-{lang}" for lang in ("c", "cpp")]


def rejects(fn, *args):
    try:
        fn(*args)
    except (ValueError, TypeError, OverflowError):
        return
    raise AssertionError("expected rejection")


def failures():
    for n in (False, 0, 1.0, -1, MAX_SIZE + 1):
        rejects(Accumulator, n)
    for args in ((0, 0), (1, -1), (0, math.inf), (-1, 1), (MAX_COUNT, 1),
                 (1, 1, MAX_COUNT, 1), (0, 1, 1, -1), (True, 1), (1, 1, 0, 2, 2),
                 (0, 1, 1, 2, math.nan), (1, 1, 0, 1, 0, "other"), (0, 5e-324, 3)):
        rejects(learning_rate, *args)
    a = Accumulator(2)
    rejects(a.mean)
    empty = a.state_dict()
    rejects(Accumulator.from_state_dict, {**empty, "correction": [1, 0]})
    a.add((2, 3), 4)
    saved = a.state_dict()
    for data in ([1], [0, 1, 2], [1, True], [1, "2"], [3, math.nan],
                 [1, math.inf], [0, 10**500], [1, 1e308], "00"):
        rejects(a.add, data, 2)
    for w in (0, -1, MAX_COUNT, 1.5, True):
        rejects(a.add, [0, 0], w)
    assert a.state_dict() == saved and a.mean() == [2, 3]
    for change in ({"n": 1}, {"version": 2}, {"weight": -1}, {"weight": True},
                   {"extra": 1}, {"correction": [0]}, {"total": [math.inf, 1]},
                   {"weight": MAX_COUNT + 1}, {"total": [1e308, 0], "correction": [1e308, 1]}):
        rejects(Accumulator.from_state_dict, {**saved, **change})
    clone = Accumulator.from_state_dict(saved)
    saved["total"][0] = 1
    assert a.state_dict() == clone.state_dict() != saved
    a.clear()
    assert a.state_dict() == empty
    a.add([1, -1], MAX_COUNT)
    rejects(a.add, [0, 0])
    assert a.mean() == [1, -1]
    a.clear()
    a.add([0, 1e308])
    rejects(a.add, [1, 1e308])
    assert a.mean() == [0, 1e308]


def invoke(path, lines):
    text = subprocess.check_output([path], input="\n".join(lines) + "\n", text=True)
    rows = text.splitlines()
    assert len(rows) == len(lines)
    return [list(map(float, row.split())) for row in rows]


def schedules():
    lines, rates, targets = [], [], []
    for warmup, decay in ((0, 0), (4, 0), (1, 1), (0, 5), (4, 5), (17, 39),
                          (MAX_COUNT, 0), (0, MAX_COUNT - 1)):
        top = max(warmup, 1)
        steps = set(range(63)) | {top - 1, MAX_COUNT - 1, top + decay - 1}
        for mode in ("linear", "cosine"):
            for step in sorted(steps):
                peak, floor = 0.8, 0.1
                k = step + 1
                if k <= top:
                    target = peak * (k / top)
                elif not decay:
                    target = peak
                elif k >= top + decay:
                    target = floor
                else:
                    elapsed = (k - top) / decay
                    if mode == "cosine":
                        elapsed = (1 - math.cos(math.pi * elapsed)) / 2
                    target = peak * (1 - elapsed) + floor * elapsed
                targets.append(target)
                rates.append(learning_rate(step, peak, warmup, decay, floor, mode))
                lines.append(f"R {step} {peak} {warmup} {decay} {floor} {int(mode == 'cosine')}")
    assert [learning_rate(k, 1, 2, 2) for k in range(5)] == [0.5, 1, 0.5, 0, 0]
    for series in [rates] + [[row[0] for row in invoke(path, lines)] for path in NATIVE]:
        for rate, target in zip(series, targets):
            assert math.isclose(rate, target, rel_tol=2e-14, abs_tol=1e-30), (rate, target)
    return len(lines)


def encode(state, g, weight):
    nums = [state["n"], state["weight"], weight] + state["total"] + state["correction"] + g
    return "A " + " ".join(map(str, nums))


def decode(row):
    n = (len(row) - 1) // 3
    assert len(row) == 3 * n + 1 and row[0].is_integer()
    snap = dict(version=1, n=n, weight=int(row[0]), total=row[1:n+1],
                correction=row[1+n:1+2*n])
    return snap, row[1+2*n:]


def accumulation():
    rng = random.Random(377)
    windows = [
        [(3, [1, 4]), (1, [5, -4])],
        [(1, [1e16]), (1, [1]), (1, [-1e16])],
        [(MAX_COUNT, [1, -1])],
    ]
    for n in (1, 7, 64):
        windows.append([(rng.randrange(1, 34), [rng.uniform(-5, 5) for _ in range(n)])
                        for _ in range(57)])
    lines, expected = [], []
    for window in windows:
        n = len(window[0][1])
        a, history = Accumulator(n), []
        for weight, g in window:
            lines.append(encode(a.state_dict(), g, weight))
            a.add(g, weight)
            history.append((weight, g))
            total = sum(w for w, _ in history)
            reference = [math.fsum(w * x[i] for w, x in history) / total for i in range(n)]
            restarted = Accumulator.from_state_dict(json.loads(json.dumps(a.state_dict())))
            assert restarted.weight == total
            assert restarted.mean() == a.mean()
            for got, target in zip(a.mean(), reference):
                assert math.isclose(got, target, rel_tol=2e-14, abs_tol=1e-15)
            expected.append((a.state_dict(), a.mean()))
            a = restarted
    for path in NATIVE:
        for row, target in zip(invoke(path, lines), expected):
            assert decode(row) == target
    # Resume a C sum in C++, then continue in Python. Losing the correction
    # during either handoff would erase the small term entirely.
    snap = Accumulator(1).state_dict()
    for path, x in zip(NATIVE, [1e16, 1.0]):
        snap, _ = decode(invoke(path, [encode(snap, [x], 1)])[0])
    a = Accumulator.from_state_dict(snap)
    a.add([-1e16])
    assert a.mean() == [1 / 3]
    return len(lines)


def benchmark():
    checksums = []
    for name in NATIVE + ["python"]:
        times = []
        for _ in range(3):
            start = time.perf_counter()
            if name == "python":
                g, a, checksum = [0.] * 256, Accumulator(256), 0.
                for k in range(4096):
                    g[0] = float(k % 13)
                    a.add(g, k % 7 + 1)
                    if k % 8 == 7:
                        rate = learning_rate(k // 8, 1, 32, 480, 0.1, "cosine")
                        checksum += rate * a.mean()[0]
                        a.clear()
            else:
                checksum = float(subprocess.check_output([name, "--bench"]))
            times.append(time.perf_counter() - start)
            checksums.append(checksum)
        print(f"{name} {4096 / statistics.median(times):,.0f} microbatches/s, "
              "median of 3, 4096 x 256, window of 8")
    assert all(math.isclose(x, checksums[0], rel_tol=2e-14) for x in checksums)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("tests need Python assertions")
    if sys.argv[1:] == ["--bench"]:
        benchmark()
    else:
        failures()
        print(f"PASS {schedules()} rates, {accumulation()} weighted updates per language, "
              "C to C++ to Python restart, rollback and boundary checks")
