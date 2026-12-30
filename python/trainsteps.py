"""TrainSteps 0.1.0. Learning rates and compensated microbatch sums."""
from math import isfinite, pi, sin

MAX_COUNT = 2**53 - 1
MAX_SIZE = 1_048_576
__version__ = "0.1.0"


def _number(x):
    if type(x) not in (float, int):
        raise TypeError("expected a real number")
    x = float(x)
    if not isfinite(x):
        raise ValueError("nonfinite number")
    return x


def _count(x, lo=0, hi=MAX_COUNT):
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError("invalid count")
    return x


def _vector(x, n):
    if type(x) not in (list, tuple) or len(x) != n:
        raise ValueError("expected a list or tuple of the declared length")
    return [_number(a) for a in x]


def learning_rate(step, peak, warmup=0, decay=0, floor=0.0, mode="linear"):
    """Return the rate for the update after 'step' completed updates."""
    update = _count(step, 0, MAX_COUNT - 1) + 1
    top = max(1, _count(warmup))
    _count(decay, 0, MAX_COUNT - top)
    peak, floor = _number(peak), _number(floor)
    if not 0 <= floor <= peak or peak == 0:
        raise ValueError("invalid rates")
    if type(mode) is not str or mode not in ("linear", "cosine"):
        raise ValueError("unknown decay mode")
    if update < top:
        result = peak * (update / top)
        if result == 0:
            raise OverflowError("warmup underflow")
        return result
    if not decay or update == top:
        return peak
    if update >= top + decay:
        return floor
    fraction = (top + decay - update) / decay
    if mode == "cosine":
        s = sin((pi / 2) * fraction)
        fraction = s * s
    result = floor + (peak - floor) * fraction
    if not isfinite(result) or result == 0:
        raise OverflowError("decay range")
    return min(result, peak)


class Accumulator:
    """Accumulate weighted microbatch means until the caller clears the window."""

    def __init__(self, n):
        self._n = _count(n, 1, MAX_SIZE)
        self.clear()

    def clear(self):
        """Discard the current window after a successful optimizer update."""
        self._state = 0, [0.0] * self._n, [0.0] * self._n

    @property
    def weight(self):
        return self._state[0]

    def add(self, mean_gradient, weight=1):
        """Add a gradient averaged over 'weight' examples."""
        count, totals, errors = self._state
        _count(weight, 1)
        if weight > MAX_COUNT - count:
            raise OverflowError("sample limit")
        new = _vector(mean_gradient, self._n)
        corr = errors.copy()
        for i, x in enumerate(new):
            a, b = totals[i], x * weight
            z = a + b
            corr[i] += (a - z) + b if abs(a) >= abs(b) else (b - z) + a
            if not isfinite(z + corr[i]):
                raise OverflowError("gradient sum overflow")
            new[i] = z
        self._state = count + weight, new, corr

    def mean(self):
        """Return a detached weighted mean, keeping the window open."""
        count, totals, errors = self._state
        if not count:
            raise ValueError("empty window")
        return [(x + e) / count for x, e in zip(totals, errors)]

    def state_dict(self):
        count, totals, errors = self._state
        return dict(version=1, n=self._n, weight=count,
                    total=totals.copy(), correction=errors.copy())

    @classmethod
    def from_state_dict(cls, state):
        keys = {"version", "n", "weight", "total", "correction"}
        if type(state) is not dict or len(state) != len(keys) or state.keys() != keys:
            raise ValueError("invalid snapshot")
        _count(state["version"], 1, 1)
        n = _count(state["n"], 1, MAX_SIZE)
        count = _count(state["weight"])
        totals = _vector(state["total"], n)
        errors = _vector(state["correction"], n)
        for a, b in zip(totals, errors):
            if not isfinite(a + b) or (not count and (a or b)):
                raise ValueError("invalid snapshot sum")
        acc = cls(n)
        acc._state = count, totals, errors
        return acc
