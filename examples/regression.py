"""Compare a full gradient to a restored 3+2 microbatch window."""
import json
from trainsteps import Accumulator, learning_rate


def batch_mean(p, xs):
    residuals = [p[0] * x + p[1] - (2 * x + 3) for x in xs]
    return [sum(r * x for r, x in zip(residuals, xs)) / len(xs),
            sum(residuals) / len(xs)]


def train(chunks, resume):
    p = [0.0, 0.0]
    window = Accumulator(2)
    for step in range(100):
        for i, xs in enumerate(chunks):
            window.add(batch_mean(p, xs), len(xs))
            if resume and step == 20 and i == 0:
                saved = json.dumps(dict(params=p, step=step, partial=window.state_dict()))
                record = json.loads(saved)
                p = record["params"]
                step = record["step"]
                window = Accumulator.from_state_dict(record["partial"])
        rate = learning_rate(step, 0.3, warmup=5, decay=95, floor=0.1, mode="cosine")
        p = [x - rate * g for x, g in zip(p, window.mean())]
        window.clear()
    return p


xs = [-2, -1, 0, 1, 2]
full = train([xs], False)
split = train([xs[:3], xs[3:]], False)
restored = train([xs[:3], xs[3:]], True)
assert split == restored
assert max(abs(x - y) for x, y in zip(split, full)) < 1e-12
assert max(abs(split[0] - 2), abs(split[1] - 3)) < 1e-8
print("PASS full vs 3+2, mid-window restart, fitted coefficients", restored)
