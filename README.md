# TrainSteps 0.1.0

**Copyright © 2026 Jacob Dougherty. All rights reserved.**

This code is public for researchers and testers. For licensing and permissions,
contact [drop0ne@outlook.com](mailto:drop0ne@outlook.com). I’m open to fair,
good-faith proposals. [Read the full notice](LICENSE).

Compute a learning rate for each optimizer update and accumulate a dense
gradient from unequal microbatches. Pick one self-contained implementation.

- C11 uses `c/trainsteps.h` and the standard math library. Link with `-lm`
  where required.
- C++17 uses `cpp/trainsteps.hpp` in namespace `trainsteps`.
- Python 3.9+ uses `python/trainsteps.py`.

Each implementation works offline with its language's standard library.

## A window with a short final microbatch

Three observations produce the mean gradient (1, 4). The last observation
produces (5, −4). Weighting the two means by sample count gives (2, 2),
which equals the full gradient averaged over all four observations.

~~~python
from trainsteps import Accumulator, learning_rate

window = Accumulator(2)
window.add([1, 4], weight=3)
window.add([5, -4], weight=1)
assert window.weight == 4 and window.mean() == [2, 2]

p = [1.0, -1.0]
rate = learning_rate(0, peak=0.1, warmup=2, decay=4, floor=0.01)
p = [x - rate * g for x, g in zip(p, window.mean())]
window.clear()
~~~

Use the same parameter values throughout a window. Pass **mean** gradients
and the number of observations behind each mean. Apply clipping or other
whole-gradient transformations after reading the weighted mean. Advance the
update counter and clear the window only after the optimizer succeeds.
Reading the mean repeatedly leaves the window intact.

The `examples/window` sources demonstrate this calculation in each language.
The Python example `examples/regression.py` fits a line using a full batch,
a 3+2 split and a JSON round trip halfway through a window.

## Interfaces

| Operation | C | C++ | Python |
| --- | --- | --- | --- |
| Start | `ts_acc *a = NULL; ts_create(&a,n)` | `Accumulator a(n);` | `a = Accumulator(n)` |
| Add a mean | `ts_add(a,n,g,w)` | `a.add(g,w)` | `a.add(g,w)` |
| Read mean | `ts_mean(a,n,out)` | `a.mean()` | `a.mean()` |
| Read weight | part of `ts_export` | `a.weight()` | `a.weight` |
| Save a copy | `ts_export(a,n,&w,total,corr)` | `State s = a.state();` | `s = a.state_dict()` |
| Restore a copy | `ts_restore(&a,n,w,total,corr)` | `Accumulator b(s);` | `b = Accumulator.from_state_dict(s)` |
| Reset | `ts_clear(a)` | `a.clear()` | `a.clear()` |
| Release | `ts_destroy(a)` | automatic | automatic |
| Rate | `ts_rate(step,peak,warmup,decay,floor,mode,&out)` | `learning_rate(step,peak,warmup,decay,floor,mode)` | same as C++ |

- C requires valid pointers and disjoint output arrays of n doubles. Start
  create and restore with a null destination handle. Keep its contents private
  and destroy each allocation exactly once. Counts use `uint64_t`, lengths
  use `size_t`. Check every status. `TS_OK` indicates success. Errors are
  `TS_INVALID` for bad input or an empty mean, `TS_LIMIT` for exceeded bounds,
  `TS_RANGE` for arithmetic range errors and `TS_NOMEM` on allocation failure.
  The caller is responsible for buffer sizes and pointer lifetime.
- C++ uses `std::vector<double>` and throws `std::invalid_argument`,
  `std::length_error`, `std::out_of_range`, `std::range_error` or
  `std::overflow_error`. Allocation failure propagates as `std::bad_alloc`.
- Python accepts plain lists and tuples with finite built-in ints or floats.
  Use plain integers for counts. Booleans are excluded. Errors raise
  ValueError, TypeError, OverflowError or MemoryError.

C++ and Python default to weight 1 and return a new vector or list from mean.
A failed addition leaves the existing window usable and unchanged. C preserves
output buffers on reported errors. Avoid concurrent access during updates.

## Schedule contract

`step` counts **completed optimizer updates** from zero. Define
`u = step + 1` and `top = max(1, warmup)`. Warmup and decay count updates.
Both default to zero in C++ and Python. The peak must be finite and positive.
The finite floor defaults to zero and lies between zero and peak. It controls
the end of decay, so an early warmup rate may fall below it.

| Condition in evaluation order | Rate |
| --- | --- |
| u less than top | peak × u / top |
| u equals top or decay is zero | peak |
| u at least top + decay | floor |
| Remaining steps, linear mode | floor + (peak − floor) × f |
| Remaining steps, cosine mode | floor + (peak − floor) × sin²(πf / 2) |

Here f = (top + decay − u) / decay. Linear is the default. Mode names are
`TS_LINEAR` and `TS_COSINE`, `Mode::linear` and `Mode::cosine`, or Python
strings `"linear"` and `"cosine"`. For peak 1, warmup 2, linear decay 2 and
floor 0, the first five rates are 0.5, 1, 0.5, 0 and 0. Choose a positive
floor if the optimizer requires strictly positive rates. The rate function
is stateless. Save its inputs and completed update count at restart.

## Accumulation and restart contract

A window starts with zero weight, a running sum and a compensation term per
coordinate. Every add multiplies the mean by its integer weight, uses Neumaier
compensation for the addition and stages all coordinates before commit.
The returned mean is (total + correction) divided by total weight. An empty
window has no mean. Clear resets both vectors and the weight.

A portable snapshot contains version 1, length n, weight, total and correction.
Both arrays follow parameter order. Python dictionaries use those field names.
C and C++ callers supply version metadata externally. C++ infers n from the
array lengths. Preserve both vectors with round-trip binary64 precision, for
example 17 significant decimal digits. Restore checks dimensions, finite
corrected sums, weight and zero vectors for an empty window. It cannot prove
that this history belongs to a particular training run.

To resume mid-window, also retain model parameters, optimizer history,
sampling state and the position of the **next** microbatch. Persist these
together using the application's storage mechanism. The library performs
no file I/O, authentication, model update or batching.

## Numerical and resource limits

- n ranges from 1 to 1,048,576. Each added weight is positive. Total window
  weight, u and top + decay are bounded by 2^53 − 1. Count bounds are checked
  before addition. Bound input parsing and allocation in the caller.
- Use IEEE 754 binary64 with nontrapping arithmetic, round to nearest and
  fast-math disabled. Weighted products and intermediate sums can overflow
  even if a final mean would fit. Those updates fail. Very small components
  may underflow or round away. An intended positive rate rounded to zero
  raises a range error. Cosine results can depend on the system math library.
- Schedules use constant space and time. Vector operations and state copies
  are linear in n. C allocates four n-double arrays once, at most 32 MiB
  plus metadata. C++ and Python stage temporary vectors per addition. Python
  object overhead can dominate. The accumulator handles dense flat vectors
  and integer sample counts. It does not coordinate distributed workers.

## Verification and measurements

Run on Linux with GNU Make, GCC/G++ and Python. Build products stay in
`build/`. The native sanitizer suite disables leak checking.

~~~sh
make -j2 test
make bench
make clean
~~~

`make normal` runs the examples and numerical checks. `make sanitize` repeats
the numerical and failure tests under AddressSanitizer and UndefinedBehaviorSanitizer.
The combined target runs both. Each passed 1,024 schedule queries and 177
weighted updates per language on Linux x86-64 with GCC/G++ 14.2 and Python 3.12.
The suite checks analytic schedules, weighted sums against Python math.fsum,
snapshot equality, invalid input, count limits, overflow and rollback.
The schedule tolerance is 2e−14 relative and 1e−30 absolute. For means,
the tolerances are 2e−14 and 1e−15. These apply to the fixtures only.

The native test drivers consume trusted whitespace-separated records.
An R record gives step, peak, warmup, decay, floor and mode (0 linear,
1 cosine). An A record gives n, old weight, new microbatch weight, then n
totals, n corrections and n mean gradients. It returns the updated weight,
totals, corrections and resulting means. The restart test accumulates 1e16
in C, adds 1 in C++ and then −1e16 in Python. The final mean is 1/3.

A local benchmark at native `-O2` measured median rates of 182,909 C,
175,801 C++ and 2,812 Python microbatches per second over three runs. Each
run adds 4,096 gradients of width 256, reads and clears every eight additions
and evaluates the cosine schedule once per window. Native runs include
process startup. Python runs inside the harness. Host load and allocations
affect these measurements.

## Version history

**0.1.0 · 2026-12-30** — First release with warmup, linear and cosine decay,
weighted compensated gradient accumulation and portable window snapshots.
