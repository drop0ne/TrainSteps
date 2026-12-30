from trainsteps import Accumulator, learning_rate

window = Accumulator(2)
window.add([1, 4], weight=3)
window.add([5, -4], weight=1)
g = window.mean()
rate = learning_rate(0, 0.1, warmup=2, decay=4, floor=0.01)
assert g == [2, 2] and rate == 0.05
print("Python", *g, rate)
