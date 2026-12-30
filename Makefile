CC ?= cc
CXX ?= c++
PYTHON ?= python3
CFLAGS ?= -O2
CXXFLAGS ?= -O2
WARN = -Wall -Wextra -Wpedantic -Wconversion -Werror -ffp-contract=off -UNDEBUG
SAN = -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie
C = $(CC) $(CPPFLAGS) -std=c11 $(WARN) -Ic
CPP = $(CXX) $(CPPFLAGS) -std=c++17 $(WARN) -Icpp -x c++
RUN = PYTHONPATH=python $(PYTHON) -B

.PHONY: all test normal sanitize bench clean
all: build/check-c build/check-cpp build/ex-c build/ex-cpp
test: normal sanitize

build:
	mkdir -p build
build/check-c: tests/check.c c/trainsteps.h | build
	$(C) $(CFLAGS) $< $(LDFLAGS) -lm -o $@
build/check-cpp: tests/check.c cpp/trainsteps.hpp | build
	$(CPP) $(CXXFLAGS) $< $(LDFLAGS) -o $@
build/san-c: tests/check.c c/trainsteps.h | build
	$(C) $(SAN) $< $(LDFLAGS) -lm -o $@
build/san-cpp: tests/check.c cpp/trainsteps.hpp | build
	$(CPP) $(SAN) $< $(LDFLAGS) -o $@
build/ex-c: examples/window.c c/trainsteps.h | build
	$(C) $(CFLAGS) $< $(LDFLAGS) -lm -o $@
build/ex-cpp: examples/window.cpp cpp/trainsteps.hpp | build
	$(CPP) $(CXXFLAGS) $< $(LDFLAGS) -o $@

normal: all
	build/ex-c
	build/ex-cpp
	$(RUN) examples/window.py
	$(RUN) examples/regression.py
	$(RUN) tests/check.py

sanitize: build/san-c build/san-cpp
	ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $(RUN) tests/check.py --sanitize

bench: all
	$(RUN) tests/check.py --bench

clean:
	$(RM) build/check-c build/check-cpp build/ex-c build/ex-cpp build/san-c build/san-cpp
