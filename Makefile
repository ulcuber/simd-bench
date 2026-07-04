CC = gcc
CFLAGS = -O3 -march=native -mtune=native -flto -fopenmp -fno-semantic-interposition $(shell pkg-config --cflags openblas)
LDFLAGS = -lopenblas -lm -fopenmp $(shell pkg-config --libs openblas)
SOURCES = benchmark.c
TARGET = benchmark

all: $(TARGET)

$(TARGET): $(SOURCES)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

debug: CFLAGS = -O0 -g -Wall -Wextra
debug: $(TARGET)

static: CFLAGS += -static
static: LDFLAGS = -static -lopenblas -lm -lgfortran -lpthread -lquadmath -ldl
static: $(TARGET)

clean:
	rm -f $(TARGET) *.o

test: $(TARGET)
	./$(TARGET) 4096 10

env:
	echo performance | sudo tee /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor || true
	test -f /sys/devices/system/cpu/smt/control && echo off | sudo tee /sys/devices/system/cpu/smt/control || true

py:
	@python performance.py

bench: $(TARGET) env py
	@echo
	@echo "Running native benchmark suite..."
	@echo "=== 1024x1024 ==="
	./$(TARGET) 1024 5
	@echo ""
	@echo "=== 2048x2048 ==="
	./$(TARGET) 2048 5
	@echo ""
	@echo "=== 4096x4096 ==="
	./$(TARGET) 4096 5

cache-misses:
	perf stat -e cycles,instructions,cache-references,cache-misses,LLC-loads,LLC-load-misses ./$(TARGET) 8192 5

.PHONY: all debug static clean test env py bench cache-misses
