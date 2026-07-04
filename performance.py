import numpy as np
import time

np.show_config()

size = 4096
print(f"Testing {size}x{size} matrix multiplication...")

# Create matrices
a = np.random.randn(size, size).astype(np.float32)
b = np.random.randn(size, size).astype(np.float32)

# Warmup
_ = a @ b

# Benchmark
times = []
for i in range(10):
    start = time.perf_counter()
    c = a @ b
    c.sum()  # Force computation
    times.append(time.perf_counter() - start)

avg_time = np.mean(times)
gflops = (2 * size**3 / avg_time) / 1e9

print("\nResults:")
print(f"Average time: {avg_time * 1000:.1f}ms")
print(f"Performance: {gflops:.1f} GFLOPs")
