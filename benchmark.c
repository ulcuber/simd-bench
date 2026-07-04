#include <cblas.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <cpuid.h>

long get_param(const char * path, const int required)
{
    char buf[1024];
    FILE * file;
    size_t nread;

    file = fopen(path, "r");
    if (file == NULL)
    {
        if (required)
        {
            printf("No file at: %s\n", path);
            exit(EXIT_FAILURE);
        }
        return -1;
    }

    nread = fread(buf, 1, sizeof buf, file);
    fclose(file);

    if (nread) {
        /* fwrite(buf, 1, nread, stdout); */
        return strtol(buf, (char **)NULL, 10);
    }

    if (required) {
        printf("No value in: %s\n", path);
    }

    return -1;
}

double get_time_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

void init_matrix_random(float *matrix, int size) {
    srand(time(NULL)); // Seed
    for (int i = 0; i < size * size; i++) {
        matrix[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f; // -1 to 1
    }
}

float force_computation(const float *matrix, int size) {
    float sum = 0.0f;
    #pragma omp simd reduction(+ : sum)
    for (int i = 0; i < size * size; i++) {
        sum += matrix[i];
    }
    return sum;
}

int get_amd_avx2_multiplier() {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int eax, ebx, ecx, edx;
    char vendor[13] = {0};

    // Get vendor string
    __cpuid(0, eax, ebx, ecx, edx);
    memcpy(vendor, &ebx, 4);
    memcpy(vendor+4, &edx, 4);
    memcpy(vendor+8, &ecx, 4);

    if (strcmp(vendor, "AuthenticAMD") == 0) {
        // AMD with AVX2 has 2x FMA units
        return 2;  // Multiplier for AMD's dual AVX2
    }
#endif
    return 1;  // Default for Intel
}

int main(int argc, const char *argv[]) {
    int size = (argc > 1) ? atoi(argv[1]) : 4096;
    int iterations = (argc > 2) ? atoi(argv[2]) : 10;

    printf("🚀 Pure C OpenBLAS Benchmark\n");
    printf("=============================\n");
    printf("Matrix size: %d x %d\n", size, size);
    printf("Iterations: %d\n\n", iterations);

    float *a, *b, *c;
    posix_memalign((void **)&a, 64, size * size * sizeof(float));
    posix_memalign((void **)&b, 64, size * size * sizeof(float));
    posix_memalign((void **)&c, 64, size * size * sizeof(float));

    if (!a || !b || !c) {
        fprintf(stderr, "Memory allocation failed!\n");
        return 1;
    }

    printf("Initializing matrices...\n");
    init_matrix_random(a, size);
    init_matrix_random(b, size);
    memset(c, 0, size * size * sizeof(float));

    printf("Warming up...\n");
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, size, size, size, 1.0f,
                a, size, b, size, 0.0f, c, size);

    printf("Benchmarking...\n");
    double total_time_ns = 0.0;
    double times[iterations];

    for (int i = 0; i < iterations; i++) {
        double start = get_time_ns();

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, size, size, size,
                    1.0f, a, size, b, size, 0.0f, c, size);

        // Force computation (like Python's .sum())
        float sum = force_computation(c, size);
        (void)sum; // Suppress unused warning

        double end = get_time_ns();
        double elapsed_ns = end - start;

        times[i] = elapsed_ns;
        total_time_ns += elapsed_ns;

        // printf("  Run %2d: %.2f ms\n", i + 1, elapsed_ns / 1e6);
    }

    double avg_time_ns = total_time_ns / iterations;
    double avg_time_ms = avg_time_ns / 1e6;

    double operations = 2.0 * size * size * size;
    double gflops = (operations / avg_time_ns);

    double sum_sq_diff = 0.0;
    for (int i = 0; i < iterations; i++) {
        double diff = times[i] - avg_time_ns;
        sum_sq_diff += diff * diff;
    }
    double std_dev = sqrt(sum_sq_diff / iterations) / 1e6;

    printf("\n📊 Results:\n");
    printf("  Average time: %.2f ± %.2f ms\n", avg_time_ms, std_dev);
    printf("  Performance: %.2f GFLOPS\n", gflops);
    printf("  Operations: %.2e\n", operations);

    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    if (cores < 1) cores = 1;

    long max_freq = get_param("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", 1);
    long cur_freq = get_param("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", 1);
    long freq = cur_freq > max_freq ? cur_freq : max_freq;

    const char* instruction_set = "Standard scalar / No extensions";
    int sim_width_sp = 1;  // Single Precision Operations per instruction
    int sim_width_dp = 1;  // Double Precision Operations per instruction
    int fma_multiplier = 1;
    int amd_avx2_boost = 1;

#if defined(__x86_64__) || defined(_M_X64)
    if (__builtin_cpu_supports("avx512f")) {
        instruction_set = "AVX-512 (Vector width: 512-bit)";
        sim_width_sp = 16;
        sim_width_dp = 8;
        fma_multiplier = 2; // AVX-512 naturally implements FMA
    } else if (__builtin_cpu_supports("avx2")) {
        instruction_set = "AVX2 (Vector width: 256-bit)";
        sim_width_sp = 8;
        sim_width_dp = 4;
        fma_multiplier = 2; // AVX2 introduces mandatory fused multiply-add
        amd_avx2_boost = get_amd_avx2_multiplier();
    } else if (__builtin_cpu_supports("avx")) {
        instruction_set = "AVX (Vector width: 256-bit)";
        sim_width_sp = 8;
        sim_width_dp = 4;
        fma_multiplier = 1;
    } else if (__builtin_cpu_supports("sse2")) {
        instruction_set = "SSE2 (Vector width: 128-bit)";
        sim_width_sp = 4;
        sim_width_dp = 2;
        fma_multiplier = 1;
    }
#elif defined(__aarch64__)
    instruction_set = "ARM NEON (Vector width: 128-bit)";
    sim_width_sp = 4;
    sim_width_dp = 2;
    fma_multiplier = 2; // Native pipelined FMA support
#endif

    double gflops_sp = cores * freq * sim_width_sp * fma_multiplier * amd_avx2_boost / 1e6;
    double gflops_dp = cores * freq * sim_width_dp * fma_multiplier * amd_avx2_boost / 1e6;
    double efficiency = (gflops / gflops_sp) * 100.0;

    printf("Detected Cores:       %ld\n", cores);
    printf("Max Clock Speed:      %.2f MHz\n", max_freq / 1e3);
    printf("Real Clock Speed:     %.2f MHz\n", freq / 1e3);
    printf("Highest SIMD Target:  %s\n", instruction_set);
    printf("FMA Status:           %s\n", (fma_multiplier == 2) ? "Enabled (2x Multiplier)" : "Disabled (1x)");
    printf("AMD AVX2 Boost:       x%d\n", amd_avx2_boost);
    printf("Single Precision (FP32) Peak: %.2f GFLOPS\n", gflops_sp);
    printf("Double Precision (FP64) Peak: %.2f GFLOPS\n", gflops_dp);
    printf("Efficiency: %.1f%% of theoretical peak\n", efficiency);

    free(a);
    free(b);
    free(c);

    return 0;
}
