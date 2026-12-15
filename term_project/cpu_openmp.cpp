/*
 * Bloom Filter - Serial vs OpenMP Comparison
 * AC 596 - Accelerated Computing Project
 *
 * Compile:
 *   g++ -O2 -fopenmp -o bloom_cpu bloom_cpu.cpp
 *
 * Run:
 *   ./bloom_cpu                            # defaults
 *   ./bloom_cpu <n_insert> <n_query> <bits_per_elem> <num_threads>
 *   ./bloom_cpu 10000000 10000000 10 8
 */

#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <iomanip>
#include <atomic>
#include <omp.h>

// ─── MurmurHash3 ─────────────────────────────────────────────────────────────

uint32_t murmur3_32(const char* key, uint32_t len, uint32_t seed) {
    const uint8_t*  data    = (const uint8_t*)key;
    const int       nblocks = len / 4;
    uint32_t        h1      = seed;
    const uint32_t  c1      = 0xcc9e2d51;
    const uint32_t  c2      = 0x1b873593;

    const uint32_t* blocks = (const uint32_t*)(data + nblocks * 4);
    for (int i = -nblocks; i; i++) {
        uint32_t k1 = blocks[i];
        k1 *= c1; k1 = (k1 << 15) | (k1 >> 17); k1 *= c2;
        h1 ^= k1;
        h1 = (h1 << 13) | (h1 >> 19);
        h1 = h1 * 5 + 0xe6546b64;
    }
    const uint8_t* tail = data + nblocks * 4;
    uint32_t k1 = 0;
    switch (len & 3) {
        case 3: k1 ^= tail[2] << 16;
        case 2: k1 ^= tail[1] << 8;
        case 1: k1 ^= tail[0];
                k1 *= c1; k1 = (k1 << 15) | (k1 >> 17); k1 *= c2;
                h1 ^= k1;
    }
    h1 ^= len;
    h1 ^= h1 >> 16; h1 *= 0x85ebca6b;
    h1 ^= h1 >> 13; h1 *= 0xc2b2ae35;
    h1 ^= h1 >> 16;
    return h1;
}

// ─── Shared helpers ──────────────────────────────────────────────────────────

inline uint64_t hash_pos(const char* key, uint32_t len, int j, uint64_t m) {
    uint32_t h = murmur3_32(key, len, (uint32_t)(j * 0x9e3779b9));
    return (uint64_t)h % m;
}

inline bool get_bit(const std::vector<uint8_t>& bits, uint64_t idx) {
    return (bits[idx / 8] >> (idx % 8)) & 1;
}

inline void set_bit(std::vector<uint8_t>& bits, uint64_t idx) {
    bits[idx / 8] |= (1 << (idx % 8));
}

int optimal_k(uint64_t m, uint64_t n) {
    return std::max(1, (int)std::round((double)m / n * std::log(2.0)));
}

double theoretical_fpr(uint64_t m, int k, uint64_t n) {
    return std::pow(1.0 - std::exp(-(double)k * n / m), k);
}

// ─── Key generator ───────────────────────────────────────────────────────────

std::vector<std::string> generate_keys(uint64_t n, uint64_t seed) {
    std::vector<std::string> keys(n);
    std::mt19937_64 rng(seed);
    for (uint64_t i = 0; i < n; i++)
        keys[i] = "key_" + std::to_string(rng());
    return keys;
}

// ─── Timing helper ───────────────────────────────────────────────────────────

using Clock = std::chrono::high_resolution_clock;
using Ms    = std::chrono::duration<double, std::milli>;

// ─── Serial implementation ───────────────────────────────────────────────────

struct SerialResult {
    double insert_ms;
    double query_ms;
    uint64_t false_positives;
    uint64_t false_negatives;
    std::vector<uint8_t> bits;    // saved for cross-checking
};

SerialResult run_serial(
    const std::vector<std::string>& insert_keys,
    const std::vector<std::string>& query_keys,
    uint64_t m, int k)
{
    SerialResult res;
    std::vector<uint8_t> bits((m + 7) / 8, 0);

    // INSERT
    auto t0 = Clock::now();
    for (const auto& key : insert_keys)
        for (int j = 0; j < k; j++)
            set_bit(bits, hash_pos(key.c_str(), key.size(), j, m));
    auto t1 = Clock::now();
    res.insert_ms = Ms(t1 - t0).count();

    // QUERY non-inserted keys
    uint64_t fp = 0;
    auto t2 = Clock::now();
    for (const auto& key : query_keys) {
        bool present = true;
        for (int j = 0; j < k; j++)
            if (!get_bit(bits, hash_pos(key.c_str(), key.size(), j, m)))
                { present = false; break; }
        if (present) fp++;
    }
    auto t3 = Clock::now();
    res.query_ms       = Ms(t3 - t2).count();
    res.false_positives = fp;

    // CORRECTNESS: query inserted keys — must all return true
    uint64_t fn = 0;
    for (const auto& key : insert_keys) {
        bool present = true;
        for (int j = 0; j < k; j++)
            if (!get_bit(bits, hash_pos(key.c_str(), key.size(), j, m)))
                { present = false; break; }
        if (!present) fn++;
    }
    res.false_negatives = fn;
    res.bits = bits;
    return res;
}

// ─── OpenMP implementation ───────────────────────────────────────────────────

struct OmpResult {
    double insert_ms;
    double query_ms;
    uint64_t false_positives;
    uint64_t false_negatives;
    int threads_used;
};

OmpResult run_openmp(
    const std::vector<std::string>& insert_keys,
    const std::vector<std::string>& query_keys,
    uint64_t m, int k, int n_threads)
{
    OmpResult res;
    omp_set_num_threads(n_threads);

    // Use atomic bytes to avoid data races on bit-set during insert.
    // Each byte covers 8 bits; concurrent writes to different bits
    // in the same byte would race on a plain vector<uint8_t>.
    std::vector<std::atomic<uint8_t>> bits((m + 7) / 8);
    for (auto& b : bits) b.store(0, std::memory_order_relaxed);

    // INSERT — parallel over keys, atomic OR on each byte
    auto t0 = Clock::now();
    #pragma omp parallel for schedule(dynamic, 256)
    for (int64_t i = 0; i < (int64_t)insert_keys.size(); i++) {
        const auto& key = insert_keys[i];
        for (int j = 0; j < k; j++) {
            uint64_t idx  = hash_pos(key.c_str(), key.size(), j, m);
            uint64_t byte = idx / 8;
            uint8_t  mask = 1 << (idx % 8);
            // atomic fetch-or: set bit without race
            uint8_t old = bits[byte].load(std::memory_order_relaxed);
            while (!(old & mask) &&
                   !bits[byte].compare_exchange_weak(
                       old, old | mask,
                       std::memory_order_relaxed,
                       std::memory_order_relaxed));
        }
    }
    auto t1 = Clock::now();
    res.insert_ms   = Ms(t1 - t0).count();
    res.threads_used = omp_get_max_threads();

    // Build a plain byte view for queries (no more writes after insert)
    std::vector<uint8_t> bits_view((m + 7) / 8);
    for (size_t i = 0; i < bits_view.size(); i++)
        bits_view[i] = bits[i].load(std::memory_order_relaxed);

    // QUERY — parallel over keys, reduction on fp count
    uint64_t fp = 0;
    auto t2 = Clock::now();
    #pragma omp parallel for reduction(+:fp) schedule(static)
    for (int64_t i = 0; i < (int64_t)query_keys.size(); i++) {
        const auto& key = query_keys[i];
        bool present = true;
        for (int j = 0; j < k; j++)
            if (!get_bit(bits_view, hash_pos(key.c_str(), key.size(), j, m)))
                { present = false; break; }
        if (present) fp++;
    }
    auto t3 = Clock::now();
    res.query_ms       = Ms(t3 - t2).count();
    res.false_positives = fp;

    // CORRECTNESS
    uint64_t fn = 0;
    #pragma omp parallel for reduction(+:fn) schedule(static)
    for (int64_t i = 0; i < (int64_t)insert_keys.size(); i++) {
        const auto& key = insert_keys[i];
        bool present = true;
        for (int j = 0; j < k; j++)
            if (!get_bit(bits_view, hash_pos(key.c_str(), key.size(), j, m)))
                { present = false; break; }
        if (!present) fn++;
    }
    res.false_negatives = fn;
    return res;
}

// ─── Print helpers ───────────────────────────────────────────────────────────

void print_separator(int width = 72) {
    std::cout << std::string(width, '-') << "\n";
}

void print_header(const std::string& title) {
    std::cout << "\n";
    print_separator();
    std::cout << "  " << title << "\n";
    print_separator();
}

// ─── Main benchmark ──────────────────────────────────────────────────────────

void run_comparison(uint64_t n_insert, uint64_t n_query,
                    double bits_per_elem, int n_threads)
{
    uint64_t m = (uint64_t)(n_insert * bits_per_elem);
    int      k = optimal_k(m, n_insert);

    print_header("Configuration");
    std::cout << "  Insert keys        : " << n_insert << "\n";
    std::cout << "  Query keys         : " << n_query  << "\n";
    std::cout << "  Bit array size (m) : " << m
              << " bits (" << m / 8 / 1024 << " KB)\n";
    std::cout << "  Hash functions (k) : " << k        << "\n";
    std::cout << "  Bits per element   : " << bits_per_elem << "\n";
    std::cout << "  OMP threads        : " << n_threads << "\n";
    std::cout << "  Theoretical FPR    : " << std::fixed << std::setprecision(4)
              << theoretical_fpr(m, k, n_insert) * 100 << "%\n";

    // generate keys once, reuse across both runs
    std::cout << "\n  Generating keys...";
    auto insert_keys = generate_keys(n_insert, 1);
    auto query_keys  = generate_keys(n_query,  2);
    std::cout << " done.\n";

    // ── Run serial ──
    print_header("Serial (single-threaded)");
    auto sr = run_serial(insert_keys, query_keys, m, k);

    std::cout << "  [INSERT]\n";
    std::cout << "    Time       : " << std::fixed << std::setprecision(2)
              << sr.insert_ms << " ms\n";
    std::cout << "    Throughput : " << std::scientific << std::setprecision(3)
              << n_insert / (sr.insert_ms / 1000.0) << " inserts/sec\n";

    std::cout << "  [QUERY]\n";
    std::cout << "    Time       : " << std::fixed << std::setprecision(2)
              << sr.query_ms << " ms\n";
    std::cout << "    Throughput : " << std::scientific << std::setprecision(3)
              << n_query / (sr.query_ms / 1000.0) << " queries/sec\n";
    std::cout << "    FPR actual : " << std::fixed << std::setprecision(4)
              << 100.0 * sr.false_positives / n_query << "%\n";
    std::cout << "  [CORRECTNESS] False negatives: " << sr.false_negatives
              << " (must be 0)\n";

    // ── Run OpenMP ──
    print_header("OpenMP (multi-threaded)");
    auto omp_res = run_openmp(insert_keys, query_keys, m, k, n_threads);

    std::cout << "  Threads used : " << omp_res.threads_used << "\n";
    std::cout << "  [INSERT]\n";
    std::cout << "    Time       : " << std::fixed << std::setprecision(2)
              << omp_res.insert_ms << " ms\n";
    std::cout << "    Throughput : " << std::scientific << std::setprecision(3)
              << n_insert / (omp_res.insert_ms / 1000.0) << " inserts/sec\n";
    std::cout << "    Speedup    : " << std::fixed << std::setprecision(2)
              << sr.insert_ms / omp_res.insert_ms << "x\n";

    std::cout << "  [QUERY]\n";
    std::cout << "    Time       : " << std::fixed << std::setprecision(2)
              << omp_res.query_ms << " ms\n";
    std::cout << "    Throughput : " << std::scientific << std::setprecision(3)
              << n_query / (omp_res.query_ms / 1000.0) << " queries/sec\n";
    std::cout << "    Speedup    : " << std::fixed << std::setprecision(2)
              << sr.query_ms / omp_res.query_ms << "x\n";
    std::cout << "    FPR actual : " << std::fixed << std::setprecision(4)
              << 100.0 * omp_res.false_positives / n_query << "%\n";
    std::cout << "  [CORRECTNESS] False negatives: " << omp_res.false_negatives
              << " (must be 0)\n";

    // ── Side-by-side comparison table ──
    print_header("Comparison Summary");
    std::cout << std::left
              << std::setw(22) << "Metric"
              << std::setw(18) << "Serial"
              << std::setw(18) << "OpenMP"
              << "Speedup\n";
    print_separator();

    auto row = [&](const std::string& label, double s_val, double o_val,
                   const std::string& unit) {
        std::cout << std::left  << std::setw(22) << label
                  << std::right << std::setw(12) << std::fixed
                  << std::setprecision(2) << s_val << " " << std::left
                  << std::setw(5) << unit
                  << std::right << std::setw(12) << o_val << " "
                  << std::left  << std::setw(5) << unit
                  << std::right << std::setw(6)
                  << std::setprecision(2) << s_val / o_val << "x\n";
    };

    row("Insert time",    sr.insert_ms, omp_res.insert_ms, "ms");
    row("Query time",     sr.query_ms,  omp_res.query_ms,  "ms");

    std::cout << "\n";
}

// ─── Scaling sweep ───────────────────────────────────────────────────────────

void run_scaling_sweep(double bits_per_elem, int n_threads) {
    print_header("Batch Size Scaling Sweep");

    std::cout << std::left
              << std::setw(12) << "Batch"
              << std::setw(16) << "Serial Q (ms)"
              << std::setw(16) << "OMP Q (ms)"
              << std::setw(14) << "Serial Mq/s"
              << std::setw(14) << "OMP Mq/s"
              << "Speedup\n";
    print_separator();

    for (uint64_t n : {1000ULL, 10000ULL, 100000ULL,
                       1000000ULL, 5000000ULL, 10000000ULL}) {
        uint64_t m = (uint64_t)(n * bits_per_elem);
        int      k = optimal_k(m, n);

        auto ins = generate_keys(n, 10);
        auto qry = generate_keys(n, 20);

        auto sr  = run_serial(ins, qry, m, k);
        auto omp_res  = run_openmp(ins, qry, m, k, n_threads);

        double s_mqs  = n / (sr.query_ms  / 1000.0) / 1e6;
        double o_mqs  = n / (omp_res.query_ms  / 1000.0) / 1e6;
        double speedup = sr.query_ms / omp_res.query_ms;

        std::cout << std::left
                  << std::setw(12) << n
                  << std::setw(16) << std::fixed << std::setprecision(2)
                  << sr.query_ms
                  << std::setw(16) << omp_res.query_ms
                  << std::setw(14) << std::setprecision(3) << s_mqs
                  << std::setw(14) << o_mqs
                  << std::setprecision(2) << speedup << "x\n";
    }
}

// ─── Thread count sweep ──────────────────────────────────────────────────────

void run_thread_sweep(uint64_t n, double bits_per_elem) {
    print_header("Thread Count Sweep (query throughput)");

    uint64_t m = (uint64_t)(n * bits_per_elem);
    int      k = optimal_k(m, n);

    auto ins = generate_keys(n, 10);
    auto qry = generate_keys(n, 20);

    auto sr   = run_serial(ins, qry, m, k);
    double baseline_ms = sr.query_ms;

    std::cout << std::left
              << std::setw(12) << "Threads"
              << std::setw(16) << "Query (ms)"
              << std::setw(14) << "Mq/s"
              << "Speedup vs serial\n";
    print_separator();

    std::cout << std::left
              << std::setw(12) << 1
              << std::setw(16) << std::fixed << std::setprecision(2)
              << baseline_ms
              << std::setw(14) << std::setprecision(3)
              << n / (baseline_ms / 1000.0) / 1e6
              << "1.00x  (serial baseline)\n";

    for (int t : {2, 4, 8, 16, 32}) {
        if (t > omp_get_max_threads()) break;
        auto omp_res = run_openmp(ins, qry, m, k, t);
        double mqs     = n / (omp_res.query_ms / 1000.0) / 1e6;
        double speedup = baseline_ms / omp_res.query_ms;
        std::cout << std::left
                  << std::setw(12) << t
                  << std::setw(16) << std::fixed << std::setprecision(2)
                  << omp_res.query_ms
                  << std::setw(14) << std::setprecision(3) << mqs
                  << std::setprecision(2) << speedup << "x\n";
    }
}

// ─── Entry point ─────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    uint64_t n_insert      = 1'000'000;
    uint64_t n_query       = 1'000'000;
    double   bits_per_elem = 10.0;
    int      n_threads     = omp_get_max_threads();

    if (argc >= 2) n_insert      = std::stoull(argv[1]);
    if (argc >= 3) n_query       = std::stoull(argv[2]);
    if (argc >= 4) bits_per_elem = std::stod(argv[3]);
    if (argc >= 5) n_threads     = std::stoi(argv[4]);

    run_comparison(n_insert, n_query, bits_per_elem, n_threads);
    run_scaling_sweep(bits_per_elem, n_threads);
    run_thread_sweep(n_insert, bits_per_elem);

    return 0;
}
