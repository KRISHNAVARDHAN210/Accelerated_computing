/*
 * Bloom Filter - CUDA GPU Implementation
 * AC 596 - Accelerated Computing Project
 *
 * Compile:
 *   nvcc -O2 -o bloom_cuda bloom_cuda.cu
 *
 * Run:
 *   ./bloom_cuda                                # defaults
 *   ./bloom_cuda <n_insert> <n_query> <bits_per_elem>
 *   ./bloom_cuda 10000000 10000000 10
 */

#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>
#include <random>
#include <iomanip>
#include <cstring>
#include <cuda_runtime.h>

// ─── Error checking macro ────────────────────────────────────────────────────

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__        \
                      << " — " << cudaGetErrorString(err) << "\n";             \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// ─── MurmurHash3 (device version) ────────────────────────────────────────────

__device__ __host__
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

__device__ __host__
uint64_t hash_pos(const char* key, uint32_t len, int j, uint64_t m) {
    uint32_t h = murmur3_32(key, len, (uint32_t)(j * 0x9e3779b9));
    return (uint64_t)h % m;
}

// ─── CUDA Kernels ─────────────────────────────────────────────────────────────

/*
 * INSERT kernel
 * Each thread handles one key.
 * Keys are stored as a flat char buffer with fixed stride MAX_KEY_LEN.
 * atomicOr on the byte containing the target bit ensures correctness
 * when multiple threads write to the same byte simultaneously.
 */
#define MAX_KEY_LEN 32

__global__ void kernel_insert(
    const char* __restrict__ keys,   // flat key buffer [n * MAX_KEY_LEN]
    uint32_t    n,                   // number of keys
    uint8_t*    bits,                // bit array
    uint64_t    m,                   // bit array size
    int         k)                   // number of hash functions
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    const char* key = keys + tid * MAX_KEY_LEN;
    uint32_t    len = 0;
    while (len < MAX_KEY_LEN && key[len]) len++;

    for (int j = 0; j < k; j++) {
        uint64_t pos  = hash_pos(key, len, j, m);
        uint64_t byte = pos / 8;
        uint8_t  mask = 1 << (pos % 8);
        atomicOr((unsigned int*)(bits + (byte & ~3ULL)),
                 (unsigned int)mask << ((byte & 3) * 8));
    }
}

/*
 * QUERY kernel
 * Each thread handles one key.
 * Writes 1 to results[tid] if all k bits are set (possible member),
 * 0 if any bit is unset (definite non-member).
 */
__global__ void kernel_query(
    const char* __restrict__ keys,
    uint32_t    n,
    const uint8_t* __restrict__ bits,
    uint64_t    m,
    int         k,
    uint8_t*    results)             // output: 1 = possibly present, 0 = absent
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    const char* key = keys + tid * MAX_KEY_LEN;
    uint32_t    len = 0;
    while (len < MAX_KEY_LEN && key[len]) len++;

    bool present = true;
    for (int j = 0; j < k; j++) {
        uint64_t pos = hash_pos(key, len, j, m);
        if (!((bits[pos / 8] >> (pos % 8)) & 1)) {
            present = false;
            break;
        }
    }
    results[tid] = present ? 1 : 0;
}

// ─── CPU helpers (same as bloom_cpu.cpp) ─────────────────────────────────────

uint32_t murmur3_32_cpu(const char* key, uint32_t len, uint32_t seed) {
    return murmur3_32(key, len, seed);
}

int optimal_k(uint64_t m, uint64_t n) {
    return std::max(1, (int)std::round((double)m / n * std::log(2.0)));
}

double theoretical_fpr(uint64_t m, int k, uint64_t n) {
    return std::pow(1.0 - std::exp(-(double)k * n / m), k);
}

using Clock = std::chrono::high_resolution_clock;
using Ms    = std::chrono::duration<double, std::milli>;

// ─── Key packing ─────────────────────────────────────────────────────────────

// Pack variable-length string keys into a flat fixed-stride char buffer
// suitable for direct cudaMemcpy to device.
std::vector<char> pack_keys(const std::vector<std::string>& keys) {
    std::vector<char> buf(keys.size() * MAX_KEY_LEN, 0);
    for (size_t i = 0; i < keys.size(); i++) {
        const auto& s = keys[i];
        size_t      n = std::min(s.size(), (size_t)(MAX_KEY_LEN - 1));
        std::memcpy(buf.data() + i * MAX_KEY_LEN, s.c_str(), n);
    }
    return buf;
}

std::vector<std::string> generate_keys(uint64_t n, uint64_t seed) {
    std::vector<std::string> keys(n);
    std::mt19937_64 rng(seed);
    for (uint64_t i = 0; i < n; i++)
        keys[i] = "key_" + std::to_string(rng());
    return keys;
}

// ─── Serial baseline (CPU) ───────────────────────────────────────────────────

struct CPUResult {
    double   insert_ms, query_ms;
    uint64_t false_positives, false_negatives;
};

CPUResult run_serial(const std::vector<std::string>& ins,
                     const std::vector<std::string>& qry,
                     uint64_t m, int k)
{
    CPUResult res{};
    std::vector<uint8_t> bits((m + 7) / 8, 0);

    auto set_bit = [&](uint64_t idx) { bits[idx/8] |= (1 << (idx%8)); };
    auto get_bit = [&](uint64_t idx) -> bool {
        return (bits[idx/8] >> (idx%8)) & 1;
    };

    auto t0 = Clock::now();
    for (const auto& key : ins)
        for (int j = 0; j < k; j++)
            set_bit(hash_pos(key.c_str(), key.size(), j, m));
    res.insert_ms = Ms(Clock::now() - t0).count();

    uint64_t fp = 0;
    auto t1 = Clock::now();
    for (const auto& key : qry) {
        bool p = true;
        for (int j = 0; j < k; j++)
            if (!get_bit(hash_pos(key.c_str(), key.size(), j, m)))
                { p = false; break; }
        if (p) fp++;
    }
    res.query_ms       = Ms(Clock::now() - t1).count();
    res.false_positives = fp;

    for (const auto& key : ins) {
        bool p = true;
        for (int j = 0; j < k; j++)
            if (!get_bit(hash_pos(key.c_str(), key.size(), j, m)))
                { p = false; break; }
        if (!p) res.false_negatives++;
    }
    return res;
}

// ─── CUDA implementation ─────────────────────────────────────────────────────

struct CUDAResult {
    double   insert_ms, query_ms;
    double   h2d_ms, d2h_ms;         // transfer times
    uint64_t false_positives, false_negatives;
    int      device_id;
    char     device_name[256];
};

CUDAResult run_cuda(const std::vector<std::string>& ins,
                    const std::vector<std::string>& qry,
                    uint64_t m, int k)
{
    CUDAResult res{};
    cudaGetDevice(&res.device_id);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, res.device_id);
    std::strncpy(res.device_name, prop.name, 255);

    uint64_t bits_bytes = (m + 7) / 8;
    uint32_t n_ins      = (uint32_t)ins.size();
    uint32_t n_qry      = (uint32_t)qry.size();

    // pack keys into flat buffers
    auto h_ins_keys = pack_keys(ins);
    auto h_qry_keys = pack_keys(qry);

    // ── Allocate device memory ──
    char*    d_ins_keys;
    char*    d_qry_keys;
    uint8_t* d_bits;
    uint8_t* d_results;

    CUDA_CHECK(cudaMalloc(&d_ins_keys, n_ins * MAX_KEY_LEN));
    CUDA_CHECK(cudaMalloc(&d_qry_keys, n_qry * MAX_KEY_LEN));
    CUDA_CHECK(cudaMalloc(&d_bits,     bits_bytes));
    CUDA_CHECK(cudaMalloc(&d_results,  n_qry));
    CUDA_CHECK(cudaMemset(d_bits, 0, bits_bytes));

    // ── H→D transfer ──
    auto t_h2d_0 = Clock::now();
    CUDA_CHECK(cudaMemcpy(d_ins_keys, h_ins_keys.data(),
                          n_ins * MAX_KEY_LEN, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qry_keys, h_qry_keys.data(),
                          n_qry * MAX_KEY_LEN, cudaMemcpyHostToDevice));
    res.h2d_ms = Ms(Clock::now() - t_h2d_0).count();

    // ── INSERT ──
    int  block = 256;
    int  grid_ins = (n_ins + block - 1) / block;

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    CUDA_CHECK(cudaEventRecord(e0));
    kernel_insert<<<grid_ins, block>>>(d_ins_keys, n_ins, d_bits, m, k);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaGetLastError());

    float ins_gpu_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ins_gpu_ms, e0, e1));
    res.insert_ms = ins_gpu_ms;

    // ── QUERY ──
    int grid_qry = (n_qry + block - 1) / block;

    CUDA_CHECK(cudaEventRecord(e0));
    kernel_query<<<grid_qry, block>>>(d_qry_keys, n_qry, d_bits, m, k, d_results);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaGetLastError());

    float qry_gpu_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&qry_gpu_ms, e0, e1));
    res.query_ms = qry_gpu_ms;

    // ── D→H transfer ──
    std::vector<uint8_t> h_results(n_qry);
    auto t_d2h_0 = Clock::now();
    CUDA_CHECK(cudaMemcpy(h_results.data(), d_results,
                          n_qry, cudaMemcpyDeviceToHost));
    res.d2h_ms = Ms(Clock::now() - t_d2h_0).count();

    // count false positives
    for (uint32_t i = 0; i < n_qry; i++)
        if (h_results[i]) res.false_positives++;

    // correctness: query inserted keys on CPU using GPU bit array
    std::vector<uint8_t> h_bits(bits_bytes);
    CUDA_CHECK(cudaMemcpy(h_bits.data(), d_bits, bits_bytes, cudaMemcpyDeviceToHost));
    for (const auto& key : ins) {
        bool p = true;
        for (int j = 0; j < k; j++) {
            uint64_t pos = hash_pos(key.c_str(), key.size(), j, m);
            if (!((h_bits[pos/8] >> (pos%8)) & 1)) { p = false; break; }
        }
        if (!p) res.false_negatives++;
    }

    CUDA_CHECK(cudaFree(d_ins_keys));
    CUDA_CHECK(cudaFree(d_qry_keys));
    CUDA_CHECK(cudaFree(d_bits));
    CUDA_CHECK(cudaFree(d_results));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));

    return res;
}

// ─── Print helpers ────────────────────────────────────────────────────────────

void sep(int w = 72) { std::cout << std::string(w, '-') << "\n"; }
void hdr(const std::string& t) { std::cout << "\n"; sep(); std::cout << "  " << t << "\n"; sep(); }

// ─── Main benchmark ───────────────────────────────────────────────────────────

void run_comparison(uint64_t n_ins, uint64_t n_qry, double bpe) {
    uint64_t m = (uint64_t)(n_ins * bpe);
    int      k = optimal_k(m, n_ins);

    hdr("Configuration");
    std::cout << "  Insert keys        : " << n_ins << "\n";
    std::cout << "  Query keys         : " << n_qry  << "\n";
    std::cout << "  Bit array size (m) : " << m
              << " bits (" << m / 8 / 1024 << " KB)\n";
    std::cout << "  Hash functions (k) : " << k << "\n";
    std::cout << "  Bits per element   : " << bpe << "\n";
    std::cout << "  Theoretical FPR    : " << std::fixed << std::setprecision(4)
              << theoretical_fpr(m, k, n_ins) * 100 << "%\n";

    std::cout << "\n  Generating keys...";
    auto ins_keys = generate_keys(n_ins, 1);
    auto qry_keys = generate_keys(n_qry, 2);
    std::cout << " done.\n";

    // ── Serial ──
    hdr("Serial CPU (single-threaded)");
    auto sr = run_serial(ins_keys, qry_keys, m, k);
    std::cout << "  [INSERT]  " << std::fixed << std::setprecision(2)
              << sr.insert_ms << " ms  |  "
              << std::scientific << std::setprecision(3)
              << n_ins / (sr.insert_ms / 1000.0) << " inserts/sec\n";
    std::cout << "  [QUERY]   " << std::fixed << std::setprecision(2)
              << sr.query_ms << " ms  |  "
              << std::scientific << std::setprecision(3)
              << n_qry / (sr.query_ms / 1000.0) << " queries/sec\n";
    std::cout << "  [FPR]     " << std::fixed << std::setprecision(4)
              << 100.0 * sr.false_positives / n_qry << "%\n";
    std::cout << "  [CORRECT] False negatives: " << sr.false_negatives << "\n";

    // ── CUDA ──
    hdr("CUDA GPU");
    auto cr = run_cuda(ins_keys, qry_keys, m, k);
    std::cout << "  Device             : " << cr.device_name << "\n";
    std::cout << "  H→D transfer       : " << std::fixed << std::setprecision(2)
              << cr.h2d_ms << " ms\n";
    std::cout << "  [INSERT]  " << cr.insert_ms << " ms  |  "
              << std::scientific << std::setprecision(3)
              << n_ins / (cr.insert_ms / 1000.0) << " inserts/sec\n";
    std::cout << "  [QUERY]   " << std::fixed << std::setprecision(2)
              << cr.query_ms << " ms  |  "
              << std::scientific << std::setprecision(3)
              << n_qry / (cr.query_ms / 1000.0) << " queries/sec\n";
    std::cout << "  D→H transfer       : " << std::fixed << std::setprecision(2)
              << cr.d2h_ms << " ms\n";
    std::cout << "  [FPR]     " << std::fixed << std::setprecision(4)
              << 100.0 * cr.false_positives / n_qry << "%\n";
    std::cout << "  [CORRECT] False negatives: " << cr.false_negatives << "\n";

    // ── Comparison table ──
    hdr("Comparison Summary  (kernel time only, excludes transfers)");
    std::cout << std::left
              << std::setw(22) << "Metric"
              << std::setw(16) << "Serial"
              << std::setw(16) << "CUDA"
              << "Speedup\n";
    sep();

    auto row = [&](const std::string& lbl, double s, double c,
                   const std::string& unit) {
        std::cout << std::left  << std::setw(22) << lbl
                  << std::right << std::setw(10) << std::fixed
                  << std::setprecision(2) << s << " " << std::left << std::setw(5) << unit
                  << std::right << std::setw(10) << c << " " << std::left << std::setw(5) << unit
                  << std::right << std::setw(7) << std::setprecision(2)
                  << s / c << "x\n";
    };
    row("Insert time",  sr.insert_ms, cr.insert_ms, "ms");
    row("Query time",   sr.query_ms,  cr.query_ms,  "ms");

    std::cout << "\n  [with transfer overhead]\n";
    double cuda_total_ins = cr.insert_ms + cr.h2d_ms;
    double cuda_total_qry = cr.query_ms  + cr.h2d_ms + cr.d2h_ms;
    row("Insert (incl. H2D)", sr.insert_ms, cuda_total_ins, "ms");
    row("Query  (incl. xfer)", sr.query_ms, cuda_total_qry, "ms");
    std::cout << "\n";
}

// ─── Scaling sweep ────────────────────────────────────────────────────────────

void run_scaling_sweep(double bpe) {
    hdr("Batch Size Scaling Sweep");
    std::cout << std::left
              << std::setw(12) << "Batch"
              << std::setw(16) << "Serial Q (ms)"
              << std::setw(16) << "CUDA Q (ms)"
              << std::setw(14) << "Serial Mq/s"
              << std::setw(14) << "CUDA Mq/s"
              << "Speedup\n";
    sep();

    for (uint64_t n : {1000ULL, 10000ULL, 100000ULL,
                       1000000ULL, 5000000ULL, 10000000ULL}) {
        uint64_t m = (uint64_t)(n * bpe);
        int      k = optimal_k(m, n);
        auto ins   = generate_keys(n, 10);
        auto qry   = generate_keys(n, 20);

        auto sr    = run_serial(ins, qry, m, k);
        auto cr    = run_cuda(ins, qry, m, k);

        double s_mqs   = n / (sr.query_ms / 1000.0) / 1e6;
        double c_mqs   = n / (cr.query_ms / 1000.0) / 1e6;
        double speedup = sr.query_ms / cr.query_ms;

        std::cout << std::left  << std::setw(12) << n
                  << std::setw(16) << std::fixed << std::setprecision(2) << sr.query_ms
                  << std::setw(16) << cr.query_ms
                  << std::setw(14) << std::setprecision(3) << s_mqs
                  << std::setw(14) << c_mqs
                  << std::setprecision(2) << speedup << "x\n";
    }
}

// ─── Entry point ─────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    uint64_t n_ins = 1'000'000;
    uint64_t n_qry = 1'000'000;
    double   bpe   = 10.0;

    if (argc >= 2) n_ins = std::stoull(argv[1]);
    if (argc >= 3) n_qry = std::stoull(argv[2]);
    if (argc >= 4) bpe   = std::stod(argv[3]);

    run_comparison(n_ins, n_qry, bpe);
    run_scaling_sweep(bpe);

    return 0;
}

