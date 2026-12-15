#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fftw3.h>
#include <cufft.h>
#include <cuda_runtime.h>
#include <soundtouch/SoundTouch.h>
#include "WavFile.h"
using namespace std;
using namespace soundtouch;

#define BUFF_SIZE   16384
#define MAX_FREQ    48   // kHz

// ─── CUDA error-checking macro ────────────────────────────────────────────────
#define CUDA_CHECK(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line,
                      bool abort = true)
{
    if (code != cudaSuccess) {
        fprintf(stderr, "GPUassert: %s %s %d\n",
                cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

// ─── CUDA event timer ─────────────────────────────────────────────────────────
struct GpuTimer {
    cudaEvent_t start, stop;
    GpuTimer()  { cudaEventCreate(&start); cudaEventCreate(&stop); }
    ~GpuTimer() { cudaEventDestroy(start); cudaEventDestroy(stop); }
    void Start() { cudaEventRecord(start, 0); }
    void Stop()  { cudaEventRecord(stop,  0); cudaEventSynchronize(stop); }
    float ElapsedMs() {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        return ms;
    }
};

// ─── Zero a band of FFT bins (FFTW) ──────────────────────────────────────────
// Zeroes bins [center-halfWidth .. center+halfWidth] AND their conjugate mirrors.
// For a 48 kHz / N=16384 signal the 10 kHz bin is at index 3413.
static void zeroFrequencyBand(fftw_complex *spectrum, int N,
                               double targetHz, double sampleRate,
                               int halfWidth = 8)
{
    int center = (int)round(targetHz * N / sampleRate);
    for (int k = center - halfWidth; k <= center + halfWidth; ++k) {
        if (k >= 0 && k < N) {
            spectrum[k][0] = 0.0;
            spectrum[k][1] = 0.0;
        }
        int mirror = N - k;   // conjugate-symmetric mirror bin
        if (mirror >= 0 && mirror < N) {
            spectrum[mirror][0] = 0.0;
            spectrum[mirror][1] = 0.0;
        }
    }
}

// ─── Zero a band of FFT bins (cuFFT host copy) ───────────────────────────────
static void zeroFrequencyBandCu(cufftDoubleComplex *spectrum, int N,
                                 double targetHz, double sampleRate,
                                 int halfWidth = 8)
{
    int center = (int)round(targetHz * N / sampleRate);
    for (int k = center - halfWidth; k <= center + halfWidth; ++k) {
        if (k >= 0 && k < N) {
            spectrum[k].x = 0.0;
            spectrum[k].y = 0.0;
        }
        int mirror = N - k;
        if (mirror >= 0 && mirror < N) {
            spectrum[mirror].x = 0.0;
            spectrum[mirror].y = 0.0;
        }
    }
}

// ─── main ─────────────────────────────────────────────────────────────────────
int main(int argc, char *argv[])
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s <input.wav>\n", argv[0]);
        exit(1);
    }
    const char *wavfile = argv[1];

    // Build output filenames based on the program name (matches assignment spec)
    // e.g.  ./FFTW_P08 input.wav  →  FFTW_P08_out.wav / FFTW_P08_out.log
    char *wavfileout = (char *)malloc(strlen(argv[0]) + 10);
    char *logfile    = (char *)malloc(strlen(argv[0]) + 10);
    sprintf(wavfileout, "%s_out.wav", argv[0]);
    sprintf(logfile,    "%s_out.log", argv[0]);

    // ── FFTW buffers and plans ─────────────────────────────────────────────
    fftw_complex *in   = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * BUFF_SIZE);
    fftw_complex *out  = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * BUFF_SIZE);
    fftw_complex *out2 = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * BUFF_SIZE);

    // Forward plan:  in  → out   (FFT)
    // Inverse plan:  out → out2  (IFFT)
    fftw_plan planFwd = fftw_plan_dft_1d(BUFF_SIZE, in,  out,  FFTW_FORWARD,  FFTW_ESTIMATE);
    fftw_plan planInv = fftw_plan_dft_1d(BUFF_SIZE, out, out2, FFTW_BACKWARD, FFTW_ESTIMATE);

    // ── cuFFT / CUDA setup ─────────────────────────────────────────────────
    int nx = BUFF_SIZE;

    cufftDoubleComplex *d_data   = nullptr;
    cufftDoubleComplex *h_cuData = (cufftDoubleComplex *)calloc(nx, sizeof(cufftDoubleComplex));
    CUDA_CHECK(cudaMalloc((void**)&d_data, nx * sizeof(cufftDoubleComplex)));

    cufftHandle cuplanFwd, cuplanInv;
    cufftResult cuStatus;

    cuStatus = cufftPlan1d(&cuplanFwd, nx, CUFFT_Z2Z, 1);
    if (cuStatus != CUFFT_SUCCESS) { fprintf(stderr, "cufftPlan1d fwd failed\n"); exit(1); }

    cuStatus = cufftPlan1d(&cuplanInv, nx, CUFFT_Z2Z, 1);
    if (cuStatus != CUFFT_SUCCESS) { fprintf(stderr, "cufftPlan1d inv failed\n"); exit(1); }

    GpuTimer gpuTimer;

    // ── Open WAV files ─────────────────────────────────────────────────────
    WavInFile inFile(wavfile);

    const int    sampleRate = (int)inFile.getSampleRate();
    const int    numBits    = (int)inFile.getNumBits();
    const int    numChan    = (int)inFile.getNumChannels();
    const double TARGET_HZ  = 10000.0;   // 10 kHz tone to remove

    printf("SampleRate:    %d Hz\n",  sampleRate);
    printf("Bits/sample:   %d\n",     numBits);
    printf("Channels:      %d\n",     numChan);
    printf("Total samples: %d\n",     inFile.getNumSamples());
    printf("Length (ms):   %d\n\n",   inFile.getLengthMS());
    printf("10 kHz bin: %d  (mirror: %d)\n\n",
           (int)round(TARGET_HZ * BUFF_SIZE / sampleRate),
           BUFF_SIZE - (int)round(TARGET_HZ * BUFF_SIZE / sampleRate));

    WavOutFile outFile(wavfileout, sampleRate, numBits, numChan);

    FILE *log = fopen(logfile, "w");
    if (!log) { fprintf(stderr, "can't open %s\n", logfile); exit(1); }

    // ── Accumulators ──────────────────────────────────────────────────────
    static float power[MAX_FREQ] = {0};
    double cpu_total_ms = 0.0;
    float  gpu_total_ms = 0.0f;

    // Read raw 16-bit PCM directly — avoids the float [-1,1] vs PCM scale bug.
    short pcmIn [BUFF_SIZE];
    short pcmOut[BUFF_SIZE];

    // ── Processing loop ────────────────────────────────────────────────────
    while (inFile.eof() == 0)
    {
        // Read up to BUFF_SIZE 16-bit PCM samples
        int samplesRead = inFile.read(pcmIn, BUFF_SIZE);
        if (samplesRead <= 0) break;

        // Zero-pad remainder of block to avoid spectral artifacts
        for (int i = samplesRead; i < BUFF_SIZE; i++) pcmIn[i] = 0;

        // Load into FFTW complex buffer  (real = PCM value, imag = 0)
        for (int i = 0; i < BUFF_SIZE; i++) {
            in[i][0] = (double)pcmIn[i];
            in[i][1] = 0.0;
        }

        // ══════════════════════════════════════════════════════════════════
        // PATH A: CPU — FFTW forward → filter → FFTW inverse  (timed)
        // ══════════════════════════════════════════════════════════════════
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);

        fftw_execute(planFwd);                                              // FFT
        zeroFrequencyBand(out, BUFF_SIZE, TARGET_HZ, sampleRate, /*halfWidth=*/100); // filter
        fftw_execute(planInv);                                              // IFFT

        clock_gettime(CLOCK_MONOTONIC, &t1);
        cpu_total_ms += (t1.tv_sec - t0.tv_sec) * 1e3
                      + (t1.tv_nsec - t0.tv_nsec) * 1e-6;

        // ══════════════════════════════════════════════════════════════════
        // PATH B: GPU — cuFFT forward → filter → cuFFT inverse  (timed)
        // ══════════════════════════════════════════════════════════════════

        // Upload the same PCM input (stored in 'in') to device
        CUDA_CHECK(cudaMemcpy(d_data, in,
                              nx * sizeof(cufftDoubleComplex),
                              cudaMemcpyHostToDevice));

        gpuTimer.Start();

        // Forward FFT (GPU)
        cuStatus = cufftExecZ2Z(cuplanFwd, d_data, d_data, CUFFT_FORWARD);
        if (cuStatus != CUFFT_SUCCESS) { fprintf(stderr, "cuFFT fwd failed\n"); exit(1); }
        CUDA_CHECK(cudaDeviceSynchronize());

        // Bring frequency data to host, zero the 10 kHz band, push back
        CUDA_CHECK(cudaMemcpy(h_cuData, d_data,
                              nx * sizeof(cufftDoubleComplex),
                              cudaMemcpyDeviceToHost));

        zeroFrequencyBandCu(h_cuData, BUFF_SIZE, TARGET_HZ, sampleRate, /*halfWidth=*/100);

        CUDA_CHECK(cudaMemcpy(d_data, h_cuData,
                              nx * sizeof(cufftDoubleComplex),
                              cudaMemcpyHostToDevice));

        // Inverse FFT (GPU)
        cuStatus = cufftExecZ2Z(cuplanInv, d_data, d_data, CUFFT_INVERSE);
        if (cuStatus != CUFFT_SUCCESS) { fprintf(stderr, "cuFFT inv failed\n"); exit(1); }
        CUDA_CHECK(cudaDeviceSynchronize());

        gpuTimer.Stop();
        gpu_total_ms += gpuTimer.ElapsedMs();

        // Retrieve GPU IFFT result
        CUDA_CHECK(cudaMemcpy(h_cuData, d_data,
                              nx * sizeof(cufftDoubleComplex),
                              cudaMemcpyDeviceToHost));

        // ── Accumulate power spectrum (FFTW output, post-filter) ──────────
        // Only bins 0..N/2 are meaningful (above Nyquist are mirrors).
        // Correct mapping: bin i → freq = i * sampleRate / BUFF_SIZE Hz
        int nyquistBin = BUFF_SIZE / 2;
        for (int i = 0; i <= nyquistBin; i++) {
            double re   = out[i][0];
            double im   = out[i][1];
            double mag  = sqrt(re*re + im*im);
            double freq = (double)i * sampleRate / (double)BUFF_SIZE;
            int    idx  = (int)(freq / 1000.0);
            if (idx >= 0 && idx < MAX_FREQ) power[idx] += (float)mag;
        }

        // ── GPU IFFT → 16-bit PCM → write WAV ────────────────────────────
        // cuFFT IFFT is unnormalized: divide every sample by N.
        for (int i = 0; i < BUFF_SIZE; i++) {
            double val = h_cuData[i].x / (double)BUFF_SIZE;
            if (val >  32767.0) val =  32767.0;
            if (val < -32768.0) val = -32768.0;
            pcmOut[i] = (short)val;
        }
        outFile.write(pcmOut, samplesRead);

    } // end while

    // ── Power spectrum ─────────────────────────────────────────────────────
    printf("--- Power per 1-kHz band (post-filter) ---\n");
    for (int i = 0; i < MAX_FREQ; i++)
        printf("%2d kHz  power: %12.2f\n", i, power[i]);

    // ── Timing report ─────────────────────────────────────────────────────
    printf("\n--- Timing summary ---\n");
    printf("CPU FFTW  (fwd+inv, total): %10.3f ms\n", cpu_total_ms);
    printf("GPU cuFFT (fwd+inv, total): %10.3f ms\n", (double)gpu_total_ms);
    printf("Speedup (CPU / GPU):        %10.2fx\n",
           cpu_total_ms / (double)gpu_total_ms);

    fprintf(log, "CPU FFTW  total: %.3f ms\n", cpu_total_ms);
    fprintf(log, "GPU cuFFT total: %.3f ms\n", (double)gpu_total_ms);
    fprintf(log, "Speedup:         %.2fx\n",
            cpu_total_ms / (double)gpu_total_ms);

    // ── Cleanup ────────────────────────────────────────────────────────────
    fftw_destroy_plan(planFwd);
    fftw_destroy_plan(planInv);
    fftw_free(in);
    fftw_free(out);
    fftw_free(out2);

    cufftDestroy(cuplanFwd);
    cufftDestroy(cuplanInv);
    cudaFree(d_data);
    free(h_cuData);
    free(wavfileout);
    free(logfile);
    fclose(log);

    return 0;
}
