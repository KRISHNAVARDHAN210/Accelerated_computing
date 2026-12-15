#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <time.h>

#define BLOCK_SIZE 512

__global__ void reduction(const float *input, float *output, int len) {
  __shared__ float partialSum[2 * BLOCK_SIZE];
  unsigned int t = threadIdx.x;
  unsigned int start = 2 * blockIdx.x * BLOCK_SIZE;

  partialSum[t] = (start + t < (unsigned)len) ? input[start + t] : 0.0f;
  partialSum[BLOCK_SIZE + t] =
      (start + BLOCK_SIZE + t < (unsigned)len) ? input[start + BLOCK_SIZE + t] : 0.0f;

  for (unsigned int stride = BLOCK_SIZE; stride >= 1; stride >>= 1) {
    __syncthreads();
    if (t < stride) partialSum[t] += partialSum[t + stride];
  }

  if (t == 0) output[blockIdx.x] = partialSum[0];
}

int ceil_div(int a, int b) { return (a + b - 1) / b; }

double cpu_sum(const float *arr, int N) {
  double sum = 0.0;
  for (int i = 0; i < N; i++) sum += (double)arr[i];
  return sum;
}

float gpu_reduce_full(const float *d_input, float *d_buf1, float *d_buf2, int N, float *gpu_ms_out) {
  const float *d_in = d_input;
  float *d_out = d_buf1;
  int len = N;

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start, 0);

  while (len > 1) {
    int blocks = ceil_div(len, 2 * BLOCK_SIZE);
    reduction<<<blocks, BLOCK_SIZE>>>(d_in, d_out, len);
    len = blocks;

    if (d_out == d_buf1) {
      d_in = d_buf1;
      d_out = d_buf2;
    } else {
      d_in = d_buf2;
      d_out = d_buf1;
    }
  }

  cudaEventRecord(stop, 0);
  cudaEventSynchronize(stop);

  float gpu_ms = 0.0f;
  cudaEventElapsedTime(&gpu_ms, start, stop);

  float result = 0.0f;
  cudaMemcpy(&result, d_in, sizeof(float), cudaMemcpyDeviceToHost);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  *gpu_ms_out = gpu_ms;
  return result;
}

int main() {
  for (int power = 1; power <= 20; power++) {
    int N = 1 << power;

    float *h = (float *)malloc((size_t)N * sizeof(float));
    if (!h) return 1;

    for (int i = 0; i < N; i++) h[i] = (float)(i + 1);

    clock_t t = clock();
    double cpu_result = cpu_sum(h, N);
    t = clock() - t;
    double cpu_ms = ((double)t) / CLOCKS_PER_SEC * 1000.0;

    float *d_in = NULL, *d_buf1 = NULL, *d_buf2 = NULL;

    if (cudaMalloc((void **)&d_in, (size_t)N * sizeof(float)) != cudaSuccess) {
      free(h);
      break;
    }

    int maxPartials = ceil_div(N, 2 * BLOCK_SIZE);
    if (cudaMalloc((void **)&d_buf1, (size_t)maxPartials * sizeof(float)) != cudaSuccess) {
      cudaFree(d_in);
      free(h);
      break;
    }
    if (cudaMalloc((void **)&d_buf2, (size_t)maxPartials * sizeof(float)) != cudaSuccess) {
      cudaFree(d_in);
      cudaFree(d_buf1);
      free(h);
      break;
    }

    cudaMemcpy(d_in, h, (size_t)N * sizeof(float), cudaMemcpyHostToDevice);

    float gpu_ms = 0.0f;
    float gpu_result = gpu_reduce_full(d_in, d_buf1, d_buf2, N, &gpu_ms);

    double speedup = cpu_ms / (double)gpu_ms;

    printf("For N = 2^%d = %d\n", power, N);
    printf("CPU Result: %.0f\n", cpu_result);
    printf("GPU Result: %.0f\n", (double)gpu_result);
    printf("CPU elapsed time: %.6e ms\n", cpu_ms);
    printf("GPU elapsed time: %.6e ms\n", gpu_ms);
    printf("Speedup (CPU/GPU): %.6f\n", speedup);
    printf("-----\n");

    cudaFree(d_in);
    cudaFree(d_buf1);
    cudaFree(d_buf2);
    free(h);
  }

  return 0;
}
