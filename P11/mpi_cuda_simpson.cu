// mpi_cuda_simpson.cu
#include <mpi.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define A 0.0
#define B (M_PI / 2.0)
#define EXACT (5.0 * M_PI * M_PI / 24.0)   // Replace with exact value from PA03

__device__ double f(double x) {
    return acos(cos(x) / (1.0 + 2.0 * cos(x)));
}

__global__ void simpson_kernel(double a, double h, long long start_i,
                               long long local_n, double *partials) {
    extern __shared__ double sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = blockDim.x * gridDim.x;

    double sum = 0.0;

    for (long long j = global_tid; j <= local_n; j += stride) {
        long long i = start_i + j;
        double x = a + i * h;

        double weight;
        if (j == 0 || j == local_n)
            weight = 1.0;
        else if (j % 2 == 1)
            weight = 4.0;
        else
            weight = 2.0;

        sum += weight * f(x);
    }

    sdata[tid] = sum;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0)
        partials[blockIdx.x] = sdata[0];
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    long long N = 1000000;
    int blockDim = 256;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-n")) N = atoll(argv[++i]);
        if (!strcmp(argv[i], "-t")) blockDim = atoi(argv[++i]);
    }

    if (N % 2 != 0) {
        if (rank == 0) printf("N must be even.\n");
        MPI_Finalize();
        return 1;
    }

    if (N % size != 0) {
        if (rank == 0) printf("N must be divisible by M.\n");
        MPI_Finalize();
        return 1;
    }

    long long local_n = N / size;

    if (local_n % 2 != 0) {
        if (rank == 0) printf("Each rank must have an even number of intervals.\n");
        MPI_Finalize();
        return 1;
    }

    int device_count;
    cudaGetDeviceCount(&device_count);
    cudaSetDevice(rank % device_count);

    double h = (B - A) / (double)N;
    long long start_i = rank * local_n;

    int gridDim = 1024;
    double *d_partials;
    cudaMalloc(&d_partials, gridDim * sizeof(double));

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    simpson_kernel<<<gridDim, blockDim, blockDim * sizeof(double)>>>
        (A, h, start_i, local_n, d_partials);

    cudaDeviceSynchronize();

    double *h_partials = (double *)malloc(gridDim * sizeof(double));
    cudaMemcpy(h_partials, d_partials, gridDim * sizeof(double),
               cudaMemcpyDeviceToHost);

    double local_sum = 0.0;
    for (int i = 0; i < gridDim; i++)
        local_sum += h_partials[i];

    local_sum *= h / 3.0;

    double global_sum = 0.0;
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, 0,
               MPI_COMM_WORLD);

    double t1 = MPI_Wtime();

    if (rank == 0) {
        double error = fabs(global_sum - EXACT);
        printf("M,%d,threads,%d,N,%lld,result,%.17e,error,%.17e,time,%.8f\n",
               size, blockDim, N, global_sum, error, t1 - t0);
    }

    free(h_partials);
    cudaFree(d_partials);

    MPI_Finalize();
    return 0;
}
