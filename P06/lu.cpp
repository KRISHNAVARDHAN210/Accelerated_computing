#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <time.h>

int main(int argc, char*argv[])
{
  cusolverDnHandle_t cusolverH = NULL;
  cudaStream_t stream = NULL;

  cusolverStatus_t status = CUSOLVER_STATUS_SUCCESS;
  cudaError_t cudaStat1 = cudaSuccess;
  cudaError_t cudaStat2 = cudaSuccess;
  cudaError_t cudaStat3 = cudaSuccess;
  cudaError_t cudaStat4 = cudaSuccess;

  const int pivot_on = 0;

  /* step 1: create cusolver handle, bind a stream */
  status = cusolverDnCreate(&cusolverH);
  assert(CUSOLVER_STATUS_SUCCESS == status);

  cudaStat1 = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  assert(cudaSuccess == cudaStat1);

  status = cusolverDnSetStream(cusolverH, stream);
  assert(CUSOLVER_STATUS_SUCCESS == status);

  srand(time(NULL));

  // LOOP OVER N
  for (int k = 1; k <= 8; k++) {

    const int m = 1 << k;
    const int lda = m;
    const int ldb = m;

    printf("\n===== N = %d =====\n", m);

    // Host allocations
    double *A = (double*)malloc(sizeof(double)*lda*m);
    double *B = (double*)malloc(sizeof(double)*m);
    double *B2 = (double*)malloc(sizeof(double)*m);
    double *X = (double*)malloc(sizeof(double)*m);
    double *LU = (double*)malloc(sizeof(double)*lda*m);
    int *Ipiv = (int*)malloc(sizeof(int)*m);
    int info = 0;

    // Generate Hilbert matrix (column-major)
    for (int j = 0; j < m; j++) {
      for (int i = 0; i < m; i++) {
        A[j*m + i] = 1.0 / (i + j + 1);
      }
    }

    // Generate RHS
    for (int i = 0; i < m; i++) {
      B[i] = 1.0;
      B2[i] = 1.0;
    }

    // Perturb B2
    for (int i = 0; i < m; i++) {
      double eps = ((double)rand()) / RAND_MAX;
      B2[i] += eps;
    }

    // Device allocations
    double *d_A = NULL;
    double *d_B = NULL;
    int *d_Ipiv = NULL;
    int *d_info = NULL;
    double *d_work = NULL;
    int lwork = 0;

    cudaStat1 = cudaMalloc((void**)&d_A, sizeof(double)*lda*m);
    cudaStat2 = cudaMalloc((void**)&d_B, sizeof(double)*m);
    cudaStat3 = cudaMalloc((void**)&d_Ipiv, sizeof(int)*m);
    cudaStat4 = cudaMalloc((void**)&d_info, sizeof(int));
    assert(cudaSuccess == cudaStat1);
    assert(cudaSuccess == cudaStat2);
    assert(cudaSuccess == cudaStat3);
    assert(cudaSuccess == cudaStat4);

    cudaMemcpy(d_A, A, sizeof(double)*lda*m, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, sizeof(double)*m, cudaMemcpyHostToDevice);

    // Workspace
    status = cusolverDnDgetrf_bufferSize(
        cusolverH, m, m, d_A, lda, &lwork);
    assert(CUSOLVER_STATUS_SUCCESS == status);

    cudaMalloc((void**)&d_work, sizeof(double)*lwork);

    // Timing
    cudaEvent_t start1, stop1, start2, stop2;
    cudaEventCreate(&start1);
    cudaEventCreate(&stop1);
    cudaEventCreate(&start2);
    cudaEventCreate(&stop2);

    // -------------------------
    // FIRST SOLVE (LU + solve)
    // -------------------------
    cudaEventRecord(start1);

    if (pivot_on){
      status = cusolverDnDgetrf(
        cusolverH, m, m, d_A, lda,
        d_work, d_Ipiv, d_info);
    }else{
      status = cusolverDnDgetrf(
        cusolverH, m, m, d_A, lda,
        d_work, NULL, d_info);
    }

    cudaDeviceSynchronize();

    if (pivot_on){
      status = cusolverDnDgetrs(
        cusolverH, CUBLAS_OP_N, m, 1,
        d_A, lda, d_Ipiv,
        d_B, ldb, d_info);
    }else{
      status = cusolverDnDgetrs(
        cusolverH, CUBLAS_OP_N, m, 1,
        d_A, lda, NULL,
        d_B, ldb, d_info);
    }

    cudaDeviceSynchronize();

    cudaEventRecord(stop1);
    cudaEventSynchronize(stop1);

    float time1;
    cudaEventElapsedTime(&time1, start1, stop1);

    // -------------------------
    // SECOND SOLVE (reuse LU)
    // -------------------------
    cudaMemcpy(d_B, B2, sizeof(double)*m, cudaMemcpyHostToDevice);

    cudaEventRecord(start2);

    if (pivot_on){
      status = cusolverDnDgetrs(
        cusolverH, CUBLAS_OP_N, m, 1,
        d_A, lda, d_Ipiv,
        d_B, ldb, d_info);
    }else{
      status = cusolverDnDgetrs(
        cusolverH, CUBLAS_OP_N, m, 1,
        d_A, lda, NULL,
        d_B, ldb, d_info);
    }

    cudaDeviceSynchronize();

    cudaEventRecord(stop2);
    cudaEventSynchronize(stop2);

    float time2;
    cudaEventElapsedTime(&time2, start2, stop2);

    // Output
    printf("Time (LU + solve): %f ms\n", time1);
    printf("Time (solve only): %f ms\n", time2);

    // Copy result
    cudaMemcpy(X, d_B, sizeof(double)*m, cudaMemcpyDeviceToHost);

    // Cleanup
    free(A); free(B); free(B2); free(X); free(LU); free(Ipiv);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_Ipiv);
    cudaFree(d_info);
    cudaFree(d_work);

    cudaEventDestroy(start1);
    cudaEventDestroy(stop1);
    cudaEventDestroy(start2);
    cudaEventDestroy(stop2);
  }

  cusolverDnDestroy(cusolverH);
  cudaStreamDestroy(stream);
  cudaDeviceReset();

  return 0;
}
