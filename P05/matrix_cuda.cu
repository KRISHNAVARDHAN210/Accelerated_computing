#include<stdio.h>
#include<stdlib.h>
#include<cuda_runtime.h>

#define TILE_WIDTH 16

__global__ void matrixMultiply(float *A, float *B, float *C, int m, int p, int n){
	int row = blockIdx.y * blockDim.y + threadIdx.y;
	int col = blockIdx.x * blockDim.x + threadIdx.x;

	if (row < m && col <n){
		float value = 0.0;
		for (int k =0; k<p; k++){
			value += A[row *p +k] * B[k *n + col];
		}
		C[row *n + col] = value;
	}
}

__global__ void matrixTiledMultiply(float *A, float *B, float *C, int m, int p, int n){
	__shared__ float tileA[TILE_WIDTH][TILE_WIDTH];
	 __shared__ float tileB[TILE_WIDTH][TILE_WIDTH];

	 int row = blockIdx.y * blockDim.y + threadIdx.y;
         int col = blockIdx.x * blockDim.x + threadIdx.x;

	 float value = 0.0;

	 int num_tiles = (p + TILE_WIDTH -1)/ TILE_WIDTH;

	 for(int t  = 0; t < num_tiles; t++){
	 
	 if (row < m && (t * TILE_WIDTH + threadIdx.x) < p)
	     tileA[threadIdx.y][threadIdx.x] = A[row* p + t * TILE_WIDTH + threadIdx.x];
	 else
	 tileA[threadIdx.y][threadIdx.x] = 0.0;

	 if (col < n && (t * TILE_WIDTH + threadIdx.y) < p)
            tileB[threadIdx.y][threadIdx.x] =
                B[(t * TILE_WIDTH + threadIdx.y) * n + col];
        else
            tileB[threadIdx.y][threadIdx.x] = 0.0;

	__syncthreads();

	for(int k = 0 ; k< TILE_WIDTH; k++)
		value += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];

	__syncthreads();
	 
	 }

	 if (row < m && col < n)
		 C[row * n + col] = value;
}

void matrix (float * data, int size){
	for (int i = 0; i < size; i++)
		data[i] = (float)(rand() % 100);
}

void test(int m , int n, int p){
	size_t sizeA = m * p * sizeof(float);
	size_t sizeB = p * n * sizeof(float);
	size_t sizeC = m * n * sizeof(float);

	float *hA = (float*)malloc(sizeA);
	float *hB = (float*)malloc(sizeB);
	float *hC = (float*)malloc(sizeC);

	matrix(hA, m * p);
	matrix(hB, p * n);

	float *dA, *dB, *dC;
	cudaMalloc(&dA, sizeA);
	cudaMalloc(&dB, sizeB);
	cudaMalloc(&dC, sizeC);

	cudaMemcpy(dA, hA, sizeA,cudaMemcpyHostToDevice);
	cudaMemcpy(dB, hB, sizeB,cudaMemcpyHostToDevice);

	dim3 dimBlock(TILE_WIDTH, TILE_WIDTH);
	dim3 dimGrid((n + TILE_WIDTH -1) / TILE_WIDTH,( m + TILE_WIDTH -1) / TILE_WIDTH);

	cudaEvent_t start, stop;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);

	float matrix_time  = 0.0;
	float matrix_tile_time  = 0.0;
	
	cudaEventRecord(start);
	matrixMultiply<<<dimGrid, dimBlock>>>(dA,dB,dC, m ,p, n);
	cudaEventRecord(stop);

	cudaEventSynchronize(stop);
	cudaEventElapsedTime(&matrix_time,start, stop);

	cudaEventRecord(start);
	matrixTiledMultiply<<<dimGrid, dimBlock>>>(dA,dB,dC, m ,p, n);
        cudaEventRecord(stop);

	cudaEventSynchronize(stop);
        cudaEventElapsedTime(&matrix_tile_time,start, stop);

	printf("%d, %.4f,%.4f \n", m, matrix_time, matrix_tile_time);

	cudaMemcpy(hC, dC, sizeC, cudaMemcpyDeviceToHost);

	cudaFree(dA);
	cudaFree(dB);
	cudaFree(dC);

	free(hA);
	free(hB);
	free(hC);

	cudaEventDestroy(start);
	cudaEventDestroy(stop);
}

int main(){
	printf("N, matrix_time, matrix_tiled_time \n");

	for(int p = 5; p <= 13 ; p++){
		int N = 1 << p;
		test(N,N,N);
	}
	return 0;
}
