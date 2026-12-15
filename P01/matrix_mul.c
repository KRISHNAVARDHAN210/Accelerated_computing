#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

#define ORDER 1024
#define TOL 1.1102230246251568E-16


int main(int argc, char *argv[]){
	int M,N,P,i,j,k;
	double *A, *B, *C,start_time,end_time;

	M = ORDER;
	N = ORDER;
	P = ORDER;

	A = (double *)malloc(M * N * sizeof(double));
	B = (double *)malloc(N * P * sizeof(double));
	C = (double *)malloc(M * P * sizeof(double));

	for (i = 0;i<M;i++){
		for (j =0;j<N;j++){
			*(A + (i*N+j)) = 1.0;	
		}
	}
	for (i = 0; i<N;i++){
		for(j= 0;j<P;j++){
			*(B + (i*P+j)) = 2.0;
		}
	}
	for (i =0;i<M;i++){
		for (j = 0;j<P;j++){
			*(C + (i*P+j)) = 0.0;
		}
	}

	start_time = omp_get_wtime();
	for (i =0;i<M;i++){
		for (j=0;j<P;j++){
			double tmp = 0.0;
			for (k =0;k<N;k++){
				tmp += *(A +(i*N+k)) * *(B +(k*P+j));	
			}
			*(C + (i*P+j)) = tmp;
		}
	}
	double cval = (double)N * 1.0 * 2.0;
	end_time = omp_get_wtime();
	double run_time = end_time - start_time;
	double mflops = (2.0 * (double)M * (double)N * (double)P) / (1000000.0 * run_time);
	printf("Serial time: %f \n |  %f MFLOPS\n", run_time,mflops);
	double errsq = 0.0;
        for (i = 0; i < M; i++){
                for (j = 0; j < P; j++){
                        double err = *(C + (i*P + j)) - cval;
                        errsq += err * err;
                }
        }
        if (errsq >= TOL)
                printf("Errors in multiplication (serial): %e\n", errsq);
        else
                printf("No errors (serial)\n");

	int t;
        
	double tmp;

	for(t=1;t<=128;t*=2){
		omp_set_num_threads(t);

		for(i = 0;i<M*P;i++){
			C[i] = 0.0;
		}
		start_time = omp_get_wtime();
		#pragma omp parallel for private(i,j,k,tmp)
		for (i=0;i<M;i++){
			for(j = 0;j<P;j++){
				tmp = 0.0;
				for(k = 0;k<N;k++){
					tmp += *(A + (i*N +k)) * *(B +(k*P+j));
				}
				*(C + (i*P + j)) = tmp;
			}
		}
		end_time = omp_get_wtime();
		double run_time = end_time - start_time;
		double mflops = (2.0 * (double)M * (double)N * (double)P) / (1000000.0 * run_time);
		errsq = 0.0;
                for (i = 0; i < M; i++){
                        for (j = 0; j < P; j++){
                                double err = *(C + (i*P + j)) - cval;
                                errsq += err * err;
                        }
                }
		printf("%d %f %f %.16e\n", t, run_time, mflops, errsq);
	}
	free(A);
	free(B);
	free(C);
	return 0;
}	


