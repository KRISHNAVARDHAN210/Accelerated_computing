#include<stdio.h>
#include<math.h>
#include<omp.h>

double f(double x)
{
	return acos( cos(x)/(1.0 +2.0 * cos(x)));
}
int main(int argc, char *argv[]){

	if (argc < 2) {
        printf("Usage: %s <N>\n", argv[0]);
        return 1;
    }
	double a = 0.0;
	double b = M_PI/2.0;

	long long N;
	sscanf(argv[1], "%lld", &N);
	if (N % 2 != 0) {
        printf("N must be even for Simpson's rule.\n");
        return 1;
    }
	double h = (b-a)/N;

	double perfect = (5.0 * M_PI * M_PI) / 24.0;
	printf ("Threads time Error \n");
	int max_threads = omp_get_max_threads();
	//for (int threads = 1; threads<=max_threads;threads *=2){
		int threads = 1;
		omp_set_num_threads(threads);
		//int threads = 1;
		double start_time = omp_get_wtime();

		double sum = 0.0;
		#pragma omp parallel for reduction(+:sum)
		for (long long j =1; j<=N/2;j++){
			double x0 = a + (2*j - 2) * h;
			double x1 = a + (2*j - 1) * h;
			double x2 = a + (2 *j) *h;
			sum += f(x0) + 4.0*f(x1) + f(x2);
			printf("%f %f %f %f \n",sum, f(x0) ,4*f(x1),f(x2));
		}
		double final_sum = (h/3.0) * sum;
		double end_time = omp_get_wtime();
		double run_time = end_time - start_time;
	      	double error = fabs(final_sum - perfect);	

		printf("%d %f %e\n", threads,run_time,error);
	//}
}
