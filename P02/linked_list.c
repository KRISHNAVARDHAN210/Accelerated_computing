#include<stdio.h>
#include<stdlib.h>
#include<math.h>
#include<omp.h>

typedef struct Node{
	int value;
	struct Node *next;
	struct Node *prev;
	omp_lock_t lock;
} Node;

Node *head = NULL;
Node *p , *prev;
Node *newNode;
int value, k;

omp_lock_t lock;

int main(){
	for (int i =0; i<=16; i++){
		int N = (int)pow(2,i);
		head = NULL;

		double start_time = omp_get_wtime();

		for (int j =0; j<N;j++){
			int value = rand() % 100;

			Node *newNode = (Node *)calloc(1, sizeof(Node));
			newNode->value = value;

			Node *p = head;
			Node *prev = NULL;

			while(p && p->value < value){
				prev = p;
				p = p->next;
			}
			newNode->next = p;
			newNode->prev = prev;

			if (prev)
				prev->next = newNode;
			else
				head = newNode;

			if (p)
				p->prev = newNode;
		}
		double end_time = omp_get_wtime();
		double serial_time = end_time - start_time;
		printf("%d, 1, %f\n", N, serial_time);
	}
	omp_init_lock(&lock);

	int max_threads = omp_get_max_threads();

	for(int t =2;t<=max_threads;t*=2){
		omp_set_num_threads(t);
		for (int i =0; i<=16; i++){
			int N = (int)pow(2,i);
			head = NULL;

			double start_time = omp_get_wtime();

			#pragma omp parallel for private(value, newNode, p, prev)
			for (int j =0 ; j< N; j++){
				value = rand() % 100;
				newNode = (Node *)calloc(1, sizeof(Node));
				newNode->value = value;

				omp_set_lock(&lock);
				p = head;
				prev = NULL;

				while(p && p->value < value){
					prev = p;
					p = p->next;
				}
				newNode->next = p;
				newNode->prev = prev;

				if(prev)
					prev->next = newNode;
				else
					head = newNode;

				if(p)
					p->prev = newNode;

				omp_unset_lock(&lock);
			}
		        double end_time = omp_get_wtime();
	       		double parallel_time = end_time - start_time;
 			printf("%d, %d, %f\n", N, t, parallel_time);			
		}	
	
	}
	omp_destroy_lock(&lock);
	return 0;
}
