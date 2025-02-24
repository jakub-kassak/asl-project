#include <stdlib.h>
#include <stdio.h>

int *create_matrix(int n) {
    return calloc(n*n, sizeof(int));
}

void init_matrix(int *mat, int n) {
    for (int i = 0; i < n; ++i) {
        for(int j = 0; j < n; ++j) {
            mat[i*n+j] = rand();
        }
    }
}

void mult(int *C, int *A, int *B, int n) {
    for (int i = 0; i < n; ++i) {
        for(int j = 0; j < n; ++j) {
            for(int k = 0; k < n; ++k) {
                C[i*n + j] += A[i*n + k] * B[k*n + j];
            }
        }
    }
}


void main() {
    int n = 2048;

    int *A = create_matrix(n);
    int *B = create_matrix(n);
    int *C = create_matrix(n);

    init_matrix(A, n);
    init_matrix(B, n);

    mult(C, A, B, n);
}