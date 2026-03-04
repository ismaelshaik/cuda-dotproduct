#include <iostream>
#include <random>
#include <chrono>
#include <omp.h>
#include <cuda_runtime.h>

#define N 10000000

__global__ void dotProductKernel(double *A, double *B, double *partial, int n)
{
    __shared__ double cache[256];

    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int cacheIndex = threadIdx.x;

    double temp = 0;

    while (tid < n)
    {
        temp += A[tid] * B[tid];
        tid += blockDim.x * gridDim.x;
    }

    cache[cacheIndex] = temp;
    __syncthreads();

    int i = blockDim.x / 2;

    while (i != 0)
    {
        if (cacheIndex < i)
            cache[cacheIndex] += cache[cacheIndex + i];

        __syncthreads();
        i /= 2;
    }

    if (cacheIndex == 0)
        partial[blockIdx.x] = cache[0];
}

double dotProductOMP(double *A, double *B)
{
    double sum = 0;

#pragma omp parallel for reduction(+:sum)
    for (long i = 0; i < N; i++)
    {
        sum += A[i] * B[i];
    }

    return sum;
}

double dotProductCUDA(double *A, double *B)
{
    double *d_A, *d_B, *d_partial;
    double *h_partial;

    int threads = 256;
    int blocks = 256;

    h_partial = (double*)malloc(blocks * sizeof(double));

    cudaMalloc(&d_A, N * sizeof(double));
    cudaMalloc(&d_B, N * sizeof(double));
    cudaMalloc(&d_partial, blocks * sizeof(double));

    cudaMemcpy(d_A, A, N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, N * sizeof(double), cudaMemcpyHostToDevice);

    dotProductKernel<<<blocks, threads>>>(d_A, d_B, d_partial, N);

    cudaMemcpy(h_partial, d_partial, blocks * sizeof(double), cudaMemcpyDeviceToHost);

    double sum = 0;

    for (int i = 0; i < blocks; i++)
        sum += h_partial[i];

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_partial);

    return sum;
}

int main()
{
    double *A = new double[N];
    double *B = new double[N];

    std::mt19937 gen(42);
    std::uniform_real_distribution<> dis(0, 1);

    for (long i = 0; i < N; i++)
    {
        A[i] = dis(gen);
        B[i] = dis(gen);
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    double c = dotProductOMP(A, B);
    auto t1 = std::chrono::high_resolution_clock::now();
    double d = dotProductCUDA(A, B);
    auto t2 = std::chrono::high_resolution_clock::now();

    double ompTime = std::chrono::duration<double>(t1 - t0).count();
    double cudaTime = std::chrono::duration<double>(t2 - t1).count();

    std::cout << "OpenMP Result: " << c << std::endl;
    std::cout << "CUDA Result: " << d << std::endl;

    std::cout << "OpenMP Time: " << ompTime << " sec\n";
    std::cout << "CUDA Time: " << cudaTime << " sec\n";

    std::cout << "Speedup: " << ompTime / cudaTime << std::endl;

    delete[] A;
    delete[] B;

    return 0;
}
