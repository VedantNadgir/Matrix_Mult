#include <iostream>
#include <cstdlib>
#include <cassert>
#include <fstream>
#include <sstream>
#include <string>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
using namespace std;
//CUDA Kernel
__global__ void matrix_mult(float* A, float* B, float* C,int A_row, int A_col, int B_col){
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if(row < A_row && col < B_col){
        float sum = 0.0;
        for(int k=0;k<A_col;k++){
            sum+=A[row * A_col + k] * B[k * B_col + col];
        }
        C[row * B_col + col] = sum;
    }
}
//Host Code
//Func to load a file
bool loadMatrixFromFile(string filename, int rows, int cols, float* A){
    ifstream infile(filename);
    if(!infile.is_open()){
        cerr << "Failed to open file: " << filename << "\n";
        return false;
    }
    string line;
    int row=0;
    while(getline(infile, line) && row < rows){
        std::stringstream ss(line);
        float value;
        int col = 0;
        while(ss>>value){
            if(col>=cols){
                std::cerr << "Too many Columns:\n";
                return false;
            }
            A[row * cols + col] = value;
            col++;
        }
        if(col != cols){
            cerr << "Too few columns in row\n";
            return false;
        }
        row++;
    }
    return true;
}
//Func to write results to the file
bool saveMatrixToFile(const string& filename, float* matrix, int rows, int cols) {
    ofstream outfile(filename);
    if (!outfile.is_open()) {
        cerr << "Failed to open file for writing: " << filename << "\n";
        return false;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            outfile << matrix[i * cols + j];
            if (j < cols - 1) outfile << " ";
        }
        outfile << "\n";
    }

    outfile.close();
    return true;
}
int main(int argc, char *argv[]){
    if (argc != 6) {
        cerr << "Usage: ./matrix_mul A_rows A_cols B_cols A.txt B.txt\n";
        return 1;
    }

    int A_row = atoi(argv[1]);
    int A_col = atoi(argv[2]);
    int B_col = atoi(argv[3]);

    //Dynamic mem for the matrices
    float* A = new float[A_row * A_col];
    float* B = new float[A_col * B_col];
    float* C = new float[A_row * B_col];

    //Load Matrix A and B
    if(!loadMatrixFromFile(argv[4], A_row, A_col, A) || !loadMatrixFromFile(argv[5], A_col, B_col, B)) {
        std::cerr << "Error reading input files.\n";
        return 1;
    }
    //GPU device pointers
    float *d_A, *d_B, *d_C;
    int size_A = A_row * A_col * sizeof(float);
    int size_B = A_col * B_col * sizeof(float);
    int size_C = A_row * B_col * sizeof(float);

    // Allocate GPU memory
    cudaMalloc((void**)&d_A, size_A);
    cudaMalloc((void**)&d_B, size_B);
    cudaMalloc((void**)&d_C, size_C);

    // Copy A and B from host to device
    cudaMemcpy(d_A, A, size_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, size_B, cudaMemcpyHostToDevice);
    // Configure thread block and grid dimensions
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((B_col + threadsPerBlock.x - 1) / threadsPerBlock.x,
                (A_row + threadsPerBlock.y - 1) / threadsPerBlock.y);
    // Launch the kernel
    matrix_mult<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, A_row, A_col, B_col);
    // Wait for GPU to finish
    cudaDeviceSynchronize();
    // Copy result back to host
    cudaMemcpy(C, d_C, size_C, cudaMemcpyDeviceToHost);
    // Save result matrix C to result.txt
    if (!saveMatrixToFile("result.txt", C, A_row, B_col)) {
        cerr << "Failed to write result matrix.\n";
    }
    // Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    // Free host memory
    delete[] A;
    delete[] B;
    delete[] C;

    return 0;
}