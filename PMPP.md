Chapter 2  
```cpp
__global__ void vecAddKernel(float *A, float *B, float *C, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    C[i] = A[i] + B[i];
  }
}

void vecAdd(float *A, float *B, float *C, int n)
{
  float *A_d, *B_d, *C_d;
  int sz = n * sizeof(float);
  cudaMalloc((void **)&A_d, sz);
  cudaMalloc((void **)&B_d, sz);
  cudaMalloc((void **)&C_d, sz);
  cudaMemcpy(A_d, A, sz, cudaMemcpyHostToDevice);
  cudaMemcpy(B_d, B, sz, cudaMemcpyHostToDeivce);
  vecAddKernel<<<(n+255)/256, 256>>>(A_d, B_d, C_d, n);
  cudaMemcpy(C, C_d, sz, cudaMemcpyDeviceToHost);
  cudaFree(A_d);
  cudaFree(B_d);
  cudaFree(C_d);
}
```

Ex2-1. If we want to use each thread in a grid to calculate one output element of a vector addition, what would be the 
expression for mapping the thread/block indices to the data index (i) in our kernel function? (c)  
a. i=threadIdx.x + threadIdx.y;  
b. i=blockIdx.x + threadIdx.x;  
c. i=blockIdx.x*blockDim.x + threadIdx.x;  
d. i=blockIdx.x * threadIdx.x;  

Ex2-2. Assume that we want to use each thread to calculate two adjacent elements of a vector addition. What would be the 
expression for mapping the thread/block indices to the data index (i) of the first element to be processed by a thread? (c)  
a. i=blockIdx.x*blockDim.x + threadIdx.x +2;  
b. i=blockIdx.x*threadIdx.x*2;  
c. i=(blockIdx.x*blockDim.x + threadIdx.x)*2;  
d. i=blockIdx.x*blockDim.x*2 + threadIdx.x;  

Ex2-3. We want to use each thread to calculate two elements of a vector addition. Each thread block process 2\*blockDim.x 
consecutive elements that form two sections. All threads in each block will first process a section first, each processing 
one el­ement. They will then all move to the next section, each processing one element. Assume that variable i should be 
the index for the first element to be processed by a thread. What would be the expression for mapping the thread/block 
indices to data index of the first element? (d)  
a. i=blockIdx.x*blockDim.x + threadIdx.x +2;   
b. i=blockIdx.x*threadIdx.x*2;  
c. i=(blockIdx.x*blockDim.x + threadIdx.x)*2;   
d. i=blockIdx.x*blockDim.x*2 + threadIdx.x;  

Ex2-4. For a vector addition, assume that the vector length is 8000, each thread cal­culates one output element, and the 
thread block size is 1024 threads. The pro­grammer configures the kernel call to have a minimal number of thread blocks 
to cover all output elements. How many threads will be in the grid? (c)  
a. 8000  
b. 8196  
c. 8192  
d. 8200  

Ex2-5. If we want to allocate an array of v integer elements in CUDA device global memory, what would be an appropriate 
expression for the second argument of the call to cudaMalloc? (d)  
a. n  
b. v  
c. n * sizeof(int)  
d. v * sizeof(int)  

Ex2-6. If we want to allocate an array of n floating-point elements and have a floating­ point pointer variable A_d to 
point to the allocated memory, what would be an appropriate expression for the first argument of the cudaMalloc call? (d)  
a. n  
b. (void *) A_d  
c. *A_d  
d. (void **) &A_d  

Ex2-7. If we want to copy 3000 bytes of data from host array A_h (A_h is a pointer to element 0 of the source array) 
to device array A_d (A_d is a pointer to element 0 of the destination array), what would be an appropriate API call 
for this data copy in CUDA? (c)  
a. cudaMemcpy(3000, A_h, A_d, cudaMemcpyHostToDevice);  
b. cudaMemcpy(A_h, A_d, 3000, cudaMemcpyDeviceToHost);  
c. cudaMemcpy(A_d, A_h, 3000, cudaMemcpyHostToDevice);  
d. cudaMemcpy(3000, A_d, A_h, cudaMemcpyHostToDevice);  

Ex2-8. How would one declare a variable err that can appropriately receive the returned value of a CUDA API call? (c)  
a. int err;  
b. cudaError err;  
c. cudaError_t err;  
d. cudaSuccess_t err;  

Ex2-9. Consider the CUDA kernel and the corresponding host function that calls it in Fig. 2.15.  
```cpp
01 __global__ void foo_kernel(float *a, float *b, unsigned int N) {
02   unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
03   if (i < N) {
04     b[i] = 2.7f * a[i] - 4.3f;
05   }
06 }
07 void foo(float *a_d, float *b_d) {
08   unsigned int N = 200000;
09   foo_kernel<<<(N+128-1)/128, 128>>>(a_d, b_d, N);
10 }
```
a. What is the number of threads per block? (128)  
b. What is the number of threads in the grid? (200064)  
c. What is the number of blocks in the grid? (1563)  
d. What is the number of threads that execute the code on line 02? (200064)   
e. What is the number of threads that execute the code on line 04? (200000)  

Ex2-10. A new CUDA programmer is frustrated with CUDA. He has been complaining that CUDA is very tedious: he had to 
declare many functions that he plans to execute on both the host and the device twice, once as a host function and 
once as a device function. How would you help this new programmer?

Declare and define each shared function once, using both `__host__` and `__device__`, e.g.
```cuda
__host__ __device__ int square(int x) { return x * x; }
```
The CUDA compiler generates a CPU version and a GPU version from the same definition. Host code can call the CPU version, 
and kernels or other device functions can call the GPU version. The function body must compile for both targets, so it 
cannot unconditionally call a host-only or device-only function.  

Chapter 3  
```cpp
__global__ void colortoGrayscaleConversion(uint8_t *pout, uint8_t *pin, int width, int height)
{
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < height && col < width) {
    int grayOffset = row * width + col;
    int rgbOffset = grawOffset * CHANNELS;
    uint8_t r = pin[rgbOffset];
    uint8_t g = pin[rgbOffset + 1];
    uint8_t b = pin[rgbOffset + 2];
    pout[grayOffset] = (uint8_t)(0.21f * r + 0.71f * g + 0.07f * b);
  }
}

__global__ void blurKernel(uint8_t *in, uint8_t *out, int w, int h)
{
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y + blockDim.y + threadIdx.y;
  if (row < h && col < w) {
    int pixVal = 0;
    int pixels = 0;
    for (int blurRow = -BLUR_SIZE; blurRow <= BLUR_SIZE; ++blurRow) {
      for (int blurCol = -BLUR_SIZE; blurCol <= BLUR_SIZE; ++blurCol) {
        int curRow = row + blurRow;
        int curCol = col + blurCol;
        if (curRow >= 0 && curRow < h && curCol >= 0 && curCol < w) {
          pixVal += in[curRow * w + curCol];
          ++pixels;
        }
      }
    }
    out[row  * w + col] = (uint8_t)((float)pixVal / pixels);
  }
}

__global__ void MatrixMulKernel(float *A, float *B, float *C, int width)
{
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < width && col < width) {
    float sum = 0.0;
    for (int k = 0; k < width; ++k) {
      sum += A[row * width + k] * B[k * width + col];
    }
    C[row * width + col] = sum;
  }
}
```

Ex3-1. In this chapter, we implemented a matrix multiplication kernel that has each thread produce one output matrix 
element. In this question, you will implement different matrix-matrix multiplication kernels and compare them.  
a. Write a kernel that has each thread produce one output matrix row. Fill in the execution configuration parameters 
for the design.  
b. Write a kernel that has each thread to produce one output matrix column. Fill in the execution configuration 
parameters for the design.  
c. Analyze the pros and cons of each kernel design above.  

Assume row-major storage and the product $C_{m,n} = A_{m,w} \times B_{w,n}$. For square matrices, set `m = n = w`  
a. A thread's global index selects its row. The thread loops over all n columns, computing one dot product per column.
```cpp
__global__  void matMulRow(const float *A, const float *B, float *C, int m, int w, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m)
    return;
  for (int j = 0; j < n; ++j) {
    float sum = 0.0f;
    for (int k = 0; k < w; ++k) {
      sum += A[i * w + k] * B[k * n + j];
    }
    C[i * n + j] = sum;
  }
}

matMulRow<<<(m + threads - 1)/threads, threads>>>(A, B, C, m, w, n);
```
b. The global index now selects a column. The thread loops over all m rows.
```cpp
__global__  void matMulCol(const float *A, const float *B, float *C, int m, int w, int n)
{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  for (int i = 0; i < m; ++i) {
    float sum = 0.0f;
    for (int k = 0; k < w; ++k) {
      sum += A[i * w + k] * B[k * n + j];
    }
    C[i * n + j] = sum;
  }
}

matMulCol<<<(n + threads - 1)/threads, threads>>>(A, B, C, m, w, n);
```
c. Both kernels perform the same total arithmetic and need no synchronization: each output element has exactly one writer. 
They differ in available parallelism and in the addresses accessed across a warp at the same instruction.  
For the one row per thread kernel, there are m useful threads, and each computes n outputs. It offers more threads than 
the column design for a tall matric. Each thread reuses its row of A, and all lanes request the same B element at a given 
`j, k`. However, neighbouring lanes reads A with stride w and write C with stride n, so those accesses are generally poorly 
coalesced.  
For the one column per thread kernel, there are n useful threads, and each computes computes m outputs. It offers more 
threads for a wide matric. At a given `i, k`, all lanes request the same A element, while neighbouring lanes read adjacent 
B elements. They also write adjacent C elements, so the B reads and C writes are coalesced.  
For square, row-major matrices, the column kernel generally has better access pattern. Both designs, however, expose only 
width useful threads rather than the width * width threads of the one-element-per-thread kernel. That reduces parallelsim 
can leave the GPU underutilized. 

Ex3-2. A matrix-vector multiplication takes an input matrix B and a vector c and pro­duces one output vector a. Each element 
of the output vector a is the dot product of one row of the input matrix B and c, i.e., $a_{i} = \sum_{j} B_{i,j} \times c_{j}$. 
For simplic­ity, we will only handle square matrices whose elements are single precision floating-point number. Write a 
matrix-vector multiplication kernel and the host stub function that can be called with four parameters: pointer to the output 
vector a, pointer to the input matrix B, pointer to the input vector c, and the number of elements in each dimension N. Use 
one thread to calculate an output vector element.

The host stub below assumes `a`, `B`, and `c` are host pointers and that `B` is stored in row-major order.
```cpp
__global__ void matVecKernel(float *a, float *B, float *c, int N)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) {
    return;
  }
  float sum = 0;
  for (int j = 0; j < N; ++j) {
    sum += B[i * N + j] * c[j];
  }
  a[i] = sum;
}

cudaError_t matVec(float *a, float *B, float *c, int N)
{
  size_t vectorBytes = N *sizeof(float);
  size_t matrixBytes = vectorBytes * N;
  const int threads = 256;
  float *a_d = nullptr, B_d = nullptr, c_d = nullptr;
  cudaMalloc(&a_d, vectorBytes);
  cudaMalloc(&B_d, matrixBytes);
  cudaMalloc(&c_d, vectorBytes);
  cudaMemcpy(B_d, B, matrixBytes, cudaMemcpyHostToDevice);
  cudaMemcpy(c_d, c, vectorBytes, cudaMemcpyHostToDevice);
  matVecKernel<<<(N + threads - 1) / threads, threads>>>(a_d, B_d, c_d, N);
  cudaError_t err = cudaGetLastError();
  if (err == cudaSuccess) {
    cduaMemcpy(a, a_d, vectorBytes, cudaMemcpyDeviceToHost);
  }
  cudaFree(c_d);
  cudaFree(B_d);
  cudaFree(a_d);
  return err;
}
```

Ex3-3. Consider the following CUDA kernel and the corresponding host function that calls it:
```cpp
01 __global__ void foo_kernel(float* a, float* b, unsigned int M, unsigned int N) {
02   unsigned int row = blockIdx.y*blockDim.y + threadIdx.y;
03   unsigned int col = blockIdx.x*blockDim.x + threadIdx.x;
04   if(row < M && col < N) {
05     b[row*N + col] = a[row*N + col]/2.1f + 4.8f;
06   }
07 }
08 void foo(float* a_d, float* b_d) {
09   unsigned int M = 150;
10   unsigned int N = 300;
11   dim3 bd(16, 32);
12   dim3 gd((N - 1)/16 + 1, (M - 1)/32 + 1);
13   foo_kernel <<< gd, bd >>>(a_d, b_d, M, N);
14 }
```
a. What is the number of threads per block? (512)  
b. What is the number of threads in the grid? (48640)  
c. What is the number of blocks in the grid? (95)  
d. What is the number of threads that execute the code on line 05? (45000)  

Ex3-4. Consider a two-dimensional matrix with a width of 400 and a height of 500. The matrix is stored as a one-dimensional 
array. Specify the array index of the matrix element at row 20 and column 10:  
a. If the matrix is stored in row major order.  
b. If the matrix is stored in column major order.  

Assuming zero-based indexing for the rows, columns, and array:  
a. Row-major order: the index is 20 \* 400 + 10 = 8010.  
b. Column-major order: the index is 10 \* 500 + 20 = 5020.  

Ex3-5. Consider a three-dimensional tensor with a width of 400, a height of 500, and a depth of 300. The tensor is stored 
as a one-dimensional array in row major order. Specify the array index of the tensor element at x = 10, y = 20, and z = 5?  

Assuming zero-based indexing for the width, height and depth, the index is (5 \* 500 + 20) \* 400 + 10 = 1008010.  
 