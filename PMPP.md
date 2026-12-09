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


Chapter 4  
Ex4-1. Consider the following CUDA kernel and the corresponding host function that calls it:
```cpp
01 __global__ void foo_kernel(int* a, int* b) {
02 unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
03   if(threadIdx.x < 40 || threadIdx.x >= 104) {
04     b[i] = a[i] + 1;
05   }
06   if(i%2 == 0) {
07     a[i] = b[i]*2;
08   }
09   for(unsigned int j = 0; j < 5 - (i%3); ++j) {
10     b[i] += j;
11   }
12 }
13 void foo(int* a_d, int* b_d) {
14   unsigned int N = 1024;
15   foo_kernel <<< (N + 128 - 1)/128, 128 >>>(a_d, b_d);
16 }
```
a. What is the number of warps per block? (128 / 32 = 4)  
b. What is the number of warps in the grid? (1028 / 128 * 4 = 32)  
c. For the statement on line 04:  
i. How many warps in the grid are active? (8 * 3 = 24)  
ii. How many warps in the grid are divergent? (8 * 2 = 16)  
iii. What is the SIMD efficiency (in %) of warp 0 of block 0? (32/32 = 100%)  
iv. What is the SIMD efficiency (in %) of warp 1 of block 0? (8/32 = 25%)  
v. What is the SIMD efficiency (in %) of warp 3 of block 0? (24/32 = 75%)  
d. For the statement on line 07:  
i. How many warps in the grid are active?  (8 * 4 = 32)  
ii. How many warps in the grid are divergent? (8 * 4 = 32)  
iii. What is the SIMD efficiency (in %) of warp 0 of block 0? (16/32 = 50%)  
e. For the loop on line 09:  
i. How many iterations have no divergence? (3, for j=0, 1, 2)  
ii. How many iterations have divergence? (2, for j=3, 4)  

Ex4-2. For a vector addition, assume that the vector length is 2000, each thread calculates one output element, and the 
thread block size is 512 threads. How many threads will be in the grid?  

The grid will contain 2048 threads. You need ⌈2000/512⌉ = 4 blocks, each with 512 threads. Of the 2048 threads launched, 
2000 compute output elements and the remaining 48 are skipped by a bounds check.

Ex4-3. For the previous question, how many warps do you expect to have divergence due to the boundary check on vector length?  

One warp diverges, assuming 32 threads per warp. The warp covering indices 1984–2015 has 16 threads that pass the `i < 2000` 
check and 16 that fail. Every other warp either passes or fails the check as a whole, so it does not diverge.

Ex4-4. Consider a hypothetical block with 8 threads executing a section of code before reaching a barrier. The threads 
require the following amount of time (in microseconds) to execute the sections: 2.0, 2.3, 3.0, 2.8, 2.4, 1.9, 2.6, 2.9 
and spend the rest of their time waiting for the barrier. What percentage of the threads’ total execution time is spent 
waiting for the barrier?  

About 17.08% of the threads’ total time is spent waiting at the barrier. The barrier releases when the slowest thread arrives at 
3.0μs. Each of the 8 threads therefore spends 3.0μs either executing or waiting, for a combined total of 24 thread-μs. The 
execution times add up to 19.9 thread-μs, leaving 24.0-19.9 = 4.1 thread-μs of waiting. The waiting percentage is 4.1/24.0 = 17.08%.

Ex4-5. A CUDA programmer says that if they launch a kernel with only 32 threads in each block, they can leave out the 
__syncthreads() instruction wherever barrier synchronization is needed. Do you think this is a good idea? Explain.  

No. A block of 32 threads fits in one warp, but being in the same warp is not a substitute for a barrier. Independent thread 
scheduling means you cannot assume that all lanes reach a given instruction together. For example, one lane might read shared 
memory before another lane has written the value it needs. Keep `__syncthreads()` where block-wide synchronization is needed. 
If only threads in a single warp need to synchronize, you can use `__syncwarp()` with a mask that names the participating lanes. 
It provides both synchronization and memory ordering among those lanes.  

Ex4-6. If a CUDA device’s SM (streaming multiprocessor) can take up to 1536 threads and up to 4 thread blocks. Which of 
the following block configuration would result in the most number of threads in the SM? (c)  
a. 128 threads per block  
b. 256 threads per block  
c. 512 threads per block  
d. 1024 threads per block  

Ex4-7. Assume a device that allows up to 64 blocks per SM and 2048 threads per SM. In­dicate which of the following 
assignments per SM is possible. In the cases where it is possible, indicate the occupancy level.  
a. 8 blocks with 128 threads each  (8 * 128 / 2048 = 50%)  
b. 16 blocks with 64 threads each  (16 * 64 / 2048 = 50%)  
c. 32 blocks with 32 threads each  (32 * 32 / 2048 = 50%)  
d. 64 blocks with 32 threads each  (64 * 32 / 2048 = 100%)  
e. 32 blocks with 64 threads each  (32 * 64 / 2048 = 100%)  

Ex4-8. Consider a GPU with the following hardware limits: 2048 threads/SM, 32 block­s/SM, and 64 K (65,536) registers/SM. 
For each of the following kernel character­istics, specify if the kernel can achieve full occupancy. If not, specify the 
limiting factor.  
a. The kernel uses 128 threads/block and 30 registers/thread.  
b. The kernel uses 32 threads/block and 29 registers/thread.  
c. The kernel uses 256 threads/block and 34 registers/thread.  

a. 100% occupancy. The 2048 / 128 = 16 blocks fit within the 32-block limit and use 2048 \* 30=61440 registers, below 65,536.  
b. 50% occupancy. The 32-block limit allows only 32 \* 32 = 1024 resident threads. 1024 / 2048 = 50%.  
c. 87.5% occupancy. Only 65536/256/34 = 7 blocks fit, 2048 - 256 \* 7 = 256 threads unsued. 256 \*7 / 2048 = 87.5%.  

Ex4-9. A student mentions that they were able to multiply two 1024×1024 matrices using a matrix multiplication kernel with 
32×32 thread blocks. The student is using a CUDA device that allows up to 512 threads per block and up to 8 blocks per SM.
The student further mentions that each thread in a thread block calculates one element of the result matrix. What would 
be your reaction and why?  

The student’s claim is inconsistent with the device limits. A 32×32 thread block contains 1024 threads, exceeding the device’s 
limit of 512 threads per block, so CUDA would reject the kernel launch. The limit of 8 blocks per SM applies to how many valid 
blocks can reside on an SM at once. It does not allow an oversized block to be split. To keep one thread per output element, 
the student could use 16×32 thread blocks (512 threads each) and a 64×32 grid of blocks to cover the 1024×1024 output.  


Chapter 5  
```cpp
#define TILE_WIDTH 16
__global__ void matrixMulKernel(float *A, float *B, float *C, int n, int w, int m)
{
  __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
  __shared__ float Nds[TILE_WIDTH][TILE_WIDTH];
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int row = blockIdx.y * TILE_WIDTH + ty;
  int col = blockIdx.x * TILE_WIDTH + tx;
  float sum = 0.0;
  for (int ph = 0; ph < (w + TILE_WIDTH - 1) / TILE_WIDTH; ++ph) {
    int c = ph * TILE_WIDTH + tx;
    int r = ph * TILE_WIDTH + ty;
    if (row < n && c < w) {
      Mds[ty][tx] = A[row * w + c];
    } else {
      Mds[ty][tx] = 0.0f;
    }
    if (r < w && col < m) {
      Nds[ty][tx] = B[r * w + col];
    } else {
      Nds[ty][tx] = 0.0f;
    }
    __syncthreads();
    for (int k = 0; k < TILE_WIDTH; ++k) {
      sum += Mds[ty][k] * Nds[k][tx];
    }
    __syncthreads();
  }
  if (row < n && col < m) {
    C[row * m + col] = sum;
  }
}

__global__ void matrixTransKernel(float* A, int m, int n)
{
  __shared__ float blockA[TILE_WIDTH][TILE_WIDTH];
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int row0 = blockIdx.y * TILE_WIDTH;
  int col0 = blockIdx.x * TILE_WIDTH;
  int row = row0 + ty;
  int col = col0 + tx;
  if (row < m && col < n) {
    blockA[ty][tx] = A[row * n + col];
  }
  __syncthreads();
  if (row < m && col < n && row0 + tx < m && col0 + ty < n) {
    A[row * n + col] = blockA[tx][ty];
  }
}
```

Ex5-1. Consider matrix addition. Can one use shared memory to reduce the global memory bandwidth consumption?  

No. In standard element-wise matrix addition, each thread computes $C_{i,j} = A_{i,j} + B_{i,j}$. It reads two input elements 
that no other thread needs and writes one unique output element. Since there is no data reuse across threads, staging the inputs 
in shared memory would not eliminate any global memory reads or writes. To use the available bandwidth efficiently, arrange 
for neighboring threads to access consecutive elements so their global memory accesses are coalesced.  

Ex5-2. Draw the equivalent of Fig. 5.7 for a 8×8 matrix multiplication with 2×2 tiling and 4×4 tiling. Verify that the 
reduction in global memory bandwidth is indeed proportional to the dimension size of the tiles.  

For $C = A \times B$, one thread blocks computes one tile of C, The diagrams below show the block computing the upper-left tile 
(`X`), Each digit marks an entire input tile and gives the phase in which the block loads it. In each phase, the block multiplies 
the two tiles with the same digit and accumulates the result into `X`.  
2×2 tiling: Each 8×8 matrix is a 4×4 grid of tiles. The block needs 4 phases.  
```text
       A                  B                  C
[ 0  1  2  3 ]     [ 0  ·  ·  · ]     [ X  ·  ·  · ]
[ ·  ·  ·  · ]     [ 1  ·  ·  · ]     [ ·  ·  ·  · ]
[ ·  ·  ·  · ]     [ 2  ·  ·  · ]     [ ·  ·  ·  · ]
[ ·  ·  ·  · ]     [ 3  ·  ·  · ]     [ ·  ·  ·  · ]
```
2×2 tiling: Each 8×8 matrix is a 2×2 grid of tiles. The block needs 2 phases.  
```text
    A             B             C
[ 0  1 ]       [ 0  · ]       [ X  · ]
[ ·  · ]       [ 1  · ]       [ ·  · ]
```
For any other output tile C_{i,j}, the pattern is the same: move across tile row i of A and down tile column j of B.  

Global-memory reads for the whole multiplication:  
1x1: Output blocks is 64, 8 phases per block, elements read per block per phase is 1+1 = 2, total elements read is 1024.  
2x2: Output blocks is 16, 4 phases per block, elements read per block per phase is 4+4 = 8, total elements read is 512.  
4x4: Output blocks is 4, 2 phases per block, elements read per block per phase is 16+16 = 32, total elements read is 256.  
With tile width T, each loaded element of A is reused across T output columns, and each loaded element of B is reused across 
T output rows. Thus 2x2 tiling requires half the untiled input-read bandwidth, and 4x4 tiling requires one quarter for the 
same computation rate. The reduction factor is the tile width $T$, not the tile area $T^2$. This comparison excludes the 64 
output writes, which are unchanged. 

Ex5-3. What type of incorrect execution behavior can happen if one forgot to use one or both __syncthreads() in the kernel 
of Fig. 5.9?  

In the tiled matrix multiplication kernel, the two `__syncthreads()` calls prevent different races on the shared-memory tiles:
Omit the first barrier (after loading the tiles): A thread may start computing before other threads have loaded the tile 
elements it needs. It may read uninitialized values or values left over from the previous iteration.
Omit the second barrier (after computing with the tiles): A faster thread may start loading the next tiles into shared memory 
while a slower thread is still reading the current tiles. The slower thread may then use values from the wrong tile.
Omitting either barrier can produce incorrect matrix entries. If both are omitted, both races are possible, and the results 
may vary with thread scheduling.

Ex5-4. Assuming capacity were not an issue for registers or shared memory, give one important reason why it would be valuable 
to use shared memory instead of registers to hold values fetched from global memory? Explain your answer.  

Shared memory lets threads in the same block reuse values that one thread fetched from global memory. Registers are private to 
each thread, so storing a value in a register does not make it directly available to other threads. With shared memory, one 
thread can load the value, and after synchronization, other threads in the block can read it without issuing their own 
global-memory loads. This reduces global-memory traffic even when register capacity is unlimited.

Ex5-5. For our tiled matrix-matrix multiplication kernel, if we use a 32x32 tile, what is the reduction of memory bandwidth 
usage for input matrices M and N?  

A 32×32 tile reduces global-memory reads for input matrices M and N by a factor of 32 compared with the untiled kernel. Each 
input element loaded into shared memory is reused by 32 threads, so the kernel uses 1/32 as much input read bandwidth for the 
same work - a 96.875% reduction.

Ex5-6. Assume that a CUDA kernel is launched with 1000 thread blocks each of which has 512 threads. If a variable is declared 
as a local variable in the kernel, how many versions of the variable will be created through the lifetime of the execution of 
the kernel?  

Each thread has its own instance of the local variable, so there are 1000 \* 512 = 512000 instances over the kernel’s execution. 
They do not all have to exist at the same time.  

Ex5-7. In the previous question, if a variable is declared as a shared memory variable, how many versions of the variable 
will be created through the lifetime of the execution of the kernel?  

One copy is created per thread block, so if kernel launches 1000 blocks, it creates 1000 copies over the lifetime of the kernel. 
All threads in a block share that block’s copy.

Ex5-8. Consider performing a matrix multiplication of two input matrices with dimensions N×N. How many times is each element 
in the input matrices requested from global memory when:  
a. There is no tiling? (N)  
b. Tiles of size TxT are used? (⌈N/T⌉)  

Ex5-9. A kernel performs 36 floating point operations and 7 32-bit global memory accesses per thread. For each of the following 
device properties, indicate whether this kernel is compute-bound or memory-bound.  
a. Peak FLOPS = 200 GFLOPS, Peak Memory Bandwidth = 100 GB/s. (memory-bound, 200 / 36 > 100 / 7 / 4)  
b. Peak FLOPS = 300 GFLOPS, Peak Memory Bandwidth = 250 GB/s. (compute-bound, 300 / 36 < 250 / 7 / 4)  

Ex5-10. To manipulate tiles, a new CUDA programmer has written the following device kernel which will transpose each tile in 
a matrix. The tiles are of size BLOCK_SIZE by BLOCK_SIZE, and each of the dimensions of matrix A is known to be a multiple 
of BLOCK_SIZE. The kernel invocation and code are shown below. BLOCK_WIDTH is known at compile-time and could be set anywhere 
from 1 to 20.  
```cpp
01 dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
02 dim3 gridDim(A_width/blockDim.x, A_height/blockDim.y);
03 BlockTranspose <<<gridDim, blockDim>>>(A, A_width, A_height);
04 __global__ void
05 BlockTranspose(float* A_elements, int A_width, int A_height)
06 {
07   __shared__ float blockA[BLOCK_SIZE][BLOCK_SIZE];
08   int baseIdx = blockIdx.x * BLOCK_SIZE + threadIdx.x;
09   baseIdx += (blockIdx.y * BLOCK_SIZE + threadIdx.y) * A_width;
10   blockA[threadIdx.y][threadIdx.x] = A_elements[baseIdx];
11   A_elements[baseIdx] = blockA[threadIdx.x][threadIdx.y];
12 }
```
a. Out of the possible range of values for BLOCK_SIZE, for what values of BLOCK_SIZE will this kernel function execute correctly 
on the device?  
b. If the code does not execute correctly for all BLOCK_SIZE values, what is the root cause of this incorrect execution behavior? 
Suggest a fix to the code to make it work for all BLOCK_SIZE values.  

a. Under the exercise’s implicit assumption that a 32-thread warp executes in lockstep, the expected answer is 1 through 5. The 
block has $B^2$ threads, so it fits in one warp for 1 ≤ B ≤ 5. At B = 6, the block already spans two warps. For portable CUDA 
correctness, however, only B = 1 is guaranteed without synchronization: even threads in the same warp should not rely on implicit 
lockstep to exchange data through shared memory.  
b. Thread `(x, y)` reads a shared-memory value written by thread `(y, x)`. Nothing between lines 10 and 11 guarantees that the 
writer has finished before the reader accesses that value. Insert a block-wide barrier between the lines:
```cpp
blockA[threadIdx.y][threadIdx.x] = A_elements[baseIdx];
__syncthreads();
A_elements[baseIdx] = blockA[threadIdx.x][threadIdx.y];
```
The barrier makes every tile write visible to every thread in the block before any transposed read, so the kernel works for 
all BLOCK_SIZE values.  

Ex5-11. Consider the following CUDA kernel and the corresponding host function that
calls it:
```cpp
01 __global__ void foo_kernel(float* a , float* b) {
02   unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
03   float x[4];
04   __shared__ float y_s;
05   __shared__ float b_s[128];
06   for(unsigned int j = 0; j < 4; ++j) {
07     x[j] = a[j*blockDim.x*gridDim.x + i];
08   }
09   if(threadIdx.x == 0) {
10     y_s = 7.4f;
11   }
12   b_s[threadIdx.x] = b[i];
13   __syncthreads();
14   b[i] = 2.5f*x[0] + 3.7f*x[1] + 6.3f*x[2] + 8.5f*x[3]
15     + y_s*b_s[threadIdx.x] + b_s[(threadIdx.x + 3)%128];
16 }
17 void foo(float* a_d , float* b_d) {
18   unsigned int N = 1024;
19   foo_kernel<<<(N + 128 - 1)/128, 128>>>(a_d , b_d);
20 }
```
a. How many versions of the variable i are there? (1024/128 \* 128 = 1024)  
b. How many versions of the array x[] are there? (1024/128 \* 128 = 1024)  
c. How many versions of the variable y_s are there? (1024/128 = 8)  
d. How many versions of the array b_s[] are there? (1024/128 = 8)  
e. What is the amount of shared memory used per block (in B)? ((1 + 128) \* 4 = 512 B)  
f. What is the floating point to global memory access ratio of the kernel (in OP/B)? (0.417 OP/B)  

Each thread performs 5 float multiplications and 5 float addtions. It reads 4 floats from a and 1 float from b, then 
write 1 float back to b, so OP/B is 10 / (6 \* 4) = 0.417.  

Ex5-12. Consider a GPU with the following hardware limits: 2048 threads/SM, 32 blocks/SM, 65536 registers/SM, and 96 KB of 
shared memory/SM. For each of the following kernel characteristics, specify if the kernel can achieve full occupancy. If not, 
specify the limiting factor.  
a. The kernel uses 64 threads/block, 27 registers/thread, and 4 KB of shared memory/block.  
b. The kernel uses 256 threads/block, 31 registers/thread, and 8 KB of shared memory/block.  

a. No — shared memory limits occupancy to 75%. Full occupancy requires 2048/64 = 32 blocks. Those blocks fit the 32-block 
limit and need only 2048\*27 = 55296 registers, but they need 32\*4=128 KB of shared memory. Only 96/4 = 24 blocks fit, giving 
24\*64 = 1536 active threads out of 2048.  
b. Yes — full occupancy is achievable. It requires 2048/256 = 8 blocks. Together they use 2048\*31 = 63488 registers and 
8\*8 = 64 KB of shared memory, both within the SM limits.  


Chapter 6  
Ex6-1. Consider the following CUDA kernel:
```cpp
01 __global__ void foo_kernel(float* a , float* b , float* c , float* d , float* e) {
02   unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
03   __shared__ float a_s[256];
04   __shared__ float bc_s[4*256];
05   a_s[threadIdx.x] = a[i];
06   for (unsigned int j = 0; j < 4; ++j) {
07     bc_s[j*256 + threadIdx.x] = b[j*blockDim.x*gridDim.x + i] + c[i*4 + j];
08   }
09   __syncthreads();
10   d[i + 8] = a_s[threadIdx.x];
11   e[i*8] = bc_s[threadIdx.x*4];
12 }
```
For each of the following memory accesses, specify whether they are coalesced, uncoalesced, or if coalescing is not applicable.
a. The access to array a of line 05 (coalesced)  
b. The access to array a_s of line 05 (not applicable)  
c. The access to array b of line 07 (coalesced)  
d. The access to array c of line 07 (uncoalesced, adjacent lanes read floats 4 elements apart)  
e. The access to array bc_s of line 07 (not applicable)  
f. The access to array a_s of line 10 (not applicable)  
g. The access to array d of line 10 (coalesced)  
h. The access to array bc_s of line 11 (not applicable)  
i. The access to array e of line 11 (uncoalesced, adjacent lanes write floats 8 elements apart)  

Ex6-2. Write a matrix multiplication kernel function that uses corner turning, corresponding to the design illustrated in 
Fig. 6.4.  

Corner turning is used to achieve coalesced global memory accesses during tiled matrix multiplication ($P = M \times N$) when 
matrix M is stored in row-major order and matrix N is stored in column-major order (with output P in row-major order). In 
column-major layout, elements in the same column and consecutive rows are stored adjacent to one another in global memory 
(`index = col * width + row`). If threads with consecutive threadIdx.x values load consecutive columns of N, their memory 
accesses are separated by a stride of `width`, resulting in uncoalesced accesses. Instead, we assign consecutive tx threads 
to read consecutive rows of N (`ph * TILE_WIDTH + tx`) within the same column (`bx * TILE_WIDTH + ty`). Because these elements 
are contiguous in column-major layout, the global memory read is fully coalesced. Each thread `(ty, tx)` writes its loaded 
element into transposed shared memory coordinates `Nds[tx][ty]` so that Nds ends up in standard row-major tile orientation. 
The inner dot-product loop can then proceed normally without modification.  
```cpp
#define TILE_WIDTH 16
__global__ void matrixMulCornerTurningKernel(float *M, float *N, float *P, int width)
{
  __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
  __shared__ float Nds[TILE_WIDTH][TILE_WIDTH+1];
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  float sum = 0.0f;
  for (int ph = 0; ph < (width + TILE_WIDTH - 1)/TILE_WIDTH; ++ph) {
    if (blockIdx.y * TILE_WIDTH + ty < width && ph * TILE_WIDTH + tx < width) {
      Mds[ty][tx] = M[(blockIdx.y * TILE_WIDTH + ty) * width + ph * TILE_WIDTH + tx];
    } else {
      Mds[ty][tx] = 0.0f;
    }
    // Load N tile with corner turning (column-major)
    if (ph * TILE_WIDTH + tx < width && blockIdx.x * TILE_WIDTH + ty < width) {
      Nds[tx][ty] = N[(blockIdx.x * TILE_WIDTH + ty) * width + ph * TILE_WIDTH + tx];
    } else {
      Nds[tx][ty] = 0.0f;
    }
    __syncthreads();
    for (int k = 0; k < TILE_WIDTH; ++k) {
      sum += Mds[ty][k] * Nds[k][tx];
    }
    __syncthreads();
  }
  if (blockIdx.y * TILE_WIDTH + ty < width && blockIdx.x * TILE_WIDTH + tx < width) {
    P[(blockIdx.y * TILE_WIDTH + ty) * width + blockIdx.x * TILE_WIDTH + tx] = sum;
  }
}
```

Ex6-3. For tiled matrix multiplication in Chapter 5, out of the possible range of values for BLOCK_SIZE, for what values of 
BLOCK_SIZE will the kernel completely avoid uncoalesced accesses to global memory? (You need to consider only square blocks.)  

Out of the possible range of values for a square thread block, BLOCK_SIZE = 32 is the only value that completely avoids 
uncoalesced accesses to global memory (assuming matrix widths are multiples of 32 and properly aligned). The maximum number of 
threads per block is 1024. Because we are considering only square blocks BLOCK_SIZE $\times$ BLOCK_SIZE, we must have 
$1 \le BLOCK_SIZE \le 32$. In the Chapter 5 tiled matrix multiplication kernel (assuming single-precision floats in row-major 
layout), a thread with `(tx, ty)` = `(threadIdx.x, threadIdx.y)` accesses global memory at:  

* Matrix $M$: `M[Row * Width + (ph * BLOCK_SIZE + tx)]` (where `Row = by * BLOCK_SIZE + ty`)  
* Matrix $N$: `N[(ph * BLOCK_SIZE + ty) * Width + Col]` (where `Col = bx * BLOCK_SIZE + tx`)  
* Matrix $P$: `P[Row * Width + Col]`  

In all three accesses, threads with the same ty and consecutive tx values access consecutive elements in global memory. 
Meanwhile, threads in a 2D block are linearized into 32-thread warps according to: $tid = ty \times BLOCK_SIZE + tx$. For a 
warp's global memory request to be completely coalesced into a single 128-byte DRAM burst/cache-line transaction (32 threads 
$\times$ 4 bytes), all 32 threads in the warp must access a single contiguous 32-element segment of memory. This requires 
BLOCK_SIZE to be a multiple of the warp size (32).  
If BLOCK_SIZE = 32 (Fully Coalesced): Each block has $32 \times 32 = 1024$ threads. Every warp corresponds to one full row 
of the thread block (constant ty, while tx ranges from 0 to 31). Consequently, all 32 threads in every warp access 32 
consecutive memory addresses when loading M, loading N, and storing P.  
If BLOCK_SIZE < 32 (Partially Uncoalesced): A 32-thread warp spans multiple rows of the thread block (multiple values of 
ty). For example, if BLOCK_SIZE = 16, a warp consists of 16 threads with `ty = 0` and 16 threads with `ty = 1`. Those two 
half-warps access two different rows of the matrix separated by Width elements in memory, splitting the warp's access across 
non-contiguous memory locations and requiring multiple memory transactions. (If BLOCK_SIZE is not a divisor of 32, warps also 
cross row boundaries mid-warp, causing misaligned accesses as well.)  
If BLOCK_SIZE > 32 (Invalid): The next multiple of 32 is 64, which would require $64 \times 64 = 4096$ threads per 
block—exceeding the hardware limit of 1024 threads per block.  

Ex6-4. Implement a vector addition kernel that uses vector loads and handles the boundary conditions correctly.  

In CUDA, float4 lets each thread load four consecutive float values from each input. Use the vector path only when all four 
elements are in bounds; otherwise, add the remaining elements one at a time.  
```cpp
__global__ void add_vectors(float* a, float* b, float* c, size_t n)
{
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int i = tid * 4;
  if (i < n) {
    if (i < n-3) {
      float4 x4 = *(float4 *)(a + i);
      float4 y4 = *(float4 *)(b + i);
      *(float4 *)(c + i) = make_float4(x4.x + y4.x, x4.y + y4.y, x4.z + y4.z, x4.w + y4.w);
    } else {
      for (int j = i; j < i; ++j) {
        c[j] = a[j] + b[j];
      }
    }
  }
}

constexpr unsigned threads = 256;
const size_t groups = (n + 3)/4;
add_vector<<<(groups + threads - 1)/threads, threads>>>(a, b, c, n);
```
The float4 accesses require a, b, and c to be 16-byte aligned. Base pointers from `cudaMalloc` satisfy this, and i is always 
a multiple of four floats, so each vector access preserves that alignment.

Ex6-5. Consider the following shared memory array and access to the array by a block with one warp (32 threads):  
```cpp
__shared__ float a[1024];
a[threadIdx.x*stride] = ...;
```
Assume 32 shared-memory banks and 4-byte floats and a[0] is placed in bank 0. For each of the following values of stride, 
specify the banks accessed by the warp and the number of bank conflicts on each bank (if any):  
a. stride = 32  (access bank 0, extra 31 conflicts)  
b. stride = 31  (access bank 0~31, 0 conflict)  
c. stride = 24  (access bank 0, 8, 16, 24, extra 7 conflicts)  
d. stride = 16  (access bank 0, 16, extra 15 conflicts)  
e. stride = 12  (access bank 0, 4, 8, 12, 16, 20, 24, 28, extra 3 conflicts)  
f. stride = 8  (access bank 0, 8, 16, 24, extra 7 conflicts)  
g. stride = 7  (access bank 0~31, 0 conflict)  
