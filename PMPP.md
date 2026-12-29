Chapter 2  
```cpp
__global__ void vecAddKernel(float *A, float *B, float *C, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  C[i] = A[i] + B[i];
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
__global__ void colortoGrayscaleConversion(uint8_t *in, uint8_t *out, int width, int height)
{
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= height || col >= width) return;
  int grayOffset = row * width + col;
  uint8_t r = in[grayOffset * 3];
  uint8_t g = in[grayOffset * 3 + 1];
  uint8_t b = in[grayOffset * 3 + 2];
  out[grayOffset] = (uint8_t)(0.21f * r + 0.71f * g + 0.07f * b);
}


#define BLUR_SIZE 2

__global__ void blurKernel(uint8_t *in, uint8_t *out, int m, int n)
{
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y + blockDim.y + threadIdx.y;
  if (row >= m || col >= n) return;
  int sum = 0;
  int cnt = 0;
  for (int i = -BLUR_SIZE; i <= BLUR_SIZE; ++i) {
    if (row + i < 0 || row + i >= m) continue;
    for (int j = -BLUR_SIZE; j <= BLUR_SIZE; ++j) {
      if (col + j < 0 || col + j >= n) continue;
      sum += in[(row + i) * n + col + j];
      ++cnt;
    }
  }
  out[row  * w + col] = (uint8_t)((float)sum / cnt);
}


__global__ void MatrixMulKernel(float *A, float *B, float *C, int m, int w, int n)
{
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= m || col >= n) return;
  float sum = 0.0;
  for (int k = 0; k < w; ++k) {
    sum += A[row * w + k] * B[k * w + col];
  }
  C[row * w + col] = sum;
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
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= m) return;
  for (int i = 0; i < n; ++i) {
    float sum = 0.0f;
    for (int j = 0; j < w; ++j) {
      sum += A[tid * w + j] * B[j * n + i];
    }
    C[tid * n + i] = sum;
  }
}

const int threads = 32;
matMulRow<<<(m + threads - 1)/threads, threads>>>(A, B, C, m, w, n);
```
b. The global index now selects a column. The thread loops over all m rows.
```cpp
__global__  void matMulCol(const float *A, const float *B, float *C, int m, int w, int n)
{
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  for (int i = 0; i < m; ++i) {
    float sum = 0.0f;
    for (int j = 0; j < w; ++j) {
      sum += A[i * w + j] * B[j * n + tid];
    }
    C[i * n + tid] = sum;
  }
}

const int threads = 32;
matMulCol<<<(n + threads - 1)/threads, threads>>>(A, B, C, m, w, n);
```
c. Both kernels perform the same total arithmetic and need no synchronization: each output element has exactly one writer. 
They differ in available parallelism and in the addresses accessed across a warp at the same instruction.  
For the one row per thread kernel, there are m useful threads, and each computes n outputs. It offers more threads than 
the column design for a tall matric. Each thread reuses its row of A, and all lanes request the same B element at a given 
`j, i`. However, neighbouring lanes reads A with stride w and write C with stride n, so those accesses are generally poorly 
coalesced.  
For the one column per thread kernel, there are n useful threads, and each computes computes m outputs. It offers more 
threads for a wide matric. At a given `i, j`, all lanes request the same A element, while neighbouring lanes read adjacent 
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
__global__ void matVecKernel(float *a, float *B, float *c, int n)
{
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  float sum = 0;
  for (int i = 0; i < n; ++i) {
    sum += B[tid * n + i] * c[i];
  }
  a[tid] = sum;
}

cudaError_t matVec(float *a, float *B, float *c, int n)
{
  size_t vectorBytes = n *sizeof(float);
  size_t matrixBytes = vectorBytes * n;
  const int threads = 256;
  float *a_d = nullptr, B_d = nullptr, c_d = nullptr;
  cudaMalloc(&a_d, vectorBytes);
  cudaMalloc(&B_d, matrixBytes);
  cudaMalloc(&c_d, vectorBytes);
  cudaMemcpy(B_d, B, matrixBytes, cudaMemcpyHostToDevice);
  cudaMemcpy(c_d, c, vectorBytes, cudaMemcpyHostToDevice);
  matVecKernel<<<(n + threads - 1) / threads, threads>>>(a_d, B_d, c_d, n);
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
02   unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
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

__global__ void matrixMulKernel(float *A, float *B, float *C, int m, int w, int n)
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
    if (row < m && c < w) {
      Mds[ty][tx] = A[row * w + c];
    } else {
      Mds[ty][tx] = 0.0f;
    }
    if (r < w && col < n) {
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
  if (row < m && col < n) {
    C[row * n + col] = sum;
  }
}

dim3 dimBlock(TILE_WIDTH, TILE_WIDTH, 1);
dim3 dimGrid((n  + TILE_WIDTH - 1) / TILE_WIDTH, (m + TILE_WIDTH - 1) / TILE_WIDTH, 1);
matrixMulKernel<<<dimGrid, dimBlock>>>(A_d, B_d, C_d, m, w, n);


__global__ void matrixTransKernel(float* A, int width)
{
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= width * (width - 1)/2) return;
  int row = tid / width;
  int col = tid % width;
  if (col <= row) {
    row = n - 2 - row;
    col = n - 1 - col;
  }
  float tmp = A[row * width + col];
  A[row * width + col] = A[col * width + row];
  A[col * width + row] = tmp;
}

size_t total = width * (width - 1) / 2; //width >= 2
matrixTransKernel<<<(total + threads - 1)/threads, threads>>>(A, width);


#define TILE_DIM 16

__global__ void matrixTiledTransKernel(float* A, int width)
{
  __shared__ float tileA[TILE_DIM][TILE_DIM+1];
  __shared__ float tileB[TILE_DIM][TILE_DIM+1];
  int n = (width + TILE_DIM - 1) / TILE_DIM + 1;
  int row = blockIdx.x / n;
  int col = blockIdx.x % n;
  if (col <= row) {
    row = n - 2 - row;
    col = n - 1 - col;
  }
  --col;
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  bool diagonal = (row == col);
  int rowA = row * TILE_DIM + ty;
  int colA = col * TILE_DIM + tx;
  int rowB = col * TILE_DIM + ty;
  int colB = row * TILE_DIM + tx;
  if (rowA < width && colA < width) {
    tileA[ty][tx] = A[rowA * width + colA];
  }
  if (!diagonal && rowB < width && colB < width) {
    tileB[ty][tx] = A[rowB * width + colB];
  }
  __syncthreads();
  if (rowB < width && colB < width) {
    A[rowB * width + colB] = tileA[tx][ty];
  }
  if (!diagonal && rowA < width && colA < width) {
    A[rowA * width + colA] = tileB[tx][ty];
  }
}

int numTiles = (width + TILE_DIM - 1) / TILE_DIM; //width >= 2
dim3 threads(TILE_DIM, TILE_DIM, 1);
matrixTiledTransKernel<<<numTiles * (numTiles + 1)/2, threads>>>(A, width);


__device__ size_t transposeIndex(int idx, int m, int n)
{
  return (idx % n) * m + idx / n;
}

__global__ void matrixTransKernel(float* A, int m, int n)
{
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int total = m * n;
  if (tid >= total) return;
  int next = transposeIndex(tid, m, n);
  if (next == tid) return;
  while (next > tid) {
    next = tranposeIndex(next, m, n);
  }
  if (next < tid) return;
  //now next == tid, and rotate the entir cycle
  float tmp = A[tid];
  int current = tid;
  do {
    next = transposeIndex(current, m, n);
    float val = A[next];
    A[next] = tmp;
    tmp = val;
    current = next;
  } while (current != tid);
}

matrixmatrixTransKernel<<<(m*n + threads - 1)/threads, threads>>>(A, m, n);


constexpr int BLOCK_SIZE = 256;

__global__ void RowPermutation1(float* A, int M, int N, int b)
{
  extern __shared__ float buffer[];
  int row = blockIdx.x;
  int tid = threadIdx.x;
  float* rowPtr = A + row * N;
  // Global memory -> permuted shared memory
  for (int j = tid; j < N; j += blockDim.x) {
    int k = (M * j + row + j / b) % N;
    buffer[k] = rowPtr[j];
  }
  __syncthreads();
  // Shared memory -> global memory
  for (int j = tid; j < N; j += blockDim.x) {
    rowPtr[j] = buffer[j];
  }
}

template<int TILE_W>
__global__ void ColumnPermutation(float* A, int M, int N, int a)
{
  extern __shared__ float tile[];
  int tid = threadIdx.x;
  int colStart = blockIdx.x * TILE_W;
  int tileElements = M * TILE_W;
  for (int p = tid; p < tileElements; p += blockDim.x) {
    int row = p / TILE_W;
    int x   = p % TILE_W;
    int col = colStart + x;
    if (col < N) {
      tile[p] = A[row * N + col];
    }
  }
  __syncthreads();
  // Column permutation
  for (int p = tid; p < tileElements; p += blockDim.x) {
    int row = p / TILE_W;
    int x   = p % TILE_W;
    int col = colStart + x;
    if (col < N) {
      int shift = row / a;
      int c = col - shift;
      if (c < 0)
        c += N;
      int srcRow = (row * N + c) % M;
      A[row * N + col] = tile[srcRow * TILE_W + x];
    }
  }
}

__global__ void RowPermutation2(float* A, int M, int N, int a)
{
  extern __shared__ float buffer[];
  int row = blockIdx.x;
  int tid = threadIdx.x;
  float* rowPtr = A + row * N;
  int shift = row / a;
  for (int j = tid; j < N; j += blockDim.x) {
    buffer[j] = rowPtr[j];
  }
  __syncthreads();
  // Cyclic rotation
  for (int j = tid; j < N; j += blockDim.x) {
    int srcCol = j + shift;
    if (srcCol >= N)
      srcCol -= N;
    rowPtr[j] = buffer[srcCol];
  }
}

template<int TILE_W>
__global__ void LaunchColumnPermutation(float* A, int M, int N, int a)
{
  int blocks = (N + TILE_W - 1) / TILE_W;
  size_t sharedBytes = M * TILE_W * sizeof(float);
  ColumnPermutation<TILE_W><<<blocks, BLOCK_SIZE, sharedBytes>>>(A, M, N, a);
}

__global__ cudaError_t TransposeInPlace(float* A, int M, int N)
{
  if (M == 1 || N == 1)
    return cudaSuccess;
  int g = std::gcd(M, N);
  int a = M / g;
  int b = N / g;
  // Get default per-block shared-memory limit
  int device;
  int sharedLimit;
  cudaError_t err = cudaGetDevice(&device);
  err = cudaDeviceGetAttribute(&sharedLimit, cudaDevAttrMaxSharedMemoryPerBlock, device);
  size_t maxElements = sharedLimit / sizeof(float);
  // This implementation needs at least one complete row and column to fit.
  if (N > maxElements || M > maxElements) {
    return cudaErrorNotSupported;
  }
  int tileW = 32;
  while (tileW > 1 && (M * tileW > maxElements || tileW > N)) {
    tileW /= 2;
  }
  size_t rowSharedBytes = N * sizeof(float);
  // Stage 1: Row permutation
  RowPermutation1<<<M, BLOCK_SIZE, rowSharedBytes>>>(A, M, N, b);
  err = cudaGetLastError();
  if (err != cudaSuccess)
    return err;
  // Stage 2: Column permutation
  switch (tileW) {
  case 32:
    LaunchColumnPermutation<32>(A, M, N, a);
    break;
  case 16:
    LaunchColumnPermutation<16>(A, M, N, a);
    break;
  case 8:
    LaunchColumnPermutation<8>(A, M, N, a);
    break;
  case 4:
    LaunchColumnPermutation<4>(A, M, N, a);
    break;
  case 2:
    LaunchColumnPermutation<2>(A, M, N, a);
    break;
  default:
    LaunchColumnPermutation<1>(A, M, N, a);
  }
  err = cudaGetLastError();
  if (err != cudaSuccess)
    return err;
  // Stage 3: Final row permutation
  if (g > 1) {
    RowPermutation2<<<M, BLOCK_SIZE, rowSharedBytes>>>(A, M, N, a);
    err = cudaGetLastError();
  }
  return err;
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
14   b[i] = 2.5f*x[0] + 3.7f*x[1] + 6.3f*x[2] + 8.5f*x[3] + y_s*b_s[threadIdx.x] + b_s[(threadIdx.x + 3)%128];
15 }
16 void foo(float* a_d , float* b_d) {
17   unsigned int N = 1024;
18   foo_kernel<<<(N + 128 - 1)/128, 128>>>(a_d , b_d);
19 }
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

// N is column-major matrix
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

dim3 dimBlock(TILE_WIDTH, TILE_WIDTH, 1);
dim3 dimGrid((width  + TILE_WIDTH - 1) / TILE_WIDTH, (width + TILE_WIDTH - 1) / TILE_WIDTH, 1);

matrixMulCornerTurningKernel<<<dimGrid, dimBlock>>>(M_d, N_d, P_d, width);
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


Chapter 7  
```cpp
#define FILTER_RADIUS 2
#define TILE_DIM 32
#define OUT_TILE_DIM (TILE_DIM - 2 * FILTER_RADIUS)

__constant__ float F[2*FILTER_RADIUS + 1][2*FILTER_RADIUS + 1];

__global__ void convolution_2D_kernel(float* N, float* F, float *P, int r, int width, int height)
{
  int outX = blockIdx.x * blockDim.x + threadIdx.x;
  int outY = blockIdx.y * blockDim.y + threadIdx.y;
  if (outX >= width || outY >= height) return;
  int d = 2 * r + 1;
  float sum = 0.0f;
  for (int i = 0; i < d; ++i) {
    int inY = outY - r + i;
    if (inY < 0 || inY >= height) continue;
    for (int j = 0; j < d; ++j) {
      int inX = outX - r + i;
      if (inX < 0 || inX >= width) continue;
      sum += F[i * d + j] * N[inY * width + inX];
    }
  }
  P[outY * width + outX] = sum;
}

__global__ void convolution_2D_kernel(float* N, float* P, int width, int height)
{
  int outX = blockIdx.x * blockDim.x + threadIdx.x;
  int outY = blockIdx.y * blockDim.y + threadIdx.y;
  if (outX >= width || outY >= height) return;
  float sum = 0.0f;
  for (int i = 0; i < 2 * FILTER_RADIUS + 1; ++i) {
    int inY = outY - FILTER_RADIUS + i;
    if (inY < 0 || inY >= height) continue;
    for (int j = 0; j < 2 * FILTER_RADIUS + 1; ++j) {
      int inX = outX - FILTER_RADIUS + j;
      if (inX < 0 || inX >= width) continue;
      sum += F[i][j] * N[inY * width + inX];
    }
  }
  P[outY * width + outX] = sum;
}

__global__ void convolution_tiled_2D_kernel(float* N, float* P, int width, int height)
{
  int col = blockIdx.x * OUT_TILE_DIM + threadIdx.x - FILTER_RADIUS;
  int row = blockIdx.y * OUT_TILE_DIM + threadIdx.y - FILTER_RADIUS;
  __shared__ float N_s[TILE_DIM][TILE_DIM];
  for (row >= 0 && row < height && col >= 0 && col < width) {
    N_s[threadIdx.y][threadidx.x] = N[row * width + col];
  } else {
    N_s[threadIdx.y][threadIdx.x] = 0.0;
  }
  __syncthreads();
  if (col >= 0 && col < width && row >=0 && row < height) {
    if (threadIdx.x - FILTER_RADIUS >= 0 && threadIdx.x - FILTER_RADIUS < OUT_TILE_DIM && 
      threadIdx.y - FILTER_RADIUS >= 0 && threadIdx.y - FILTER_RADIUS < OUT_TILE_DIM) {
      float sum = 0.0f;
      for (int i = 0; i < 2 * FILTER_RADIUS + 1; ++i) {
        for (int j = 0; j < 2 * FILTER_RADIUS + 1; ++j) {
          sum += F[i][j] * N_s[threadIdx.y - FILTER_RADIUS + i][threadIdx.x - FILTER_RADIUS + j];
        }
      }
      P[row * width + col] = sum;
    }
  }
}

dim3 dimBlock(TILE_DIM, TILE_DIM, 1);
dim3 dimGrid((width  + OUT_TILE_DIM - 1) / OUT_TILE_DIM, (height + OUT_TILE_DIM - 1) / OUT_TILE_DIM, 1);

convolution_tiled_2D_kernel<<<dimGrid, dimBlock>>>(N_d, P_d, width, height);

__global__ void convolution_tiled_2D_kernel(float* N, float* P, int width, int height)
{
  int col = blockIdx.x * TILE_DIM + threadIdx.x;
  int row = blockIdx.y * TILE_DIM + threadIdx.y;
  __shared__ float N_s[TILE_DIM][TILE_DIM];
  if (row < height && col < width) {
    N_s[threadIdx.y][threadIdx.x] = N[row * width + col];
  } else {
    N_s[threadIdx.y][threadIdx.x] = 0.0f;
  }
  __syncthreads();
  if (col < width && row < width) {
    float sum = 0.0f;
    for (int i = 0; i < 2 * FILTER_RADIUS + 1; ++i) {
      for (int j = 0; j < 2 * FILTER_RADIUS + 1; ++j) {
        if (threadIdx.x - FILTER_RADIUS + j >= 0 && threadIdx.x - FILTER_RADIUS + j < TILE_DIM &&
          threadIdx.y - FILTER_RADIUS + i >= 0 && threadIdx.y - FILTER_RADIUS + i < TILE_DIM) {
          sum += F[i][j] * N_s[threadIdx.y + i][threadIdx.x + j];
        } else {
          if (row - FILTER_RADIUS + i >= 0 && row -FILTER_RADIUS + i < height && 
            col - FILTER_RADIUS + j >= 0 && col - FILTER_RADIUS + j < width) {
            sum += F[i][j] * N[(row - FILTER_RADIUS + i) * width + col - FILTER_RADIUS + j];
          }
        }
      }
    }
    P[row * width + col] = sum;
  }
}

dim3 dimBlock(TILE_DIM, TILE_DIM, 1);
dim3 dimGrid((width  + TILE_DIM - 1) / TILE_DIM, (height + TILE_DIM - 1) / TILE_DIM, 1);

convolution_tiled_2D_kernel<<<dimGrid, dimBlock>>>(N_d, P_d, width, height);
```

Ex7-1. Calculate the y[0] value in Fig. 7.3.  

Centering the filter at x[0] and using zero padding on the left gives the input window {0,0,8,2,5}. Thus,
$y[0] = 1*0 + 3*0 + 5*8 + 3*2 + 1*5 = 51$

Ex7-2. Consider performing a 1D convolution on array N = {4, 1, 3, 2, 3} with filter F = {2, 1, 4}. What is the resulting 
output array?  

With zero padding at both ends and the filter applied left to right as given, the output is {8, 21, 13, 20, 7}.  

Ex7-3. What do you think the following 1D convolution filters are doing?  
a. [0, 1, 0]
b. [0, 0, 1]  
c. [1, 0, 0]  
d. [−1/2 , 0, 1/2]  
e. [1/3, 1/3, 1/3]  

a. Leaves the signal unchanged.  
b. Shifting the signal one sample left.  
c. Shifting the signal one sample right.  
d. Estimates the local slope: positive for a rise, negative for a fall.  
e. Smooths the signal with a three-sample moving average.  

Ex7-4. Consider performing a 1D convolution on an array of size N with a filter of size M:  
a. How many ghost cells are there in total?  
b. How many multiplications are performed if ghost cells are treated as multiplications (by 0)?  
c. How many multiplications are performed if ghost cells are not treated as multiplications?  

Assume a centered filter of odd size M ≤ N, with zero-padding so the convolution produces N outputs.  
a. $M - 1$ distinct ghost cells: (M-1)/2 on each end of the array.  
b. $N \times M$ multiplications if products with ghost cells are counted: each of the N outputs uses all M filter taps.  
c. $N \times M - (M^2 - 1)/4$ multiplications if those products are skipped. 

Ex7-5. Consider performing a 2D convolution on a square matrix of size N × N with a square filter of size M × M:  
a. How many ghost cells are there in total?  
b. How many multiplications are performed if ghost cells are treated as multiplications (by 0)?  
c. How many multiplications are performed if ghost cells are not treated as multiplications?  

Assume a centered filter of odd size M ≤ N, with zero-padding so the convolution produces N × N outputs.  
a. $(M + 2N - 1)(M - 1)$ distinct ghost cells: the padded matrix has side length N+M-1, so the ghost cell is $(N+M-1)^2 - N^2$   
b. $(N \times M)^2$ multiplications if products with ghost cells are counted: each of the $N^2$ outputs uses all $M^2$ 
filter taps.  
c. $(N \times M - (M^2-1)/4)^2$ multiplications if those products are skipped.  

Ex7-6. Consider performing a 2D convolution on a rectangular matrix of size $N_1 \times N_2$ with a rectangular filter of size 
$M_1 \times M_2$:  
a. How many ghost cells are there in total?  
b. How many multiplications are performed if ghost cells are treated as multiplications (by 0)?  
c. How many multiplications are performed if ghost cells are not treated as multiplications?  

Assume the input is $N_1 \times N_2$, the filter is $M_1 \times M_2$, and the convolution produces one output per input cell 
using zero padding. For a centered, odd-sized filter, let $r_i=(M_i-1)/2$ be its radius in dimension i, and assume $M_i \le N_i$.  
a. Padding adds $r_i$ cells on each side in dimension i, so the ghost-cell count is the padded area minus the input area:
$(N_1 + 2r_1)(N_2 + 2r_2) - N_1 \times N_2 = N_1(M_2 - 1) + N_2(M_1 - 1) + (M_1 - 1)(M_2 - 1)$.  
b. Each of the $N_1 \times N_2$ outputs uses all $M_1 \times M_2$ filter entries, so total multiplication is 
$N_1 \times M_1 \times N_2 \times M_2$.  
c. There are $N_i \times M_i$ output-position/filter-offset pairs. Each end contributes $r_i(r_i + 1)/2$ out-of-bounds pairs, 
leaving \(N_iM_i-r_i(r_i+1)\) valid pairs. A 2D multiplication is valid when both coordinates are in bounds, so the count is
$(N_1 \times M_1 - (M_1^2 - 1)/4)(N_2 \times M_2 - (M_2^2 - 1)/4)$.  

Ex7-7. Consider performing a 2D tiled convolution with the kernel shown in Fig. 7.12 on an array of size N × N with a filter of 
size M × M using an output tile of size T × T.  
a. How many thread blocks are needed?  
b. How many threads are needed per block?  
c. How much shared memory is needed per block?  
d. Repeat the same questions if you were using the kernel in Fig. 7.15.  

a. Thread blocks is $⌈N/T⌉^2$. For an N × N output, each block covers a T × T tile, with a partial tile at the edge if needed.  
b. Threads per block is $(T+M-1)^2$. The kernel uses one thread per input-tile element. To compute T adjacent outputs along 
one dimension, the block needs T+M-1 inputs along that dimension, including the halo.  
c. Shared memory per block is $(T+M-1)^2$ input elements, or $4(T+M-1)^2$ bytes for 32-bit floats. The filter is in constant 
memory, so it does not count toward shared memory.  
d. Thread blocks is $⌈N/T⌉^2$. Each block covers one T × T output tile including any partial edge tile.  
   Threads per block is $T^2$. The block launches one thread per output tile position, even for partial edge tiles.  
   Shared memory per block is $T^2$ floats, or $4T^2$ bytes. The kernel stores only the T × T input tile in shared memory. It 
   reads in-bounds halo elements from global memory and keeps the M × M filter in constant memory, so M does not affect the 
   shared-memory requirement.  

Ex7-8. Revise the 2D kernel in Fig. 7.7 to perform 3D convolution.  

```cpp
__global__ void convolution_3D_kernel(float* N, float* F, float* P, int r, int width, int height, int depth)
{
  int outX = blockIdx.x * blockDim.x + threadIdx.x;
  int outY = blockIdx.y * blockDim.y + threadIdx.y;
  int outZ = blockIdx.z * blockDim.z + threadIdx.z;
  if (outX >= width || outY >= height || outZ >= depth) return;
  const int d = 2 * r + 1;
  float sum = 0.0f;
  for (int i = 0; i < d; ++i) {
    int inZ = outZ - r + i;
    if (inZ < 0 || inZ >= depth) continue;
    for (int j = 0; j < d; ++j) {
      int inY = outY - r + j;
      if (inY < 0 || inY >= height) continue;
      for (int k = 0; k < d; ++k) {
        int inX = outX - r + k;
        if (inX < 0 || inX >= width) continue;
        sum += F[(i * d + j) * d + k] * N[(inZ * height + inY) * width + inX];
      }
    }
  }
  P[(outZ * height + outY) * width + outX] = sum;
}
```

Ex7-9. Revise the 2D kernel in Fig. 7.9 to perform 3D convolution.  

```cpp
#define FILTER_RADIUS 2

__constant__ float F[2*FILTER_RADIUS + 1][2*FILTER_RADIUS + 1][2*FILTER_RADIUS + 1];

__global__ void convolution_3D_kernel(float* N, float* P, int width, int height, int depth)
{
  int outX = blockIdx.x * blockDim.x + threadIdx.x;
  int outY = blockIdx.y * blockDim.y + threadIdx.y;
  int outZ = blockIdx.z * blockDim.z + threadIdx.z;
  if (outX >= width || outY >= height || outZ >= depth) return;
  float sum = 0.0f;
  for (int i = 0; i < 2 * FILTER_RADIUS + 1; ++i) {
    int inZ = outZ - FILTER_RADIUS + i;
    if (inZ < 0 || inZ >= depth) continue;
    for (int j = 0; j < 2 * FILTER_RADIUS + 1; ++j) {
      int inY = outY - FILTER_RADIUS + j;
      if (inY < 0 || inY >= height) continue;
      for (int k = 0; k < 2 * FILTER_RADIUS + 1; ++k) {
        int inX = outX - FILTER_RADIUS + k;
        if (inX < 0 || inX >= width) continue;
        sum += F[i][j][k] * N[(inZ * height + inY) * width + inX];
      }
    }
  }
  P[(outZ * height + outY) * width + outX] = sum;
}
```

Ex7-10. Revise the tiled 2D kernel in Fig. 7.12 and Fig. 7.15 to perform 3D convolution.  

For a 3D input of dimensions `width × height × depth`, the convolution is 
$P[z][y][x] = \sum_{k=-r}^{r} \sum_{j=-r}^{r} \sum_{i=-r}^{r} N[z+k][y+j][x+i]\, F[k+r][j+r][i+r]$ 
where r is the filter radius. Zero padding is used at the boundaries.  
a. Revised Fig. 7.12 — Tiled 3D convolution with halo cells  
In this approach, the input tile includes halo cells. All threads participate in loading the input tile into shared memory, 
but only threads corresponding to the output tile perform convolution.  
```cpp
#define FILTER_RADIUS 2
#define FILTER_DIM (2 * FILTER_RADIUS + 1)
#define TILE_DIM 8
#define OUT_TILE_DIM (TILE_DIM - 2 * FILTER_RADIUS)

__constant__ float F[FILTER_DIM][FILTER_DIM][FILTER_DIM];

__global__ void convolution_tiled_3D_kernel(float* N, float* P, int width, int height, int depth)
{
  int col = blockIdx.x * OUT_TILE_DIM + threadIdx.x - FILTER_RADIUS;
  int row = blockIdx.y * OUT_TILE_DIM + threadIdx.y - FILTER_RADIUS;
  int layer = blockIdx.z * OUT_TILE_DIM + threadIdx.z - FILTER_RADIUS;
  __shared__ float N_s[TILE_DIM][TILE_DIM][TILE_DIM];
  if (col >= 0 && col < width && row >= 0 && row < height && layer >= 0 && layer < depth) {
    N_s[threadIdx.z][threadIdx.y][threadIdx.x] = N[(layer * height + row) * width + col];
  } else {
    N_s[threadIdx.z][threadIdx.y][threadIdx.x] = 0.0f;
  }
  __syncthreads();
  if (threadIdx.x - FILTER_RADIUS >= 0 && threadIdx.x - FILTER_RADIUS < OUT_TILE_DIM && 
    threadIdx.y - FILTER_RADIUS >= 0 && threadIdx.y - FILTER_RADIUS < OUT_TILE_DIM && 
    threadIdx.z - FILTER_RADIUS >= 0 && threadIdx.z - FILTER_RADIUS < OUT_TILE_DIM) {
    if (col >= 0 && col < width && row >= 0 && row < height && layer >= 0 && layer < depth) {
      float sum = 0.0f;
      for (int i = 0; i < FILTER_DIM; ++i) {
        for (int j = 0; j < FILTER_DIM; ++j) {
          for (int k = 0; k < FILTER_DIM; ++k) {
            sum += F[i][j][k] * N_s[threadIdx.z - FILTER_RADIUS + i][threadIdx.y - FILTER_RADIUS + j][threadIdx.x - FILTER_RADIUS + k];
          }
        }
      }
      P[(layer * height + row) * width + col] = sum;
    }
  }
}

dim3 dimBlock(TILE_DIM, TILE_DIM, TILE_DIM);
dim3 dimGrid((width  + OUT_TILE_DIM - 1) / OUT_TILE_DIM, (height + OUT_TILE_DIM - 1) / OUT_TILE_DIM, (depth  + OUT_TILE_DIM - 1) / OUT_TILE_DIM);

convolution_tiled_3D_kernel<<<dimGrid, dimBlock>>>(N_d, P_d, width, height, depth);
```

b. Revised Fig. 7.15 — Tiled 3D convolution with cached halo cells  
In this approach, the input and output tiles have the same dimensions. Halo cells are not explicitly loaded into shared memory. 
Instead, they are accessed through global memory, potentially benefiting from L2 cache reuse between neighboring blocks. The 
filter definitions and constant memory declaration from the previous kernel are reused.
```cpp
#define TILE_DIM 8

__global__ void convolution_tiled_3D_kernel(float *N, float *P, int width, int height, int depth)
{
  int col = blockIdx.x * TILE_DIM + threadIdx.x;
  int row = blockIdx.y * TILE_DIM + threadIdx.y;
  int layer = blockIdx.z * TILE_DIM + threadIdx.z;
  __shared__ float N_s[TILE_DIM][TILE_DIM][TILE_DIM];
  if (col < width && row < height && layer < depth) {
    N_s[threadIdx.z][threadIdx.y][threadIdx.x] = N[(layer * height + row) * width + col];
  } else {
    N_s[threadIdx.z][threadIdx.y][threadIdx.x] = 0.0f;
  }
  __syncthreads();
  if (col < width && row < height && layer < depth) {
    float sum = 0.0f;
    for (int i = 0; i < FILTER_DIM; ++i) {
      for (int j = 0; j < FILTER_DIM; ++j) {
        for (int k = 0; k < FILTER_DIM; ++k) {
          if (threadIdx.x - FILTER_RADIUS + k >= 0 && threadIdx.x - FILTER_RADIUS + k < TILE_DIM && 
            threadIdx.y - FILTER_RADIUS + j >= 0 && threadIdx.y - FILTER_RADIUS + j < TILE_DIM && 
            threadIdx.z - FILTER_RADIUS + i >= 0 && threadIdx.z - FILTER_RADIUS + i < TILE_DIM) {
            sum += F[i][j][k] * N_s[threadIdx.z - FILTER_RADIUS + i][threadIdx.y - FILTER_RADIUS + j][threadIdx.x - FILTER_RADIUS + k];
          } else {
            if (col - FILTER_RADIUS + k >= 0 && col - FILTER_RADIUS + k < width && 
              row - FILTER_RADIUS + j >= 0 && row - FILTER_RADIUS + j < height && 
              layer - FILTER_RADIUS + i >= 0 && layer - FILTER_RADIUS + i < depth) {
              sum += F[i][j][k] * N[((layer - FILTER_RADIUS + i) * height + row - FILTER_RADIUS + j) * width + col - FILTER_RADIUS + k];
            }
          }
        }
      }
    }
    P[(layer * height + row) * width + col] = sum;
  }
}

dim3 dimBlock(TILE_DIM, TILE_DIM, TILE_DIM);
dim3 dimGrid((width  + TILE_DIM - 1) / TILE_DIM, (height + TILE_DIM - 1) / TILE_DIM, (depth  + TILE_DIM - 1) / TILE_DIM);

convolution_tiled_3D_kernel<<<dimGrid, dimBlock>>>(N_d, P_d, width, height, depth);
```

Ex7-11. Revise the tiled 2D kernel in Fig. 7.12 to use as many threads per block as the output tile size, and have each thread 
load multiple elements when loading the input tile to shared memory. Repeat the same questions for 3D convolution. 

a. Launch an `OUT_TILE_DIM × OUT_TILE_DIM` block so each thread owns one output element. Keep the larger input tile in shared memory, 
including its halo. To load it, thread tid starts at input-tile index tid and advances by the number of threads in the block. 
This covers every input-tile element exactly once while preserving Fig. 7.12’s zero padding and constant-memory filter.
```cpp
constexpr int FILTER_RADIUS = 2;
constexpr int TILE_DIM = 32;
constexpr int OUT_TILE_DIM = TILE_DIM - 2 * FILTER_RADIUS;

__constant__ float F[2 * FILTER_RADIUS + 1][2 * FILTER_RADIUS + 1];

__global__ void convolution_tiled_2D_kernel(const float* N, float* P, int width, int height)
{
  __shared__ float tile_s[TILE_DIM][TILE_DIM];
  int tid = threadIdx.y * OUT_TILE_DIM + threadIdx.x;
  for (int i = tid;  i < TILE_DIM * TILE_DIM; i += OUT_TILE_DIM * OUT_TILE_DIM) {
    int in_y = blockIdx.y * OUT_TILE_DIM - FILTER_RADIUS + i / TILE_DIM;
    int in_x = blockIdx.x * OUT_TILE_DIM - FILTER_RADIUS + i % TILE_DIM;
    if (in_y >= 0 && in_y < height && in_x >= 0 && in_x < width) {
      tile_s[i / TILE_DIM][i % TILE_DIM] = N[in_y * width + in_x];
    } else {
      tile_s[i / TILE_DIM][i % TILE_DIM] = 0.0f;
    }
  }
  __syncthreads();
  int x = blockIdx.x * OUT_TILE_DIM + threadIdx.x;
  int y = blockIdx.y * OUT_TILE_DIM + threadIdx.y;
  if (x >= width || y >= height) return;
  float sum = 0.0f;
  for (int i = 0; i < 2 * FILTER_RADIUS + 1; ++i) {
    for (int j = 0; j < 2 * FILTER_RADIUS + 1; ++j) {
      sum += F[i][j] * tile_s[threadIdx.y + i][threadIdx.x + j];
    }
  }
  P[y * width + x] = sum;
}

dim3 block(OUT_FILE_DIM, OUT_TILE_DIM, 1);
dim3 grid((width + OUT_TILE_DIM - 1) / OUT_TILE_DIM, (height + OUT_TILE_DIM - 1) / OUT_TILE_DIM, 1);
convolution_tiled_2D_kernel<<<grid, block>>>(d_N, d_P, width, height);
```

b. Launch an `OUT_TILE_DIM × OUT_TILE_DIM × OUT_TILE_DIM` block so each thread owns one output element. Keep the larger input 
tile in shared memory, including its halo. To load it, thread tid starts at input-tile index tid and advances by the number of 
threads in the block. This covers every input-tile element exactly once while preserving Fig. 7.12’s zero padding and 
constant-memory filter.
```cpp
constexpr int FILTER_RADIUS = 2;
constexpr int OUT_TILE_DIM = 8;
constexpr int TILE_DIM = OUT_TILE_DIM + 2 * FILTER_RADIUS;

// Store the filter in constant memory
__constant__ float F[2 * FILTER_RADIUS + 1][2 * FILTER_RADIUS + 1][2 * FILTER_RADIUS + 1];

__global__ void convolution_tiled_3D_kernel(float* N, float* P, int width, int height, int depth)
{
  __shared__ float N_s[TILE_DIM][TILE_DIM][TILE_DIM];
  int x = blockIdx.x * OUT_TILE_DIM + threadIdx.x;
  int y = blockIdx.y * OUT_TILE_DIM + threadIdx.y;
  int z = blockIdx.z * OUT_TILE_DIM + threadIdx.z;
  int tid = threadIdx.z * OUT_TILE_DIM * OUT_TILE_DIM + threadIdx.y * OUT_TILE_DIM + threadIdx.x;
  for (int i = tid; i < TILE_DIM * TILE_DIM * TILE_DIM; i += OUT_TILE_DIM * OUT_TILE_DIM * OUT_TILE_DIM) {
    int in_x = blockIdx.x * OUT_TILE_DIM + i % TILE_DIM - FILTER_RADIUS;
    int in_y = blockIdx.y * OUT_TILE_DIM + (i / TILE_DIM) % TILE_DIM - FILTER_RADIUS;
    int in_z = blockIdx.z * OUT_TILE_DIM + i / (TILE_DIM * TILE_DIM) - FILTER_RADIUS;
    if (in_x >= 0 && in_x < width && in_y >= 0 && in_y < height && in_z >= 0 && in_z < depth) {
      N_s[i / (TILE_DIM * TILE_DIM)][(i / TILE_DIM) % TILE_DIM][i % TILE_DIM] = N[(in_z * height + in_y) * width + in_x];
    } else {
      N_s[i / (TILE_DIM * TILE_DIM)][(i / TILE_DIM) % TILE_DIM][i % TILE_DIM] = 0.0f;
    }
  }
  __syncthreads();
  if (x >= width || y >= height || z >= depth) return;
  float sum = 0.0f;
  for (int i = 0; i < 2 * FILTER_RADIUS + 1; ++i) {
    for (int j = 0; j < 2 * FILTER_RADIUS + 1; ++j) {
      for (int k = 0; k < 2 * FILTER_RADIUS + 1; ++k) {
        sum += F[i][j][k] * N_s[threadIdx.z + i][threadIdx.y + j][threadIdx.x + k];
      }
    }
  }
  P[(z * height + y) * width + x] = sum;
}

dim3 dimBlock(OUT_TILE_DIM, OUT_TILE_DIM, OUT_TILE_DIM);
dim3 dimGrid((width + OUT_TILE_DIM - 1) / OUT_TILE_DIM, (height + OUT_TILE_DIM - 1) / OUT_TILE_DIM, (depth + OUT_TILE_DIM - 1) / OUT_TILE_DIM);
convolution_tiled_3D_kernel<<<dimGrid, dimBlock>>>(d_N, d_P, width, height, depth);
```


Chapter 8  
```cpp
__global__ void stencil_kernel(float* in, float* out, int n)
{
  int i = blockIdx.z * blockDim.z + threadIdx.z;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 1 && i < n-1 && j >= 1 && j < n-1 && k >= 1 && k < n-1) {
    out[i*n*n+j*n+k] = c0 * in[i*n*n + j*n + k] + c1 * in[i*n*n + j*n + k-1] + c2 * in[i*n*n + j*n + k+1] + 
      c3 * in[i*n*n + (j-1)*n + k] + c4 * in[i*n*n + (j+1)*n + k] + c5 * in[(i-1)*n*n + j*n + k] + c6 * [(i+1)*n*n + j*n + k];
  }
}

#define TILE_DIM 8
#define OUT_TILE_DIM (TILE_DIM - 2)

__global__ void stencil_kernel(float* in, float* out, int n)
{
  int i = blockIdx.z * OUT_TILE_DIM + threadIdx.z - 1;
  int j = blockIdx.y * OUT_TILE_DIM + threadIdx.y - 1;
  int k = blockIdx.x * OUT_TILE_DIM + threadIdx.x - 1;
  __shared__ float in_s[TILE_DIM][TILE_DIM][TILE_DIM];
  if (i >= 0 && i < n && j >= 0 && j < n && k >= 0 && k < n) {
    in_s[threadIdx.z][threadIdx.y][threadIdx.x] = in[i*n*n + j*n + k];
  }
  __syncthreads();
  if (i >= 1 && i < n-1 && j >= 1 && j < n-1 && k >= 1 && k < n-1) {
    if (threadIdx.z >= 1 && threadIdx.z < TILE_DIM - 1 && threadIdx.y >= 1 && threadIdx.y < TILE_DIM - 1 && 
      threadIdx.x >= 1 && threadIdx.x < TILE_DIM) {
      out[i*n*n + j*n + k] = c0 * in_s[threadIdx.z][threadIdx.y][threadIdx.x] + c1 * in_s[threadIdx.z][threadIdx.y][threadIdx.x - 1] + 
        c2 * in_s[threadIdx.z][threadIdx.y][threadIdx.x + 1] + c3 * in_s[threadIdx.z][threadIdx.y - 1][threadIdx.x] + 
        c4 * in_s[threadIdx.z][threadIdx.y + 1][threadIdx.x] + c5 * in_s[threadIdx.z - 1][threadIdx.y][threadIdx.x] + 
        c6 * in_s[threadIdx.z + 1][threadIdx.y][threadIdx.x];
    }
  }
}

#define TILE_DIM 32
#define OUT_TILE_DIM (TILE_DIM - 2)

__global__ void stencil_kernel(float* in, float* out, int n)
{
  int start = blockIdx.z * OUT_TILE_DIM;
  int j = blockIdx.y * OUT_TILE_DIM + threadIdx.y - 1;
  int k = blockIdx.x * OUT_TILE_DIM + threadIdx.x - 1;
  __shared__ float inPrev_s[TILE_DIM][TILE_DIM];
  __shared__ float inCurr_s[TILE_DIM][TILE_DIM];
  __shared__ float inNext_s[TILE_DIM][TILE_DIM];
  if (start >= 1 && start <= n && j >= 0 && j < n && k >= 0 && k < n) {
    inPrev_s[threadIdx.y][threadIdx.x] = in[(start - 1)*n*n + j*n + k];
  }
  if (start >= 0 && start < n && j >= 0 && j < n && k >= 0 && k < n) {
    inCurr_s[threadIdx.y][threadIdx.x] = in[start*n*n + j*n + k];
  }
  for (int i = start; i < start + OUT_TILE_DIM; ++i) {
    if (i >= -1 && i < n-1 && j >= 0 && j < n && k >= 0 && k < n) {
      inNext_s[threadIdx.y][threadIdx.x] = in[(i+1)*n*n + j*n + k];
    }
    __syncthreads();
    if (i >= 1 && i < n-1 && j >= 1 && j < n-1  && k >= 1 && k < n-1) {
      if (threadIdx.y >= 1 && threadIdx.y < TILE_DIM - 1 && threadIdx.x >= 1 && threadIdx.x < TILE_DIM - 1) {
        out[i*n*n + j*n + k] = c0 * inCurr_s[threadIdx.y][threadIdx.x] + c1 * inCurr_s[threadIdx.y][threadIdx.x - 1] + 
          c2 * inCurr_s[threadIdx.y][threadIdx.x + 1] + c3 * inCurr_s[threadIdx.y - 1][threadIdx.x] + 
          c4 * inCurr_s[threadIdx.y + 1][threadIdx.x] + c5 * inPrev_s[threadIdx.y][threadIdx.x] + c6 * inNext_s[threadIdx.y][threadIdx.x];
      }
    }
    __syncthreads();
    inPrev_s[threadIdx.y][threadIdx.x] = inCurr_s[threadIdx.y][threadIdx.x];
    inCurr_s[threadIdx.y][threadIdx.x] = InNext_s[threadIdx.y][threadIdx.x];
  }
}

__global__ void stencil_kernel(float* in, float* out, int n)
{
  int start = blockIdx.z * OUT_TILE_DIM;
  int j = blockIdx.y * OUT_TILE_DIM + threadIdx.y - 1;
  int k = blockIdx.x * OUT_TILE_DIM + threadIdx.x - 1;
  float inPrev, inCurr, inNext;
  __shared__ float inCurr_s[TILE_DIM][TILE_DIM];
  if (start >= 1 && start <= n && j >= 0 && j < n && k >= 0 && k < n) {
    inPrev = in[(start - 1)*n*n + j*n + k];
  }
  if (start >= 0 && start < n && j >= 0 && j < n && k >= 0 && k < n) {
    inCurr = in[start*n*n + j*n + k];
    inCurr_s[threadIdx.y][threadIdx.x] = inCurr;
  }
  for (int i = start; i < start + OUT_TILE_DIM; ++i) {
    if (i >= -1 && i < n-1 && j >= 0 && j < n && k >= 0 && k < n) {
      inNext = in[(i+1)*n*n + j*n + k];
    }
    __syncthreads();
    if (i >= 1 && i < n-1 && j >= 1 && j < n-1  && k >= 1 && k < n-1) {
      if (threadIdx.y >= 1 && threadIdx.y < TILE_DIM - 1 && threadIdx.x >= 1 && threadIdx.x < TILE_DIM - 1) {
        out[i*n*n + j*n + k] = c0 * inCurr + c1 * inCurr_s[threadIdx.y][threadIdx.x - 1] + 
          c2 * inCurr_s[threadIdx.y][threadIdx.x + 1] + c3 * inCurr_s[threadIdx.y - 1][threadIdx.x] + 
          c4 * inCurr_s[threadIdx.y + 1][threadIdx.x] + c5 * inPrev + c6 * inNext;
      }
    }
    __syncthreads();
    inPrev = inCurr;
    inCurr = inNext;
    inCurr_s[threadIdx.y][threadIdx.x] = inNext;
  }
}
```

Ex8-1. Consider a 3D stencil computation on a grid of size 120×120×120 including boundary cells.  
a. What is the number of output grid points computed during each stencil sweep?  ((120-2)^3 = 1643032)  
b. For the basic kernel in Fig. 8.6, what is the number of thread blocks needed assuming a block size of 8×8×8? 
((120/8)^3 = 3375)  
c. For the kernel with shared memory tiling in Fig. 8.8, what is the number of thread blocks needed assuming a block size 
of 8×8×8? ((⌈(120-2)/(8-2)⌉)^3 = 8000)  
d. For the kernel with shared memory tiling and thread coarsening in Fig. 8.10, what is the number of thread blocks needed 
assuming a block size of 32×32? ((⌈(120-2)/(32-2)⌉)^3 = 64)  

Ex8-2. Consider an implementation of 7-point (3D) stencil with shared memory tiling and thread coarsening applied. The 
implementation is similar to those in Fig. 8.10 and Fig. 8.12, except that the tiles are not perfect cubes. Instead, a thread 
block size of 32×32 is used as well as a coarsening factor of 16 (i.e., each thread block processes 16 consecutive output 
planes in the z-dimension).  
a. What is the size of the input tile (in number of elements) that the thread block loads throughout its lifetime? 
(32 * 32 * (16 + 2) = 18432)  
b. What is the size of the output tile (in number of elements) that the thread block processes throughout its lifetime? 
((32 - 2) * (32 - 2) * 16 = 14400)  
c. What is the arithmetic intensity (in FLOP/B) of the kernel?  ((7 + 6) * 30 * 30 * 16 / ((18432 + 14400) * 4) = 1.425 FLOP/B)  
d. How much shared memory (in B) is needed by each thread block if register tiling is not used, as in Fig. 8.10? 
(3 * 32 * 32 * 4 = 12288 B)  
e. How much shared memory (in B) is needed by each thread block if register tiling is used, as in Fig. 8.12? 
(32 * 32 * 4 = 4096 B)  


Chapter 9  
```cpp
#define NUM_BINS 64
#define COARSE_FACTOR 4

void histogram_sequential(uint8_t* image, uint32_t* bins, int width, int height)
{
  for (int i = 0; i < width * height; ++i) {
    uint8_t b = image[i] * NUM_BINS / 256;
    ++bins[b];
  }
}

__global__ void histogram_kernel(uint8_t* image, uint32_t* bins, int width, int height)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < width * height) {
    uint8_t b = image[i] * NUM_BINS / 256;
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> bins_ref(bins[b]);
    bins_ref.fetch_add(1, cuda::memory_order_relaxed);
  }
}

__global__ void histogram_kernel(uint8_t* image, uint32_t* bins, uint32_t* bins_pool, int width, int height)
{
  uint32_t* bins_priv = &bins_pool[blockIdx.x * NUM_BINS];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < width * height) {
    uint8_t b = image[i] * NUM_BINS / 256;
    cuda::atomic_ref<uint32_t, cuda::thread_scope_block> bins_priv_ref(bins_priv[b]);
    bins_priv_ref.fetch_add(1, cuda::memory_order_relaxed);
  }
  __syncthreads();
  for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
    if (bins_priv[b] > 0) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device> bins_ref(bins[b]);
      bins_ref.fetch_add(bins_priv[b], cuda::memory_order_relaxed);
    }
  }
}

__global__ void histogram_kernel(uint8_t* image, uint32_t bins, int width, int height)
{
  __shared__ uint32_t bins_s[NUM_BINS];
  for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
    bins_s[b] = 0;
  }
  __syncthreads();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < width * height) {
    uint8_t b = image[i] * NUM_BINS / 256;
    cuda::atomic_reference<uint32_t, cuda::thread_scope_block> bins_s_ref(bins_s[b]);
    bins_s_ref.fetch_add(1, cuda::memory_order_relaxed);
  }
  __syncthreads();
  for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
    if (bins_s[b] > 0) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device> bins_ref(bins[b]);
      bins_ref.fetch_add(bins_s[b], cuda::memory_order_relaxed);
    }
  }
}

__global__ void histogram_kernel(uint8_t* image, uint32_t *bins, int width, int height)
{
  __shared__ uint32_t bins_s[NUM_BINS];
  for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
    bins_s[b] = 0;
  }
  __syncthreads();
  int segment = COARSE_FACTOR * blockIdx.x * blockDim.x;
  for (int c = 0; c < COARSE_FACTOR; ++c) {
    int i = segment + theradIdx.x * COARSE_FACTOR + c;
    if (i < width * height) {
      uint8_t b = image[i] * NUM_BINS / 256;
      cuda::atomic_ref<uint32_t, cuda::thread_scope_block> bins_s_ref(bins_s[b]);
      bins_s_ref.fetch_addd(1, cuda::memory_order_relaxed);
    }
  }
  __syncthreads();
  for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
    if (bins_s[b] > 0) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device> bins_ref(bins[b]);
      bins_ref.fetch_add(bins_s[b], cuda::memory_order_relaxed);
    }
  }
}

__global__ void histogram_kernel(uint8_t* image, uint32_t* bins, int width, int height)
{
  __shared__ uint32_t bins_s[NUM_BINS];
  for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
    bins_b[b] = 0;
  }
  __syncthreads();
  int segment = COARSE_FACTOR * blockIdx.x * blockDim.x;
  for (int c = 0; c < COARSE_FACTOR; ++c) {
    int i = segment + c * blockDim.x + threadIdx.x;
    if (i < width * height) {
      uint8_t b = image[i] * NUM_BINS / 256;
      cuda::atomic_ref<uint32_t, cuda::thread_scope_block> bins_s_ref(bins_s[b]);
      bins_s_ref.fetch_add(1, cuda::memory_order_relaxed);
    }
  }
  __syncthreads();
  for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
    if (bins_s[b] > 0) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device> bins_ref(bins[b]);
      bins_ref.fetch_add(bins_s[b], cuda::memory_order_relaxed);
    }
  }
}

__global__ void histogram_kernel(uint8_t* image, uint32_t* bins, int width, int height)
{
  __shared__ uint32_t bins_s[NUM_BINS];
  for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
    bins_s[b] = 0;
  }
  __syncthreads();
  int segment = COARSE_FACTOR * blockIdx.x * blockDim.x;
  if (segment + threadIdx.x < width * height) {
    int b = image[segment + threadIdx.x] * NUM_BINS / 256;
    int bin_r = 1;
    for (int c = 1; c < COARSE_FACTOR; ++c) {
      int i = segment + threadIdx.x + c * blockDim.x;
      if (i < width * height) {
        uint8_t bn = image[i] * NUM_BINS / 256;
        if (bn == b) {
          ++bin_r;
        } else {
          cuda::atomic_ref<uint32_t, cuda::thread_scope_block> bins_s_ref(bins_s[b]);
          bins_s_ref.fetch_add(bin_r, cuda::memory_order_relaxed);
          b = bn;
          bin_r = 1;
        }
      }
    }
    cuda::atomic_ref<uint32_t, cuda::thread_scope_block> bins_s_ref(bins_s[b]);
    bins_s_ref.fetch_add(bin_r, cuda::memory_order_relaxed);
  }
  __syncthreads();
  for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
    if (bins_s[b] > 0) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device> bins_ref(bins[b]);
      bins_ref.fetch_add(bins_s[b], cuda::memory_order_relaxed);
    }
  }
}
```

Ex9-1. Assume that each atomic operation in a DRAM system has a total latency of 100 ns. What is the maximal throughput we 
can get for atomic operations on the same global memory variable?  

Atomic operations on the same global memory variable must be serialized to ensure atomicity. Since latency per atomic 
operation is 100 nanoseconds, then the maximum throughput is $\frac{1}{10^-7}$ = 10M operations/second.  

Ex9-2. For a processor that supports atomic operations in L2 cache, assume that each atomic operation takes 4 ns to complete 
in L2 cache and 100 ns to complete in DRAM. Assume that 90% of the atomic operations hit in L2 cache. What is the approximate 
throughput for atomic operations on the same global memory variable?  

Since all atomic operations access the same global memory variable, they must be serialized. The average latency is 
$(0.9 \times 4) + (0.1 \times 100) = 13.6$ nanoseconds, then the maximum throughput is $\frac{1}{13.6 \times 10^(-9)}$
= 73.53M operations/second.  

Ex9-3. In Question 1, assume that a kernel performs 5 floating-point operations per atomic operation. What is the maximal 
floating-point throughput of the kernel execution as limited by the throughput of the atomic operations?  

The maximum floating-point throughput is $5 \times 10^7$ = 50 MFLOPS.  

Ex9-4. In Question 1, assume that we privatize the global memory variable into shared memory variables in the kernel and 
the shared memory access latency is 1 ns. All original global memory atomic operations are converted into shared memory
atomic operation. For simplicity, assume that the additional global memory atomic operations for accumulating privatized 
variables into the global variable add 10% to the total execution time. Assume that a kernel performs 5 floating-point 
operations per atomic operation. What is the maximal floating-point throughput of the kernel execution as limited by the 
throughput of the atomic operations?  

The maximum atomic operation throughput is $\frac{1}{10^{-9}} = 10^9$ atomic operations/s. Since each atomic operation 
corresponds to 5 floating-point operations, then the throughput is $5 \times 10^9$ = 5 GFLOPS. Account for the 10% execution 
time overhead, the effective throughput becomes \frac{5}{1+0.10}$ = 4.545 GFLOPS.  

Ex9-5. Consider a histogram kernel that processes an input with 524,288 elements to produce a histogram with 128 bins. 
The kernel is configured with 1024 threads per block.  
a. What is the total number of atomic operations performed on global memory by the kernel in Fig. 9.6 where no 
privatization, shared memory, and thread coarsening are used? (524288)  
b. What is the maximum number of atomic operations that may be performed on global memory by the kernel in Fig. 9.10 
where privatization and shared memory are used, but not thread coarsening? (⌈524288 / 1024⌉ * 128 = 65536)  
c. What is the maximum number of atomic operations that may be performed on global memory by the kernel in Fig. 9.14 
where privatization, shared memory, and thread coarsening are used with a coarsening factor of 4?  (⌈524288 / 1024 
/ 4⌉ * 128 = 16384)  


Chapter 10  
```cpp
#define BLOCK_DIM 1024
#define WARP_SIZE 32
#define COARSE_FACTOR 4

void sumReduction(float* input, float* output, int n)
{
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) {
    sum += input[i];
  }
  output[i] = sum;
}

__global__ void simpleSumReductionKernel(float* input, float* output)
{
  int i = 2 * threadIdx.x;
  for (int stride = 1; stride <= blockDim.x; stride *= 2) {
    if (threadIdx.x % stride == 0) {
      input[i] += input[i + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *output = input[0];
  }
}

__global__ void convergentSumReductionKernel(float* input, float* output)
{
  int i = threadIdx.x;
  for (int stride = blockDim.x; stride >= 1; stride /= 2) {
    if (threadIdx.x < stride) {
      input[i] += input[i + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *output = input[0];
  }
}

__global__ void sharedMemorySumReductionKernel(float *input, float* output)
{
  __shared__ float input_s[BLOCK_DIM];
  int t = threadIdx.x;
  intput_s[t] = input[t] + input[t + BLOCK_DIM];
  for (int stride = blockDim.x / 2; stride >= 1; stride /= 2) {
    __syncthreads();
    if (threadIdx.x < stride) {
      input_s[t] += input_s[t + stride];
    }
  }
  if (threadIdx.x == 0) {
    *output = input_s[0];
  }
}

__device__ unsigned int warpIdx() { return threadIdx.x / WARP_SIZE; }
__device__ unsigned int laneIdx() { return threadIdx.x % WARP_SIZE; }

__device__ float warp_reduce(float val)
{
  float partialSum = val;
#pragma unroll
  for (int stride = WARP_SIZE / 2; stride >= 1; stride /= 2) {
    partialSum += __shfl_down_sync(0xfffffffff, partialSum, stride);
  }
  return partialSum;
}

__global__ void warpLevelSumReductionKernel(float* input, float* output)
{
  __shared__ float input_s[BLOCK_DIM];
  int t = threadIdx.x;
  input_s[t] = input[t + BLOCK_DIM];
  for (int stride = blockDim.x / 2; stride >= WARP_SIZE; stride /= 2) {
    __syncthreads();
    if (threadIdx.x < stride) {
      input_s[t] += input_s[t + stride];
    }
  }
  __syncthreads();
  if (warpIdx() == 0) {
    float partialSum = input_s[t];
    partialSum = warp_reduce(partialSum);
    if (threadIdx.x == 0) {
      *output = partialSum;
    }
  }
}

__global__ void twoStageWarpLevelSumReductionKernel(float* input, float* output)
{
  int t = threadIdx.x;
  float partialSum = input[t] + input[t + BLOCK_DIM];
  partialSum = warp_reduce(partialSum);
  __shared__ float partialSum_s[BLOCK_DIM / WARP_SIZE];
  if (laneIdx() == 0) {
    partialSum_s[warpIdx()] = partialSum;
  }
  __syncthreads();
  if (warpIdx() == 0) {
    float partialSum = partialSum_s[t];
    partialSum = warp_reduce(partialSum);
    if (threadIdx.x == 0) {
      *output = partialSum;
    }
  }
}

__global__ void reduce_kernel(float* input, float* output, int n)
{
  int segment = 2 * blockDim.x * blockIdx.x;
  int i = segment + threadIdx.x;
  float partialSum = input[i] + input[i + BLOCK_DIM];
  partialSum = warp_reduce(partialSum);
  __shared__ float partialSums_s[BLOCK_DIM / WARP_SIZE];
  if (threadIdx.x % WARP_SIZE == 0) {
    partialSums_s[threadIdx.x / WARP_SIZE] = partialSum;
  }
  __syncthreads();
  if (threadIdx.x / WARP_SIZE == 0) {
    float partialSum = partialSums_s[threadIdx.x];
    partialSum = warp_reduce(partialSum);
    if (threadIdx.x == 0) {
      cuda::atomic_ref<float, cuda::thread_scope_device> output_ref(*output);
      output_ref.fetch_add(partialSum, cuda::memory_order_relaxed);
    }
  }
}

__global__ void coarsenedSumReductionKernel(float* input, float* output)
{
  int segment = COARSE_FACTOR * 2 * blockDim.x * blockIdx.x;
  int i = segment + threadIdx.x;
  float partialSum = input[i];
#pragma unroll
  for (int c = 1; c < COARSE_FACTOR * 2; ++c) {
    partialSum += input[i + c * BLOCK_DIM];
  }
  partialSum = warp_reduce(partialSum);
  __shared__ float partialSums_s[BLOCK_DIM / WARP_SIZE];
  if (threadIdx.x % WARP_SIZE == 0) {
    partialSums_s[threadIdx.x / WARP_SIZE] = partialSum;
  }
  __syncthreads();
  if (threadIdx.x / WARP_SIZE == 0) {
    float partialSum = partialSums_s[threadIdx.x];
    partialSum = warp_reduce(partialSum);
    if (threadIdx.x == 0) {
      cuda::atomic_ref<float, cuda::thread_scope_device> output_ref(*output);
      output_ref.fetch_add(partialSum, cuda::memory_order_relaxed);
    }
  }
}
```

Ex10-1. For the simple reduction kernel in Fig. 10.5, if the number of elements is 1024 and the warp size is 32, how many 
warps in the block will have divergence during the 5th iteration?  

The simple reduction kernel processes two elements per thread in the first iteration. The number of elements is 1024, and 
the number of threads is 1024 / 2 = 512. And since the warp size is 32, so the number of warps is 512 / 32 = 16. The simple 
reduction kernel uses the following condition ```cuda if (threadIdx.x % stride == 0) ```, and the stride doubles after each 
iteration. So for the 5th iteration, the stride is 16, and there are 32 / 16 = 2 active threads per warp. Only threads whose 
indices are multiples of 16 perform the addition. For for warp 0, thread 0, 16 are active, for warp 1, thread 332, 48 are 
active, ... for warp 15, thread 480, 496 are active. Since some threads executes the conditional statement while others skip 
it, every warp experiences control divergence, so there are 16 warps in the blocks will have divergence.   

Ex10-2. For the improved reduction kernel in Fig. 10.8, if the number of elements is 1024 and the warp size is 32, how many 
warps will have divergence during the 5th iteration?  

In the improved reduction kernel, the number of active threads is halved at each iteration, and active threads have consecutive 
thread IDs. Since the number of elements is 1024, so the number of threads is 1024 / 2 = 512. And since the warp size is 32, 
so the number of warps is 512 / 32 = 16. So for the 5th iteration, the active threads is $512 / 2^4$ = 32 threads. So warp 0's 
all 32 threads are active, and all other threads are inactive. Warp divergence occurs only when threads within the same warp 
follow different execution paths. Since every warp is either fully active or fully inactive, so there is 0 warps in the blocks 
will have divergence. 

Ex10-3. Modify the kernel in Fig. 10.8 to use the access pattern illustrated below (![Project diagram](./exec10-3.png))  

The access pattern in the figure performs a right-sided parallel reduction, whereas the original kernel in Fig. 10.8 performs 
a left-sided parallel reduction. Instead of accumulating partial sums toward the beginning of the array, we accumulate them 
toward the end of the array. Assumes a single thread block with `N/2` threads, where `N` is a power of two.
```cpp
__global__ void convergentSumReductionKernel(float* input, float* output)
{
  int i = threadIdx.x + blockDim.x;
  for (int stride = blockDim.x; stride >= 1; stride /= 2) {
    if (threadIdx.x >= blockDim.x - stride) {
      input[i] += input[i - stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == blockDim.x - 1) {
    *output = input[i];
  }
}
```

Ex10-4. Modify the kernel in Fig. 10.20 to perform a max reduction instead of a sum reduction.  

To modify the kernel in Fig. 10.20, replace the summation operations with maximum operations while preserving thread 
coarsening, shared memory, and synchronization. The output must be initialized to negative infinity, rather than zero, 
to correctly handle arrays containing only negative numbers. The kernel assumes that BLOCK_DIM is a power of two, 
`blockDim.x == BLOCK_DIM`, and the input size is a multiple of `2 * COARSE_FACTOR * BLOCK_DIM`.  
```cpp
#define BLOCK_DIM 256
#define COARSE_FACTOR 4
#define WARP_SIZE 32

__device__ float atomicMaxFloat(float *address, float val)
{
  int *addr = (int *)address;
  int old = atomicCAS(addr, 0, 0);
  while (true) {
    int assumed = old;
    float current = __int_as_float(assumed);
    int desired = __float_as_int(fmaxf(val, current));
    if (desired == assumed)
      return current;
    old = atomicCAS(addr, assumed, desired);
    if (old == assumed)
      return current;
  }
}

__device__ float warp_reduce_max(float val)
{
#pragma unroll 
  for (int stride = WARP_SIZE / 2; stride >= 1; stride /= 2) {
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, stride));
  }
  return val;
}

__global__ void coarsenedMaxReductionKernel(float* input, float* output, int n)
{
  __shared__ float input_s[BLOCK_DIM / WARP_SIZE];
  int segment = COARSE_FACTOR * 2 * blockDim.x * blockIdx.x;
  int i = segment + threadIdx.x;
  float val = -CUDART_INF_F;
#pragma unroll 
  for (int c = 0; c < COARSE_FACTOR * 2; ++c) {
    int index = i + c * blockDim.x;
    if (index < n) {
      val = fmaxf(val, input[index]);
    }
  }
  val = warp_reduce_max(val);
  if (threadIdx.x % WARP_SIZE == 0) {
    input_s[threadIdx.x / WARP_SIZE] = val;
  }
  __syncthreads();
  if (threadIdx.x / WARP_SIZE == 0) {
    if (threadIdx.x < blockDim.x / WARP_SIZE) {
      val = input_s[threadIdx.x];
    } else {
      val = -CUDART_INF_F;
    }
    val = warp_reduce_max(val);
    if (threadIdx.x == 0) {
      atomicMaxFloat(output, val);
    }
  }
}

int elementsPerBlock = COARSE_FACTOR * 2 * BLOCK_DIM;
int numBlocks = n / elementsPerBlock + (n % elementsPerBlock != 0);
float initialMax = -INFINITY;
cudaMemcpy(output, &initialMax, sizeof(float), cudaMemcpyHostToDevice);
coarsenedMaxReductionKernel<<<numBlocks, BLOCK_DIM>>>(input, output, n);
```

Ex10-5. Modify the kernel in Fig. 10.20 to work for an arbitrary length input that is not necessarily a multiple of 
COARSE_FACTOR\*2\*blockDim.x. Add an extra parameter n to the kernel which represents the length of the input.  

The original kernel assumes that the input length is a multiple of `COARSE_FACTOR * 2 * blockDim.x`. To support an arbitrary 
input length, we need to perform boundary checking before every global memory access. Since the reduction operation is 
addition, out-of-bounds elements can be treated as zero (the identity element of addition).  
```cpp
#define BLOCK_DIM 256
#define COARSE_FACTOR 4
#define WARP_SIZE 32

__device__ float warp_reduce_sum(float val)
{
#pragma unroll 
  for (int stride = WARP_SIZE / 2; stride >= 1; stride /= 2) {
    val += __shfl_down_sync(0xfffffffff, val, stride);
  }
  return val;
}

__global__ void coarsenedSumReductionKernel(float* input, float* output, int n)
{
  __shared__ float input_s[BLOCK_DIM / WARP_SIZE];
  int segment = COARSE_FACTOR * 2 * blockDim.x * blockIdx.x;
  int i = segment + threadIdx.x;
  float sum = 0.0f;
#pragma unroll 
  for (int c = 0; c < COARSE_FACTOR * 2; ++c) {
    int index = i + c * blockDim.x;
    if (index < n) {
      sum += input[index];
    }
  }
  sum - warp_reduce_sum(sum);
  if (threadIdx.x % WARP_SIZE == 0) {
    input_s[threadIdx.x / WARP_SIZE] = sum;
  }
  __syncthreads();
  if (threadIdx.x / WARP_SIZE == 0) {
    if (threadIdx.x < blockDim.x / WARP_SIZE) {
      sum = input_s[threadIdx.x];
    } else {
      sum = 0.0;
    }
    sum = warp_reduce_sum(sum);
    if (threadIdx.x == 0) {
      cuda::atomic_ref<float, cuda::thread_scope_device> output_ref(*output);
      output_ref.fetch_add(sum, cuda::memory_order_relaxed);
    }
  }
}

int elementsPerBlock = COARSE_FACTOR * 2 * BLOCK_DIM;
int numBlocks = n / elementsPerBlock + (n % elementsPerBlock != 0);
cudaMemset(output, 0, sizeof(float));
coarsenedSumReductionKernel<<<numBlocks, BLOCK_DIM>>>(input, output, n);
```

Ex10-6. Assume parallel reduction is to be applied on the following input array: {6,2,7,4,5,8,3,1}. Show how the contents 
of the array change after each iteration if:  
a. The unoptimized kernel in Fig. 10.5 is used.  
b. The kernel optimized for coalescing and divergence in Fig. 10.8 is used.  

a. In the unoptimized kernel, the stride starts at 1 and doubles after each iteration. Adjacent elements are added first, 
and the distance between elements increases in subsequent iterations.  
For iteration 1, stride = 1, A[0]=6+2=8, A[2]=7+4=11, A[4]=5+8=13, A[6]=3+1=4. Array content is {8, 2, 11, 4, 13, 8, 4, 1}  
For iteration 2, stride = 2, A[0]=8+11=19, A[4]=13+4=17. Array content is {19, 2, 11, 4, 17, 8, 4, 1}  
For iteration 3, stride = 4, A[0]=19+17=36. Array content is {36, 2, 11, 4, 17, 8, 4, 1}  
b. In the optimized kernel, the stride starts at N/2 = 4 and is halved after each iteration. Partial sums are stored in 
consecutive memory locations, improving memory coalescing and reducing control divergence for larger inputs.  
For iteration 1, stride = 4, A[0]=6+5=11, A[1]=2+8=10, A[2]=7+3=10, A[3]=4+1=5. Array content is {11, 10, 10, 5, 5, 8, 3, 1}  
For iteration 2, stride = 2, A[0]=11+10=21, A[1]=10+5=15. Array content is {21, 15, 10, 5, 5, 8, 3, 1}  
For iteration 3: Stride = 1, A[0]=21+15=36. Array content is {36, 15, 10, 5, 5, 8, 3, 1}  


Chapter 11  
```cpp
#define NUM_WARPS BLOCK_DIM / WARP_SIZE
#define WARP_SIZE 32
#define BLOCK_DIM 1024
#define COARSE_FACTOR 4

void sequential_scan(float* input, float* output, int n)
{
  output[0] = input[0];
  for (int i = 1; i < n; ++i) {
    output[i] = output[i-1] + input[i];
  }
}

__global__ void scan_kernel(float* input, float* output, int n)
{
  __shared__ float buffer_s[BLOCK_DIM];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    buffer_s[threadIdx.x] = input[i];
  } else {
    buffer_s[threadIdx.x] = 0.0f;
  }
  for (int stride = 1; stride < blockDim.x; stride *= 2) {
    __syncthreads();
    float temp;
    if (threadIdx.x >= stride) {
      temp = buffer_s[threadIdx.x] + buffer_s[threadIdx.x - stride];
    }
    __syncthreads();
    if (threadIdx.x >= stride) {
      buffer_s[threadIdx.x] = temp;
    }
  }
  if (i < n) {
    output[i] = buffer_s[threadIdx.x];
  }
}

__global__ void scan_kernel(float* input, float* output, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ float buffer1_s[BLOCK_DIM];
  __shared__ float buffer2_s[BLOCK_DIM];
  float *inBuffer_s = buffer1_s;
  float *outBuffer_s = buffer2_s;
  inBuffer_s[threadIdx.x] = (i < n) ? input[i] : 0.0f;
  for (int stride = 1; stride < blockDim.x; stride *= 2) {
    __syncthreads();
    if (threadIdx.x >= stride) {
      outBuffer_s[threadIdx.x] = inBuffer_s[threadIdx.x] + inBuffer_s[threadIdx.x - stride];
    } else {
      outBuffer_s[threadIdx.x] = inBuffer_s[threadIdx.x];
    }
    float* temp = inBuffer_s;
    inBuffer_s = outBuffer_s;
    outBuffer_s = temp;
  }
  if (i < n) {
    output[i] = inBuffer_s[threadIdx.x];
  }
}

__device__ unsigned int warpIdx() { return threadIdx.x / WARP_SIZE; }
__device__ unsigned int laneIdx() { return threadIdx.x % WARP_SIZE; }

__device__ float warp_scan(float val)
{
  for (int stride = 1; stride < WARP_SIZE; stride *= 2) {
    float leftVal = __shfl_up_sync(0xffffffff, val, stride);
    if (laneIdx() >= stride) {
      val += leftVal;
    }
  }
  return val;
}

__device__ float blockScan(float val)
{
  __shared__ float warpSums_s[BLOCK_DIM / WARP_SIZE];
  val = warp_scan(val);
  if (laneIdx() == WARP_SIZE - 1) {
    warpSums_s[warpIdx()] = val;
  }
  __syncthreads();
  if (warpIdx() == 0) {
    if (threadIdx.x < BLOCK_DIM / WARP_SIZE) {
      warpSums_s[threadIdx.x] = warp_scan(warpSums_s[threadIdx.x]);
    } else {
      warpSums_s[threadIdx.x] = 0.0f;
    }
  }
  __syncthreads();
  if (warpIdx() > 0) {
    val += warpSums_s[warpIdx() - 1];
  }
  return val;
}

__global__ void scan_kernel(float* input, float* output, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float val = (i < n) ? input[i] : 0.0f;
  val = blockscan(val);
  if (i < n) {
    output[i] = val;
  }
}

__global__ void scan_kernel(float* input, float* output, int n) 
{
  int blockSegment = blockIdx.x * COARSE_FACTOR * BLOCK_DIM;
  __shared__ float buffer_s[COARSE_FACTOR * BLOCK_DIM];
  for (int c = 0; c < COARSE_FACTOR; ++c) {
    buffer_s[c * BLOCK_DIM + threadIdx.x] = input[blockSegment + c * BLOCK_DIM + threadIdx.x];
  }
  __syncthreads();
  int threadSegment = threadIdx.x * COARSE_FACTOR;
  for (int c = 1; c < COARSE_FACTOR; ++c) {
    buffer_s[threadSegment + c] += buffer_s[threadSegment + c - 1];
  }
  float threadSum = buffer_s[threadSegment + COARSE_FACTOR - 1];
  threadSum = blockScan(threadSum);
  __shared__ float theadSum_s[BLOCK_DIM];
  theadSum_s[threadIdx.x] = threadSum;
  __syncthreads();
  if (threadIdx.x > 0) {
    float prevPartialSum = theadSum_s[threadIdx.x - 1];
    for (int c = 0; c < COARSE_FACTOR; ++c) {
      buffer_s[threadSegment + c] += prevPartialSum;
    }
  }
  __syncthreads();
  for (int c = 0; c < COARSE_FACTOR; ++c) {
    output[blockSegment + c * BLOCK_DIM + threadIdx.x] = buffer_s[c * BLOCK_DIM + threadIdx.x];
  }
}

__global__ void scan_kernel(float* input, float* output, int n)
{
  int blockSegment = blockIdx.x * COARSE_FACTOR * BLOCK_DIM;
  __shared__ float buffer_s[COARSE_FACTOR * BLOCK_DIM];
  for (int c = 0; c < COARSE_FACTOR; ++c) {
    buffer_s[c * BLOCK_DIM + threadIdx.x] = input[blockSegment + c * BLOCK_DIM + threadIdx.x];
  }
  __syncthreads();
  int threadSegment = threadIdx.x * COARSE_FACTOR;
  float buffer_r[COARSE_FACTOR];
  buffer_r[0] = buffer_s[threadSegment];
#pragma unroll
  for (int c = 1; c < COARSE_FACTOR; ++c) {
    buffer_r[c] = buffer_s[threadSegment + c] + buffer_r[c-1];
  }
  float threadSum = buffer_r[COARSE_FACTOR - 1];
  threadSum = blockScan(threadSum);
  __shared__ float threadSum_s[BLOCK_DIM];
  threadSum_s[threadIdx.x] = threadSum;
  __syncthreads();
  float prevPartialSum = 0.0f;
  if (threadIdx.x > 0) {
    prevPartialSum = threadSum_s[threadIdx.x - 1];
  }
#pragma unroll 
  for (int c = 0; c < COARSE_FACTOR; ++c) {
    buffer_s[threadSegment + c] = buffer_r[c] + prevPartialSum;
  }
  __syncthreads();
  for (int c = 0; c < COARSE_FACTOR; ++c) {
    output[blockSegment + c * BLOCK_DIM + threadIdx.x] = buffer_s[c * BLOCK_DIM + threadIdx.x];
  }
}

__device__ interBlockScan(float val, uint32_t bid, float* partialSums, uint32_t* flags)
{
  __shared__ float prevBlockPartialSum_s;
  if (threadIdx.x == blockDim.x - 1) {
    if (bid > 0) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device> prevBlockFlag_ref(flags[bid - 1]);
      while (prevBlockFlag_ref.fetch_add(0, cuda::memory_order_acquire) == 0);
      prevBlockPartialSum_s = partialSums[bid - 1];
    } else {
      prevBlockPartialSum_s = 0.0f;
    }
    partialSums[bid] = prevBlockPartialSum_s + val;
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> blockFlag_ref(flags[bid]);
    blockFlag_ref.fetch_add(1, cuda::memory_order_release);
  }
  __syncthreads();
  return prevBlockPartialSum_s;
}

__global__ void scan_kernel(float* input, float* output, uint32_t* blockCounter, float* partialSum, uint32_t* flags, int n)
{
  __shared__ uint32_t bid_s;
  for (threadIdx.x == 0) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> blockCounter_ref(*blockCounter);
    bid_s = blockCounter_ref.fetch_add(1, cuda::memory_order_relaxed);
  }
  __syncthreads();
  uint32_t bid = bid_s;
  int blockSegment = COARSE_FACTOR * bid * blockDim.x;
  __shared__ float buffer_s[COARSE_FACTOR * BLOCK_DIM];
  for (int c = 0; c < COARSE_FACTOR; ++c) {
    buffer_s[c * BLOCK_DIM + threadIdx.x] = input[blockSegment + c * BLOCK_DIM + threadIdx.x];
  }
  __syncthreads();
  int threadSegment = threadIdx.x * COARSE_FACTOR;
  float buffer_r[COARSE_FACTOR];
  buffer_r[0] = buffer_s[threadSegment];
#pragma unroll 
  for (int c = 1; c < COARSE_FACTOR; ++c) {
    buffer_r[c] = buffer_s[threadSegment + c] + buffer_r[c - 1];
  }
  float threadSum = buffer_r[COARSE_FACTOR - 1];
  threadSum = blockScan(threadSum);
  __shared__ float threadSum_s[BLOCK_DIM];
  threadSum_s[threadIdx.x] = threadSum;
  __syncthreads();
  float prevPartialSum = 0.0f;
  if (threadIdx.x > 0) {
    prevPartialSum = threadSum_s[threadIdx.x - 1];
  }
#pragma unroll 
  for (int c = 0; c < COARSE_FACTOR; ++c) {
    buffer_r[c] += prevPartialSum;
  }
  float prevBlockPartialSum = interBlockScan(buffer_r[COARSE_FACTOR - 1], bid, partialSum, flags);
#pragma unroll 
  for (int c = 0; c < COARSE_FACTOR; ++c) {
    buffer_s[threadSegment + c] = buffer_r[c] + prevBlockPartialSum;
  }
  __syncthreads();
  for (int c = 0; c < COARSE_FACTOR; ++c) {
    output[blockSegment + c * BLOCK_DIM + threadIdx.x] = buffer_s[c * BLOCK_DIM + threadIdx.x];
  }
}
```

Ex11-1. Consider the following array: [4 6 7 1 2 8 5 2]. Perform a parallel inclusive prefix scan on the array using the 
Kogge-Stone algorithm. Report the intermediate states of the array after each step.  

The Kogge-Stone algorithm performs a parallel inclusive prefix scan by adding elements at increasing stride of $(1, 2, 
4, \ldots)$ in each step. Given array is [4 6 7 1 2 8 5 2], and n = 8, the number of steps required is 3. At each step, 
all additions are performed in parallel using values from the previous step.  
Step 1, stride = 1. Each element adds the element one position to its left, [4, 6+4, 7+6, 1+7, 2+1, 8+2, 5+8, 2+5], 
and result is [4, 10, 13, 8, 3, 10, 13, 7].   
Step 2, stride = 2. Each element adds the element two positions to its left, [4, 10, 13+4, 8+10, 3+13, 10+8, 13+3, 7+10],
and result is [4, 10, 17, 18, 16, 18, 16, 17].  
Step 3, stride = 4. Each element adds the element four positions to its left, [4, 10, 17, 18, 16+4, 18+10, 16+17, 17+18],
and result is [4, 10, 17, 18, 20, 28, 33, 35].  

Ex11-2. Analyze the Kogge-Stone parallel scan kernel in Fig. 11.3. Show that control divergence only occurs in the first 
warp of each block for stride values up to half of the warp size. That is, for warp size 32, control divergence will occur 
to iterations for stride values 1, 2, 4, 8, and 16.  

The condition responsible for control divergence is `if (threadIdx.x >= stride)`. In each iteration, the stride doubles 
$(1, 2, 4, 8, 16, 32, 64, \ldots)$. Threads with `threadIdx.x < stride` are inactive for the addition, and threads with 
`threadIdx.x >= stride` are active for the addition. Assuming a warp size of 32, the following table shows thread activity 
in the first warp for different stride values:
| Stride | Inactive threads in Warp 0 | Active threads in Warp 0 | Divergence |
|---:|---|---|:---:|
| 1 | 0 | 1–31 | Yes |
| 2 | 0–1 | 2–31 | Yes |
| 4 | 0–3 | 4–31 | Yes |
| 8 | 0–7 | 8–31 | Yes |
| 16 | 0–15 | 16–31 | Yes |
| 32 | 0–31 | None | No |
| 64 | 0–31 | None | No |

So for stride values (1, 2, 4, 8, 16), the first warp contains both active and inactive threads, causing control divergence.
And all threads in subsequent warps have `threadIdx.x >= 32`, so they satisfy the condition and remain active. Therefore, 
only the first warp experiences control divergence. For `stride >= 32`, since the stride doubles in every iteration, all 
subsequent stride values are multiples of 32. At stride 32, Warp 0 is entirely inactive, while all remaining warps are 
entirely active. At stride 64, Warps 0 and 1 are entirely inactive, while all remaining warps are entirely active. The 
boundary between active and inactive threads always aligns with a warp boundary. Therefore, no individual warp contains 
both active and inactive threads, and no control divergence occurs.

Ex11-3. For the Kogge-Stone scan kernel in Fig. 11.3, assuming that we have 2048 elements, how many add operations are 
performed in total?  

In the Kogge-Stone scan kernel, the stride doubles in each iteration. Only threads satisfying `threadIdx.x >= stride` 
perform an addition. Therefore, each iteration performs `N - stride` additions.
| Iteration | Stride | Number of Additions |
|---:|---:|---:|
| 1 | 1 | 2047 |
| 2 | 2 | 2046 |
| 3 | 4 | 2044 |
| 4 | 8 | 2040 |
| 5 | 16 | 2032 |
| 6 | 32 | 2016 |
| 7 | 64 | 1984 |
| 8 | 128 | 1920 |
| 9 | 256 | 1792 |
| 10 | 512 | 1536 |
| 11 | 1024 | 1024 |
| **Total** | | **20,481** |

The general formula is $\sum_{i=0}^{\log_2 N-1}(N-2^i) = N\log_2 N-(N-1)$. For N = 2048, the total addition is 20481. 

Ex11-4. Modify the kernel in Fig. 11.13 to use vector loads and stores and to eliminated shared memory bank conflicts.  

The modified kernel keep each thread's four elements in registers, use `__shfl_up_sync()` for intra-warp communication,
store only one sum per warp in shared memory, access `warpSum_s[lane]` consecutively when scanning warp sums, and use 
shared memory broadcasts when threads in a warp read the same preceding warp sum. So consecutive 32-bit words map to 
successive shared memory banks, and reads of the same word are broadcast without bank conflicts.  
```cpp
#define BLOCK_SIZE 256
#define COARSE_FACTOR 4
#define WARP_SIZE 32

__device__ float warp_scan(float val)
{
  for (int stride = 1; stride < WARP_SIZE; stride *= 2) {
    float leftVal = __shfl_up_sync(0xffffffff, val, stride);
    if (threadIdx.x % WARP_SIZE >= stride) {
      val += leftVal;
    }
  }
  return val;
}

__global__ void scan_kernel(float* input, float* output, int n)
{
  __shared__ float warpSum_s[BLOCK_SIZE / WARP_SIZE];
  int lane = threadIdx.x % WARP_SIZE;
  int warp = threadIdx.x / WARP_SIZE;
  int i = (blockIdx.x * BLOCK_SIZE + threadIdx.x) * COARSE_FACTOR;
  float4 data = make_float4(0, 0, 0, 0);
  if (i + 3 < n) {
    data = ((float4 *)input)[i/4];
  } else {
    if (i < n) data.x = input[i];
    if (i + 1 < n) data.y = input[i + 1];
    if (i + 2 < n) data.z = input[i + 2];
  }
  data.y += data.x;
  data.z += data.y;
  data.w += data.z;
  float threadSum = warp_scan(data.w);
  if (lane == WARP_SIZE - 1) {
    warpSum_s[warp] = threadSum;
  }
  __syncthreads();
  if (warp == 0) {
    if (threadIdx.x < BLOCK_SIZE / WARP_SIZE) {
      warpSum_s[threadIdx.x] = warp_scan(warpSums_s[threadIdx.x]);
    } else {
      warpSum_s[threadIdx.x] = 0.0f;
    }
  }
  __syncthreads();
  float offset == 0.0;
  if (lane > 0) {
    offset = __shfl_up_sync(0xffffffff, threadSum, 1);
  }
  if (warp > 0) {
    offset += warpSum_s[warp - 1];
  }
  data.x += offset;
  data.y += offset;
  data.z += offset;
  data.w += offset;
  if (i + 3 < n) {
    ((float4 *)output)[i/4] = data;
  } else {
    if (i < n) output[i] = data.x;
    if (i + 1 < n) output[i + 1] = data.y;
    if (i + 2 < n) output[i + 2] = data.z;
  }
}

int sectionSize = BLOCK_SIZE * COARSE_FACTOR;
int numBlocks = (N + sectionSize - 1) / sectionSize;
scan_kernel<<<numBlocks, BLOCK_SIZE>>>(input, output, n);
```

Ex11-5. Modify the interBlockScan device function in Fig. 11.17 to use decoupled lookback instead of single-lookback.  

The main difference between single-lookback and decoupled lookback is that a block does not have to wait for its immediate 
predecessor to finish computing its global prefix sum. Instead, each block publishes its local sum as soon as it becomes 
available and looks backward through preceding blocks until it encounters a completed prefix sum. This allows multiple blocks 
to make progress concurrently.  
Instead of using a binary flag, we use three states:
| Flag | State | Meaning |
|---|---|---|
| `0` | `NOT_READY` | The block has not finished its local scan. |
| `1` | `PARTIAL` | The block's local sum is available. |
| `2` | `COMPLETE` | The block's inclusive global prefix sum is available. |

We also maintain two global arrays: `blockSums[i]` for local sum of block `i` and `prefixSums[i]` for sum of all elements 
from block `0` through block `i`, inclusive.
```cpp
enum {
  NOT_READY = 0,
  PARTIAL = 1,
  COMPLETE = 2;
};

__device__ float interBlockScan(uint32_t bid, float blockSum, float* blockSums, float* prefixSums, int* flags) 
{
  __shared__ float previousSum;
  if (threadIdx.x == 0) {
    cuda::atomic_ref<int, cuda::thread_scope_device> bflag(flags[bid]);
    blockSums[bid] = blockSum;
    bflag.store(PARTIAL, cuda::memory_order_release);
    float sum = 0.0f;
    for (int i = bid - 1; i >= 0; --i) {
      cuda::atomic_ref<int, cuda::thread_scope_device> flag(flags[i]);
      int status;
      do {
        status = flag.load(cuda::memory_order_acquire);
      } while (status == NOT_READY);
      if (status == COMPLETE) {
        sum += prefixSums[i];
        break;
      } else {
        sum += blockSums[i];
      }
    }
    previousSum = sum;
    prefixSum[bid] = sum + blockSum;
    bflag.store(COMPLETE, cuda::memory_order_release);
  }
  __syncthreads();
  return previousSum;
}

cudaMemset(flags, 0, numBlocks * sizeof(int));
```

Ex11-6. Consider the following array: [4 6 7 1 2 8 5 2]. Perform a parallel inclusive prefix scan on the array using the 
Brent-Kung algorithm. Report the intermediate states of the array after each step.  

The Brent-Kung algorithm consists of two phases: the Up-sweep (Reduction) Phase which computes partial sums in a tree 
structure, and the Down-sweep (Distribution) which propagates partial sums to obtain the inclusive prefix sums. For n = 8 
elements, the total number of parallel steps is $2\log_2(n)-1 = 5$.  
Step 1, stride = 1. Perform the following additions in parallel: A[1]=4+6=10, A[3]=7+1=8, A[5]=2+8=10, A[7]=5+2=7, so 
result is [4 10 7 8 2 10 5 7].  
Step 2, stride = 2. Perform the following additions in parallel: A[3]=10+8=18, A[7]=10+7=17, so result is [4 10 7 18 2 
10 5 17].  
Step 3, stride = 4. Perform the following addition A[7]=18+17=35, so result is [4 10 7 18 2 10 5 35].  
Step 4, stride = 2. Perform the following addition A[5]=18+10=28, so result is [4 10 7 18 2 28 5 35].  
Step 5, stride = 1. Perform the following additions in parallel, A[2]=10+7=17, A[4]=18+2=20, A[6]=28+5=33, so result is 
[4 10 17 18 20 28 33 35].  

Ex11-7. Implement a CUDA kernel that executes the Brent-Kung algorithm to scan an array at the block level.  

```cpp
#define BLOCK_SIZE 256

__global__ void scan_kernel(float* input, float* output, int n)
{
  __shared__ float buffer_s[2*BLOCK_SIZE];
  int i = blockIdx.x * 2 * BLOCK_SIZE + threadIdx.x;
  buffer_s[threadIdx.x] = (i < n) ? input[i] : 0.0f;
  buffer_s[threadIdx.x + BLOCK_SIZE] = (i + BLOCK_SIZE < n) ? input[i] : 0.0f;
  __syncthreads();
  //phase 1: reduction
  for (int stride = 1; stride <= BLOCK_SIZE; stride *= 2) {
    int index = (threadIdx.x + 1) * 2 * stride - 1;
    if (index < 2 * BLOCK_SIZE) {
      buffer_s[index] += buffer_s[index - stride];
    }
    __syncthreads();
  }
  //phase 2: reverse distribution
  for (int stride = BLOCK_SIZE / 2; stride >= 1; stride /= 2) {
    int index = (threadIdx.x + 1) * 2 * stride - 1;
    if (index + stride < 2 * BLOCK_SIZE) {
      buffer_s[index + stride] += buffer_s[index];
    }
    __syncthreads();
  }
  if (i < n) {
    output[i] = buffer_s[threadIdx.x];
  }
  if (i + BLOCK_SIZE < n) {
    output[i + BLOCK_SIZE] = buffer_s[threadIdx.x + BLOCK_SIZE];
  }
}

int numBlocks = (n + SECTION_SIZE - 1) / SECTION_SIZE;
scan_kernel<<<numBlocks, BLOCK_SIZE>>>(input, output, n);
```


Chapter 12  
```cpp
using cond = bool (*)(int);

__global__ void filter_kernel(int* input, int* output, int n, int* outputSize)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int val = input[i];
    if (cond(val)) {
      cuda::atomic_ref<int, cuda::thread_scope_device> outputSize_ref(*outputSize);
      int j = outputSize_ref.fetch_add(1, cuda::memory_order_relaxed);
      output[j] = val;
    }
  }
}

__global__ void filter_kernel(int* input, int* output, int n, int* outputSize)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int val = input[i];
    uint32_t j;
    if (cond(val)) {
      uint32_t activeThreads = __activemask();
      uint32_t leader = __ffs(activeThreads) - 1;
      if (laneIdx() == leader) {
        int numActive = __popc(activeThreads);
        cuda::atomic_ref<int, cuda::thread_scope_device> outputSize_ref(*outputSize);
        j = outputSize_ref.fetch_add(numActive, cuda::memory_order_relaxed);
      }
      j = __shfl_sync(activeThreads, j, leader);
      uint32_t previousThreads = (1 << laneIdx()) - 1;
      uint32_t previousActiveThreads = activeThreads & previousThreads;
      int offset = __popc(previousActiveThreads);
      output[j + offset] = val;
    }
  }
}

__global__ void filter_kernel(int* input, int* output, int n, int* outputSize)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int val = input[i];
    if (cond(val)) {
      coalesced_group activeThreads = coalesced_threads();
      uint32_t j;
      if (activeThreads.thread_rank() == 0) {
        int numActive = activeThreads.size();
        cuda::atomic_ref<int, cuda::thread_scope_device> outputSize_ref(*outputSize);
        j = outputSize_ref.fetch_add(numActive, cuda::memory_order_relaxed);
      }
      j = activeThreads.shfl(j, 0);
      int offset = activeThreads.thread_rank();
      output[j + offset] = val;
    }
  }
}

#define BLOCK_DIM 256

__global__ void filter_kernel(int* input, int* output, int n, int* outputSize)
{
  __shared__ int output_s[BLOCK_DIM];
  __shared__ int outputSize_s;
  if (threadIdx.x == 0) {
    outputSize_s = 0;
  }
  __syncthreads();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int val = input[i];
    if (cond(val)) {
      cuda::atomic_ref<int, cuda::thread_scope_block> outputSize_s_ref(outputSize_s);
      int j = outputSize_s_ref.fetch_add(1, cuda::memory_order_relaxed);
      output_s[j] = val;
    }
  }
  __syncthreads();
  __shared__ int j;
  if (threadIdx.x == 0) {
    cuda::atomic_ref<int, cuda::thread_scope_device> outputSize_ref(*outputSize);
    j = outputSize_ref.fetch_add(outputSize_s, cuda::memory_order_relaxed);
  }
  __syncthreads();
  if (threadIdx.x < outputSize_s) {
    output[j + threadIdx.x] = output_s[threadidx.x];
  }
}

__global__ void filter_kernel(int* input, int* output, int n, int* outputSize)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int val = input[i];
  uint8_t keep = cond(val) ? 1 : 0;
  int offset = gridExclusiveScan(keep);
  if (keep) {
    output[offset] = val;
  }
  if (i == n-1) {
    *outputSize = offset + keep;
  }
}
```

Ex12-1. Implement a stable filter with exclusive scan as three separate kernels: condition evaluation, exclusive scan, and 
output generation.  

Ex12-2. Implement stable filter as a single kernel by adding the filtering code into a one-pass scan kernel. What are the 
major advantages of a single-kernel implementation?  

Ex12-3. Apply privatization to the kernel in Exercise 2.  

Ex12-4. Apply thread coarsening to the kernel in Exercise 3.  
