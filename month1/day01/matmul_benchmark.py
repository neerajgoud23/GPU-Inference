import numpy as np
import time

def matmul_python(A,B):
    M , K = len(A), len(A[0])
    K2 , N = len(B), len(B[0])
    assert K == K2
    C = [[0.0 for _ in range(N)] for _ in range(M)]

    for i in range(M):
        for j in range(N):
            for k in range(K):
                C[i][j] += A[i][k] * B[k][j]

    return C


def matmul_numpy(A,B):
    M, K = A.shape
    K2, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)

    for i in range(M):
        for j in range(N):
            for k in range(K):
                C[i, j] += A[i, k] * B[k, j]

    return C

def matmul_numpy_vectorized(A,B):
    return A @ B

def benchmark(name, fn, A, B, n_runs=1):
    fn(A, B)
    start = time.perf_counter()
    for _ in range(n_runs):
        result = fn(A, B)
    elapsed = (time.perf_counter() - start) / n_runs
    print(f"{name:30s}  {elapsed*1000:10.2f} ms")
    return result, elapsed


if __name__ == "__main__":
    SIZE = 128

    np.random.seed(0)  
    A_np = np.random.rand(SIZE, SIZE).astype(np.float32)
    B_np = np.random.rand(SIZE, SIZE).astype(np.float32)

    A_py = A_np.tolist()
    B_py = B_np.tolist()

    _, t_py = benchmark("Pure Python loops",       matmul_python,           A_py, B_py)
    _, t_naive = benchmark("NumPy arrays + loops", matmul_numpy,      A_np, B_np)
    _, t_vec = benchmark("NumPy vectorized (@)",   matmul_numpy_vectorized, A_np, B_np, n_runs=10)

    print()
    print(f"Vectorized is {t_py / t_vec:>6.0f}x faster than pure Python")
    print(f"Vectorized is {t_naive / t_vec:>6.0f}x faster than NumPy + loops")
    print()
    print("The lesson: speed doesn't come from using NumPy arrays.")
    print("It comes from handing NumPy the WHOLE operation at once,")
    print("so its C code can use SIMD, caching, and BLAS.")

    
