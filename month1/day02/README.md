# Day 02: NumPy Strides & Broadcasting Deep Dive

## What I Explored

**Strides** — how NumPy represents memory layout using byte offsets per dimension, and how operations like `.T` create views (no copy) by just swapping strides.

**Broadcasting** — how NumPy implicitly expands dimensions to match shapes, enabling vectorized operations without explicit loops.

## Notebook: [strides_deep_dive.ipynb](strides_deep_dive.ipynb)

### Concepts Covered

| Topic | Key Insight |
|---|---|
| Strides | A `(2,3)` float32 array has strides `(12, 4)` — 12 bytes to next row, 4 bytes to next element |
| Transpose as view | `a.T` flips strides to `(4, 12)` and shares memory — no data copy |
| Contiguous arrays | `np.ascontiguousarray()` forces a copy into C-contiguous layout |
| Bias addition | `(32, 128) + (128,)` broadcasts bias across all 32 rows |
| Batch normalization | Normalize along axis 0 using mean/std per feature |
| Outer product | `a[:, None] * b[None, :]` — same mechanism as computing attention scores |

### Performance: Python Loop vs Broadcasting

Matrix-vector operation on a 1000×1000 float32 matrix:

| Method | Time |
|---|---|
| Python nested loop | ~519 ms |
| NumPy broadcast (`matrix + bias`) | ~3.4 ms |

**~150x speedup** from broadcasting — NumPy delegates to optimized C/BLAS routines and avoids Python interpreter overhead.

## Key Takeaway

Understanding strides explains why transposes are free but certain operations (like matrix multiply after transpose) may be slower due to non-contiguous memory access patterns — directly relevant to GPU kernel optimization.
