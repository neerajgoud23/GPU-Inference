# Day 01 — Matrix Multiplication Benchmark

---

## Tensor Anatomy

Every tensor has 5 key properties:

| Property | What it means |
|----------|---------------|
| **Shape** | Dimensions of the tensor (e.g. `(128, 128)`) |
| **Dtype** | Data type of each element (e.g. `float32`, `int8`) |
| **Strides** | Bytes to jump per dimension when traversing memory |
| **Size** | Total number of elements |
| **Nbytes** | Total memory in bytes |

### Strides
Strides = bytes to jump per dimension. This is how NumPy navigates flat memory as if it were multi-dimensional.

### Transpose Trick
Transposing a tensor doesn't move any data — it just **swaps the strides**. Free operation, useful for computation.

### Broadcasting
When dimensions don't match, NumPy uses **stride tricks** to "stretch" the smaller dimension across the larger one — without copying data.

> Used everywhere: LayerNorm, Attention masks, bias addition, and more.

---

## Dtypes Matter More Than You Think

| Format | Memory for a 7B model |
|--------|-----------------------|
| fp16   | 14 GB                 |
| int8   | 7 GB                  |
| int4   | 3.5 GB                |

Same model. 4× less memory. 4× more bandwidth available per second.
**This is why quantization matters.**

---

## Why Vectorization Wins

Python loops are slow because every operation goes through the Python interpreter: type checks, reference counting, object creation.

NumPy hands off the **whole operation** to C code that walks flat memory efficiently and uses SIMD CPU instructions.

> The 1000× speedup isn't about NumPy arrays — it's about **not running the Python interpreter inside the inner loop**.

---

## Benchmark Results

```
Pure Python loops             183.61 ms
NumPy arrays + loops         1090.82 ms
NumPy vectorized (@)            0.39 ms

Vectorized is    469x faster than pure Python
Vectorized is   2785x faster than NumPy + loops
```

**The lesson:** Speed doesn't come from using NumPy arrays.
It comes from handing NumPy the **whole operation at once**, so its C code can use SIMD, caching, and BLAS.
