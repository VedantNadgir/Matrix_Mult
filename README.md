# CUDA Matrix Multiplication

This project performs matrix multiplication using NVIDIA CUDA to accelerate computation on the GPU.

## 🧠 Overview

Given two matrices:
- **A** of dimensions `A_rows x A_cols`
- **B** of dimensions `A_cols x B_cols`

The program computes their product matrix **C** of dimensions `A_rows x B_cols`.

Matrix data is loaded from `.txt` files, computed on the GPU, and written to `result.txt`.

---

## 📂 Files

- `matrix_mult.cu` — CUDA source file containing the kernel and host logic.
- `Makefile` — For compiling the project with `nvcc`.
- `README.md` — You're reading it.
- `A.txt`, `B.txt` — Example input matrix files (you must create).
- `result.txt` — Output written here after execution.

---

## 🧪 Input Format

Matrix files must contain whitespace-separated float values, **one row per line**, e.g.:

**A.txt** (4×6):
-3.14159 2.71828 9.80665 -1.61803 0.57721 1.20205
42.0 -0.001 1.41421 -25.5 8.75 -11.111
-55.555 100.0 -13.606 7.38906 -2.30258 0.70711
17.89 -9.99 3.0 -0.42 6.02214 -1.0

**B.txt** (6×7):
-3.14159 2.71828 9.80665 -1.61803 0.57721 1.20205 -0.77216
42.0 -0.001 1.41421 -25.5 8.75 -11.111 5.319
-55.555 100.0 -13.606 7.38906 -2.30258 0.70711 -99.88
17.89 -9.99 3.0 -0.42 6.02214 -1.0 1.621
88.8 -4.5 0.123 7.89 -15.6 22.2 -33.3
-0.5 1.5 2.5 3.5 -4.5 5.5 -6.5

### 💻 Compile:
```bash
make
./matrix_mult A_rows A_cols B_cols A.txt B.txt
our Case: ./matrix_mult 4 6 7 A.txt B.txt

Output goes to result.txt.
