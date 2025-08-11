# Makefile for CUDA Matrix Multiplication
NVCC = nvcc
TARGET = matrix_mul
SRC = matrix_mult.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) -o $@ $^

clean:
	rm -f $(TARGET) result.txt
