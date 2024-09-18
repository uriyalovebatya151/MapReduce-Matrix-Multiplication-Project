# MapReduce Matrix Multiplication Project

## Overview

This project demonstrates the use of the MapReduce framework to solve the matrix multiplication problem.  
Matrix multiplication is a common computational task in fields like scientific computing, machine learning, and data analysis.  
We chose to implement this problem using the MapReduce paradigm to showcase how large-scale matrix operations can be efficiently parallelized across multiple threads.  

We developed the MapReduce framework as part of an operating systems course at the university.  
This framework supports parallel processing through the use of `map`, `reduce`, and `emit` operations.  
Building on that, we created the matrix multiplication client as part of this project to demonstrate a practical use case for the framework, showcasing its ability to handle common computational tasks like matrix multiplication efficiently in parallel.

## Features

- **Parallel Processing**: Efficient parallel computation of matrix multiplication using MapReduce.  
- **Scalability**: The solution is scalable and can be executed with a configurable number of worker threads.  
- **File Input**: Supports reading matrix data from files, allowing for easy experimentation with different matrices.  
- **Custom MapReduce Framework**: A simplified MapReduce framework is included, supporting the `map`, `reduce`, and `emit` operations, allowing for other computational tasks to be plugged into the system.  

## How It Works

### MapReduce for Matrix Multiplication

In this implementation, the matrix multiplication problem is transformed into a MapReduce problem:

1. **Map Phase**: 
    - Each element of the output matrix is computed by performing partial scalar products between corresponding rows of the first matrix and columns of the second matrix.  
    - Each `map` task calculates the scalar product of a row from Matrix A and a column from Matrix B and emits the partial result.  

2. **Reduce Phase**: 
    - The `reduce` tasks sum up the partial results for each element of the output matrix.  
    - The final matrix result is obtained after all reduce operations are completed.  

### Matrix Input Format

Matrices can either be hardcoded into the program or loaded from a file.  
If loading from a file, the file should be structured as follows:  

- **First line**: The dimensions of the matrices: `rows_A columns_A columns_B`
- **Subsequent lines**: Matrix A followed by Matrix B.

### Example input file:
2 3 2  
1 2 7  
3 4 8  
5 6  
7 8  
9 10  


This file represents two matrices: 
- Matrix A (2x3):  
1 2 7  
3 4 8

- Matrix B (3x2):  
5 6  
7 8  
9 10  


### Example Output

For the matrices above, the output matrix would be:

C[0][0] = 92  
C[0][1] = 102  
C[1][0] = 141  
C[1][1] = 157  


## File Structure
.  
├── Makefile                  # Build configuration for the project  
├── MapReduceFramework.h      # Header for the MapReduce framework  
├── MapReduceFramework.cpp    # Implementation of the MapReduce framework  
├── MapReduceClient.h         # Header for the matrix multiplication client  
├── MapReduceClient.cpp       # Implementation of the matrix multiplication client  
├── input.txt                 # Example input file for matrix multiplication  
└── README.md                 # This README file  



## How to Build

You can build the project using the provided `Makefile`. To compile the program:

```bash
make
```
This will generate the matrix_multiply executable.

## How to Run
1. **Run with default hardcoded matrices:**
```bash
./matrix_multiply
```

2. **Run with input from a file:**
```bash
./matrix_multiply input.txt
```


## Example Run
When running the program with the file input.txt (structured as described earlier), you will see output similar to the following:

Stage 1, 50.00%  
Stage 2, 100.00%  
Job done!  
C[0][0] = 92  
C[0][1] = 102  
C[1][0] = 141  
C[1][1] = 157  


This output shows the progress of the MapReduce job and the final result of the matrix multiplication.

## Project Motivation
Matrix multiplication is a common problem in parallel computing and is well-suited for the MapReduce model.  
By breaking down the problem into smaller, independent tasks that can be distributed across multiple workers, we can leverage the parallelism inherent in MapReduce to achieve efficient matrix multiplication, even for large matrices.

## Future Improvements
**Distributed Execution:** Extend the framework to support distributed execution across multiple machines.  
**Improved Performance:** Optimize the performance of the framework, especially in terms of memory management and scheduling of tasks.  
**Error Handling:** Add more comprehensive error handling for input files and matrix size mismatches.  
