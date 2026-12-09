# Parallel Jacobi Iterative Solver

## 1. Project Overview

This project is developed for the Parallel and Distributed Computing assignment at Tunku Abdul Rahman University of Management and Technology (TAR UMT).

The Jacobi iterative method is used to solve systems of linear equations (Ax = b). This project compares four implementations:

- Sequential
- OpenMP
- MPI
- CUDA

The purpose of this project is to study and compare the performance, scalability and numerical accuracy of different parallel computing approaches.

## 2. System Requirements

- Windows
- Visual Studio 2022
- C++ Compiler
- OpenMP
- Microsoft MPI (MS-MPI Runtime and SDK)
- NVIDIA CUDA Toolkit
- CUDA-compatible NVIDIA GPU
- Python 3
- Pandas
- Matplotlib
- Requests

Install the required Python libraries:

```
python -m pip install pandas matplotlib requests
```

## 3. Datasets and Testing

A total of 100 different matrix sizes are used in the main benchmark, ranging from 6 × 6 to 15,439 × 15,439.

The matrix data is obtained from the SuiteSparse Matrix Collection:

https://sparse.tamu.edu/

The datasets consist of:

- 25 original publicly available matrices.
- 75 principal submatrices extracted from publicly available matrices.

All matrix datasets are stored in Matrix Market (.mtx) format. No randomly generated matrix coefficients are used in the final benchmark.

The dataset information, original sources and extraction details are recorded in the dataset_manifest_final.csv file.

All required datasets are automatically downloaded from the GitHub repository by the Python benchmark script.

Each configuration is tested three times with one additional warm-up run. The warm-up run is not included in the average execution time.

The main benchmark uses the following configurations:

- Sequential – Serial execution.
- OpenMP – 8 threads using Static scheduling.
- MPI – 8 processes using Allgatherv.
- CUDA – 256 threads per block using Block per Row.

Additional scalability and programming model tests are designed using seven representative matrix sizes with three measured runs and one warm-up run per configuration.

## 4. How to Build

1. Download or clone this repository.
2. Open the solution file using Visual Studio 2022.
3. Make sure all required software and dependencies are installed.
4. Select Release and x64.
5. Rebuild the solution.
6. Ensure that all four executable files are available in the x64/Release folder.

## 5. How to Run the Benchmark

Open PowerShell in the project root directory and run:

```
python .\Scripts\benchmark.py
```

This script automatically downloads the required datasets from GitHub, runs the main benchmark for all four implementations, verifies numerical accuracy and saves the results as CSV files.

To test one dataset before running the complete benchmark, run:

```
python .\Scripts\benchmark.py --smoke
```

If the main benchmark is interrupted, run:

```
python .\Scripts\benchmark.py --resume
```

The script validates the saved partial results and continues testing the remaining datasets.

## 6. How to Run Scalability Testing

Open PowerShell in the project root directory and run:

```
python .\Scripts\scalability.py
```

This script evaluates different parallel configurations and programming models.

OpenMP:

- Static
- Dynamic
- SPMD
- 1, 2, 4, 8 and 16 threads

MPI:

- Allgatherv
- Allgatherv Reciprocal
- 1, 2, 4, 8 and 16 processes

CUDA:

- Thread per Row
- Block per Row
- 64, 128, 256 and 512 threads per block

The scalability results and graphs are saved in the Results/Scalability_External and Graphs/Scalability_External folders.

## 7. How to Generate Graphs

Open PowerShell in the project root directory and run:

```
python .\Scripts\plot_graphs.py
```

The generated main benchmark graphs will be saved in the Graphs folder.

## 8. Project Structure

- **Common** – Shared header files and utilities.
- **Jacobi_Sequential** – Sequential source code.
- **Jacobi_OpenMP** – OpenMP source code.
- **Jacobi_MPI** – MPI source code.
- **Jacobi_CUDA** – CUDA source code.
- **Scripts** – Python benchmark, scalability testing and graph generation scripts.
- **datasets_final** – Prepared matrix datasets hosted on GitHub.
- **datasets_downloaded** – Automatically downloaded matrix datasets.
- **Results** – Experimental results in CSV format.
- **Graphs** – Performance comparison graphs.
- **dataset_manifest_final.csv** – Dataset information and original source records.

## 9. Performance Analysis

The performance of each implementation is evaluated based on:

- Execution Time
- Speedup
- Parallel Efficiency
- Scalability
- Convergence
- Numerical Accuracy
- Time Reduction
- Iteration Throughput
- Timing Variability

The sequential implementation serves as the baseline for performance comparison.

Numerical correctness is verified using a relative residual tolerance of 1 × 10⁻⁶ and a maximum absolute error tolerance of 1 × 10⁻⁵.

## 10. GitHub Repository

The source code and prepared matrix datasets are hosted at:

https://github.com/ZHIKANG24/Parallel-Jacobi-Iterative-Solver

## 11. Academic Purpose

This project is developed for academic and educational purposes. The original matrix data is obtained from the SuiteSparse Matrix Collection, with source information recorded in the dataset manifest.