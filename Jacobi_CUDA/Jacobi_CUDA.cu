
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/reduce.h>
#include <cuda/functional>
#include <math_constants.h>

#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <map>
#include <sstream>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <limits>
#include <chrono>
#include <filesystem>
#include <utility>

#include "../Common/MatrixUtils.h"
#include "../Common/BenchmarkUtils.h"
#include "../Common/SolverTypes.h"

using namespace std;
using namespace Jacobi;


// ============================================
// 1. CUDA Error Checking
// ============================================

void checkCuda(cudaError_t error)
{
    if (error != cudaSuccess)
    {
        throw runtime_error(
            cudaGetErrorString(error)
        );
    }
}


// ============================================
// 2. Automatic GPU Memory Management
// ============================================

template<class T>
struct DeviceBuffer
{
    T* ptr = nullptr;

    explicit DeviceBuffer(size_t n)
    {
        checkCuda(
            cudaMalloc(
                reinterpret_cast<void**>(&ptr),
                n * sizeof(T)
            )
        );
    }

    ~DeviceBuffer()
    {
        if (ptr)
            cudaFree(ptr);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;

    DeviceBuffer& operator=(
        const DeviceBuffer&
        ) = delete;
};


// ============================================
// 3. GPU Model 1 - Thread per Row
// ============================================

__global__ void rowKernel(
    const double* A,
    const double* b,
    const double* x,
    double* y,
    int n)
{
    int i =
        blockIdx.x * blockDim.x +
        threadIdx.x;

    if (i < n)
    {
        double sum = 0.0;

        for (int j = 0; j < n; ++j)
        {
            if (j != i)
            {
                sum += A[
                    static_cast<size_t>(i) * n + j
                ] * x[j];
            }
        }

        y[i] =
            (b[i] - sum) /
            A[static_cast<size_t>(i) * n + i];
    }
}


// ============================================
// 4. GPU Model 2 - Block per Row
// ============================================

__global__ void blockKernel(
    const double* A,
    const double* b,
    const double* x,
    double* y,
    int n)
{
    int i = blockIdx.x;

    int tid = threadIdx.x;

    extern __shared__ double sharedSum[];

    double sum = 0.0;

    // Each thread computes part of one row

    for (int j = tid;
        j < n;
        j += blockDim.x)
    {
        if (j != i)
        {
            sum += A[
                static_cast<size_t>(i) * n + j
            ] * x[j];
        }
    }

    sharedSum[tid] = sum;

    __syncthreads();

    // Shared memory parallel reduction

    for (int stride = blockDim.x / 2;
        stride > 0;
        stride /= 2)
    {
        if (tid < stride)
        {
            sharedSum[tid] +=
                sharedSum[tid + stride];
        }

        __syncthreads();
    }

    if (tid == 0)
    {
        y[i] =
            (b[i] - sharedSum[0]) /
            A[static_cast<size_t>(i) * n + i];
    }
}


// ============================================
// 5. Parallel GPU Residual Kernel
// ============================================

__global__ void residualKernel(
    const double* A,
    const double* b,
    const double* x,
    double* output,
    int n)
{
    int i =
        blockIdx.x * blockDim.x +
        threadIdx.x;

    if (i < n)
    {
        double sum = 0.0;

        for (int j = 0; j < n; ++j)
        {
            sum += A[
                static_cast<size_t>(i) * n + j
            ] * x[j];
        }

        double error = fabs(sum - b[i]);

        output[i] =
            isfinite(error)
            ? error
            : CUDART_INF;
    }
}


// ============================================
// 6. CUDA Parallel Jacobi Solver
// ============================================

SolverResult solveCUDA(
    const MatrixData& data,
    const SolverConfig& config,
    int mode)
{
    if (!validateConfig(config) ||
        !checkDiagonalDominance(data))
    {
        throw invalid_argument(
            "Invalid matrix or configuration."
        );
    }

    if (mode != 1 && mode != 2)
    {
        throw invalid_argument(
            "Invalid CUDA programming model."
        );
    }

    int n = data.n;

    int blockSize = config.blockSize;

    cudaDeviceProp properties{};

    int device;

    checkCuda(cudaGetDevice(&device));

    checkCuda(
        cudaGetDeviceProperties(
            &properties, device
        )
    );

    if (blockSize < 1 ||
        blockSize > properties.maxThreadsPerBlock ||
        (blockSize & (blockSize - 1)))
    {
        throw invalid_argument(
            "Unsupported CUDA block size."
        );
    }

    // Allocate GPU memory

    DeviceBuffer<double> A(data.A.size());

    DeviceBuffer<double> b(n);

    DeviceBuffer<double> oldSolution(n);

    DeviceBuffer<double> newSolution(n);

    DeviceBuffer<double> errors(n);

    double* x = oldSolution.ptr;

    double* y = newSolution.ptr;

    int gridSize =
        (n + blockSize - 1) / blockSize;

    SolverResult result;

    result.implementation = "CUDA";

    result.programmingModel =
        mode == 1
        ? "Thread per Row"
        : "Block per Row";

    result.matrixSize = n;

    result.blockSize = blockSize;

    // One GPU device
    // Block size is recorded separately

    result.requestedWorkers = 1;

    result.actualWorkers = 1;

    // Copy coefficient matrix to GPU

    checkCuda(
        cudaMemcpy(
            A.ptr,
            data.A.data(),
            data.A.size() * sizeof(double),
            cudaMemcpyHostToDevice
        )
    );

    // Copy constant vector to GPU

    checkCuda(
        cudaMemcpy(
            b.ptr,
            data.b.data(),
            n * sizeof(double),
            cudaMemcpyHostToDevice
        )
    );

    // Initialize solution with zeros

    checkCuda(
        cudaMemset(
            x, 0, n * sizeof(double)
        )
    );

    checkCuda(cudaDeviceSynchronize());

    // Solver timing excludes initial transfers

    auto start =
        chrono::steady_clock::now();

    double maxB = 0.0;

    for (double value : data.b)
    {
        maxB = max(maxB, abs(value));
    }

    // GPU residual with parallel maximum reduction

    auto calculateResidual = [&]()
        {
            residualKernel << <gridSize, blockSize >> > (
                A.ptr,
                b.ptr,
                x,
                errors.ptr,
                n
                );

            checkCuda(cudaGetLastError());

            auto ptr =
                thrust::device_pointer_cast(
                    errors.ptr
                );

            double maximum =
                thrust::reduce(
                    ptr,
                    ptr + n,
                    0.0,
                    cuda::maximum<double>()
                );

            return maxB > 0.0
                ? maximum / maxB
                : maximum;
        };

    double residual = calculateResidual();

    // Record initial convergence history

    if (config.recordHistory)
    {
        result.convergenceHistory.push_back(
            residual
        );
    }

    // Main Jacobi iteration

    while (isfinite(residual) &&
        residual > config.tolerance &&
        result.iterations < config.maxIterations)
    {
        if (mode == 1)
        {
            rowKernel << <gridSize, blockSize >> > (
                A.ptr,
                b.ptr,
                x,
                y,
                n
                );
        }
        else
        {
            blockKernel << <
                n,
                blockSize,
                blockSize * sizeof(double)
                >> > (
                    A.ptr,
                    b.ptr,
                    x,
                    y,
                    n
                    );
        }

        checkCuda(cudaGetLastError());

        // Swap GPU solution pointers

        swap(x, y);

        ++result.iterations;

        residual = calculateResidual();

        if (config.recordHistory)
        {
            result.convergenceHistory.push_back(
                residual
            );
        }
    }

    checkCuda(cudaDeviceSynchronize());

    auto end =
        chrono::steady_clock::now();

    result.executionTime =
        chrono::duration<double>(
            end - start
        ).count();

    // Retrieve final solution

    result.solution.resize(n);

    checkCuda(
        cudaMemcpy(
            result.solution.data(),
            x,
            n * sizeof(double),
            cudaMemcpyDeviceToHost
        )
    );

    // Independent CPU correctness verification

    result.relativeResidual =
        verifyResidual(
            data,
            result.solution
        );

    result.maximumError =
        calculateMaxError(
            result.solution,
            data.expected
        );

    result.converged =
        isfinite(result.relativeResidual) &&
        result.relativeResidual <=
        config.tolerance;

    result.accuracyPassed =
        result.converged &&
        result.maximumError <= ERROR_TOLERANCE;

    return result;
}


// ============================================
// 7. Validated Integer Input
// ============================================

int readInt(
    const string& prompt,
    int minimum,
    int maximum)
{
    while (true)
    {
        cout << prompt;

        string line;

        if (!getline(cin, line))
            throw runtime_error(
                "Input closed."
            );

        istringstream input(line);

        int value;

        char extra;

        if ((input >> value) &&
            !(input >> extra) &&
            value >= minimum &&
            value <= maximum)
        {
            return value;
        }

        cout << "Invalid input. Enter a value from "
            << minimum << " to "
            << maximum << ".\n";
    }
}


// ============================================
// 8. Display GPU Information
// ============================================

void displayGPUInformation()
{
    int device;

    cudaDeviceProp properties{};

    checkCuda(cudaGetDevice(&device));

    checkCuda(
        cudaGetDeviceProperties(
            &properties,
            device
        )
    );

    cout << "\n========== GPU INFORMATION ==========\n";

    cout << "GPU Name           : "
        << properties.name << '\n';

    cout << "Multiprocessors    : "
        << properties.multiProcessorCount
        << '\n';

    cout << "Total VRAM         : "
        << properties.totalGlobalMem /
        (1024.0 * 1024.0)
        << " MiB\n";

    cout << "Compute Capability : "
        << properties.major << "."
        << properties.minor << '\n';

    cout << "Max Threads/Block  : "
        << properties.maxThreadsPerBlock
        << '\n';

    cout << "Warp Size          : "
        << properties.warpSize << '\n';

    cout << "=====================================\n";
}


// ============================================
// 9. Load Sequential Benchmark
// ============================================

map<int, double> loadBaseline(const filesystem::path& path)
{
    ifstream file(path);

    if (!file)
        throw runtime_error(
            "Run Sequential Benchmark first."
        );

    map<int, double> baseline;

    string line;

    getline(file, line);

    while (getline(file, line))
    {
        stringstream stream(line);

        vector<string> columns;

        string value;

        while (getline(stream, value, ','))
            columns.push_back(value);

        if (columns.size() >= 19 &&
            columns[0] == "Sequential" &&
            columns[14] == "PASSED")
        {
            double time = stod(columns[7]);

            if (isfinite(time) && time > 0)
            {
                baseline[
                    stoi(columns[2])
                ] = time;
            }
        }
    }

    if (baseline.empty())
        throw runtime_error("No valid sequential benchmark results.");

    return baseline;
}


// ============================================
// 10. Display Solver Results
// ============================================

void show(const SolverResult& result)
{
    cout << "\n========== CUDA SOLVER RESULTS ==========\n";

    cout << scientific << setprecision(8);

    cout << "Implementation     : "
        << result.implementation << '\n';

    cout << "Programming Model  : "
        << result.programmingModel << '\n';

    cout << "Matrix Size        : "
        << result.matrixSize << " x "
        << result.matrixSize << '\n';

    cout << "CUDA Block Size    : "
        << result.blockSize << '\n';

    cout << "Iterations         : "
        << result.iterations << '\n';

    cout << "Execution Time (s) : "
        << result.executionTime << '\n';

    cout << "Relative Residual  : "
        << result.relativeResidual << '\n';

    cout << "Maximum Error      : "
        << result.maximumError << '\n';

    cout << "Convergence        : "
        << (result.converged
            ? "CONVERGED"
            : "NOT CONVERGED")
        << '\n';

    cout << "Accuracy           : "
        << (result.accuracyPassed
            ? "PASSED" : "FAILED")
        << '\n';

    cout << "\nSolution Preview:\n";

    for (size_t i = 0;
        i < min(size_t(5),
            result.solution.size());
        ++i)
    {
        cout << "x[" << i << "] = "
            << result.solution[i] << '\n';
    }

    cout << "=========================================\n";
}


// ============================================
// 11. Save Convergence History
// ============================================

void saveHistory(
    const SolverResult& result,
    const string& fileName)
{
    auto path = getCSVPath(fileName);

    ofstream file(path);

    if (!file)
        throw runtime_error(
            "Cannot create convergence CSV."
        );

    file << "Iteration,Relative Residual\n";

    file << scientific << setprecision(12);

    for (size_t i = 0;
        i < result.convergenceHistory.size();
        ++i)
    {
        file << i << ','
            << result.convergenceHistory[i]
            << '\n';
    }

    file.close();

    if (!file)
        throw runtime_error(
            "Convergence CSV write failed."
        );

    cout << "\nCSV saved to:\n"
        << path.string() << '\n';
}


// ============================================
// 12. Benchmark Statistics and CSV
// ============================================

bool writeResult(
    ofstream& file,
    const vector<SolverResult>& runs,
    double baseline)
{
    if (runs.empty())
    {
        throw invalid_argument(
            "No benchmark results."
        );
    }

    vector<double> times;

    double worstResidual = 0.0;

    double worstError = 0.0;

    double iterations = 0.0;

    bool passed = true;

    const auto& first = runs.front();

    for (const auto& result : runs)
    {
        times.push_back(
            result.executionTime
        );

        worstResidual = max(
            worstResidual,
            result.relativeResidual
        );

        worstError = max(
            worstError,
            result.maximumError
        );

        iterations += result.iterations;

        passed =
            passed && result.accuracyPassed;
    }

    BenchmarkStats stats =
        calculateStatistics(times);

    iterations /= runs.size();

    file << scientific << setprecision(12);

    file << first.implementation << ','
        << first.programmingModel << ','
        << first.matrixSize << ','
        << first.requestedWorkers << ','
        << first.actualWorkers << ','
        << first.blockSize << ','
        << runs.size() << ','
        << stats.average << ','
        << stats.minimum << ','
        << stats.maximum << ','
        << stats.standardDeviation << ','
        << iterations << ','
        << worstResidual << ','
        << worstError << ','
        << (passed ? "PASSED" : "FAILED")
        << ',';

    cout << "\n========== BENCHMARK RESULTS ==========\n";

    cout << "Model          : "
        << first.programmingModel << '\n';

    cout << "Matrix Size    : "
        << first.matrixSize << '\n';

    cout << "Block Size     : "
        << first.blockSize << '\n';

    cout << scientific << setprecision(6);

    cout << "Average Time   : "
        << stats.average << " s\n";

    cout << "Minimum Time   : "
        << stats.minimum << " s\n";

    cout << "Maximum Time   : "
        << stats.maximum << " s\n";

    cout << "Std Deviation  : "
        << stats.standardDeviation << '\n';

    if (passed)
    {
        double speedup = calculateSpeedup(
            baseline,
            stats.average
        );

        double reduction = calculateTimeReduction(
            baseline,
            stats.average
        );

        // CPU-style efficiency is not applicable
        // to CUDA block size

        file << speedup << ",,"
            << reduction;

        cout << "Speedup        : "
            << speedup << "x\n";

        cout << "Time Reduction : "
            << reduction << "%\n";
    }
    else
    {
        file << ",,";
    }

    double ips =
        stats.average > 0.0 ? iterations / stats.average : 0.0;

    file << ','
        << ips
        << '\n';

    file.flush();

    if (!file)
        throw runtime_error(
            "Benchmark CSV write failed."
        );

    cout << "Iterations/s   : "
        << ips << '\n';

    cout << "Accuracy       : "
        << (passed ? "PASSED" : "FAILED")
        << '\n';

    cout << "=======================================\n";
    return passed;
}


// ============================================
// 13. Display Main Menu
// ============================================

void displayMenu()
{
    cout << "\n==========================================\n";
    cout << "    PARALLEL JACOBI ITERATIVE SOLVER\n";
    cout << "          CUDA IMPLEMENTATION\n";
    cout << "==========================================\n";

    cout << "[1] Solve Single Matrix\n";
    cout << "[2] Automatic Performance Benchmark\n";
    cout << "[3] Correctness Testing - Both Models\n";
    cout << "[4] View Results Directory\n";
    cout << "[5] Block Size and Model Comparison\n";
    cout << "[6] GPU Information\n";
    cout << "[0] Exit\n";

    cout << "==========================================\n";
}


// ============================================
// 14. Main Program
// ============================================

string readDatasetPath(const string& prompt)
{
    cout << prompt;
    string path;
    if (!getline(cin, path) || path.empty())
        throw invalid_argument("Dataset path is required.");
    if (path.size() >= 2 && path.front() == '"' && path.back() == '"')
        path = path.substr(1, path.size() - 2);
    return path;
}

vector<string> listDatasets(const string& folder)
{
    vector<string> files;
    for (const auto& entry : filesystem::directory_iterator(folder))
        if (entry.is_regular_file() && entry.path().extension() == ".mtx")
            files.push_back(entry.path().string());
    sort(files.begin(), files.end());
    if (files.empty()) throw runtime_error("No .mtx datasets found.");
    return files;
}

int parseArgument(const string& value, int lo, int hi)
{
    size_t used = 0;
    int number = stoi(value, &used);
    if (used != value.size() || number < lo || number > hi)
        throw invalid_argument("Invalid numeric argument: " + value);
    return number;
}

int parseBlock(const string& value)
{
    int block = parseArgument(value, 64, 512);
    if (block != 64 && block != 128 && block != 256 && block != 512)
        throw invalid_argument("Block size must be 64, 128, 256 or 512.");
    return block;
}

int main(int argc, char* argv[])
{
    try
    {
        displayGPUInformation();

        const bool automated = argc > 1;
        while (true)
        {
            int choice = 0;
            vector<string> datasets;
            vector<int> modes = { 1, 2 };
            vector<int> blocks = { 256 };
            filesystem::path outputPath, baselinePath;
            if (automated)
            {
                string command = argv[1];
                if (command == "--check" && argc == 5)
                {
                    choice = 3;
                    datasets.push_back(argv[2]);
                    blocks = { parseBlock(argv[3]) };
                    modes = { parseArgument(argv[4], 1, 2) };
                }
                else if (command == "--benchmark" && argc >= 7)
                {
                    choice = 2;
                    outputPath = argv[2];
                    baselinePath = argv[3];
                    blocks = { parseBlock(argv[4]) };
                    modes = { parseArgument(argv[5], 1, 2) };
                    for (int i = 6; i < argc; ++i) datasets.push_back(argv[i]);
                }
                else if (command == "--scalability" && argc >= 5)
                {
                    choice = 5;
                    outputPath = argv[2];
                    baselinePath = argv[3];
                    blocks.assign(CUDA_BLOCK_SIZES.begin(), CUDA_BLOCK_SIZES.end());
                    for (int i = 4; i < argc; ++i) datasets.push_back(argv[i]);
                }
                else throw invalid_argument("Usage: --check <dataset.mtx> <blockSize> <model> or --benchmark <output.csv> <sequential.csv> <blockSize> <model> <dataset.mtx> [more datasets] or --scalability <output.csv> <sequential.csv> <dataset.mtx> [more datasets]");
            }
            else
            {
                displayMenu();
                choice = readInt("Enter choice: ", 0, 6);
            }

            if (choice == 0)
                break;

            if (choice == 4)
            {
                cout << "\nResults Directory:\n"
                    << createResultsDirectory().string()
                    << '\n';

                continue;
            }

            if (choice == 6)
            {
                displayGPUInformation();

                continue;
            }

            SolverConfig config;

            config.recordHistory = choice == 1;

            if (!automated)
            {
                if (choice == 1)
                    datasets.push_back(readDatasetPath("Dataset file (.mtx): "));
                else
                    datasets = listDatasets(readDatasetPath("Dataset folder: "));
            }

            // Select individual model and block size

            if (!automated && (choice == 1 || choice == 2))
            {
                cout << "\nSelect Programming Model:\n";

                cout << "[1] Thread per Row\n";

                cout << "[2] Block per Row\n";

                modes =
                {
                    readInt(
                        "Select model: ", 1, 2
                    )
                };

                cout << "\nSelect CUDA Block Size:\n";

                cout << "[1] 64 Threads/Block\n";

                cout << "[2] 128 Threads/Block\n";

                cout << "[3] 256 Threads/Block\n";

                cout << "[4] 512 Threads/Block\n";

                int selection = readInt(
                    "Select block size: ", 1, 4
                );

                blocks =
                {
                    CUDA_BLOCK_SIZES.at(
                        selection - 1
                    )
                };
            }

            if (choice == 5)
            {
                blocks.assign(CUDA_BLOCK_SIZES.begin(), CUDA_BLOCK_SIZES.end());
            }

            bool benchmark =
                choice == 2 || choice == 5;

            map<int, double> baseline;

            ofstream file;

            filesystem::path benchmarkPath;

            if (benchmark)
            {
                cout << "\nLoading sequential baseline..."
                    << endl;

                if (!automated)
                {
                    baselinePath = getCSVPath("sequential_benchmark.csv");
                    outputPath = getCSVPath(choice == 5
                        ? "cuda_scalability.csv" : "cuda_benchmark.csv");
                }
                baseline = loadBaseline(baselinePath);
                benchmarkPath = outputPath;

                file.open(benchmarkPath);

                if (!file)
                    throw runtime_error(
                        "Cannot create benchmark CSV."
                    );

                writeCSVHeader(file);

                cout << "Sequential baseline loaded."
                    << endl;

                cout << "Starting CUDA benchmark..."
                    << endl;

                cout << "Warm-up Runs : "
                    << WARMUP_RUNS << endl;

                cout << "Measured Runs: "
                    << BENCHMARK_RUNS << endl;
            }

            int total = 0;

            int passed = 0;

            int totalCombinations =
                static_cast<int>(
                    datasets.size() *
                    blocks.size() *
                    modes.size()
                    );

            int currentCombination = 0;

            bool benchmarkPassed = true;
            for (const string& filename : datasets)
            {
                cout << "\nLoading dataset: " << filename << endl;
                MatrixData data = loadMatrix(filename);
                const int n = data.n;
                if (benchmark && !baseline.count(n))
                    throw runtime_error("Missing sequential baseline for size " + to_string(n));

                for (int blockSize : blocks)
                {
                    config.blockSize = blockSize;

                    for (int mode : modes)
                    {
                        ++currentCombination;

                        cout << "\n====================================\n";

                        cout << "Test Combination: "
                            << currentCombination
                            << "/" << totalCombinations
                            << endl;

                        cout << "Matrix Size: "
                            << n << " x " << n
                            << endl;

                        cout << "Block Size : "
                            << blockSize
                            << endl;

                        cout << "Model      : "
                            << (mode == 1
                                ? "Thread per Row"
                                : "Block per Row")
                            << endl;

                        cout << "====================================\n";

                        // Warm-up runs

                        if (benchmark)
                        {
                            for (int w = 0;
                                w < WARMUP_RUNS;
                                ++w)
                            {
                                cout << "Warm-up "
                                    << w + 1
                                    << "/" << WARMUP_RUNS
                                    << "..." << endl;

                                SolverResult warmup =
                                    solveCUDA(
                                        data,
                                        config,
                                        mode
                                    );

                                if (!warmup.accuracyPassed)
                                {
                                    throw runtime_error(
                                        "Warm-up test failed."
                                    );
                                }

                                cout << "Warm-up PASSED."
                                    << endl;
                            }
                        }

                        vector<SolverResult> runs;

                        int repetitions =
                            benchmark
                            ? BENCHMARK_RUNS
                            : 1;

                        // Official measured runs

                        for (int k = 0;
                            k < repetitions;
                            ++k)
                        {
                            SolverResult result =
                                solveCUDA(
                                    data,
                                    config,
                                    mode
                                );

                            if (!benchmark)
                            {
                                show(result);

                                ++total;

                                passed +=
                                    result.accuracyPassed;

                                if (choice == 1)
                                {
                                    saveHistory(
                                        result,
                                        "cuda_convergence_n" +
                                        to_string(n) +
                                        "_b" +
                                        to_string(blockSize) +
                                        "_m" +
                                        to_string(mode) +
                                        ".csv"
                                    );
                                }
                            }
                            else
                            {
                                cout << "Run "
                                    << k + 1
                                    << "/" << BENCHMARK_RUNS
                                    << " | Execution Time: "
                                    << scientific
                                    << setprecision(6)
                                    << result.executionTime
                                    << " s | "
                                    << (result.accuracyPassed
                                        ? "PASSED"
                                        : "FAILED")
                                    << endl;

                                result.solution.clear();

                                runs.push_back(
                                    move(result)
                                );
                            }
                        }

                        if (benchmark)
                        {
                            bool casePassed = writeResult(file, runs, baseline.at(n));
                            benchmarkPassed = benchmarkPassed && casePassed;
                        }
                    }
                }
            }

            // Correctness testing summary

            if (choice == 3)
            {
                cout << "\n====================================\n";
                cout << "      CORRECTNESS TEST SUMMARY\n";
                cout << "====================================\n";

                cout << "Total Tests : "
                    << total << '\n';

                cout << "Passed      : "
                    << passed << '\n';

                cout << "Failed      : "
                    << total - passed << '\n';

                cout << "Tests Passed: "
                    << passed << '/'
                    << total << '\n';

                cout << "Final Status: "
                    << (passed == total
                        ? "ALL TESTS PASSED"
                        : "SOME TESTS FAILED")
                    << '\n';

                cout << "====================================\n";
            }

            // Finalize benchmark CSV

            if (benchmark)
            {
                file.close();

                if (!file)
                    throw runtime_error(
                        "CSV finalization failed."
                    );

                cout << "\n====================================\n";
                cout << "       BENCHMARK COMPLETED\n";
                cout << "====================================\n";

                cout << "Total Combinations: "
                    << totalCombinations << endl;

                cout << "Total Measured Runs: "
                    << totalCombinations *
                    BENCHMARK_RUNS
                    << endl;

                cout << "CSV saved to:\n"
                    << benchmarkPath.string()
                    << endl;

                cout << "====================================\n";
            }
            if (automated)
                return (benchmark ? benchmarkPassed : (total > 0 && passed == total)) ? 0 : 1;
        }

        cout << "\nProgram terminated.\n";

        return 0;
    }
    catch (const exception& error)
    {
        cerr << "\nError: "
            << error.what() << '\n';

        return 1;
    }
}
