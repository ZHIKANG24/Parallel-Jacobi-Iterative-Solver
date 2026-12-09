#include <iostream>
#include <iomanip>
#include <vector>
#include <chrono>
#include <fstream>
#include <limits>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <sstream>
#include <string>
#include <omp.h>
#include <map>
#include <filesystem>
#include <cstddef>

#ifndef _OPENMP
#error OpenMP is not enabled.
#endif

#include "../Common/MatrixUtils.h"
#include "../Common/BenchmarkUtils.h"
#include "../Common/SolverTypes.h"

using namespace std;
using namespace Jacobi;

enum class OpenMPModel
{
    LOOP_STATIC = 1,
    LOOP_DYNAMIC = 2,
    SPMD = 3
};

string getModelName(OpenMPModel model)
{
    switch (model)
    {
    case OpenMPModel::LOOP_STATIC:
        return "Loop Parallelism - Static";

    case OpenMPModel::LOOP_DYNAMIC:
        return "Loop Parallelism - Dynamic";

    case OpenMPModel::SPMD:
        return "SPMD - Persistent Region";

    default:
        return "Unknown Model";
    }
}

void configureThreads(int requestedThreads)
{
    if (requestedThreads <= 0)
    {
        throw invalid_argument(
            "Invalid thread count."
        );
    }

    omp_set_dynamic(0);
    omp_set_num_threads(requestedThreads);
}

void displaySystemInformation()
{
    cout << "\n========== OPENMP SYSTEM INFORMATION ==========\n";

    cout << "Logical Processors : "
        << omp_get_num_procs() << endl;

    cout << "Maximum Threads    : "
        << omp_get_max_threads() << endl;

    cout << "OpenMP Version Code: "
        << _OPENMP << endl;

    cout << "===============================================\n";
}


// ============================================
// 1. OpenMP Jacobi Solver
// ============================================


double calculateParallelResidual(
    const MatrixData& data,
    const vector<double>& x)
{
    const int n = data.n;

    double maxResidual = 0.0;
    double maxB = 0.0;

    int invalid = 0;

#pragma omp parallel reduction(|:invalid)
    {
        double localResidual = 0.0;
        double localMaxB = 0.0;

#pragma omp for schedule(static)
        for (int i = 0; i < n; i++)
        {
            double sum = 0.0;

            for (int j = 0; j < n; j++)
            {
                sum += data.A[
                    Jacobi::index(i, j, n)
                ] * x[j];
            }

            double residual =
                abs(sum - data.b[i]);

            if (!isfinite(residual))
            {
                invalid = 1;
            }
            else
            {
                localResidual = max(
                    localResidual,
                    residual
                );
            }

            localMaxB = max(
                localMaxB,
                abs(data.b[i])
            );
        }

#pragma omp critical
        {
            maxResidual = max(
                maxResidual,
                localResidual
            );

            maxB = max(
                maxB,
                localMaxB
            );
        }
    }

    if (invalid)
    {
        return numeric_limits<double>::infinity();
    }

    return maxB > 0.0
        ? maxResidual / maxB
        : maxResidual;
}

struct RowRange
{
    int startRow;
    int endRow;
};

RowRange calculateRowRange(
    int n,
    int threadID,
    int totalThreads)
{
    RowRange range;

    range.startRow = static_cast<int>(
        static_cast<long long>(n)
        * threadID / totalThreads
        );

    range.endRow = static_cast<int>(
        static_cast<long long>(n)
        * (threadID + 1) / totalThreads
        );

    return range;
}

void testSPMDRowDistribution()
{
    const int n = 1025;
    const int requestedThreads = 4;

    configureThreads(requestedThreads);

    vector<int> rowCounts(requestedThreads, 0);

    int actualThreads = 1;

#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int threads = omp_get_num_threads();

#pragma omp single
        {
            actualThreads = threads;
        }

        RowRange range =
            calculateRowRange(n, tid, threads);

        rowCounts[tid] =
            range.endRow - range.startRow;
    }

    int totalRows = 0;

    cout << "\n========== SPMD ROW DISTRIBUTION ==========\n";

    for (int t = 0; t < actualThreads; t++)
    {
        cout << "Thread " << t
            << ": " << rowCounts[t]
            << " rows\n";

        totalRows += rowCounts[t];
    }

    cout << "Total Rows: " << totalRows << endl;

    cout << "Status: "
        << (totalRows == n ? "PASSED" : "FAILED")
        << endl;
}

void testSPMDSynchronization()
{
    const int n = 1025, rounds = 10;
    configureThreads(4);
    vector<int> values(n, 0);
    bool passed = true;
#pragma omp parallel
    {
        RowRange range = calculateRowRange(n, omp_get_thread_num(), omp_get_num_threads());
        for (int round = 1; round <= rounds; ++round)
        {
            for (int i = range.startRow; i < range.endRow; ++i) values[i] = round;
#pragma omp barrier
#pragma omp single
            { for (int v : values) if (v != round) passed = false; }
        }
    }
    cout << "SPMD synchronization: " << (passed ? "PASSED" : "FAILED") << endl;
}

SolverResult solveOpenMPLoop(
    const MatrixData& data,
    const SolverConfig& config,
    OpenMPModel model)
{
    if (!validateConfig(config))
    {
        throw invalid_argument(
            "Invalid solver configuration."
        );
    }

    if (!checkDiagonalDominance(data))
    {
        throw invalid_argument(
            "Invalid coefficient matrix."
        );
    }

    SolverResult result;

    result.implementation = "OpenMP";
    result.programmingModel = getModelName(model);
    result.matrixSize = data.n;
    result.requestedWorkers = config.workers;
    result.actualWorkers = 1;

    configureThreads(config.workers);

    if (model != OpenMPModel::LOOP_STATIC &&
        model != OpenMPModel::LOOP_DYNAMIC)
    {
        throw invalid_argument("Invalid loop parallelism model.");
    }

    int n = data.n;

    vector<double> x_old(n, 0.0);
    vector<double> x_new(n, 0.0);

    auto start = chrono::steady_clock::now();

    double residual = calculateParallelResidual(data, x_old);

    if (config.recordHistory)
    {
        result.convergenceHistory.push_back(residual);
    }

    while (std::isfinite(residual) &&
        residual > config.tolerance &&
        result.iterations < config.maxIterations)
    {
#pragma omp parallel
        {
#pragma omp single
            {
                result.actualWorkers = omp_get_num_threads();
            }

            if (model == OpenMPModel::LOOP_STATIC)
            {
#pragma omp for schedule(static)
                for (int i = 0; i < n; i++)
                {
                    double sum = 0.0;

                    for (int j = 0; j < n; j++)
                    {
                        if (i != j)
                        {
                            sum += data.A[
                                Jacobi::index(i, j, n)
                            ] * x_old[j];
                        }
                    }

                    x_new[i] = (data.b[i] - sum)
                        / data.A[
                            Jacobi::index(i, i, n)
                        ];
                }
            }
            else
            {
#pragma omp for schedule(dynamic, 1)
                for (int i = 0; i < n; i++)
                {
                    double sum = 0.0;

                    for (int j = 0; j < n; j++)
                    {
                        if (i != j)
                        {
                            sum += data.A[
                                Jacobi::index(i, j, n)
                            ] * x_old[j];
                        }
                    }

                    x_new[i] = (data.b[i] - sum)
                        / data.A[
                            Jacobi::index(i, i, n)
                        ];
                }
            }
        }
        x_old.swap(x_new);

        result.iterations++;

        residual = calculateParallelResidual(data, x_old);

        if (config.recordHistory)
        {
            result.convergenceHistory.push_back(residual);
        }
    }

    auto end = chrono::steady_clock::now();

    result.executionTime =
        chrono::duration<double>(
            end - start
        ).count();

    result.solution = x_old;

    result.relativeResidual =
        verifyResidual(data, result.solution);

    result.maximumError =
        calculateMaxError(
            result.solution,
            data.expected
        );

    result.converged =
        isfinite(result.relativeResidual) &&
        result.relativeResidual <= config.tolerance;

    result.accuracyPassed =
        result.converged &&
        result.maximumError <= ERROR_TOLERANCE;

    return result;
}


// ============================================
// 2. Validated Integer Input
// ============================================

// Persistent SPMD: each worker owns a contiguous range of rows.
SolverResult solveOpenMPSPMD(const MatrixData& data, const SolverConfig& config)
{
    if (!validateConfig(config) || !checkDiagonalDominance(data))
        throw invalid_argument("Invalid solver configuration or matrix.");
    configureThreads(config.workers);
    const int n = data.n;
    SolverResult result;
    result.implementation = "OpenMP";
    result.programmingModel = getModelName(OpenMPModel::SPMD);
    result.matrixSize = n;
    result.requestedWorkers = config.workers;
    vector<double> x_old(n, 0.0), x_new(n, 0.0);
    vector<double> partial(config.workers, 0.0);
    if (config.recordHistory)
        result.convergenceHistory.reserve(static_cast<size_t>(config.maxIterations) + 1);
    double maxB = 0.0;
    double residual = 0.0;
    bool done = false;
    auto start = chrono::steady_clock::now();
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        const RowRange range = calculateRowRange(n, tid, nt);
#pragma omp single
        {
            result.actualWorkers = nt;
            for (double v : data.b) maxB = max(maxB, abs(v));
        }
        double initial = 0.0;
        for (int i = range.startRow; i < range.endRow; ++i)
        {
            double sum = 0.0;
            for (int j = 0; j < n; ++j)
                sum += data.A[Jacobi::index(i, j, n)] * x_old[j];
            initial = max(initial, abs(sum - data.b[i]));
        }
        partial[tid] = initial;
#pragma omp barrier
#pragma omp single
        {
            double global = 0.0;
            for (int t = 0; t < nt; ++t) global = max(global, partial[t]);
            residual = maxB > 0.0 ? global / maxB : global;
            if (config.recordHistory) result.convergenceHistory.push_back(residual);
            done = residual <= config.tolerance;
        }
        while (!done)
        {
            for (int i = range.startRow; i < range.endRow; ++i)
            {
                double sum = 0.0;
                for (int j = 0; j < n; ++j)
                    if (i != j) sum += data.A[Jacobi::index(i, j, n)] * x_old[j];
                x_new[i] = (data.b[i] - sum) / data.A[Jacobi::index(i, i, n)];
            }
#pragma omp barrier
#pragma omp single
            { x_old.swap(x_new); }
            double local = 0.0;
            for (int i = range.startRow; i < range.endRow; ++i)
            {
                double sum = 0.0;
                for (int j = 0; j < n; ++j)
                    sum += data.A[Jacobi::index(i, j, n)] * x_old[j];
                double r = abs(sum - data.b[i]);
                if (!isfinite(r)) local = numeric_limits<double>::infinity();
                else local = max(local, r);
            }
            partial[tid] = local;
#pragma omp barrier
#pragma omp single
            {
                double global = 0.0;
                for (int t = 0; t < nt; ++t) global = max(global, partial[t]);
                residual = maxB > 0.0 ? global / maxB : global;
                ++result.iterations;
                if (config.recordHistory) result.convergenceHistory.push_back(residual);
                done = !isfinite(residual) || residual <= config.tolerance ||
                    result.iterations >= config.maxIterations;
            }
        }
    }
    result.executionTime = chrono::duration<double>(chrono::steady_clock::now() - start).count();
    result.solution = x_old;
    result.relativeResidual = verifyResidual(data, result.solution);
    result.maximumError = calculateMaxError(result.solution, data.expected);
    result.converged = isfinite(result.relativeResidual) && result.relativeResidual <= config.tolerance;
    result.accuracyPassed = result.converged && result.maximumError <= ERROR_TOLERANCE;
    return result;
}

SolverResult solveOpenMP(
    const MatrixData& data,
    const SolverConfig& config,
    OpenMPModel model)
{
    switch (model)
    {
    case OpenMPModel::LOOP_STATIC:
    case OpenMPModel::LOOP_DYNAMIC:
        return solveOpenMPLoop(
            data,
            config,
            model
        );

    case OpenMPModel::SPMD:
        return solveOpenMPSPMD(data, config);

    default:
        throw invalid_argument(
            "Invalid OpenMP programming model."
        );
    }
}

int readInteger(
    const string& message,
    int minimum,
    int maximum)
{
    while (true)
    {
        cout << message;

        string line;

        if (!getline(cin, line))
        {
            throw runtime_error(
                "Input stream closed."
            );
        }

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


OpenMPModel selectModel()
{
    cout << "\nSelect OpenMP Programming Model:\n";
    cout << "[1] Loop Parallelism - Static\n";
    cout << "[2] Loop Parallelism - Dynamic\n";
    cout << "[3] SPMD - Persistent Parallel Region\n";
    return static_cast<OpenMPModel>(readInteger("Enter model (1 - 3): ", 1, 3));
}

// ============================================
// 3. Display Header
// ============================================

void displayHeader()
{
    cout << "\n";
    cout << "====================================================\n";
    cout << "        PARALLEL JACOBI ITERATIVE SOLVER\n";
    cout << "             OpenMP Implementation\n";
    cout << "====================================================\n";
    cout << "    AMCS2103 Parallel and Distributed Computing\n";
    cout << "====================================================\n";
}


// ============================================
// 4. Display Main Menu
// ============================================

void displayMenu()
{
    cout << "\n";
    cout << "[1] Solve Single Matrix\n";
    cout << "[2] Automatic Performance Benchmark\n";
    cout << "[3] Correctness Testing\n";
    cout << "[4] View Results Directory\n";
    cout << "[5] Thread Scalability and Model Comparison\n";
    cout << "[6] System Information\n";
    cout << "[0] Exit\n";
    cout << "\n";
}


// ============================================
// 5. Display System Configuration
// ============================================

void displayConfiguration(
    const MatrixData& data,
    const SolverConfig& config)
{
    cout << "\n";
    cout << "------------- SYSTEM CONFIGURATION --------------\n";

    cout << left << setw(28)
        << "Implementation"
        << ": OpenMP\n";

    cout << setw(28)
        << "Matrix Size"
        << ": " << data.n
        << " x " << data.n << endl;

    cout << setw(28)
        << "Requested CPU Threads"
        << ": " << config.workers << endl;

    cout << setw(28)
        << "Dataset Source"
        << ": External Matrix Market file\n";

    cout << scientific << setprecision(2);

    cout << setw(28)
        << "Tolerance"
        << ": " << config.tolerance << endl;

    cout << setw(28)
        << "Maximum Iterations"
        << ": " << config.maxIterations << endl;

    cout << fixed << setprecision(2);

    cout << setw(28)
        << "Matrix Memory"
        << ": " << calculateMatrixMemory(data.n)
        << " MiB\n";

    cout << setw(28)
        << "Diagonal Dominance"
        << ": "
        << (checkDiagonalDominance(data)
            ? "PASSED" : "FAILED")
        << endl;
}


// ============================================
// 6. Display Solver Results
// ============================================

void displayResults(
    const SolverResult& result,
    const MatrixData& data)
{
    cout << "\n";
    cout << "--------------- SOLVER RESULTS ------------------\n";

    cout << left << setw(28)
        << "Implementation"
        << ": " << result.implementation << endl;

    cout << setw(28)
        << "Programming Model"
        << ": " << result.programmingModel << endl;

    cout << setw(28)
        << "Requested Threads"
        << ": " << result.requestedWorkers << endl;

    cout << setw(28)
        << "Actual Threads"
        << ": " << result.actualWorkers << endl;

    cout << setw(28)
        << "Total Iterations"
        << ": " << result.iterations << endl;

    cout << scientific << setprecision(6);

    cout << setw(28)
        << "Execution Time"
        << ": " << result.executionTime
        << " seconds\n";

    cout << setw(28)
        << "Relative Residual"
        << ": " << result.relativeResidual << endl;

    cout << setw(28)
        << "Maximum Absolute Error"
        << ": " << result.maximumError << endl;

    cout << setw(28)
        << "Convergence Status"
        << ": "
        << (result.converged
            ? "CONVERGED" : "NOT CONVERGED")
        << endl;

    cout << setw(28)
        << "Accuracy Verification"
        << ": "
        << (result.accuracyPassed
            ? "PASSED" : "FAILED")
        << endl;

    cout << "\n";
    cout << "---------------- SOLUTION PREVIEW ----------------\n";

    cout << left
        << setw(12) << "Variable"
        << setw(20) << "Calculated"
        << setw(18) << "Expected"
        << endl;

    cout << fixed << setprecision(8);

    int count = min(
        static_cast<int>(result.solution.size()),
        5
    );

    for (int i = 0; i < count; i++)
    {
        cout << setw(12) << i
            << setw(20) << result.solution[i]
            << setw(18) << data.expected[i]
            << endl;
    }

    if (result.solution.size() > 5)
    {
        cout << "...\n";
    }

    cout << "====================================================\n";
}


// ============================================
// 7. Export Convergence History
// ============================================

void exportConvergenceHistory(
    const SolverResult& result)
{
    auto path = getCSVPath(
        "openmp_convergence.csv"
    );

    ofstream file(path);

    if (!file)
    {
        throw runtime_error(
            "Cannot create convergence CSV."
        );
    }

    file << "Iteration,Relative Residual\n";

    file << scientific << setprecision(12);

    for (size_t i = 0;
        i < result.convergenceHistory.size();
        i++)
    {
        file << i << ","
            << result.convergenceHistory[i]
            << "\n";
    }

    file.close();

    if (!file)
    {
        throw runtime_error(
            "Convergence CSV write failed."
        );
    }

    cout << "\nConvergence data saved to:\n"
        << path.string() << endl;
}


// ============================================
// 8. Solve Single Matrix
// ============================================

string readDatasetPath(const string& message)
{
    cout << message;
    string path;
    if (!getline(cin, path) || path.empty())
        throw invalid_argument("A dataset path is required.");
    if (path.size() >= 2 && path.front() == '"' && path.back() == '"')
        path = path.substr(1, path.size() - 2);
    return path;
}

vector<string> listDatasets(const string& folder)
{
    vector<string> files;
    for (const auto& entry : std::filesystem::directory_iterator(folder))
    {
        if (entry.is_regular_file() && entry.path().extension() == ".mtx")
            files.push_back(entry.path().string());
    }
    sort(files.begin(), files.end());
    if (files.empty())
        throw runtime_error("No .mtx datasets found in: " + folder);
    return files;
}

void runSingleSolver()
{
    string filename = readDatasetPath("Enter dataset file path (.mtx): ");

    SolverConfig config;

    config.workers = readInteger("Enter thread count (1 - 16): ", 1, 16);
    config.recordHistory = true;
    OpenMPModel model = selectModel();

    cout << "\nLoading external coefficient matrix...\n";

    MatrixData data = loadMatrix(filename);

    displayConfiguration(data, config);

    cout << "\nRunning OpenMP Jacobi Solver...\n";

    SolverResult result =
        solveOpenMP(
            data,
            config,
            model
        );

    displayResults(result, data);

    if (!result.convergenceHistory.empty())
    {
        exportConvergenceHistory(result);
    }
}


// ============================================
// 9. Automatic Performance Benchmark
// ============================================

map<int, double> loadSequentialBaseline(const std::filesystem::path& path);

bool benchmarkCase(const MatrixData& data, const SolverConfig& config,
    OpenMPModel model, double sequentialTime, ofstream& file)
{
    const int n = data.n;
    cout << "\nSize: " << n << " | Threads: " << config.workers
        << " | " << getModelName(model) << endl;
    vector<double> times;

    double worstResidual = 0.0;
    double worstError = 0.0;

    int totalIterations = 0;
    bool allPassed = true;
    int actualWorkers = 0;

    // Warm-up runs

    for (int run = 0;
        run < WARMUP_RUNS;
        run++)
    {
        SolverResult warmup =
            solveOpenMP(
                data,
                config,
                model
            );

        if (!warmup.accuracyPassed)
        {
            throw runtime_error(
                "Warm-up correctness test failed."
            );
        }
    }

    // Official benchmark runs

    for (int run = 0;
        run < BENCHMARK_RUNS;
        run++)
    {
        SolverResult result =
            solveOpenMP(
                data,
                config,
                model
            );

        if (actualWorkers == 0)
            actualWorkers = result.actualWorkers;
        else if (actualWorkers != result.actualWorkers)
            throw runtime_error("Thread count changed during benchmark.");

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

        totalIterations += result.iterations;

        allPassed =
            allPassed &&
            result.accuracyPassed;

        cout << "Run "
            << setw(2) << run + 1
            << ": "
            << fixed << setprecision(6)
            << result.executionTime
            << " s | "
            << (result.accuracyPassed
                ? "PASSED" : "FAILED")
            << endl;
    }

    BenchmarkStats stats =
        calculateStatistics(times);

    double averageIterations =
        static_cast<double>(
            totalIterations
            ) / BENCHMARK_RUNS;

    double iterationsPerSecond =
        stats.average > 0.0 ? averageIterations / stats.average : 0.0;

    cout << "\nAverage Time       : "
        << stats.average << " s\n";

    cout << "Minimum Time       : "
        << stats.minimum << " s\n";

    cout << "Maximum Time       : "
        << stats.maximum << " s\n";

    cout << "Standard Deviation : "
        << stats.standardDeviation << " s\n";

    cout << "Accuracy Status    : "
        << (allPassed ? "PASSED" : "FAILED")
        << endl;

    file << scientific << setprecision(12);

    double speedup = calculateSpeedup(sequentialTime, stats.average);
    double efficiency = calculateEfficiency(speedup, actualWorkers);
    double reduction = calculateTimeReduction(sequentialTime, stats.average);

    file << "OpenMP," << getModelName(model) << ","
        << n << "," << config.workers << "," << actualWorkers << ","
        << 0 << "," << BENCHMARK_RUNS << ","
        << stats.average << "," << stats.minimum << ","
        << stats.maximum << "," << stats.standardDeviation << ","
        << averageIterations << "," << worstResidual << ","
        << worstError << "," << (allPassed ? "PASSED" : "FAILED") << ",";
    if (allPassed)
    {
        file << speedup << "," << efficiency << "," << reduction;
        cout << "Speedup: " << speedup << "x | Efficiency: "
            << efficiency << "% | Time reduction: " << reduction << "%\n";
    }
    else
        file << ",,";
    file << "," << iterationsPerSecond << "\n";

    file.flush();

    if (!file)
    {
        throw runtime_error(
            "Benchmark CSV write failed."
        );
    }
    return allPassed;
}

bool runExternalBenchmark(const vector<string>& datasets,
    const std::filesystem::path& path,
    const std::filesystem::path& baselinePath,
    const vector<int>& workers, const vector<OpenMPModel>& models)
{
    SolverConfig config;
    config.recordHistory = false;
    const auto baseline = loadSequentialBaseline(baselinePath);
    ofstream file(path);
    if (!file) throw runtime_error("Cannot create benchmark CSV.");
    writeCSVHeader(file);
    bool allPassed = true;
    for (const string& filename : datasets)
    {
        MatrixData data = loadMatrix(filename);
        const int n = data.n;
        if (!baseline.count(n))
            throw runtime_error("Sequential baseline missing for size " + to_string(n));
        cout << "\nDataset: " << filename << endl;
        for (int workersRequested : workers)
        {
            config.workers = workersRequested;
            for (OpenMPModel model : models)
            {
                bool passed = benchmarkCase(data, config, model, baseline.at(n), file);
                allPassed = allPassed && passed;
            }
        }
    }
    file.close();
    if (!file) throw runtime_error("Cannot finalize benchmark CSV.");
    cout << "\nBenchmark completed. CSV saved to:\n" << path.string() << endl;
    return allPassed;
}

void runBenchmarkSuite(bool scalability)
{
    auto datasets = listDatasets(readDatasetPath("Enter dataset folder path: "));
    vector<int> workers;
    vector<OpenMPModel> models;
    if (scalability)
    {
        workers = WORKER_COUNTS;
        models = { OpenMPModel::LOOP_STATIC, OpenMPModel::LOOP_DYNAMIC, OpenMPModel::SPMD };
    }
    else
    {
        workers.push_back(readInteger("Enter thread count (1 - 16): ", 1, 16));
        models.push_back(selectModel());
    }
    runExternalBenchmark(datasets,
        getCSVPath(scalability ? "openmp_scalability.csv" : "openmp_benchmark.csv"),
        getCSVPath("sequential_benchmark.csv"), workers, models);
}

void runBenchmark()
{
    runBenchmarkSuite(false);
}

// ============================================
// 10. Correctness Testing
// ============================================

void runCorrectnessTest()
{
    SolverConfig config;

    config.workers = readInteger("Enter thread count (1 - 16): ", 1, 16);
    OpenMPModel model = selectModel();

    vector<string> datasets = listDatasets(readDatasetPath("Enter dataset folder path: "));

    int passed = 0;

    cout << "\n";
    cout << "============== CORRECTNESS TESTING ==============\n";

    cout << left
        << setw(12) << "Size"
        << setw(12) << "Iterations"
        << setw(16) << "Residual"
        << setw(16) << "Max Error"
        << "Status\n";

    for (const string& filename : datasets)
    {
        MatrixData data = loadMatrix(filename);
        int n = data.n;

        SolverResult result =
            solveOpenMP(
                data,
                config,
                model
            );

        bool testPassed =
            result.accuracyPassed &&
            result.converged &&
            isfinite(result.maximumError);

        if (testPassed)
        {
            passed++;
        }

        cout << scientific << setprecision(4);

        cout << left
            << setw(12) << n
            << setw(12) << result.iterations
            << setw(16) << result.relativeResidual
            << setw(16) << result.maximumError
            << (testPassed ? "PASSED" : "FAILED")
            << endl;
    }

    cout << "\nTests passed: "
        << passed << "/"
        << datasets.size() << endl;

    cout << "Final Status: "
        << (passed == static_cast<int>(
            datasets.size()
            )
            ? "ALL TESTS PASSED"
            : "SOME TESTS FAILED")
        << endl;
}


// ============================================
// 11. Main Function
// ============================================
map<int, double> loadSequentialBaseline(const std::filesystem::path& path)
{
    map<int, double> baseline;

    ifstream file(path);

    if (!file)
    {
        throw runtime_error(
            "Sequential benchmark CSV not found. "
            "Run Sequential Benchmark first."
        );
    }

    string line;

    // Skip CSV header
    getline(file, line);

    while (getline(file, line))
    {
        if (line.empty())
        {
            continue;
        }

        stringstream stream(line);

        vector<string> columns;

        string value;

        while (getline(stream, value, ','))
        {
            columns.push_back(value);
        }

        if (columns.size() < 19)
        {
            continue;
        }

        if (columns[0] != "Sequential" ||
            columns[14] != "PASSED")
        {
            continue;
        }

        int matrixSize = stoi(columns[2]);

        double averageTime = stod(columns[7]);

        if (matrixSize >= 2 &&
            isfinite(averageTime) &&
            averageTime > 0.0)
        {
            baseline[matrixSize] = averageTime;
        }
    }

    if (baseline.empty())
    {
        throw runtime_error(
            "No valid sequential benchmark results."
        );
    }

    return baseline;
}

struct ParallelMetrics
{
    double speedup = 0.0;

    double efficiency = 0.0;

    double timeReduction = 0.0;

    double iterationsPerSecond = 0.0;
};

ParallelMetrics calculateParallelMetrics(
    double sequentialTime,
    double parallelTime,
    int actualThreads,
    int iterations)
{
    ParallelMetrics metrics;

    metrics.speedup = calculateSpeedup(
        sequentialTime,
        parallelTime
    );

    metrics.efficiency = calculateEfficiency(
        metrics.speedup,
        actualThreads
    );

    metrics.timeReduction = calculateTimeReduction(
        sequentialTime,
        parallelTime
    );

    metrics.iterationsPerSecond = calculateIPS(
        iterations,
        parallelTime
    );

    return metrics;
}

int parseArgument(const string& value, int minimum, int maximum)
{
    istringstream input(value);
    int number;
    char extra;
    if (!(input >> number) || (input >> extra) || number < minimum || number > maximum)
        throw invalid_argument("Invalid numeric argument: " + value);
    return number;
}

int main(int argc, char* argv[])
{
    if (argc > 1)
    {
        try
        {
            string mode = argv[1];
            if (mode == "--check" && argc == 5)
            {
                MatrixData data = loadMatrix(argv[2]);
                SolverConfig config;
                config.workers = parseArgument(argv[3], 1, 16);
                auto model = static_cast<OpenMPModel>(parseArgument(argv[4], 1, 3));
                SolverResult result = solveOpenMP(data, config, model);
                displayResults(result, data);
                return result.accuracyPassed ? 0 : 1;
            }
            if (mode == "--benchmark" && argc >= 7)
            {
                vector<int> workers = { parseArgument(argv[4], 1, 16) };
                vector<OpenMPModel> models = { static_cast<OpenMPModel>(parseArgument(argv[5], 1, 3)) };
                vector<string> datasets;
                for (int i = 6; i < argc; ++i) datasets.push_back(argv[i]);
                return runExternalBenchmark(datasets, argv[2], argv[3], workers, models) ? 0 : 1;
            }
            if (mode == "--scalability" && argc >= 5)
            {
                vector<string> datasets;
                for (int i = 4; i < argc; ++i) datasets.push_back(argv[i]);
                vector<int> workers(WORKER_COUNTS.begin(), WORKER_COUNTS.end());
                vector<OpenMPModel> models = { OpenMPModel::LOOP_STATIC, OpenMPModel::LOOP_DYNAMIC, OpenMPModel::SPMD };
                return runExternalBenchmark(datasets, argv[2], argv[3], workers, models) ? 0 : 1;
            }
            cerr << "Usage: Jacobi_OpenMP --check <dataset.mtx> <threads> <model>\n"
                << "       Jacobi_OpenMP --benchmark <output.csv> <sequential.csv> <threads> <model> <dataset.mtx> [more datasets...]\n"
                << "       Jacobi_OpenMP --scalability <output.csv> <sequential.csv> <dataset.mtx> [more datasets...]\n";
            return 2;
        }
        catch (const exception& error)
        {
            cerr << "Error: " << error.what() << endl;
            return 1;
        }
    }

    while (true)
    {
        try
        {
            displayHeader();

            displayMenu();

            int choice = readInteger(
                "Enter your choice: ",
                0,
                6
            );

            switch (choice)
            {
            case 1:
                runSingleSolver();
                break;

            case 2:
                runBenchmark();
                break;

            case 3:
                runCorrectnessTest();
                break;

            case 4:
                cout << "\nResults Directory:\n"
                    << createResultsDirectory().string()
                    << endl;
                break;

            case 5:
                runBenchmarkSuite(true);
                break;

            case 6:
                displaySystemInformation();
                testSPMDRowDistribution();
                testSPMDSynchronization();
                break;

            case 0:
                cout << "\nProgram terminated.\n";
                return 0;
            }
        }
        catch (const exception& error)
        {
            cerr << "\nError: "
                << error.what() << endl;

            if (cin.eof())
            {
                return 1;
            }
        }

        cout << "\nPress Enter to continue...";

        string line;

        if (!getline(cin, line))
        {
            return 0;
        }
    }
}