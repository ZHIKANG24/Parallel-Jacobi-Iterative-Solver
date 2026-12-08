
#include <mpi.h>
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
#include <utility>
#include <filesystem>

#include "../Common/MatrixUtils.h"
#include "../Common/BenchmarkUtils.h"
#include "../Common/SolverTypes.h"

using namespace std;
using namespace Jacobi;

// ============================================
// 1. Input Validation
// ============================================

int readInt(const string& prompt, int lo, int hi)
{
    while (true)
    {
        cout << prompt;

        string line;

        if (!getline(cin, line))
            throw runtime_error("Input closed.");

        istringstream input(line);

        int value;
        char extra;

        if ((input >> value) &&
            !(input >> extra) &&
            value >= lo &&
            value <= hi)
        {
            return value;
        }

        cout << "Invalid input.\n";
    }
}

// ============================================
// 2. Load Sequential Baseline
// ============================================

map<int, double> loadBaseline()
{
    ifstream file(
        getCSVPath("sequential_benchmark.csv")
    );

    if (!file)
        throw runtime_error(
            "Run the sequential benchmark first."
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
                baseline[stoi(columns[2])] = time;
        }
    }

    for (int n : MATRIX_SIZES)
    {
        if (!baseline.count(n))
            throw runtime_error(
                "Missing baseline for size " +
                to_string(n)
            );
    }

    return baseline;
}

// ============================================
// 3. Display Solver Results
// ============================================

void show(const SolverResult& r)
{
    cout << "\n========== MPI SOLVER RESULTS ==========\n";

    cout << scientific << setprecision(8);

    cout << "Model              : "
        << r.programmingModel << '\n';

    cout << "Matrix Size        : "
        << r.matrixSize << " x "
        << r.matrixSize << '\n';

    cout << "MPI Processes      : "
        << r.actualWorkers << '\n';

    cout << "Iterations         : "
        << r.iterations << '\n';

    cout << "Execution Time (s) : "
        << r.executionTime << '\n';

    cout << "Relative Residual  : "
        << r.relativeResidual << '\n';

    cout << "Maximum Error      : "
        << r.maximumError << '\n';

    cout << "Convergence        : "
        << (r.converged
            ? "CONVERGED"
            : "NOT CONVERGED")
        << '\n';

    cout << "Accuracy           : "
        << (r.accuracyPassed
            ? "PASSED" : "FAILED")
        << '\n';

    cout << "\nSolution Preview:\n";

    for (size_t i = 0;
        i < min(size_t(5), r.solution.size());
        ++i)
    {
        cout << "x[" << i << "] = "
            << r.solution[i] << '\n';
    }
}

// ============================================
// 4. Export Convergence History
// ============================================

void saveHistory(
    const SolverResult& r,
    const string& name)
{
    auto path = getCSVPath(name);

    ofstream file(path);

    if (!file)
        throw runtime_error(
            "Cannot write convergence history."
        );

    file << "Iteration,Relative Residual\n";

    file << scientific << setprecision(12);

    for (size_t i = 0;
        i < r.convergenceHistory.size();
        ++i)
    {
        file << i << ','
            << r.convergenceHistory[i]
            << '\n';
    }

    file.close();

    if (!file)
        throw runtime_error(
            "History write failed."
        );

    cout << "CSV saved to: "
        << path.string() << '\n';
}

// ============================================
// 5. Benchmark Statistics and CSV
// ============================================

void writeResult(
    ofstream& file,
    const vector<SolverResult>& runs,
    double baseline)
{
    vector<double> times;

    double worstResidual = 0;
    double worstError = 0;
    double iterations = 0;

    bool passed = true;

    const auto& r = runs.front();

    for (const auto& result : runs)
    {
        if (result.actualWorkers != r.actualWorkers)
            throw runtime_error(
                "Worker count changed."
            );

        times.push_back(result.executionTime);

        worstResidual = max(
            worstResidual,
            result.relativeResidual
        );

        worstError = max(
            worstError,
            result.maximumError
        );

        iterations += result.iterations;

        passed = passed &&
            result.accuracyPassed;
    }

    BenchmarkStats stats =
        calculateStatistics(times);

    iterations /= runs.size();

    file << scientific << setprecision(12);

    file << r.implementation << ','
        << r.programmingModel << ','
        << r.matrixSize << ','
        << r.requestedWorkers << ','
        << r.actualWorkers << ','
        << r.blockSize << ','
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

    if (passed)
    {
        double speedup = calculateSpeedup(
            baseline,
            stats.average
        );

        double efficiency = calculateEfficiency(
            speedup,
            r.actualWorkers
        );

        double reduction = calculateTimeReduction(
            baseline,
            stats.average
        );

        file << speedup << ','
            << efficiency << ','
            << reduction;

        cout << "Speedup        : "
            << speedup << "x\n";

        cout << "Efficiency     : "
            << efficiency << "%\n";

        cout << "Time Reduction : "
            << reduction << "%\n";
    }
    else
    {
        file << ",,";
    }

    file << ','
        << iterations / stats.average
        << '\n';

    file.flush();

    if (!file)
        throw runtime_error("CSV write failed.");

    cout << "Matrix Size    : "
        << r.matrixSize << '\n';

    cout << "Model          : "
        << r.programmingModel << '\n';

    cout << "Processes      : "
        << r.actualWorkers << '\n';

    cout << "Average Time   : "
        << stats.average << " s\n";

    cout << "Minimum Time   : "
        << stats.minimum << " s\n";

    cout << "Maximum Time   : "
        << stats.maximum << " s\n";

    cout << "Std Deviation  : "
        << stats.standardDeviation << '\n';

    cout << "Accuracy       : "
        << (passed ? "PASSED" : "FAILED")
        << '\n';
}

// ============================================
// 6. MPI Parallel Jacobi Solver
// ============================================

SolverResult solveMPI(
    const MatrixData& rootData,
    int n,
    const SolverConfig& config,
    int mode)
{
    int rank;
    int processes;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    vector<int> counts(processes);
    vector<int> offsets(processes);

    vector<int> matrixCounts(processes);
    vector<int> matrixOffsets(processes);

    // Balanced row distribution

    for (int k = 0; k < processes; ++k)
    {
        offsets[k] =
            static_cast<int>(
                1LL * n * k / processes
                );

        counts[k] =
            static_cast<int>(
                1LL * n * (k + 1) / processes
                ) - offsets[k];

        matrixCounts[k] = counts[k] * n;

        matrixOffsets[k] = offsets[k] * n;
    }

    int localRows = counts[rank];

    int firstRow = offsets[rank];

    vector<double> A(
        static_cast<size_t>(localRows) * n
    );

    vector<double> b(localRows);

    vector<double> x(n, 0.0);

    vector<double> next(n, 0.0);

    vector<double> localSolution(localRows);

    vector<double> inverseDiagonal(localRows);

    // Distribute matrix rows

    MPI_Scatterv(
        rank == 0 ? rootData.A.data() : nullptr,
        matrixCounts.data(),
        matrixOffsets.data(),
        MPI_DOUBLE,
        A.data(),
        matrixCounts[rank],
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    // Distribute constant vector

    MPI_Scatterv(
        rank == 0 ? rootData.b.data() : nullptr,
        counts.data(),
        offsets.data(),
        MPI_DOUBLE,
        b.data(),
        localRows,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    SolverResult result;

    result.implementation = "MPI";

    result.programmingModel =
        mode == 1
        ? "Allgatherv"
        : "Allgatherv Reciprocal";

    result.matrixSize = n;

    result.requestedWorkers = processes;

    result.actualWorkers = processes;

    MPI_Barrier(MPI_COMM_WORLD);

    double start = MPI_Wtime();

    double localB = 0.0;
    double globalB = 0.0;

    // Precompute inverse diagonal for mode 2

    for (int i = 0; i < localRows; ++i)
    {
        localB = max(localB, abs(b[i]));

        if (mode == 2)
        {
            inverseDiagonal[i] =
                1.0 / A[
                    static_cast<size_t>(i) * n
                        + firstRow + i
                ];
        }
    }

    MPI_Allreduce(
        &localB,
        &globalB,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        MPI_COMM_WORLD
    );

    // Parallel global residual

    auto calculateResidual = [&]()
        {
            double localMax = 0.0;

            double globalMax = 0.0;

            for (int i = 0; i < localRows; ++i)
            {
                double sum = 0.0;

                for (int j = 0; j < n; ++j)
                {
                    sum += A[
                        static_cast<size_t>(i) * n + j
                    ] * x[j];
                }

                double error = abs(sum - b[i]);

                localMax = max(
                    localMax,
                    isfinite(error)
                    ? error
                    : numeric_limits<double>::infinity()
                );
            }

            MPI_Allreduce(
                &localMax,
                &globalMax,
                1,
                MPI_DOUBLE,
                MPI_MAX,
                MPI_COMM_WORLD
            );

            return globalB > 0
                ? globalMax / globalB
                : globalMax;
        };

    double residual = calculateResidual();

    if (config.recordHistory && rank == 0)
        result.convergenceHistory.push_back(residual);

    // Main Jacobi iteration

    while (isfinite(residual) &&
        residual > config.tolerance &&
        result.iterations < config.maxIterations)
    {
        for (int i = 0; i < localRows; ++i)
        {
            int globalRow = firstRow + i;

            double sum = 0.0;

            for (int j = 0; j < n; ++j)
            {
                if (j != globalRow)
                {
                    sum += A[
                        static_cast<size_t>(i) * n + j
                    ] * x[j];
                }
            }

            if (mode == 1)
            {
                localSolution[i] =
                    (b[i] - sum) /
                    A[
                        static_cast<size_t>(i) * n
                            + globalRow
                    ];
            }
            else
            {
                localSolution[i] =
                    (b[i] - sum)
                    * inverseDiagonal[i];
            }
        }

        // Exchange new solution values

        MPI_Allgatherv(
            localSolution.data(),
            localRows,
            MPI_DOUBLE,
            next.data(),
            counts.data(),
            offsets.data(),
            MPI_DOUBLE,
            MPI_COMM_WORLD
        );

        x.swap(next);

        ++result.iterations;

        residual = calculateResidual();

        if (config.recordHistory && rank == 0)
        {
            result.convergenceHistory.push_back(
                residual
            );
        }
    }

    double elapsed = MPI_Wtime() - start;

    // Use the slowest process as execution time

    MPI_Reduce(
        &elapsed,
        &result.executionTime,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    // Independent correctness verification

    if (rank == 0)
    {
        result.solution = move(x);

        result.relativeResidual =
            verifyResidual(
                rootData,
                result.solution
            );

        result.maximumError =
            calculateMaxError(
                result.solution,
                rootData.expected
            );

        result.converged =
            isfinite(result.relativeResidual) &&
            result.relativeResidual <=
            config.tolerance;

        result.accuracyPassed =
            result.converged &&
            result.maximumError <= ERROR_TOLERANCE;
    }

    return result;
}

// ============================================
// 7. Main Program
// ============================================

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank;
    int processes;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    try
    {
        while (true)
        {
            int choice = 0;

            int mode = 1;

            int n = 128;

            if (rank == 0)
            {
                cout << "\n==========================================\n";
                cout << "    PARALLEL JACOBI ITERATIVE SOLVER\n";
                cout << "           MPI IMPLEMENTATION\n";
                cout << "==========================================\n";

                cout << "MPI Processes: "
                    << processes << '\n';

                cout << "\n[1] Solve Single Matrix\n";
                cout << "[2] Automatic Performance Benchmark\n";
                cout << "[3] Correctness Testing\n";
                cout << "[4] View Results Directory\n";
                cout << "[0] Exit\n";

                choice = readInt(
                    "Enter choice: ", 0, 4
                );

                if (choice == 1)
                {
                    n = readInt(
                        "Matrix size: ",
                        2,
                        MAX_MATRIX_SIZE
                    );

                    cout << "\n[1] Allgatherv\n";
                    cout << "[2] Allgatherv Reciprocal\n";

                    mode = readInt(
                        "Select model: ", 1, 2
                    );
                }
            }

            MPI_Bcast(
                &choice, 1, MPI_INT,
                0, MPI_COMM_WORLD
            );

            MPI_Bcast(
                &n, 1, MPI_INT,
                0, MPI_COMM_WORLD
            );

            MPI_Bcast(
                &mode, 1, MPI_INT,
                0, MPI_COMM_WORLD
            );

            if (choice == 0)
                break;

            if (choice == 4)
            {
                if (rank == 0)
                    cout << createResultsDirectory()
                    << '\n';

                continue;
            }

            SolverConfig config;

            config.workers = processes;

            config.recordHistory = choice == 1;

            vector<int> sizes =
                choice == 1
                ? vector<int>{n}
            : choice == 2
                ? MATRIX_SIZES
                : vector<int>{
                    3, 16, 128, 256, 512, 1025
            };

            vector<int> modes =
                choice == 1
                ? vector<int>{mode}
            : choice == 2
                ? vector<int>{1}
            : vector<int>{ 1, 2 };

            map<int, double> baseline;

            ofstream file;

            if (rank == 0 && choice == 2)
            {
                baseline = loadBaseline();

                file.open(
                    getCSVPath(
                        "mpi_benchmark_p" +
                        to_string(processes) +
                        ".csv"
                    )
                );

                if (!file)
                    throw runtime_error(
                        "Cannot open benchmark CSV."
                    );

                writeCSVHeader(file);
            }

            int passed = 0;

            int total = 0;

            for (int size : sizes)
            {
                MatrixData data;

                if (rank == 0)
                {
                    data = generateMatrix(size);

                    if (!validateConfig(config) ||
                        !checkDiagonalDominance(data))
                    {
                        throw invalid_argument(
                            "Invalid matrix or configuration."
                        );
                    }
                }

                for (int m : modes)
                {
                    if (rank == 0 && choice == 2)
                    {
                        cout << "\n========================================\n";
                        cout << "Matrix Size : " << size << " x " << size << endl;
                        cout << "Processes   : " << processes << endl;
                        cout << "Model       : "
                            << (m == 1 ? "Allgatherv" : "Allgatherv Reciprocal")
                            << endl;
                        cout << "Starting benchmark..." << endl;
                    }

                    if (choice == 2)
                    {
                        for (int w = 0;
                            w < WARMUP_RUNS;
                            ++w)
                        {
                            auto warmup = solveMPI(
                                data,
                                size,
                                config,
                                m
                            );

                            if (rank == 0 &&
                                !warmup.accuracyPassed)
                            {
                                throw runtime_error(
                                    "Warm-up test failed."
                                );
                            }
                        }
                    }

                    vector<SolverResult> runs;

                    int repetitions =
                        choice == 2
                        ? BENCHMARK_RUNS : 1;

                    for (int k = 0;
                        k < repetitions;
                        ++k)
                    {
                        auto result = solveMPI(
                            data,
                            size,
                            config,
                            m
                        );

                        if (rank == 0)
                        {
                            if (choice != 2)
                            {
                                show(result);

                                ++total;

                                passed +=
                                    result.accuracyPassed;
                            }

                            if (choice == 1)
                            {
                                saveHistory(
                                    result,
                                    "mpi_convergence_p" +
                                    to_string(processes) +
                                    "_n" +
                                    to_string(size) +
                                    "_m" +
                                    to_string(m) +
                                    ".csv"
                                );
                            }

                            if (choice == 2)
                            {
                                cout << "Run " << k + 1
                                    << "/" << BENCHMARK_RUNS
                                    << " | Execution Time: "
                                    << scientific << setprecision(6)
                                    << result.executionTime
                                    << " seconds | "
                                    << (result.accuracyPassed
                                        ? "PASSED" : "FAILED")
                                    << endl;

                                result.solution.clear();

                                runs.push_back(
                                    move(result)
                                );
                            }
                        }
                    }

                    if (rank == 0 && choice == 2)
                    {
                        writeResult(
                            file,
                            runs,
                            baseline.at(size)
                        );
                    }
                }
            }

            if (rank == 0 && choice == 3)
            {
                cout << "\nTests Passed: "
                    << passed << '/'
                    << total << '\n';

                cout << "Final Status: "
                    << (passed == total
                        ? "ALL TESTS PASSED"
                        : "SOME TESTS FAILED")
                    << '\n';
            }

            if (rank == 0 && choice == 2)
            {
                file.close();

                if (!file)
                    throw runtime_error(
                        "CSV finalization failed."
                    );

                cout << "\nBenchmark Completed.\n";
            }
        }
    }
    catch (const exception& error)
    {
        cerr << "Rank " << rank
            << ": " << error.what()
            << '\n';

        MPI_Abort(MPI_COMM_WORLD, 1);

        return 1;
    }

    MPI_Finalize();

    return 0;
}
