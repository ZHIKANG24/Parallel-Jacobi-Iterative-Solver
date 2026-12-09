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
#include <filesystem>

#include "../Common/MatrixUtils.h"
#include "../Common/BenchmarkUtils.h"
#include "../Common/SolverTypes.h"

using namespace std;
using namespace Jacobi;


// ============================================
// 1. Sequential Jacobi Solver
// ============================================

SolverResult solveSequential(
    const MatrixData& data,
    const SolverConfig& config)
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

    result.implementation = "Sequential";
    result.programmingModel = "Serial";
    result.matrixSize = data.n;
    result.requestedWorkers = 1;
    result.actualWorkers = 1;

    int n = data.n;

    vector<double> x_old(n, 0.0);
    vector<double> x_new(n, 0.0);

    auto start = chrono::steady_clock::now();

    double residual = verifyResidual(data, x_old);

    if (config.recordHistory)
    {
        result.convergenceHistory.push_back(residual);
    }

    while (std::isfinite(residual) &&
        residual > config.tolerance &&
        result.iterations < config.maxIterations)
    {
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
        x_old.swap(x_new);

        result.iterations++;

        residual = verifyResidual(data, x_old);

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


// ============================================
// 3. Display Header
// ============================================

void displayHeader()
{
    cout << "\n";
    cout << "====================================================\n";
    cout << "        PARALLEL JACOBI ITERATIVE SOLVER\n";
    cout << "           Sequential Implementation\n";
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
        << ": Sequential\n";

    cout << setw(28)
        << "Matrix Size"
        << ": " << data.n
        << " x " << data.n << endl;

    cout << setw(28)
        << "CPU Threads"
        << ": 1\n";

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
        "sequential_convergence.csv"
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
    config.recordHistory = true;

    cout << "\nLoading external coefficient matrix...\n";
    MatrixData data = loadMatrix(filename);

    displayConfiguration(data, config);

    cout << "\nRunning Sequential Jacobi Solver...\n";

    SolverResult result =
        solveSequential(data, config);

    displayResults(result, data);

    if (!result.convergenceHistory.empty())
    {
        exportConvergenceHistory(result);
    }
}


// ============================================
// 9. Automatic Performance Benchmark
// ============================================

bool runBenchmark(const vector<string>& datasets,
    const std::filesystem::path& path)
{
    SolverConfig config;

    config.recordHistory = false;

    ofstream file(path);

    if (!file)
    {
        throw runtime_error(
            "Cannot create benchmark CSV."
        );
    }

    writeCSVHeader(file);

    cout << "\n";
    cout << "========== SEQUENTIAL BENCHMARK ==========\n";

    cout << "Measured runs: "
        << BENCHMARK_RUNS << endl;

    cout << "Warm-up runs: "
        << WARMUP_RUNS << endl;

    bool benchmarkPassed = true;

    for (const string& filename : datasets)
    {
        MatrixData data = loadMatrix(filename);
        int n = data.n;
        cout << "\nDataset: " << filename << endl;
        cout << "Testing matrix size: "
            << n << " x " << n << endl;

        vector<double> times;

        double worstResidual = 0.0;
        double worstError = 0.0;

        int totalIterations = 0;
        bool allPassed = true;

        // Warm-up runs

        for (int run = 0;
            run < WARMUP_RUNS;
            run++)
        {
            SolverResult warmup =
                solveSequential(data, config);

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
                solveSequential(data, config);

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

        benchmarkPassed = benchmarkPassed && allPassed;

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

        file << "Sequential,"
            << "Serial,"
            << n << ","
            << 1 << ","
            << 1 << ","
            << 0 << ","
            << BENCHMARK_RUNS << ","
            << stats.average << ","
            << stats.minimum << ","
            << stats.maximum << ","
            << stats.standardDeviation << ","
            << averageIterations << ","
            << worstResidual << ","
            << worstError << ","
            << (allPassed ? "PASSED" : "FAILED")
            << ","
            << (allPassed ? "1" : "") << ","
            << (allPassed ? "100" : "") << ","
            << (allPassed ? "0" : "") << ","
            << iterationsPerSecond << "\n";

        file.flush();

        if (!file)
        {
            throw runtime_error(
                "Benchmark CSV write failed."
            );
        }
    }

    file.close();

    if (!file)
    {
        throw runtime_error(
            "Cannot finalize benchmark CSV."
        );
    }

    cout << "\nBenchmark completed.\n";

    cout << "CSV saved to:\n"
        << path.string() << endl;
    return benchmarkPassed;
}


// ============================================
// 10. Correctness Testing
// ============================================

void runCorrectnessTest()
{
    SolverConfig config;

    vector<string> datasets = listDatasets(
        readDatasetPath("Enter dataset folder path: "));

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
            solveSequential(data, config);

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

int main(int argc, char* argv[])
{
    if (argc > 1)
    {
        try
        {
            string mode = argv[1];
            if (mode == "--check" && argc == 3)
            {
                MatrixData data = loadMatrix(argv[2]);
                SolverConfig config;
                SolverResult result = solveSequential(data, config);
                displayResults(result, data);
                return result.accuracyPassed ? 0 : 1;
            }
            if (mode == "--benchmark" && argc >= 4)
            {
                vector<string> datasets;
                for (int i = 3; i < argc; ++i)
                    datasets.push_back(argv[i]);
                return runBenchmark(datasets, argv[2]) ? 0 : 1;
            }
            cerr << "Usage: Jacobi_Sequential --check <dataset.mtx>\n"
                << "       Jacobi_Sequential --benchmark <output.csv> <dataset.mtx> [more datasets...]\n";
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
                4
            );

            switch (choice)
            {
            case 1:
                runSingleSolver();
                break;

            case 2:
                runBenchmark(
                    listDatasets(readDatasetPath("Enter dataset folder path: ")),
                    getCSVPath("sequential_benchmark.csv"));
                break;

            case 3:
                runCorrectnessTest();
                break;

            case 4:
                cout << "\nResults Directory:\n"
                    << createResultsDirectory().string()
                    << endl;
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
