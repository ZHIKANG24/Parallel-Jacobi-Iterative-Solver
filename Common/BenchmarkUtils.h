
#pragma once

#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <stdexcept>
#include <fstream>
#include <iomanip>
#include <filesystem>
#include <string>

namespace Jacobi
{
    // ============================================
    // 1. Benchmark Configuration
    // ============================================

    constexpr int BENCHMARK_RUNS = 3;
    constexpr int WARMUP_RUNS = 1;


    inline const std::vector<int> MATRIX_SIZES = []
        {
            std::vector<int> sizes;

            // Small datasets: 6 - 256
            for (int n = 6; n <= 256; n += 5)
                sizes.push_back(n);

            // Medium datasets: 288 - 1024
            for (int n = 288; n <= 1024; n += 32)
                sizes.push_back(n);

            // Large datasets: 1152 - 4096
            for (int n = 1152; n <= 4096; n += 128)
                sizes.push_back(n);

            // Very large datasets
            sizes.push_back(5120);
            sizes.push_back(6144);
            sizes.push_back(7168);
            sizes.push_back(8192);

            return sizes;
        }();


    inline const std::vector<int> WORKER_COUNTS =
    {
        1, 2, 4, 8, 16
    };

    inline const std::vector<int> CUDA_BLOCK_SIZES =
    {
        64, 128, 256, 512
    };


    // ============================================
    // 2. Benchmark Statistics Structure
    // ============================================

    struct BenchmarkStats
    {
        double average = 0.0;
        double minimum = 0.0;
        double maximum = 0.0;
        double standardDeviation = 0.0;
    };


    // ============================================
    // 3. Calculate Benchmark Statistics
    // ============================================

    inline BenchmarkStats calculateStatistics(
        const std::vector<double>& times)
    {
        if (times.empty())
        {
            throw std::invalid_argument(
                "No benchmark measurements."
            );
        }

        for (double time : times)
        {
            if (!std::isfinite(time) ||
                time <= 0.0)
            {
                throw std::invalid_argument(
                    "Invalid execution time."
                );
            }
        }

        BenchmarkStats stats;

        stats.average = std::accumulate(
            times.begin(),
            times.end(),
            0.0
        ) / times.size();

        stats.minimum = *std::min_element(
            times.begin(),
            times.end()
        );

        stats.maximum = *std::max_element(
            times.begin(),
            times.end()
        );

        double variance = 0.0;

        for (double time : times)
        {
            double difference =
                time - stats.average;

            variance +=
                difference * difference;
        }

        stats.standardDeviation = std::sqrt(
            variance / times.size()
        );

        return stats;
    }


    // ============================================
    // 4. Calculate Speedup
    // ============================================

    inline double calculateSpeedup(
        double sequentialTime,
        double parallelTime)
    {
        if (!std::isfinite(sequentialTime) ||
            !std::isfinite(parallelTime) ||
            sequentialTime <= 0.0 ||
            parallelTime <= 0.0)
        {
            throw std::invalid_argument(
                "Invalid execution times."
            );
        }

        return sequentialTime / parallelTime;
    }


    // ============================================
    // 5. Calculate Parallel Efficiency
    // ============================================

    inline double calculateEfficiency(
        double speedup,
        int workers)
    {
        if (workers <= 0 ||
            !std::isfinite(speedup) ||
            speedup <= 0.0)
        {
            throw std::invalid_argument(
                "Invalid speedup or worker count."
            );
        }

        return speedup / workers * 100.0;
    }


    // ============================================
    // 6. Calculate Execution Time Reduction
    // ============================================

    inline double calculateTimeReduction(
        double sequentialTime,
        double parallelTime)
    {
        if (!std::isfinite(sequentialTime) ||
            !std::isfinite(parallelTime) ||
            sequentialTime <= 0.0 ||
            parallelTime <= 0.0)
        {
            throw std::invalid_argument(
                "Invalid execution times."
            );
        }

        return (
            sequentialTime - parallelTime
            ) / sequentialTime * 100.0;
    }


    // ============================================
    // 7. Calculate Iterations Per Second
    // ============================================

    inline double calculateIPS(
        int iterations,
        double executionTime)
    {
        if (iterations < 0 ||
            executionTime <= 0.0 ||
            !std::isfinite(executionTime))
        {
            throw std::invalid_argument(
                "Invalid iteration measurement."
            );
        }

        return iterations / executionTime;
    }


    // ============================================
    // 8. Create Results Directory
    // ============================================

    inline std::filesystem::path
        createResultsDirectory()
    {
        std::filesystem::path directory =
            std::filesystem::absolute(
                "../Results"
            );

        std::filesystem::create_directories(
            directory
        );

        return directory.lexically_normal();
    }


    // ============================================
    // 9. Get CSV File Path
    // ============================================

    inline std::filesystem::path getCSVPath(
        const std::string& fileName)
    {
        return createResultsDirectory()
            / fileName;
    }


    // ============================================
    // 10. CSV Header
    // ============================================

    inline void writeCSVHeader(
        std::ofstream& file)
    {
        file
            << "Implementation,"
            << "Programming Model,"
            << "Matrix Size,"
            << "Requested Workers,"
            << "Actual Workers,"
            << "CUDA Block Size,"
            << "Runs,"
            << "Average Time (s),"
            << "Minimum Time (s),"
            << "Maximum Time (s),"
            << "Standard Deviation (s),"
            << "Iterations,"
            << "Relative Residual,"
            << "Maximum Error,"
            << "Accuracy Status,"
            << "Speedup,"
            << "Efficiency (%),"
            << "Time Reduction (%),"
            << "Iterations Per Second\n";

        if (!file)
        {
            throw std::runtime_error(
                "CSV header write failed."
            );
        }
    }
}
