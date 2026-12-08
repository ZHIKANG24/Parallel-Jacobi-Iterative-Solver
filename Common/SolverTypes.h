
#pragma once

#include <vector>
#include <string>
#include <limits>
#include "MatrixUtils.h"

namespace Jacobi
{
    // ============================================
    // 1. Solver Configuration
    // ============================================

    struct SolverConfig
    {
        double tolerance = TOLERANCE;

        int maxIterations = MAX_ITERATIONS;

        int workers = 1;

        int blockSize = 256;

        bool recordHistory = false;
    };


    // ============================================
    // 2. Solver Result
    // ============================================

    struct SolverResult
    {
        std::string implementation;

        std::string programmingModel;

        int matrixSize = 0;

        int requestedWorkers = 1;

        int actualWorkers = 1;

        int blockSize = 0;

        int iterations = 0;

        double executionTime = 0.0;

        double relativeResidual =
            std::numeric_limits<double>
            ::infinity();

        double maximumError =
            std::numeric_limits<double>
            ::infinity();

        bool converged = false;

        bool accuracyPassed = false;

        std::vector<double> solution;

        std::vector<double> convergenceHistory;
    };


    // ============================================
    // 3. Solver Configuration Validation
    // ============================================

    inline bool validateConfig(
        const SolverConfig& config)
    {
        if (!std::isfinite(config.tolerance) ||
            config.tolerance <= 0.0)
        {
            return false;
        }

        if (config.maxIterations <= 0)
        {
            return false;
        }

        if (config.workers <= 0)
        {
            return false;
        }

        if (config.blockSize <= 0)
        {
            return false;
        }

        return true;
    }
}
