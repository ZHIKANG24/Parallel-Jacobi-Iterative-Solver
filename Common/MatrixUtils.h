
#pragma once

#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>
#include <cstddef>

namespace Jacobi
{
    // ============================================
    // 1. System Configuration
    // ============================================

    constexpr int MAX_MATRIX_SIZE = 8192;
    constexpr int MAX_ITERATIONS = 1000;
    constexpr int RANDOM_SEED = 42;

    constexpr double TOLERANCE = 1e-6;
    constexpr double ERROR_TOLERANCE = 1e-5;


    // ============================================
    // 2. Matrix Data Structure
    // ============================================

    struct MatrixData
    {
        int n = 0;

        std::vector<double> A;
        std::vector<double> b;
        std::vector<double> expected;
    };


    // ============================================
    // 3. Row-Major Matrix Index
    // ============================================

    inline std::size_t index(
        int row,
        int col,
        int n)
    {
        return static_cast<std::size_t>(row)
            * n + col;
    }


    // ============================================
    // 4. Automatic Matrix Generation
    // ============================================

    inline MatrixData generateMatrix(int n)
    {
        if (n < 2 || n > MAX_MATRIX_SIZE)
        {
            throw std::invalid_argument(
                "Invalid matrix size."
            );
        }

        MatrixData data;

        data.n = n;

        data.A.resize(
            static_cast<std::size_t>(n) * n,
            0.0
        );

        data.b.resize(n, 0.0);
        data.expected.resize(n, 1.0);

        std::mt19937 generator(RANDOM_SEED);

        // Generate strictly diagonally dominant matrix

        for (int i = 0; i < n; i++)
        {
            double rowSum = 0.0;

            for (int j = 0; j < n; j++)
            {
                if (i != j)
                {
                    double value =
                        static_cast<double>(
                            generator()
                            ) / 4294967296.0 * 10.0;

                    data.A[index(i, j, n)] = value;

                    rowSum += std::abs(value);
                }
            }

            data.A[index(i, i, n)] =
                rowSum * 1.5 + 1.0;
        }

        // Generate b using b = A * expected

        for (int i = 0; i < n; i++)
        {
            double sum = 0.0;

            for (int j = 0; j < n; j++)
            {
                sum += data.A[index(i, j, n)]
                    * data.expected[j];
            }

            data.b[i] = sum;
        }

        return data;
    }


    // ============================================
    // 5. Validate Matrix Dimensions
    // ============================================

    inline bool validateMatrix(
        const MatrixData& data)
    {
        int n = data.n;

        if (n < 2 || n > MAX_MATRIX_SIZE)
        {
            return false;
        }

        if (data.A.size() !=
            static_cast<std::size_t>(n) * n)
        {
            return false;
        }

        if (data.b.size() !=
            static_cast<std::size_t>(n))
        {
            return false;
        }

        if (data.expected.size() !=
            static_cast<std::size_t>(n))
        {
            return false;
        }

        for (double value : data.A)
        {
            if (!std::isfinite(value))
            {
                return false;
            }
        }

        for (double value : data.b)
        {
            if (!std::isfinite(value))
            {
                return false;
            }
        }

        for (double value : data.expected)
        {
            if (!std::isfinite(value))
            {
                return false;
            }
        }

        return true;
    }


    // ============================================
    // 6. Diagonal Dominance Checking
    // ============================================

    inline bool checkDiagonalDominance(
        const MatrixData& data)
    {
        if (!validateMatrix(data))
        {
            return false;
        }

        int n = data.n;

        for (int i = 0; i < n; i++)
        {
            double rowSum = 0.0;

            for (int j = 0; j < n; j++)
            {
                if (i != j)
                {
                    rowSum += std::abs(
                        data.A[index(i, j, n)]
                    );
                }
            }

            double diagonal = std::abs(
                data.A[index(i, i, n)]
            );

            if (diagonal <= rowSum)
            {
                return false;
            }
        }

        return true;
    }


    // ============================================
    // 7. Maximum Absolute Error
    // ============================================

    inline double calculateMaxError(
        const std::vector<double>& x,
        const std::vector<double>& expected)
    {
        if (x.size() != expected.size())
        {
            throw std::invalid_argument(
                "Solution vector size mismatch."
            );
        }

        double maxError = 0.0;

        for (std::size_t i = 0;
            i < x.size(); i++)
        {
            double error = std::abs(
                x[i] - expected[i]
            );

            if (!std::isfinite(error))
            {
                return std::numeric_limits<double>
                    ::infinity();
            }

            maxError = std::max(
                maxError,
                error
            );
        }

        return maxError;
    }


    // ============================================
    // 8. Independent Residual Verification
    // ============================================

    inline double verifyResidual(
        const MatrixData& data,
        const std::vector<double>& x)
    {
        int n = data.n;

        if (n < 2 ||
            n > MAX_MATRIX_SIZE ||
            data.A.size() !=
            static_cast<std::size_t>(n) * n ||
            data.b.size() !=
            static_cast<std::size_t>(n) ||
            x.size() !=
            static_cast<std::size_t>(n))
        {
            throw std::invalid_argument(
                "Invalid matrix or solution size."
            );
        }

        double maxResidual = 0.0;
        double maxB = 0.0;

        for (int i = 0; i < n; i++)
        {
            double sum = 0.0;

            for (int j = 0; j < n; j++)
            {
                sum += data.A[index(i, j, n)]
                    * x[j];
            }

            double residual = std::abs(
                sum - data.b[i]
            );

            if (!std::isfinite(residual) ||
                !std::isfinite(data.b[i]))
            {
                return std::numeric_limits<double>
                    ::infinity();
            }

            maxResidual = std::max(
                maxResidual,
                residual
            );

            maxB = std::max(
                maxB,
                std::abs(data.b[i])
            );
        }

        return maxB > 0.0
            ? maxResidual / maxB
            : maxResidual;
    }


    // ============================================
    // 9. Accuracy Verification
    // ============================================

    inline bool verifyAccuracy(
        const MatrixData& data,
        const std::vector<double>& x)
    {
        double residual =
            verifyResidual(data, x);

        double maxError =
            calculateMaxError(
                x,
                data.expected
            );

        return residual <= TOLERANCE
            && maxError <= ERROR_TOLERANCE;
    }


    // ============================================
    // 10. Matrix Memory Calculation
    // ============================================

    inline double calculateMatrixMemory(int n)
    {
        return static_cast<double>(n)
            * n * sizeof(double)
            / (1024.0 * 1024.0);
    }
}
