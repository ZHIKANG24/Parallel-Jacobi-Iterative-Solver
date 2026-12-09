#pragma once

#include <vector>
#include <fstream>
#include <sstream>
#include <string>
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

    constexpr int MAX_MATRIX_SIZE = 16384;
    constexpr int MAX_ITERATIONS = 1000;
    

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
// 4. External Matrix Dataset Loading
// ============================================

inline MatrixData loadMatrix(
    const std::string& filename)
{
    std::ifstream file(filename);

    if (!file.is_open())
    {
        throw std::runtime_error(
            "Unable to open dataset: " + filename
        );
    }

    std::string line;
    std::string banner, object, format;
    std::string field, symmetry;

    if (!std::getline(file, line))
    {
        throw std::runtime_error(
            "Empty dataset file."
        );
    }

    std::istringstream header(line);

    header >> banner >> object >> format
           >> field >> symmetry;

    if (banner != "%%MatrixMarket" ||
        object != "matrix" ||
        format != "coordinate")
    {
        throw std::runtime_error(
            "Unsupported Matrix Market format."
        );
    }

    if (field != "real" &&
        field != "integer" &&
        field != "pattern")
    {
        throw std::runtime_error(
            "Unsupported matrix data type."
        );
    }

    if (symmetry != "general" &&
        symmetry != "symmetric" &&
        symmetry != "skew-symmetric")
    {
        throw std::runtime_error(
            "Unsupported matrix symmetry."
        );
    }

    int rows = 0;
    int cols = 0;
    long long nonzeros = -1;

    while (std::getline(file, line))
    {
        if (line.empty() || line[0] == '%')
        {
            continue;
        }

        std::istringstream dimensions(line);

        if (!(dimensions >> rows >> cols >> nonzeros))
        {
            throw std::runtime_error(
                "Invalid matrix dimensions."
            );
        }

        break;
    }

    if (rows != cols ||
        rows < 2 ||
        rows > MAX_MATRIX_SIZE ||
        nonzeros < 0)
    {
        throw std::invalid_argument(
            "Invalid matrix size."
        );
    }

    MatrixData data;

    data.n = rows;

    data.A.assign(
        static_cast<std::size_t>(rows) * rows,
        0.0
    );

    data.b.assign(rows, 0.0);
    data.expected.assign(rows, 1.0);

    long long entriesRead = 0;

    while (entriesRead < nonzeros &&
           std::getline(file, line))
    {
        if (line.empty() || line[0] == '%')
        {
            continue;
        }

        std::istringstream entry(line);

        int row = 0;
        int col = 0;
        double value = 1.0;

        if (!(entry >> row >> col))
        {
            throw std::runtime_error(
                "Invalid matrix entry."
            );
        }

        if (field != "pattern")
        {
            if (!(entry >> value))
            {
                throw std::runtime_error(
                    "Invalid matrix value."
                );
            }
        }

        if (row < 1 || row > rows ||
            col < 1 || col > cols ||
            !std::isfinite(value))
        {
            throw std::runtime_error(
                "Invalid dataset entry."
            );
        }

        row--;
        col--;

        data.A[index(row, col, rows)] += value;

        if (row != col)
        {
            if (symmetry == "symmetric")
            {
                data.A[index(col, row, rows)] += value;
            }
            else if (symmetry == "skew-symmetric")
            {
                data.A[index(col, row, rows)] -= value;
            }
        }

        entriesRead++;
    }

    if (entriesRead != nonzeros)
    {
        throw std::runtime_error(
            "Incomplete dataset file."
        );
    }

    // Construct right-hand-side vector
    // using the original matrix and known solution.

    for (int i = 0; i < rows; i++)
    {
        double sum = 0.0;

        for (int j = 0; j < rows; j++)
        {
            sum += data.A[index(i, j, rows)]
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
