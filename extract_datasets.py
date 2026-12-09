import csv
from pathlib import Path

import numpy as np
from scipy.io import mmread, mmwrite
from scipy.sparse import csr_matrix

TARGET = 100
MAX_ITERATIONS = 1000
TOLERANCE = 1e-6
ERROR_TOLERANCE = 1e-5

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "datasets"
OUTPUT = ROOT / "datasets_final"

OUTPUT.mkdir(exist_ok=True)

selected = []
used_sizes = set()
parents = []

manifest = ROOT / "dataset_manifest.csv"


def test_jacobi(A):

    diagonal = A.diagonal()

    if np.any(diagonal == 0):
        return False, 0

    expected = np.ones(A.shape[0])
    b = A @ expected
    x = np.zeros(A.shape[0])

    max_b = np.max(np.abs(b))

    with np.errstate(all="ignore"):

        for iteration in range(MAX_ITERATIONS + 1):

            residual = np.max(np.abs(A @ x - b))

            if max_b > 0:
                residual /= max_b

            if not np.isfinite(residual):
                return False, iteration

            if residual <= TOLERANCE:

                error = np.max(np.abs(x - expected))

                return (
                    np.isfinite(error)
                    and error <= ERROR_TOLERANCE
                ), iteration

            if iteration == MAX_ITERATIONS:
                break

            x = (
                b - (A @ x - diagonal * x)
            ) / diagonal

            if not np.all(np.isfinite(x)):
                return False, iteration

    return False, MAX_ITERATIONS


def save_dataset(A, filename, parent, source,
                 original_size, dataset_type):

    n = A.shape[0]

    if n in used_sizes:
        return False

    diagonal = np.abs(A.diagonal())

    row_sum = np.asarray(
        abs(A).sum(axis=1)
    ).ravel()

    if not np.all(diagonal > row_sum - diagonal):
        return False

    passed, iterations = test_jacobi(A)

    if not passed:
        return False

    mmwrite(
        str(OUTPUT / filename),
        A,
        symmetry="general",
        precision=17
    )

    selected.append({
        "dataset": filename,
        "matrix_size": n,
        "nonzeros": A.nnz,
        "iterations": iterations,
        "dataset_type": dataset_type,
        "original_dataset": parent,
        "original_size": original_size,
        "row_start": 1,
        "row_end": n,
        "column_start": 1,
        "column_end": n,
        "source": source
    })

    used_sizes.add(n)

    print(
        f"ACCEPTED: {len(selected)}/{TARGET}"
        f" | Size: {n}"
        f" | Iterations: {iterations}"
        f" | {dataset_type}",
        flush=True
    )

    return True


print("Loading existing public datasets...")

with open(manifest, "r", encoding="utf-8") as file:

    for row in csv.DictReader(file):

        path = SOURCE / row["dataset"]

        if not path.exists():
            continue

        A = csr_matrix(mmread(str(path)))
        A = A.astype(np.float64)
        A.sum_duplicates()
        A.eliminate_zeros()

        n = A.shape[0]

        if A.shape[0] != A.shape[1]:
            continue

        if not np.all(np.isfinite(A.data)):
            continue

        parents.append((row, A))

        if len(selected) < TARGET:

            save_dataset(
                A,
                row["dataset"],
                row["dataset"],
                row["source"],
                n,
                "Original"
            )


# Prefer larger, non-diagonal source matrices.

parents.sort(
    key=lambda item: item[1].shape[0],
    reverse=True
)

parents = [
    (row, A)
    for row, A in parents
    if A.nnz > A.shape[0]
]

if not parents and len(selected) < TARGET:
    raise RuntimeError(
        "No suitable non-diagonal source matrices."
    )

print("\nExtracting principal submatrices...")

if parents:

    largest_size = max(
        A.shape[0] for _, A in parents
    )

    sizes = np.unique(
        np.linspace(
            6,
            largest_size - 1,
            300,
            dtype=int
        )
    )

    for n in sizes:

        if len(selected) >= TARGET:
            break

        n = int(n)

        if n in used_sizes:
            continue

        for row, A in parents:

            if n >= A.shape[0]:
                continue

            submatrix = A[:n, :n].copy()

            if submatrix.nnz <= n:
                continue

            filename = (
                f"{Path(row['dataset']).stem}"
                f"_sub_{n}.mtx"
            )

            success = save_dataset(
                submatrix,
                filename,
                row["dataset"],
                row["source"],
                A.shape[0],
                "Principal Submatrix"
            )

            if success:
                break


selected.sort(
    key=lambda row: row["matrix_size"]
)

with open(
    ROOT / "dataset_manifest_final.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    fields = [
        "dataset",
        "matrix_size",
        "nonzeros",
        "iterations",
        "dataset_type",
        "original_dataset",
        "original_size",
        "row_start",
        "row_end",
        "column_start",
        "column_end",
        "source"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fields
    )

    writer.writeheader()
    writer.writerows(selected)


print("\n======================================")
print(f"Total datasets: {len(selected)}")
print(f"Unique matrix sizes: {len(used_sizes)}")

print(
    "Original datasets:",
    sum(
        r["dataset_type"] == "Original"
        for r in selected
    )
)

print(
    "Extracted submatrices:",
    sum(
        r["dataset_type"] == "Principal Submatrix"
        for r in selected
    )
)

print(f"Output folder: {OUTPUT}")
print("======================================")

if len(selected) == TARGET:
    print("Dataset preparation completed.")
else:
    print("Target not reached.")