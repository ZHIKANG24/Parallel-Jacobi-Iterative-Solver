
import subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / "x64" / "Release"
RESULTS = ROOT / "Results"


def run_benchmark(project, commands, csv_name, processes=None):

    print("\nRunning:", project)

    executable = RELEASE / (project + ".exe")
    csv_file = RESULTS / csv_name

    if not executable.exists():
        raise FileNotFoundError(executable)

    if processes is None:
        command = [str(executable)]
    else:
        command = [
            "mpiexec", "-n", str(processes),
            str(executable)
        ]

    # Backup previous results
    if csv_file.exists():
        csv_file.replace(RESULTS / (csv_name + ".bak"))

    # Run benchmark
    subprocess.run(
        command,
        input=commands,
        text=True,
        cwd=ROOT / project,
        check=True
    )

    # Verify results
    data = pd.read_csv(csv_file)

    if len(data) != 103:
        raise RuntimeError("Unexpected number of results")

    if data["Matrix Size"].nunique() != 103:
        raise RuntimeError("Incomplete datasets")

    if not data["Runs"].eq(3).all():
        raise RuntimeError("Incorrect benchmark runs")

    if not data["Accuracy Status"].eq("PASSED").all():
        raise RuntimeError("Accuracy test failed")

    print("Completed:", project)
    print("Datasets: 103")
    print("Accuracy: PASSED")


# Sequential
run_benchmark(
    "Jacobi_Sequential",
    "2\n\n0\n",
    "sequential_benchmark.csv"
)

# OpenMP
run_benchmark(
    "Jacobi_OpenMP",
    "2\n8\n1\n\n0\n",
    "openmp_benchmark.csv"
)

# MPI
run_benchmark(
    "Jacobi_MPI",
    "2\n0\n",
    "mpi_benchmark_p8.csv",
    processes=8
)

# CUDA
run_benchmark(
    "Jacobi_CUDA",
    "2\n2\n3\n0\n",
    "cuda_benchmark.csv"
)

print("\n========================================")
print("ALL BENCHMARKS COMPLETED!")
print("========================================")
