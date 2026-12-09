from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "Results"
GRAPHS = ROOT / "Graphs"

GRAPHS.mkdir(exist_ok=True)

FILES = {
    "Sequential": "sequential_benchmark.csv",
    "OpenMP": "openmp_benchmark.csv",
    "MPI": "mpi_benchmark_p8.csv",
    "CUDA": "cuda_benchmark.csv",
}

LABELS = {
    "Sequential": "Sequential",
    "OpenMP": "OpenMP (8 threads, static)",
    "MPI": "MPI (8 processes, Allgatherv)",
    "CUDA": "CUDA (256 threads/block, block per row)",
}


def load_main_results():
    data = {}

    for name, filename in FILES.items():
        path = RESULTS / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Missing result file: {path}"
            )

        df = pd.read_csv(path).sort_values(
            "Matrix Size"
        ).reset_index(drop=True)

        if not df["Runs"].eq(3).all():
            raise RuntimeError(
                f"{name}: expected all Runs = 3"
            )

        if not df["Accuracy Status"].eq("PASSED").all():
            raise RuntimeError(
                f"{name}: accuracy test failed"
            )

        data[name] = df

    expected_sizes = data["Sequential"]["Matrix Size"].tolist()
    dataset_count = len(expected_sizes)

    if dataset_count != 100:
        raise RuntimeError(
            f"Expected 100 datasets, got {dataset_count}"
        )

    for name, df in data.items():

        if len(df) != dataset_count:
            raise RuntimeError(
                f"{name}: unexpected number of rows"
            )

        if df["Matrix Size"].nunique() != dataset_count:
            raise RuntimeError(
                f"{name}: duplicate matrix sizes"
            )

        if df["Matrix Size"].tolist() != expected_sizes:
            raise RuntimeError(
                f"{name}: matrix sizes do not match Sequential"
            )

    print(f"Loaded {dataset_count} datasets per solver.")

    return data, dataset_count


def save_plot(
    filename, title, xlabel, ylabel,
    logx=False, logy=False
):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    if logx:
        plt.xscale("log", base=2)

    if logy:
        plt.yscale("log")

    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(GRAPHS / filename, dpi=300)
    plt.close()

    print(f"Generated: {filename}")


def plot_main_results(main, dataset_count):

    plots = [
        (
            "Average Time (s)",
            "01_execution_time.png",
            "Execution Time vs Matrix Size",
            "Average execution time (s)",
            ["Sequential", "OpenMP", "MPI", "CUDA"],
            True, True
        ),

        (
            "Speedup",
            "02_speedup.png",
            "Speedup vs Matrix Size",
            "Speedup (x)",
            ["Sequential", "OpenMP", "MPI", "CUDA"],
            True, True
        ),

        (
            "Efficiency (%)",
            "03_efficiency.png",
            "Parallel Efficiency vs Matrix Size",
            "Efficiency (%)",
            ["OpenMP", "MPI"],
            True, False
        ),

        (
            "Relative Residual",
            "04_relative_residual.png",
            "Relative Residual vs Matrix Size",
            "Relative residual",
            ["Sequential", "OpenMP", "MPI", "CUDA"],
            True, False
        ),

        (
            "Maximum Error",
            "05_maximum_error.png",
            "Maximum Absolute Error vs Matrix Size",
            "Maximum absolute error",
            ["Sequential", "OpenMP", "MPI", "CUDA"],
            True, False
        ),

        (
            "Iterations",
            "06_iterations.png",
            "Iteration Count vs Matrix Size",
            "Average iterations",
            ["Sequential", "OpenMP", "MPI", "CUDA"],
            True, False
        ),

        (
            "Time Reduction (%)",
            "07_time_reduction.png",
            "Time Reduction vs Matrix Size",
            "Time reduction (%)",
            ["Sequential", "OpenMP", "MPI", "CUDA"],
            True, False
        ),

        (
            "Iterations Per Second",
            "08_iterations_per_second.png",
            "Iteration Throughput vs Matrix Size",
            "Iterations per second",
            ["Sequential", "OpenMP", "MPI", "CUDA"],
            True, True
        ),

        (
            "Standard Deviation (s)",
            "09_standard_deviation.png",
            "Timing Variability vs Matrix Size",
            "Standard deviation (s)",
            ["Sequential", "OpenMP", "MPI", "CUDA"],
            True, False
        ),
    ]

    for col, filename, title, ylabel, names, logx, logy in plots:

        plt.figure(figsize=(9, 5))

        for name in names:
            df = main[name]

            if col in ["Relative Residual", "Maximum Error"]:
                plt.plot(
                    df["Matrix Size"],
                    df[col],
                    label=LABELS[name],
                    marker=".",
                    markersize=3,
                    linewidth=1
                )
            else:
                plt.plot(
                    df["Matrix Size"],
                    df[col],
                    label=LABELS[name]
                )

        # Residual tolerance and zero-value preservation
        if col == "Relative Residual":
            plt.axhline(
                y=1e-6,
                linestyle="--",
                label="Required tolerance"
            )

            plt.ylim(bottom=0)

            plt.ticklabel_format(
                axis="y",
                style="sci",
                scilimits=(0, 0)
            )

        # Maximum absolute error tolerance
        elif col == "Maximum Error":
            plt.axhline(
                y=1e-5,
                linestyle="--",
                label="Required tolerance"
            )

            plt.ylim(bottom=0)

            plt.ticklabel_format(
                axis="y",
                style="sci",
                scilimits=(0, 0)
            )

        # Preserve both positive and negative time reduction
        elif col == "Time Reduction (%)":
            plt.yscale("symlog", linthresh=100)

            plt.axhline(
                y=0,
                linestyle="--",
                linewidth=0.8
            )

        save_plot(
            filename,
            f"{title} ({dataset_count} datasets, 3 measured runs)",
            "Matrix dimension (N)",
            ylabel,
            logx=logx,
            logy=logy
        )


def main():

    main_results, dataset_count = load_main_results()

    plot_main_results(main_results, dataset_count)

    print("\nALL MAIN GRAPHS GENERATED SUCCESSFULLY")
    print(f"Total datasets per solver: {dataset_count}")
    print("Total main graphs: 9")
    print("Graphs saved to:", GRAPHS)


if __name__ == "__main__":
    main()