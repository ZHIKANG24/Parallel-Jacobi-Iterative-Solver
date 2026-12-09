"""Compare worker counts and models using the completed external-dataset baseline."""
from pathlib import Path
import subprocess
import itertools
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'Results'
OUT = RESULTS / 'Scalability_External'
GRAPHS = ROOT / 'Graphs' / 'Scalability_External'
DOWNLOADS = ROOT / 'datasets_downloaded'
BASELINE = RESULTS / 'sequential_benchmark.csv'
SIZES = [137, 512, 1021, 1512, 2429, 3169, 9801]
WORKERS = [1, 2, 4, 8, 16]
BLOCKS = [64, 128, 256, 512]
MODELS = {'OpenMP': {1: 'Loop Parallelism - Static', 2: 'Loop Parallelism - Dynamic', 3: 'SPMD - Persistent Region'}, 'MPI': {1: 'Allgatherv', 2: 'Allgatherv Reciprocal'}, 'CUDA': {1: 'Thread per Row', 2: 'Block per Row'}}


def valid(d, name, n, workers, mode):
    field = 'CUDA Block Size' if name == 'CUDA' else 'Requested Workers'
    return (len(d) == 1 and d['Matrix Size'].eq(n).all()
            and d['Runs'].eq(3).all() and d['Accuracy Status'].eq('PASSED').all()
            and d['Implementation'].eq(name).all()
            and d['Programming Model'].eq(MODELS[name][mode]).all()
            and d[field].eq(workers).all()
            and (name == 'CUDA' or d['Actual Workers'].eq(workers).all()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    GRAPHS.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(DOWNLOADS / 'dataset_manifest_final.csv').set_index('matrix_size', verify_integrity=True)
    baseline = pd.read_csv(BASELINE).set_index('Matrix Size', verify_integrity=True)
    if len(manifest) != 100 or len(baseline) != 100 or set(manifest.index) != set(baseline.index) or not baseline['Runs'].eq(3).all() or not baseline['Accuracy Status'].eq('PASSED').all():
        raise RuntimeError('Complete external benchmark required first')
    cases = []
    for n in SIZES:
        dataset = DOWNLOADS / str(manifest.loc[n, 'dataset'])
        if not dataset.is_file():
            raise FileNotFoundError(dataset)
        for name in MODELS:
            for workers, mode in itertools.product(BLOCKS if name == 'CUDA' else WORKERS, MODELS[name]):
                cases.append((n, dataset, name, workers, mode))
    collected = {name: [] for name in MODELS}
    for i, (n, dataset, name, workers, mode) in enumerate(cases, 1):
        path = OUT / f'{name}_n{n}_w{workers}_m{mode}.csv'
        if path.exists():
            try:
                d = pd.read_csv(path)
                if valid(d, name, n, workers, mode):
                    collected[name].append(d)
                    print(f'{i}/{len(cases)}: saved result reused', flush=True)
                    continue
            except (ValueError, KeyError, OSError):
                pass
            path.unlink()
        exe = ROOT / 'x64' / 'Release' / f'Jacobi_{name}.exe'
        args = [str(exe), '--benchmark', str(path), str(BASELINE)]
        if name == 'MPI':
            args = ['mpiexec', '-n', str(workers)] + args + [str(mode), str(dataset)]
        else:
            args += [str(workers), str(mode), str(dataset)]
        print(f'{i}/{len(cases)}: {name}, N={n}, configuration={workers}, model={mode}', flush=True)
        subprocess.run(args, cwd=ROOT / f'Jacobi_{name}', check=True, stdin=subprocess.DEVNULL)
        d = pd.read_csv(path)
        if not valid(d, name, n, workers, mode):
            raise RuntimeError(f'Invalid result: {path}')
        collected[name].append(d)
    for name, frames in collected.items():
        data = pd.concat(frames, ignore_index=True)
        data.to_csv(OUT / f'{name.lower()}_scalability.csv', index=False)
        x = 'CUDA Block Size' if name == 'CUDA' else 'Actual Workers'
        xlabel = {'CUDA':'Threads per block', 'MPI':'Processes', 'OpenMP':'Threads'}[name]
        # Each panel uses a single matrix; never connect different sizes on a worker-count axis.
        for col, suffix in [('Average Time (s)', 'time'), ('Speedup', 'speedup')]:
            fig, axes = plt.subplots(2, 4, figsize=(15, 8))
            for ax, n in zip(axes.flat, SIZES):
                for model, g in data[data['Matrix Size'].eq(n)].groupby('Programming Model'):
                    g = g.sort_values(x)
                    ax.plot(g[x], g[col], marker='o', label=model)
                ax.set_title(f'N = {n}')
                ax.set_xlabel(xlabel)
                ax.set_ylabel(col)
                ax.set_xticks(BLOCKS if name == 'CUDA' else WORKERS)
                ax.set_yscale('log')
                ax.grid(alpha=.25)
            axes.flat[-1].axis('off')
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=9)
            fig.suptitle(f'{name}: {col} by configuration (3 measured runs)')
            fig.tight_layout(rect=(0, .06, 1, .95))
            fig.savefig(GRAPHS / f'{name.lower()}_scalability_{suffix}.png', dpi=200)
            plt.close(fig)
    print(f'ALL SCALABILITY TESTS COMPLETED: {len(cases)} configurations')
    print('Results:', OUT)
    print('Graphs:', GRAPHS)


if __name__ == '__main__':
    main()
