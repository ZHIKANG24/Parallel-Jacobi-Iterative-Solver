from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'Results'
OLD = RESULTS / 'Scalability_Original'
GRAPHS = ROOT / 'Graphs'
GRAPHS.mkdir(exist_ok=True)

files = {'Sequential': 'sequential_benchmark.csv', 'OpenMP': 'openmp_benchmark.csv', 'MPI': 'mpi_benchmark_p8.csv', 'CUDA': 'cuda_benchmark.csv'}
main = {name: pd.read_csv(RESULTS / file).sort_values('Matrix Size') for name, file in files.items()}
for name, d in main.items():
    assert len(d) == 103 and d['Matrix Size'].nunique() == 103 and d['Runs'].eq(3).all() and d['Accuracy Status'].eq('PASSED').all(), name
    assert d['Matrix Size'].tolist() == main['Sequential']['Matrix Size'].tolist(), name


def save(filename, title, xlabel, ylabel, logx=False, logy=False):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if logx: plt.xscale('log', base=2)
    if logy: plt.yscale('log')
    plt.grid(True, alpha=.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(GRAPHS / filename, dpi=300)
    plt.close()

for i, (col, title, ylabel, logy, names) in enumerate([
    ('Average Time (s)', 'Execution time', 'Average execution time (s)', True, list(main)),
    ('Speedup', 'Speedup', 'Speedup (×)', True, list(main)),
    ('Efficiency (%)', 'CPU parallel efficiency', 'Efficiency (%)', False, ['OpenMP', 'MPI']),
    ('Relative Residual', 'Relative residual', 'Relative residual', True, list(main)),
    ('Maximum Error', 'Maximum absolute error', 'Maximum absolute error', True, list(main)),
    ('Iterations', 'Iteration count', 'Average iterations', False, list(main)),
    ('Time Reduction (%)', 'Execution time reduction', 'Time reduction (%)', False, list(main)),
    ('Iterations Per Second', 'Iteration throughput', 'Iterations per second', True, list(main)),
    ('Standard Deviation (s)', 'Timing variability', 'Standard deviation (s)', False, list(main)),
], 1):
    plt.figure(figsize=(9, 5))
    for name in names:
        d = main[name]
        label = {'Sequential':'Sequential','OpenMP':'OpenMP (8 threads, static)','MPI':'MPI (8 processes, Allgatherv)','CUDA':'CUDA (256 threads/block, block per row)'}[name]
        plt.plot(d['Matrix Size'], d[col], label=label)
    save(f'{i:02d}_{col.split(" (")[0].lower().replace(" ","_")}.png', title+' vs matrix size (103 datasets, 3 runs)', 'Matrix dimension (N)', ylabel, True, logy)

for name, filenames, x, xlabel in [
    ('OpenMP', ['openmp_scalability.csv'], 'Actual Workers', 'Threads'),
    ('MPI', [f'mpi_benchmark_p{p}.csv' for p in [1,2,4,8,16]], 'Actual Workers', 'Processes'),
    ('CUDA', ['cuda_scalability.csv'], 'CUDA Block Size', 'Threads per block'),
]:
    d = pd.concat([pd.read_csv(OLD / f) for f in filenames], ignore_index=True)
    assert d['Runs'].eq(10).all() and d['Accuracy Status'].eq('PASSED').all(), name
    for col, suffix, ylabel in [('Average Time (s)', 'time', 'Average execution time (s)'), ('Speedup','speedup','Speedup (×)')]:
        plt.figure(figsize=(9,5))
        # Largest original dataset for a readable comparison across all models.
        subset = d[d['Matrix Size'] == 8192]
        for model, g in subset.groupby('Programming Model'):
            g = g.sort_values(x)
            plt.plot(g[x], g[col], marker='o', label=model)
        plt.xticks(sorted(subset[x].unique()))
        save(f'{name.lower()}_scalability_{suffix}.png', f'{name}: {suffix} by configuration (N=8192, 10 runs)', xlabel, ylabel, False, True)

plt.figure(figsize=(9,5))
for f in ['sequential_convergence.csv','openmp_convergence.csv','mpi_convergence_p1_n128_m1.csv','cuda_convergence_n128_b256_m1.csv','cuda_convergence_n128_b256_m2.csv']:
    d = pd.read_csv(OLD / f)
    plt.plot(d['Iteration'], d['Relative Residual'], label=f.replace('_convergence','').replace('.csv',''))
save('convergence_n128.png','Convergence history (original tests, N=128)','Iteration','Relative residual',False,True)
print('Graphs saved to:', GRAPHS)
