"""Download public-source benchmark matrices and benchmark four Jacobi solvers."""
import argparse
import subprocess
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / 'x64' / 'Release'
RESULTS = ROOT / 'Results'
DOWNLOADS = ROOT / 'datasets_downloaded'
BASE_URL = ('https://raw.githubusercontent.com/ZHIKANG24/'
            'Parallel-Jacobi-Iterative-Solver/main/')
TARGET = 100
RUNS = 3


def download(session, relative, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.part')
    with session.get(BASE_URL + quote(relative, safe='/'),
                     stream=True, timeout=(15, 90)) as response:
        response.raise_for_status()
        with temporary.open('wb') as file:
            for chunk in response.iter_content(65536):
                file.write(chunk)
    temporary.replace(destination)


def run_benchmark(project, args, csv_file, matrix_size, processes=None):
    executable = RELEASE / (project + '.exe')
    if not executable.is_file():
        raise FileNotFoundError(executable)
    command = [str(executable), *map(str, args)]
    if processes is not None:
        command = ['mpiexec', '-n', str(processes), *command]
    if csv_file.exists():
        csv_file.unlink()
    subprocess.run(command, cwd=ROOT / project, check=True,
                   stdin=subprocess.DEVNULL)
    data = pd.read_csv(csv_file)
    if (len(data) != 1 or not data['Matrix Size'].eq(matrix_size).all()
            or not data['Runs'].eq(RUNS).all()
            or not data['Accuracy Status'].eq('PASSED').all()):
        raise RuntimeError(f'Invalid benchmark result: {project}, size {matrix_size}')
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true',
                        help='Test one nontrivial matrix without replacing final CSVs')
    parser.add_argument('--resume', action='store_true')
    options = parser.parse_args()
    for project in ('Jacobi_Sequential', 'Jacobi_OpenMP', 'Jacobi_MPI', 'Jacobi_CUDA'):
        if not (RELEASE / (project + '.exe')).is_file():
            raise FileNotFoundError(f'Build Release x64 first: {project}')

    # Always download the published manifest and selected matrices, not local originals.
    with requests.Session() as session:
        session.mount('https://', HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))))
        manifest_path = DOWNLOADS / 'dataset_manifest_final.csv'
        if not options.resume or not manifest_path.exists():
            download(session, 'dataset_manifest_final.csv', manifest_path)
        manifest = pd.read_csv(manifest_path)
        if (len(manifest) != TARGET or manifest['matrix_size'].nunique() != TARGET
                or manifest['dataset'].nunique() != TARGET):
            raise RuntimeError('Expected 100 unique matrix sizes and filenames')
        manifest = manifest.sort_values('matrix_size')
        if options.smoke:
            manifest = manifest[(manifest['iterations'] > 1) &
                                (manifest['matrix_size'] <= 1024)].head(1)
            if manifest.empty:
                raise RuntimeError('No suitable smoke-test dataset')
        datasets = []
        for i, row in enumerate(manifest.itertuples(index=False), 1):
            name = str(row.dataset)
            if Path(name).name != name or not name.endswith('.mtx'):
                raise ValueError(f'Invalid dataset name: {name}')
            path = DOWNLOADS / name
            print(f'Downloading {i}/{len(manifest)}: {name}', flush=True)
            if not options.resume or not path.exists():
                download(session, 'datasets_final/' + name, path)
            datasets.append((int(row.matrix_size), path))

    output = RESULTS / 'smoke' if options.smoke else RESULTS
    work = output / 'external_work'
    work.mkdir(parents=True, exist_ok=True)
    names = ['sequential_benchmark.csv', 'openmp_benchmark.csv',
             'mpi_benchmark_p8.csv', 'cuda_benchmark.csv']
    collected = {name: [] for name in names}

    completed = 0

    if options.resume:
        if options.smoke:
            raise RuntimeError("Cannot combine resume and smoke")

        counts = []

        for name in names:
            partial = work / ('partial_' + name)
            data = pd.read_csv(partial)
            count = len(data)

            expected = [n for n, _ in datasets[:count]]

            if (
                count > len(datasets)
                or data['Matrix Size'].tolist() != expected
                or not data['Runs'].eq(RUNS).all()
                or not data['Accuracy Status'].eq('PASSED').all()
            ):
                raise RuntimeError(f'Invalid partial results: {name}')

            collected[name].append(data)
            counts.append(count)

        if len(set(counts)) != 1:
            raise RuntimeError('Partial result counts do not match')

        completed = counts[0]
        print(f'Resuming from {completed}/{len(datasets)} datasets')

    for i, (n, dataset) in enumerate(datasets, 1):

        if i <= completed:
            continue
        print(f'\nDataset {i}/{len(datasets)}: {dataset.name} ({n} x {n})', flush=True)
        seq, omp, mpi, cuda = [work / name for name in names]
        collected[names[0]].append(run_benchmark('Jacobi_Sequential',
            ['--benchmark', seq, dataset], seq, n))
        collected[names[1]].append(run_benchmark('Jacobi_OpenMP',
            ['--benchmark', omp, seq, 8, 1, dataset], omp, n))
        collected[names[2]].append(run_benchmark('Jacobi_MPI',
            ['--benchmark', mpi, seq, 1, dataset], mpi, n, processes=8))
        collected[names[3]].append(run_benchmark('Jacobi_CUDA',
            ['--benchmark', cuda, seq, 256, 2, dataset], cuda, n))
        print(f'PASSED: {i}/{len(datasets)} datasets, all four solvers', flush=True)
        # Keep partial results separately so old final graphs cannot silently mix with new results.
        for name, frames in collected.items():
            pd.concat(frames, ignore_index=True).to_csv(work / ('partial_' + name), index=False)

    for name, frames in collected.items():
        result = pd.concat(frames, ignore_index=True).sort_values('Matrix Size')
        if len(result) != len(datasets) or result['Matrix Size'].nunique() != len(datasets):
            raise RuntimeError(f'Incomplete results: {name}')
        destination = output / name
        if destination.exists():
            destination.replace(output / (name + '.bak'))
        result.to_csv(destination, index=False)
    print(f'\nALL BENCHMARKS COMPLETED: {len(datasets)} datasets per solver')
    print(f'Results saved to: {output}')
    if not options.smoke:
        print('Run plot_graphs.py after checking its dataset assumptions.')


if __name__ == '__main__':
    main()
