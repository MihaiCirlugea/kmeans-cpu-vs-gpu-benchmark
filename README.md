# K-Means: CPU vs. GPU benchmark

> **Status: work in progress / exploratory benchmark.**
> This project started as a university assignment (APD – parallel and distributed algorithms) with the goal of
> *accelerating K-Means on a GPU*. It currently **benchmarks existing implementations** (scikit-learn on CPU,
> RAPIDS cuML on GPU). It does **not** contain a hand-written CUDA kernel yet.

## What it does

- Generates synthetic 2-D datasets (100k, 1M and 5M points, 4 clusters) with `make_blobs`.
- Times K-Means (k = 4) on:
  - **CPU** with scikit-learn (`benchmark_cpu.py`),
  - **GPU** with RAPIDS cuML on Google Colab (`benchmark_gpu.ipynb`).
- Plots the three setups side by side.

![Benchmark chart](assets/benchmark_chart.png)

*(Chart labels are in Romanian: "Secvențial" = sequential, "Paralel" = parallel, "Milion/Milioane" = million(s).)*

## Results (seconds, lower is better)

> These are the **original** measurements, taken with the first version of `benchmark_cpu.py`. The script has since been
> rewritten (1 thread vs. all threads, warm-up, repeated runs); the table will be replaced after a new run.

| Dataset | CPU "sequential" | CPU "parallel" | GPU (cuML) |
|---------|-----------------:|---------------:|-----------:|
| 100k    | 1.67 | 0.03 | 1.09 |
| 1M      | 0.28 | 0.28 | 0.33 |
| 5M      | 1.38 | 1.34 | 0.89 |

**Honest reading:** the GPU is only clearly ahead at 5M points (~1.5x). At 1M it is on par with the CPU, and
the 100k row is dominated by start-up costs rather than by the algorithm. With only 2 features and 4 clusters the
workload is too small and too low-dimensional for a GPU to really shine, which is a useful finding on its own.
**Please do not treat these numbers as a rigorous comparison** (see the next section).

## Known issues / limitations

These are things I know are wrong or incomplete in the current state:

1. **The "parallel" column above is not really parallel vs. sequential.** scikit-learn's `KMeans` already uses all
   cores through OpenMP, so both columns ran the same way. The differences come from cold start and run order.
   *Fixed in the script:* it now limits the thread count with `threadpoolctl`, so 1 thread is really 1 thread.
2. **The numbers above are single runs.** *Fixed on the CPU side:* `benchmark_cpu.py` warms up, repeats each
   measurement and reports mean and standard deviation. The GPU notebook still needs the same treatment.
3. **Mixed hardware.** The CPU numbers were measured locally (Ryzen 5 3600, see `docs/`), while the GPU numbers come
   from a Google Colab **T4** (the notebook metadata says so). The comparison is therefore not apples-to-apples.
   The earlier report mentions an RTX 2060, which is not the GPU used in the notebook.
4. **The numbers in the chart are hard-coded** in the notebook (copied by hand from terminal output). The CPU
   outputs are not stored in the repo, so the chart cannot be regenerated from a single run.
5. **GPU timing excludes data loading and transfer.** Only `fit()` is timed; the CSV read into GPU memory is
   printed separately. A fair "end-to-end" comparison should include it.
6. **Result quality is not compared.** I never checked that CPU and GPU produce equivalent clusters
   (inertia / centroids / adjusted Rand index).
7. **`legacy/test_gpu.py` is mislabeled.** It uses `sklearnex` (Intel's scikit-learn extension), which is a CPU
   optimisation and not an NVIDIA GPU path.
8. **The dataset is too easy.** With 4 well-separated clusters, K-Means converges in about 2 iterations, so a large part
   of the time goes to initialisation instead of the algorithm being compared.
9. The data scripts print messages in Romanian.

## Roadmap

- [x] CPU: warm-up, repeated runs, mean ± std.
- [ ] GPU: the same in the notebook.
- [ ] Run CPU and GPU on the same machine; report hardware and library versions.
- [x] Control the CPU thread count with `threadpoolctl` to measure 1 vs. N threads.
- [ ] Re-run everything and replace the results table.
- [ ] Add higher-dimensional data (e.g. 32–128 features) and a larger `k`, where a GPU should help more.
- [ ] Write a small custom CUDA kernel (Numba CUDA or CuPy) for the assignment step and compare it with cuML.
- [ ] Verify clustering quality across implementations.
- [x] Store raw CPU timings in a CSV.
- [ ] Generate the chart from the CSV.

## How to run

### 1. Generate the datasets

```bash
pip install -r requirements.txt
python generare_date.py      # creates date_100k.csv, date_1m.csv, date_5m.csv (~230 MB total, git-ignored)
python vizualizare.py        # optional: scatter plot of the 100k dataset
```

### 2. CPU benchmark

```bash
python benchmark_cpu.py                                # all three datasets, 5 runs each
python benchmark_cpu.py date_100k.csv --repeats 10     # or pick your own
```

### 3. GPU benchmark

Open `benchmark_gpu.ipynb` in Google Colab with a **GPU runtime**, upload the three CSV files, and run all cells.
The first cell installs `cudf-cu12` and `cuml-cu12`.

## Repository layout

```
├── generare_date.py        # synthetic dataset generator (100k / 1M / 5M)
├── benchmark_cpu.py        # CPU timing (scikit-learn)
├── benchmark_gpu.ipynb     # GPU timing (RAPIDS cuML) + comparison chart
├── vizualizare.py          # scatter plot of the data
├── assets/                 # charts used in this README
├── docs/                   # original (Romanian) report + stage-1 screenshots
└── legacy/                 # first-stage prototypes (10k–100k), see legacy/README.md
```

## Tech stack

Python · scikit-learn · RAPIDS cuML / cuDF · NumPy · pandas · matplotlib · Google Colab

## What I learned

- A GPU is not automatically faster: start-up cost and data size matter more than expected.
- How easily a benchmark can mislead (cold start, run order, different machines, single runs).
- That scikit-learn's KMeans is already multi-threaded, so "adding parallelism" on top of it changes nothing.
