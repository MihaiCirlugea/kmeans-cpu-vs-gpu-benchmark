"""K-Means on the CPU: 1 thread vs. all threads, several runs each."""
import argparse
import csv
import os
import statistics
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


def fit(X):
    return KMeans(n_clusters=4, n_init=1, random_state=42).fit(X)


def measure(X, threads, repeats):
    """Time fit() `repeats` times. scikit-learn runs K-Means on OpenMP threads, so that is what we limit."""
    times = []
    with threadpool_limits(limits=threads):
        fit(X)  # warm-up, not measured
        for _ in range(repeats):
            start = time.perf_counter()
            fit(X)
            times.append(time.perf_counter() - start)
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", default=["date_100k.csv", "date_1m.csv", "date_5m.csv"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", default="results_cpu.csv")
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")

    all_threads = os.cpu_count()
    rows = []
    print(f"{'dataset':<16}{'threads':>8}{'mean (s)':>12}{'std (s)':>12}")
    for path in args.files:
        X = pd.read_csv(path).to_numpy(dtype=np.float64)
        for threads in (1, all_threads):
            times = measure(X, threads, args.repeats)
            mean, std = statistics.mean(times), statistics.stdev(times)
            print(f"{path:<16}{threads:>8}{mean:>12.4f}{std:>12.4f}")
            rows += [(path, len(X), threads, run, t) for run, t in enumerate(times, 1)]

    with open(args.output, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "points", "threads", "run", "seconds"])
        writer.writerows(rows)
    print(f"\nRaw timings saved to {args.output}")


if __name__ == "__main__":
    main()
