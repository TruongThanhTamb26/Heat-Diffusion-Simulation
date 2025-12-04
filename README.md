# OpenMP Heat Diffusion (Lab 1)

This project simulates post-disaster heat diffusion across a 4,000 × 4,000 grid that represents 1,600 km² of terrain. Each cell stores the temperature of a 100 m² area. The kernel performs a 3 × 3 convolution that smooths the heat map over at least 100 iterations.

The assignment requires:

1. A sequential convolution baseline (100+ iterations).
2. At least two OpenMP-based parallel convolutions (100+ iterations each).
3. Timing comparisons between sequential and parallel runs.

All three requirements are covered in `Lab1.cpp` via the `sequential`, `parallel1`, and `parallel2` functions.

## Project layout

```
Lab1.cpp           # Source code with sequential + two OpenMP kernels
heat_matrix.csv    # 4000x4000 heat intensity input (center-hot, border=30°C)
Makefile           # Build, run, and clean targets
README.md          # This document
Parallel_Computing__Lab_1.pdf  # Assignment PDF (reference)
```

## Prerequisites

- g++ (or clang++) with OpenMP support (GCC 9+ recommended)
- POSIX-like environment (Linux/macOS)

## Build

From the project root (`Lab1/`), compile via:

```bash
make
```

The command expands to `g++ -O3 -std=c++17 -fopenmp Lab1.cpp -o Lab1`.

## Run

Use the bundled `run` target to execute the program with a configurable thread count:

```bash
make run THREADS=12
```

- `THREADS` defaults to 12 if omitted.
- The run prints elapsed time for the sequential baseline and each parallel variant so you can report speedups.

You can also run the binary manually once it is built:

```bash
OMP_NUM_THREADS=12 ./Lab1
```

## Parallel strategies implemented

| Function    | Description                                          |
|-------------|------------------------------------------------------|
| `parallel1` | 2-D `collapse(2)` parallel loops, balanced workload  |
| `parallel2` | 1-D loops with `schedule(dynamic, 64)` for hotspots   |

Both algorithms share the flattened memory layout, direct in-place padding, and pointer swapping to avoid redundant copies and to minimize cache misses.

## Notes

- Input padding uses 30 °C (as required) and is injected directly while reading the CSV file, so no extra O(N²) shifts occur.
- Feel free to tweak `THREADS` or OpenMP scheduling clauses when gathering performance data for your report.
- `make clean` removes the compiled binary if you need a fresh build.
