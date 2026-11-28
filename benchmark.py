import subprocess
import re
import csv
import statistics
import matplotlib.pyplot as plt

import os

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Настройки эксперимента
REPEATS = 5
PROCESS_COUNTS = [1, 2, 4, 8]

SERIAL_COMMAND = ["./serial"]
MPI_COMMAND = ["mpirun"]


# Извлечение времени из вывода программы
def run_program(command):
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True
    )

    output = result.stdout + result.stderr

    match = re.search(
        r"Execution time:\s*([0-9.eE+-]+)",
        output
    )

    if not match:
        print("Cannot find execution time in output:")
        print(output)
        raise RuntimeError("Execution time not found")

    return float(match.group(1))


# Запуск последовательной версии
serial_times = []

print("=" * 60)
print("SEQUENTIAL BENCHMARK")
print("=" * 60)

for i in range(REPEATS):
    print(f"Serial run {i + 1}/{REPEATS}...", end=" ")

    elapsed = run_program(SERIAL_COMMAND)
    serial_times.append(elapsed)

    print(f"{elapsed:.6f} s")

serial_average = statistics.mean(serial_times)
serial_std = statistics.stdev(serial_times) if REPEATS > 1 else 0.0

print(f"\nSerial average: {serial_average:.6f} s")
print(f"Serial standard deviation: {serial_std:.6f} s")


# Запуск MPI-версии
mpi_results = {}

for processes in PROCESS_COUNTS:
    times = []

    print("\n" + "=" * 60)
    print(f"MPI BENCHMARK: {processes} PROCESSES")
    print("=" * 60)

    for i in range(REPEATS):
        command = MPI_COMMAND + [
            "-np", str(processes), "./mpi"
        ]

        print(
            f"MPI {processes} run {i + 1}/{REPEATS}...",
            end=" "
        )

        elapsed = run_program(command)
        times.append(elapsed)

        print(f"{elapsed:.6f} s")

    average = statistics.mean(times)
    std = statistics.stdev(times) if REPEATS > 1 else 0.0

    speedup = serial_average / average
    efficiency = speedup / processes * 100.0

    mpi_results[processes] = {
        "times": times,
        "average": average,
        "std": std,
        "speedup": speedup,
        "efficiency": efficiency
    }


# Итоговая таблица
print("\n")
print("=" * 78)
print("BENCHMARK SUMMARY")
print("=" * 78)

print(
    f"{'Mode':<12}"
    f"{'Avg time (s)':>15}"
    f"{'Std dev (s)':>15}"
    f"{'Speedup':>13}"
    f"{'Efficiency':>15}"
)

print("-" * 78)

print(
    f"{'Serial':<12}"
    f"{serial_average:>15.6f}"
    f"{serial_std:>15.6f}"
    f"{1.0:>13.3f}"
    f"{100.0:>14.2f}%"
)

for processes, data in mpi_results.items():
    print(
        f"{'MPI ' + str(processes):<12}"
        f"{data['average']:>15.6f}"
        f"{data['std']:>15.6f}"
        f"{data['speedup']:>13.3f}"
        f"{data['efficiency']:>14.2f}%"
    )

print("=" * 78)


# Сохранение результатов в CSV
with open(os.path.join(RESULTS_DIR, "benchmark_results.csv"), "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Mode",
        "Processes",
        "Run",
        "Time (s)",
        "Average (s)",
        "Std dev (s)",
        "Speedup",
        "Efficiency (%)"
    ])

    for i, elapsed in enumerate(serial_times, start=1):
        writer.writerow([
            "Serial", 1, i, elapsed,
            serial_average, serial_std, 1.0, 100.0
        ])

    for processes, data in mpi_results.items():
        for i, elapsed in enumerate(data["times"], start=1):
            writer.writerow([
                "MPI",
                processes,
                i,
                elapsed,
                data["average"],
                data["std"],
                data["speedup"],
                data["efficiency"]
            ])

print("\nResults saved to benchmark_results.csv")


# ==========================================
# GRAPH 1: EXECUTION TIME
# ==========================================

labels = ["Serial"] + [
    f"MPI {p}" for p in PROCESS_COUNTS
]

times = [serial_average] + [
    mpi_results[p]["average"] for p in PROCESS_COUNTS
]

errors = [serial_std] + [
    mpi_results[p]["std"] for p in PROCESS_COUNTS
]

plt.figure(figsize=(9, 6))

bars = plt.bar(
    labels,
    times,
    yerr=errors,
    capsize=5
)

plt.ylabel("Execution time (seconds)")
plt.xlabel("Execution mode")
plt.title("Execution Time Comparison")
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, times):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.3f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "execution_time.png"), dpi=300)
plt.close()


# ==========================================
# GRAPH 2: SPEEDUP
# ==========================================

speedups = [
    mpi_results[p]["speedup"] for p in PROCESS_COUNTS
]

ideal_speedup = PROCESS_COUNTS

plt.figure(figsize=(9, 6))

plt.plot(
    PROCESS_COUNTS,
    speedups,
    marker="o",
    label="Measured speedup"
)

plt.plot(
    PROCESS_COUNTS,
    ideal_speedup,
    linestyle="--",
    marker="s",
    label="Ideal speedup"
)

plt.xlabel("Number of MPI processes")
plt.ylabel("Speedup")
plt.title("Parallel Speedup")
plt.xticks(PROCESS_COUNTS)
plt.grid(alpha=0.3)
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "speedup.png"), dpi=300)
plt.close()

print("Graphs saved:")
print("  execution_time.png")
print("  speedup.png")
