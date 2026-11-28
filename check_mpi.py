
import numpy as np

def read_results(filename):
    values = []

    with open(filename) as file:
        reading = False

        for line in file:
            if line.startswith("Equation"):
                reading = True
                continue

            if reading:
                parts = line.split()

                if len(parts) >= 2:
                    values.append(float(parts[1]))

    return np.array(values)


serial = read_results("results/result.txt")
mpi = read_results("results/result_mpi.txt")

if len(serial) != len(mpi):
    raise ValueError("Different number of equations")

difference = np.abs(serial - mpi)

print("MPI correctness check")
print("Number of equations:", len(serial))
print("Maximum difference:", np.max(difference))
print("Mean difference:", np.mean(difference))
print("RMS difference:", np.sqrt(np.mean(difference ** 2)))
