
import numpy as np

def read_results(filename):
    values = []

    with open(filename, "r") as file:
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


coarse = read_results("results/result_h001.txt")
fine = read_results("results/result_h0005.txt")

if len(coarse) != len(fine):
    raise ValueError("Different numbers of equations")

difference = np.abs(coarse - fine)

print("Numerical convergence check")
print("Number of equations:", len(coarse))
print("Maximum difference:", np.max(difference))
print("Mean difference:", np.mean(difference))
print("RMS difference:", np.sqrt(np.mean(difference ** 2)))
