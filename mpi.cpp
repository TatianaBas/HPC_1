
#include <mpi.h>

#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <algorithm>

#include "problem.hpp"
#include "adams.hpp"

// Обмен граничными значениями между процессами.
void exchange_halo(
    const std::vector<double>& y,
    std::vector<double>& extended,
    int rank,
    int size
) {
    int local_n = static_cast<int>(y.size());

    // Заполняем центральную часть расширенного вектора.
    for (int i = 0; i < local_n; ++i) {
        extended[i + 1] = y[i];
    }

    // Один процесс: периодические границы находятся локально.
    if (size == 1) {
        extended[0] = y[local_n - 1];
        extended[local_n + 1] = y[0];
        return;
    }

    int left = (rank - 1 + size) % size;
    int right = (rank + 1) % size;

    // Получаем первое значение правого процесса.
    MPI_Sendrecv(
        &y[0], 1, MPI_DOUBLE, left, 0,
        &extended[local_n + 1], 1, MPI_DOUBLE, right, 0,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE
    );

    // Получаем последнее значение левого процесса.
    MPI_Sendrecv(
        &y[local_n - 1], 1, MPI_DOUBLE, right, 1,
        &extended[0], 1, MPI_DOUBLE, left, 1,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE
    );
}

// Вычисление правой части для локального участка системы.
std::vector<double> calculate_f_local(
    const std::vector<double>& y,
    int rank,
    int size
) {
    int local_n = static_cast<int>(y.size());

    std::vector<double> extended(local_n + 2);

    exchange_halo(y, extended, rank, size);

    std::vector<double> result(local_n);

    for (int i = 0; i < local_n; ++i) {
        int j = i + 1;

        result[i] =
            -ALPHA * extended[j]
            + BETA * (
                extended[j - 1]
                - 2.0 * extended[j]
                + extended[j + 1]
            )
            + GAMMA * std::sin(extended[j]);
    }

    return result;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = 10000;
    const int steps = 10000;

    const double h = (T_END - T_START) / steps;
    const double epsilon = 1e-12;
    const int max_iterations = 100;

    // Проверяем возможность распределения системы.
    if (N < size) {
        if (rank == 0) {
            std::cerr
                << "Error: number of equations must be "
                << "greater than or equal to number of processes\n";
        }

        MPI_Finalize();
        return 1;
    }

    // Распределение уравнений между процессами.
    std::vector<int> counts(size);
    std::vector<int> displs(size);

    int base = N / size;
    int remainder = N % size;

    int offset = 0;

    for (int p = 0; p < size; ++p) {
        counts[p] = base + (p < remainder ? 1 : 0);
        displs[p] = offset;
        offset += counts[p];
    }

    int local_n = counts[rank];
    int global_start = displs[rank];

    // Формируем локальный начальный вектор.
    std::vector<double> y0(local_n);

    for (int i = 0; i < local_n; ++i) {
        int global_i = global_start + i;
        y0[i] = initial_condition(global_i, N);
    }

    // Функция вычисления локальной правой части.
    // Обмен граничными значениями выполняется внутри неё.
    auto calculate_rhs = [rank, size](
        const std::vector<double>& y
    ) {
        return calculate_f_local(y, rank, size);
    };

    // Общая евклидова норма с использованием MPI_Allreduce.
    auto calculate_norm = [](
        const std::vector<double>& difference
    ) {
        double local_sum = 0.0;

        for (double value : difference) {
            local_sum += value * value;
        }

        double global_sum = 0.0;

        MPI_Allreduce(
            &local_sum,
            &global_sum,
            1,
            MPI_DOUBLE,
            MPI_SUM,
            MPI_COMM_WORLD
        );

        return std::sqrt(global_sum);
    };

    std::vector<double> local_results;

    // Синхронизируем процессы перед измерением времени.
    MPI_Barrier(MPI_COMM_WORLD);

    double start_time = MPI_Wtime();

    try {
        // Используется общий алгоритм из adams.hpp.
        local_results = adams_solve(
            y0,
            h,
            steps,
            calculate_rhs,
            calculate_norm,
            epsilon,
            max_iterations
        );
    }
    catch (const std::exception& e) {
        std::cerr << "Process " << rank
                  << ": " << e.what() << '\n';

        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    double local_elapsed = MPI_Wtime() - start_time;
    double elapsed_time = 0.0;

    // Время параллельного выполнения определяется
    // временем самого медленного процесса.
    MPI_Reduce(
        &local_elapsed,
        &elapsed_time,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    // Собираем итоговый вектор на процессе 0.
    std::vector<double> results;

    if (rank == 0) {
        results.resize(N);
    }

    MPI_Gatherv(
        local_results.data(),
        local_n,
        MPI_DOUBLE,
        rank == 0 ? results.data() : nullptr,
        counts.data(),
        displs.data(),
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    // Вывод и сохранение результатов выполняет процесс 0.
    if (rank == 0) {
        double min_value = results[0];
        double max_value = results[0];
        double sum = 0.0;

        for (double value : results) {
            min_value = std::min(min_value, value);
            max_value = std::max(max_value, value);
            sum += value;
        }

        double average = sum / N;

        std::cout << std::scientific << std::setprecision(10);

        std::cout << "Parallel Adams method (MPI)\n";
        std::cout << "Problem: coupled nonlinear ODE system\n";
        std::cout << "Number of equations: " << N << '\n';
        std::cout << "Number of steps: " << steps << '\n';
        std::cout << "Number of processes: " << size << '\n';
        std::cout << "Step size: " << h << '\n';
        std::cout << "Corrector epsilon: " << epsilon << '\n';

        std::cout << "Minimum final value: "
                  << min_value << '\n';

        std::cout << "Maximum final value: "
                  << max_value << '\n';

        std::cout << "Average final value: "
                  << average << '\n';

        std::cout << "Execution time: "
                  << elapsed_time << " s\n";

        std::ofstream file("results/result_mpi.txt");

        if (!file.is_open()) {
            std::cerr
                << "Error: cannot open results/result_mpi.txt\n";

            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }

        file << std::scientific << std::setprecision(15);

        file << "Parallel Adams method (MPI)\n";
        file << "Problem: coupled nonlinear ODE system\n";
        file << "Number of equations: " << N << '\n';
        file << "Number of steps: " << steps << '\n';
        file << "Number of processes: " << size << '\n';
        file << "Step size: " << h << '\n';
        file << "Corrector epsilon: " << epsilon << '\n';

        file << "Minimum final value: " << min_value << '\n';
        file << "Maximum final value: " << max_value << '\n';
        file << "Average final value: " << average << '\n';

        file << "Equation\tFinal value\n";

        for (int i = 0; i < N; ++i) {
            file << i << '\t' << results[i] << '\n';
        }

        file.close();

        std::cout << "Results saved to results/result_mpi.txt\n";
    }

    MPI_Finalize();

    return 0;
}
