
#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "problem.hpp"
#include "adams.hpp"

int main() {
    const int N = 10000;
    const int steps = 10000;

    const double h = (T_END - T_START) / steps;
    const double epsilon = 1e-12;
    const int max_iterations = 100;

    // Начальные значения системы.
    std::vector<double> y0 = create_initial_values(N);

    // Функция вычисления правой части системы.
    auto calculate_rhs = [N](
        const std::vector<double>& y
    ) {
        std::vector<double> result(N);

        for (int i = 0; i < N; ++i) {
            result[i] = f(i, y, N);
        }

        return result;
    };

    // Последовательная евклидова норма.
    auto calculate_norm = [](
        const std::vector<double>& difference
    ) {
        return euclidean_norm(difference);
    };

    std::vector<double> results;

    auto start = std::chrono::high_resolution_clock::now();

    try {
        results = adams_solve(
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
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    auto finish = std::chrono::high_resolution_clock::now();

    double elapsed_time =
        std::chrono::duration<double>(finish - start).count();

    // Вычисление характеристик конечного решения.
    double min_value = results[0];
    double max_value = results[0];
    double sum = 0.0;

    for (double value : results) {
        if (value < min_value)
            min_value = value;

        if (value > max_value)
            max_value = value;

        sum += value;
    }

    double average = sum / N;

    // Вывод результатов.
    std::cout << std::scientific << std::setprecision(10);

    std::cout << "Sequential Adams method\n";
    std::cout << "Problem: coupled nonlinear ODE system\n";
    std::cout << "Number of equations: " << N << '\n';
    std::cout << "Number of steps: " << steps << '\n';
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

    // Сохранение результатов.
    std::ofstream file("results/result.txt");

    if (!file.is_open()) {
        std::cerr << "Error: cannot open results/result.txt\n";
        return 1;
    }

    file << std::scientific << std::setprecision(15);

    file << "Sequential Adams method\n";
    file << "Problem: coupled nonlinear ODE system\n";
    file << "Number of equations: " << N << '\n';
    file << "Number of steps: " << steps << '\n';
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

    std::cout << "Results saved to results/result.txt\n";

    return 0;
}
