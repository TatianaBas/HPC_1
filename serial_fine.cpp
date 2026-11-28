
#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "adams.hpp"

int main() {
    // Параметры задачи
    const int N = 10000;
    const int steps = 20000;

    const double h = (T_END - T_START) / steps;
    const double epsilon = 1e-12;
    const int max_iterations = 100;

    // Результаты решения
    std::vector<double> results;

    // Начало измерения времени
    auto start = std::chrono::high_resolution_clock::now();

    try {
        // Решение всей системы методом Адамса
        results = adams_solve(
            N,
            h,
            steps,
            epsilon,
            max_iterations
        );
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    // Конец измерения времени
    auto finish = std::chrono::high_resolution_clock::now();

    double elapsed_time =
        std::chrono::duration<double>(finish - start).count();

    // Вычисление минимального и максимального значений
    double min_value = results[0];
    double max_value = results[0];

    double sum = 0.0;

    for (int i = 0; i < N; ++i) {
        if (results[i] < min_value) {
            min_value = results[i];
        }

        if (results[i] > max_value) {
            max_value = results[i];
        }

        sum += results[i];
    }

    double average = sum / N;

    // Вывод результатов
    std::cout << std::scientific << std::setprecision(10);

    std::cout << "Sequential Adams method\n";
    std::cout << "Problem: coupled nonlinear ODE system\n";
    std::cout << "Number of equations: " << N << '\n';
    std::cout << "Number of steps: " << steps << '\n';
    std::cout << "Step size: " << h << '\n';
    std::cout << "Corrector epsilon: " << epsilon << '\n';
    std::cout << "Minimum final value: " << min_value << '\n';
    std::cout << "Maximum final value: " << max_value << '\n';
    std::cout << "Average final value: " << average << '\n';
    std::cout << "Execution time: "
              << elapsed_time << " seconds\n";

    // Сохранение результатов в файл
    std::ofstream file("results/result.txt");

    if (!file.is_open()) {
        std::cerr << "Error: cannot open results/result.txt\n";
        return 1;
    }

    file << std::scientific << std::setprecision(12);

    file << "Sequential Adams method\n";
    file << "Problem: coupled nonlinear ODE system\n";
    file << "Number of equations: " << N << '\n';
    file << "Number of steps: " << steps << '\n';
    file << "Step size: " << h << '\n';
    file << "Corrector epsilon: " << epsilon << '\n';
    file << "Execution time: " << elapsed_time << " seconds\n";
    file << "Minimum final value: " << min_value << '\n';
    file << "Maximum final value: " << max_value << '\n';
    file << "Average final value: " << average << "\n\n";

    file << "Equation\tFinal value\n";

    for (int i = 0; i < N; ++i) {
        file << i << '\t' << results[i] << '\n';
    }

    file.close();

    std::cout << "Results saved to results/result.txt\n";

    return 0;
}
