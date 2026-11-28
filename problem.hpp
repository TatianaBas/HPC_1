
#ifndef PROBLEM_HPP
#define PROBLEM_HPP

#include <cmath>
#include <vector>

// Параметры задачи
const double T_START = 0.0;
const double T_END = 10.0;

// Коэффициенты системы
const double ALPHA = 0.1;
const double BETA = 2.0;
const double GAMMA = 0.05;

// Начальное условие:
// y_i(0) = 1 + 0.1 * sin(2 * pi * i / N)
inline double initial_condition(int i, int N) {
    const double PI = std::acos(-1.0);

    return 1.0 + 0.1 *
        std::sin(2.0 * PI * i / N);
}

// Правая часть системы:
// y_i' = -alpha*y_i
//        + beta*(y_(i-1) - 2*y_i + y_(i+1))
//        + gamma*sin(y_i)
//
// Используются периодические граничные условия.
inline double f(
    int i,
    const std::vector<double>& y,
    int N
) {
    // Индексы соседних элементов
    int left = (i - 1 + N) % N;
    int right = (i + 1) % N;

    return -ALPHA * y[i]
        + BETA * (y[left] - 2.0 * y[i] + y[right])
        + GAMMA * std::sin(y[i]);
}

// Создание начального вектора
inline std::vector<double> create_initial_values(int N) {
    std::vector<double> y(N);

    for (int i = 0; i < N; ++i) {
        y[i] = initial_condition(i, N);
    }

    return y;
}

#endif
