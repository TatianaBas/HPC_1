
#ifndef ADAMS_HPP
#define ADAMS_HPP

#include <vector>
#include <cmath>
#include <stdexcept>
#include <cstddef>

// Общий алгоритм вычисления правой части.
// Function должна иметь интерфейс:
// calculate_f(y) -> vector<double>
template <typename Function>
std::vector<double> calculate_f(
    const std::vector<double>& y,
    Function calculate_rhs
) {
    return calculate_rhs(y);
}

// Один шаг RK4
template <typename Function>
std::vector<double> rk4_step(
    const std::vector<double>& y,
    double h,
    Function calculate_rhs
) {
    const std::size_t N = y.size();

    std::vector<double> k1 = calculate_rhs(y);

    std::vector<double> temp(N);
    for (std::size_t i = 0; i < N; ++i)
        temp[i] = y[i] + h * k1[i] / 2.0;

    std::vector<double> k2 = calculate_rhs(temp);

    for (std::size_t i = 0; i < N; ++i)
        temp[i] = y[i] + h * k2[i] / 2.0;

    std::vector<double> k3 = calculate_rhs(temp);

    for (std::size_t i = 0; i < N; ++i)
        temp[i] = y[i] + h * k3[i];

    std::vector<double> k4 = calculate_rhs(temp);

    std::vector<double> result(N);

    for (std::size_t i = 0; i < N; ++i) {
        result[i] = y[i] + h / 6.0 * (
            k1[i] + 2.0 * k2[i]
            + 2.0 * k3[i] + k4[i]
        );
    }

    return result;
}

// Общая норма разности.
// Для последовательного режима используется евклидова норма.
// Для MPI можно передать функцию с MPI_Allreduce.
inline double euclidean_norm(
    const std::vector<double>& difference
) {
    double sum = 0.0;

    for (double value : difference)
        sum += value * value;

    return std::sqrt(sum);
}

// Общий метод Адамса: AB4 predictor + AM4 corrector.
// calculate_rhs — вычисление правой части.
// calculate_norm — вычисление нормы отклонения.
template <typename Function, typename NormFunction>
std::vector<double> adams_solve(
    std::vector<double> y0,
    double h,
    int steps,
    Function calculate_rhs,
    NormFunction calculate_norm,
    double epsilon = 1e-12,
    int max_iterations = 100
) {
    if (steps < 3)
        throw std::invalid_argument(
            "Number of steps must be at least 3"
        );

    const std::size_t N = y0.size();

    // Первые три шага методом RK4.
    std::vector<double> y1 =
        rk4_step(y0, h, calculate_rhs);

    std::vector<double> y2 =
        rk4_step(y1, h, calculate_rhs);

    std::vector<double> y3 =
        rk4_step(y2, h, calculate_rhs);

    // История производных.
    std::vector<double> F0 = calculate_rhs(y0);
    std::vector<double> F1 = calculate_rhs(y1);
    std::vector<double> F2 = calculate_rhs(y2);
    std::vector<double> F3 = calculate_rhs(y3);

    // Основной цикл Адамса.
    for (int n = 3; n < steps; ++n) {

        // AB4 predictor.
        std::vector<double> predictor(N);

        for (std::size_t i = 0; i < N; ++i) {
            predictor[i] = y3[i] + h / 24.0 * (
                55.0 * F3[i]
                - 59.0 * F2[i]
                + 37.0 * F1[i]
                - 9.0 * F0[i]
            );
        }

        // AM4 corrector.
        std::vector<double> y_corrected = predictor;
        bool converged = false;

        for (int iteration = 0;
             iteration < max_iterations;
             ++iteration) {

            std::vector<double> F_corrected =
                calculate_rhs(y_corrected);

            std::vector<double> y_next(N);
            std::vector<double> difference(N);

            for (std::size_t i = 0; i < N; ++i) {
                y_next[i] = y3[i] + h / 24.0 * (
                    9.0 * F_corrected[i]
                    + 19.0 * F3[i]
                    - 5.0 * F2[i]
                    + F1[i]
                );

                difference[i] =
                    y_next[i] - y_corrected[i];
            }

            double delta = calculate_norm(difference);

            y_corrected.swap(y_next);

            if (delta <= epsilon) {
                converged = true;
                break;
            }
        }

        if (!converged)
            throw std::runtime_error(
                "Adams corrector did not converge"
            );

        // Сдвиг истории производных.
        F0.swap(F1);
        F1.swap(F2);
        F2.swap(F3);

        y3.swap(y_corrected);

        F3 = calculate_rhs(y3);
    }

    return y3;
}

#endif
