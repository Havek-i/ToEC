#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace moead {

using Vec = std::vector<double>;
using Point = std::pair<double, double>;

// Тестовые задачи ZDT1, ZDT2, ZDT3 (все цели минимизируются).
//
// Для всех задач:
//   f1(x) = x[0]
//   g(x)  = 1 + 9/(n-1) * sum_{i=1}^{n-1} x[i]
//   f2(x) = g(x) * h(f1/g)
//
// ZDT1 (выпуклый фронт):    h(u) = 1 - sqrt(u)
// ZDT2 (невыпуклый фронт):  h(u) = 1 - u^2
// ZDT3 (разрывной фронт):   h(u) = 1 - sqrt(u) - u * sin(10*pi*u)
//
// Истинный фронт Парето (при g = 1):
//   ZDT1: f2 = 1 - sqrt(f1),                          f1 in [0, 1]
//   ZDT2: f2 = 1 - f1^2,                              f1 in [0, 1]
//   ZDT3: f2 = 1 - sqrt(f1) - f1 * sin(10*pi*f1),     f1 in [0, 1]
//
// Переменные принадлежат [0, 1], размерность n = 30 по умолчанию.
class Problem {
public:
    enum class Type { ZDT1, ZDT2, ZDT3 };

    Problem(Type type, int n_vars = 30) : type_(type), n_(n_vars) {
        if (n_vars < 2) {
            throw std::invalid_argument("Problem dimension n must be >= 2");
        }
    }

    static Problem from_name(const std::string& name, int n_vars = 30) {
        if (name == "zdt1") return Problem(Type::ZDT1, n_vars);
        if (name == "zdt2") return Problem(Type::ZDT2, n_vars);
        if (name == "zdt3") return Problem(Type::ZDT3, n_vars);
        throw std::invalid_argument("Unknown problem: " + name);
    }

    std::string name() const {
        switch (type_) {
            case Type::ZDT1: return "zdt1";
            case Type::ZDT2: return "zdt2";
            case Type::ZDT3: return "zdt3";
        }
        return "unknown";
    }

    int dimension() const { return n_; }

    Point evaluate(const Vec& x) const {
        if (static_cast<int>(x.size()) != n_) {
            throw std::invalid_argument("Solution dimension does not match problem dimension");
        }

        const double pi = 3.141592653589793238462643383279502884;
        const double f1 = x[0];

        double sum = 0.0;
        for (int i = 1; i < n_; ++i) {
            sum += x[i];
        }
        const double g = 1.0 + 9.0 * sum / static_cast<double>(n_ - 1);

        double h = 0.0;
        switch (type_) {
            case Type::ZDT1:
                h = 1.0 - std::sqrt(f1 / g);
                break;
            case Type::ZDT2:
                h = 1.0 - (f1 / g) * (f1 / g);
                break;
            case Type::ZDT3:
                h = 1.0 - std::sqrt(f1 / g) - (f1 / g) * std::sin(10.0 * pi * f1);
                break;
        }

        return Point{f1, g * h};
    }

    // Аналитический истинный фронт Парето: равномерная выборка по f1 in [0, 1].
    std::vector<Point> true_front(int num_points) const {
        if (num_points < 2) {
            throw std::invalid_argument("true_front needs at least 2 points");
        }

        const double pi = 3.141592653589793238462643383279502884;
        std::vector<Point> front;
        front.reserve(static_cast<std::size_t>(num_points));

        for (int i = 0; i < num_points; ++i) {
            const double f1 = static_cast<double>(i) / static_cast<double>(num_points - 1);
            double f2 = 0.0;
            switch (type_) {
                case Type::ZDT1:
                    f2 = 1.0 - std::sqrt(f1);
                    break;
                case Type::ZDT2:
                    f2 = 1.0 - f1 * f1;
                    break;
                case Type::ZDT3:
                    f2 = 1.0 - std::sqrt(f1) - f1 * std::sin(10.0 * pi * f1);
                    break;
            }
            front.emplace_back(f1, f2);
        }
        return front;
    }

private:
    Type type_;
    int n_;
};

}  // namespace moead
