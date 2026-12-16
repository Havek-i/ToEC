#pragma once

#include "problems.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <vector>

namespace moead {
namespace metrics {

inline double euclidean_distance(const Point& a, const Point& b) {
    const double dx = a.first - b.first;
    const double dy = a.second - b.second;
    return std::sqrt(dx * dx + dy * dy);
}

// IGD (Inverted Generational Distance)
// IGD = (1/|P*|) * sum_{v in P*} min_{p in P} ||v - p||
// P* — истинный фронт (равномерная выборка), P — найденное приближение.
// Чем меньше, тем лучше.
inline double igd(const std::vector<Point>& true_front,
                  const std::vector<Point>& approximation) {
    if (true_front.empty()) return 0.0;
    if (approximation.empty()) return std::numeric_limits<double>::infinity();

    double sum = 0.0;
    for (const Point& v : true_front) {
        double best = std::numeric_limits<double>::infinity();
        for (const Point& p : approximation) {
            const double d = euclidean_distance(v, p);
            if (d < best) best = d;
        }
        sum += best;
    }
    return sum / static_cast<double>(true_front.size());
}

// HV (Hypervolume) для двух целей.
// Объём области, доминируемой приближением P относительно опорной точки r:
//   HV = area{ p : существует f in P, f <= p <= r }.
// Точный расчёт: оставляем только недоминируемые точки строго лучше r,
// сортируем по f1 по возрастанию (f2 при этом строго убывает) и суммируем
// площади прямоугольников:
//   HV = sum_i (x_{i+1} - x_i) * (r2 - y_i), x_{M+1} = r1.
// Чем больше, тем лучше.
inline double hypervolume(const std::vector<Point>& front, const Point& reference) {
    const double r1 = reference.first;
    const double r2 = reference.second;

    std::vector<Point> pts;
    pts.reserve(front.size());
    for (const Point& p : front) {
        if (p.first < r1 && p.second < r2) {
            pts.push_back(p);
        }
    }
    if (pts.empty()) return 0.0;

    std::sort(pts.begin(), pts.end(), [](const Point& a, const Point& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });

    // Отбираем недоминируемые точки: при возрастании f1 значение f2 должно
    // строго убывать.
    std::vector<Point> nd;
    nd.reserve(pts.size());
    double best_f2 = std::numeric_limits<double>::infinity();
    for (const Point& p : pts) {
        if (p.second < best_f2) {
            nd.push_back(p);
            best_f2 = p.second;
        }
    }

    double hv = 0.0;
    for (std::size_t i = 0; i < nd.size(); ++i) {
        const double x_i = nd[i].first;
        const double y_i = nd[i].second;
        const double x_next = (i + 1 < nd.size()) ? nd[i + 1].first : r1;
        hv += (x_next - x_i) * (r2 - y_i);
    }
    return hv;
}

// Spacing (SP) — стандартное отклонение минимальных расстояний между точками:
//   d_i = min_{j != i} ||p_i - p_j||
//   d_bar = (1/|P|) * sum_i d_i
//   SP = sqrt( (1/(|P|-1)) * sum_i (d_i - d_bar)^2 )
// Чем меньше, тем равномернее фронт.
inline double spacing(const std::vector<Point>& front) {
    const std::size_t n = front.size();
    if (n < 2) return 0.0;

    std::vector<double> d(n, std::numeric_limits<double>::infinity());
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const double dist = euclidean_distance(front[i], front[j]);
            if (dist < d[i]) d[i] = dist;
        }
    }

    double mean = 0.0;
    for (double v : d) mean += v;
    mean /= static_cast<double>(n);

    double variance = 0.0;
    for (double v : d) {
        const double diff = v - mean;
        variance += diff * diff;
    }
    variance /= static_cast<double>(n - 1);

    return std::sqrt(variance);
}

// Самопроверка метрик на «идеальном» фронте:
// прямая f2 = 1 - f1, f1 in [0, 1], равномерная сетка из 501 точки.
// Ожидается: IGD = 0, Spacing = 0,
// HV относительно r = (1.1, 1.1) равна 0.71:
//   integral_0^1 (1.1 - (1 - x)) dx + (1.1 - 1) * 1.1 = 0.6 + 0.11.
inline bool self_test() {
    const int m = 501;
    std::vector<Point> ideal;
    ideal.reserve(m);
    for (int i = 0; i < m; ++i) {
        const double x = static_cast<double>(i) / static_cast<double>(m - 1);
        ideal.emplace_back(x, 1.0 - x);
    }

    const Point ref{1.1, 1.1};
    const double igd_val = igd(ideal, ideal);
    const double hv_val = hypervolume(ideal, ref);
    const double sp_val = spacing(ideal);
    const double expected_hv = 0.71;

    const bool ok_igd = igd_val < 1e-9;
    const bool ok_hv = std::abs(hv_val - expected_hv) < 1e-9;
    const bool ok_sp = sp_val < 1e-9;
    const bool ok = ok_igd && ok_hv && ok_sp;

    std::cout << "[self-test] ideal front f2 = 1 - f1 (501 points)\n";
    std::cout << "  IGD      = " << igd_val << " (expected ~0) "
              << (ok_igd ? "PASS" : "FAIL") << "\n";
    std::cout << "  HV       = " << hv_val << " (expected " << expected_hv << ") "
              << (ok_hv ? "PASS" : "FAIL") << "\n";
    std::cout << "  Spacing  = " << sp_val << " (expected ~0) "
              << (ok_sp ? "PASS" : "FAIL") << "\n";
    std::cout << "[self-test] " << (ok ? "PASSED" : "FAILED") << "\n";

    return ok;
}

}  // namespace metrics
}  // namespace moead
