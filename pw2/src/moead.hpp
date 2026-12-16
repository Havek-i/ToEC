#pragma once

#include "metrics.hpp"
#include "problems.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace moead {

// Параметры алгоритма MOEA/D. Значения по умолчанию переопределяются
// в main.cpp (структура Config).
struct Options {
    int N = 100;                 // число подзадач (N = H + 1 для 2 целей)
    int H = 99;                  // параметр simplex-lattice (H = N - 1)
    int T = 20;                  // размер окрестности B(i)
    int generations = 100;       // число поколений
    int n_vars = 30;             // размерность вектора решения
    double pc = 0.9;             // вероятность SBX
    double eta_c = 15.0;         // параметр распределения SBX
    double eta_m = 20.0;         // параметр полиномиальной мутации
    double pm = 0.0;             // вероятность мутации; 0 => 1/n_vars
    std::size_t archive_limit = 200;  // максимальный размер архива
};

struct Result {
    std::vector<Point> front;  // внешний архив (только цели f1, f2)
    double seconds = 0.0;
};

namespace detail {

using Weights = std::vector<std::array<double, 2>>;
using Neighbors = std::vector<std::vector<int>>;

struct Individual {
    Vec x;
    Point f;
};

// Simplex-lattice design для двух целей:
// lambda^i = (i/H, 1 - i/H), i = 0..H, N = H + 1.
inline Weights generate_weights(int N, int H) {
    Weights w;
    w.reserve(static_cast<std::size_t>(N));
    for (int i = 0; i <= H; ++i) {
        const double lambda1 = static_cast<double>(i) / static_cast<double>(H);
        const double lambda2 = 1.0 - lambda1;
        w.push_back({lambda1, lambda2});
    }
    return w;
}

// Для каждой подзадачи i — индексы T ближайших весовых векторов
// по евклидову расстоянию (включая сам i).
inline Neighbors build_neighbors(const Weights& weights, int T) {
    const int N = static_cast<int>(weights.size());
    Neighbors B(static_cast<std::size_t>(N));

    for (int i = 0; i < N; ++i) {
        std::vector<int> order(static_cast<std::size_t>(N));
        std::iota(order.begin(), order.end(), 0);

        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const double da =
                (weights[a][0] - weights[i][0]) * (weights[a][0] - weights[i][0]) +
                (weights[a][1] - weights[i][1]) * (weights[a][1] - weights[i][1]);
            const double db =
                (weights[b][0] - weights[i][0]) * (weights[b][0] - weights[i][0]) +
                (weights[b][1] - weights[i][1]) * (weights[b][1] - weights[i][1]);
            if (da != db) return da < db;
            return a < b;
        });

        order.resize(static_cast<std::size_t>(T));
        B[static_cast<std::size_t>(i)] = std::move(order);
    }
    return B;
}

// Скрещивание SBX (simulated binary crossover) с ограничением [0, 1].
// С вероятностью pc создаётся потомок от двух родителей, иначе потомок
// совпадает с первым родителем.
inline Vec crossover_sbx(const Vec& parent1, const Vec& parent2, double pc,
                         double eta_c, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    Vec child = parent1;

    if (uniform(rng) > pc) {
        return child;
    }

    const double inv_exp = 1.0 / (eta_c + 1.0);
    for (std::size_t i = 0; i < child.size(); ++i) {
        double p1 = parent1[i];
        double p2 = parent2[i];

        // Случайно меняем родителей местами для симметричности.
        if (uniform(rng) > 0.5) {
            std::swap(p1, p2);
        }

        if (std::abs(p1 - p2) < 1e-14) {
            child[i] = p1;
            continue;
        }

        const double u = uniform(rng);
        double beta;
        if (u <= 0.5) {
            beta = std::pow(2.0 * u, inv_exp);
        } else {
            beta = std::pow(1.0 / (2.0 * (1.0 - u)), inv_exp);
        }

        const double c = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2);
        child[i] = std::clamp(c, 0.0, 1.0);
    }

    return child;
}

// Полиномиальная мутация с границами [0, 1].
// Каждая координата мутирует независимо с вероятностью pm.
inline void mutate_polynomial(Vec& x, double pm, double eta_m,
                              std::mt19937_64& rng) {
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const double inv_exp = 1.0 / (eta_m + 1.0);

    for (std::size_t i = 0; i < x.size(); ++i) {
        if (uniform(rng) >= pm) continue;

        const double y = x[i];
        const double delta1 = y;        // (y - lb) / (ub - lb), lb = 0
        const double delta2 = 1.0 - y;  // (ub - y) / (ub - lb), ub = 1
        const double r = uniform(rng);

        double delta_q;
        if (r <= 0.5) {
            const double base =
                2.0 * r + (1.0 - 2.0 * r) * std::pow(1.0 - delta1, eta_m + 1.0);
            delta_q = std::pow(std::max(0.0, base), inv_exp) - 1.0;
        } else {
            const double base =
                2.0 * (1.0 - r) +
                2.0 * (r - 0.5) * std::pow(1.0 - delta2, eta_m + 1.0);
            delta_q = 1.0 - std::pow(std::max(0.0, base), inv_exp);
        }

        x[i] = std::clamp(y + delta_q, 0.0, 1.0);
    }
}

// Скаляризация Чебышёва:
// g(x | lambda^i, z) = max_m { lambda_m^i * |f_m(x) - z_m| }.
inline double tchebycheff(const Point& f, const std::array<double, 2>& lambda,
                          const Point& z) {
    const double g1 = lambda[0] * std::abs(f.first - z.first);
    const double g2 = lambda[1] * std::abs(f.second - z.second);
    return std::max(g1, g2);
}

inline bool weakly_dominates(const Point& a, const Point& b) {
    return a.first <= b.first && a.second <= b.second;
}

inline bool strictly_dominates(const Point& a, const Point& b) {
    return a.first <= b.first && a.second <= b.second &&
           (a.first < b.first || a.second < b.second);
}

}  // namespace detail

// Внешний архив недоминируемых решений, найденных за всё время.
// Ограничение размера: при переполнении удаляется решение с наименьшей
// «crowding distance» в пространстве целей (крайние точки сохраняются).
class Archive {
public:
    explicit Archive(std::size_t limit) : limit_(limit) {
        if (limit == 0) {
            throw std::invalid_argument("Archive limit must be >= 1");
        }
    }

    void add(detail::Individual ind) {
        // Если новое решение доминируется или совпадает с уже имеющимся —
        // ничего не добавляем.
        for (const auto& a : items_) {
            if (detail::weakly_dominates(a.f, ind.f)) {
                return;
            }
        }

        // Удаляем решения, строго доминируемые новым.
        items_.erase(
            std::remove_if(items_.begin(), items_.end(),
                           [&](const detail::Individual& a) {
                               return detail::strictly_dominates(ind.f, a.f);
                           }),
            items_.end());

        items_.push_back(std::move(ind));

        if (items_.size() > limit_) {
            truncate();
        }
    }

    std::vector<Point> points() const {
        std::vector<Point> pts;
        pts.reserve(items_.size());
        for (const auto& ind : items_) {
            pts.push_back(ind.f);
        }
        std::sort(pts.begin(), pts.end(), [](const Point& a, const Point& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        return pts;
    }

    std::size_t size() const { return items_.size(); }

private:
    void truncate() {
        while (items_.size() > limit_) {
            const std::size_t m = items_.size();
            std::vector<double> crowding(m, 0.0);
            const double inf = std::numeric_limits<double>::infinity();

            auto accumulate = [&](bool use_first) {
                std::vector<std::size_t> order(m);
                std::iota(order.begin(), order.end(), std::size_t{0});
                std::sort(order.begin(), order.end(),
                          [&](std::size_t a, std::size_t b) {
                              const double va =
                                  use_first ? items_[a].f.first : items_[a].f.second;
                              const double vb =
                                  use_first ? items_[b].f.first : items_[b].f.second;
                              if (va != vb) return va < vb;
                              return a < b;
                          });

                crowding[order.front()] = inf;
                crowding[order.back()] = inf;

                const double vmin =
                    use_first ? items_[order.front()].f.first
                              : items_[order.front()].f.second;
                const double vmax =
                    use_first ? items_[order.back()].f.first
                              : items_[order.back()].f.second;
                const double range = vmax - vmin;
                if (range <= 0.0) return;

                for (std::size_t k = 1; k + 1 < m; ++k) {
                    const double prev =
                        use_first ? items_[order[k - 1]].f.first
                                  : items_[order[k - 1]].f.second;
                    const double next =
                        use_first ? items_[order[k + 1]].f.first
                                  : items_[order[k + 1]].f.second;
                    crowding[order[k]] += (next - prev) / range;
                }
            };

            accumulate(true);
            accumulate(false);

            // Удаляем решение с минимальной crowding distance.
            std::size_t victim = 0;
            for (std::size_t i = 1; i < m; ++i) {
                if (crowding[i] < crowding[victim]) {
                    victim = i;
                }
            }
            items_.erase(items_.begin() + static_cast<std::ptrdiff_t>(victim));
        }
    }

    std::vector<detail::Individual> items_;
    std::size_t limit_;
};

// Основной цикл MOEA/D.
inline Result run(const Problem& problem, const Options& opt,
                  unsigned long long seed) {
    using namespace detail;

    if (opt.N < 2 || opt.H != opt.N - 1) {
        throw std::invalid_argument("For 2 objectives N must satisfy N = H + 1 and N >= 2");
    }
    if (opt.H < 1) {
        throw std::invalid_argument("H must be >= 1");
    }
    if (opt.T < 2 || opt.T > opt.N) {
        throw std::invalid_argument("T must satisfy 2 <= T <= N");
    }
    if (opt.generations < 1) {
        throw std::invalid_argument("generations must be >= 1");
    }
    if (opt.n_vars != problem.dimension()) {
        throw std::invalid_argument("n_vars in Options must match problem dimension");
    }
    if (opt.pc < 0.0 || opt.pc > 1.0) {
        throw std::invalid_argument("pc must be in [0, 1]");
    }
    if (opt.eta_c <= 0.0 || opt.eta_m <= 0.0) {
        throw std::invalid_argument("eta_c and eta_m must be > 0");
    }

    const auto start = std::chrono::steady_clock::now();

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    const int N = opt.N;
    const int n = opt.n_vars;
    const double pm = (opt.pm > 0.0) ? opt.pm : 1.0 / static_cast<double>(n);
    if (pm > 1.0) {
        throw std::invalid_argument("pm must be in (0, 1]");
    }

    const Weights weights = generate_weights(N, opt.H);
    const Neighbors B = build_neighbors(weights, opt.T);

    // Начальная популяция: N случайных решений в [0, 1]^n.
    std::vector<Individual> pop(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        Vec x(static_cast<std::size_t>(n));
        for (int d = 0; d < n; ++d) {
            x[static_cast<std::size_t>(d)] = uniform(rng);
        }
        pop[static_cast<std::size_t>(i)] = Individual{x, problem.evaluate(x)};
    }

    // Идеальная точка z: лучшие найденные значения по каждой цели.
    Point z = pop[0].f;
    for (int i = 1; i < N; ++i) {
        z.first = std::min(z.first, pop[static_cast<std::size_t>(i)].f.first);
        z.second = std::min(z.second, pop[static_cast<std::size_t>(i)].f.second);
    }

    // Внешний архив инициализируем недоминируемыми решениями начальной
    // популяции.
    Archive archive(opt.archive_limit);
    for (int i = 0; i < N; ++i) {
        archive.add(pop[static_cast<std::size_t>(i)]);
    }

    // Основной цикл: generations поколений.
    for (int gen = 0; gen < opt.generations; ++gen) {
        for (int i = 0; i < N; ++i) {
            const auto& neigh = B[static_cast<std::size_t>(i)];

            // 1. Случайно выбираем двух разных родителей k, l из B(i).
            int k = static_cast<int>(rng() % neigh.size());
            int l = static_cast<int>(rng() % neigh.size());
            while (l == k) {
                l = static_cast<int>(rng() % neigh.size());
            }
            const int idx_k = neigh[static_cast<std::size_t>(k)];
            const int idx_l = neigh[static_cast<std::size_t>(l)];

            // 2. Скрещивание + мутация -> потомок y.
            Vec child = crossover_sbx(pop[static_cast<std::size_t>(idx_k)].x,
                                      pop[static_cast<std::size_t>(idx_l)].x,
                                      opt.pc, opt.eta_c, rng);
            mutate_polynomial(child, pm, opt.eta_m, rng);

            // 3. Вычисляем f(y).
            const Point fy = problem.evaluate(child);

            // 4. Обновляем идеальную точку z.
            z.first = std::min(z.first, fy.first);
            z.second = std::min(z.second, fy.second);

            // 5. Обновляем соседние подзадачи j in B(i).
            for (int j : neigh) {
                Individual& xj = pop[static_cast<std::size_t>(j)];
                const double gy = tchebycheff(fy, weights[static_cast<std::size_t>(j)], z);
                const double gx = tchebycheff(xj.f, weights[static_cast<std::size_t>(j)], z);
                if (gy <= gx) {
                    xj.x = child;
                    xj.f = fy;
                }
            }

            // 6. Обновляем внешний архив недоминируемых решений.
            archive.add(Individual{std::move(child), fy});
        }
    }

    const auto end = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(end - start).count();

    Result result;
    result.front = archive.points();
    result.seconds = seconds;
    return result;
}

}  // namespace moead
