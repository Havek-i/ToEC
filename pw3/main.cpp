// ============================================================================
// MOEA/D-DE для тестовых задач 1, 3 и 4
// ----------------------------------------------------------------------------
// Все настройки эксперимента собраны в одном месте — функции makeSettings()
// ниже. Программа сама выполняет серию запусков и сохраняет результаты в CSV:
//   results/igd_runs.csv     — IGD каждого запуска;
//   results/fronts.csv       — точки внешней популяции EP (недоминируемые
//                              решения, найденные за весь поиск);
//   results/true_fronts.csv  — истинные фронты Парето.
//
// Схема алгоритма соответствует разделу 5.7 книги: PBI-разложение
// (Penalty-based Boundary Intersection, формула 5.13), окрестность B(i) из
// T ближайших весов, обновление z*, замена решений в B(i) и внешняя популяция
// EP, которая возвращается как результат. Поверх базовой схемы используются
// стандартные механизмы MOEA/D-DE: с вероятностью delta родители берутся из
// всей популяции (иначе из B(i)), а число замен в B(i) ограничено nr. При
// delta = 1 и nr = N получается буквальная схема из книги.
//
// Анализ и графики строятся в research.ipynb. Подробности — в README.md.
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace std;

// Число пи (в C++17 нет стандартной константы PI).
const double PI = 3.141592653589793238462643383279502884;

// ============================================================================
// 1. НАСТРОЙКИ ЭКСПЕРИМЕНТА (менять здесь)
// ============================================================================

struct Settings {
    int dimension;                  // размерность задач n
    int populationSize;             // число индивидов N = число подзадач
    int generations;                // число поколений G
    double scaleFactor;             // F в мутации DE
    double crossoverRate;           // Cr в биномиальном скрещивании
    double pbiTheta;                // theta: штраф за отклонение от луча lambda в PBI
    double neighborhoodProbability; // delta: вероятность взять родителей из соседей
    int maxReplacements;            // nr: максимум замен в окрестности

    vector<int> tasks;              // номера тестовых задач
    vector<int> neighborsList;      // значения числа соседей T
    int runs;                       // число независимых запусков для каждого T
    int seedStart;                  // первый seed; дальше seedStart, seedStart+1, ...

    int trueFrontPoints;            // число точек истинного фронта для IGD
    string resultsDir;              // папка для CSV (относительно рабочей папки)
};

// Здесь задаются все параметры. Меняйте значения и пересобирайте программу.
Settings makeSettings() {
    Settings s;

    // Вычислительный ресурс: 100 индивидов и 100 поколений.
    s.dimension = 10;
    s.populationSize = 100;
    s.generations = 100;

    // Параметры дифференциальной эволюции (DE/rand/1/bin).
    s.scaleFactor = 0.5;
    s.crossoverRate = 0.9;

    // Параметр PBI: чем больше theta, тем сильнее штрафуется отклонение
    // решения от луча, заданного весовым вектором lambda.
    s.pbiTheta = 5.0;

    // Механизмы MOEA/D-DE поверх базовой схемы из книги:
    // delta = 0.8 — родители из B(i) с вероятностью 0.8;
    // nr = 2 — не более двух замен в окрестности за подзадачу.
    // Для буквальной схемы книги: delta = 1.0 и nr = populationSize.
    s.neighborhoodProbability = 0.8;
    s.maxReplacements = 2;

    // Какие задачи и какие числа соседей проверяем.
    s.tasks = {1, 3, 4};
    s.neighborsList = {5, 10, 20, 50, 100};

    // 50 независимых запусков с seed = 1, 2, ..., 50.
    s.runs = 50;
    s.seedStart = 1;

    // 1000 точек истинного фронта, как требует методичка.
    s.trueFrontPoints = 1000;

    // Если запускаете exe из корня репозитория, укажите "pw3/results".
    s.resultsDir = "results";

    return s;
}

// Единый набор настроек, доступный всем функциям.
const Settings SETTINGS = makeSettings();

// ============================================================================
// 2. ТЕСТОВЫЕ ЗАДАЧИ
// ============================================================================

// Вектор значений двух целевых функций.
struct Objectives {
    double f1;
    double f2;
};

// Одна тестовая задача.
struct Problem {
    int id;                    // номер задачи: 1, 3 или 4
    int dimension;             // число переменных n
    string title;              // название для вывода
    vector<double> lowerBound; // нижние границы координат
    vector<double> upperBound; // верхние границы координат
    vector<int> J1;            // индексы J1 в 0-базе C++
    vector<int> J2;            // индексы J2 в 0-базе C++

    Problem(int taskId, int dim) : id(taskId), dimension(dim) {
        if (id != 1 && id != 3 && id != 4) {
            throw invalid_argument("Поддерживаются только задачи 1, 3 и 4.");
        }
        if (dimension < 3) {
            throw invalid_argument("Размерность должна быть не меньше 3.");
        }

        // В PDF индексы начинаются с 1:
        // J1 = {j | j чётное, 2 <= j <= n},
        // J2 = {j | j нечётное, 3 <= j <= n}.
        // В C++ индекс на единицу меньше, поэтому храним j - 1.
        for (int j = 2; j <= dimension; ++j) {
            if (j % 2 == 0) {
                J1.push_back(j - 1);
            } else {
                J2.push_back(j - 1);
            }
        }

        // Границы: x1 в [0,1], остальные координаты в [-1,1],
        // а в задаче 4 — в [-2,2].
        lowerBound.assign(dimension, -1.0);
        upperBound.assign(dimension, 1.0);
        lowerBound[0] = 0.0;
        upperBound[0] = 1.0;

        if (id == 4) {
            for (int k = 1; k < dimension; ++k) {
                lowerBound[k] = -2.0;
                upperBound[k] = 2.0;
            }
            title = "Задача 4";
        } else if (id == 1) {
            title = "Задача 1";
        } else {
            title = "Задача 3";
        }
    }

    // Вычисление двух целевых функций в точке x.
    Objectives evaluate(const vector<double>& x) const {
        const double x1 = x[0];
        const double n = static_cast<double>(dimension);
        Objectives f{0.0, 0.0};

        if (id == 1) {
            // Формулы (5.16)-(5.17).
            double sum1 = 0.0;
            double sum2 = 0.0;

            for (int k = 1; k < dimension; ++k) {
                const int j = k + 1; // математический номер переменной
                const double diff =
                    x[k] - sin(6.0 * PI * x1 + static_cast<double>(j) * PI / n);

                if (j % 2 == 0) {
                    sum1 += diff * diff;
                } else {
                    sum2 += diff * diff;
                }
            }

            f.f1 = x1 + (2.0 / static_cast<double>(J1.size())) * sum1;
            f.f2 = 1.0 - sqrt(x1) +
                   (2.0 / static_cast<double>(J2.size())) * sum2;
        } else if (id == 3) {
            // Формулы (5.25)-(5.27):
            // y_j = x_j - x1^(0.5 * (1 + 3*(j-2)/(n-2))), j = 2..n.
            vector<double> y(dimension, 0.0);
            for (int k = 1; k < dimension; ++k) {
                const int j = k + 1;
                const double exponent =
                    0.5 * (1.0 + 3.0 * static_cast<double>(j - 2) /
                                     static_cast<double>(dimension - 2));
                y[k] = x[k] - pow(x1, exponent);
            }

            // Вспомогательная функция для одной группы J1 или J2:
            // 2/|J| * (4*sum(y_j^2) - 2*prod(cos(20*y_j*pi/sqrt(j))) + 2).
            auto groupValue = [&](const vector<int>& group) {
                double sumSquares = 0.0;
                double productCos = 1.0;

                for (int index : group) {
                    const int j = index + 1;
                    sumSquares += y[index] * y[index];
                    productCos *= cos(20.0 * y[index] * PI /
                                      sqrt(static_cast<double>(j)));
                }

                return (2.0 / static_cast<double>(group.size())) *
                       (4.0 * sumSquares - 2.0 * productCos + 2.0);
            };

            f.f1 = x1 + groupValue(J1);
            f.f2 = 1.0 - sqrt(x1) + groupValue(J2);
        } else {
            // Задача 4, формулы (5.30)-(5.33).
            double sum1 = 0.0;
            double sum2 = 0.0;

            for (int k = 1; k < dimension; ++k) {
                const int j = k + 1;
                const double y =
                    x[k] - sin(6.0 * PI * x1 + static_cast<double>(j) * PI / n);
                const double absY = fabs(y);
                const double h = absY / (1.0 + exp(2.0 * absY));

                if (j % 2 == 0) {
                    sum1 += h;
                } else {
                    sum2 += h;
                }
            }

            f.f1 = x1 + (2.0 / static_cast<double>(J1.size())) * sum1;
            f.f2 = 1.0 - x1 * x1 +
                   (2.0 / static_cast<double>(J2.size())) * sum2;
        }

        return f;
    }

    // Истинный фронт Парето из count точек (зависит только от f1 = t).
    vector<Objectives> trueFront(int count) const {
        if (count < 2) {
            throw invalid_argument("Для фронта нужно хотя бы две точки.");
        }

        vector<Objectives> front;
        front.reserve(count);

        for (int k = 0; k < count; ++k) {
            const double t =
                static_cast<double>(k) / static_cast<double>(count - 1);

            if (id == 4) {
                front.push_back({t, 1.0 - t * t});   // формула (5.34)
            } else {
                front.push_back({t, 1.0 - sqrt(t)}); // формулы (5.18), (5.28)
            }
        }

        return front;
    }
};

// ============================================================================
// 3. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ MOEA/D
// ============================================================================

struct Individual {
    vector<double> x; // координаты решения
    Objectives f;     // значения двух целей
};

struct Weight {
    double w1;
    double w2;
};

struct RunResult {
    double igd;
    int nondominatedCount;
    vector<Objectives> front;
};

// Равномерное случайное число из [0, 1).
double random01(mt19937_64& rng) {
    uniform_real_distribution<double> distribution(0.0, 1.0);
    return distribution(rng);
}

// Случайное целое из [low, high] включительно.
int randomInt(mt19937_64& rng, int low, int high) {
    uniform_int_distribution<int> distribution(low, high);
    return distribution(rng);
}

// N равномерных весов на отрезке w1 + w2 = 1 (крайние точки входят).
vector<Weight> buildWeights(int populationSize) {
    if (populationSize < 2) {
        throw invalid_argument("Размер популяции должен быть не меньше 2.");
    }

    vector<Weight> weights(populationSize);
    for (int i = 0; i < populationSize; ++i) {
        const double first =
            static_cast<double>(i) / static_cast<double>(populationSize - 1);
        weights[i] = {first, 1.0 - first};
    }
    return weights;
}

// Евклидово расстояние между двумя весами.
double weightDistance(const Weight& a, const Weight& b) {
    const double d1 = a.w1 - b.w1;
    const double d2 = a.w2 - b.w2;
    return sqrt(d1 * d1 + d2 * d2);
}

// Для каждого веса i строим список T ближайших весов (сам i входит в список).
vector<vector<int>> buildNeighborhoods(const vector<Weight>& weights,
                                       int neighbors) {
    const int populationSize = static_cast<int>(weights.size());

    vector<vector<int>> neighborhoods(populationSize);
    for (int i = 0; i < populationSize; ++i) {
        vector<int> order(populationSize);
        iota(order.begin(), order.end(), 0);

        // При равном расстоянии порядок фиксируем по номеру веса.
        sort(order.begin(), order.end(), [&](int a, int b) {
            const double da = weightDistance(weights[i], weights[a]);
            const double db = weightDistance(weights[i], weights[b]);
            if (fabs(da - db) > 1e-15) {
                return da < db;
            }
            return a < b;
        });

        neighborhoods[i].assign(order.begin(), order.begin() + neighbors);
    }

    return neighborhoods;
}

// Скаляризация PBI (Penalty-based Boundary Intersection, формула 5.13 книги):
//
//   u  = f(x) - z*,
//   d1 = |u . lambda| / ||lambda||,
//   y  = z* + (d1 / ||lambda||) * lambda,   // проекция f(x) на луч lambda
//   d2 = ||f(x) - y||,
//   g(x | lambda, z*) = d1 + theta * d2.
//
// d1 — расстояние от идеальной точки z* до проекции на луч, направленный
// вдоль lambda; d2 — расстояние от f(x) до этого луча. Чем меньше g, тем
// ближе решение к границе Парето в направлении lambda.
double pbi(const Objectives& f, const Weight& weight,
           const Objectives& idealPoint, double theta) {
    const double dx = f.f1 - idealPoint.f1;
    const double dy = f.f2 - idealPoint.f2;

    const double weightNorm =
        sqrt(weight.w1 * weight.w1 + weight.w2 * weight.w2);

    const double d1 = fabs(dx * weight.w1 + dy * weight.w2) / weightNorm;

    // Координаты проекции f(x) на луч z* + t * lambda.
    const double projection1 =
        idealPoint.f1 + (d1 / weightNorm) * weight.w1;
    const double projection2 =
        idealPoint.f2 + (d1 / weightNorm) * weight.w2;

    const double error1 = f.f1 - projection1;
    const double error2 = f.f2 - projection2;
    const double d2 = sqrt(error1 * error1 + error2 * error2);

    return d1 + theta * d2;
}

// Доминирует ли решение a решение b (для минимизации)?
bool dominates(const Objectives& a, const Objectives& b) {
    const bool notWorse = (a.f1 <= b.f1) && (a.f2 <= b.f2);
    const bool strictlyBetter = (a.f1 < b.f1) || (a.f2 < b.f2);
    return notWorse && strictlyBetter;
}

// Обновление внешней популяции EP (шаг 2.5 книги).
// 1. Если какой-либо вектор из EP доминирует новый вектор, ничего не делаем.
// 2. Иначе удаляем из EP все векторы, доминируемые новым вектором.
// 3. Добавляем новый вектор в EP.
// Дубликаты по целям (с точностью 1e-12) не добавляем, чтобы в EP не хранить
// одну и ту же точку многократно.
void updateExternalPopulation(vector<Objectives>& externalPopulation,
                              const Objectives& candidate) {
    for (const Objectives& existing : externalPopulation) {
        if (dominates(existing, candidate)) {
            return;
        }
    }

    for (const Objectives& existing : externalPopulation) {
        const double maxDifference =
            max(fabs(existing.f1 - candidate.f1),
                fabs(existing.f2 - candidate.f2));
        if (maxDifference < 1e-12) {
            return;
        }
    }

    externalPopulation.erase(
        remove_if(externalPopulation.begin(), externalPopulation.end(),
                  [&](const Objectives& point) {
                      return dominates(candidate, point);
                  }),
        externalPopulation.end());

    externalPopulation.push_back(candidate);
}

// Метрика IGD (формула 5.15):
// для каждой точки истинного фронта ищем ближайшую точку приближения,
// складываем расстояния и делим на число точек истинного фронта.
double calculateIGD(const vector<Objectives>& trueFront,
                    const vector<Objectives>& approximation) {
    if (approximation.empty()) {
        return numeric_limits<double>::infinity();
    }

    double totalDistance = 0.0;

    for (const Objectives& truePoint : trueFront) {
        double bestSquaredDistance = numeric_limits<double>::infinity();

        for (const Objectives& foundPoint : approximation) {
            const double dx = truePoint.f1 - foundPoint.f1;
            const double dy = truePoint.f2 - foundPoint.f2;
            const double squaredDistance = dx * dx + dy * dy;
            if (squaredDistance < bestSquaredDistance) {
                bestSquaredDistance = squaredDistance;
            }
        }

        totalDistance += sqrt(bestSquaredDistance);
    }

    return totalDistance / static_cast<double>(trueFront.size());
}

// ============================================================================
// 4. ОСНОВНОЙ АЛГОРИТМ MOEA/D-DE ПО СХЕМЕ ИЗ КНИГИ (РАЗДЕЛ 5.7)
// ============================================================================

// Один запуск MOEA/D-DE для задачи problem с числом соседей neighbors
// и заданным seed.
RunResult runMOEAD(const Problem& problem, int neighbors, int seed) {
    const int populationSize = SETTINGS.populationSize;
    const int dimension = problem.dimension;

    mt19937_64 rng(static_cast<uint64_t>(seed));

    // Шаг 1.2: веса подзадач и окрестности B(i) из T ближайших весов.
    const vector<Weight> weights = buildWeights(populationSize);
    const vector<vector<int>> neighborhoods =
        buildNeighborhoods(weights, neighbors);

    // Шаг 1.1: внешняя популяция EP пока пуста.
    vector<Objectives> externalPopulation;

    vector<Individual> population(populationSize);
    Objectives idealPoint{numeric_limits<double>::infinity(),
                          numeric_limits<double>::infinity()};

    // --- Инициализация (шаги 1.3 и 1.4) --------------------------------------
    for (int i = 0; i < populationSize; ++i) {
        population[i].x.resize(dimension);
        for (int d = 0; d < dimension; ++d) {
            population[i].x[d] =
                problem.lowerBound[d] +
                random01(rng) *
                    (problem.upperBound[d] - problem.lowerBound[d]);
        }

        population[i].f = problem.evaluate(population[i].x);

        // Точка идеала z* — минимум по каждой цели среди всех решений.
        idealPoint.f1 = min(idealPoint.f1, population[i].f.f1);
        idealPoint.f2 = min(idealPoint.f2, population[i].f.f2);
    }

    // --- Цикл по поколениям --------------------------------------------------
    for (int generation = 0; generation < SETTINGS.generations; ++generation) {
        // Подзадачи обрабатываются по очереди; популяция обновляется сразу
        // (in-place), как в книге.
        for (int i = 0; i < populationSize; ++i) {
            // Шаг 2.1. В базовой схеме книги родители всегда выбираются из
            // B(i). В MOEA/D-DE с вероятностью delta родители берутся из B(i),
            // иначе — из всей популяции (это расширение для поддержания
            // разнообразия; при delta = 1 остаётся только B(i)).
            const bool useNeighborhood =
                random01(rng) < SETTINGS.neighborhoodProbability;

            vector<int> candidates;
            if (useNeighborhood) {
                for (int index : neighborhoods[i]) {
                    if (index != i) {
                        candidates.push_back(index);
                    }
                }
            } else {
                candidates.reserve(populationSize - 1);
                for (int index = 0; index < populationSize; ++index) {
                    if (index != i) {
                        candidates.push_back(index);
                    }
                }
            }

            // Три различных родителя r1, r2, r3, не совпадающих с i.
            // Оператор DE/rand/1 требует трёх родителей (в книге оператор
            // воспроизведения описан обобщённо, через два индекса k, l и
            // «генетические операторы»). Частичная тасовка Фишера–Йетса
            // ставит нужные индексы в первые три позиции candidates.
            int parentIndex[3] = {0, 0, 0};
            for (int t = 0; t < 3; ++t) {
                const int position =
                    randomInt(rng, t, static_cast<int>(candidates.size()) - 1);
                swap(candidates[t], candidates[position]);
                parentIndex[t] = candidates[t];
            }

            const Individual& r1 = population[parentIndex[0]];
            const Individual& r2 = population[parentIndex[1]];
            const Individual& r3 = population[parentIndex[2]];

            // Мутация DE/rand/1: v = x_r1 + F * (x_r2 - x_r3).
            vector<double> mutant(dimension, 0.0);
            for (int d = 0; d < dimension; ++d) {
                mutant[d] =
                    r1.x[d] + SETTINGS.scaleFactor * (r2.x[d] - r3.x[d]);
            }

            // Биномиальное скрещивание с целевой особью x_i.
            // Один индекс jrand обязательно берётся от донора.
            const int jrand = randomInt(rng, 0, dimension - 1);
            vector<double> trialX(dimension, 0.0);

            for (int d = 0; d < dimension; ++d) {
                if (d == jrand || random01(rng) <= SETTINGS.crossoverRate) {
                    // Координату донора ограничиваем границами задачи.
                    trialX[d] = clamp(mutant[d],
                                      problem.lowerBound[d],
                                      problem.upperBound[d]);
                } else {
                    trialX[d] = population[i].x[d];
                }
            }

            const Objectives trialF = problem.evaluate(trialX);

            // Шаг 2.2 (улучшение эвристикой) в базовом MOEA/D отсутствует,
            // поэтому y' = y и f(y') = trialF.

            // Шаг 2.3. Обновляем точку идеала z*.
            idealPoint.f1 = min(idealPoint.f1, trialF.f1);
            idealPoint.f2 = min(idealPoint.f2, trialF.f2);

            // Шаг 2.4. Замена решений в окрестности B(i): если потомок не хуже
            // текущего решения подзадачи k по скаляризации PBI, заменяем
            // x[k]. В базовом MOEA/D из книги обновляются все подходящие
            // соседи; в MOEA/D-DE число замен ограничено nr (при nr = N
            // ограничение фактически отсутствует).
            vector<int> replacementOrder = neighborhoods[i];
            shuffle(replacementOrder.begin(), replacementOrder.end(), rng);

            int replaced = 0;
            for (int k : replacementOrder) {
                if (replaced >= SETTINGS.maxReplacements) {
                    break;
                }

                const double trialValue =
                    pbi(trialF, weights[k], idealPoint, SETTINGS.pbiTheta);
                const double currentValue =
                    pbi(population[k].f, weights[k], idealPoint,
                        SETTINGS.pbiTheta);

                if (trialValue <= currentValue) {
                    population[k].x = trialX;
                    population[k].f = trialF;
                    ++replaced;
                }
            }

            // Шаг 2.5. Обновляем внешнюю популяцию EP.
            updateExternalPopulation(externalPopulation, trialF);
        }
    }

    // Шаг 3. Возвращаем внешнюю популяцию EP и считаем по ней IGD.
    const vector<Objectives> trueFront =
        problem.trueFront(SETTINGS.trueFrontPoints);

    RunResult result;
    result.front = externalPopulation;
    result.nondominatedCount = static_cast<int>(result.front.size());
    result.igd = calculateIGD(trueFront, result.front);
    return result;
}

// ============================================================================
// 5. ПРОВЕРКА НАСТРОЕК И ЗАПИСЬ РЕЗУЛЬТАТОВ
// ============================================================================

void validateSettings() {
    if (SETTINGS.dimension < 3) {
        throw invalid_argument("dimension должна быть не меньше 3.");
    }
    if (SETTINGS.populationSize < 4) {
        throw invalid_argument("populationSize должен быть не меньше 4.");
    }
    if (SETTINGS.generations < 1) {
        throw invalid_argument("generations должно быть положительным.");
    }
    if (SETTINGS.maxReplacements < 1 ||
        SETTINGS.maxReplacements > SETTINGS.populationSize) {
        throw invalid_argument("maxReplacements должен быть от 1 до populationSize.");
    }
    if (SETTINGS.scaleFactor < 0.0) {
        throw invalid_argument("scaleFactor (F) не может быть отрицательным.");
    }
    if (SETTINGS.pbiTheta <= 0.0) {
        throw invalid_argument("pbiTheta (theta) должен быть положительным.");
    }
    if (SETTINGS.crossoverRate < 0.0 || SETTINGS.crossoverRate > 1.0) {
        throw invalid_argument("crossoverRate (Cr) должен быть в [0, 1].");
    }
    if (SETTINGS.neighborhoodProbability < 0.0 ||
        SETTINGS.neighborhoodProbability > 1.0) {
        throw invalid_argument("neighborhoodProbability (delta) должна быть в [0, 1].");
    }
    if (SETTINGS.tasks.empty()) {
        throw invalid_argument("Список tasks пуст.");
    }
    if (SETTINGS.neighborsList.empty()) {
        throw invalid_argument("Список neighborsList пуст.");
    }
    for (int neighbors : SETTINGS.neighborsList) {
        if (neighbors < 4 || neighbors > SETTINGS.populationSize) {
            throw invalid_argument("Число соседей T должно быть от 4 до populationSize.");
        }
    }
    if (SETTINGS.runs < 1 || SETTINGS.seedStart < 0) {
        throw invalid_argument("runs должно быть положительным, seedStart — неотрицательным.");
    }
    if (SETTINGS.trueFrontPoints < 2) {
        throw invalid_argument("trueFrontPoints должно быть не меньше 2.");
    }
}

void ensureFileOpen(const ofstream& file, const string& path) {
    if (!file) {
        throw runtime_error("Не удалось открыть файл для записи: " + path);
    }
}

int main() {
#ifdef _WIN32
    // Чтобы русский текст в консоли Windows отображался корректно.
    SetConsoleOutputCP(CP_UTF8);
#endif

    try {
        validateSettings();

        namespace fs = std::filesystem;
        fs::create_directories(SETTINGS.resultsDir);

        const string igdPath = SETTINGS.resultsDir + "/igd_runs.csv";
        const string frontsPath = SETTINGS.resultsDir + "/fronts.csv";
        const string trueFrontsPath = SETTINGS.resultsDir + "/true_fronts.csv";

        ofstream igdFile(igdPath);
        ofstream frontsFile(frontsPath);
        ofstream trueFrontsFile(trueFrontsPath);
        ensureFileOpen(igdFile, igdPath);
        ensureFileOpen(frontsFile, frontsPath);
        ensureFileOpen(trueFrontsFile, trueFrontsPath);

        igdFile << "task,neighbors,seed,igd,nondominated_points\n";
        frontsFile << "task,neighbors,seed,f1,f2\n";
        trueFrontsFile << "task,f1,f2\n";

        // Чтобы в CSV не терялась точность и значения double читались обратно
        // без изменений, печатаем 17 значащих цифр.
        igdFile << setprecision(17);
        frontsFile << setprecision(17);
        trueFrontsFile << setprecision(17);

        const int totalRuns = static_cast<int>(SETTINGS.tasks.size()) *
                              static_cast<int>(SETTINGS.neighborsList.size()) *
                              SETTINGS.runs;
        int completedRuns = 0;
        const auto startTime = chrono::steady_clock::now();

        cout << "MOEA/D-DE: запуск серии экспериментов\n";
        cout << "Задач: " << SETTINGS.tasks.size()
             << ", значений T: " << SETTINGS.neighborsList.size()
             << ", запусков на конфигурацию: " << SETTINGS.runs
             << ", всего запусков: " << totalRuns << "\n\n";

        for (int taskId : SETTINGS.tasks) {
            const Problem problem(taskId, SETTINGS.dimension);

            // Истинный фронт задачи сохраняем один раз.
            const vector<Objectives> trueFront =
                problem.trueFront(SETTINGS.trueFrontPoints);
            for (const Objectives& point : trueFront) {
                trueFrontsFile << taskId << "," << point.f1 << ","
                               << point.f2 << "\n";
            }

            for (int neighbors : SETTINGS.neighborsList) {
                for (int run = 0; run < SETTINGS.runs; ++run) {
                    const int seed = SETTINGS.seedStart + run;
                    const RunResult result =
                        runMOEAD(problem, neighbors, seed);

                    // Строка с IGD запуска.
                    igdFile << taskId << "," << neighbors << "," << seed
                            << "," << result.igd << ","
                            << result.nondominatedCount << "\n";

                    // Все точки внешней популяции EP (недоминируемые
                    // решения, найденные за весь поиск).
                    for (const Objectives& point : result.front) {
                        frontsFile << taskId << "," << neighbors << ","
                                   << seed << "," << point.f1 << ","
                                   << point.f2 << "\n";
                    }

                    ++completedRuns;
                    if (completedRuns % 25 == 0 || completedRuns == totalRuns) {
                        const double elapsed =
                            chrono::duration<double>(
                                chrono::steady_clock::now() - startTime)
                                .count();
                        cout << "[" << completedRuns << "/" << totalRuns
                             << "] прошло " << fixed << setprecision(1)
                             << elapsed << " с\n";
                    }
                }
            }
        }

        cout << "\nГотово. Файлы:\n  " << igdPath << "\n  " << frontsPath
             << "\n  " << trueFrontsPath << "\n";
        cout << "Теперь откройте research.ipynb и выполните все ячейки.\n";

        return 0;
    } catch (const exception& error) {
        cerr << "Ошибка: " << error.what() << "\n";
        return 1;
    }
}
