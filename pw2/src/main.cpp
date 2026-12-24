#include "metrics.hpp"
#include "moead.hpp"
#include "problems.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// ============================================================
//  КОНФИГУРАЦИЯ ЗАПУСКА
//  Все параметры задаются здесь, в главном файле main.cpp.
//  Чтобы изменить параметры, отредактируйте значения и
//  перекомпилируйте программу.
// ============================================================
struct Config {
    // --- Параметры MOEA/D ---
    int N = 100;                     // число подзадач (N = H + 1)
    int H = 99;                      // параметр simplex-lattice (H = N - 1)
    int T = 20;                      // размер окрестности B(i)
    int generations = 100;           // число поколений
    int n_vars = 30;                 // размерность вектора решения
    double pc = 0.9;                 // вероятность скрещивания SBX
    double eta_c = 15.0;             // параметр распределения SBX
    double pm = 0.0;                 // вероятность мутации; 0 => 1/n_vars
    double eta_m = 20.0;             // параметр полиномиальной мутации
    unsigned long long seed = 42;    // seed генератора случайных чисел
    std::size_t archive_limit = 200; // максимальный размер внешнего архива

    // --- Параметры метрик ---
    int true_front_points = 500;     // число точек истинного фронта для IGD
    double ref_f1 = 1.1;             // опорная точка для HV (координата 1)
    double ref_f2 = 1.1;             // опорная точка для HV (координата 2)

    // --- Какие задачи запускать ---
    bool run_zdt1 = true;
    bool run_zdt2 = true;
    bool run_zdt3 = true;
    bool run_self_test = false;      // проверка метрик на идеальном фронте

    // --- Вывод ---
    std::string out_dir = "results"; // папка для CSV/JSON результатов
};

namespace {

struct TaskResult {
    std::string task;
    std::vector<moead::Point> front;
    double igd = 0.0;
    double hv = 0.0;
    double spacing = 0.0;
    double seconds = 0.0;
};

void validate_config(const Config& cfg) {
    if (cfg.N < 2) throw std::invalid_argument("Config.N must be >= 2");
    if (cfg.H != cfg.N - 1) {
        throw std::invalid_argument("Config.H must equal Config.N - 1 (for 2 objectives)");
    }
    if (cfg.T < 2 || cfg.T > cfg.N) {
        throw std::invalid_argument("Config.T must satisfy 2 <= T <= N");
    }
    if (cfg.generations < 1) throw std::invalid_argument("Config.generations must be >= 1");
    if (cfg.n_vars < 2) throw std::invalid_argument("Config.n_vars must be >= 2");
    if (cfg.pc < 0.0 || cfg.pc > 1.0) {
        throw std::invalid_argument("Config.pc must be in [0, 1]");
    }
    if (cfg.pm < 0.0 || cfg.pm > 1.0) {
        throw std::invalid_argument("Config.pm must be in [0, 1] (0 means 1/n_vars)");
    }
    if (cfg.eta_c <= 0.0 || cfg.eta_m <= 0.0) {
        throw std::invalid_argument("Config.eta_c and Config.eta_m must be > 0");
    }
    if (cfg.archive_limit < 1) {
        throw std::invalid_argument("Config.archive_limit must be >= 1");
    }
    if (cfg.true_front_points < 2) {
        throw std::invalid_argument("Config.true_front_points must be >= 2");
    }
    if (cfg.out_dir.empty()) {
        throw std::invalid_argument("Config.out_dir must not be empty");
    }
}

moead::Options make_options(const Config& cfg) {
    moead::Options opt;
    opt.N = cfg.N;
    opt.H = cfg.H;
    opt.T = cfg.T;
    opt.generations = cfg.generations;
    opt.n_vars = cfg.n_vars;
    opt.pc = cfg.pc;
    opt.eta_c = cfg.eta_c;
    opt.pm = cfg.pm;
    opt.eta_m = cfg.eta_m;
    opt.archive_limit = cfg.archive_limit;
    return opt;
}

void write_front_csv(const std::filesystem::path& path,
                     const std::vector<moead::Point>& front) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open for writing: " + path.string());

    out << "f1,f2\n";
    out << std::setprecision(15);
    for (const auto& p : front) {
        out << p.first << "," << p.second << "\n";
    }
}

void write_metrics_csv(const std::filesystem::path& path,
                       const TaskResult& res) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open for writing: " + path.string());

    out << "metric,value\n";
    out << std::setprecision(15);
    out << "IGD," << res.igd << "\n";
    out << "HV," << res.hv << "\n";
    out << "Spacing," << res.spacing << "\n";
    out << "TimeSec," << res.seconds << "\n";
    out << "ArchiveSize," << res.front.size() << "\n";
}

void write_params_json(const std::filesystem::path& path,
                       const Config& cfg,
                       const TaskResult& res) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open for writing: " + path.string());

    const double effective_pm =
        (cfg.pm > 0.0) ? cfg.pm : 1.0 / static_cast<double>(cfg.n_vars);

    out << std::setprecision(15);
    out << "{\n";
    out << "  \"task\": \"" << res.task << "\",\n";
    out << "  \"N\": " << cfg.N << ",\n";
    out << "  \"H\": " << cfg.H << ",\n";
    out << "  \"T\": " << cfg.T << ",\n";
    out << "  \"generations\": " << cfg.generations << ",\n";
    out << "  \"n_vars\": " << cfg.n_vars << ",\n";
    out << "  \"pc\": " << cfg.pc << ",\n";
    out << "  \"eta_c\": " << cfg.eta_c << ",\n";
    out << "  \"pm\": " << effective_pm << ",\n";
    out << "  \"eta_m\": " << cfg.eta_m << ",\n";
    out << "  \"seed\": " << cfg.seed << ",\n";
    out << "  \"archive_limit\": " << cfg.archive_limit << ",\n";
    out << "  \"true_front_points\": " << cfg.true_front_points << ",\n";
    out << "  \"reference_point\": [" << cfg.ref_f1 << ", " << cfg.ref_f2 << "],\n";
    out << "  \"archive_size\": " << res.front.size() << ",\n";
    out << "  \"time_sec\": " << res.seconds << "\n";
    out << "}\n";
}

TaskResult run_task(const Config& cfg, const std::string& task_name) {
    const moead::Problem problem = moead::Problem::from_name(task_name, cfg.n_vars);
    const moead::Options opt = make_options(cfg);

    const moead::Result alg = moead::run(problem, opt, cfg.seed);

    const std::vector<moead::Point> true_front =
        problem.true_front(cfg.true_front_points);
    const moead::Point reference{cfg.ref_f1, cfg.ref_f2};

    TaskResult res;
    res.task = task_name;
    res.front = alg.front;
    res.igd = moead::metrics::igd(true_front, res.front);
    res.hv = moead::metrics::hypervolume(res.front, reference);
    res.spacing = moead::metrics::spacing(res.front);
    res.seconds = alg.seconds;
    return res;
}

bool run_self_tests(const Config& cfg) {
    bool ok = moead::metrics::self_test();

    // Дополнительно проверяем метрики на аналитических истинных фронтах
    // ZDT1-ZDT3: IGD(идеал, идеал) = 0, Spacing должен быть мал.
    const std::vector<std::string> names{"zdt1", "zdt2", "zdt3"};
    for (const std::string& name : names) {
        const moead::Problem problem = moead::Problem::from_name(name, cfg.n_vars);
        const std::vector<moead::Point> ideal = problem.true_front(cfg.true_front_points);
        const moead::Point reference{cfg.ref_f1, cfg.ref_f2};

        const double igd_val = moead::metrics::igd(ideal, ideal);
        const double hv_val = moead::metrics::hypervolume(ideal, reference);
        const double sp_val = moead::metrics::spacing(ideal);

        std::cout << "[self-test] " << name << " ideal front:"
                  << " IGD=" << igd_val
                  << " HV=" << hv_val
                  << " Spacing=" << sp_val << "\n";

        if (igd_val > 1e-9) ok = false;
    }

    return ok;
}

}  // namespace

int main() {
    try {
        Config cfg;  // <-- все параметры задаются здесь (см. struct Config выше)

        validate_config(cfg);

        if (cfg.run_self_test) {
            const bool ok = run_self_tests(cfg);
            if (!ok) {
                std::cerr << "Self-test FAILED\n";
                return 1;
            }
        }

        std::filesystem::create_directories(cfg.out_dir);

        struct TaskSwitch {
            bool enabled;
            const char* name;
        };
        const TaskSwitch tasks[] = {
            {cfg.run_zdt1, "zdt1"},
            {cfg.run_zdt2, "zdt2"},
            {cfg.run_zdt3, "zdt3"},
        };

        std::vector<TaskResult> results;

        for (const auto& task : tasks) {
            if (!task.enabled) continue;

            const TaskResult res = run_task(cfg, task.name);

            const std::filesystem::path front_path =
                std::filesystem::path(cfg.out_dir) / (res.task + "_front.csv");
            const std::filesystem::path metrics_path =
                std::filesystem::path(cfg.out_dir) / (res.task + "_metrics.csv");
            const std::filesystem::path params_path =
                std::filesystem::path(cfg.out_dir) / (res.task + "_params.json");

            write_front_csv(front_path, res.front);
            write_metrics_csv(metrics_path, res);
            write_params_json(params_path, cfg, res);

            std::cout << "Task: " << res.task
                      << " | IGD: " << std::setprecision(6) << res.igd
                      << " | HV: " << res.hv
                      << " | Spacing: " << res.spacing
                      << " | Archive: " << res.front.size()
                      << " | Time: " << res.seconds << " s\n";

            results.push_back(res);
        }

        if (results.empty()) {
            std::cout << "No tasks enabled in Config. Nothing to do.\n";
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
