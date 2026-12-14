#include <Highs.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <future>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using Vec = std::vector<double>;
using Row = std::map<int, double>;
using Range = std::pair<double, double>;
constexpr double bp = 1e4;
void require(bool ok, const char* message) {
    if (!ok)
        throw std::invalid_argument(message);
}
void add(Row& dst, const Row& src, double scale = 1) {
    for (auto [i, x] : src)
        dst[i] += scale * x;
}

struct Program {
    HighsLp lp;
    Program() {
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_ = {0};
    }
    int variable(double cost = 0) {
        lp.col_lower_.push_back(0);
        lp.col_upper_.push_back(kHighsInf);
        lp.col_cost_.push_back(cost);
        return lp.num_col_++;
    }
    void range(const Row& r, double lo, double hi) {
        for (auto [j, x] : r)
            if (x != 0) {
                lp.a_matrix_.index_.push_back(j);
                lp.a_matrix_.value_.push_back(x);
            }
        lp.a_matrix_.start_.push_back(lp.a_matrix_.value_.size());
        lp.row_lower_.push_back(lo);
        lp.row_upper_.push_back(hi);
        ++lp.num_row_;
    }
    void le(const Row& r) { range(r, -kHighsInf, 0); }
    void eq(const Row& r, double b = 0) { range(r, b, b); }

    std::optional<double> solve(bool maximize, bool simplex, Vec* primal = nullptr) {
        Highs h;
        h.setOptionValue("output_flag", false);
        h.setOptionValue("threads", 1);
        h.setOptionValue("solver", simplex ? "simplex" : "ipm");
        h.setOptionValue("primal_feasibility_tolerance", 1e-9);
        h.setOptionValue("dual_feasibility_tolerance", 1e-9);
        lp.sense_ = maximize ? ObjSense::kMaximize : ObjSense::kMinimize;
        if (h.passModel(lp) == HighsStatus::kError || h.run() == HighsStatus::kError)
            throw std::runtime_error("HiGHS failed");
        if (h.getModelStatus() == HighsModelStatus::kInfeasible)
            return {};
        if (h.getModelStatus() != HighsModelStatus::kOptimal)
            throw std::runtime_error(h.modelStatusToString(h.getModelStatus()));
        const auto& info = h.getInfo();
        if (!(info.max_primal_infeasibility <= 2e-7 && info.max_dual_infeasibility <= 2e-7))
            throw std::runtime_error("Unreliable LP residuals");
        if (primal)
            *primal = h.getSolution().col_value;
        return h.getObjectiveValue();
    }
};

struct Quote {
    char leg, side;
    double strike, bid, ask;
};
struct Book {
    Vec p, dt;
    int m, n;
    std::vector<Range> ratios;
    double k;
    std::vector<Quote> quotes;
    std::map<char, std::pair<int, int>> dates;
    std::map<char, std::set<double>> strikes;
    explicit Book(const py::dict& b) {
        // Reuse the reference contract validator and forward-premium conventions.
        auto ref = py::module_::import("swaption_bounds.solver");
        auto pv = ref.attr("present_values")(b);
        auto data = ref.attr("parse")(pv).cast<py::tuple>();
        p = data[0].cast<Vec>();
        dt = data[1].cast<Vec>();
        n = data[2].cast<int>();
        m = data[3].cast<int>();
        ratios = data[4].attr("tolist")().cast<std::vector<Range>>();
        k = pv["strike"].cast<double>();
        dates = {{'S', {0, m}}, {'L', {0, n}}, {'M', {m, n}}, {'F', {m, n}}};
        for (auto q : pv["quotes"]) {
            Quote z{q["leg"].cast<char>(), q["side"].cast<char>(), q["strike"].cast<double>(),
                    q["bid"].cast<double>(), q["ask"].cast<double>()};
            quotes.push_back(z);
            strikes[z.leg].insert(z.strike);
        }
    }
    std::optional<double> bound(bool bermudan, bool upper) const {
        Program model;
        auto knots = strikes;
        if (bermudan)
            knots['F'].insert(k);
        std::map<char, std::vector<Range>> cells;
        for (auto [leg, span] : dates) {
            double left = -kHighsInf;
            for (double right : knots[leg]) {
                cells[leg].emplace_back(left, right);
                left = right;
            }
            cells[leg].emplace_back(left, kHighsInf);
        }
        auto bonds = [&](int start) {
            const int base = model.lp.num_col_ - start;
            for (int j = start; j <= n; ++j) {
                int v = model.variable();
                if (j > start) {
                    auto [lo, hi] = ratios[j - 1];
                    model.le({{v - 1, lo}, {v, -1}});
                    model.le({{v - 1, -hi}, {v, 1}});
                }
            }
            return base;
        };
        auto swap = [&](int base, char leg, double rate) {
            auto [a, e] = dates.at(leg);
            Row r{{base + a, bp}, {base + e, -bp}};
            for (int j = a + 1; j <= e; ++j)
                r[base + j] -= bp * rate * dt[j - 1];
            return r;
        };
        std::vector<Row> curve(n + 1), premium(quotes.size());
        auto region = [&](int b, char leg, Range interval) {
            auto [lo, hi] = interval;
            if (lo > -kHighsInf) {
                Row lower;
                add(lower, swap(b, leg, lo), -1 / bp);
                model.le(lower);
            }
            if (hi < kHighsInf) {
                Row higher;
                add(higher, swap(b, leg, hi), 1 / bp);
                model.le(higher);
            }
            for (size_t i = 0; i < quotes.size(); ++i) {
                auto q = quotes[i];
                if (q.leg != leg)
                    continue;
                if (q.side == 'P' && q.strike <= lo)
                    add(premium[i], swap(b, leg, q.strike));
                if (q.side == 'R' && q.strike >= hi)
                    add(premium[i], swap(b, leg, q.strike), -1);
            }
        };

        // A single remaining accrual has a scalar ratio. Within each interval
        // all later payoffs are affine in it, so split mass over endpoints.
        std::set<double> rays;
        if (m + 1 == n) {
            auto [lo, hi] = ratios.back();
            rays = {lo, hi};
            for (double rate : knots['F']) {
                double d = 1 + rate * dt.back();
                if (d > 0 && lo < 1 / d && 1 / d < hi)
                    rays.insert(1 / d);
            }
        }
        struct Node {
            int parent;
            std::vector<int> children;
        };
        std::vector<Node> nodes;
        for (auto s : cells['S'])
            for (auto l : cells['L'])
                for (auto mid : cells['M'])
                    for (int exercise = 0; exercise <= (upper ? 1 : 0); ++exercise) {
                        int b = bonds(0);
                        nodes.push_back({b, {}});
                        for (int j = 0; j <= n; ++j)
                            curve[j][b + j] = 1;
                        region(b, 'S', s);
                        region(b, 'L', l);
                        region(b, 'M', mid);
                        std::vector<Row> consistency(n + 1);
                        Row continuation;
                        if (!rays.empty()) {
                            for (double ratio : rays) {
                                int v = model.variable();
                                nodes.back().children.push_back(v);
                                consistency[m][v] = 1;
                                consistency[n][v] = ratio;
                                auto cash = [&](double rate) {
                                    return bp * (1 - ratio * (1 + rate * dt.back()));
                                };
                                for (size_t i = 0; i < quotes.size(); ++i) {
                                    auto q = quotes[i];
                                    if (q.leg == 'F')
                                        premium[i][v] =
                                            std::max(0., (q.side == 'P' ? 1 : -1) * cash(q.strike));
                                }
                                if (bermudan)
                                    continuation[v] = std::max(0., cash(k));
                            }
                        } else {
                            for (auto f : cells['F']) {
                                int w = bonds(m);
                                nodes.back().children.push_back(w);
                                region(w, 'F', f);
                                for (int j = m; j <= n; ++j)
                                    consistency[j][w + j] = 1;
                                if (bermudan && k <= f.first)
                                    add(continuation, swap(w, 'F', k));
                            }
                        }
                        for (int j = m; j <= n; ++j) {
                            consistency[j][b + j] = -1;
                            model.eq(consistency[j]);
                        }
                        Row intrinsic = swap(b, bermudan ? 'L' : 'M', k);
                        if (upper) {
                            for (auto [j, c] : exercise ? intrinsic : continuation)
                                model.lp.col_cost_[j] = c;
                        } else {
                            int v = model.variable(1);
                            intrinsic[v] = continuation[v] = -1;
                            model.le(intrinsic);
                            model.le(continuation);
                        }
                    }
        for (int j = 0; j <= n; ++j)
            model.eq(curve[j], p[j]);
        for (size_t i = 0; i < quotes.size(); ++i)
            model.range(premium[i], quotes[i].bid, quotes[i].ask);
        Vec x;
        auto value = model.solve(upper, !rays.empty(), &x);
        if (!value)
            return {};

        // Reprice on the recovered state prices without cell labels or LP weights.
        auto raw = [&](const Vec& z, char leg, double rate, char side = 'P') {
            auto [start, end] = dates.at(leg);
            double pv = z[start] - z[end];
            for (int j = start + 1; j <= end; ++j)
                pv -= rate * dt[j - 1] * z[j];
            return bp * std::max(0., side == 'P' ? pv : -pv);
        };
        Vec fitted(quotes.size()), reconstructed(n + 1);
        double price = 0;
        for (const auto& node : nodes) {
            Vec parent(x.begin() + node.parent, x.begin() + node.parent + n + 1);
            Vec sums(n + 1), child(n + 1);
            for (int j = 0; j <= n; ++j)
                reconstructed[j] += parent[j];
            double later = 0;
            auto ray = rays.begin();
            for (int offset : node.children) {
                if (!rays.empty()) {
                    child[m] = x[offset];
                    child[n] = x[offset] * (*ray++);
                } else {
                    for (int j = m; j <= n; ++j)
                        child[j] = x[offset + j];
                }
                for (int j = m; j <= n; ++j)
                    sums[j] += child[j];
                for (size_t i = 0; i < quotes.size(); ++i) {
                    const auto& q = quotes[i];
                    if (q.leg == 'F')
                        fitted[i] += raw(child, q.leg, q.strike, q.side);
                }
                if (bermudan)
                    later += raw(child, 'F', k);
            }
            for (int j = m; j <= n; ++j)
                require(std::abs(sums[j] - parent[j]) <= 2e-8, "Child state prices disagree");
            for (size_t i = 0; i < quotes.size(); ++i) {
                const auto& q = quotes[i];
                if (q.leg != 'F')
                    fitted[i] += raw(parent, q.leg, q.strike, q.side);
            }
            price += std::max(later, raw(parent, bermudan ? 'L' : 'M', k));
        }
        for (int j = 0; j <= n; ++j)
            require(std::abs(reconstructed[j] - p[j]) <= 2e-8, "Curve repricing failed");
        for (size_t i = 0; i < quotes.size(); ++i)
            require(fitted[i] >= quotes[i].bid - 2e-5 && fitted[i] <= quotes[i].ask + 2e-5,
                    "Quote repricing failed");
        require(std::abs(price - *value) <= 2e-5, "Target repricing failed");
        return price;
    }
};

std::optional<Vec> bounds(const py::dict& input, bool parallel) {
    Book b(input);
    py::gil_scoped_release release;
    std::vector<std::future<std::optional<double>>> jobs;
    for (int i = 0; i < 4; ++i)
        jobs.push_back(std::async(parallel ? std::launch::async : std::launch::deferred,
                                  [&, i] { return b.bound(i >= 2, i % 2); }));
    Vec result;
    for (auto& job : jobs) {
        auto v = job.get();
        if (v)
            result.push_back(*v);
    }
    if (result.empty())
        return {};
    if (result.size() != 4)
        throw std::runtime_error("Inconsistent feasibility");
    require(result[0] <= result[1] + 2e-5 && result[2] <= result[3] + 2e-5, "Inverted bounds");
    return result;
}

// Raw closure LP for the memoryless contract. At continuous knots the left
// limit, atom and right limit have identical columns. Keep both values only
// at jumps. The last column per state is the recession direction.
Vec autocall(int dates, int first, double coupon,
             const std::vector<std::tuple<int, double, double, double>>& quotes, double trigger,
             double call, double ki) {
    require(dates > 0 && first >= 1 && first <= dates && std::isfinite(coupon),
            "Invalid dates or coupon");
    std::set<double> knots{1., trigger, call, ki};
    for (double k : knots)
        require(k > 0 && std::isfinite(k), "Invalid barrier");
    for (auto [t, k, b, a] : quotes) {
        require(t >= 1 && t <= dates && k > 0 && std::isfinite(k) && b >= 0 && b <= a &&
                    std::isfinite(a),
                "Invalid quote");
        knots.insert(k);
    }
    Program lp;
    using Key = std::pair<int, bool>;
    std::map<Key, Row> mass, moment;
    std::map<Key, std::map<double, Row>> gaps;
    std::vector<Row> premium(quotes.size());
    for (int t = 1; t <= dates; ++t)
        for (int live = (t <= first); live <= 1; ++live) {
            auto column = [&](double x, bool left, bool tail = false) {
                const double p = tail ? 0 : 1, m = tail ? 1 : x;
                auto hit = [&](double strike) { return x > strike || (x == strike && !left); };
                bool alive = live && (t < first || !hit(call));
                double loss = live && t == dates && !hit(ki) ? p - m : 0;
                int j = lp.variable((live && hit(trigger) ? coupon * p : 0) - loss);
                auto flow = [&](Key key, int sign) {
                    mass[key][j] = sign * p;
                    moment[key][j] = sign * m;
                    if (key.first > 1)
                        for (double k : knots)
                            if (m > k * p)
                                gaps[key][k][j] = -sign * (m - k * p);
                };
                flow({t, live != 0}, 1);
                if (t < dates)
                    flow({t + 1, alive}, -1);
                for (size_t i = 0; i < quotes.size(); ++i) {
                    auto [date, k, b, a] = quotes[i];
                    if (t == date && m > k * p)
                        premium[i][j] = m - k * p;
                }
            };
            column(0, false);
            for (double x : knots) {
                if (live && (x == trigger || (t >= first && x == call) || (t == dates && x == ki)))
                    column(x, true);
                column(x, false);
            }
            column(*knots.rbegin(), false, true);
        }
    for (auto& [key, r] : mass) {
        lp.eq(r, key.first == 1);
        lp.eq(moment[key], key.first == 1);
        for (auto& [k, g] : gaps[key])
            lp.le(g);
    }
    for (size_t i = 0; i < quotes.size(); ++i)
        lp.range(premium[i], std::get<2>(quotes[i]), std::get<3>(quotes[i]));
    auto lo = lp.solve(false, true), hi = lp.solve(true, true);
    if (!lo || !hi)
        throw std::invalid_argument("Infeasible quote book");
    return {100 * (1 + *lo), 100 * (1 + *hi)};
}
} // namespace

PYBIND11_MODULE(qp_native, m) {
    using namespace pybind11::literals;
    m.def("swaptions", &bounds, "book"_a, "parallel"_a = true);
    m.def("autocall", &autocall, "dates"_a, "first_call"_a, "coupon"_a, "quotes"_a,
          "coupon_barrier"_a = .75, "call_barrier"_a = 1., "ki_barrier"_a = .60,
          py::call_guard<py::gil_scoped_release>());
}
