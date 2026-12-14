#include <ql/exercise.hpp>
#include <ql/instruments/asianoption.hpp>
#include <ql/math/copulas/all.hpp>
#include <ql/math/distributions/gammadistribution.hpp>
#include <ql/math/distributions/poissondistribution.hpp>
#include <ql/math/distributions/studenttdistribution.hpp>
#include <ql/models/shortrate/onefactormodels/extendedcoxingersollross.hpp>
#include <ql/pricingengines/asian/choiasianengine.hpp>
#include <ql/pricingengines/asian/turnbullwakemanasianengine.hpp>
#include <ql/pricingengines/bacheliercalculator.hpp>
#include <ql/pricingengines/blackcalculator.hpp>
#include <ql/pricingengines/blackformula.hpp>
#include <ql/processes/batesprocess.hpp>
#include <ql/processes/g2process.hpp>
#include <ql/processes/hullwhiteprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancesurface.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <chrono>
#include <iostream>
#include <numeric>
using namespace QuantLib;

int failures = 0;
void compare(const char* label, double got, double wanted, double tol = 1e-9) {
    if (!(std::abs(got - wanted) <= tol)) {
        std::cerr << label << " got " << got << " expected " << wanted << '\n';
        ++failures;
    }
}

// Evaluate inside the handler so unpatched engines that throw on a valid
// input still produce a complete failure report.
#define check(label, ...)                                                                          \
    do {                                                                                           \
        try {                                                                                      \
            compare(label, __VA_ARGS__);                                                           \
        } catch (const std::exception& error) {                                                    \
            std::cerr << label << " threw " << error.what() << '\n';                               \
            ++failures;                                                                            \
        }                                                                                          \
    } while (false)

int main(int argc, char** argv) try {
    Date today(1, January, 2025), expiry = today + 365;
    Settings::instance().evaluationDate() = today;
    Actual365Fixed dc;
    auto s = ext::make_shared<SimpleQuote>(100.);
    Handle<Quote> spot(s);
    Handle<YieldTermStructure> flat(ext::make_shared<FlatForward>(today, 0., dc));
    Matrix vol(3, 1);
    vol[0][0] = .50;
    vol[1][0] = .20;
    vol[2][0] = .16;
    Handle<BlackVolTermStructure> surface(
        ext::make_shared<BlackVarianceSurface>(today, NullCalendar(), std::vector<Date>{expiry},
                                               std::vector<Real>{50, 100, 150}, vol, dc));
    auto process = ext::make_shared<BlackScholesMertonProcess>(spot, flat, flat, surface);
    auto exercise = ext::make_shared<EuropeanExercise>(expiry);
    auto tw = ext::make_shared<TurnbullWakemanAsianEngine>(process);
    auto choi = ext::make_shared<ChoiAsianEngine>(process);
    auto price = [&](auto engine, std::vector<Date> dates, int past, double sum, double k,
                     Option::Type side) {
        auto payoff = ext::make_shared<PlainVanillaPayoff>(side, k);
        DiscreteAveragingAsianOption option(Average::Arithmetic, sum, past, dates, payoff,
                                            exercise);
        option.setPricingEngine(engine);
        return option.NPV();
    };
    std::cout.precision(12);
    std::cout << "TW " << price(tw, {expiry}, 1, 100, 100, Option::Call) << " Choi "
              << price(choi, {expiry}, 1, 100, 100, Option::Call) << '\n';
    if (argc == 2 && std::string(argv[1]) == "--benchmark") {
        for (int n : {1, 64, 256}) {
            std::vector<Date> dates;
            for (int j = 1; j <= n; j++)
                dates.push_back(today + 365 * j / n);
            double sum = 0;
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 1000; i++)
                sum += price(tw, dates, 1, 100, 100 + 0.001 * (i % 5), Option::Call);
            double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count();
            std::cout << "TW " << n << " fixings, 1000 prices, ms " << ms << " checksum " << sum
                      << '\n';
        }
        return 0;
    }
    auto asian = [&](auto engine) {
        for (auto type : {Option::Call, Option::Put}) {
            check("Asian single", price(engine, {expiry}, 1, 100, 100, type),
                  .5 * blackFormula(type, 100, 100, .2));
            std::vector<Date> dates{today + 180, expiry};
            check("Asian two", price(engine, dates, 1, 70, 90, type),
                  2. / 3 * price(engine, dates, 0, 0, 100, type), 1e-7);
            check("Asian guaranteed", price(engine, {expiry}, 1, 150, 60, type),
                  type == Option::Call ? 65 : 0);
        }
    };
    asian(tw);
    asian(choi);
    // Independent quadratic reference for the prefix-sum optimization.
    std::vector<Date> longDates;
    double second = 0;
    for (int i = 1; i <= 256; ++i) {
        longDates.push_back(today + 365 * i / 256);
        for (int j = 1; j <= i; ++j)
            second += (i == j ? 1 : 2) * std::exp(.04 * (365 * j / 256) / 365.);
    }
    double effectiveVol = std::sqrt(std::log(second / (256. * 256)));
    check("TW 256", price(tw, longDates, 1, 100, 100, Option::Call),
          256. / 257 * blackFormula(Option::Call, 100, 100, effectiveVol));
    CoxIngersollRoss cir(.04, .04, .5, .1);
    auto put = Option::Put, call = Option::Call;
    check("R1", cir.discountBondOption(put, .8, 1. / 365, 1), 0);
    check("R2", cir.discountBondOption(call, .8, 1, 1), .2 * cir.discount(1));
    check("R3 reject", cir.constraint()->test(Array{.01, .05, .15, .04}), 0);
    check("R3 allow", cir.constraint()->test(Array{.10, 1., .25, .04}), 1);
    CoxIngersollRossProcess proc(.5, .1, .04, .04);
    check("R4 diffusion", proc.diffusion(0, .04), .02);
    check("R4 variance", proc.variance(0, .09, 1), .00049149944207);
    check("R4 zero", proc.evolve(0, .04, 0, 1), .04);
    CoxIngersollRoss model(.01, .06, .5, .18);
    for (Size n : {100, 400, 800}) {
        auto tree =
            ext::dynamic_pointer_cast<OneFactorModel::ShortRateTree>(model.tree(TimeGrid(5., n)));
        const auto& prices = tree->statePrices(n);
        check("R5", std::accumulate(prices.begin(), prices.end(), 0.), model.discount(5), .11 / n);
    }
    auto diff = G2Process(.1, .01, .2, .03, .5).diffusion(0, Array(2, 0.));
    check("R6", diff[0][0] * diff[1][0], .00015);
    check("R7", HullWhiteProcess(flat, 0, .01).drift(1, 0), .0001, 1e-7);
    BatesProcess bates(flat, flat, spot, .04, 1, .04, .2, 0, 0, .1, .1);
    HestonProcess heston(flat, flat, spot, .04, 1, .04, .2, 0, HestonProcess::FullTruncation);
    Array x{100, .04}, dw(4, 0.);
    check("R8", bates.evolve(0, x, .1, dw)[0], heston.evolve(0, x, .1, dw)[0]);
    check("O1", BachelierCalculator(put, 100, 110, 1, .95).value(), 0, 1e-20);
    auto cash = ext::make_shared<CashOrNothingPayoff>(call, 100, 10);
    auto asset = ext::make_shared<AssetOrNothingPayoff>(call, 100);
    auto gap = ext::make_shared<GapPayoff>(call, 100, 110);
    check("O2 cash", BachelierCalculator(cash, 100, 20, .95).value(), 4.75);
    check("O2 asset", BachelierCalculator(asset, 100, 20, .95).value(), 55.079903, 1e-6);
    check("O2 gap", BachelierCalculator(gap, 100, 20, .95).value(), 2.829903, 1e-6);
    check("O3 Black", BlackCalculator(call, 100, 110, .4, .95).volga(4), 6.35306051, 1e-7);
    BachelierCalculator normal(call, 100, 110, 20, .95);
    check("O3 normal", normal.volga(4), .016723103);
    check("O4", normal.vanna(1), -.00836155151);
    check("O5", BlackCalculator(put, 100, 110, 0, .95).deltaForward(), 0);
    BlackCalculator zero(call, 0, 100, .2, .95);
    check("O6 vega", zero.vega(1), 0);
    check("O6 strike", zero.strikeSensitivity(), -.95);
    check("O7", BlackCalculator(put, 100, 110, .2, .95).itmCashProbability(), .35325369153);
    check("O8",
          blackFormulaImpliedStdDev(put, 100, 100, blackFormula(put, 100, 100, .2, .95), .95, 0, .3,
                                    1e-10, 12),
          .2);
    auto greek = [&](auto payoff) {
        auto v = [&](Real f, Real sigma) {
            return BlackCalculator(payoff, f, 2 * sigma, .95).vega(4);
        };
        BlackCalculator b(payoff, 110, .4, .95);
        check("O9 volga", b.volga(4), (v(110, .200001) - v(110, .199999)) / 2e-6, 1e-6);
        check("O9 vanna", b.vanna(110, 4), (v(110.001, .2) - v(109.999, .2)) / .002, 1e-6);
    };
    greek(cash);
    greek(asset);
    greek(gap);
    auto normalGreeks = [&](auto payoff) {
        auto calc = [&](double f, double s) { return BachelierCalculator(payoff, f, 2 * s, .95); };
        auto c = calc(110, 10);
        const double h = 1e-4;
        auto up = calc(110 + h, 10), down = calc(110 - h, 10);
        auto volUp = calc(110, 10 + h), volDown = calc(110, 10 - h);
        check("O2 delta", c.deltaForward(), (up.value() - down.value()) / (2 * h), 1e-7);
        check("O2 gamma", c.gammaForward(), (up.deltaForward() - down.deltaForward()) / (2 * h),
              1e-7);
        check("O2 vega", c.vega(4), (volUp.value() - volDown.value()) / (2 * h), 1e-7);
        check("O2 vanna", c.vanna(4), (up.vega(4) - down.vega(4)) / (2 * h), 1e-7);
        check("O2 volga", c.volga(4), (volUp.vega(4) - volDown.vega(4)) / (2 * h), 1e-7);
    };
    normalGreeks(cash);
    normalGreeks(asset);
    normalGreeks(gap);
    normalGreeks(ext::make_shared<AssetOrNothingPayoff>(put, 100));
    normalGreeks(ext::make_shared<CashOrNothingPayoff>(put, 100, 10));
    normalGreeks(ext::make_shared<GapPayoff>(put, 100, 110));
    check("M1", StudentDistribution(400)(0), .398693019638);
    check("M2", InverseCumulativePoisson(200)(.5), 200);
    if (argc < 2 || std::string(argv[1]) != "--baseline")
        for (double mean : {.5, 30., 200., 1500.}) {
            CumulativePoissonDistribution cdf(mean);
            for (double p : {1e-8, .01, .5, .99, 1 - 1e-8}) {
                auto k = static_cast<BigNatural>(InverseCumulativePoisson(mean)(p));
                check("M2 bracket", cdf(k) >= p && (k == 0 || cdf(k - 1) < p), 1);
            }
        }
    check("M3", CumulativeGammaDistribution(10000)(10000), .50132980834);
    check("M3 Poisson", CumulativePoissonDistribution(10000)(9999), .49867019166);
    check("C1", ClaytonCopula(-.5)(.01, .01), 0);
    check("C2 AMH", AliMikhailHaqCopula(1)(0, 0), 0);
    check("C2 Gaussian", GaussianCopula(.5)(1, .6), .6);
    check("C2 HR", HuslerReissCopula(2)(0, 0), 0);
    check("C2 Galambos", GalambosCopula(2)(0, 0), 0);
    check("C3", FrankCopula(50)(.75, .75), .73613709365, 1e-7);
    check("C4", PlackettCopula(1 + 1e-14)(.7, .6), .42);
    bool rejected = false;
    try {
        MarshallOlkinCopula invalid(2, 2);
    } catch (const Error&) {
        rejected = true;
    }
    check("C5", rejected, 1);
    if (argc < 2 || std::string(argv[1]) != "--baseline")
        for (double t : {-100., -2., -.001, .001, 2., 50., 1000.}) {
            FrankCopula frank(t);
            for (int i = 0; i <= 20; ++i)
                for (int j = 0; j <= 20; ++j) {
                    double x = i * .05, y = j * .05, v = frank(x, y);
                    check("C3 bounds",
                          v >= std::max(0., x + y - 1) - 1e-12 && v <= std::min(x, y) + 1e-12, 1);
                    check("C3 symmetry", v, frank(y, x), 1e-12);
                }
        }
    std::cout << failures << " failed checks\n";
    return failures ? 1 : 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
