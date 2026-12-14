#include <ql/models/shortrate/onefactormodels/extendedcoxingersollross.hpp>
#include <ql/pricingengines/blackcalculator.hpp>
#include <ql/pricingengines/bacheliercalculator.hpp>
#include <ql/pricingengines/blackformula.hpp>
#include <ql/math/copulas/all.hpp>
#include <fstream>
#include <ql/math/distributions/poissondistribution.hpp>
#include <ql/math/distributions/studenttdistribution.hpp>
#include <ql/math/distributions/chisquaredistribution.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <iostream>
#include <numeric>
#include <iomanip>
using namespace QuantLib;
int main(){
    std::ofstream file("copulas.csv");
    file << "Family,Parameters,x,y,C,Violated\n" << std::setprecision(16);
    auto grid=[&](std::string name,std::string params,auto c){
        const double X[]={0.,.001,.01,.05,.1,.25,.5,.75,.9,.99,1.};
        double z[11][11];
        for(int i=0;i<11;i++) for(int j=0;j<11;j++){
            double x=X[i],y=X[j],v=z[i][j]=c(x,y);
            std::string err;
            if(!std::isfinite(v))err="nonfinite";
            else if(v>std::min(x,y)+1e-10 || v<std::max(x+y-1.,0.)-1e-10)err="bounds";
            else if(i&&j&&v-z[i-1][j]-z[i][j-1]+z[i-1][j-1]<-1e-10)err="negative rectangle mass";
            file<<name<<","<<params<<","<<x<<","<<y<<","<<v<<","<<err<<"\n";
        }
    };
    grid("AliMikhailHaq","1",AliMikhailHaqCopula(1));
    grid("AliMikhailHaq","0.5",AliMikhailHaqCopula(.5));
    grid("Clayton","-0.5",ClaytonCopula(-.5));
    grid("Clayton","-0.7",ClaytonCopula(-.7));
    grid("Clayton","2",ClaytonCopula(2));
    grid("FarlieGumbelMorgenstern","0.5",FarlieGumbelMorgensternCopula(.5));
    grid("Frank","2",FrankCopula(2));
    grid("Frank","50",FrankCopula(50));
    grid("Galambos","2",GalambosCopula(2));
    grid("Gaussian","0.5",GaussianCopula(.5));
    grid("Gumbel","2",GumbelCopula(2));
    grid("HuslerReiss","2",HuslerReissCopula(2));
    grid("Independent","-",IndependentCopula());
    grid("MarshallOlkin","0.5/0.3",MarshallOlkinCopula(.5,.3));
    try {
        grid("MarshallOlkin","2/2",MarshallOlkinCopula(2,2));
    } catch (const Error&) {
        std::cerr << "Invalid Marshall-Olkin parameters rejected\n";
    }
    grid("Max","-",MaxCopula());
    grid("Min","-",MinCopula());
    grid("Plackett","2",PlackettCopula(2));
    grid("Plackett","1+1e-14",PlackettCopula(1+1e-14));
    std::cout << std::setprecision(16) << "Case,Observed\n";
    auto out=[](const std::string& s, double x){std::cout << s << "," << x << "\n";};
    CoxIngersollRoss m(.04,.04,.5,.10);
    Real t=1./365;
    out("CIR call",m.discountBondOption(Option::Call,.8,t,1));
    out("CIR put",m.discountBondOption(Option::Put,.8,t,1));
    out("CIR lower bound",m.discount(1)-.8*m.discount(t));
    out("CIR same date",m.discountBondOption(Option::Call,.8,1,1));
    auto y=ext::make_shared<FlatForward>(Date(1,January,2025),.04,Actual365Fixed());
    ExtendedCoxIngersollRoss e(Handle<YieldTermStructure>(y),.04,.5,.1,.04);
    out("Extended CIR put",e.discountBondOption(Option::Put,.8,t,1));
    out("Feller invalid accepted",m.constraint()->test(Array{.01,.05,.15,.04}));
    out("Feller valid accepted",m.constraint()->test(Array{.10,1.,.25,.04}));
    CoxIngersollRossProcess proc(.5,.1,.04,.04);
    out("CIR diffusion",proc.diffusion(0,.04));
    for(double x:{.04,.09})out("CIR variance "+std::to_string(x),proc.variance(0,x,1));
    out("CIR zero step",proc.evolve(0,.04,0,0));
    out("CIR zero vol",CoxIngersollRossProcess(.5,0,.04,.04).evolve(0,.04,1,0));
    CoxIngersollRoss treeModel(.01,.06,.5,.18);
    out("CIR bond exact",treeModel.discount(5));
    for(Size n:{50,100,200,400,800}){
        auto tree=ext::dynamic_pointer_cast<OneFactorModel::ShortRateTree>(treeModel.tree(TimeGrid(5.,n)));
        const auto& prices=tree->statePrices(n);
        out("CIR tree "+std::to_string(n),std::accumulate(prices.begin(),prices.end(),0.));
    }
    out("Noncentral CDF",NonCentralCumulativeChiSquareDistribution(2,2000)(2002));
    out("Student density",StudentDistribution(400)(0));
    out("Poisson median",InverseCumulativePoisson(200)(.5));
    auto cash=ext::make_shared<CashOrNothingPayoff>(Option::Call,100.,10.);
    out("Bachelier cash",BachelierCalculator(cash,100.,20.,.95).value());
    out("Bachelier put",BachelierCalculator(Option::Put,100,110,1,.95).value());
    out("Bachelier vanna",BachelierCalculator(Option::Call,100,110,20,.95).vanna(1));
    out("Bachelier volga",BachelierCalculator(Option::Call,100,110,20,.95).volga(4));
    out("Black put delta",BlackCalculator(Option::Put,100,110,0,.95).deltaForward());
    out("Black put prob",BlackCalculator(Option::Put,100,110,.2,.95).itmCashProbability());
    out("Black volga",BlackCalculator(Option::Call,100,110,.4,.95).volga(4));
    out("Black K0 vega",BlackCalculator(Option::Call,0,110,.2,.95).vega(1));
    for(auto type:{Option::Call,Option::Put}){
        double p=blackFormula(type,100,100,.2,.95);
        try {out(type==Option::Call?"Call IV":"Put IV",blackFormulaImpliedStdDev(type,100,100,p,.95,0,.3,1e-10,12));}
        catch(const Error& err){std::cout<<(type==Option::Call?"Call IV":"Put IV")<<","<<err.what()<<"\n";}
    }
}
