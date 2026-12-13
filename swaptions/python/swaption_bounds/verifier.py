#!/usr/bin/env python3
"""Independent rational checks. Run from the extracted directory with Python 3.10+.
The default tests use only the standard library. No market data or optimizer is
needed. Run with --rebuild to reconstruct the exact trees using the LP as a seed.
The checks concern the two synthetic markets described in the paper and the
ten-coupon example. They do not certify arbitrary user-supplied quotes.
"""
from fractions import Fraction as F
from pathlib import Path
import json
import sys

BASE = Path(__file__).resolve().parents[2]
DEFAULT_EXACT_TREES = BASE / 'data' / 'outputs' / 'exact_trees.json'
OUTPUT = DEFAULT_EXACT_TREES
BP = 10000


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def positive(x):
    return max(F(0), x)


def single_expiry():
    # The same-expiry static contradiction. Both elementary swap forwards are f.
    r = F(24,25)
    f = 1/r-1
    laws = {}
    for leg, top in [('S',F(6,100)),('F',F(11,10))]:
        bottom = (100*f-top)/99
        require(0 < bottom < f < top, 'invalid two-point marginal')
        laws[leg] = [(bottom,F(99,100)),(top,F(1,100))]
    def call(leg,k):
        return (r**2 if leg=='S' else r**3)*sum(w*positive(s-k) for s,w in laws[leg])
    x = F(5,100)
    credit = BP * (call('S',x+1)+call('F',x+1)-call('S',x))
    require(credit == F('3.50208'), 'same-expiry example')
    print('Two-option same-expiry credit (bp)', float(credit))


def multi_strike():
    r,d = F(24,25),F(1,500)
    n = r*(1+r)
    x = [F(i,100)/(1+r) for i in (95,96,97)]
    y = [F(i,1000) for i in (948,962,968)]
    m = [F(1,4),F(1,2),F(1,4)]
    xbar = sum(u*v for u,v in zip(x,m))
    H = d/x[0]
    w = x[0]/(4*xbar)
    V = [r-H,r,r+H]
    pm = [w,1-2*w,w]
    require(n*xbar==r**2 and n*sum(u*v for u,v in zip(y,m))==r**2+r**3,'initial curve')
    # Work directly with annuity-weighted option payoffs at par swap rates.
    laws = {'S':[(1/u-2,n*p*u) for u,p in zip(x,m)],
            'L':[(1/u-1,n*p*u) for u,p in zip(y,m)],
            'F':[(1/u-1,r**2*p*u) for u,p in zip(V,pm)]}
    def value(leg,k,sign=1):
        return BP*sum(price*positive(sign*(s-k)) for s,price in laws[leg])
    strikes = sorted({F(0)} | {z for law in laws.values() for z,_ in law})
    for z in strikes:
        for side in (1,-1):
            require(value('S',z,side)+value('F',z,side)>=value('L',z,side),'triangle')
    # For all h,t the normalized premium difference is piecewise affine. At
    # fixed h only t=0, y_i, (1+r+h)x_i and the right tail need be checked.
    # Their order changes only at the pairwise intersections below. Beyond
    # the final h event all ramps rise and the total equals the later put.
    h_grid = sorted({-r,-H,F(0),H} | {v/u-1-r for v in y for u in x if v/u>=1})
    for h in h_grid:
        a = [(1+r+h)*u for u in x]
        J = xbar*sum(b*positive(r+h-v) for b,v in zip(pm,V))
        for t in sorted({F(0)}|set(y)|set(a)):
            D = sum(p*(positive(t-v)-positive(t-u)) for p,u,v in zip(m,a,y))
            require(max(D,h*xbar-D)<=J,'one-threshold inequality')
    z = 1/r-1
    floor = n/r*sum(p*positive((1+r)*u-v) for p,u,v in zip(m,x,y))*BP
    require(floor==F('19.6') and value('F',z)==F('9.8'),'floor or later price')
    p,q = F(817,813), F(417,415)
    z,s,l = F(425,BP), F(325,BP), F(375,BP)
    credit = value('L',z)-value('S',z)-value('F',z)+p*value('S',s,-1)-q*value('L',l,-1)
    net = credit-(3+p+q)/2
    for i,xs,j,yl in [(1,z,1,z),(p,s,q,l),(p,s,1,z)]:
        require(i>=j and i*(2+xs)==2+z and j*(1+yl)==1+z,'hedge identity')
    require((p-q)/(q-1)==F(17,813),'delay allowance')
    for alpha,beta,m0,l0 in [(F(366,365),F(1),F(149311,148579),q),
                              (F(365,360),F(365,360),F(58841,58549),F(30041,29895))]:
        c = alpha/beta
        a = 1+beta*z
        i,j = (1+a*c)/(1+c+alpha*s),a/(1+beta*l)
        require(i==m0 and j==l0 and i>=j>1,'accrual correction')
        require(-i*(1+alpha*s)+j*(1+alpha*l)==c*(i-j)+j-1,'payment residual')
        if alpha==beta:
            require(F('0.0211955')<(i-j)/(j-1)<F('0.0211965'),'ACT/360 threshold')
    require(F('4.96653841')<net<F('4.96653842'),'net credit')
    print('All threshold events checked exactly. Floor and quote (bp)',float(floor),float(value('F',1/r-1)))
    print('Five-leg credit before and after half-spreads (bp)',float(credit),float(net))


def generating_tree():
    # Direct construction using rational discount factors and state prices.
    nodes = []
    for ir,prob in zip((16,25,32,40,47,54,65),(5,10,20,30,20,10,5)):
        r = F(ir,1000)
        parent = [F(prob,104)/(1+r)**i for i in range(6)]
        children = []
        for eps,pr in zip((-12,-6,0,6,12),(1,2,4,2,1)):
            k = F(1,25)+F(13,20)*(r-F(1,25))+F(eps,1000)
            children.append([parent[5]*F(pr,10)/(1+k)**i for i in range(6)])
        parent.extend(sum(v[i] for v in children) for i in range(1,6))
        nodes.append((parent,children))
    return nodes


def measure(tree):
    curve = [F(0)]*11
    quotes = {(leg,k):F(0) for leg in ('S','L','F') for k in range(2,7)}
    M,B = F(0),F(0)
    def payer(v,k):
        return positive(v[0]-v[-1]-F(k,100)*sum(v[1:]))*BP
    for b,children in tree:
        require(len(b)==11 and children and all(len(w)==6 for w in children),'node size')
        for v in [b]+children:
            require(v[0]>0 and all(17*x<=20*y<=21*x for x,y in zip(v,v[1:])),'support')
        for j in range(6):
            require(sum(v[j] for v in children)==b[j+5],'conditional bond prices')
        curve = [x+y for x,y in zip(curve,b)]
        for k in range(2,7):
            quotes['S',k] += payer(b[:6],k)
            quotes['L',k] += payer(b,k)
            quotes['F',k] += sum(payer(v,k) for v in children)
        M += payer(b[5:],5)
        B += max(payer(b,5),sum(payer(v,5) for v in children))
    return curve,quotes,{'midcurve':M,'bermudan':B}


def endpoint(q,kind,side,spread):
    # All admissible trees satisfy L-S <= M <= F and L <= B <= S+F.
    S,L,A = [q[j,5] for j in ('S','L','F')]
    if kind=='midcurve':
        return L-S-2*spread if side=='low' else A+spread
    return L-spread if side=='low' else S+A+2*spread


def read_certificate(obj):
    return [([F(v) for v in b],[[F(x) for x in child] for child in w]) for b,w in obj]


def verify(trees):
    curve,qs,prices = measure(generating_tree())
    print('Generator in premium bp', {k:float(v) for k,v in prices.items()})
    for name,spread in [('mid',F(0)),('wide',F(1,2))]:
        for kind in ('midcurve','bermudan'):
            for side in ('low','high'):
                key = name+'_'+kind+'_'+side
                tree = read_certificate(trees[key])
                p,q,v = measure(tree)
                require(p==curve, 'discount curve '+key)
                require(all(abs(q[k]-qs[k])<=spread for k in qs), 'quotes '+key)
                require(v[kind]==endpoint(qs,kind,side,spread),'objective '+key)
                print(key, f'{float(v[kind]):.10f} bp',len(tree),'parents, exact equality')


def recover(seed,kind,side,spread,coarse=False):
    """Identify binding equations numerically, solve them over the rationals,
    then validate the candidate separately. A failed recovery never passes."""
    curve,qs,_ = measure(generating_tree())
    if coarse:
        qs = {k:q for k,q in qs.items() if k[1] in (2,4,6)}
    approx,rows,shape = [],[],[]
    def variables(vals):
        start = len(approx)
        approx.extend(vals)
        return list(range(start,len(approx)))
    def add(dest,src,scale=1):
        for i,t in src.items():
            dest[i]=dest.get(i,F(0))+scale*t
        return {i:v for i,v in dest.items() if v}
    def number(row):
        return sum(float(v)*approx[k] for k,v in row.items())
    def fix(expr,v=0):
        rows.append((expr,F(v)))
    def support(v):
        for i,j in zip(v,v[1:]):
            for c in (17,21):
                if abs(20*approx[j]-c*approx[i]) < 1.e-10:
                    fix({j:20,i:-c})
    def option(v,k):
        g = {i:-F(k,100) for i in v[1:]}
        g[v[0]]=F(1)
        g[v[-1]]-=1
        s = number(g)
        if abs(s)<1.e-11:
            fix(g)
            return {}
        return g if s>0 else {}
    price = {i:{} for i in qs}
    value = {}
    for node in seed:
        if node['parent_state_prices'][0]<1.e-11:
            continue
        b = variables(node['parent_state_prices'])
        w = [variables(v) for v in node['child_state_prices_from_m'] if v[0]>1.e-11]
        shape.append((b,w))
        for v in [b]+w:
            support(v)
        for j in range(6):
            fix({b[j+5]:-1,**{v[j]:1 for v in w}})
        for k in range(2,7):
            early,cont = option(b,k),{}
            for v in w:
                cont=add(cont,option(v,k))
            for leg,g in [('S',option(b[:6],k)),('L',early),('F',cont)]:
                if (leg,k) not in price:
                    continue
                price[leg,k]=add(price[leg,k],g)
            if k==5:
                if kind=='midcurve':
                    value=add(value,option(b[5:],5))
                else:
                    diff=number(early)-number(cont)
                    if abs(diff)<1.e-11:
                        fix(add(early.copy(),cont,-1))
                    value=add(value,early if diff>=0 else cont)
    for j,v in enumerate(curve):
        fix({b[j]:1 for b,_ in shape},v)
    for i,q in qs.items():
        dist=number(price[i])*BP-float(q)
        if spread==0 or abs(abs(dist)-float(spread))<1.e-7:
            fix(price[i],(q+(spread if dist>0 else -spread))/BP)
    if not coarse:
        fix(value,endpoint(qs,kind,side,spread)/BP)
    sol = eliminate(rows,approx)
    return [([str(sol[i]) for i in b],[[str(sol[i]) for i in v] for v in w]) for b,w in shape]


def eliminate(rows,approx):
    def add(dest,src,scale=1):
        for i,t in src.items():
            dest[i]=dest.get(i,F(0))+scale*t
        return {i:v for i,v in dest.items() if v}
    # Sparse rational elimination with small local equations first.
    pivots={}
    for row,rhs in sorted(rows,key=lambda t:len(t[0])):
        row = {i:F(v) for i,v in row.items() if v}
        while row:
            i = min(row)
            mult = row.pop(i)
            if i not in pivots:
                pivots[i]=({j:x/mult for j,x in row.items()},rhs/mult)
                break
            sub,b = pivots[i]
            row=add(row,sub,-mult)
            rhs-=mult*b
        else:
            require(rhs==0,'inconsistent seed')
    sol=list(map(lambda v:F(str(v)),approx))
    for i in sorted(pivots,reverse=True):
        row,rhs=pivots[i]
        sol[i]=rhs-sum(sol[j]*v for j,v in row.items())
    return sol




def coarse_lp(high):
    """Independent rational specification for the nine-quote Bermudan dual."""
    from itertools import product
    p,prices,_=measure(generating_tree())
    ks=(2,4,6)
    cells=list(zip((None,2,4,6),(2,4,6,None)))
    later=list(zip((None,2,4,5,6),(2,4,5,6,None)))
    n=0
    eq,le,obj=[],[],{}
    curve=[{} for _ in p]
    options={(leg,k):{} for leg in 'SLF' for k in ks}
    def add(d,r,scale=1):
        for j,x in r.items():
            d[j]=d.get(j,F(0))+scale*x
        return d
    def new(size):
        nonlocal n
        n+=size
        return list(range(n-size,n))
    def bonds(size):
        v=new(size)
        for i,j in zip(v,v[1:]):
            le.extend([{j:1,i:-F(21,20)},{j:-1,i:F(17,20)}])
        return v
    def swap(v,k):
        g={v[0]:1}
        for j in v[1:]:
            g[j]=-F(k,100)
        g[v[-1]]-=1
        return g
    def cell(v,leg,iv):
        l,h=iv
        if l is not None:
            le.append(add({},swap(v,l),-1))
        if h is not None:
            le.append(swap(v,h))
        for k in ks:
            if l is not None and k<=l:
                add(options[leg,k],swap(v,k),BP)
    for s,l,action in product(cells,cells,(0,1) if high else (None,)):
        b=bonds(11)
        for d,i in zip(curve,b):
            d[i]=1
        cell(b[:6],'S',s)
        cell(b,'L',l)
        cont,children={},[]
        for iv in later:
            w=bonds(6)
            children.append(w)
            cell(w,'F',iv)
            if iv[0] in (5,6):
                add(cont,swap(w,5),BP)
        for j in range(6):
            eq.append(({b[5+j]:-1,**{w[j]:1 for w in children}},0))
        intrinsic=add({},swap(b,5),BP)
        if high:
            add(obj,intrinsic if action else cont,-1)
        else:
            i=new(1)[0]
            obj[i]=1
            le.extend([add({i:-1},intrinsic),add({i:-1},cont)])
    eq.extend(zip(curve,p))
    eq.extend((row,prices[k]) for k,row in options.items())
    rows=eq+[(r,0) for r in le]
    return n,obj,rows,len(eq)


def dual_check(high,dual):
    n,obj,rows,ne=coarse_lp(high)
    require(len(dual)==len(rows),'wrong dual length')
    require(all(v<=0 for v in dual[ne:]),'wrong dual sign')
    cost=F(0)
    reduced=[F(obj.get(j,0)) for j in range(n)]
    for (r,b),y in zip(rows,dual):
        cost+=y*b
        for j,x in r.items():
            reduced[j]-=x*y
    require(min(reduced)>=0,'infeasible dual')
    weights = {j:(-x if high else x) for j,x in enumerate(dual[ne-20:ne]) if x}
    print('Exact option weights in curve/S/L/F order', {k:str(x) for k,x in weights.items()})
    return -cost if high else cost


def dual_recover(high,result):
    n,obj,rows,ne=coarse_lp(high)
    raw=list(result.eqlin.marginals)+list(result.ineqlin.marginals)
    require(len(raw)==len(rows),'LP seed dimension mismatch')
    stationarity=[{} for _ in range(n)]
    approx=[0.0 if abs(x)<1.e-8 else x for x in raw]
    for i,(r,b) in enumerate(rows):
        if approx[i]!=0:
            for j,x in r.items():
                stationarity[j][i]=F(x)
    equations=[(stationarity[j],F(obj.get(j,0))) for j in range(n)
               if abs(result.lower.marginals[j])<1.e-8]
    return eliminate(equations,approx)

def verify_coarse(trees):
    curve,quotes,_=measure(generating_tree())
    for kind in ('midcurve','bermudan'):
        for side in ('low','high'):
            name='coarse_'+kind+'_'+side
            tree=read_certificate(trees[name])
            p,q,v=measure(tree)
            require(p==curve and all(q[i]==quotes[i] for i in q if i[1]%2==0),
                    'nine-quote market '+name)
            if kind=='midcurve':
                # Nonnegativity, waiting, then convex interpolation.
                edge=F(0) if side=='low' else (quotes['F',4]+quotes['F',6])/2
            else:
                edge=dual_check(side=='high',list(map(F,trees[name+'_dual'])))
            require(v[kind]==edge,'nine-quote duality gap '+name)
            print(name,f'{float(edge):.10f} bp',len(tree),'parents, exact equality')


def make_coarse(trees):
    from unittest.mock import patch
    from . import solver as sb
    book,_=sb.blocks(0,4)
    for kind in ('midcurve','bermudan'):
        for side in ('low','high'):
            high=side=='high'
            name='coarse_'+kind+'_'+side
            captured=[]
            solve_lp=sb.linprog
            def capture(*args,**kwargs):
                res=solve_lp(*args,**kwargs)
                captured.append(res)
                return res
            with patch.object(sb,'linprog',capture):
                seed=sb.solve(book,kind,high,True)['tree']
            trees[name]=recover(seed,kind,side,0,True)
            if kind=='bermudan':
                trees[name+'_dual']=list(map(str,dual_recover(high,captured[0])))
    verify_coarse(trees)


def rebuild():
    from . import solver as sb
    trees={}
    for name,spread in [('mid',F(0)),('wide',F(1,2))]:
        book,_=sb.blocks(float(spread))
        for kind in ('midcurve','bermudan'):
            for side in ('low','high'):
                seed=sb.solve(book,kind,side=='high',True)['tree']
                trees[name+'_'+kind+'_'+side]=recover(seed,kind,side,spread)
    verify(trees)
    make_coarse(trees)
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT.write_text(json.dumps(trees,indent=1)+'\n',encoding='ascii')


def verify_all(exact_trees_path=DEFAULT_EXACT_TREES):
    single_expiry()
    multi_strike()
    market = json.loads(Path(exact_trees_path).read_text(encoding='ascii'))
    verify(market)
    verify_coarse(market)
    print('All exact checks passed.')


if __name__=='__main__':
    if sys.argv[1:]==['--rebuild']:
        single_expiry()
        multi_strike()
        rebuild()
        print('All exact checks passed.')
    elif sys.argv[1:]:
        raise SystemExit('Use no argument or --rebuild.')
    else:
        verify_all()
