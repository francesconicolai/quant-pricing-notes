"""Independent closed-form and numerically stable reference implementations."""

from __future__ import annotations

import math


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def cir_conditional_variance(x: float, theta: float, kappa: float, sigma: float, dt: float) -> float:
    """Exact CIR conditional variance Var(X_{t+dt} | X_t = x) (R4)."""
    a = math.exp(-kappa * dt)
    return (sigma * sigma / kappa) * (x * a * (1.0 - a) + 0.5 * theta * (1.0 - a) ** 2)


def g2_instantaneous_cov(sigma: float, eta: float, rho: float) -> tuple[float, float, float]:
    """Exact G2 instantaneous covariance matrix entries (var1, cov12, var2) (R6)."""
    return sigma * sigma, rho * sigma * eta, eta * eta


def bachelier_put(forward: float, strike: float, total_std: float, discount: float = 1.0) -> float:
    """Side-aware Bachelier put using Phi(-d) directly (O1)."""
    if total_std <= 0.0:
        return discount * max(strike - forward, 0.0)
    d = (forward - strike) / total_std
    return discount * ((strike - forward) * norm_cdf(-d) + total_std * norm_pdf(d))


def bachelier_cash_digital_call(
    forward: float, strike: float, total_std: float, cash: float, discount: float = 1.0
) -> float:
    """Bachelier cash-or-nothing call (O2)."""
    d = (forward - strike) / total_std
    return discount * cash * norm_cdf(d)


def bachelier_asset_digital_call(
    forward: float, strike: float, total_std: float, discount: float = 1.0
) -> float:
    """Bachelier asset-or-nothing call (O2)."""
    d = (forward - strike) / total_std
    return discount * (forward * norm_cdf(d) + total_std * norm_pdf(d))


def bachelier_gap_call(
    forward: float,
    strike_trigger: float,
    strike_payoff: float,
    total_std: float,
    discount: float = 1.0,
) -> float:
    """Bachelier gap call paying (S - K_payoff) * 1_{S > K_trigger} (O2)."""
    d = (forward - strike_trigger) / total_std
    return discount * ((forward - strike_payoff) * norm_cdf(d) + total_std * norm_pdf(d))


def black_volga(
    forward: float, strike: float, sigma: float, maturity: float, discount: float = 1.0
) -> float:
    """Black volga d(vega)/d(sigma) = vega * d1 * d2 / sigma (O3)."""
    s = sigma * math.sqrt(maturity)
    d1 = math.log(forward / strike) / s + 0.5 * s
    d2 = d1 - s
    vega = discount * forward * norm_pdf(d1) * math.sqrt(maturity)
    return vega * d1 * d2 / sigma


def bachelier_volga(
    forward: float, strike: float, sigma: float, maturity: float, discount: float = 1.0
) -> float:
    """Bachelier volga d(vega)/d(sigma) = vega * d^2 / sigma (O3)."""
    s = sigma * math.sqrt(maturity)
    d = (forward - strike) / s
    vega = discount * norm_pdf(d) * math.sqrt(maturity)
    return vega * d * d / sigma


def bachelier_vanna(
    forward: float, strike: float, sigma: float, maturity: float, discount: float = 1.0
) -> float:
    """Discounted Bachelier forward vanna d(vega)/dF = -D * sqrt(T) * d * phi(d) / s (O4)."""
    s = sigma * math.sqrt(maturity)
    d = (forward - strike) / s
    return -discount * math.sqrt(maturity) * d * norm_pdf(d) / s


def student_t_pdf(x: float, nu: float) -> float:
    """Log-space Student-t density stable for arbitrarily large nu (M1)."""
    log_norm = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    log_kernel = -0.5 * (nu + 1.0) * math.log1p((x * x) / nu)
    return math.exp(log_norm + log_kernel)


def clayton_copula(u: float, v: float, theta: float) -> float:
    """Clayton copula clipping max(u^-theta + v^-theta - 1, 0) BEFORE exponentiation (C1)."""
    if u <= 0.0 or v <= 0.0:
        return 0.0
    if u >= 1.0:
        return v
    if v >= 1.0:
        return u
    base = u ** (-theta) + v ** (-theta) - 1.0
    if base <= 0.0:
        return 0.0
    return base ** (-1.0 / theta)


def frank_copula(u: float, v: float, theta: float) -> float:
    """Log-domain Frank copula stable for large |theta| (C3)."""
    if u <= 0.0 or v <= 0.0:
        return 0.0
    if u >= 1.0:
        return v
    if v >= 1.0:
        return u
    # Using -1/theta * log(1 + exp(log(1-e^{-theta u}) + log(1-e^{-theta v}) - log(1-e^{-theta})) * ...)
    # For theta > 0: C(u,v) = -1/theta * log(1 - (1 - e^{-theta u})(1 - e^{-theta v}) / (1 - e^{-theta})).
    def log1mexp(a: float) -> float:
        # log(1 - exp(-a)) for a > 0
        return math.log(-math.expm1(-a)) if a < math.log(2.0) else math.log1p(-math.exp(-a))

    if theta > 0.0:
        log_ratio = log1mexp(theta * u) + log1mexp(theta * v) - log1mexp(theta)
        # Since 1 - exp(log_ratio) can be very close to 0 when u,v near 1, use log1p(-exp(log_ratio))
        # or rewrite via complement: 1 - (1-e^{-tu})(1-e^{-tv})/(1-e^{-t}) = (e^{-tu}+e^{-tv}-e^{-t}-e^{-t(u+v)})/(1-e^{-t})
        # Use log-sum-exp for the numerator:
        a1 = -theta * u
        a2 = -theta * v
        m = max(a1, a2)
        num = math.exp(a1 - m) + math.exp(a2 - m) - math.exp(-theta - m) - math.exp(-theta * (u + v) - m)
        log_arg = m + math.log(num) - log1mexp(theta)
        return -log_arg / theta
    return -math.log1p(math.expm1(-theta * u) * math.expm1(-theta * v) / math.expm1(-theta)) / theta
