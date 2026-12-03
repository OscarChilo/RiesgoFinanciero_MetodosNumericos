"""Pipeline de Análisis de Riesgo Financiero (Versión D).

Conecta secuencialmente los tres módulos numéricos puros:
1. Regresión (Mínimos Cuadrados) -> Estima beta, retorno medio, volatilidad y tendencia.
2. Series de Taylor -> Aproxima valoración no lineal del portafolio y mide error de truncamiento.
3. Integración Numérica -> Calcula probabilidad acumulada, VaR, CVaR y convergencia.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from src.numerics.regression import (
    RegressionResult,
    linear_least_squares,
    polynomial_least_squares,
)
from src.numerics.taylor import (
    TaylorResult,
    taylor_portfolio_value,
)
from src.numerics.integration import (
    ConvergenceRow,
    trapezoidal_rule,
    simpson_one_third_rule,
    cumulative_integral_trapezoid,
    convergence_study,
)


@dataclass(frozen=True)
class MarketDataset:
    """Datos históricos validados de un activo y su índice de mercado."""

    dates: list[str]
    asset_prices: np.ndarray
    market_prices: np.ndarray
    asset_returns: np.ndarray
    market_returns: np.ndarray


@dataclass(frozen=True)
class RiskScenarioConfig:
    """Parámetros configurables de entrada y escenarios de estrés."""

    capital: float = 100_000.0
    equity_weight: float = 0.65
    bond_duration: float = 5.0
    confidence_level: float = 0.95
    horizon_days: int = 10
    volatility_multiplier: float = 1.0
    market_shock: float = -0.05
    loss_threshold_pct: float = 0.05
    taylor_order: int = 2
    regression_degree: int = 2
    integration_subintervals: int = 400


@dataclass(frozen=True)
class PipelineAnalysisResult:
    """Salida completa de las tres etapas del pipeline numérico."""

    dataset: MarketDataset
    config: RiskScenarioConfig
    # Etapa 1: Regresión
    capm_regression: RegressionResult
    trend_regression: RegressionResult
    alpha_daily: float
    beta: float
    mu_daily: float
    sigma_daily: float
    # Etapa 2: Taylor
    shock_grid: np.ndarray
    taylor_curve: TaylorResult
    taylor_at_shock: TaylorResult
    taylor_order_errors: list[tuple[int, float, float, float]]
    # Etapa 3: Integración
    mu_horizon: float
    sigma_horizon: float
    return_grid: np.ndarray
    pdf_values: np.ndarray
    cdf_values: np.ndarray
    total_area_trapezoid: float
    total_area_simpson: float
    var_return: float
    var_amount: float
    cvar_return: float
    cvar_amount: float
    exceedance_probability: float
    convergence_rows: list[ConvergenceRow]


def _pick_column(headers: list[str], candidates: tuple[str, ...]) -> int:
    """Busca el índice de una columna aceptando alias en español o inglés."""
    normalized = [h.strip().lower() for h in headers]
    for candidate in candidates:
        if candidate in normalized:
            return normalized.index(candidate)
    raise ValueError(f"Falta columna requerida. Se esperaba alguna de: {candidates}")


def load_market_csv(file_path: str | Path) -> MarketDataset:
    """Carga y valida un archivo CSV de precios históricos de activo e índice de mercado."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            headers = next(reader)
        except StopIteration as exc:
            raise ValueError("El archivo CSV está vacío.") from exc

        date_idx = _pick_column(headers, ("fecha", "date", "dia", "day"))
        asset_idx = _pick_column(headers, ("precio_activo", "asset_price", "activo", "close", "precio"))
        market_idx = _pick_column(headers, ("indice_mercado", "market_index", "mercado", "market"))

        dates: list[str] = []
        asset_list: list[float] = []
        market_list: list[float] = []

        for line_num, row in enumerate(reader, start=2):
            if not row or all(cell.strip() == "" for cell in row):
                continue
            if len(row) <= max(date_idx, asset_idx, market_idx):
                raise ValueError(f"Fila {line_num} incompleta en el CSV.")
            try:
                asset_val = float(row[asset_idx])
                market_val = float(row[market_idx])
            except ValueError as exc:
                raise ValueError(f"Valor numérico inválido en la fila {line_num}.") from exc

            if not (math.isfinite(asset_val) and math.isfinite(market_val)):
                raise ValueError(f"Valor NaN o infinito en la fila {line_num}.")
            if asset_val <= 0.0 or market_val <= 0.0:
                raise ValueError(f"Los precios deben ser positivos (fila {line_num}).")

            dates.append(row[date_idx].strip())
            asset_list.append(asset_val)
            market_list.append(market_val)

    if len(dates) < 10:
        raise ValueError("Se requieren al menos 10 registros válidos para calibrar el modelo.")

    asset_prices = np.array(asset_list, dtype=float)
    market_prices = np.array(market_list, dtype=float)

    asset_returns = np.log(asset_prices[1:] / asset_prices[:-1])
    market_returns = np.log(market_prices[1:] / market_prices[:-1])

    return MarketDataset(
        dates=dates,
        asset_prices=asset_prices,
        market_prices=market_prices,
        asset_returns=asset_returns,
        market_returns=market_returns,
    )


def _validate_config(config: RiskScenarioConfig) -> RiskScenarioConfig:
    """Valida parámetros de entrada del escenario financiero."""
    if config.capital <= 0.0:
        raise ValueError("El capital inicial debe ser mayor a 0.")
    if not (0.0 <= config.equity_weight <= 1.0):
        raise ValueError("El peso en renta variable debe estar entre 0 y 1.")
    if config.bond_duration < 0.0:
        raise ValueError("La duración del bono no puede ser negativa.")
    if not (0.50 < config.confidence_level < 0.999):
        raise ValueError("El nivel de confianza debe estar entre 0.50 y 0.999.")
    if config.horizon_days < 1:
        raise ValueError("El horizonte temporal en días debe ser >= 1.")
    if config.volatility_multiplier <= 0.0:
        raise ValueError("El multiplicador de volatilidad debe ser > 0.")
    if config.loss_threshold_pct <= 0.0 or config.loss_threshold_pct >= 1.0:
        raise ValueError("El umbral de pérdida debe estar en (0, 1).")
    if config.integration_subintervals < 20 or config.integration_subintervals % 2 != 0:
        raise ValueError("Los subintervalos de integración deben ser pares y >= 20.")
    return config


def _normal_pdf(x: float, mu: float, sigma: float) -> float:
    """Función de densidad normal N(mu, sigma^2)."""
    z = (x - mu) / sigma
    return math.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


def _find_quantile_from_cdf(grid: np.ndarray, cdf: np.ndarray, alpha: float) -> float:
    """Obtiene el cuantil x_alpha donde F(x_alpha) = alpha mediante interpolación lineal local."""
    if alpha <= cdf[0]:
        return float(grid[0])
    if alpha >= cdf[-1]:
        return float(grid[-1])
    for i in range(1, grid.size):
        if cdf[i] >= alpha:
            c0 = float(cdf[i - 1])
            c1 = float(cdf[i])
            if abs(c1 - c0) <= 1e-15:
                return float(grid[i])
            frac = (alpha - c0) / (c1 - c0)
            return float(grid[i - 1] + frac * (grid[i] - grid[i - 1]))
    return float(grid[-1])


def run_risk_pipeline(dataset: MarketDataset, config: RiskScenarioConfig) -> PipelineAnalysisResult:
    """Ejecuta el pipeline completo: Regresión -> Taylor -> Integración Numérica."""
    cfg = _validate_config(config)

    # --- ETAPA 1: REGRESIÓN (Mínimos Cuadrados) ---
    capm_reg = linear_least_squares(dataset.market_returns, dataset.asset_returns)
    alpha_daily = float(capm_reg.coefficients[0])
    beta = float(capm_reg.coefficients[1])

    days_axis = np.arange(dataset.asset_prices.size, dtype=float)
    trend_reg = polynomial_least_squares(days_axis, dataset.asset_prices, degree=cfg.regression_degree)

    n_ret = dataset.asset_returns.size
    mu_daily = float(np.sum(dataset.asset_returns)) / n_ret
    diff_ret = dataset.asset_returns - mu_daily
    sigma_daily = math.sqrt(float(np.sum(diff_ret * diff_ret)) / max(1, n_ret - 1))
    if sigma_daily <= 1e-12:
        raise ValueError("La volatilidad histórica es casi nula; no se puede modelar riesgo.")

    # --- ETAPA 2: SERIES DE TAYLOR ---
    shock_grid = np.linspace(-0.15, 0.15, 121)
    taylor_curve = taylor_portfolio_value(
        capital=cfg.capital,
        equity_weight=cfg.equity_weight,
        beta=beta,
        duration=cfg.bond_duration,
        delta_market=shock_grid,
        order=cfg.taylor_order,
    )
    taylor_at_shock = taylor_portfolio_value(
        capital=cfg.capital,
        equity_weight=cfg.equity_weight,
        beta=beta,
        duration=cfg.bond_duration,
        delta_market=cfg.market_shock,
        order=cfg.taylor_order,
    )

    taylor_order_errors: list[tuple[int, float, float, float]] = []
    for k in range(1, 6):
        res_k = taylor_portfolio_value(
            capital=cfg.capital,
            equity_weight=cfg.equity_weight,
            beta=beta,
            duration=cfg.bond_duration,
            delta_market=cfg.market_shock,
            order=k,
        )
        taylor_order_errors.append(
            (k, float(res_k.approximation), float(res_k.absolute_error), float(res_k.relative_error))
        )

    # --- ETAPA 3: INTEGRACIÓN NUMÉRICA ---
    # Volatilidad y retorno ajustados por horizonte T y factor de estrés
    mu_portfolio_daily = cfg.equity_weight * mu_daily
    sigma_portfolio_daily = max(1e-6, cfg.equity_weight * sigma_daily * cfg.volatility_multiplier)
    mu_horizon = mu_portfolio_daily * cfg.horizon_days
    sigma_horizon = sigma_portfolio_daily * math.sqrt(cfg.horizon_days)

    a = mu_horizon - 6.0 * sigma_horizon
    b = mu_horizon + 6.0 * sigma_horizon
    pdf_fn = lambda r: _normal_pdf(r, mu_horizon, sigma_horizon)

    trap_total = trapezoidal_rule(pdf_fn, a, b, cfg.integration_subintervals)
    simp_total = simpson_one_third_rule(pdf_fn, a, b, cfg.integration_subintervals)

    return_grid = np.linspace(a, b, cfg.integration_subintervals + 1)
    pdf_values = np.array([pdf_fn(float(r)) for r in return_grid], dtype=float)
    cdf_values = cumulative_integral_trapezoid(return_grid, pdf_values)

    tail_alpha = 1.0 - cfg.confidence_level
    q_alpha = _find_quantile_from_cdf(return_grid, cdf_values, tail_alpha)
    var_return = max(0.0, -q_alpha)
    var_amount = cfg.capital * var_return

    # CVaR (Expected Shortfall): (1/alpha) * integral_{a}^{q_alpha} (-r) * f(r) dr
    if q_alpha > a + 1e-12:
        cvar_integrand = lambda r: (-r) * pdf_fn(r)
        cvar_tail = simpson_one_third_rule(cvar_integrand, a, q_alpha, max(40, cfg.integration_subintervals // 2))
        cvar_return = max(var_return, cvar_tail.value / tail_alpha)
    else:
        cvar_return = var_return
    cvar_amount = cfg.capital * cvar_return

    # Probabilidad de exceder el umbral de pérdida: P(R <= -loss_threshold_pct)
    target_r = -cfg.loss_threshold_pct
    if target_r <= a:
        exceedance_prob = 0.0
    elif target_r >= b:
        exceedance_prob = 1.0
    else:
        exceed_res = simpson_one_third_rule(pdf_fn, a, target_r, max(40, cfg.integration_subintervals // 2))
        exceedance_prob = max(0.0, min(1.0, exceed_res.value))

    conv_rows = convergence_study(pdf_fn, a, b, base_n=40, levels=4)

    return PipelineAnalysisResult(
        dataset=dataset,
        config=cfg,
        capm_regression=capm_reg,
        trend_regression=trend_reg,
        alpha_daily=alpha_daily,
        beta=beta,
        mu_daily=mu_daily,
        sigma_daily=sigma_daily,
        shock_grid=shock_grid,
        taylor_curve=taylor_curve,
        taylor_at_shock=taylor_at_shock,
        taylor_order_errors=taylor_order_errors,
        mu_horizon=mu_horizon,
        sigma_horizon=sigma_horizon,
        return_grid=return_grid,
        pdf_values=pdf_values,
        cdf_values=cdf_values,
        total_area_trapezoid=trap_total.value,
        total_area_simpson=simp_total.value,
        var_return=var_return,
        var_amount=var_amount,
        cvar_return=cvar_return,
        cvar_amount=cvar_amount,
        exceedance_probability=exceedance_prob,
        convergence_rows=conv_rows,
    )


def export_analysis_csv(result: PipelineAnalysisResult, output_path: str | Path) -> Path:
    """Exporta la tabla numérica de densidad, distribución acumulada y errores de Taylor a CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["RESUMEN_PIPELINE", "Valor"])
        writer.writerow(["Beta_CAPM", f"{result.beta:.6f}"])
        writer.writerow(["Alpha_Diario", f"{result.alpha_daily:.6f}"])
        writer.writerow(["Volatilidad_Diaria", f"{result.sigma_daily:.6f}"])
        writer.writerow(["R2_Regresion_CAPM", f"{result.capm_regression.r_squared:.6f}"])
        writer.writerow(["RMSE_Tendencia", f"{result.trend_regression.rmse:.6f}"])
        writer.writerow(["Valor_Taylor_Choque", f"{float(result.taylor_at_shock.approximation):.4f}"])
        writer.writerow(["Error_Absoluto_Taylor", f"{float(result.taylor_at_shock.absolute_error):.6f}"])
        writer.writerow(["VaR_Porcentaje", f"{result.var_return * 100:.4f}%"])
        writer.writerow(["VaR_Monetario", f"{result.var_amount:.2f}"])
        writer.writerow(["CVaR_Monetario", f"{result.cvar_amount:.2f}"])
        writer.writerow(["Prob_Exceder_Umbral", f"{result.exceedance_probability * 100:.4f}%"])
        writer.writerow([])
        writer.writerow(["Retorno_Horizonte", "Densidad_f(r)", "Prob_Acumulada_F(r)"])
        for r_val, pdf_val, cdf_val in zip(result.return_grid, result.pdf_values, result.cdf_values):
            writer.writerow([f"{r_val:.6f}", f"{pdf_val:.6f}", f"{cdf_val:.6f}"])
    return out
