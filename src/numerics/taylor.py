"""Módulo 2: Aproximaciones mediante Series de Taylor implementadas desde cero.

Incluye:
- Aproximación polinómica de Taylor para valoración de bonos (Duración y Convexidad de orden n).
- Aproximación de Taylor para un portafolio mixto no lineal (renta variable + renta fija).
- Aproximación de Taylor para el núcleo exponencial normal exp(-z^2 / 2).
- Aproximación genérica por diferencias finitas centradas para funciones arbitrarias.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class TaylorResult:
    """Resultado de una aproximación polinómica de Taylor.

    Attributes:
        order: Orden n del polinomio de Taylor.
        approximation: Valor o arreglo aproximado por el polinomio P_n(x).
        exact_value: Valor exacto f(x) para evaluación de error.
        absolute_error: |f(x) - P_n(x)|.
        relative_error: |f(x) - P_n(x)| / |f(x)| (0 si |f(x)| == 0).
        terms: Términos individuales del desarrollo [T_0, T_1, ..., T_n] (cuando es escalar).
    """

    order: int
    approximation: np.ndarray | float
    exact_value: np.ndarray | float
    absolute_error: np.ndarray | float
    relative_error: np.ndarray | float
    terms: np.ndarray | None = None


def _validate_order(order: int, max_order: int = 20) -> None:
    """Valida que el orden de Taylor sea un entero no negativo acotado."""
    if not isinstance(order, int) or order < 0 or order > max_order:
        raise ValueError(f"El orden de Taylor debe ser un entero entre 0 y {max_order}.")


def _compute_errors(exact: np.ndarray | float, approx: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Calcula error absoluto y error relativo evitando división por cero."""
    if np.isscalar(exact):
        abs_err = abs(float(exact) - float(approx))
        denom = abs(float(exact))
        rel_err = abs_err / denom if denom > 1e-15 else 0.0
        return abs_err, rel_err

    exact_arr = np.asarray(exact, dtype=float)
    approx_arr = np.asarray(approx, dtype=float)
    abs_err_arr = np.abs(exact_arr - approx_arr)
    rel_err_arr = np.zeros_like(abs_err_arr, dtype=float)
    mask = np.abs(exact_arr) > 1e-15
    rel_err_arr[mask] = abs_err_arr[mask] / np.abs(exact_arr[mask])
    return abs_err_arr, rel_err_arr


def taylor_bond_price(
    face_value: float,
    maturity: float,
    yield_base: float,
    delta_yield: np.ndarray | float,
    order: int = 2,
) -> TaylorResult:
    """Aproxima el precio de un bono cupón cero P(y) = F * exp(-T * y) mediante Taylor.

    Las derivadas exactas en y_0 son P^(k)(y_0) = F * (-T)^k * exp(-T * y_0), por lo que:
    P_n(y_0 + dy) = P(y_0) * sum_{k=0..n} ((-T * dy)^k / k!).
    Para n=1 corresponde a la aproximación lineal por Duración; para n=2 incluye Convexidad.

    Parámetros:
        face_value: Valor nominal F del bono (> 0).
        maturity: Plazo al vencimiento T en años (> 0).
        yield_base: Tasa de rendimiento base y_0 (en forma decimal, ej. 0.05).
        delta_yield: Variación de la tasa dy = y - y_0 (escalar o arreglo).
        order: Orden n de truncamiento de la serie de Taylor.

    Retorna:
        TaylorResult con aproximación, valor exacto y errores absoluto y relativo.

    Complejidad computacional:
        Tiempo: O(m * n), donde m es el número de puntos en delta_yield y n es el orden.
        Espacio: O(m) para el arreglo resultado.
    """
    if face_value <= 0.0 or maturity <= 0.0:
        raise ValueError("El valor nominal y el vencimiento deben ser positivos.")
    _validate_order(order)

    is_scalar = np.isscalar(delta_yield)
    dy_arr = np.asarray(delta_yield, dtype=float)
    base_price = face_value * math.exp(-maturity * yield_base)

    approx_arr = np.zeros_like(dy_arr, dtype=float)
    term_arr = np.full_like(dy_arr, base_price, dtype=float)
    scalar_terms = np.zeros(order + 1, dtype=float) if is_scalar else None

    for k in range(order + 1):
        if k > 0:
            term_arr = term_arr * (-maturity * dy_arr) / float(k)
        approx_arr = approx_arr + term_arr
        if scalar_terms is not None:
            scalar_terms[k] = float(term_arr)

    exact_arr = face_value * np.exp(-maturity * (yield_base + dy_arr))
    if is_scalar:
        approx_val = float(approx_arr)
        exact_val = float(exact_arr)
        abs_err, rel_err = _compute_errors(exact_val, approx_val)
        return TaylorResult(
            order=order,
            approximation=approx_val,
            exact_value=exact_val,
            absolute_error=abs_err,
            relative_error=rel_err,
            terms=scalar_terms,
        )

    abs_err, rel_err = _compute_errors(exact_arr, approx_arr)
    return TaylorResult(
        order=order,
        approximation=approx_arr,
        exact_value=exact_arr,
        absolute_error=abs_err,
        relative_error=rel_err,
    )


def taylor_portfolio_value(
    capital: float,
    equity_weight: float,
    beta: float,
    duration: float,
    delta_market: np.ndarray | float,
    order: int = 2,
) -> TaylorResult:
    """Evalúa el valor de un portafolio mixto (Renta Variable + Renta Fija) con Taylor.

    Modelo exacto ante un choque de mercado dr:
        V(dr) = V_0 * [ w_eq * exp(beta * dr) + (1 - w_eq) * exp(-D * dr) ]
    donde la parte variable depende exponencialmente de beta * dr y la renta fija
    tiene sensibilidad exponencial por duración D (tasa ligada al choque).

    Parámetros:
        capital: Capital inicial V_0 (> 0).
        equity_weight: Proporción invertida en renta variable w_eq en [0, 1].
        beta: Sensibilidad sistemática beta estimada por regresión.
        duration: Duración modificada D (> 0) de la componente de renta fija.
        delta_market: Choque de mercado dr (escalar o arreglo).
        order: Orden de la expansión de Taylor alrededor de dr = 0.

    Retorna:
        TaylorResult con valoración aproximada, exacta y errores de truncamiento.

    Complejidad computacional:
        Tiempo: O(m * n), donde m es el tamaño de delta_market y n el orden de Taylor.
        Espacio: O(m).
    """
    if capital <= 0.0:
        raise ValueError("El capital inicial debe ser positivo.")
    if not (0.0 <= equity_weight <= 1.0):
        raise ValueError("El peso en renta variable debe estar en [0, 1].")
    if duration < 0.0:
        raise ValueError("La duración debe ser no negativa.")
    _validate_order(order)

    is_scalar = np.isscalar(delta_market)
    dr_arr = np.asarray(delta_market, dtype=float)
    bond_weight = 1.0 - equity_weight

    approx_arr = np.zeros_like(dr_arr, dtype=float)
    eq_term = np.full_like(dr_arr, capital * equity_weight, dtype=float)
    bond_term = np.full_like(dr_arr, capital * bond_weight, dtype=float)
    scalar_terms = np.zeros(order + 1, dtype=float) if is_scalar else None

    for k in range(order + 1):
        if k > 0:
            eq_term = eq_term * (beta * dr_arr) / float(k)
            bond_term = bond_term * (-duration * dr_arr) / float(k)
        step_term = eq_term + bond_term
        approx_arr = approx_arr + step_term
        if scalar_terms is not None:
            scalar_terms[k] = float(step_term)

    exact_arr = capital * (
        equity_weight * np.exp(beta * dr_arr) + bond_weight * np.exp(-duration * dr_arr)
    )

    if is_scalar:
        approx_val = float(approx_arr)
        exact_val = float(exact_arr)
        abs_err, rel_err = _compute_errors(exact_val, approx_val)
        return TaylorResult(
            order=order,
            approximation=approx_val,
            exact_value=exact_val,
            absolute_error=abs_err,
            relative_error=rel_err,
            terms=scalar_terms,
        )

    abs_err, rel_err = _compute_errors(exact_arr, approx_arr)
    return TaylorResult(
        order=order,
        approximation=approx_arr,
        exact_value=exact_arr,
        absolute_error=abs_err,
        relative_error=rel_err,
    )


def taylor_normal_kernel(z: np.ndarray | float, num_terms: int = 6) -> TaylorResult:
    """Aproxima el núcleo gaussiano exp(-z^2 / 2) mediante serie de Maclaurin.

    Expansión: sum_{k=0}^{num_terms-1} ((-z^2 / 2)^k / k!).

    Parámetros:
        z: Variable normalizada z = (x - mu) / sigma (escalar o arreglo).
        num_terms: Número de términos de la serie (>= 1).

    Retorna:
        TaylorResult comparando la serie de Taylor truncada vs exp(-z^2 / 2).

    Complejidad computacional:
        Tiempo: O(m * num_terms), donde m es el número de puntos en z.
        Espacio: O(m).
    """
    if not isinstance(num_terms, int) or num_terms < 1 or num_terms > 30:
        raise ValueError("num_terms debe ser un entero entre 1 y 30.")

    is_scalar = np.isscalar(z)
    z_arr = np.asarray(z, dtype=float)
    u = -0.5 * (z_arr * z_arr)

    approx_arr = np.zeros_like(z_arr, dtype=float)
    term_arr = np.ones_like(z_arr, dtype=float)
    for k in range(num_terms):
        if k > 0:
            term_arr = term_arr * u / float(k)
        approx_arr = approx_arr + term_arr

    exact_arr = np.exp(u)
    if is_scalar:
        approx_val = float(approx_arr)
        exact_val = float(exact_arr)
        abs_err, rel_err = _compute_errors(exact_val, approx_val)
        return TaylorResult(
            order=2 * (num_terms - 1),
            approximation=approx_val,
            exact_value=exact_val,
            absolute_error=abs_err,
            relative_error=rel_err,
        )

    abs_err, rel_err = _compute_errors(exact_arr, approx_arr)
    return TaylorResult(
        order=2 * (num_terms - 1),
        approximation=approx_arr,
        exact_value=exact_arr,
        absolute_error=abs_err,
        relative_error=rel_err,
    )


def taylor_numerical(
    func: Callable[[float], float],
    x0: float,
    x: np.ndarray | float,
    order: int = 2,
    h: float = 1e-3,
) -> TaylorResult:
    """Aproxima una función arbitraria f(x) alrededor de x0 con derivadas por diferencias finitas.

    Soporta órdenes 0 a 4 mediante diferencias finitas centradas de paso h.

    Parámetros:
        func: Función escalar continua f(x).
        x0: Punto de expansión.
        x: Punto(s) donde evaluar la aproximación.
        order: Orden de Taylor entre 0 y 4.
        h: Paso para las diferencias finitas (> 0).

    Retorna:
        TaylorResult con aproximación, valor exacto y errores.

    Complejidad computacional:
        Tiempo: O(1) evaluaciones de func para estimar derivadas + O(m * order) para evaluar el polinomio.
        Espacio: O(m).
    """
    if not isinstance(order, int) or order < 0 or order > 4:
        raise ValueError("El orden numérico por diferencias finitas soporta valores entre 0 y 4.")
    if h <= 0.0:
        raise ValueError("El paso h debe ser positivo.")

    f0 = float(func(x0))
    derivs = [f0]
    if order >= 1:
        f_p1 = float(func(x0 + h))
        f_m1 = float(func(x0 - h))
        derivs.append((f_p1 - f_m1) / (2.0 * h))
    if order >= 2:
        derivs.append((f_p1 - 2.0 * f0 + f_m1) / (h * h))
    if order >= 3:
        f_p2 = float(func(x0 + 2.0 * h))
        f_m2 = float(func(x0 - 2.0 * h))
        derivs.append((f_p2 - 2.0 * f_p1 + 2.0 * f_m1 - f_m2) / (2.0 * (h ** 3)))
    if order >= 4:
        derivs.append((f_p2 - 4.0 * f_p1 + 6.0 * f0 - 4.0 * f_m1 + f_m2) / (h ** 4))

    is_scalar = np.isscalar(x)
    x_arr = np.asarray(x, dtype=float)
    dx = x_arr - x0

    approx_arr = np.zeros_like(dx, dtype=float)
    dx_pow = np.ones_like(dx, dtype=float)
    fact = 1.0
    for k in range(order + 1):
        if k > 0:
            dx_pow = dx_pow * dx
            fact *= float(k)
        approx_arr = approx_arr + (derivs[k] / fact) * dx_pow

    if is_scalar:
        exact_val = float(func(float(x_arr)))
        approx_val = float(approx_arr)
        abs_err, rel_err = _compute_errors(exact_val, approx_val)
        return TaylorResult(order, approx_val, exact_val, abs_err, rel_err)

    exact_arr = np.array([float(func(float(val))) for val in x_arr], dtype=float)
    abs_err, rel_err = _compute_errors(exact_arr, approx_arr)
    return TaylorResult(order, approx_arr, exact_arr, abs_err, rel_err)
