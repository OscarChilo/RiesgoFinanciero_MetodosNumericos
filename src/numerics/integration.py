"""Módulo 3: Integración Numérica implementada desde cero.

Incluye:
- Regla del Trapecio Compuesto (orden de error O(h^2)).
- Regla de Simpson 1/3 Compuesto (orden de error O(h^4)).
- Integración acumulada para calcular funciones de distribución acumulada F(x) y cuantiles (VaR).
- Estudio automático de convergencia al reducir el tamaño de paso (h, h/2, h/4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class IntegrationResult:
    """Resultado de una integración numérica definida en [a, b].

    Attributes:
        method: Nombre del método ('trapezoid' o 'simpson_1_3').
        value: Valor aproximado de la integral.
        step_size: Tamaño de paso h = (b - a) / n.
        subintervals: Cantidad de subintervalos n.
    """

    method: str
    value: float
    step_size: float
    subintervals: int


@dataclass(frozen=True)
class ConvergenceRow:
    """Fila del estudio de convergencia para un tamaño de paso dado."""

    subintervals: int
    step_size: float
    trapezoid_value: float
    simpson_value: float
    trapezoid_diff: float | None
    simpson_diff: float | None


def _validate_interval(a: float, b: float, n: int) -> None:
    """Valida el intervalo [a, b] y el número de subintervalos n."""
    if not (np.isfinite(a) and np.isfinite(b)):
        raise ValueError("Los límites de integración deben ser finitos.")
    if a >= b:
        raise ValueError("El límite inferior 'a' debe ser estrictamente menor que 'b'.")
    if not isinstance(n, int) or n < 1:
        raise ValueError("El número de subintervalos 'n' debe ser un entero >= 1.")


def trapezoidal_rule(func: Callable[[float], float], a: float, b: float, n: int = 200) -> IntegrationResult:
    """Calcula la integral definida de func en [a, b] usando la Regla del Trapecio Compuesto.

    Fórmula: (h / 2) * [f(a) + 2 * sum_{i=1..n-1} f(x_i) + f(b)], con h = (b - a) / n.

    Parámetros:
        func: Función integrando f(x).
        a: Límite inferior de integración.
        b: Límite superior de integración.
        n: Número de subintervalos (>= 1).

    Retorna:
        IntegrationResult con el valor de la integral, paso h y subintervalos n.

    Complejidad computacional:
        Tiempo: O(n) evaluaciones de func.
        Espacio: O(1) adicional.
    """
    _validate_interval(a, b, n)
    h = (b - a) / float(n)
    total = 0.5 * (float(func(a)) + float(func(b)))
    for i in range(1, n):
        total += float(func(a + i * h))
    return IntegrationResult(
        method="trapezoid",
        value=total * h,
        step_size=h,
        subintervals=n,
    )


def simpson_one_third_rule(func: Callable[[float], float], a: float, b: float, n: int = 200) -> IntegrationResult:
    """Calcula la integral definida de func en [a, b] usando Simpson 1/3 Compuesto.

    Fórmula: (h / 3) * [f(a) + 4 * sum_{impares} f(x_i) + 2 * sum_{pares} f(x_i) + f(b)].
    Requiere un número par de subintervalos n.

    Parámetros:
        func: Función integrando f(x).
        a: Límite inferior de integración.
        b: Límite superior de integración.
        n: Número de subintervalos par (>= 2).

    Retorna:
        IntegrationResult con el valor de la integral, paso h y subintervalos n.

    Complejidad computacional:
        Tiempo: O(n) evaluaciones de func.
        Espacio: O(1) adicional.
    """
    _validate_interval(a, b, n)
    if n < 2 or n % 2 != 0:
        raise ValueError("La regla de Simpson 1/3 requiere un número par de subintervalos n >= 2.")

    h = (b - a) / float(n)
    sum_odd = 0.0
    sum_even = 0.0

    for i in range(1, n):
        fx = float(func(a + i * h))
        if i % 2 == 1:
            sum_odd += fx
        else:
            sum_even += fx

    integral = (h / 3.0) * (float(func(a)) + 4.0 * sum_odd + 2.0 * sum_even + float(func(b)))
    return IntegrationResult(
        method="simpson_1_3",
        value=integral,
        step_size=h,
        subintervals=n,
    )


def cumulative_integral_trapezoid(
    x_grid: np.ndarray,
    y_values: np.ndarray,
) -> np.ndarray:
    """Calcula la integral acumulada F(x_k) = integral_{x_0}^{x_k} y(t) dt por trapecios.

    Parámetros:
        x_grid: Malla ordenada estrictamente creciente de puntos x_0 < x_1 < ... < x_n.
        y_values: Valores del integrando f(x_k) en cada nodo.

    Retorna:
        Arreglo np.ndarray F con F[0] = 0 y F[k] igual al área acumulada hasta x_k.

    Complejidad computacional:
        Tiempo: O(n), donde n es la longitud de x_grid.
        Espacio: O(n) para el arreglo acumulado.
    """
    x_arr = np.asarray(x_grid, dtype=float)
    y_arr = np.asarray(y_values, dtype=float)
    if x_arr.ndim != 1 or x_arr.size != y_arr.size or x_arr.size < 2:
        raise ValueError("x_grid e y_values deben ser arreglos 1D del mismo tamaño (>= 2).")

    cdf = np.zeros(x_arr.size, dtype=float)
    for i in range(1, x_arr.size):
        dx = float(x_arr[i] - x_arr[i - 1])
        if dx <= 0.0:
            raise ValueError("x_grid debe ser estrictamente creciente.")
        cdf[i] = cdf[i - 1] + 0.5 * (float(y_arr[i - 1]) + float(y_arr[i])) * dx
    return cdf


def convergence_study(
    func: Callable[[float], float],
    a: float,
    b: float,
    base_n: int = 40,
    levels: int = 4,
) -> list[ConvergenceRow]:
    """Ejecuta un estudio de convergencia reduciendo el tamaño de paso (h, h/2, h/4, ...).

    Parámetros:
        func: Función integrando.
        a: Límite inferior.
        b: Límite superior.
        base_n: Subintervalos iniciales (si es impar, se ajusta al par siguiente).
        levels: Número de refinamientos por factor de 2 (>= 2).

    Retorna:
        Lista de ConvergenceRow comparando Trapecio Compuesto y Simpson 1/3.

    Complejidad computacional:
        Tiempo: O(base_n * 2^(levels - 1)).
        Espacio: O(levels).
    """
    if not isinstance(levels, int) or levels < 2:
        raise ValueError("Se requieren al menos 2 niveles para el estudio de convergencia.")
    n_start = base_n if base_n % 2 == 0 else base_n + 1
    if n_start < 2:
        n_start = 2

    rows: list[ConvergenceRow] = []
    prev_trap: float | None = None
    prev_simp: float | None = None

    for level in range(levels):
        n_curr = n_start * (2 ** level)
        trap_res = trapezoidal_rule(func, a, b, n_curr)
        simp_res = simpson_one_third_rule(func, a, b, n_curr)

        trap_diff = abs(trap_res.value - prev_trap) if prev_trap is not None else None
        simp_diff = abs(simp_res.value - prev_simp) if prev_simp is not None else None

        rows.append(
            ConvergenceRow(
                subintervals=n_curr,
                step_size=trap_res.step_size,
                trapezoid_value=trap_res.value,
                simpson_value=simp_res.value,
                trapezoid_diff=trap_diff,
                simpson_diff=simp_diff,
            )
        )
        prev_trap = trap_res.value
        prev_simp = simp_res.value

    return rows
