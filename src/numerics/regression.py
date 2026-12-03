"""Módulo 1: Regresión por Mínimos Cuadrados implementada desde cero.

Incluye:
- Resolución de sistemas lineales Ax = b mediante Eliminación Gaussiana con pivoteo parcial.
- Regresión lineal simple (Mínimos Cuadrados Ordinarios).
- Regresión polinómica de grado arbitrario mediante ecuaciones normales.
- Evaluación polinómica mediante el algoritmo de Horner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RegressionResult:
    """Resultado de un ajuste de regresión por mínimos cuadrados.

    Attributes:
        coefficients: Coeficientes [a_0, a_1, ..., a_d] del polinomio ajustado.
        predictions: Valores predichos y_hat para cada punto de entrada.
        residuals: Residuos (y - y_hat).
        r_squared: Coeficiente de determinación R^2.
        rmse: Raíz del error cuadrático medio (RMSE).
        residual_std: Desviación estándar muestral de los residuos.
    """

    coefficients: np.ndarray
    predictions: np.ndarray
    residuals: np.ndarray
    r_squared: float
    rmse: float
    residual_std: float


def _validate_xy(x: np.ndarray | list[float], y: np.ndarray | list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Valida que los vectores x e y sean finitos, unidimensionales y del mismo tamaño."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("Los arreglos 'x' e 'y' deben ser unidimensionales.")
    if x_arr.size != y_arr.size:
        raise ValueError("Los arreglos 'x' e 'y' deben tener la misma longitud.")
    if x_arr.size < 2:
        raise ValueError("Se requieren al menos 2 puntos para ajustar una regresión.")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("Los datos contienen valores NaN o infinitos.")
    return x_arr, y_arr


def solve_linear_system_gauss(
    A: np.ndarray | list[list[float]],
    b: np.ndarray | list[float],
    tol: float = 1e-12,
) -> np.ndarray:
    """Resuelve el sistema lineal Ax = b mediante Eliminación Gaussiana con pivoteo parcial.

    Parámetros:
        A: Matriz cuadrada de coeficientes de tamaño (n, n).
        b: Vector columna de términos independientes de tamaño (n,).
        tol: Tolerancia para detectar matrices singulares o casi singulares.

    Retorna:
        Vector solución x de tamaño (n,) como np.ndarray.

    Complejidad computacional:
        Tiempo: O(n^3) por la fase de eliminación hacia adelante y O(n^2) por sustitución regresiva.
        Espacio: O(n^2) para la matriz aumentada de trabajo.
    """
    A_mat = np.asarray(A, dtype=float)
    b_vec = np.asarray(b, dtype=float)

    if A_mat.ndim != 2 or A_mat.shape[0] != A_mat.shape[1]:
        raise ValueError("La matriz A debe ser cuadrada (n x n).")
    n = A_mat.shape[0]
    if n == 0 or b_vec.shape != (n,):
        raise ValueError("Las dimensiones de A y b no son compatibles.")
    if not (np.all(np.isfinite(A_mat)) and np.all(np.isfinite(b_vec))):
        raise ValueError("La matriz A o el vector b contienen valores no finitos.")

    # Copia de trabajo para no mutar entradas externas
    M = A_mat.copy()
    rhs = b_vec.copy()

    # Eliminación hacia adelante con pivoteo parcial
    for k in range(n - 1):
        pivot_row = k
        max_val = abs(M[k, k])
        for i in range(k + 1, n):
            val = abs(M[i, k])
            if val > max_val:
                max_val = val
                pivot_row = i

        if max_val <= tol:
            raise ValueError("La matriz del sistema es singular o está mal condicionada.")

        if pivot_row != k:
            M[[k, pivot_row]] = M[[pivot_row, k]]
            rhs[k], rhs[pivot_row] = rhs[pivot_row], rhs[k]

        pivot = M[k, k]
        for i in range(k + 1, n):
            factor = M[i, k] / pivot
            if factor != 0.0:
                M[i, k] = 0.0
                for j in range(k + 1, n):
                    M[i, j] -= factor * M[k, j]
                rhs[i] -= factor * rhs[k]

    if abs(M[n - 1, n - 1]) <= tol:
        raise ValueError("La matriz del sistema es singular o está mal condicionada.")

    # Sustitución regresiva
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        acc = rhs[i]
        for j in range(i + 1, n):
            acc -= M[i, j] * x[j]
        x[i] = acc / M[i, i]

    return x


def evaluate_polynomial(coefficients: np.ndarray | list[float], x: np.ndarray | float) -> np.ndarray | float:
    """Evalúa un polinomio p(x) = a_0 + a_1*x + ... + a_d*x^d usando el método de Horner.

    Parámetros:
        coefficients: Coeficientes ordenados desde el término independiente a_0 hasta a_d.
        x: Valor escalar o arreglo unidimensional donde evaluar el polinomio.

    Retorna:
        Valor escalar o arreglo np.ndarray con el polinomio evaluado.

    Complejidad computacional:
        Tiempo: O(m * d), donde m es el número de puntos en x y d es el grado del polinomio.
        Espacio: O(m) para el arreglo resultado.
    """
    coeffs = np.asarray(coefficients, dtype=float)
    if coeffs.ndim != 1 or coeffs.size == 0:
        raise ValueError("Los coeficientes deben formar un vector no vacío.")

    is_scalar = np.isscalar(x)
    x_arr = np.asarray(x, dtype=float)

    result = np.zeros_like(x_arr, dtype=float)
    for coeff in reversed(coeffs):
        result = result * x_arr + coeff

    return float(result) if is_scalar else result


def _compute_regression_metrics(y: np.ndarray, y_hat: np.ndarray, num_params: int) -> tuple[np.ndarray, float, float, float]:
    """Calcula residuos, R^2, RMSE y desviación estándar residual."""
    n = y.size
    residuals = y - y_hat
    sse = float(np.sum(residuals * residuals))
    y_mean = float(np.sum(y)) / n
    sst = float(np.sum((y - y_mean) ** 2))

    if sst > 0.0:
        r_squared = 1.0 - (sse / sst)
    else:
        r_squared = 1.0 if sse == 0.0 else 0.0

    rmse = math.sqrt(sse / n)
    dof = max(1, n - num_params)
    residual_std = math.sqrt(sse / dof)
    return residuals, r_squared, rmse, residual_std


def linear_least_squares(x: np.ndarray | list[float], y: np.ndarray | list[float]) -> RegressionResult:
    """Ajusta una recta y = b0 + b1*x mediante Mínimos Cuadrados Ordinarios (MCO).

    Parámetros:
        x: Variable independiente (por ejemplo, retornos del índice de mercado o tiempo).
        y: Variable dependiente (por ejemplo, retornos del activo o precio).

    Retorna:
        RegressionResult con [b0, b1], predicciones, residuos, R^2, RMSE y desviación residual.

    Complejidad computacional:
        Tiempo: O(N), donde N es la cantidad de observaciones.
        Espacio: O(N) para predicciones y residuos.
    """
    x_arr, y_arr = _validate_xy(x, y)
    n = x_arr.size

    sum_x = 0.0
    sum_y = 0.0
    for i in range(n):
        sum_x += float(x_arr[i])
        sum_y += float(y_arr[i])
    mean_x = sum_x / n
    mean_y = sum_y / n

    s_xx = 0.0
    s_xy = 0.0
    for i in range(n):
        dx = float(x_arr[i]) - mean_x
        dy = float(y_arr[i]) - mean_y
        s_xx += dx * dx
        s_xy += dx * dy

    if s_xx <= 1e-15:
        raise ValueError("La varianza de 'x' es cero; no se puede ajustar una regresión lineal.")

    b1 = s_xy / s_xx
    b0 = mean_y - b1 * mean_x
    coeffs = np.array([b0, b1], dtype=float)
    y_hat = b0 + b1 * x_arr

    residuals, r_squared, rmse, residual_std = _compute_regression_metrics(y_arr, y_hat, 2)
    return RegressionResult(
        coefficients=coeffs,
        predictions=y_hat,
        residuals=residuals,
        r_squared=r_squared,
        rmse=rmse,
        residual_std=residual_std,
    )


def polynomial_least_squares(
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
    degree: int = 2,
) -> RegressionResult:
    """Ajusta un polinomio de grado d mediante ecuaciones normales y Eliminación Gaussiana.

    Construye el sistema simétrico (X^T X) a = X^T y a partir de las sumas de potencias
    y lo resuelve con `solve_linear_system_gauss`.

    Parámetros:
        x: Arreglo unidimensional de valores de entrada.
        y: Arreglo unidimensional de valores observados.
        degree: Grado del polinomio (>= 1 y < len(x)).

    Retorna:
        RegressionResult con coeficientes [a_0, ..., a_d] y métricas de ajuste.

    Complejidad computacional:
        Tiempo: O(N * d + d^3), donde N es el número de datos y d el grado del polinomio.
        Espacio: O(N + d^2).
    """
    x_arr, y_arr = _validate_xy(x, y)
    if not isinstance(degree, int) or degree < 1:
        raise ValueError("El grado del polinomio debe ser un entero >= 1.")
    if x_arr.size <= degree:
        raise ValueError("Se requieren más observaciones que el grado del polinomio.")

    if degree == 1:
        return linear_least_squares(x_arr, y_arr)

    m = degree + 1
    n = x_arr.size

    # Precalcular sumas de potencias S_k = sum(x_i^k) para k = 0..2*degree
    power_sums = np.zeros(2 * degree + 1, dtype=float)
    rhs = np.zeros(m, dtype=float)

    for i in range(n):
        xi = float(x_arr[i])
        yi = float(y_arr[i])
        xp = 1.0
        for k in range(2 * degree + 1):
            power_sums[k] += xp
            if k < m:
                rhs[k] += xp * yi
            xp *= xi

    normal_matrix = np.zeros((m, m), dtype=float)
    for row in range(m):
        for col in range(m):
            normal_matrix[row, col] = power_sums[row + col]

    coeffs = solve_linear_system_gauss(normal_matrix, rhs)
    y_hat = np.asarray(evaluate_polynomial(coeffs, x_arr), dtype=float)
    residuals, r_squared, rmse, residual_std = _compute_regression_metrics(y_arr, y_hat, m)

    return RegressionResult(
        coefficients=coeffs,
        predictions=y_hat,
        residuals=residuals,
        r_squared=r_squared,
        rmse=rmse,
        residual_std=residual_std,
    )
