"""Módulos de métodos numéricos implementados desde cero."""

from .regression import (
    solve_linear_system_gauss,
    linear_least_squares,
    polynomial_least_squares,
    evaluate_polynomial,
)
from .taylor import (
    taylor_bond_price,
    taylor_portfolio_value,
    taylor_normal_kernel,
    taylor_numerical,
)
from .integration import (
    trapezoidal_rule,
    simpson_one_third_rule,
    cumulative_integral_trapezoid,
    convergence_study,
)

__all__ = [
    "solve_linear_system_gauss",
    "linear_least_squares",
    "polynomial_least_squares",
    "evaluate_polynomial",
    "taylor_bond_price",
    "taylor_portfolio_value",
    "taylor_normal_kernel",
    "taylor_numerical",
    "trapezoidal_rule",
    "simpson_one_third_rule",
    "cumulative_integral_trapezoid",
    "convergence_study",
]
