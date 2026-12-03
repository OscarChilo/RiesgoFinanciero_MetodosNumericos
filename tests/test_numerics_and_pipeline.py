"""Suite de QA para Métodos Numéricos y Pipeline Financiero (Versión D)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
import numpy as np

from src.numerics.regression import (
    solve_linear_system_gauss,
    linear_least_squares,
    polynomial_least_squares,
    evaluate_polynomial,
)
from src.numerics.taylor import (
    taylor_bond_price,
    taylor_portfolio_value,
    taylor_normal_kernel,
    taylor_numerical,
)
from src.numerics.integration import (
    trapezoidal_rule,
    simpson_one_third_rule,
    convergence_study,
)
from src.models.financial_risk import (
    RiskScenarioConfig,
    load_market_csv,
    run_risk_pipeline,
    export_analysis_csv,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestRegressionModule(unittest.TestCase):
    def test_gaussian_elimination_residual_near_zero(self) -> None:
        A = np.array([[2.0, 1.0, -1.0], [-3.0, -1.0, 2.0], [-2.0, 1.0, 2.0]])
        b = np.array([8.0, -11.0, -3.0])
        x = solve_linear_system_gauss(A, b)
        residual = np.max(np.abs(A @ x - b))
        self.assertLess(residual, 1e-12)
        np.testing.assert_allclose(x, np.array([2.0, 3.0, -1.0]), atol=1e-12)

    def test_singular_matrix_raises_error(self) -> None:
        A = np.array([[1.0, 2.0], [2.0, 4.0]])
        b = np.array([3.0, 6.0])
        with self.assertRaises(ValueError):
            solve_linear_system_gauss(A, b)

    def test_linear_and_polynomial_least_squares_exact_fit(self) -> None:
        x = np.linspace(-3.0, 3.0, 25)
        y_lin = 1.5 + 2.75 * x
        res_lin = linear_least_squares(x, y_lin)
        self.assertAlmostEqual(res_lin.coefficients[0], 1.5, places=10)
        self.assertAlmostEqual(res_lin.coefficients[1], 2.75, places=10)
        self.assertAlmostEqual(res_lin.r_squared, 1.0, places=10)

        y_quad = 3.0 - 1.2 * x + 0.5 * (x ** 2)
        res_quad = polynomial_least_squares(x, y_quad, degree=2)
        np.testing.assert_allclose(res_quad.coefficients, [3.0, -1.2, 0.5], atol=1e-10)
        self.assertLess(res_quad.rmse, 1e-10)
        self.assertAlmostEqual(float(evaluate_polynomial(res_quad.coefficients, 2.0)), 3.0 - 2.4 + 2.0, places=10)


class TestTaylorModule(unittest.TestCase):
    def test_taylor_bond_and_portfolio_error_decreases_with_order(self) -> None:
        err_1 = float(taylor_bond_price(1000.0, 5.0, 0.05, 0.02, order=1).absolute_error)
        err_2 = float(taylor_bond_price(1000.0, 5.0, 0.05, 0.02, order=2).absolute_error)
        err_4 = float(taylor_bond_price(1000.0, 5.0, 0.05, 0.02, order=4).absolute_error)
        self.assertGreater(err_1, err_2)
        self.assertGreater(err_2, err_4)
        self.assertLess(err_4, 1e-3)

        p1 = float(taylor_portfolio_value(100_000.0, 0.65, 1.2, 5.0, -0.05, order=1).absolute_error)
        p3 = float(taylor_portfolio_value(100_000.0, 0.65, 1.2, 5.0, -0.05, order=3).absolute_error)
        self.assertGreater(p1, p3)

    def test_taylor_normal_kernel_and_numerical_fd(self) -> None:
        k_res = taylor_normal_kernel(0.5, num_terms=8)
        self.assertLess(float(k_res.absolute_error), 1e-8)

        num_res = taylor_numerical(math.exp, 0.0, 0.1, order=4, h=1e-3)
        self.assertLess(float(num_res.absolute_error), 1e-6)


class TestIntegrationModule(unittest.TestCase):
    def test_trapezoid_and_simpson_accuracy(self) -> None:
        # Integral de x^3 en [0, 1] = 0.25 (Simpson es exacto hasta grado 3)
        f = lambda x: x ** 3
        trap = trapezoidal_rule(f, 0.0, 1.0, n=100)
        simp = simpson_one_third_rule(f, 0.0, 1.0, n=10)
        self.assertAlmostEqual(trap.value, 0.25, places=4)
        self.assertAlmostEqual(simp.value, 0.25, places=12)

    def test_convergence_study_gaussian_density(self) -> None:
        pdf = lambda z: math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        rows = convergence_study(pdf, -6.0, 6.0, base_n=20, levels=4)
        self.assertEqual(len(rows), 4)
        self.assertAlmostEqual(rows[-1].simpson_value, 1.0, places=7)
        self.assertLess(rows[-1].trapezoid_diff, rows[1].trapezoid_diff)


class TestPipelineEndToEnd(unittest.TestCase):
    def test_full_pipeline_and_csv_export(self) -> None:
        dataset = load_market_csv(PROJECT_ROOT / "data" / "activo_tecnologico.csv")
        cfg = RiskScenarioConfig(capital=100_000.0, confidence_level=0.95, horizon_days=10)
        result = run_risk_pipeline(dataset, cfg)

        self.assertGreater(result.beta, 0.5)
        self.assertAlmostEqual(result.total_area_simpson, 1.0, places=6)
        self.assertGreater(result.var_amount, 0.0)
        self.assertGreaterEqual(result.cvar_amount, result.var_amount)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_out = export_analysis_csv(result, Path(tmpdir) / "salida.csv")
            self.assertTrue(csv_out.exists())
            content = csv_out.read_text(encoding="utf-8")
            self.assertIn("Beta_CAPM", content)
            self.assertIn("VaR_Monetario", content)

    def test_edge_cases_corrupt_csv_and_invalid_params(self) -> None:
        with self.assertRaises(ValueError):
            load_market_csv(PROJECT_ROOT / "data" / "datos_corruptos_qa.csv")

        dataset = load_market_csv(PROJECT_ROOT / "data" / "activo_defensivo.csv")
        with self.assertRaises(ValueError):
            run_risk_pipeline(dataset, RiskScenarioConfig(capital=-500.0))
        with self.assertRaises(ValueError):
            run_risk_pipeline(dataset, RiskScenarioConfig(integration_subintervals=41))


if __name__ == "__main__":
    unittest.main()
