"""GUI interactiva en Tkinter + Matplotlib para Análisis de Riesgo Financiero (Versión D)."""

from __future__ import annotations

import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from src.models.financial_risk import (
    MarketDataset,
    PipelineAnalysisResult,
    RiskScenarioConfig,
    export_analysis_csv,
    load_market_csv,
    run_risk_pipeline,
)


class FinancialRiskApp:
    """Ventana principal de la aplicación con pipeline Regresión -> Taylor -> Integración."""

    def __init__(self, root: tk.Tk, default_csv: Path | None = None) -> None:
        self.root = root
        self.root.title("Analizador de Riesgo Financiero — Métodos Numéricos (Versión D)")
        self.root.geometry("1320x820")
        self.root.minsize(1100, 720)

        self.dataset: MarketDataset | None = None
        self.last_result: PipelineAnalysisResult | None = None
        self.current_csv_path: Path | None = None

        self._build_variables()
        self._build_layout()

        if default_csv is not None and default_csv.exists():
            self._load_csv_file(default_csv)

    def _build_variables(self) -> None:
        self.var_file = tk.StringVar(value="Ningún archivo cargado")
        self.var_capital = tk.StringVar(value="100000")
        self.var_horizon = tk.StringVar(value="10")
        self.var_subintervals = tk.StringVar(value="400")
        self.var_reg_degree = tk.StringVar(value="2")
        self.var_loss_thresh = tk.StringVar(value="5.0")

        # Sliders de escenarios
        self.var_eq_weight = tk.DoubleVar(value=65.0)
        self.var_duration = tk.DoubleVar(value=5.0)
        self.var_vol_mult = tk.DoubleVar(value=1.0)
        self.var_shock_pct = tk.DoubleVar(value=-5.0)
        self.var_taylor_order = tk.IntVar(value=2)
        self.var_confidence = tk.DoubleVar(value=95.0)

        # Indicadores clave
        self.kpi_beta = tk.StringVar(value="-")
        self.kpi_vol = tk.StringVar(value="-")
        self.kpi_taylor = tk.StringVar(value="-")
        self.kpi_var = tk.StringVar(value="-")
        self.kpi_cvar = tk.StringVar(value="-")
        self.kpi_prob = tk.StringVar(value="-")
        self.var_status = tk.StringVar(value="Listo — Cargue un archivo CSV para iniciar.")

    def _build_layout(self) -> None:
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Panel izquierdo: controles
        left_frame = ttk.Frame(main_pane, width=360)
        main_pane.add(left_frame, weight=0)

        # Panel derecho: gráficas + KPIs
        right_frame = ttk.Frame(main_pane)
        main_pane.add(right_frame, weight=1)

        self._build_left_controls(left_frame)
        self._build_right_workspace(right_frame)

        status_bar = ttk.Label(self.root, textvariable=self.var_status, relief=tk.SUNKEN, anchor=tk.W, padding=(8, 3))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _build_left_controls(self, parent: ttk.Frame) -> None:
        # 1. Entrada de datos
        file_box = ttk.LabelFrame(parent, text="1. Datos Históricos (CSV)", padding=8)
        file_box.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(file_box, textvariable=self.var_file, wraplength=320).pack(anchor=tk.W, pady=(0, 6))
        ttk.Button(file_box, text="Cargar archivo CSV...", command=self._on_browse_csv).pack(fill=tk.X)

        # 2. Parámetros numéricos
        param_box = ttk.LabelFrame(parent, text="2. Parámetros de Entrada", padding=8)
        param_box.pack(fill=tk.X, pady=(0, 8))

        entries = [
            ("Capital inicial ($):", self.var_capital),
            ("Horizonte (días):", self.var_horizon),
            ("Subintervalos n (par):", self.var_subintervals),
            ("Grado regresión (1-4):", self.var_reg_degree),
            ("Umbral de pérdida (%):", self.var_loss_thresh),
        ]
        for row_idx, (label_text, var) in enumerate(entries):
            ttk.Label(param_box, text=label_text).grid(row=row_idx, column=0, sticky=tk.W, pady=3)
            ttk.Entry(param_box, textvariable=var, width=14).grid(row=row_idx, column=1, sticky=tk.E, pady=3)
        param_box.columnconfigure(1, weight=1)

        # 3. Sliders de escenarios
        slider_box = ttk.LabelFrame(parent, text="3. Control de Escenarios (Tiempo Real)", padding=8)
        slider_box.pack(fill=tk.X, pady=(0, 8))

        self._add_slider(slider_box, "Peso Renta Variable (%)", self.var_eq_weight, 0, 100, 1, "{:.0f}%")
        self._add_slider(slider_box, "Duración Bono (años)", self.var_duration, 1.0, 12.0, 0.5, "{:.1f}")
        self._add_slider(slider_box, "Estrés Volatilidad (x)", self.var_vol_mult, 0.5, 2.5, 0.1, "{:.1f}x")
        self._add_slider(slider_box, "Choque de Mercado (%)", self.var_shock_pct, -15.0, 15.0, 0.5, "{:+.1f}%")
        self._add_slider(slider_box, "Orden de Taylor (k)", self.var_taylor_order, 1, 5, 1, "{:.0f}")
        self._add_slider(slider_box, "Confianza VaR (%)", self.var_confidence, 90.0, 99.0, 0.5, "{:.1f}%")

        # 4. Acciones y exportación
        action_box = ttk.LabelFrame(parent, text="4. Ejecución y Exportación", padding=8)
        action_box.pack(fill=tk.X)

        ttk.Button(action_box, text="Recalcular Pipeline", command=self._run_simulation).pack(fill=tk.X, pady=(0, 5))
        ttk.Button(action_box, text="Exportar Tabla Numérica (CSV)", command=self._on_export_csv).pack(fill=tk.X, pady=(0, 5))
        ttk.Button(action_box, text="Exportar Gráfica Actual (PNG)", command=self._on_export_png).pack(fill=tk.X, pady=(0, 5))
        ttk.Button(action_box, text="Exportar Todas las Gráficas (PNG)", command=self._on_export_all_png).pack(fill=tk.X)

    def _add_slider(
        self,
        parent: ttk.Frame,
        label: str,
        variable: tk.Variable,
        from_: float,
        to: float,
        step: float,
        fmt: str,
    ) -> None:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=2)

        val_lbl = ttk.Label(row, width=7, anchor=tk.E)
        val_lbl.pack(side=tk.RIGHT)
        ttk.Label(row, text=label).pack(side=tk.LEFT)

        def _update_label(*_: object) -> None:
            val_lbl.config(text=fmt.format(float(variable.get())))

        def _on_scale(raw_val: str) -> None:
            snapped = round(float(raw_val) / step) * step
            if isinstance(variable, tk.IntVar):
                variable.set(int(round(snapped)))
            else:
                variable.set(round(snapped, 4))
            _update_label()
            if self.dataset is not None:
                self._run_simulation(silent_errors=True)

        scale = ttk.Scale(parent, from_=from_, to=to, orient=tk.HORIZONTAL, command=_on_scale)
        scale.set(float(variable.get()))
        scale.pack(fill=tk.X, pady=(0, 4))
        _update_label()

    def _build_right_workspace(self, parent: ttk.Frame) -> None:
        # Barra superior de KPIs
        kpi_frame = ttk.LabelFrame(parent, text="Indicadores Clave del Pipeline", padding=8)
        kpi_frame.pack(fill=tk.X, pady=(0, 8))

        kpis = [
            ("Beta CAPM (Regresión):", self.kpi_beta),
            ("Volatilidad Diaria:", self.kpi_vol),
            ("Error Taylor (Choque):", self.kpi_taylor),
            ("VaR (Valor en Riesgo):", self.kpi_var),
            ("CVaR (Expected Shortfall):", self.kpi_cvar),
            ("Prob. Exceder Umbral:", self.kpi_prob),
        ]
        for idx, (title, var) in enumerate(kpis):
            col = idx % 3
            row = (idx // 3) * 2
            ttk.Label(kpi_frame, text=title, font=("Segoe UI", 9, "bold")).grid(row=row, column=col, sticky=tk.W, padx=8)
            ttk.Label(kpi_frame, textvariable=var, font=("Segoe UI", 10)).grid(row=row + 1, column=col, sticky=tk.W, padx=8, pady=(0, 4))
            kpi_frame.columnconfigure(col, weight=1)

        # Notebook con pestañas
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.figures: dict[str, Figure] = {}
        self.canvases: dict[str, FigureCanvasTkAgg] = {}

        tabs = [
            ("regresion", "1. Regresión (CAPM y Tendencia)"),
            ("taylor", "2. Series de Taylor (Sensibilidad)"),
            ("integracion", "3. Integración (VaR / CVaR)"),
        ]
        for key, title in tabs:
            tab_frame = ttk.Frame(self.notebook)
            self.notebook.add(tab_frame, text=title)
            fig = Figure(figsize=(8.2, 5.2), dpi=100)
            canvas = FigureCanvasTkAgg(fig, master=tab_frame)
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self.figures[key] = fig
            self.canvases[key] = canvas

        # Pestaña 4: Resumen numérico y convergencia
        table_tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(table_tab, text="4. Convergencia y Resumen")
        self.summary_text = tk.Text(table_tab, font=("Consolas", 10), wrap=tk.NONE, state=tk.DISABLED)
        self.summary_text.pack(fill=tk.BOTH, expand=True)

    def _on_browse_csv(self) -> None:
        selected = filedialog.askopenfilename(
            title="Seleccionar dataset histórico CSV",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")],
        )
        if selected:
            self._load_csv_file(Path(selected))

    def _load_csv_file(self, path: Path) -> None:
        try:
            dataset = load_market_csv(path)
        except Exception as exc:
            messagebox.showerror("Error al cargar CSV", str(exc))
            return

        self.dataset = dataset
        self.current_csv_path = path
        self.var_file.set(f"{path.name} ({len(dataset.dates)} días)")
        self._run_simulation()

    def _read_config(self) -> RiskScenarioConfig:
        capital = float(self.var_capital.get())
        horizon = int(self.var_horizon.get())
        subintervals = int(self.var_subintervals.get())
        reg_degree = int(self.var_reg_degree.get())
        loss_thresh_pct = float(self.var_loss_thresh.get()) / 100.0

        return RiskScenarioConfig(
            capital=capital,
            equity_weight=float(self.var_eq_weight.get()) / 100.0,
            bond_duration=float(self.var_duration.get()),
            confidence_level=float(self.var_confidence.get()) / 100.0,
            horizon_days=horizon,
            volatility_multiplier=float(self.var_vol_mult.get()),
            market_shock=float(self.var_shock_pct.get()) / 100.0,
            loss_threshold_pct=loss_thresh_pct,
            taylor_order=int(self.var_taylor_order.get()),
            regression_degree=reg_degree,
            integration_subintervals=subintervals,
        )

    def _run_simulation(self, silent_errors: bool = False) -> None:
        if self.dataset is None:
            if not silent_errors:
                messagebox.showwarning("Sin datos", "Primero cargue un archivo CSV válido.")
            return
        t0 = time.perf_counter()
        try:
            cfg = self._read_config()
            result = run_risk_pipeline(self.dataset, cfg)
        except Exception as exc:
            self.var_status.set(f"Error de validación: {exc}")
            if not silent_errors:
                messagebox.showerror("Error en parámetros o cálculo", str(exc))
            return

        self.last_result = result
        self._update_kpis(result)
        self._draw_regression_tab(result)
        self._draw_taylor_tab(result)
        self._draw_integration_tab(result)
        self._update_summary_tab(result)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.var_status.set(
            f"Pipeline actualizado en {elapsed_ms:.1f} ms | n={cfg.integration_subintervals}, "
            f"Taylor k={cfg.taylor_order}, Confianza={cfg.confidence_level*100:.1f}%"
        )

    def _update_kpis(self, res: PipelineAnalysisResult) -> None:
        self.kpi_beta.set(f"{res.beta:.4f}  (R²={res.capm_regression.r_squared:.3f})")
        self.kpi_vol.set(f"{res.sigma_daily * 100:.3f}%  (Horizonte: {res.sigma_horizon * 100:.2f}%)")
        t_err = float(res.taylor_at_shock.absolute_error)
        t_rel = float(res.taylor_at_shock.relative_error) * 100.0
        self.kpi_taylor.set(f"${t_err:,.2f}  ({t_rel:.4f}%)")
        self.kpi_var.set(f"${res.var_amount:,.2f}  ({res.var_return * 100:.2f}%)")
        self.kpi_cvar.set(f"${res.cvar_amount:,.2f}  ({res.cvar_return * 100:.2f}%)")
        self.kpi_prob.set(f"{res.exceedance_probability * 100:.2f}%")

    def _draw_regression_tab(self, res: PipelineAnalysisResult) -> None:
        fig = self.figures["regresion"]
        fig.clear()
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)

        rm = res.dataset.market_returns * 100.0
        ra = res.dataset.asset_returns * 100.0
        pred_ra = res.capm_regression.predictions * 100.0

        ax1.scatter(rm, ra, s=18, alpha=0.7, label="Retornos diarios")
        order_idx = rm.argsort()
        ax1.plot(rm[order_idx], pred_ra[order_idx], color="crimson", linewidth=2, label=f"CAPM (β={res.beta:.2f})")
        ax1.set_title(f"Regresión Lineal CAPM (R² = {res.capm_regression.r_squared:.3f})")
        ax1.set_xlabel("Retorno del Mercado (%)")
        ax1.set_ylabel("Retorno del Activo (%)")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        days = list(range(res.dataset.asset_prices.size))
        ax2.plot(days, res.dataset.asset_prices, label="Precio histórico", color="navy")
        ax2.plot(
            days,
            res.trend_regression.predictions,
            linestyle="--",
            color="darkorange",
            linewidth=2,
            label=f"Tendencia Pol. Grado {res.config.regression_degree}",
        )
        ax2.set_title(f"Ajuste Polinómico (RMSE = {res.trend_regression.rmse:.2f})")
        ax2.set_xlabel("Días de negociación")
        ax2.set_ylabel("Precio ($)")
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        fig.tight_layout()
        self.canvases["regresion"].draw()

    def _draw_taylor_tab(self, res: PipelineAnalysisResult) -> None:
        fig = self.figures["taylor"]
        fig.clear()
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)

        shocks_pct = res.shock_grid * 100.0
        ax1.plot(shocks_pct, res.taylor_curve.exact_value, label="Valoración Exacta V(Δr)", color="navy", linewidth=2)
        ax1.plot(
            shocks_pct,
            res.taylor_curve.approximation,
            linestyle="--",
            color="crimson",
            linewidth=2,
            label=f"Taylor Orden {res.config.taylor_order}",
        )
        ax1.axvline(res.config.market_shock * 100.0, color="gray", linestyle=":", label="Choque actual")
        ax1.set_title("Sensibilidad del Portafolio (Exacto vs. Taylor)")
        ax1.set_xlabel("Choque de Mercado Δr (%)")
        ax1.set_ylabel("Valor del Portafolio ($)")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        orders = [row[0] for row in res.taylor_order_errors]
        abs_errs = [max(row[2], 1e-12) for row in res.taylor_order_errors]
        ax2.semilogy(orders, abs_errs, marker="o", color="teal", linewidth=2)
        ax2.set_title(f"Error de Truncamiento en Choque {res.config.market_shock * 100:+.1f}%")
        ax2.set_xlabel("Orden del Polinomio de Taylor (k)")
        ax2.set_ylabel("Error Absoluto ($) [escala log]")
        ax2.set_xticks(orders)
        ax2.grid(True, which="both", alpha=0.3)

        fig.tight_layout()
        self.canvases["taylor"].draw()

    def _draw_integration_tab(self, res: PipelineAnalysisResult) -> None:
        fig = self.figures["integracion"]
        fig.clear()
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)

        r_pct = res.return_grid * 100.0
        ax1.plot(r_pct, res.pdf_values, color="navy", linewidth=2, label="Densidad f(r)")
        var_cut = -res.var_return * 100.0
        mask = r_pct <= var_cut
        ax1.fill_between(r_pct[mask], res.pdf_values[mask], color="crimson", alpha=0.4, label=f"Cola VaR ({res.config.confidence_level*100:.1f}%)")
        ax1.axvline(var_cut, color="crimson", linestyle="--", linewidth=1.5, label=f"VaR = {var_cut:.2f}%")
        ax1.axvline(-res.config.loss_threshold_pct * 100.0, color="darkorange", linestyle=":", linewidth=1.5, label=f"Umbral = -{res.config.loss_threshold_pct*100:.1f}%")
        ax1.set_title(f"Distribución a {res.config.horizon_days} días (Área Simpson={res.total_area_simpson:.6f})")
        ax1.set_xlabel("Retorno del Portafolio (%)")
        ax1.set_ylabel("Densidad de Probabilidad")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8)

        ax2.plot(r_pct, res.cdf_values * 100.0, color="darkgreen", linewidth=2, label="CDF F(r)")
        ax2.axhline((1.0 - res.config.confidence_level) * 100.0, color="crimson", linestyle="--", label="Nivel α = 1 - Confianza")
        ax2.axvline(var_cut, color="crimson", linestyle=":")
        ax2.set_title("Probabilidad Acumulada por Integración")
        ax2.set_xlabel("Retorno del Portafolio (%)")
        ax2.set_ylabel("Probabilidad Acumulada (%)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=8)

        fig.tight_layout()
        self.canvases["integracion"].draw()

    def _update_summary_tab(self, res: PipelineAnalysisResult) -> None:
        lines = [
            "=== RESUMEN DEL PIPELINE DE RIESGO FINANCIERO (VERSIÓN D) ===",
            f"Archivo: {self.var_file.get()}",
            "",
            "[ETAPA 1: REGRESIÓN POR MÍNIMOS CUADRADOS]",
            f"  Alpha diario (CAPM)     : {res.alpha_daily:.6f}",
            f"  Beta (CAPM)             : {res.beta:.6f}",
            f"  R^2 CAPM                : {res.capm_regression.r_squared:.6f}",
            f"  RMSE CAPM               : {res.capm_regression.rmse:.6f}",
            f"  Volatilidad diaria      : {res.sigma_daily * 100:.4f}%",
            f"  RMSE Tendencia (Grado {res.config.regression_degree}): {res.trend_regression.rmse:.4f}",
            "",
            "[ETAPA 2: SERIES DE TAYLOR (VALORACIÓN NO LINEAL)]",
            f"  Choque evaluado         : {res.config.market_shock * 100:+.2f}%",
            f"  Valor exacto V(dr)      : ${float(res.taylor_at_shock.exact_value):,.4f}",
            f"  Aprox. Taylor (k={res.config.taylor_order})     : ${float(res.taylor_at_shock.approximation):,.4f}",
            f"  Error absoluto          : ${float(res.taylor_at_shock.absolute_error):,.6f}",
            f"  Error relativo          : {float(res.taylor_at_shock.relative_error) * 100:.6f}%",
            "",
            "  Tabla de truncamiento por orden k:",
            "    Orden | Aprox. ($)       | Error Abs. ($) | Error Rel. (%)",
        ]
        for k, approx, aerr, rerr in res.taylor_order_errors:
            lines.append(f"      {k}   | {approx:16,.4f} | {aerr:14,.6f} | {rerr * 100:12.6f}%")

        lines.extend([
            "",
            "[ETAPA 3: INTEGRACIÓN NUMÉRICA (RIESGO VaR / CVaR)]",
            f"  Área total Trapecio     : {res.total_area_trapezoid:.10f}",
            f"  Área total Simpson 1/3  : {res.total_area_simpson:.10f}",
            f"  VaR ({res.config.confidence_level * 100:.1f}%, {res.config.horizon_days}d)       : ${res.var_amount:,.2f} ({res.var_return * 100:.3f}%)",
            f"  CVaR (Expected Shortfall): ${res.cvar_amount:,.2f} ({res.cvar_return * 100:.3f}%)",
            f"  P(Pérdida >= {res.config.loss_threshold_pct * 100:.1f}%)     : {res.exceedance_probability * 100:.4f}%",
            "",
            "  Estudio de convergencia (h, h/2, h/4, h/8):",
            "      n  |    Paso h   |  Trapecio     |  Simpson 1/3  | |Δ Trapecio|  | |Δ Simpson|",
        ])
        for row in res.convergence_rows:
            d_trap = f"{row.trapezoid_diff:.3e}" if row.trapezoid_diff is not None else "    -    "
            d_simp = f"{row.simpson_diff:.3e}" if row.simpson_diff is not None else "    -    "
            lines.append(
                f"    {row.subintervals:4d} | {row.step_size:11.6f} | {row.trapezoid_value:.9f} | {row.simpson_value:.9f} | {d_trap:13s} | {d_simp}"
            )

        self.summary_text.config(state=tk.NORMAL)
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert("1.0", "\n".join(lines))
        self.summary_text.config(state=tk.DISABLED)

    def _on_export_csv(self) -> None:
        if self.last_result is None:
            messagebox.showwarning("Sin resultados", "Ejecute el cálculo antes de exportar.")
            return
        save_path = filedialog.asksaveasfilename(
            title="Exportar resultados numéricos a CSV",
            defaultextension=".csv",
            filetypes=[("Archivo CSV", "*.csv")],
            initialfile="resultados_riesgo_version_d.csv",
        )
        if save_path:
            out = export_analysis_csv(self.last_result, save_path)
            messagebox.showinfo("Exportación completada", f"CSV guardado en:\n{out}")

    def _on_export_png(self) -> None:
        current_idx = self.notebook.index(self.notebook.select())
        tab_keys = ["regresion", "taylor", "integracion"]
        if current_idx >= len(tab_keys):
            messagebox.showinfo("Exportar gráfica", "Seleccione una de las pestañas gráficas (1, 2 o 3) para exportar PNG.")
            return
        key = tab_keys[current_idx]
        save_path = filedialog.asksaveasfilename(
            title="Guardar gráfica actual como PNG",
            defaultextension=".png",
            filetypes=[("Imagen PNG", "*.png")],
            initialfile=f"grafica_{key}.png",
        )
        if save_path:
            self.figures[key].savefig(save_path, dpi=200)
            self.var_status.set(f"Gráfica exportada: {save_path}")
            messagebox.showinfo("Gráfica guardada", f"Imagen PNG guardada en:\n{save_path}")

    def export_all_figures(self, output_dir: str | Path, dpi: int = 200) -> list[Path]:
        """Exporta las tres figuras del pipeline a archivos PNG en output_dir."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        for key, fig in self.figures.items():
            file_out = out_path / f"grafica_{key}.png"
            fig.savefig(file_out, dpi=dpi)
            saved.append(file_out)
        return saved

    def _on_export_all_png(self) -> None:
        if self.last_result is None:
            messagebox.showwarning("Sin resultados", "Ejecute el cálculo antes de exportar.")
            return
        selected_dir = filedialog.askdirectory(title="Seleccionar carpeta para exportar todas las gráficas")
        if selected_dir:
            saved = self.export_all_figures(selected_dir)
            self.var_status.set(f"Exportadas {len(saved)} gráficas PNG en {selected_dir}")
            messagebox.showinfo("Exportación completada", "Gráficas guardadas:\n" + "\n".join(str(p) for p in saved))


def launch_app(default_csv: Path | None = None) -> None:
    """Inicia la interfaz gráfica de usuario."""
    root = tk.Tk()
    FinancialRiskApp(root, default_csv=default_csv)
    root.mainloop()
