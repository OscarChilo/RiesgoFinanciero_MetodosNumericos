# Analizador de Riesgo Financiero (Versión D — Métodos Numéricos)

Proyecto Final de Laboratorio de Métodos Numéricos (**Versión D: Taylor + Regresión + Integración**).  
Todos los métodos numéricos están implementados **desde cero** en Python (`src/numerics/`), sin usar librerías de caja negra para resolver sistemas lineales, regresión, expansiones o cuadratura numérica.

## Arquitectura del Pipeline

1. **Módulo 1 — Regresión (`src/numerics/regression.py`)**:
   - Eliminación Gaussiana con pivoteo parcial (`solve_linear_system_gauss`).
   - Mínimos Cuadrados Lineales para modelo CAPM ($\alpha$, $\beta$, $R^2$, RMSE) y Regresión Polinómica de tendencia histórica.
2. **Módulo 2 — Series de Taylor (`src/numerics/taylor.py`)**:
   - Aproximación polinómica de Taylor de orden $k$ para valoración no lineal de portafolio mixto (`taylor_portfolio_value`), bonos (`taylor_bond_price`), núcleo gaussiano (`taylor_normal_kernel`) y diferencias finitas (`taylor_numerical`).
   - Cálculo exacto de error absoluto, error relativo y error de truncamiento por orden.
3. **Módulo 3 — Integración Numérica (`src/numerics/integration.py`)**:
   - Regla del Trapecio Compuesto y Regla de Simpson 1/3 Compuesto.
   - Distribución acumulada para estimación de **VaR (Value at Risk)**, **CVaR (Expected Shortfall)** y probabilidad de exceder un umbral de pérdida.
   - Estudio automático de convergencia reduciendo el paso ($h, h/2, h/4, h/8$).

## Estructura del Repositorio

```text
ProyectFinal_mn/
├── data/                # Datasets CSV de prueba y archivo corrupto para QA
├── src/
│   ├── numerics/        # Algoritmos numéricos puros (sin cajas negras)
│   ├── models/          # Pipeline secuencial financiero
│   └── ui/              # Interfaz gráfica en Tkinter + Matplotlib
├── tests/               # Pruebas unitarias, convergencia e integración
├── .gitignore           # Excluye documentos locales, PDF y caché de Python
├── main.py              # Punto de entrada de la aplicación
├── requirements.txt     # numpy, matplotlib
└── README.md
```

## Funcionalidades de la Interfaz (GUI)

* Carga y validación de series históricas en formato CSV.
* Simulación en tiempo real mediante *sliders* (peso en renta variable, duración del bono, estrés de volatilidad, choque de mercado, orden de Taylor y nivel de confianza).
* Visualización interactiva en 4 pestañas (Regresión CAPM/Tendencia, Series de Taylor y error de truncamiento, Integración VaR/CVaR y tabla de convergencia).
* Exportación de resultados numéricos a **CSV** y de gráficas en **PNG** (individual o lote).

## Instalación y Ejecución

```bash
pip install -r requirements.txt
python main.py
```

## Ejecución de Pruebas (QA)

```bash
python -m unittest discover -s tests -v
```
