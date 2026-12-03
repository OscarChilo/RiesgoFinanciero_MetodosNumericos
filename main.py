"""Punto de entrada de la aplicación de Análisis de Riesgo Financiero (Versión D)."""

from __future__ import annotations

from pathlib import Path
from src.ui.app import launch_app


def main() -> None:
    """Lanza la GUI cargando el dataset de ejemplo por defecto si existe."""
    project_root = Path(__file__).resolve().parent
    default_dataset = project_root / "data" / "activo_tecnologico.csv"
    launch_app(default_csv=default_dataset if default_dataset.exists() else None)


if __name__ == "__main__":
    main()
