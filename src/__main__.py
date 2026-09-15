"""Entry point for ``python -m src`` and PyInstaller bundles."""

try:
    from .cli import main
except ImportError:
    from src.cli import main

main()
