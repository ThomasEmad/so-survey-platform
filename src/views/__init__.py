"""Page modules. Each one renders a single section of the application."""
from . import (
    cleaning_view,
    dashboard,
    eda_view,
    explorer,
    export_view,
    preprocessing_view,
    visualization,
)

__all__ = [
    "dashboard",
    "explorer",
    "cleaning_view",
    "eda_view",
    "visualization",
    "preprocessing_view",
    "export_view",
]
