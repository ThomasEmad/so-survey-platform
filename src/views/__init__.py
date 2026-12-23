"""Page modules. Each one renders a single section of the application."""
from . import (
    cleaning_view,
    dashboard,
    eda_view,
    explorer,
    export_view,
    modeling_view,
    preprocessing_view,
    visualization,
)

__all__ = [
    "dashboard",
    "explorer",
    "cleaning_view",
    "eda_view",
    "visualization",
    "modeling_view",
    "preprocessing_view",
    "export_view",
]
