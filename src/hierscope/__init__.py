"""hierscope: design-aware quantification and inference for 3D confocal microscopy.

The package has two entry points:

* Image entry (A): raw stacks -> acquisition profile -> objects -> tidy tables.
* Table entry (B): any tidy table with design columns -> audit -> model fit -> planning.

Both entries share one :class:`~hierscope.design.Design` declaration
(group, experimental unit, optional subunit such as field of view).
"""

from .design import Design, DesignError
from .audit import audit, variance_components
from .fpr import icc_interval, predict_error_rates
from .plan import power_table, optimal_subunits

__all__ = [
    "Design",
    "DesignError",
    "audit",
    "variance_components",
    "icc_interval",
    "power_table",
    "predict_error_rates",
    "optimal_subunits",
]

__version__ = "0.1.9"
