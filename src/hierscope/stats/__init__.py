"""Design-aware statistical inference.

* :mod:`.engines` - pure-Python unit-level tests and hierarchical permutation;
* :mod:`.rbridge` - mixed models in R (lme4/lmerTest, glmmTMB, brms);
* :mod:`.recommend`, :mod:`.checked` - choose a model from the outcome type and the design.
"""

from .engines import naive_row_test, permutation_test, subunit_level_test, unit_level_test
from .multiple import adjust_pvalues, compare_by
from .recommend import Recommendation, infer_kind
from .checked import recommend
from .rbridge import RError, bayes_test, bootstrap_test, check_r, find_rscript, fit

__all__ = [
    "unit_level_test",
    "subunit_level_test",
    "naive_row_test",
    "permutation_test",
    "recommend",
    "infer_kind",
    "Recommendation",
    "fit",
    "bootstrap_test",
    "bayes_test",
    "find_rscript",
    "adjust_pvalues",
    "compare_by",
    "check_r",
    "RError",
]
