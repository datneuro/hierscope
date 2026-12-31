"""Bayesian engine: posterior of a group effect with diagnostics, posterior predictive checks and
prior sensitivity, and the matching plots.

Needs R with brms and a Stan backend (see docs/python_guide.md).
On Windows with Rtools, set HIERSCOPE_TMPDIR to a folder whose path has no spaces.

    python examples/03_bayes.py
"""

import matplotlib.pyplot as plt

from hierscope import Design
from hierscope.plot import posterior_plot, ppc_plot, use_times
from hierscope.simulate import simulate_counts
from hierscope.stats import bayes_test

df = simulate_counts(n_units_per_group=3, n_subunits=6, log_rr=0.7, sd_unit=0.3, sd_subunit=0.4, rng=2)
d = Design(unit="unit", group="group", subunit="subunit", reference="A")
r = bayes_test(df, d, "count", family="poisson", seed=1)

print(r["method"])
print(f"log rate ratio {r['estimate']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}], pd = {r['pd']:.3f}")
print("rate ratio", r["ratio"])
print("diagnostics", r["diagnostics"])
print("flags", r["flags"] or "none")
print(r["sensitivity"])

use_times()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 3))
posterior_plot(r, ax=a1, xlabel="log rate ratio")
ppc_plot(r, ax=a2)
fig.tight_layout()
fig.savefig("example_bayes.png", dpi=150)
print("saved example_bayes.png")
