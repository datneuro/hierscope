"""Table entry: audit, recommend and test a nested count outcome, then plot it.

Runs on simulated data (5 donors per group, 6 fields per donor, no true effect), so the
example needs no download. Mixed models need R with lme4 (see docs/python_guide.md); the rest is Python.

    python examples/01_table_entry.py
"""

import numpy as np

from hierscope import Design, audit, power_table
from hierscope.simulate import simulate_counts
from hierscope.stats import naive_row_test, recommend, unit_level_test

df = simulate_counts(n_units_per_group=5, n_subunits=6, mu=5.0, sd_unit=0.4, sd_subunit=0.4, log_rr=0.0, rng=1)
d = Design(unit="unit", group="group", subunit="subunit", reference="A")

print(audit(df, d, "count"))                      # ICC, design effect, effective n, warnings
print(recommend(df, d, "count"))                  # model chosen from outcome type and design
print("fields as replicates:", naive_row_test(df, d, "count"))
print("donor-level t:", unit_level_test(df, d, "count", transform=np.log1p))

try:  # mixed models in R
    from hierscope.stats import bootstrap_test, fit
    print(fit(df, d, "count", family="poisson")[["term", "estimate", "p", "p_wald", "df_method"]])
    print(bootstrap_test(df, d, "count", family="poisson", nsim=199, seed=1))
except Exception as exc:  # R not installed
    print("R back-end not available:", exc)

print(power_table(icc_unit=0.3, icc_subunit=0.1, effect_sd=0.8, units=(3, 5, 8, 12), subunits=(4, 8, 16))
      .pivot_table(index="units", columns="subunits_per_unit", values="power").round(2))

try:
    import matplotlib.pyplot as plt

    from hierscope.plot import audit_plot, superplot, use_times
    use_times()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 3))
    superplot(df, d, "count", ax=a1, ylabel="count per field")
    audit_plot(audit(df, d, "count"), labels=["count"], ax=a2)
    fig.tight_layout()
    fig.savefig("example_table_entry.png", dpi=150)
    print("saved example_table_entry.png")
except ImportError:
    pass
