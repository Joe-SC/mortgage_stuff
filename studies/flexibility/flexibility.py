"""How long must you stay for buying to beat renting, and what does flexibility cost?

Run with: uv run python flexibility.py
"""
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rentbuy import Deal, Prior, draw, simulate

YEARS, N = 15, 20_000
deal = Deal(price=510_000, deposit_frac=0.25, mortgage_rate=0.04, fix_years=5)
paths = draw(Prior(), N, YEARS, seed=0)

fig, (ax_gap, ax_prob) = plt.subplots(1, 2, figsize=(12, 4.5))
print(f"Buyer needs {deal.upfront:,.0f} up front. Renter invests the same amount.\n")
print("Buy minus rent, median (thousands), and chance buying is ahead, by year of exit")
print("yield   " + "".join(f"{y:>7}" for y in range(1, YEARS + 1)))
for rent_yield in (0.035, 0.045, 0.055):
    owner, renter, _ = simulate(replace(deal, rent_yield=rent_yield), paths)
    gap = owner - renter
    median, prob = np.median(gap, axis=0) / 1000, (gap > 0).mean(axis=0) * 100
    print(f"{rent_yield:.1%} £k" + "".join(f"{m:>7.0f}" for m in median))
    print("      % " + "".join(f"{p:>7.0f}" for p in prob))
    label = f"rent = {rent_yield:.1%} of price"
    ax_gap.plot(range(1, YEARS + 1), median, marker="o", label=label)
    ax_gap.fill_between(range(1, YEARS + 1), *np.percentile(gap, [25, 75], axis=0) / 1000, alpha=0.12)
    ax_prob.plot(range(1, YEARS + 1), prob, marker="o", label=label)

ax_gap.axhline(0, color="black", lw=0.8)
ax_gap.set(title="Buy minus rent: median and middle half", xlabel="Years before moving", ylabel="£ thousands")
ax_prob.axhline(50, color="black", lw=0.8)
ax_prob.set(title="Chance buying is ahead", xlabel="Years before moving", ylabel="%", ylim=(0, 100))
ax_gap.legend()
fig.tight_layout()
fig.savefig(Path(__file__).with_name("flexibility.png"), dpi=120)
