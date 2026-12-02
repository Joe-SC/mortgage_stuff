"""Three schematics of how the simulation works, to show before the results.

Run with: uv run python studies/london_flat/explain.py
Every number in them comes from the same engine and data as the result charts.
"""
import matplotlib.pyplot as plt
import numpy as np

from study import AXIS, BUY, GREY, INK, MUTED, N, PRIOR, PRIORS_NOTE, RENT, SAME_FLAT_PCM, dot, finish, history, renting
from rentbuy import draw, simulate

RECORD = "#00b894"  # what actually happened, as opposed to what the model draws


def chart_rules():
    """The rules: the same money on day one, the same outgoings every year, split differently."""
    deal, ledger = renting(SAME_FLAT_PCM), {}
    simulate(deal, {name: np.zeros((1, 1)) for name in ("house", "rent", "invest", "refix")}, ledger)  # year one only
    led = {name: float(np.ravel(value)[0]) for name, value in ledger.items()}
    deposit = deal.price * deal.deposit_frac
    rows = {
        4.9: (BUY, "Buyer", led["cash"], [("Deposit on the flat", deposit, True), ("Tax and fees", led["buying_costs"], False)]),
        4.2: (RENT, "Renter", led["cash"], [("Invested in shares", led["cash"], True)]),
        2.5: (BUY, "Buyer", led["paid_in"], [("Mortgage repaid", led["principal"], True), ("Invested", led["owner_saved"], True),
                                           ("Mortgage interest", led["interest"], False), ("Running costs", led["running_costs"], False)]),  # fmt: skip
        1.8: (RENT, "Renter", led["paid_in"], [("Invested", led["renter_saved"], True), ("Rent", led["rent"], False)]),
    }
    fig, ax = plt.subplots(figsize=(11, 6.4))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.8, bottom=0.13)
    for y, (colour, who, total, parts) in rows.items():
        ax.text(-0.015, y, who, ha="right", va="center", fontweight="bold")
        x = 0.0
        for label, amount, kept in parts:
            if amount < 1:
                continue
            width = amount / total
            ax.barh(y, width - 0.004, left=x + 0.002, height=0.5, color=colour, alpha=1 if kept else 0.28, lw=0)
            ax.text(x + width / 2, y, f"{label}\n£{amount:,.0f}", ha="center", va="center", fontsize=9.5, color="white" if kept else INK, linespacing=1.3)
            x += width
            print(f"  {who}: {label} £{amount:,.0f} ({'kept' if kept else 'gone'})")
    steps = (
        (5.55, f"1.  On day one, the buyer and the renter each have £{led['cash']:,.0f}"),
        (3.15, f"2.  Each year, each of them pays the same total for housing and saving. In year one, the total is £{led['paid_in']:,.0f}"),
        (1.05, "3.  The flat's price, the rent and the share returns change each year. The mortgage rate changes every two years. Step 2 repeats."),
        (0.45, "4.  At the end, compare the wealth of each:"),
    )
    for y, text in steps:
        ax.text(-0.2, y, text, fontsize=11.5, fontweight="bold", va="center")
    ax.text(-0.015, -0.05, "Buyer", ha="right", va="center", fontweight="bold")
    ax.text(0.0, -0.05, "the flat's price, minus the selling costs and the remaining mortgage, plus the investments", va="center")
    ax.text(-0.015, -0.5, "Renter", ha="right", va="center", fontweight="bold")
    ax.text(0.0, -0.5, "the shares", va="center")
    for x, alpha, text in ((0.6, 1, "kept"), (0.78, 0.28, "gone")):
        ax.barh(5.55, 0.03, left=x, height=0.22, color=MUTED, alpha=alpha, lw=0)
        ax.text(x + 0.04, 5.55, text, va="center", color=MUTED)
    ax.set(xlim=(-0.2, 1.0), ylim=(-0.8, 5.9))
    ax.axis("off")
    finish(fig, "how_1_rules", "The buyer and the renter have the same money. Each divides it differently",
           "The buyer buys a £450,000 flat with a £350,000 mortgage at 5.11%. The renter rents the same flat and invests. The two bars in each pair have the same total.",
           "Each year, the person with the lower housing cost invests the difference. Thus neither person has more money than the other. The flat, the mortgage and the costs are from the article.\n"
           f"The rent is the ONS average for a two-bedroom London home in May 2025, £{SAME_FLAT_PCM:,} a month. Running costs are 1% of the flat's value a year.\n"
           "Tax and fees are the stamp duty for a first-time buyer plus 1.5% of the price.")  # fmt: skip


def chart_unknowns(years=10):
    """What changes between worlds: four long-run rates, each drawn from a flat range, set against the record."""
    paths = draw(PRIOR, N, years, seed=0)
    flats, rent, shares, fix2y = history()
    simulated = lambda name: np.prod(1 + paths[name], axis=1) ** (1 / years) - 1
    recorded = lambda s, first: {start: (s[f"{start + years}-09"] / s[f"{start}-09"]) ** (1 / years) - 1 for start in range(first, 2017)}
    rows = (
        ("Shares: return a year", PRIOR.invest, simulated("invest"), recorded(shares, 1995), "each decade that starts from 1995"),
        ("Flat prices: growth a year", PRIOR.house, simulated("house"), recorded(flats, 1995), "each decade that starts from 1995"),
        ("Rents: growth a year", PRIOR.rent, simulated("rent"), recorded(rent, 2005), "each decade that starts from 2005"),
        ("Mortgage rate at each two-year renewal", PRIOR.refix, paths["refix"].ravel(), {y: fix2y[f"{y}-09"] for y in range(1995, 2027)}, "the two-year fixed rate each September"),
    )
    fig, ax = plt.subplots(figsize=(11, 7.2))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.78, bottom=0.19)
    inside = total = 0
    for row, (label, (low, high, _), sims, record, what) in enumerate(rows):
        y, (p5, p95), values = -row, np.percentile(sims, [5, 95]) * 100, np.array(list(record.values())) * 100
        ax.plot([p5, p95], [y, y], color=GREY, lw=2, solid_capstyle="butt")
        ax.plot([low * 100, high * 100], [y, y], color=MUTED, lw=11, solid_capstyle="butt")
        ax.plot(values, np.full(len(values), y - 0.24), "o", ms=6, color=RECORD, mec="white", mew=1, alpha=0.9)
        ax.text(-4.6, y + 0.3, label, fontweight="bold", va="center")
        ax.text(2.6, y + 0.3, f"dots: {what}", va="center", color=MUTED, fontsize=9.5)
        ax.text(19.6, y + 0.3, f"range: {low:.0%} to {high:.0%}", ha="right", va="center")
        if row < 3:
            dot(ax, record[2016] * 100, y - 0.24, INK, 7)
            ax.annotate("decade from 2016", (record[2016] * 100, y - 0.24), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=9.5)
            inside, total = inside + ((values >= p5) & (values <= p95)).sum(), total + len(values)
        outside = {start: f"{v:.1%}" for start, v in record.items() if not p5 <= v * 100 <= p95}
        print(f"  {label}: range {low:.0%} to {high:.0%}, nine in ten simulated {p5:.1f}% to {p95:.1f}%, record {values.min():.1f}% to {values.max():.1f}%, outside: {outside}")
    ax.axvline(0, color=AXIS, lw=1)
    ax.set(xlim=(-4.6, 19.6), ylim=(-3.6, 0.6), yticks=[], xticks=range(-4, 20, 2), xlabel="% a year")
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    finish(fig, "how_2_unknowns", "Very little. Four rates decide the result. The simulation takes each rate at random from a range",
           "Thick bar: the range for each long-run rate. Each value in the range is equally likely. Thin line: the range that contains nine in ten\n"
           f"simulated decades, with the yearly variation included. Green dots: recorded data. {inside} of the {total} recorded decades are inside the thin lines.",
           "For each possible future, the simulation takes one long-run rate from each bar. Then it adds a random yearly variation to that rate (shares 16 percentage points, flat prices 8,\n"
           "rents 3, mortgage rate 1). Rents and flat prices are linked. The strength of the link is also random, from no link to a full link. Sources: HM Land Registry, ONS, Bank of England,\n"
           "Robert Shiller, Federal Reserve. The chart does not show rents before 2005, because no official London rent data exists for those years.")  # fmt: skip


def chart_reading(years=10, shown=60):
    """From single worlds to the bands and percentages in the result charts."""
    paths = draw(PRIOR, N, years, seed=0)
    owner, renter, _ = simulate(renting(SAME_FLAT_PCM), paths)
    lead = np.c_[np.zeros(N), (owner - renter) / 1000]
    x, end = np.arange(years + 1), lead[:, -1]
    fig, (one, many) = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.76, bottom=0.25, wspace=0.12)
    for world in range(shown):
        one.plot(x, lead[world], color=BUY if end[world] > 0 else RENT, lw=1, alpha=0.4)
    rate = lambda name, world: np.prod(1 + paths[name][world]) ** (1 / years) - 1
    percent = lambda value: f"{int(round(value * 100))}%"
    for target, offset, align in ((90, (-8, 10), "right"), (10, (-8, -26), "right")):
        world = np.abs(end[:shown] - np.percentile(end[:shown], target)).argmin()
        one.plot(x, lead[world], color=BUY if end[world] > 0 else RENT, lw=2)
        dot(one, years, end[world], BUY if end[world] > 0 else RENT, 8)
        one.annotate(f"shares {percent(rate('invest', world))} a year,\nflat prices {percent(rate('house', world))}", (years, end[world]), xytext=offset,
                     textcoords="offset points", ha=align, fontsize=9.5, linespacing=1.3)  # fmt: skip
        print(f"  highlighted world: shares {rate('invest', world):.1%}, flat prices {rate('house', world):.1%}, rents {rate('rent', world):.1%}, lead £{end[world]:,.0f}k")
    p10, p25, p50, p75, p90 = np.percentile(lead, [10, 25, 50, 75, 90], axis=0)
    for low, high, alpha in ((p10, p90, 0.16), (p25, p75, 0.3)):
        many.fill_between(x, np.clip(low, 0, None), np.clip(high, 0, None), color=BUY, alpha=alpha, lw=0)
        many.fill_between(x, np.clip(low, None, 0), np.clip(high, None, 0), color=RENT, alpha=alpha, lw=0)
    many.plot(x, p50, color=INK)
    ahead = (end > 0).mean()
    many.text(years - 0.2, p90[-1] * 0.72, f"buyer ahead in\n{ahead:.0%} of possible futures", ha="right", va="center", fontweight="bold", linespacing=1.3)
    many.text(years - 0.2, p10[-1] * 0.72, f"renter ahead in\n{1 - ahead:.0%} of possible futures", ha="right", va="center", fontweight="bold", linespacing=1.3)
    many.annotate("the buyer starts behind because of\ntax, fees and selling costs", (1, p50[1]), xytext=(4, -62), textcoords="offset points", fontsize=9.5, linespacing=1.3,
                  arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))  # fmt: skip
    for ax, label in ((one, f"{shown} of the possible futures, one line each"), (many, f"All {N:,} possible futures, summarised")):
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_title(label, loc="left", fontsize=12, fontweight="bold", pad=10)
        ax.set(xlim=(0, years), xticks=range(0, years + 1, 2), xlabel="Years from the start")
        ax.tick_params(labelleft=True)
    low, high = np.percentile(end, [3, 97])
    one.set(ylim=(low, high), ylabel="Buyer's lead (buyer's wealth minus renter's wealth), £ thousands")
    one.yaxis.set_major_formatter(lambda v, _: f"{v:+,.0f}" if v else "0")
    print(f"  after {years} years: p10 {p10[-1]:,.0f}k, median {p50[-1]:,.0f}k, p90 {p90[-1]:,.0f}k, buying ahead {ahead:.0%}")
    finish(fig, "how_3_reading", "Each line is one possible future. The bands show the range of all the possible futures",
           "Above zero, the buyer is ahead. Below zero, the renter is ahead. In the right chart, the black line is the typical future. The dark band is the middle half\n"
           "of possible futures. The light band is the middle 80%. Each percentage is the proportion of possible futures that end on that side of zero.", PRIORS_NOTE)  # fmt: skip


if __name__ == "__main__":
    chart_rules(), chart_unknowns(), chart_reading()
