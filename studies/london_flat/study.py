"""Buy or rent a £450,000 London flat: recorded decades and the result charts (steps 1 to 6 and 10 to 14).

The flat, the mortgage and the costs come from "I can finally afford to buy a London flat. Here's why I won't"
(Telegraph, 23 May 2025).

Run with: uv run python studies/london_flat/study.py
Writes PNGs to charts/ and prints the numbers behind each one.
"""
from dataclasses import replace
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import brentq

from rentbuy import Deal, Prior, draw, simulate

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"


def series(file, column):
    """One column of a tidy CSV in data/, indexed by month as YYYY-MM. Sources and licences are in data/SOURCES.md."""
    table = pd.read_csv(DATA / file, index_col=0)
    table.index = table.index.str[:7]
    return table[column]


# From the article: a £450,000 Zone 2 flat, £350,000 borrowed on a two-year fix at 5.11%, first-time buyer.
FLAT = Deal(price=450_000, deposit_frac=100_000 / 450_000, mortgage_rate=0.0511, fix_years=2, first_time_buyer=True)
# Rent for the same flat: the ONS average for a two-bedroom London home in the month of the article. A share is half.
SAME_FLAT_PCM = int(series("london_rents_ons_pipr.csv", "avg_rent_gbp_month_two_bed")["2025-05"])
SHARED_PCM = SAME_FLAT_PCM // 2
PRIOR, N = Prior(), 20_000

INK, MUTED, GRID, AXIS, GREY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
BUY, RENT = "#257de0", "#f47230"
PRIORS_NOTE = (
    "The model simulates 20,000 possible futures. In each possible future, each long-run rate is equally likely to be any value in its range:\n"
    "shares 0% to 14% a year, flat prices -2% to 6%, rents 0% to 6%, the mortgage rate at each two-year renewal 2% to 8%.\n"
    f"The buyer and the renter each start with £{FLAT.upfront:,.0f}. Each year they pay the same total for housing and saving. The flat, the mortgage and the costs are from\n"
    f"the article. The rent is the ONS average for a two-bedroom London home in May 2025, £{SAME_FLAT_PCM:,} a month."
)
SHARED_NOTE = " The rent for half of a shared flat is half of that amount."

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "savefig.dpi": 200,
})  # fmt: skip


def renting(pcm):
    return replace(FLAT, rent_yield=pcm * 12 / FLAT.price)


# The lesson: each chart answers one question, in this order.
STEPS = {
    "simple_sum": (1, "What does the simple sum say?"),
    "flows_counted": (2, "Which money does the simple sum count?"),
    "flows_all": (3, "What does the simple sum not count?"),
    "decade_2016": (4, "The renter had more money after the decade from 2016. Was renting the correct decision?"),
    "decade_2000": (5, "What was the result of the same choice in the decade from 2000?"),
    "every_decade": (6, "Which decade was typical?"),
    "how_2_unknowns": (7, "What can we assume about the next decade?"),
    "how_1_rules": (8, "How do we make a fair comparison when the future is unknown?"),
    "how_3_reading": (9, "How do we read thousands of possible futures?"),
    "rent_is_the_point": (10, "What decides the result? First, the rent"),
    "map": (11, "Second, the share return and the flat price growth"),
    "horizon": (12, "Third, the number of years you stay"),
    "long_run_pounds": (13, "How much wealth could the buyer and the renter have?"),
    "long_run_flats": (14, "Is money the correct unit of measure?"),
}


def finish(fig, name, answer, how_to_read, note):
    number, question = STEPS[name]
    for ax in fig.axes:  # make room for the answer line under the question
        box = ax.get_position()
        ax.set_position([box.x0, box.y0, box.width, box.height * 0.9])
    fig.text(0.03, 0.965, f"{number}. {question}", fontsize=15, fontweight="bold", va="top")
    fig.text(0.03, 0.9, answer, fontsize=11, fontweight="bold", va="top")
    fig.text(0.03, 0.862, how_to_read, fontsize=10.5, color=MUTED, va="top")
    fig.text(0.03, 0.025, note, fontsize=8.5, color=MUTED, va="bottom", linespacing=1.4)
    (HERE / "charts").mkdir(exist_ok=True)
    fig.savefig(HERE / "charts" / f"{number:02d}_{name}.png", facecolor="white")
    plt.close(fig)
    print(f"\ncharts/{number:02d}_{name}.png: {question} {answer}")


def dot(ax, x, y, colour=INK, size=9):
    ax.plot(x, y, "o", ms=size, color=colour, mec="white", mew=2, zorder=5, clip_on=False)


def chart_rent(years=10):
    """The verdict turns on the rent: the same purchase against three people who pay different rent."""
    cases = {"Pays no rent": 0, f"Rents half of a shared flat, £{SHARED_PCM:,} a month": SHARED_PCM,
             f"Rents the same flat, £{SAME_FLAT_PCM:,} a month": SAME_FLAT_PCM}  # fmt: skip
    paths = draw(PRIOR, N, years, seed=0)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.74, bottom=0.25)
    rows = {}
    for row, (label, pcm) in enumerate(cases.items()):
        owner, renter, _ = simulate(renting(pcm), paths)
        gap = (owner - renter)[:, -1] / 1000
        rows[label] = (-row, np.percentile(gap, [10, 25, 50, 75, 90]), (gap > 0).mean())
    low, high = min(p[0] for _, p, _ in rows.values()) - 40, max(p[4] for _, p, _ in rows.values()) + 40
    for label, (y, (p10, p25, p50, p75, p90), ahead) in rows.items():
        for a, b, width in ((p10, p90, 2), (p25, p75, 10)):
            ax.plot([min(a, 0), min(b, 0)], [y, y], color=RENT, lw=width, solid_capstyle="butt")
            ax.plot([max(a, 0), max(b, 0)], [y, y], color=BUY, lw=width, solid_capstyle="butt")
        dot(ax, p50, y)
        ax.text(low, y + 0.3, label, fontweight="bold", va="center")
        ax.text(high, y + 0.3, f"buyer ahead in {ahead:.0%} of possible futures", ha="right", va="center")
        print(f"  {label}: p10 {p10:,.0f}k, median {p50:,.0f}k, p90 {p90:,.0f}k, buying ahead {ahead:.0%}")
    ax.axvline(0, color=AXIS, lw=1)
    top = ax.get_xaxis_transform()
    for side, colour, text, align in ((-1, RENT, "the other person is ahead", "right"), (1, BUY, "the buyer is ahead", "left")):
        ax.plot(side * 0.012 * (high - low), 1.045, "s", ms=8, color=colour, transform=top, clip_on=False)
        ax.text(side * 0.026 * (high - low), 1.04, text, ha=align, va="center", color=MUTED, transform=top)
    ax.set(xlim=(low, high), ylim=(-len(rows) + 0.55, 0.6), yticks=[], xlabel=f"Buyer's lead (buyer's wealth minus the other person's wealth) after {years} years, £ thousands")
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+,.0f}" if v else "0")
    finish(fig, "rent_is_the_point", "The result depends on the rent. A comparison of a deposit with shares does not include the rent",
           "One person buys a £450,000 flat. Each of three other people invests the same money and pays a different rent.\n"
           f"The chart compares their wealth after {years} years. Dot: the typical future. Thick bar: the middle half of possible futures. Thin line: the middle 80%.",
           PRIORS_NOTE + SHARED_NOTE)  # fmt: skip


def chart_map(years=10, rent_growth=0.03):
    """His headline assumption and his own caveat land on opposite sides of the break-even line."""
    shares, prices = np.linspace(0, 0.14, 141), np.linspace(-0.02, 0.06, 81)
    grid_s, grid_p = np.meshgrid(shares, prices)

    def lead(s, p, rents):
        const = lambda v: np.repeat(np.reshape(np.broadcast_to(v, np.shape(s)), (-1, 1)).astype(float), years, axis=1)
        owner, renter, _ = simulate(renting(SAME_FLAT_PCM), dict(house=const(p), rent=const(rents), invest=const(s), refix=const(FLAT.mortgage_rate)))
        return ((owner - renter)[:, -1] / 1000).reshape(np.shape(s))

    def break_even(grid, price_growth):
        row = grid[np.abs(prices - price_growth).argmin()]
        return np.interp(0, row[::-1], shares[::-1])

    fig, ax = plt.subplots(figsize=(10, 6.6))
    fig.subplots_adjust(left=0.09, right=0.9, top=0.8, bottom=0.17)
    main = lead(grid_s, grid_p, rent_growth)
    cmap = LinearSegmentedColormap.from_list("rent_buy", [RENT, "#efefef", BUY])
    image = ax.imshow(main, extent=(0, 14, -2, 6), origin="lower", aspect="auto", cmap=cmap, vmin=-450, vmax=450)
    for rents, label, at in ((0.0, "if rents rise 0% a year", 0.048), (0.06, "if rents rise 6% a year", -0.008)):
        other = lead(grid_s, grid_p, rents)
        lines = ax.contour(grid_s * 100, grid_p * 100, other, levels=[0], colors=MUTED, linewidths=1)
        ax.clabel(lines, fmt={0: label}, manual=[(break_even(other, at) * 100, at * 100)], fontsize=9)
    lines = ax.contour(grid_s * 100, grid_p * 100, main, levels=[0], colors=INK, linewidths=2)
    ax.clabel(lines, fmt={0: f"break-even if rents rise {rent_growth:.0%} a year"}, manual=[(break_even(main, 0.012) * 100, 1.2)], fontsize=10)
    points = (
        (0.13, 0.0, "Past decade in the article\nshares 13%, flat prices 0%", (-10, 14), "right"),
        (0.05, 0.025, "Lower-return case in the article\nshares 5%, flat prices 2.5% (Zoopla)", (12, 12), "left"),
    )
    for s, p, label, offset, align in points:
        value = lead(np.array([s]), np.array([p]), rent_growth)[0]
        verdict = f"buyer ahead by £{value:,.0f}k" if value > 0 else f"renter ahead by £{-value:,.0f}k"
        dot(ax, s * 100, p * 100)
        ax.annotate(f"{label}\n{verdict}", (s * 100, p * 100), xytext=offset, textcoords="offset points", ha=align, va="bottom", fontsize=10, linespacing=1.35)
        print(f"  {label.splitlines()[0]}: {verdict}")
    ax.text(0.6, 5.5, "The buyer is ahead", fontweight="bold", va="center")
    ax.text(13.4, -1.5, "The renter is ahead", fontweight="bold", ha="right", va="center")
    ax.set(xlabel="Shares: return a year", ylabel="Flat prices: growth a year")
    ax.xaxis.set_major_formatter("{x:.0f}%"), ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.grid(visible=False), ax.tick_params(pad=7)
    bar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03, ticks=[-400, -200, 0, 200, 400])
    bar.outline.set_visible(False)
    bar.ax.set_yticklabels(["-400", "-200", "0", "+200", "+400"])
    bar.set_label(f"Buyer's lead after {years} years, £ thousands", color=MUTED)
    needed = break_even(main, 0.025)
    for rents in (0.0, rent_growth, 0.06):
        other = lead(grid_s, grid_p, rents)
        print(f"  rents rising {rents:.0%}: break-even share return at 2.5% price growth = {break_even(other, 0.025):.1%}, at 0% = {break_even(other, 0.0):.1%}")
    finish(fig, "map", f"If flat prices rise 2.5% a year, the renter is ahead only if shares return more than {needed:.0%} a year",
           f"The chart compares two people after {years} years. The buyer buys a £450,000 flat. The renter rents the same flat at £{SAME_FLAT_PCM:,} a month and invests.\n"
           f"Each point is one possible future. Nothing is random: each rate stays constant for the {years} years.",
           f"The mortgage rate is {FLAT.mortgage_rate:.2%} for all {years} years. The buyer and the renter each start with £{FLAT.upfront:,.0f}. Each year they pay the same total for housing and saving.\n"
           "The flat, the mortgage and the costs are from the article. The article also gives the Zoopla forecast that house prices rise 2% to 3% a year.\n"
           "The rent is the ONS average for a two-bedroom London home in May 2025.")  # fmt: skip


def chart_long_run(in_flats, years=25):
    """The same simulations on two rulers: pounds first, then flats (the housing units of Sinai and Souleles)."""
    owner, renter, price = simulate(renting(SAME_FLAT_PCM), draw(PRIOR, N, years, seed=0))
    ruler, start_ruler = (price, FLAT.price) if in_flats else (1e6, 1e6)
    people = (
        ("The buyer", (owner + FLAT.sell_cost_pct * price) / ruler, 100_000 / start_ruler, BUY),
        ("The renter", renter / ruler, FLAT.upfront / start_ruler, RENT),
    )
    show = (lambda v: f"{v:.1f}") if in_flats else (lambda v: f"£{v:.1f}m")
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.5), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.87, top=0.78, bottom=0.34, wspace=0.52)
    x, ends = np.arange(years + 1), []
    for ax, (label, wealth, start, colour) in zip(axes, people):
        p10, p25, p50, p75, p90 = (np.concatenate([[start], p]) for p in np.percentile(wealth, [10, 25, 50, 75, 90], axis=0))
        ax.fill_between(x, p10, p90, color=colour, alpha=0.13, lw=0)
        ax.fill_between(x, p25, p75, color=colour, alpha=0.25, lw=0)
        ax.plot(x, p50, color=colour)
        for value, name in ((p90[-1], "top tenth"), (p50[-1], "typical"), (p10[-1], "bottom tenth")):
            dot(ax, years, value, colour, 8)
            ax.text(years + 0.8, value, f"{name}: {show(value)}", va="center", fontsize=10, clip_on=False)
        ax.set_title(label, loc="left", fontsize=12, fontweight="bold", pad=10)
        ax.set(xlim=(0, years), xticks=range(0, years + 1, 5), xlabel="Years from the start")
        ax.tick_params(labelleft=True)
        ends.append((show(p10[-1]), show(p50[-1]), show(p90[-1])))
        print(f"  {label}: after {years} years p10 {show(p10[-1])}, median {show(p50[-1])}, p90 {show(p90[-1])}")
    axes[0].set(ylim=(0, None), ylabel="Wealth, number of flats" if in_flats else "Wealth, £ millions")
    bands = "Line: the typical future. Dark band: the middle half. Light band: the middle 80%."
    note = PRIORS_NOTE + "\nThe buyer's wealth is the flat value minus the mortgage debt, plus the savings. The model assumes that the buyer makes every payment."
    (buy_low, _, buy_high), (rent_low, _, rent_high) = ends
    if in_flats:
        for ax in axes:
            ax.axhline(1, color=AXIS, lw=1)
        axes[0].text(0.4, 1.06, "one flat, no mortgage", color=MUTED, fontsize=9.5)
        can_buy, fell_back = (renter[:, -1] >= price[:, -1]).mean(), (renter[:, -1] / price[:, -1] < FLAT.upfront / FLAT.price).mean()
        print(f"  renter can afford a flat outright in {can_buy:.0%} of possible futures; has a smaller share of a flat than at the start in {fell_back:.0%}")
        finish(fig, "long_run_flats", f"Measured in flats, the buyer always has at least one flat after {years} years. The renter has {rent_low} to {rent_high} flats",
               "These are the same simulations as in chart 13. Both people need a home, so the chart shows wealth as the number of flats\n"
               f"each person could buy at the price in that year. {bands}\n"
               f"After {years} years, the renter can buy the flat with no mortgage in {can_buy:.0%} of possible futures.",
               note + f"\nIn {fell_back:.0%} of possible futures, the renter can buy a smaller fraction of the flat after {years} years than at the start.")  # fmt: skip
    else:
        ahead = (owner[:, -1] > renter[:, -1]).mean()
        print(f"  buying ahead after {years} years in {ahead:.0%} of possible futures")
        finish(fig, "long_run_pounds", f"Measured in pounds, both results are uncertain. After {years} years the buyer has {buy_low} to {buy_high} and the renter has {rent_low} to {rent_high}",
               "The charts show the wealth of a buyer of a £450,000 flat and of a renter of the same flat who invests.\n"
               f"Amounts are in future pounds and are not adjusted for inflation. {bands}",
               note + f"\nAfter {years} years, the buyer is ahead in {ahead:.0%} of possible futures.")  # fmt: skip


def chart_horizon(years=15):
    """Where he is right: buying needs time to pay back its entry and exit costs."""
    paths = draw(PRIOR, N, years, seed=0)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.07, right=0.8, top=0.74, bottom=0.26)
    x = np.arange(1, years + 1)
    for label, pcm, colour in ((f"Renting the same flat,\n£{SAME_FLAT_PCM:,} a month", SAME_FLAT_PCM, BUY), (f"Renting half of a shared\nflat, £{SHARED_PCM:,} a month", SHARED_PCM, GREY)):
        owner, renter, _ = simulate(renting(pcm), paths)
        ahead = (owner > renter).mean(axis=0) * 100
        ax.plot(x, ahead, color=colour, label=label.replace("\n", " "))
        dot(ax, years, ahead[-1], colour, 8)
        ax.text(years + 0.4, ahead[-1], f"{label}: {ahead[-1]:.0f}%", va="center", fontsize=10, clip_on=False, linespacing=1.3)
        print(f"  {label.splitlines()[0]}: " + ", ".join(f"y{y} {a:.0f}%" for y, a in zip(x, ahead)))
        if pcm == SAME_FLAT_PCM:
            crossing, last = int(x[ahead > 50][0]), ahead[-1]
    ax.axhline(50, color=AXIS, lw=1)
    ax.text(1, 51.5, "50% chance", color=MUTED, fontsize=9.5)
    ax.set(xlim=(1, years), ylim=(0, 100), xticks=range(1, years + 1, 2), xlabel="Years before you sell and move", ylabel="Chance that the buyer is ahead")
    ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    finish(fig, "horizon", f"If you move before year {crossing}, the renter is more likely to be ahead",
           "The lines show the chance that the buyer of a £450,000 flat is ahead, for each number of years you stay.\n"
           f"After {years} years the chance is {last:.0f}%, so the result is still not certain. If you rent half of a shared flat, the chance stays below 50% in all {years} years.",
           PRIORS_NOTE + SHARED_NOTE)  # fmt: skip


@cache
def history():
    """Monthly London flat prices, flat rents, the S&P 500 in pounds with dividends, and two-year fixed mortgage rates."""
    flats = series("london_flat_price_hmlr_ukhpi.csv", "flat_average_price_gbp")
    flat_rent = series("london_rents_ons_pipr.csv", "avg_rent_gbp_month_flat_maisonette")
    all_rent = series("london_rents_ons_pipr_historical_series.csv", "avg_rent_gbp_month")
    cpi = series("uk_cpi_ons_d7bt.csv", "cpi_index_2015_100")
    # ponytail: flat rents are published only from 2015. Before that we scale ONS's modelled all-homes rent by the 2015
    # flat share, and before 2005 (no official London rent data) take that 2005 figure back in line with CPI.
    share = flat_rent["2015-01"] / all_rent["2015-01"]
    modelled = all_rent[:"2014-12"] * share
    rent = pd.concat([modelled["2005-01"] * cpi[:"2004-12"] / cpi["2005-01"], modelled, flat_rent])
    dollars = series("sp500_total_return_usd_shiller.csv", "total_return_index_usd_jan1995_100")
    shares = dollars / series("gbpusd_frb_h10_monthly.csv", "usd_per_gbp_monthly_average")
    return flats, rent, shares, series("boe_mortgage_rate_2y_fixed_75ltv.csv", "rate_pct") / 100


def replay(start, rent_scale=1.0, ledger=None, years=10, month="09"):
    """One ten-year window on recorded data: the deal, then buyer and renter wealth at each year end.

    `rent_scale` multiplies the rent, to test how far a result depends on it. 0 means no rent at all.
    """
    flats, rent, shares, fix2y = history()
    dates = [f"{start + t}-{month}" for t in range(years + 1)]
    growth = lambda s: (s[dates].values[1:] / s[dates].values[:-1] - 1)[None, :]
    # A £100,000 deposit on the average London flat in 2016, and the same share of the price in every other year.
    deal = Deal(price=flats[dates[0]], deposit_frac=100_000 / flats[f"2016-{month}"], mortgage_rate=fix2y[dates[0]], fix_years=2,
                rent_yield=rent_scale * rent[dates[0]] * 12 / flats[dates[0]])  # fmt: skip
    paths = dict(house=growth(flats), rent=growth(rent), invest=growth(shares), refix=fix2y[dates[:-1]].values[None, :])
    owner, renter, _ = simulate(deal, paths, ledger)
    return deal, owner[0], renter[0]


HISTORY_NOTE = (
    "Sources: HM Land Registry (London flat prices), ONS (London rents, CPI), Bank of England (two-year fixed mortgage rate at 75% loan to value, renewed every two years),\n"
    "Robert Shiller (S&P 500 with dividends), Federal Reserve (exchange rate). Running costs are 1% of the flat's value a year. Buying costs are 1.5% and selling costs are 2%.\n"
    "Stamp duty uses the rates from April 2025. Investment gains are not taxed, which helps the renter. The buyer and the renter pay the same total each year for housing and saving."
)


def chart_simple_sum():
    """Step 1: the simple sum from the article, reproduced with nothing added."""
    index = series("sp500_total_return_usd_shiller.csv", "sp500_price_usd_monthly_avg")
    in_shares = 100_000 * index["2026-09"] / index["2016-09"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.72, bottom=0.2)
    for y, (label, value, colour) in enumerate((("As a deposit on a London flat", 100_000, BUY), ("In the S&P 500", in_shares, RENT))):
        ax.barh(y, value / 1000, height=0.32, color=colour)
        ax.text(0, y + 0.3, label, fontweight="bold", va="center")
        ax.text(value / 1000 + 5, y, f"£{value / 1000:,.0f}k", va="center")
    ax.axvline(100, color=AXIS, lw=1)
    ax.text(102, 0.62, "Each choice starts with £100,000", color=MUTED, fontsize=9.5, va="center")
    ax.set(xlim=(0, 420), ylim=(-0.4, 1.6), yticks=[], xlabel="Value after ten years, £ thousands")
    ax.grid(axis="x"), ax.grid(axis="y", visible=False)
    print(f"  his sum reproduced: £{in_shares:,.0f} in shares, £100,000 in the flat")
    finish(fig, "simple_sum", "In shares, £100,000 became about £350,000. As a deposit on a flat, the £100,000 did not change",
           "The simple sum is the calculation in the article. It uses the S&P 500 index from September 2016 to September 2026 and a flat price\n"
           "that did not change. This chart adds nothing to that sum.",
           "Source: Robert Shiller (S&P 500 index). The value for the flat is from the article, which says that the deposit is worth exactly the same after ten years.")  # fmt: skip


def chart_decade(start, years=10):
    """Steps 3 and 4: one recorded decade, in pounds and then in flats, to show the position each person held."""
    flats, _, shares, _ = history()
    dates = [f"{start + t}-09" for t in range(years + 1)]
    deal, owner, renter = replay(start)
    cash, x, price = deal.upfront, np.arange(start, start + years + 1), flats[dates].values
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    fig.subplots_adjust(left=0.07, right=0.87, top=0.74, bottom=0.27, wspace=0.55)
    rulers = ((1000, "In pounds", lambda v: f"£{v:,.0f}k"), (price, "In flats that the money can buy", lambda v: f"{v:.2f} flats"))
    for ax, (ruler, label, show) in zip(axes, rulers):
        for wealth, colour, name in ((renter, RENT, "Renter"), (owner, BUY, "Buyer")):
            line = np.r_[cash, wealth] / ruler
            ax.plot(x, line, color=colour, label=name)
            dot(ax, x[-1], line[-1], colour, 8)
            ax.text(x[-1] + 0.4, line[-1], f"{name}:\n{show(line[-1])}", va="center", fontsize=10, clip_on=False, linespacing=1.3)
            print(f"  {start} {label}: {name} from {show(line[0])} to {show(line[-1])}")
        ax.set_title(label, loc="left", fontsize=12, fontweight="bold", pad=10)
        ax.set(xlim=(start, start + years), xticks=range(start, start + years + 1, 2), ylim=(0, None))
        ax.tick_params(pad=7)
    axes[0].set_ylabel("£ thousands"), axes[1].set_ylabel("Flats")
    axes[0].legend(loc="upper left", frameon=False, fontsize=9.5)
    flat_change, share_return = price[-1] / price[0] - 1, (shares[dates[-1]] / shares[dates[0]]) ** (1 / years) - 1
    won = "renter" if renter[-1] > owner[-1] else "buyer"
    assert won == {2016: "renter", 2000: "buyer"}[start], "the answer below is no longer true"
    verdict = {2016: "No. It was a risk that gave a good result.", 2000: "The renter had less money than the buyer."}[start]
    note = HISTORY_NOTE
    if start < 2005:
        _, free_owner, free_renter = replay(start, rent_scale=0)
        assert free_owner[-1] > free_renter[-1], "the no-rent sentence in the note is no longer true"
        note = (f"Official rent data for London starts in 2005. For {start} to 2004, the rent is the ONS figure for 2005, adjusted backwards by the change in CPI.\n"
                f"If the renter pays no rent, the renter ends with £{free_renter[-1] / 1000:,.0f}k and the buyer ends with £{free_owner[-1] / 1000:,.0f}k.\n" + HISTORY_NOTE)  # fmt: skip
    finish(fig, f"decade_{start}", f"{verdict} Flat prices {'rose' if flat_change > 0 else 'fell'} {abs(flat_change):.0%} during the decade. Shares returned {share_return:.0%} a year",
           "The buyer pays a deposit on the average London flat. The renter rents an average London flat and puts the same money in the S&P 500.\n"
           f"Period: September {start} to September {start + years}. Recorded data. The buyer lives in a full flat for all of the decade. On the right, the buyer's line shows\n"
           "the part of the flat that the buyer owns without debt. The renter owns no part of a flat. That is also a risk.", note)  # fmt: skip


def chart_every_decade(first=1995, last=2016):
    """Every ten-year window the data allows, so that neither side gets to pick its decade."""
    starts = np.arange(first, last + 1)

    def lead_at(start, rent_scale=1.0):
        deal, owner, renter = replay(start, rent_scale)
        return (owner[-1] - renter[-1]) / deal.upfront

    lead, free_lead, estimated = np.array([lead_at(s) for s in starts]), np.array([lead_at(s, 0) for s in starts]), starts < 2005
    # Rent before 2005 is an estimate, so test how much lower it would have to be to flip each of those results.
    sure, unsure = starts[estimated & (free_lead > 0)], starts[estimated & (free_lead <= 0)]
    flip = max(brentq(lambda scale: lead_at(s, scale), 0, 1) for s in unsure)
    assert (lead[estimated] > 0).all() and sure.max() < unsure.min(), "the note about faded bars is no longer true"
    for s, a, b in zip(starts, lead, free_lead):
        print(f"  {s}: buyer's lead {a:+.1f}x, or {b:+.1f}x if the renter pays no rent at all")
    print(f"  {unsure.min()} to {unsure.max()}: the buyer stays ahead unless rent was under {flip:.0%} of the estimate")
    fig, ax = plt.subplots(figsize=(10, 5.9))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.76, bottom=0.3)
    for mask, alpha in ((estimated, 0.45), (~estimated, 1)):
        ax.bar(starts[mask], lead[mask], width=0.62, color=list(np.where(lead[mask] > 0, BUY, RENT)), alpha=alpha)
    ax.axhline(0, color=AXIS, lw=1)
    for start in (2000, last):
        value = lead[starts == start][0]
        ax.text(start, value + (0.25 if value > 0 else -0.25), f"{value:+.1f}x", ha="center", va="bottom" if value > 0 else "top", fontsize=10)
    ax.text(last + 0.4, lead.max() * 0.93, "buyer ahead", ha="right", fontweight="bold")
    ax.text(first - 0.4, lead.min() * 0.93, "renter ahead", ha="left", va="top", fontweight="bold")
    ax.set(xticks=starts[::3], xlim=(first - 0.7, last + 0.7), ylim=(lead.min() * 1.35, None),
           xlabel="Start year of the decade (each decade starts in September)", ylabel="Buyer's lead, as a multiple of the starting money")  # fmt: skip
    ax.set_yticks(np.arange(-4, lead.max() + 1, 2))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}x" if v else "0")
    wins, first_loss = (lead > 0).sum(), starts[lead < 0].min()
    finish(fig, "every_decade", f"The buyer was ahead in {wins} of {len(starts)} decades since {first}. Each decade in which the renter was ahead started after {first_loss - 1}",
           "The same comparison starts each September. The buyer pays a deposit on the average London flat. The renter puts the same money\n"
           f"in the S&P 500 and pays rent. Each bar shows the buyer's lead after ten years. The bar at the right end is the decade from {last}.",
           "Faded bars: no official London rent data exists before 2005. For those years, the rent is the ONS figure for 2005, adjusted backwards by the change in CPI.\n"
           f"For decades that start from {sure.min()} to {sure.max()}, the buyer is ahead even if the renter pays no rent. "
           f"For decades that start from {unsure.min()} to {unsure.max()}, the buyer is ahead unless the rent was less than {flip:.0%} of that estimate.\n" + HISTORY_NOTE)  # fmt: skip


def sankey(ax, flows, scale, gap=0.04):
    """Two-column flow diagram. `flows` is a list of (source, use, amount, colour). Nodes stack in first-seen order."""
    flows = [flow for flow in flows if flow[2] * scale > 0.002]
    cursor = ({}, {})
    for side in (0, 1):
        y = 1.0
        for name in dict.fromkeys(flow[side] for flow in flows):
            amount = sum(flow[2] for flow in flows if flow[side] == name)
            size = amount * scale
            cursor[side][name] = y
            ax.fill_between([side - 0.02 * side, side + 0.02 * (1 - side)], y - size, y, color=INK, lw=0)
            text = f"{name}\n£{amount / 1000:,.0f}k" if size > 0.09 else f"{name.replace(chr(10), ' ')} £{amount / 1000:,.0f}k"
            ax.text(side + (0.05 if side else -0.05), y - size / 2, text, ha="left" if side else "right", va="center", fontsize=9.5,
                    linespacing=1.3, fontweight="bold" if name.startswith("Kept") else "normal")  # fmt: skip
            y -= size + gap
    across = np.linspace(0, 1, 60)
    ease = 3 * across**2 - 2 * across**3
    for source, use, amount, colour in flows:
        size = amount * scale
        top = cursor[0][source] + (cursor[1][use] - cursor[0][source]) * ease
        ax.fill_between(0.02 + 0.96 * across, top - size, top, color=colour, alpha=0.5, lw=0)
        cursor[0][source] -= size
        cursor[1][use] -= size
    ax.text(0.02, 1.04, "Money in", ha="right", color=MUTED, fontsize=9.5)
    ax.text(0.98, 1.04, "Where the money went", ha="left", color=MUTED, fontsize=9.5)
    ax.set(xlim=(-1.05, 2.05), ylim=(0, 1.08))
    ax.axis("off")


def chart_flows(everything, start=2016, years=10):
    """Every pound in and out over his decade. Grey is what his sum counts. Colour is what it leaves out."""
    ledger = {}
    deal, owner, renter = replay(start, ledger=ledger)
    led = {name: float(np.ravel(value)[0]) for name, value in ledger.items()}
    deposit = deal.price * deal.deposit_frac
    index = series("sp500_total_return_usd_shiller.csv", "sp500_price_usd_monthly_avg")
    index_growth = deposit * (index[f"{start + years}-09"] / index[f"{start}-09"] - 1)  # his number: the index alone, in dollars
    fall, paid = max(-led["price_change"], 0), "Paid from income\nover ten years"
    assert led["renter_returns"] > index_growth > 0, "the grey flows below assume the index rose"
    renter_flows = [
        ("Deposit money", "Kept: shares", deposit, GREY),
        ("Growth in the S&P 500\nindex on the deposit", "Kept: shares", index_growth, GREY),
        ("Not spent on fees and stamp duty", "Kept: shares", led["cash"] - deposit, RENT),
        ("Other investment returns", "Kept: shares", led["renter_returns"] - index_growth, RENT),
        (paid, "Kept: shares", led["renter_saved"], RENT),
        (paid, "Gone: rent", led["rent"], RENT),
    ]
    buyer_flows = [
        ("Deposit money", "Kept: equity in the flat", deposit - fall - led["selling_costs"], GREY),
        ("Rise in the flat's price", "Kept: equity in the flat", max(led["price_change"], 0), GREY),
        ("Deposit money", "Gone: price fall", fall, BUY),
        ("Deposit money", "Gone: selling costs", led["selling_costs"], BUY),
        ("Fees and stamp duty", "Gone: fees and stamp duty", led["buying_costs"], BUY),
        (paid, "Kept: equity in the flat", led["principal"], BUY),
        (paid, "Kept: savings", led["owner_saved"] + led["owner_returns"], BUY),
        (paid, "Gone: mortgage interest", led["interest"], BUY),
        (paid, "Gone: running costs", led["running_costs"], BUY),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.76, bottom=0.2, wspace=0.02)
    scale = (1 - 0.04 * 6) / max(sum(flow[2] for flow in renter_flows), sum(flow[2] for flow in buyer_flows))
    for ax, flows, label in zip(axes, (renter_flows, buyer_flows), ("The renter", "The buyer")):
        if not everything:  # his sum: the deposit stays whole, and nothing else is counted
            flows = [flow for flow in flows if flow[3] == GREY and flow[0] != "Deposit money"] + [("Deposit money", flows[0][1], deposit, GREY)]
        sankey(ax, flows, scale)
        ax.set_title(label, loc="center", fontsize=12, fontweight="bold", pad=4)
        print(f"  {label}:")
        for source, use, amount, colour in flows:
            print(f"    {source.replace(chr(10), ' '):<34} -> {use:<28} £{amount:>9,.0f}  {'in his sum' if colour == GREY else 'left out'}")
    print(f"  ends: renter £{renter[-1]:,.0f}, buyer £{owner[-1]:,.0f}")
    period = f"The decade from September {start} to September {start + years}, for the renter and the buyer. Recorded data, not a simulation."
    if everything:
        finish(fig, "flows_all", f"Most of the money. The renter and the buyer each also paid £{led['paid_in'] / 1000:,.0f}k for housing during the decade. The buyer kept £{led['principal'] / 1000:,.0f}k of that as equity",
               f"{period}\nGrey: the flows that the simple sum counts. Colour: the flows that it does not count. Left: money in. Right: where the money went.",
               "The widths use the same scale in the two diagrams and in chart 2.\n" + HISTORY_NOTE)  # fmt: skip
    else:
        finish(fig, "flows_counted", f"Only the £{deposit / 1000:,.0f}k deposit and the growth in the S&P 500 index on the deposit",
               f"{period}\nLeft: money in. Right: where the money went. These are the only flows that the simple sum counts.",
               "The widths use the same scale as chart 3. Chart 3 adds all the other flows.\n" + HISTORY_NOTE)  # fmt: skip


if __name__ == "__main__":
    chart_simple_sum(), chart_flows(everything=False), chart_flows(everything=True), chart_decade(2016), chart_decade(2000), chart_every_decade()
    chart_rent(), chart_map(), chart_horizon(), chart_long_run(in_flats=False), chart_long_run(in_flats=True)
