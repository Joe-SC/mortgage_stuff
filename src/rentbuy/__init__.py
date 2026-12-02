"""Cash-flow-matched buy versus rent.

Two households start with the same cash and the same yearly housing budget.
One buys, one rents the same home. Whoever spends less on housing in a year
invests the difference. Wealth is compared as if both cashed out that year.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


def stamp_duty(price, first_time_buyer=False):
    """English SDLT for a main residence, rates from 1 April 2025."""
    if first_time_buyer and price <= 500_000:
        bands = [(300_000, 0.0), (500_000, 0.05)]
    else:
        bands = [(125_000, 0.0), (250_000, 0.02), (925_000, 0.05), (1_500_000, 0.10), (np.inf, 0.12)]
    tax, lower = 0.0, 0.0
    for upper, rate in bands:
        tax += max(0.0, min(price, upper) - lower) * rate
        lower = upper
    return tax


def payment(balance, rate, years_left):
    """Level yearly repayment that clears `balance` in `years_left` years."""
    # ponytail: yearly compounding, not monthly. Switch to monthly steps if payment precision matters.
    rate = np.maximum(rate, 1e-9)
    return balance * rate / (1 - (1 + rate) ** -years_left)


@dataclass
class Deal:
    price: float
    deposit_frac: float = 0.25
    rent_yield: float = 0.045  # first-year rent for the same home, as a share of price
    mortgage_rate: float = 0.04  # rate on the first fix
    fix_years: int = 5
    term_years: int = 25
    buy_cost_pct: float = 0.015  # legal, survey, lender fee
    sell_cost_pct: float = 0.02
    owner_cost_pct: float = 0.01  # maintenance, insurance, service charge, as a share of value
    first_time_buyer: bool = False
    cash: float | None = None  # starting cash for both households. None = exactly what the buyer needs

    @property
    def upfront(self):
        return self.price * (self.deposit_frac + self.buy_cost_pct) + stamp_duty(self.price, self.first_time_buyer)


@dataclass
class Prior:
    """What you claim not to know.

    Each long-run rate is equally likely anywhere between `low` and `high`: (low, high, yearly_sd).
    It is drawn once per simulation, so not knowing the long-run rate does not
    average away over the holding period. Narrow a range to take a view.
    """

    house: tuple = (-0.02, 0.06, 0.08)
    rent: tuple = (0.00, 0.06, 0.03)
    invest: tuple = (0.00, 0.14, 0.16)
    refix: tuple = (0.02, 0.08, 0.01)  # mortgage rate at each new fix
    link: tuple = (0.0, 1.0)  # how closely rent and house prices move together: 0 unrelated, 1 in step


def draw(prior, n, years, seed=None):
    """Yearly rate paths, shape (n, years), for house, rent, invest and refix."""
    # ponytail: only rent and house prices are linked. Add a full correlation matrix if rates-vs-prices linkage matters.
    rng = np.random.default_rng(seed)

    def normals():
        return rng.standard_normal((n, 1)), rng.standard_normal((n, years))

    def series(spec, z_mean, z_year):
        low, high, sd = spec
        return np.maximum(low + (high - low) * ndtr(z_mean) + sd * z_year, -0.9)

    link = rng.uniform(*prior.link, (n, 1))
    own = np.sqrt(1 - link**2)
    (rent_mean, rent_year), (house_mean, house_year) = normals(), normals()
    return {
        "rent": series(prior.rent, rent_mean, rent_year),
        "house": series(prior.house, link * rent_mean + own * house_mean, link * rent_year + own * house_year),
        "invest": series(prior.invest, *normals()),
        "refix": np.maximum(series(prior.refix, *normals()), 0.001),
    }


def simulate(deal, paths, ledger=None):
    """Owner wealth, renter wealth and the home's price at the end of each year, shape (n, years).

    Wealth is what each would hold if they cashed out that year. Pass a dict as `ledger`
    to also get where each household's money went over the whole period.
    """
    n, years = paths["house"].shape
    cash = deal.upfront if deal.cash is None else deal.cash
    if cash < deal.upfront:
        raise ValueError(f"cash {cash:,.0f} is less than the {deal.upfront:,.0f} needed to buy")

    house = np.full(n, float(deal.price))
    balance = house * (1 - deal.deposit_frac)
    rate = np.full(n, deal.mortgage_rate)
    rent = house * deal.rent_yield
    own_pot, rent_pot = np.full(n, cash - deal.upfront), np.full(n, float(cash))
    owner, renter, price = np.empty((n, years)), np.empty((n, years)), np.empty((n, years))
    paid_in = rent_paid = interest = running = 0.0

    for t in range(years):
        if t and t % deal.fix_years == 0:
            rate = paths["refix"][:, t]
        left = deal.term_years - t
        pay = payment(balance, rate, left) if left > 0 else 0.0
        own_cost = pay + house * deal.owner_cost_pct
        budget = np.maximum(own_cost, rent)
        paid_in, rent_paid = paid_in + budget, rent_paid + rent
        interest, running = interest + balance * rate, running + house * deal.owner_cost_pct
        growth = 1 + paths["invest"][:, t]
        own_pot = own_pot * growth + budget - own_cost
        rent_pot = rent_pot * growth + budget - rent
        balance = balance * (1 + rate) - pay
        house = house * (1 + paths["house"][:, t])
        rent = rent * (1 + paths["rent"][:, t])
        owner[:, t] = house * (1 - deal.sell_cost_pct) - balance + own_pot
        renter[:, t] = rent_pot
        price[:, t] = house
    # ponytail: no tax on investment returns (assumes ISA or pension wrapper). Add a tax drag if the pot outgrows the allowance.
    if ledger is not None:
        deposit = deal.price * deal.deposit_frac
        principal = deal.price - deposit - balance
        owner_saved, renter_saved = paid_in - interest - principal - running, paid_in - rent_paid
        ledger.update(
            cash=cash, paid_in=paid_in, rent=rent_paid, interest=interest, running_costs=running, principal=principal,
            buying_costs=deal.upfront - deposit, selling_costs=house * deal.sell_cost_pct, price_change=house - deal.price,
            owner_saved=owner_saved, owner_returns=own_pot - (cash - deal.upfront) - owner_saved,
            renter_saved=renter_saved, renter_returns=rent_pot - cash - renter_saved,
        )
    return owner, renter, price
