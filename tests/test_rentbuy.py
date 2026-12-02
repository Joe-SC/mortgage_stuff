"""Run with: uv run python test_rentbuy.py"""
import numpy as np

from rentbuy import Deal, Prior, draw, payment, simulate, stamp_duty

assert stamp_duty(575_000) == 18_750
assert stamp_duty(510_000) == 15_500
assert stamp_duty(450_000, first_time_buyer=True) == 7_500
assert stamp_duty(510_000, first_time_buyer=True) == 15_500  # relief stops above 500k

# A repayment mortgage clears exactly at the end of its term.
balance = 382_500.0
for year in range(25):
    balance = balance * 1.04 - payment(balance, 0.04, 25 - year)
assert abs(balance) < 1e-6

# With no growth, no returns, no interest, no costs and no rent, buying and renting must tie.
zeros = np.zeros((3, 10))
frictionless = Deal(price=100_000, rent_yield=0, mortgage_rate=0, buy_cost_pct=0, sell_cost_pct=0, owner_cost_pct=0)
owner, renter, _ = simulate(frictionless, dict(house=zeros, rent=zeros, invest=zeros, refix=zeros))
assert np.allclose(owner, renter, atol=1e-3)

# The link sets how closely long-run rent and house price growth move together, and leaves each prior flat.
def long_run(link):
    paths = draw(Prior(link=(link, link)), 20_000, 30, seed=1)
    return paths["rent"].mean(axis=1), paths["house"].mean(axis=1)


rent, house = long_run(0)
assert abs(np.corrcoef(rent, house)[0, 1]) < 0.03
rent, house = long_run(1)
assert np.corrcoef(rent, house)[0, 1] > 0.95  # not exactly 1: the two series have different yearly noise
assert abs(house.mean() - 0.02) < 0.002 and abs(np.percentile(house, 25) - 0.0) < 0.004

# The ledger accounts for every pound: money in equals money gone plus wealth at the end, for both households.
deal, flows = Deal(price=450_000, rent_yield=0.055, cash=200_000), {}
owner, renter, _ = simulate(deal, draw(Prior(), 200, 12, seed=2), flows)
money_in = flows["cash"] + flows["paid_in"]
gone = flows["buying_costs"] + flows["interest"] + flows["running_costs"] + flows["selling_costs"]
assert np.allclose(money_in + flows["owner_returns"] + flows["price_change"], gone + owner[:, -1])
assert np.allclose(money_in + flows["renter_returns"], flows["rent"] + renter[:, -1])

print("ok")
