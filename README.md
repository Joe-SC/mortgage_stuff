# rentbuy

Buy versus rent under uncertainty. Both households start with the same cash and spend the same amount each year. The household with the lower housing cost invests the difference. Long-run rates come from flat "no view" ranges.

## Layout

| Path | Contents |
|---|---|
| `src/rentbuy/` | The package: `Deal`, `Prior`, `draw`, `simulate`, `stamp_duty`, `payment`. |
| `tests/` | Plain-assert checks of the package. |
| `studies/` | Self-contained analyses that use the package. Each folder has its code, its charts and its text. |
| `studies/london_flat/` | Buy or rent a £450,000 London flat: 14 charts and the text that links them. |
| `studies/flexibility/` | One house, sweep of years before moving. |
| `scripts/` | `build_data.py` rebuilds `data/` from the publisher downloads. |
| `data/` | Tidy public CSVs. Sources and licences are in `data/SOURCES.md`. |
| `notebooks/` | Notebooks that use the package go here. |
| `notebooks/legacy/` | The notebooks from before the rebuild, with the old modules they import. They do not use the package. |

## Run

```
uv sync
uv run python tests/test_rentbuy.py     # prints ok
uv run python studies/london_flat/study.py     # charts 1 to 6 and 10 to 14
uv run python studies/london_flat/explain.py   # charts 7 to 9
uv run python studies/flexibility/flexibility.py
```

## Use with your own numbers

```python
from rentbuy import Deal, Prior, draw, simulate

deal = Deal(price=510_000, deposit_frac=0.25, mortgage_rate=0.04, rent_yield=2_500 * 12 / 510_000)
owner, renter, price = simulate(deal, draw(Prior(), n=20_000, years=15, seed=0))
print((owner[:, -1] > renter[:, -1]).mean())   # fraction of possible futures where the buyer is ahead
```
