"""Build tidy CSVs in data/ from the unchanged publisher downloads in data/raw/.

Usage: uv run --no-project --with pandas --with openpyxl --with xlrd python -I build.py RAW_DIR OUT_DIR
Every number written comes from a file in RAW_DIR. Nothing is typed in by hand.
"""
import html
import re
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.simplefilter("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
LONDON = "E12000007"


def write(df, name):
    df.to_csv(OUT / name, index=False, lineterminator="\n")
    first, last = df.iloc[0, 0], df.iloc[-1, 0]
    print(f"wrote {name}: {len(df)} rows, {first} to {last}")


def iso(s):
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d")


def assert_monthly(dates, name):
    d = pd.to_datetime(pd.Series(list(dates)))
    p = d.dt.to_period("M")
    want = pd.period_range(p.iloc[0], p.iloc[-1], freq="M")
    assert len(p) == len(want) and (p.values == want.values).all(), f"{name}: not contiguous monthly"


def text_of(path):
    t = Path(path).read_text(encoding="utf-8", errors="replace")
    t = re.sub(r"(?is)<(script|style).*?</\1>", " ", t)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    return re.sub(r"\s+", " ", t)


# 1. HM Land Registry UK HPI: London flats and maisonettes -----------------------------------
h = pd.read_csv(RAW / "Average-prices-Property-Type-2026-09.csv")
l = h[h.Area_Code == LONDON].sort_values("Date")
assert (l.Region_Name == "London").all()
assert_monthly(l.Date, "hpi")
hpi = pd.DataFrame({
    "date": iso(l.Date),
    "flat_average_price_gbp": l.Flat_Average_Price.values,
    "flat_index": l.Flat_Index.values,
})
assert hpi.notna().all().all()
print("HPI flat index equals 100 on:", hpi[hpi.flat_index == 100].date.tolist())
write(hpi, "london_flat_price_hmlr_ukhpi.csv")
full = RAW / "UK-HPI-full-file-2026-09.csv"
if full.exists():  # one-off consistency check against the publisher's full file
    f = pd.read_csv(full)
    f = f[f.AreaCode == LONDON].copy()
    f["date"] = pd.to_datetime(f.Date, format="%d/%m/%Y").dt.strftime("%Y-%m-%d")
    m = hpi.merge(f[["date", "FlatPrice", "FlatIndex"]], on="date")
    assert len(m) == len(hpi) and (m.flat_average_price_gbp == m.FlatPrice).all() and (m.flat_index == m.FlatIndex).all()
    print("HPI: property-type file matches UK-HPI-full-file for all", len(m), "months")

# 2a. ONS Price Index of Private Rents (PIPR), London ---------------------------------------
from openpyxl import load_workbook

ws = load_workbook(RAW / "ons_pipr_monthly_price_statistics_2026-11-18.xlsx", read_only=True, data_only=True)["Table 1"]
rows = ws.iter_rows(values_only=True)
hdr = None
recs = []
for r in rows:
    if hdr is None:
        if r[0] == "Time period":
            hdr = list(r)
        continue
    if r[1] == LONDON:
        recs.append(r)
assert hdr[:8] == ["Time period", "Area code", "Area name", "Region or country name", "Index", "Monthly change", "Annual change", "Rental price"]
p = pd.DataFrame(recs, columns=hdr)
assert (p["Area name"] == "London").all()
p = p.replace({"[x]": None, "[z]": None})
pipr = pd.DataFrame({"date": iso(p["Time period"])})
pipr["index_jan2023_100"] = p["Index"]
pipr["annual_change_pct"] = p["Annual change"]
pipr["avg_rent_gbp_month"] = p["Rental price"]
for src, dst in [("one bed", "one_bed"), ("two bed", "two_bed"), ("three bed", "three_bed"),
                 ("four or more bed", "four_plus_bed"), ("detached", "detached"), ("semidetached", "semidetached"),
                 ("terraced", "terraced"), ("flat maisonette", "flat_maisonette")]:
    pipr[f"index_{dst}"] = p[f"Index {src}"]
    pipr[f"avg_rent_gbp_month_{dst}"] = p[f"Rental price {src}"]
assert_monthly(pipr.date, "pipr")
assert pipr.drop(columns="annual_change_pct").notna().all().all()
write(pipr, "london_rents_ons_pipr.csv")


# 2b/2c. ONS region-by-column workbooks (IPHRP, PIPR historical series) -----------------------
def london_column(path, sheet):
    d = pd.read_excel(path, sheet, header=None)
    hr = d.index[d[0].astype(str).str.startswith("Time period")][0]
    col = [c for c in d.columns if str(d.iloc[hr, c]).strip() == "London"]
    assert len(col) == 1 and d.iloc[hr + 1, col[0]] == LONDON, (path, sheet)
    body = d.iloc[hr + 2:]
    body = body[pd.to_datetime(body[0], errors="coerce").notna()]
    return pd.Series(pd.to_numeric(body[col[0]], errors="coerce").values, index=iso(body[0]).values)


f = RAW / "ons_iphrp_reference_table_january2024.xlsx"
i1, i2 = london_column(f, "Table 1"), london_column(f, "Table 2")
iphrp = pd.DataFrame({"date": i1.index, "index_jan2015_100": i1.values})
iphrp["annual_change_pct"] = iphrp.date.map(i2)
assert_monthly(iphrp.date, "iphrp")
assert iphrp.index_jan2015_100.notna().all()
write(iphrp, "london_rent_index_ons_iphrp.csv")

f = RAW / "ons_pipr_historical_series_2025-03-26.xlsx"
t1, t2, t3 = (london_column(f, s) for s in ("Table 1", "Table 2", "Table 3"))
hist = pd.DataFrame({"date": t1.index, "index_jan2023_100": t1.values})
hist["annual_change_pct"] = hist.date.map(t2)
hist["avg_rent_gbp_month"] = hist.date.map(t3)
assert_monthly(hist.date, "pipr_hist")
assert hist[["index_jan2023_100", "avg_rent_gbp_month"]].notna().all().all()
write(hist, "london_rents_ons_pipr_historical_series.csv")

# 2d. VOA / ONS Private Rental Market Statistics: London rent levels -----------------------
CATS = {"1": "room", "2": "studio", "3": "one_bedroom", "4": "two_bedrooms", "5": "three_bedrooms",
        "6": "four_or_more_bedrooms", "7": "all"}
WORDS = {"1": ["room"], "2": ["studio"], "3": ["one bed", "1 bed"], "4": ["two bed", "2 bed"],
         "5": ["three bed", "3 bed"], "6": ["four or more", "4 or more"], "7": []}
MONTHS = "January February March April May June July August September October November December".split()


def mnum(name):  # full or abbreviated month name
    return [m[:3].lower() for m in MONTHS].index(name[:3].lower()) + 1


def period(title):
    m = re.search(r"\b(\d{1,2})\s*(?:st|nd|rd|th)?\s+(\w+)\s+(\d{4})\s+(?:to|and)\s+(\d{1,2})\s*(?:st|nd|rd|th)?\s+(\w+)\s+(\d{4})", title)
    if m:
        a = pd.Timestamp(int(m[3]), mnum(m[2]), int(m[1]))
        b = pd.Timestamp(int(m[6]), mnum(m[5]), int(m[4]))
    else:
        m = re.search(r"12 months to (?:the )?end of\s+(\w+)\s+(\d{4})", title)
        assert m, f"no period in: {title}"
        b = pd.Timestamp(int(m[2]), mnum(m[1]), 1) + pd.offsets.MonthEnd(0)
        a = b - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    assert 364 <= (b - a).days <= 365, title  # every release is a 12-month window
    return a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d")


def check_cat(n, title):
    t = title.lower().replace('"', "").replace("'", "")
    t = t.split("summary of", 1)[1].split("recorded", 1)[0]
    if n == "7":
        assert not any(w in t for ws_ in WORDS.values() for w in ws_), title
    else:
        assert any(w in t for w in WORDS[n]), title
        if n == "1":
            assert "bed" not in t, title


prms = []


def workbook(path, publisher):
    x = pd.ExcelFile(path)
    got = 0
    for s in x.sheet_names:
        m = re.fullmatch(r"table\s*1\.([1-7])", s.strip().lower())
        if not m:
            continue
        n = m[1]
        d = pd.read_excel(x, s, header=None)
        cells = [str(v) for v in d.values.ravel() if isinstance(v, str)]
        titles = [re.sub(r"\s+", " ", c) for c in cells if re.search(rf"Table\s*1\.{n}\b", c) and "ummary" in c]
        assert len(titles) == 1, (path.name, s, titles)
        check_cat(n, titles[0])
        a, b = period(titles[0])
        hr = [i for i in d.index if any(str(v).strip().lower() == "count of rents" for v in d.loc[i])]
        assert len(hr) == 1, (path.name, s)
        names = {str(v).strip().lower(): c for c, v in d.loc[hr[0]].items() if isinstance(v, str)}
        lon = [i for i in d.index if any(str(v).strip().upper() == "LONDON" for v in d.loc[i])]
        assert len(lon) == 1 and LONDON in [str(v).strip() for v in d.loc[lon[0]]], (path.name, s)
        r = d.loc[lon[0]]
        cnt = [c for k, c in names.items() if k.startswith("count")]
        assert len(cnt) == 1, names
        mean_col = names["mean"] if "mean" in names else names["average"]  # older releases label the mean "Average"
        prms.append(dict(period_start=a, period_end=b, bedroom_category=CATS[n], count_of_rents=int(r[cnt[0]]),
                         mean_gbp_month=float(r[mean_col]), lower_quartile_gbp_month=float(r[names["lower quartile"]]),
                         median_gbp_month=float(r[names["median"]]), upper_quartile_gbp_month=float(r[names["upper quartile"]]),
                         publisher=publisher, source_file=str(path.relative_to(RAW)).replace("\\", "/")))
        got += 1
    assert got == 7, (path.name, x.sheet_names)


for f in sorted(RAW.glob("voa_prms_*.xls")):
    workbook(f, "VOA")
for f in sorted(RAW.glob("ons_prms_*.xls*")):
    workbook(f, "ONS")
NA = RAW / "voa_prms_national_archives"
for f in sorted(NA.glob("*.xls")):
    workbook(f, "VOA")
PAGES = {"110929-Table1.{}.csv": "release_page_110929_PrivateResidentialRentalMarketStatistics.html",
         "111027_PMR_Table1.{}.csv": "release_page_111027_PrivateRentalMarket.html",
         "120126-Table1.{}.csv": "release_page_120126_PrivateRentalMarket.html",
         "120823-Table1.{}.csv": "release_page_120823_PrivateResidentialRentalMarketStatistics.html",
         "121213-Table1.{}.csv": "release_page_121213_PrivateResidentialRentalMarketStatistics.html",
         "130228-Table1.{}.csv": "release_page_130328_PrivateRentalMarket.html"}
for pat, page in PAGES.items():
    txt = text_of(NA / page)
    for n in CATS:
        # the CSVs carry no title, so period and category come from the publisher's release page
        m = re.findall(rf"Table 1\.{n}: (Summary of .*? by Region for England)", txt)
        assert len(set(m)) == 1, (page, n, m)
        check_cat(n, m[0])
        a, b = period(m[0])
        assert pat.format(n) in (NA / page).read_text(encoding="utf-8", errors="replace").replace("%20", " "), (page, pat)
        c = pd.read_csv(NA / pat.format(n), thousands=",")
        c.columns = ["REGION" if str(k).strip().upper() == "AREA" else str(k).strip().upper() for k in c.columns]  # header names vary by release
        assert [k for k in c.columns if k != "BA_CODE"] == ["AREA_CODE", "REGION", "CNT", "AVG", "LQ", "MED", "UQ"], c.columns
        r = c[c.AREA_CODE == LONDON]
        assert len(r) == 1 and r.REGION.iloc[0] == "LONDON"
        r = r.iloc[0]
        prms.append(dict(period_start=a, period_end=b, bedroom_category=CATS[n], count_of_rents=int(r.CNT),
                         mean_gbp_month=float(r.AVG), lower_quartile_gbp_month=float(r.LQ), median_gbp_month=float(r.MED),
                         upper_quartile_gbp_month=float(r.UQ), publisher="VOA",
                         source_file=f"voa_prms_national_archives/{pat.format(n)}"))
prms = pd.DataFrame(prms).sort_values(["period_end", "bedroom_category"]).reset_index(drop=True)
assert not prms.duplicated(["period_end", "bedroom_category"]).any()
assert (prms.groupby("period_end").size() == 7).all()
print("PRMS releases:", prms.period_end.nunique(), "| period ends:", ", ".join(sorted(prms.period_end.unique())))
write(prms, "london_rent_levels_voa_ons_prms.csv")

# 2e. Hansard written answer, 24 April 1998: private rents, Greater London ---------------------
raw = (RAW / "hansard_1998-04-24_rents.html").read_text(encoding="utf-8")
assert "Family Expenditure Survey (FES) for years up to 1992 and from the Survey of English Housing (SEH)" in raw
seg = raw[raw.index("Average rents of tenants of private landlords"):]
seg = seg[:seg.index("Notes")]
assert "&#x00A3; a week" in seg and re.search(r"England</span></td>\s*<td><span[^>]*>Greater London", seg)
han = []
for per, eng, lon in re.findall(r"<tr>\s*<td>([^<]+)</td>\s*<td>([^<]+)</td>\s*<td>([^<]+)</td>\s*</tr>", seg):
    per = html.unescape(per).strip()
    y = int(per[:4])
    if len(per) == 4:  # FES, calendar year
        a, b, src = f"{y}-01-01", f"{y}-12-31", "Family Expenditure Survey"
    else:  # SEH, financial year April to March
        assert re.fullmatch(r"\d{4}\D\d{2}", per) and int(per[-2:]) == (y + 1) % 100, per
        a, b, src = f"{y}-04-01", f"{y + 1}-03-31", "Survey of English Housing"
    han.append(dict(period_start=a, period_end=b, period_label=per.replace("–", "-"),
                    avg_weekly_rent_gbp_england=float(eng), avg_weekly_rent_gbp_greater_london=float(lon), survey=src))
han = pd.DataFrame(han)
assert len(han) == 8 and (han.survey == "Family Expenditure Survey").sum() == 4
write(han, "private_rents_greater_london_hansard_1998.csv")

# 3a. Shiller: S&P 500 total return in US dollars -------------------------------------------
d = pd.read_excel(RAW / "shiller_ie_data.xls", "Data", header=None)
assert [d.iloc[7, c] for c in (0, 1, 2, 4)] == ["Date", "P", "D", "CPI"]
assert [str(d.iloc[r, 9]).strip() for r in (4, 5, 6, 7)] == ["Real", "Total", "Return", "Price"]
s = d[pd.to_numeric(d[0], errors="coerce").notna()].iloc[:, [0, 1, 2, 4, 5, 9]].astype(float)
s.columns = ["ym", "p", "div", "cpi", "frac", "real_tr"]
yr = s.ym.astype(int)
mo = ((s.ym - yr) * 100).round().astype(int)
assert ((yr + (mo - 0.5) / 12 - s.frac).abs() < 1e-3).all()  # Shiller's own date fraction agrees
s["date"] = [f"{y}-{m:02d}-01" for y, m in zip(yr, mo)]
assert_monthly(s.date, "shiller")
dropped = s[s["div"].isna()].date.tolist()
s = s[s["div"].notna()].reset_index(drop=True)
assert_monthly(s.date, "shiller with dividends")
growth = (s.p + s["div"] / 12) / s.p.shift(1)  # reinvest one twelfth of the annualised dividend each month
tr = growth.fillna(1.0).cumprod()
base = tr[s.date == "1995-01-01"].iloc[0]
s["tr"] = tr / base * 100
chk = s.real_tr * s.cpi  # Shiller's real total return price re-inflated by his CPI
rel = (s.tr / s.tr.iloc[0]) / (chk / chk.iloc[0]) - 1
assert rel.abs().max() < 1e-6, rel.abs().max()
print(f"Shiller: nominal TR matches Shiller's real TR column x CPI, max rel diff {rel.abs().max():.1e}; rows without dividend dropped: {dropped}")
shiller = pd.DataFrame({"date": s.date, "sp500_price_usd_monthly_avg": s.p, "dividend_usd_annualised": s["div"],
                        "us_cpi": s.cpi, "total_return_index_usd_jan1995_100": s.tr})
write(shiller, "sp500_total_return_usd_shiller.csv")

# 3b / 4. Bank of England series -----------------------------------------------------------
BOE = {"IUMBV34": ("boe_mortgage_rate_2y_fixed_75ltv.csv", "rate_pct"),
       "IUMBV42": ("boe_mortgage_rate_5y_fixed_75ltv.csv", "rate_pct"),
       "XUMAUSS": ("gbpusd_boe_monthly_average.csv", "usd_per_gbp"),
       "XUMLUSS": ("gbpusd_boe_month_end.csv", "usd_per_gbp")}
boe = {}
for code, (name, col) in BOE.items():
    b = pd.read_csv(RAW / f"boe_{code}.csv")
    assert list(b.columns) == ["DATE", code] and b[code].notna().all()
    o = pd.DataFrame({"date": pd.to_datetime(b.DATE, format="%d %b %Y").dt.strftime("%Y-%m-%d"), col: b[code]})
    assert_monthly(o.date, code)
    boe[code] = o
    write(o, name)

# 3c. Federal Reserve Board H.10 daily rates, aggregated to months ---------------------------
MON = {m[:3].upper(): i + 1 for i, m in enumerate(MONTHS)}
days = []
for name in ("frb_h10_dat96_uk.htm", "frb_h10_dat00_uk.htm"):
    t = text_of(RAW / name)
    assert "$US/POUND STERLING" in t or "Rates in U.S. dollars per Great British Pound" in t, name  # unit stated on the page
    for dd, mm, yy, v in re.findall(r"\b(\d{1,2})-\s*([A-Za-z]{3})-\s*(\d{2})\s+(ND|\d+\.\d+)", t):
        y = int(yy) + (1900 if int(yy) >= 90 else 2000)
        days.append((pd.Timestamp(y, MON[mm.upper()], int(dd)), None if v == "ND" else float(v)))
fx = pd.DataFrame(days, columns=["day", "rate"]).sort_values("day")
assert not fx.day.duplicated().any() and fx.day.is_monotonic_increasing
fx = fx.dropna()
g = fx.groupby(fx.day.dt.to_period("M")).rate
frb = pd.DataFrame({"date": [f"{p.year}-{p.month:02d}-01" for p in g.mean().index],
                    "usd_per_gbp_monthly_average": g.mean().round(4).values,
                    "usd_per_gbp_last_business_day": g.last().values,
                    "last_observation_date": fx.groupby(fx.day.dt.to_period("M")).day.max().dt.strftime("%Y-%m-%d").values,
                    "n_daily_observations": g.count().values})
frb["complete_month"] = [True] * (len(frb) - 1) + [False]  # the final month is still in progress
assert_monthly(frb.date, "frb")
assert frb.n_daily_observations.iloc[:-1].between(17, 23).all()
write(frb, "gbpusd_frb_h10_monthly.csv")
cmp_ = boe["XUMAUSS"].assign(m=lambda x: x.date.str[:7]).merge(frb.assign(m=frb.date.str[:7])[frb.complete_month], on="m")
diff = (cmp_.usd_per_gbp / cmp_.usd_per_gbp_monthly_average - 1).abs()
print(f"FX cross-check: BoE XUMAUSS vs FRB monthly mean over {len(cmp_)} months, max abs diff {diff.max():.3%}, mean {diff.mean():.3%}")

# 5. ONS CPI all items index (D7BT) ----------------------------------------------------------
lines = (RAW / "ons_cpi_d7bt_mm23.csv").read_text(encoding="utf-8").splitlines()
assert lines[0] == '"Title","CPI INDEX 00: ALL ITEMS 2015=100"' and lines[1] == '"CDID","D7BT"'
cpi = [(f"{m[1]}-{MON[m[2]]:02d}-01", float(m[3])) for m in (re.fullmatch(r'"(\d{4}) ([A-Z]{3})","([\d.]+)"', x) for x in lines) if m]
cpi = pd.DataFrame(cpi, columns=["date", "cpi_index_2015_100"])
assert_monthly(cpi.date, "cpi")
write(cpi, "uk_cpi_ons_d7bt.csv")
print("OK")
