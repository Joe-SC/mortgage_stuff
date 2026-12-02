# Data sources

**Rule for this folder.** Only publicly available data that anyone can download free and without a login, taken from the original publisher (HM Land Registry, ONS, Bank of England, Federal Reserve Board, Robert Shiller's site, GOV.UK, UK Parliament, and the UK Government Web Archive for pages the publisher has retired). No employer or internal system, no MCP connector, no Snowflake, Datastream, Bloomberg, S&P Global, Morningstar, or anything licensed, paywalled or behind a sign-in. Every number in every CSV was parsed from a file in `raw/`. No figure was typed from memory or from a search snippet.

All files were retrieved on **2026-11-27**. Raw downloads are unchanged in `raw/`. The tidy CSVs were written by `scripts/build_data.py`, run as `uv run --no-project --with pandas --with openpyxl --with xlrd python -I scripts/build_data.py data/raw data`.

Date convention: for monthly series a date of `YYYY-MM-01` labels the whole month. The Bank of England files keep the publisher's month-end date.

## Licence and redistribution summary

Four tidy files with unconfirmed redistribution terms are not in the repository: the two Bank of England exchange-rate files, the Hansard 1998 file and the VOA rent-levels file. No study uses them. `scripts/build_data.py` rebuilds them from the publisher downloads.

| Tidy file | Licence | OK to redistribute in a public GitHub repo? |
|---|---|---|
| `london_flat_price_hmlr_ukhpi.csv` | Open Government Licence v3.0 | Yes, with the HM Land Registry attribution statement below |
| `london_rents_ons_pipr.csv` | Open Government Licence v3.0 (ONS) | Yes, with attribution to ONS |
| `london_rent_index_ons_iphrp.csv` | Open Government Licence v3.0 (ONS) | Yes, with attribution to ONS |
| `london_rents_ons_pipr_historical_series.csv` | Open Government Licence v3.0 (ONS) | Yes, with attribution to ONS |
| `london_rent_levels_voa_ons_prms.csv` | OGL v3.0 for the GOV.UK and ONS releases. Crown copyright for the nine 2011 to 2013 releases held in the National Archives | Yes for the GOV.UK and ONS rows. Probably yes for the archived rows, but the archived pages say only "Crown Copyright" and do not name the OGL |
| `private_rents_greater_london_hansard_1998.csv` | Parliamentary Copyright | Unconfirmed. The site says "Material on this site remains under Parliamentary Copyright". The Open Parliament Licence page returned HTTP 403, so I could not confirm its terms |
| `sp500_total_return_usd_shiller.csv` | No licence stated | Not explicitly permitted. Neither shillerdata.com nor the spreadsheet grants reuse rights. Treat as unlicensed |
| `boe_mortgage_rate_2y_fixed_75ltv.csv`, `boe_mortgage_rate_5y_fixed_75ltv.csv` | Open Government Licence (Bank of England Database terms) | Yes, with attribution to the Bank of England |
| `gbpusd_boe_monthly_average.csv`, `gbpusd_boe_month_end.csv` | Bank of England Database terms, with an exclusion for some exchange rate data | Unconfirmed. The Bank's legal page says "selected exchange rate data and series are excluded from this licence" and does not list which. Use the Federal Reserve file instead in a public repo, or ask the Bank |
| `gbpusd_frb_h10_monthly.csv` | Public domain | Yes. The Board asks to be cited as the source |
| `uk_cpi_ons_d7bt.csv` | Open Government Licence v3.0 (ONS) | Yes, with attribution to ONS |

The same answers apply to the matching files in `raw/`. Licence wording was read from pages fetched on the retrieval date: `https://www.gov.uk/government/publications/about-the-uk-house-price-index/about-the-uk-house-price-index` (section 7), `https://www.ons.gov.uk/help/termsandconditions`, the GOV.UK page footer, `https://www.bankofengland.co.uk/legal`, `https://www.federalreserve.gov/disclaimer.htm`, and `https://api.parliament.uk/historic-hansard/`.

---

## 1. London average price of flats and maisonettes

**File:** `london_flat_price_hmlr_ukhpi.csv` (columns `date`, `flat_average_price_gbp`, `flat_index`)

- **Publisher:** HM Land Registry, UK House Price Index (September 2026 edition).
- **URL:** https://publicdata.landregistry.gov.uk/market-trend-data/house-price-index-data/Average-prices-Property-Type-2026-09.csv (linked from https://www.gov.uk/government/statistical-data-sets/uk-house-price-index-data-downloads-september-2026)
- **Raw file:** `raw/Average-prices-Property-Type-2026-09.csv`
- **Units:** pounds sterling. The index reads 100.0 in January 2023.
- **Frequency and coverage:** monthly, 1995-01 to 2026-09, 381 rows, no gaps.
- **Licence:** Open Government Licence v3.0. Required attribution: "Contains HM Land Registry data © Crown copyright and database right 2020. This data is licensed under the Open Government Licence v3.0."
- **Transformation:** kept rows with `Area_Code` E12000007 (London region) and the columns `Flat_Average_Price` and `Flat_Index`. Nothing recalculated.
- **Caveats:** HM Land Registry warns that recent months "can be revised" as late registrations arrive, so the last few months are provisional. Each new monthly edition can revise history. I checked that the flat price and index agree with the publisher's `UK-HPI-full-file-2026-09.csv` for all 381 months, then deleted that 35 MB duplicate.

## 2. London private rents

### 2a. ONS Price Index of Private Rents (PIPR)

**File:** `london_rents_ons_pipr.csv`

- **Publisher:** Office for National Statistics. Published 18 November 2026.
- **URL:** https://www.ons.gov.uk/file?uri=/economy/inflationandpriceindices/datasets/priceindexofprivaterentsukmonthlypricestatistics/18november2026/priceindexofprivaterentsukmonthlypricestatistics10.xlsx
- **Raw file:** `raw/ons_pipr_monthly_price_statistics_2026-11-18.xlsx` (sheet "Table 1")
- **Units:** index with January 2023 = 100, annual change in percent, average rent in pounds per month rounded to the nearest pound.
- **Frequency and coverage:** monthly, 2015-01 to 2026-10, 142 rows. Annual change is blank for 2015 because there is no year-earlier value.
- **Licence:** Open Government Licence v3.0.
- **Transformation:** kept rows with area code E12000007. Kept the index and the rental price for all properties and for each bedroom and property-type breakdown (`one_bed`, `two_bed`, `three_bed`, `four_plus_bed`, `detached`, `semidetached`, `terraced`, `flat_maisonette`), plus the overall annual change. Monthly change columns dropped. `[x]` became blank.
- **Caveats:** ONS labels these "official statistics in development". Not seasonally adjusted. ONS says it "covers both new and existing tenancies", so it is not a measure of asking rents on new lets.

### 2b. ONS Index of Private Housing Rental Prices (IPHRP), the predecessor

**File:** `london_rent_index_ons_iphrp.csv` (columns `date`, `index_jan2015_100`, `annual_change_pct`)

- **Publisher:** Office for National Statistics. Final edition, published 14 February 2024. Discontinued.
- **URL:** https://www.ons.gov.uk/file?uri=/economy/inflationandpriceindices/datasets/indexofprivatehousingrentalpricesreferencetables/current/iphrpreferencetablejanuary2024accessible1.xlsx
- **Raw file:** `raw/ons_iphrp_reference_table_january2024.xlsx` (sheets "Table 1" and "Table 2")
- **Units:** index with January 2015 = 100, annual change in percent.
- **Frequency and coverage:** monthly, 2005-01 to 2024-01, 229 rows. Annual change starts 2006-01.
- **Licence:** Open Government Licence v3.0.
- **Transformation:** kept the London column from each sheet. Not spliced to PIPR.
- **Caveats:** ONS calls it experimental. It has no rent levels, only an index. Different base month and different methodology from PIPR, so the two files must not be compared level for level.

### 2c. ONS PIPR historical series (ONS's own chain-link, kept separate)

**File:** `london_rents_ons_pipr_historical_series.csv` (columns `date`, `index_jan2023_100`, `annual_change_pct`, `avg_rent_gbp_month`)

- **Publisher:** Office for National Statistics. Published 26 March 2025.
- **URL:** https://www.ons.gov.uk/file?uri=/economy/inflationandpriceindices/datasets/priceindexofprivaterentsukhistoricalseries/26march2025/priceindexofprivaterentsukhistoricalseries.xlsx
- **Raw file:** `raw/ons_pipr_historical_series_2025-03-26.xlsx` (sheets "Table 1", "Table 2", "Table 3")
- **Units:** index with January 2023 = 100, annual change in percent, average rent in pounds per month.
- **Frequency and coverage:** monthly, 2005-01 to 2025-02, 242 rows.
- **Licence:** Open Government Licence v3.0.
- **Transformation:** kept the London column from each sheet. The splice is ONS's, not mine.
- **Caveats:** this is an extra beyond the request. ONS chain-linked IPHRP (before 2015) to PIPR (2015 onward), so there is a methodology break between December 2014 and January 2015. ONS built the pre-2015 rent levels by applying the chained index to the January 2023 PIPR rent, and advises caution with them. From 2015-01 to 2025-02 this file is identical to `london_rents_ons_pipr.csv` (checked, zero difference in index and rent).

### 2d. London monthly rent levels, overall and by bedroom count

**File:** `london_rent_levels_voa_ons_prms.csv` (columns `period_start`, `period_end`, `bedroom_category`, `count_of_rents`, `mean_gbp_month`, `lower_quartile_gbp_month`, `median_gbp_month`, `upper_quartile_gbp_month`, `publisher`, `source_file`)

- **Publisher:** Valuation Office Agency for periods ending June 2011 to March 2019, then Office for National Statistics for periods ending September 2019 to September 2023. Series name: Private Rental Market Statistics.
- **Units:** pounds per month. `count_of_rents` is the sample size.
- **Frequency and coverage:** 29 releases, each a rolling 12-month window. Quarterly windows ending 2011-06 to 2013-03, then one ending 2013-09, then every six months to 2023-09. Seven categories per release: `all`, `room`, `studio`, `one_bedroom`, `two_bedrooms`, `three_bedrooms`, `four_or_more_bedrooms`. 203 rows.
- **Licence:** see the summary table.
- **Transformation:** from each release's Table 1.1 to 1.7 kept the row for London (E12000007). The period was parsed from each table title. For the six early releases published as bare CSVs, the period and category came from the publisher's archived release page, saved as `raw/voa_prms_national_archives/release_page_*.html`. No values recalculated.
- **Caveats:** windows overlap, so consecutive rows are not independent. The publishers say the sample "is not statistical and may not be consistent over time; as such, these data should not be compared across time periods", and earlier releases call them "simple price averages and not suitable for comparisons over time due to the changing composition of the underlying data". Counts are rounded to the nearest 10 in later releases. There is no release for the 12 months to June 2013. The series ended with the September 2023 window. The mean is labelled "Average" in older files. `raw/voa_private_rental_market_previous_releases.pdf` is the GOV.UK index that points to the archived releases.

| Period | Publisher | Raw file | URL |
|---|---|---|---|
| 2010-07-01 to 2011-06-30 | VOA | `voa_prms_national_archives/110929-Table1.N.csv` | https://webarchive.nationalarchives.gov.uk/ukgwa/20141002130923id_/http://www.voa.gov.uk/corporate/_dataSources/110929-Table1.N.csv (N = 1 to 7) |
| 2010-10-01 to 2011-09-30 | VOA | `voa_prms_national_archives/111027_PMR_Table1.N.csv` | https://webarchive.nationalarchives.gov.uk/ukgwa/20141002130923id_/http://www.voa.gov.uk/corporate/_dataSources/111027_PMR_Table1.N.csv (N = 1 to 7) |
| 2011-01-01 to 2011-12-31 | VOA | `voa_prms_national_archives/120126-Table1.N.csv` | https://webarchive.nationalarchives.gov.uk/ukgwa/20141002130923id_/http://www.voa.gov.uk/corporate/_dataSources/120126-Table1.N.csv (N = 1 to 7) |
| 2011-04-01 to 2012-03-31 | VOA | `voa_prms_national_archives/120531-All_Tables.xls` | https://webarchive.nationalarchives.gov.uk/ukgwa/20141002130923id_/http://www.voa.gov.uk/corporate/_downloads/xls/120531-All%20Tables.xls |
| 2011-07-01 to 2012-06-30 | VOA | `voa_prms_national_archives/120823-Table1.N.csv` | https://webarchive.nationalarchives.gov.uk/ukgwa/20141002130923id_/http://www.voa.gov.uk/corporate/_dataSources/120823-Table1.N.csv (N = 1 to 7) |
| 2011-10-01 to 2012-09-30 | VOA | `voa_prms_national_archives/121213-Table1.N.csv` | https://webarchive.nationalarchives.gov.uk/ukgwa/20141002130923id_/http://www.voa.gov.uk/corporate/_dataSources/121213-Table1.N.csv (N = 1 to 7) |
| 2012-01-01 to 2012-12-31 | VOA | `voa_prms_national_archives/130228-Table1.N.csv` | https://webarchive.nationalarchives.gov.uk/ukgwa/20141002130923id_/http://www.voa.gov.uk/corporate/_dataSources/130228-Table1.N.csv (N = 1 to 7) |
| 2012-04-01 to 2013-03-31 | VOA | `voa_prms_national_archives/130530-AllTables.xls` | https://webarchive.nationalarchives.gov.uk/ukgwa/20141002130923id_/http://www.voa.gov.uk/corporate/_downloads/xls/130530-AllTables.xls |
| 2012-10-01 to 2013-09-30 | VOA | `voa_prms_national_archives/131212_AllTables.xls` | https://webarchive.nationalarchives.gov.uk/ukgwa/20141002130923id_/http://www.voa.gov.uk/corporate/_downloads/xls/131212_AllTables.xls |
| 2013-04-01 to 2014-03-31 | VOA | `voa_prms_2013-04_to_2014-03_PRM_Q12014_AllTables.xls` | https://assets.publishing.service.gov.uk/media/5a7ecca1ed915d74e622687b/PRM_Q12014_AllTables.xls |
| 2013-10-01 to 2014-09-30 | VOA | `voa_prms_2013-10_to_2014-09_141211_Publication_AllTables.xls` | https://assets.publishing.service.gov.uk/media/5a7d605240f0b60aaa2940ce/141211_Publication_AllTables.xls |
| 2014-04-01 to 2015-03-31 | VOA | `voa_prms_2014-04_to_2015-03_PRM_-_AllTables.xls` | https://assets.publishing.service.gov.uk/media/5a80c468e5274a2e8ab520b3/PRM_-_AllTables.xls |
| 2014-10-01 to 2015-09-30 | VOA | `voa_prms_2014-10_to_2015-09_151210_Publication_AllTables.xls` | https://assets.publishing.service.gov.uk/media/5a80e60c40f0b62305b8dc57/151210_Publication_AllTables.xls |
| 2015-04-01 to 2016-03-31 | VOA | `voa_prms_2015-04_to_2016-03_160519_Publication_AllTables.xls` | https://assets.publishing.service.gov.uk/media/5a8164b940f0b62302697104/160519_Publication_AllTables.xls |
| 2015-10-01 to 2016-09-30 | VOA | `voa_prms_2015-10_to_2016-09_Publication_AllTables_17112016.xls` | https://assets.publishing.service.gov.uk/media/5a81675de5274a2e87dbd717/Publication_AllTables_17112016.xls |
| 2016-04-01 to 2017-03-31 | VOA | `voa_prms_2016-04_to_2017-03_Publication_AllTables_22062017.xls` | https://assets.publishing.service.gov.uk/media/5a74fd6ee5274a59fa7168ac/Publication_AllTables_22062017.xls |
| 2016-10-01 to 2017-09-30 | VOA | `voa_prms_2016-10_to_2017-09_Publication_AllTables_14122017.xls` | https://assets.publishing.service.gov.uk/media/5a82a1a8e5274a2e8ab58889/Publication_AllTables_14122017.xls |
| 2017-04-01 to 2018-03-31 | VOA | `voa_prms_2017-04_to_2018-03_Publication_AllTables_07062018.xls` | https://assets.publishing.service.gov.uk/media/5b17a330ed915d2cb78ace15/Publication_AllTables_07062018.xls |
| 2017-10-01 to 2018-09-30 | VOA | `voa_prms_2017-10_to_2018-09_Publication_AllTables_13122018.xls` | https://assets.publishing.service.gov.uk/media/5c0f949040f0b60c70c4b9f4/Publication_AllTables_13122018.xls |
| 2018-04-01 to 2019-03-31 | VOA | `voa_prms_2018-04_to_2019-03_Publication_AllTables_200619.xls` | https://assets.publishing.service.gov.uk/media/5d0a115f40f0b6200f963acc/Publication_AllTables_200619.xls |
| 2018-10-01 to 2019-09-30 | ONS | `ons_prms_october2018toseptember2019_privaterentalmarketstatistics13122019.xls` | https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/housing/datasets/privaterentalmarketsummarystatisticsinengland/october2018toseptember2019/privaterentalmarketstatistics13122019.xls |
| 2019-04-01 to 2020-03-31 | ONS | `ons_prms_april2019tomarch2020_privaterentalmarketstatistics17062020.xls` | https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/housing/datasets/privaterentalmarketsummarystatisticsinengland/april2019tomarch2020/privaterentalmarketstatistics17062020.xls |
| 2019-10-01 to 2020-09-30 | ONS | `ons_prms_october2019toseptember2020_privaterentalmarketstatistics11122020.xls` | https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/housing/datasets/privaterentalmarketsummarystatisticsinengland/october2019toseptember2020/privaterentalmarketstatistics11122020.xls |
| 2020-04-01 to 2021-03-31 | ONS | `ons_prms_april2020tomarch2021_privaterentalmarketstatistics210616.xls` | https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/housing/datasets/privaterentalmarketsummarystatisticsinengland/april2020tomarch2021/privaterentalmarketstatistics210616.xls |
| 2020-10-01 to 2021-09-30 | ONS | `ons_prms_october2020toseptember2021_privaterentalmarketstatistics211215.xls` | https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/housing/datasets/privaterentalmarketsummarystatisticsinengland/october2020toseptember2021/privaterentalmarketstatistics211215.xls |
| 2021-04-01 to 2022-03-31 | ONS | `ons_prms_1april2021to31march2022_privaterentalmarketstatistics22062022.xlsx` | https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/housing/datasets/privaterentalmarketsummarystatisticsinengland/1april2021to31march2022/privaterentalmarketstatistics22062022.xlsx |
| 2021-10-01 to 2022-09-30 | ONS | `ons_prms_october2021toseptember2022_privaterentalmarketstatistics221214.xlsx` | https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/housing/datasets/privaterentalmarketsummarystatisticsinengland/october2021toseptember2022/privaterentalmarketstatistics221214.xlsx |
| 2022-04-01 to 2023-03-31 | ONS | `ons_prms_april2022tomarch2023_privaterentalmarketstatistics230621.xls` | https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/housing/datasets/privaterentalmarketsummarystatisticsinengland/april2022tomarch2023/privaterentalmarketstatistics230621.xls |
| 2022-10-01 to 2023-09-30 | ONS | `ons_prms_october2022toseptember2023_privaterentalmarketstatistics231220.xls` | https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/housing/datasets/privaterentalmarketsummarystatisticsinengland/october2022toseptember2023/privaterentalmarketstatistics231220.xls |

The National Archives rows use the archive's `id_` replay mode, which returns the original bytes as the VOA published them. The archive redirects the timestamp to its nearest capture on 2 October 2014.

### 2e. Official London rent levels before 2005

**File:** `private_rents_greater_london_hansard_1998.csv` (columns `period_start`, `period_end`, `period_label`, `avg_weekly_rent_gbp_england`, `avg_weekly_rent_gbp_greater_london`, `survey`)

- **Publisher:** UK Parliament, Hansard. House of Commons written answer by Mr Raynsford to Dr Tonge, HC Deb 24 April 1998 vol 310 cc707-8W, "Average rents of tenants of private landlords, 1989 to 1996-97".
- **URL:** https://api.parliament.uk/historic-hansard/written-answers/1998/apr/24/rents
- **Raw file:** `raw/hansard_1998-04-24_rents.html`
- **Units:** pounds **per week** (the other rent files are per month), whole pounds.
- **Frequency and coverage:** annual, 8 rows. Calendar years 1989 to 1992 from the Family Expenditure Survey, then financial years 1993-94 to 1996-97 from the Survey of English Housing. There is no row for January to March 1993.
- **Licence:** Parliamentary Copyright. See the summary table.
- **Transformation:** parsed the table from the HTML. Added ISO start and end dates for each period and the survey name, both taken from the wording of the answer.
- **Caveats:** this stops at 1996-97, so it is the mid 1990s rather than 2000. The answer's notes say the averages exclude rent-free lettings, include water rates and services where paid with the rent, and that Greater London figures carry more sampling variability, so single-year movements are unreliable. Survey means of all private tenancies are not comparable with the VOA or ONS administrative figures.

**Not found:** no official, freely downloadable London private rent level for 1997 to 2004. See "Gaps" below.

## 3. S&P 500 total return and the pound-dollar exchange rate

### 3a. S&P 500 total return, US dollars

**File:** `sp500_total_return_usd_shiller.csv` (columns `date`, `sp500_price_usd_monthly_avg`, `dividend_usd_annualised`, `us_cpi`, `total_return_index_usd_jan1995_100`)

- **Publisher:** Robert J. Shiller, "Stock Market Data Used in Irrational Exuberance", as updated.
- **URL:** https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/249997aa-1eef-4237-93ec-2d319f7881ab/ie_data.xls?ver=1794837439406 (the download link on https://shillerdata.com/)
- **Raw file:** `raw/shiller_ie_data.xls` (sheet "Data")
- **Units:** US dollars. The total return index is set to 100 in January 1995.
- **Frequency and coverage:** monthly, 1871-01 to 2026-09, 1869 rows.
- **Licence:** none stated. The file carries only a disclaimer of accuracy. See the summary table.
- **Transformation:** this is the one derived series. Columns `P`, `D` and `CPI` are copied. The total return index is the cumulative product of `(P[t] + D[t] / 12) / P[t-1]`, which reinvests one twelfth of Shiller's annualised dividend each month, then rescaled so January 1995 = 100. Check: the result equals Shiller's own "Real Total Return Price" column multiplied by his CPI, to a relative difference of 1e-14 across the whole history.
- **Caveats:** Shiller's prices are "monthly averages of daily closing prices", so returns are average to average, not month end to month end, and will differ from the official S&P 500 Total Return index. Dividends are four-quarter totals with "linear interpolation to monthly figures". No tax, fees or withholding. The raw file also has price-only rows for 2026-10 and 2026-11 (the November value is a single close, per the file's own note "Nov price is Nov 12th close"). They have no dividend, so they are left out. The older Yale address (`http://www.econ.yale.edu/~shiller/data/ie_data.xls`) still works but stops at September 2023, so it was not used.

### 3b. Pound-dollar exchange rate, Bank of England

**Files:** `gbpusd_boe_monthly_average.csv` and `gbpusd_boe_month_end.csv` (columns `date`, `usd_per_gbp`)

- **Publisher:** Bank of England, Statistical Interactive Database. Series XUMAUSS "Monthly average Spot exchange rate - US$ into Sterling" and XUMLUSS "End month Spot exchange rate - US$ into Sterling".
- **URLs:** https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp?csv.x=yes&Datefrom=01/Jan/1963&Dateto=now&SeriesCodes=XUMAUSS&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N and the same with `SeriesCodes=XUMLUSS`.
- **Raw files:** `raw/boe_XUMAUSS.csv`, `raw/boe_XUMLUSS.csv`. Series titles are in `raw/boe_series_titles.csv` (same address with all four codes and `CSVF=TT`).
- **Units:** US dollars per pound.
- **Frequency and coverage:** monthly, 1975-01 to 2026-10, 622 rows each.
- **Licence:** see the summary table. Redistribution is unconfirmed for exchange rates.
- **Transformation:** date reformatted from `31 Jan 1975` to ISO. Values unchanged.
- **Caveats:** to convert the Shiller index to sterling, divide by the monthly average rate, because Shiller's prices are monthly averages too.

### 3c. Pound-dollar exchange rate, Federal Reserve Board (redistributable alternative)

**File:** `gbpusd_frb_h10_monthly.csv` (columns `date`, `usd_per_gbp_monthly_average`, `usd_per_gbp_last_business_day`, `last_observation_date`, `n_daily_observations`, `complete_month`)

- **Publisher:** Board of Governors of the Federal Reserve System, H.10 Foreign Exchange Rates, United Kingdom historical rates. This is the source agency for the pound-dollar series that FRED carries.
- **URLs:** https://www.federalreserve.gov/releases/h10/hist/dat96_uk.htm (1990 to 1999) and https://www.federalreserve.gov/releases/h10/hist/dat00_uk.htm (2000 onward, release dated 23 November 2026).
- **Raw files:** `raw/frb_h10_dat96_uk.htm`, `raw/frb_h10_dat00_uk.htm`
- **Units:** US dollars per pound.
- **Frequency and coverage:** monthly, built from daily rates, 1990-01 to 2026-11, 443 rows. The last row (November 2026, 14 days to 2026-11-20) is a part month and is flagged `complete_month = False`.
- **Licence:** public domain. The Board's site says its information "is in the public domain and may be copied and distributed without permission. Please cite to the Board as the source".
- **Transformation:** parsed the daily table from each page, dropped days marked `ND` (no data), then took the arithmetic mean of daily rates in each month (rounded to 4 decimals) and the last available daily rate.
- **Caveats:** FRED itself could not be reached from this network (two attempts timed out), which is why the Board's own pages were used. The monthly mean is my calculation, not a published Board figure. Against the Bank of England monthly average it differs by 0.05% on average over 442 months and by at most 0.51% (September 1992).

## 4. Bank of England quoted household mortgage rates, 75% loan to value

**Files:** `boe_mortgage_rate_2y_fixed_75ltv.csv` and `boe_mortgage_rate_5y_fixed_75ltv.csv` (columns `date`, `rate_pct`)

- **Publisher:** Bank of England, Statistical Interactive Database. IUMBV34 "Monthly interest rate of UK monetary financial institutions (excl. Central Bank) sterling 2 year (75% LTV) fixed rate mortgage to households (in percent) not seasonally adjusted" and IUMBV42, the same for 5 year.
- **URLs:** https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp?csv.x=yes&Datefrom=01/Jan/1963&Dateto=now&SeriesCodes=IUMBV34&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N and the same with `SeriesCodes=IUMBV42`.
- **Raw files:** `raw/boe_IUMBV34.csv`, `raw/boe_IUMBV42.csv`
- **Units:** percent per year.
- **Frequency and coverage:** monthly, 1995-01 to 2026-10, 382 rows each, no gaps.
- **Licence:** Open Government Licence under the Bank of England Database terms ("Reproduction of data in the Database is subject to the terms of the UK Open Government Licence").
- **Transformation:** date reformatted to ISO. Values unchanged.
- **Caveats:** the downloaded files carry only the series titles above. I did not fetch the Bank's methodology note, so how the rates are sampled and weighted, and how fees are treated, is not documented here.

## 5. UK Consumer Prices Index

**File:** `uk_cpi_ons_d7bt.csv` (columns `date`, `cpi_index_2015_100`)

- **Publisher:** Office for National Statistics. Series D7BT "CPI INDEX 00: ALL ITEMS 2015=100", dataset MM23, release dated 18 November 2026.
- **URL:** https://www.ons.gov.uk/generator?format=csv&uri=/economy/inflationandpriceindices/timeseries/d7bt/mm23
- **Raw file:** `raw/ons_cpi_d7bt_mm23.csv`
- **Units:** index, 2015 = 100, one decimal place.
- **Frequency and coverage:** monthly, 1988-01 to 2026-10, 466 rows.
- **Licence:** Open Government Licence v3.0.
- **Transformation:** kept the monthly rows (`"1988 JAN"` style) and dropped the annual and quarterly blocks in the same file. Date reformatted to ISO.
- **Caveats:** this is CPI, not CPIH or RPI. One-decimal rounding makes month-to-month changes coarse in the early years.

---

## Gaps and things not collected

- **London rent levels, 1997 to 2004.** Nothing official and freely downloadable was found. Checked: the GOV.UK live tables on rents (now social rents only), the English Housing Survey tables FT3232 and FA3201 (England only, no London breakdown, so not saved), and Hansard written answers from 2000 and 2001 (no London private rent table). The ONS historical series in 2c starts in January 2005.
- **FRED.** Unreachable from this network. Replaced by the Federal Reserve Board's own H.10 pages (3c).
- **VOA window ending June 2013.** The publisher's list of releases has none.
- **Rent levels by quartile after September 2023.** The Private Rental Market Statistics series ended. PIPR (2a) gives mean rent levels monthly to October 2026.
- **Bank of England methodology for quoted rates** and the **Open Parliament Licence text** were not fetched.
