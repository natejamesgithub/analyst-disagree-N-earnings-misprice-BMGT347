# Analyst Disagreement and Earnings Mispricing

BMGT347 — Quantitative Financial Analysis Final Project

## Overview

This project investigates whether disagreement among financial analysts affects how efficiently financial markets respond to earnings announcements.

Using analyst forecasts from I/B/E/S, equity returns from CRSP, and firm characteristics from Compustat, we examine whether greater analyst forecast dispersion before an earnings announcement changes the immediate and subsequent stock-price response to an earnings surprise.

The central question is:

> **Does analyst disagreement predict stronger market underreaction or post-earnings-announcement drift following earnings surprises?**

---

## Research Motivation

Earnings announcements provide investors with new information about firm performance. However, not all earnings announcements occur under the same level of uncertainty.

When analysts strongly disagree about a company's expected earnings, investors may also face greater uncertainty about the firm's underlying value. This project tests whether that disagreement affects how quickly earnings information is incorporated into stock prices.

Understanding this relationship may be useful to:

- equity analysts
- portfolio managers
- quantitative investors
- risk managers
- researchers studying market efficiency

---

## Research Questions

### Primary Question

Does analyst forecast dispersion prior to an earnings announcement affect the relationship between the earnings surprise and subsequent abnormal stock returns?

### Secondary Questions

1. Do firms with greater analyst disagreement experience larger announcement-day price reactions?

2. Does high analyst disagreement predict greater post-earnings-announcement drift?

3. Is the relationship different for positive and negative earnings surprises?

4. Does the relationship vary with firm size, analyst coverage, volatility, or valuation characteristics?

5. Can analyst disagreement provide economically useful information beyond the earnings surprise itself?

---

## Hypotheses

### H1 — Earnings Surprise

Larger positive earnings surprises will be associated with higher abnormal stock returns, while larger negative surprises will be associated with lower abnormal returns.

### H2 — Analyst Disagreement

Greater analyst forecast dispersion will be associated with greater uncertainty surrounding the earnings announcement.

### H3 — Interaction Effect

Analyst disagreement will modify the relationship between earnings surprises and abnormal returns.

The primary regression will therefore focus on the interaction:

`Earnings Surprise × Analyst Disagreement`

### H4 — Post-Earnings Drift

Stocks with large earnings surprises and high pre-announcement analyst disagreement may exhibit greater post-announcement abnormal returns if information is incorporated into prices more slowly.

---

## Data Sources

Data will primarily be obtained through Wharton Research Data Services (WRDS).

### I/B/E/S

Used for:

- individual analyst EPS forecasts
- consensus EPS estimates
- forecast dispersion
- analyst coverage
- actual reported EPS
- earnings announcement information

### CRSP

Used for:

- daily stock returns
- stock prices
- market capitalization
- market returns
- security identifiers

### Compustat

Used for firm-level control variables such as:

- total assets
- book equity
- profitability
- leverage
- revenue
- earnings
- valuation measures

---

## Sample

Planned sample:

**U.S. publicly traded firms, approximately 2005–2025**

The final sample period may be adjusted depending on data availability and the quality of database matches.

Potential filters include:

- U.S. common stocks
- NYSE, AMEX, and NASDAQ securities
- sufficient analyst coverage
- valid earnings-announcement dates
- available CRSP return observations
- required Compustat control variables

Detailed inclusion and exclusion rules will be documented in the final report.

---

## Key Variables

### Standardized Earnings Surprise

A standardized earnings-surprise measure will be constructed using actual and expected earnings.

Example:

```text
SUE = (Actual EPS - Consensus EPS) / Stock Price
```

Alternative standardizations will be tested as robustness checks.

### Analyst Disagreement

Analyst disagreement will be measured using dispersion among analyst forecasts.

Example:

```text
Dispersion = Standard Deviation of Analyst Forecasts / |Consensus Forecast|
```

Alternative measures may include:

- raw forecast standard deviation
- interquartile forecast range
- dispersion scaled by stock price
- dispersion percentile

### Abnormal Returns

Stock returns surrounding each earnings announcement will be compared against an appropriate expected-return benchmark.

Potential event windows include:

```text
[-1, +1]      Immediate announcement response
[+2, +20]     Short-term post-announcement drift
[+2, +60]     Longer-term post-announcement drift
```

---

## Methodology

### 1. Data Collection

Download the required datasets from WRDS and retain only variables required for the analysis.

Raw WRDS datasets will not be modified directly.

---

### 2. Data Cleaning

Cleaning procedures will include:

- standardizing dates
- removing duplicate observations
- treating missing values
- identifying invalid observations
- matching company identifiers across databases
- adjusting variables where necessary
- checking earnings-announcement timing
- validating analyst forecasts as information available before the announcement

Special attention will be given to preventing look-ahead bias.

---

### 3. Descriptive Analysis

Initial analysis will include:

- summary statistics
- variable distributions
- correlation matrix
- observations by year
- analyst coverage over time
- earnings-surprise distribution
- forecast-dispersion distribution

---

### 4. Event Study

Abnormal returns will be calculated around each earnings announcement.

The analysis will compare returns across different levels of:

- earnings surprise
- analyst disagreement
- analyst coverage
- firm size

---

### 5. Portfolio Sorts

Observations will be grouped into portfolios based on earnings surprise and analyst disagreement.

One potential structure is a two-dimensional sort:

| Earnings Surprise | Low Disagreement | Medium Disagreement | High Disagreement |
|---|---|---|---|
| Negative | | | |
| Neutral | | | |
| Positive | | | |

Average abnormal returns will then be compared across groups.

---

### 6. Regression Analysis

The primary regression specification will take the form:

```text
CAR =
    α
    + β1(Earnings Surprise)
    + β2(Analyst Disagreement)
    + β3(Earnings Surprise × Analyst Disagreement)
    + γ(Controls)
    + ε
```

The main coefficient of interest is:

```text
β3
```

This coefficient tests whether analyst disagreement changes the relationship between earnings surprises and abnormal returns.

Potential controls include:

- firm size
- book-to-market ratio
- prior stock momentum
- volatility
- analyst coverage
- profitability
- earnings-surprise magnitude
- industry
- year

---

## Benchmark Models

Results will be compared against simpler specifications.

### Benchmark 1

```text
CAR ~ Earnings Surprise
```

### Benchmark 2

```text
CAR ~ Earnings Surprise + Analyst Disagreement
```

### Full Model

```text
CAR ~ Earnings Surprise
      + Analyst Disagreement
      + Earnings Surprise × Analyst Disagreement
      + Controls
```

Comparing these models will determine whether analyst disagreement provides incremental explanatory power.

---

## Robustness Checks

Potential robustness tests include:

- alternative event windows
- alternative definitions of earnings surprise
- alternative measures of analyst disagreement
- winsorization of extreme observations
- positive vs. negative earnings surprises
- large vs. small companies
- high vs. low analyst coverage
- different sample periods
- industry controls
- year controls
- alternative expected-return benchmarks

---

## Expected Outputs

The project is expected to produce:

### Tables

- descriptive statistics
- correlation matrix
- portfolio-sort results
- main regression results
- robustness regressions

### Figures

- earnings-surprise distribution
- analyst-disagreement distribution
- abnormal returns around earnings announcements
- post-earnings cumulative abnormal-return curves
- disagreement × earnings-surprise heatmap
- regression interaction-effect visualization

### Final Deliverables

- final research paper
- presentation
- reproducible Python analysis
- processed analytical dataset
- figures and tables
- AI Workflow Appendix

---

## Repository Structure

```text
bmgt347-final-project/
│
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   ├── ibes/
│   │   ├── crsp/
│   │   └── compustat/
│   │
│   └── processed/
│
├── src/
│   ├── data/
│   │   ├── clean_ibes.py
│   │   ├── clean_crsp.py
│   │   ├── clean_compustat.py
│   │   └── merge_data.py
│   │
│   ├── features/
│   │   ├── earnings_surprise.py
│   │   ├── analyst_dispersion.py
│   │   └── abnormal_returns.py
│   │
│   ├── analysis/
│   │   ├── descriptive.py
│   │   ├── event_study.py
│   │   ├── portfolio_sorts.py
│   │   ├── regressions.py
│   │   └── robustness.py
│   │
│   └── visualization/
│       └── figures.py
│
├── tests/
│   ├── test_pipeline.py
│   ├── test_features.py
│   ├── test_analysis.py
│   └── test_figures.py
│
├── outputs/
│   ├── figures/
│   └── tables/
│
├── report/
│   ├── final_report.pdf
│   └── ai_workflow_appendix.pdf
│
└── presentation/
    └── final_presentation.pdf
```

---

## Reproducing the Analysis

### 1. Clone the Repository

```bash
git clone https://github.com/natejamesgithub/analyst-disagree-N-earnings-misprice-BMGT347.git
cd analyst-disagree-N-earnings-misprice-BMGT347
```

### 2. Create a Virtual Environment

Use Python 3.14 for the WRDS downloader and run commands from the repository root.
The pandas/calendar combination in the local Python 3.15 environment crashes
during import. The Python 3.14 environment has passed the full test suite.

```bash
python3.14 -m venv .venv-wrds
source .venv-wrds/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download Directly From WRDS and Run

From the repository root, run:

```bash
python -m src.data.download_wrds --run
```

Enter your WRDS username and password in the local terminal. Password entry is
hidden. Approve your institution's MFA request if one arrives. The downloader
connects to WRDS PostgreSQL over SSL and keeps the password in process memory.

This command uses `config.wrds.toml` for the full 2005–2025 announcement sample.
It discovers compatible tables available to your account, selects the required
variables, adds date padding, converts CIZ identifiers and announcement times,
and adds NYSE session closing times including early closes. It downloads only
candidate securities identified by the historical I/B/E/S links.

The command writes the eight prepared inputs under `data/raw/`, the event panel
under `runs/wrds/`, and descriptive tables under `outputs/tables/wrds/`.
It also saves extraction timestamps, source mappings, query checksums, and input
hashes in `data/raw/download_manifest.json`.

For an account access check first, run:

```bash
python -m src.data.download_wrds --check-access
```

Completed batches remain under `data/.raw.wrds-download/` if a download is
interrupted. Repeating the same command reuses completed batches after checking
their hashes. A failed in-progress batch downloads again. After a hard process
termination, the error may identify a stale `download.lock`; remove that file
only after confirming the earlier download process has stopped. The manifest
records each batch's completion time because retries may span vendor updates.

For a download created with the earlier incorrect CIZ security conversion,
refresh only the security metadata and rebuild into fresh result folders:

```bash
python -m src.data.download_wrds --repair-names --run --run-dir runs/wrds_fixed --analysis-dir outputs/tables/wrds_fixed
```

This requires a WRDS login. It updates the metadata file and its manifest hashes.
The official common-stock conversion uses SecurityType EQTY, SecuritySubType COM,
ShareType NS, USIncFlg Y, and IssuerType ACOR/CORP, mapped to share codes 10/11.
[CRSP share-code mapping](https://www.crsp.org/wp-content/uploads/ShareCode.html)

For a new independent extraction, select new destinations:

```bash
python -m src.data.download_wrds --run --output-dir data/raw_refresh --run-dir runs/refresh --analysis-dir outputs/tables/refresh
```

The downloaded Compustat data uses the RDQ availability proxy and can contain
later restatements. Conflicting records for a single accounting key are excluded
from accounting controls, with the number of keys recorded in the pipeline audit.
Fiscal month-end labels can follow the actual earnings release date for
52/53-week reporters. The accounting lag still applies from the labeled period
end. For U.S. I/B/E/S Detail estimates, blank currency is interpreted as USD only
when USFIRM is 1 and the Canadian-currency flag is blank. Explicit USD values
are also accepted. Forecasts whose activation date precedes their issue date
are excluded, with the count recorded in `audit.json`. Retained forecasts must
have both dates strictly before the earnings announcement date. Midnight/zero I/B/E/S announcement times are conservatively
treated as unknown. The default timing policy excludes those trading-day events.
The source announcement clock is assumed to be New York local time and should
be checked against the source documentation when a subscription changes.

Account permissions and WRDS table layouts vary. When a required source is
unavailable, the downloader identifies its role. After identifying an equivalent
table, use `--table ROLE=schema.table` to override discovery. Overrides must
satisfy the same field contract. Undated ICLINK tables are rejected. The
downloader's tests use simulated responses. A live account run confirms your
subscription's access and source mappings.

Downloading streams one batch at a time. The event-panel builder loads the
prepared inputs into memory, so a full-universe run can require substantial RAM.
Smaller announcement-year configurations are supported with the same automatic
padding.

### 5. Run Again Using Local Inputs

The saved inputs can be reused offline:

```bash
python -m src.data --config config.wrds.toml --input-dir data/raw --output-dir runs/offline
python -m src.analysis.descriptive --input runs/offline/event_panel.csv --output-dir outputs/tables/offline
```

For manual exports, follow [the export instructions](DATA_PIPELINE.md#export-private-wrds-inputs)
and use the configuration matching their accounting availability fields.
To try the code with invented data, follow
[the synthetic example](DATA_PIPELINE.md#run-the-synthetic-example).

### 6. Feature Calculations

- [`earnings_surprise.py`](src/features/earnings_surprise.py) defines the
  price-scaled difference between actual and consensus EPS.
- [`analyst_dispersion.py`](src/features/analyst_dispersion.py) summarizes analyst
  forecasts and computes consensus-scaled and price-scaled disagreement.
- [`abnormal_returns.py`](src/features/abnormal_returns.py) computes stock returns
  minus the CRSP market return over complete trading-session windows.

### 7. Run the Descriptive Analysis

Point `--input` at one event panel. For the full study, use the team's combined
2005–2025 panel. Choose a new output directory for each run.

```bash
python -m src.analysis.descriptive --input runs/study/event_panel.csv --output-dir outputs/tables/descriptive
```

For the synthetic example, use `runs/demo/event_panel.csv` as the input. The
script writes seven CSVs with summary statistics, correlations and pairwise
counts, sample coverage, and results by disagreement group and surprise sign.
Low, Some, and High Disagreement use pooled thirds of consensus-scaled dispersion,
with ties kept together. Returns are decimals, so `0.01` means 1%.

### 8. Run the Event Study, Portfolio Sorts, Regressions and Robustness Checks

Each command reads the event panel and writes CSV tables into a new directory.

```bash
python -m src.analysis.event_study --input runs/study/event_panel.csv --paths runs/study/event_abnormal_returns.csv --output-dir outputs/tables/event_study
python -m src.analysis.portfolio_sorts --input runs/study/event_panel.csv --output-dir outputs/tables/portfolio_sorts
python -m src.analysis.regressions --input runs/study/event_panel.csv --output-dir outputs/tables/regressions
python -m src.analysis.robustness --input runs/study/event_panel.csv --output-dir outputs/tables/robustness
```

- **Event study** ([`event_study.py`](src/analysis/event_study.py)): mean AR/CARs by surprise
  sign, SUE quintile, disagreement, coverage and size terciles, high-minus-low differences,
  and day −1 to +60 CAR paths by surprise sign × disagreement.
- **Portfolio sorts** ([`portfolio_sorts.py`](src/analysis/portfolio_sorts.py)): SUE quintile ×
  disagreement tercile cells, the Q5−Q1 surprise spread within each disagreement group, and
  the High−Low difference in that spread. Inference uses the time series of quarterly
  portfolio values.
- **Regressions** ([`regressions.py`](src/analysis/regressions.py)): Benchmark 1, Benchmark 2,
  SUE × Dispersion, and the full model with controls and year effects, all on one sample per
  window, plus a model of |CAR[−1,+1]| on dispersion. Regressors are winsorized at 1%/99%,
  and standard errors are clustered by firm and announcement quarter.
  `regression_table.csv` is formatted for the paper.
- **Robustness** ([`robustness.py`](src/analysis/robustness.py)): the full model's interaction
  coefficient for positive/negative surprises, large/small firms, high/low coverage,
  volatility and book-to-market, two sample periods, alternative surprise and disagreement
  measures, outlier treatments, and error clustering.

Groups and splits use breakpoints within each announcement calendar quarter. Industry
effects and alternative expected-return benchmarks need additional pipeline fields and are
not yet included.

### 9. Generate Figures

```bash
python -m src.visualization.figures --input runs/study/event_panel.csv --paths runs/study/event_abnormal_returns.csv --output-dir outputs/figures
```

This writes seven PNGs, each with a CSV of the plotted values: SUE and dispersion
distributions, surprise vs. disagreement, announcement-day abnormal returns, CAR paths by
disagreement, the surprise × disagreement heatmap, and the fitted interaction effect.

### Try the Analysis on Synthetic Data

```bash
python -m examples.synthetic_panel runs/synthetic
python -m src.analysis.regressions --input runs/synthetic/event_panel.csv --output-dir runs/synthetic_regressions
```

The synthetic panel is invented and has a known positive SUE × Dispersion effect. Use it
only to check that the code runs.

### Run the Tests

```bash
python -m unittest discover -s tests -v

```

### 10. Generate Descriptive Research Figures

Use an existing event panel:

```bash
python -m src.visualization.descriptive_figures --input runs/study/event_panel.csv --output-dir outputs/figures/study
```

This creates six PNG images and matching PDF figures covering annual event
counts, analyst disagreement, earnings surprises, surprise-by-disagreement
CAR heatmaps, surprise-quantile drift patterns, and analyst coverage over time.
Choose a fresh destination for each invocation.

Disagreement groups match the descriptive tables. CAR figures use basis points,
with 100 basis points equal to 1%. Each mean uses the events with an observed
return for its particular horizon. The disagreement histogram displays the
0th–99th percentiles and the surprise histogram displays the 1st–99th
percentiles. These display limits leave the underlying event panel intact.
The figure manifest records the input hash, software versions and display
bounds. These figures show descriptive relationships and carry no significance
tests.

### 11. Check Study Coverage

The default configuration selects announcement dates from 2005 through 2025.
Supply all eight WRDS exports for that period. CRSP inputs need at least 252
trading sessions before the first announcement and 61 after the last.
Forecast history needs the 90-day lookback, and fundamentals need the earlier
quarters used for controls.

Inspect `runs/study/annual_coverage.csv` after the pipeline runs. It includes
every configured year, even years with zero observations. `actual_records`
counts exported actual rows by announcement year, including revision rows.
`panel_events` counts retained events and `excluded_events` counts excluded
candidate events. Review `audit.json` and `excluded_events.csv` for attrition.

The default `fundamentals = "vintage"` requires historical accounting values
with `available_date`. For ordinary Compustat quarterly exports with `rdq`,
set `fundamentals = "rdq"` in your configuration. This proxy can still contain
later revisions and should be disclosed in the report.


---

## Validation

The project will include validation procedures designed to verify both AI-generated and manually written analysis.

Examples include:

- checking database merges using randomly selected firms
- manually verifying selected earnings announcements
- independently calculating abnormal returns for sample observations
- checking that analyst forecasts precede earnings announcements
- unit testing major feature calculations
- comparing descriptive results with known financial relationships
- inspecting extreme observations
- verifying regression sample sizes
- testing for look-ahead bias
- reproducing selected calculations independently

---

## AI Workflow

AI tools may be used to assist with:

- research design
- WRDS query development
- Python code generation
- debugging
- data-pipeline design
- unit-test generation
- statistical validation
- visualization
- documentation
- interpretation checks

AI-generated output will not automatically be assumed to be correct.

Important code and calculations will be validated through tests, independent calculations, benchmark comparisons, and manual inspection.

---

## AI Workflow Appendix

The final project will document:

1. AI tools used
2. purpose of each tool
3. representative prompts
4. AI-generated code or analysis
5. modifications made after human review
6. validation procedures
7. at least one documented AI error or incomplete result
8. how the error was detected and corrected

---

## Team Responsibilities

Final assignments will be determined by the team.

Possible workstreams include:

### Team Lead
- project coordination
- repository integration
- methodology consistency
- final deliverable integration

### Data Lead
- WRDS extraction
- database linking
- data cleaning
- sample construction

### Methodology Lead
- event-study design
- regression specifications
- hypothesis testing

### Analysis Lead
- portfolio sorts
- robustness analysis
- economic interpretation

### Reporting / Visualization Lead
- figures
- tables
- written report
- presentation
- AI Workflow Appendix

All team members will understand the project's core data, methodology, and results.

---

## Project Milestones

### Proposal Stage
- finalize research question
- verify WRDS dataset access
- identify required variables
- create repository structure
- assign workstreams

### Data Stage
- download WRDS datasets
- clean individual datasets
- build identifier links
- construct merged sample

### Analysis Stage
- construct research variables
- produce descriptive statistics
- complete event study
- estimate primary regression models

### Robustness Stage
- run alternative specifications
- test subsamples
- validate calculations
- finalize economic interpretation

### Reporting Stage
- generate final figures and tables
- complete written report
- complete AI Workflow Appendix
- prepare final presentation

---

## Authors

BMGT347 Final Project Team

- **Team Lead:** Nathan James
- Team Member: Mira Balakrishnan
- Team Member: Naveena Pillai
- Team Member: Vir Trivedi

University of Maryland  
Robert H. Smith School of Business  
Fall 2026
