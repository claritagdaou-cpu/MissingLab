# MissingLab v0.1.0 — Missing-Data CSV Explorer

MissingLab is an **offline desktop Python app** for non-programmers exploring missing data. This first release supports **CSV import, overview statistics, a missingness chart, and a column summary**. Imputation methods, benchmarking, MCAR diagnostics, and export are **planned, not yet implemented**.

## Run on Windows (PowerShell, Python 3.10+)

```powershell
cd MissingLab
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m missinglab
```

If activation is restricted, run `.\.venv\Scripts\python.exe -m pip install -e ".[dev]"` followed by `.\.venv\Scripts\python.exe -m missinglab`.

## Run on macOS / Linux

```bash
cd MissingLab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m missinglab
```

On some Linux systems, install `python3-tk` using your OS package manager first.

## Try the sample

Click **Import CSV** and select `examples/sample_missing_data.csv`. The overview should display **10 rows, 5 columns, and 8 missing cells (16%)**.

## Run automated tests

```bash
python -m pytest
```

The source logic is isolated in `src/missinglab/core` and `src/missinglab/io`; GUI code only calls these modules. CI runs tests on Windows and Linux.

## Limitations in v0.1.0

- CSV only; requires UTF-8 encoding. No XLSX support yet.
- Missingness uses pandas' default NA recognition. Strings such as `?` or `unknown` are not automatically classified as missing.
- Very wide files can produce crowded charts (top 15 columns are shown).
- Importing very large CSVs can use substantial memory.
- Source data are never changed by the app.
- No imputation, MCAR test, or benchmarking yet.

## Roadmap

- v0.2: missingness heatmaps and exploratory diagnostics
- v0.3: mean, median, mode, KNN and iterative imputation
- v0.4: repeated masking benchmark with MAE/RMSE
- v0.5: export cleaned CSV, reproducible scripts and JSON session reports
- v1.0: case studies, documentation, packaged release, and SoftwareX paper

## License

MIT, see `LICENSE`. Authors and contact details should be updated before public release.
