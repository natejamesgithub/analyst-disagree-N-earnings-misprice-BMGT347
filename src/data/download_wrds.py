"""Download WRDS inputs locally, with optional pipeline and descriptive analysis."""

import argparse
from datetime import date, datetime, time, timedelta, timezone
import getpass
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import traceback
import tempfile

# The local pandas 2.x/calendar stack segfaults on Python 3.15 during import.
# Check before importing compiled numerical packages.
if sys.version_info[:2] == (3, 15):
    raise SystemExit(
        "The WRDS calendar stack crashes with this Python 3.15 environment. "
        "Activate the tested Python 3.14 environment with "
        "'source .venv-wrds/bin/activate', then rerun this command."
    )

import pandas as pd

from .common import DataError, Study

# Prefer current WRDS friendly views. Every choice is checked against the
# account's catalog before SQL is constructed. Table overrides are optional.
SPECS = {
    "forecasts": (
        ["detu_epsus", "detu"],
        {name: [name] for name in (
            "ticker", "fpedats", "estimator", "analys", "anndats", "actdats",
            "value", "measure", "fpi", "curr",
        )},
    ),
    "actuals": (
        ["actu_epsus", "actu"],
        {**{name: [name] for name in (
            "ticker", "pends", "anndats", "value", "measure", "pdicity",
        )}, "curr": ["curr_act", "curr"]},
    ),
    "ibes_link": (
        ["ibcrsphist", "ibescrsphist", "ibes_crsp_link", "iclink"],
        {"ticker": ["ticker", "ibes_ticker"], "permno": ["permno", "lpermno"],
         "sdate": ["sdate", "start_date"], "edate": ["edate", "end_date"], "score": ["score"]},
    ),
    "daily": (
        ["dsf_v2", "wrds_dsfv2_query", "stkdlysecuritydata"],
        {"permno": ["permno"], "date": ["dlycaldt"], "ret": ["dlyret"],
         "prc": ["dlyprc"]},
    ),
    "factor": (
        ["stkdlycumulativeadjfactor", "dsf_v2", "wrds_dsfv2_query"],
        {"permno": ["permno"], "date": ["dlycaldt"],
         "cfacpr": ["dlycumfacpr", "cfacpr"]},
    ),
    "market": (
        ["wrds_dailyindexret_query", "dsix_v2", "dsix"],
        {"date": ["dlycaldt", "caldt", "date"], "vwretd": ["vwretd"]},
    ),
    "names": (
        ["stksecurityinfohist", "stocknames_v2"],
        {"permno": ["permno"], "namedt": ["secinfostartdt", "namedt"],
         "nameendt": ["secinfoenddt", "nameenddt", "nameendt"],
         "securitytype": ["securitytype"], "securitysubtype": ["securitysubtype"],
         "sharetype": ["sharetype"], "usincflg": ["usincflg"],
         "issuertype": ["issuertype"], "primaryexch": ["primaryexch"]},
    ),
    "ccm": (
        ["ccmxpf_lnkhist"],
        {name: [name] for name in (
            "gvkey", "lpermno", "linkdt", "linkenddt", "linktype", "linkprim",
        )},
    ),
    "fundamentals": (
        ["fundq"],
        {name: [name] for name in (
            "gvkey", "datadate", "ceqq", "curcdq", "indfmt", "datafmt",
            "popsrc", "consol", "rdq",
        )},
    ),
}
OPTIONAL = {
    "forecasts": ["pdf", "usfirm", "currfl"], "actuals": ["anntims"],
    "daily": ["dlycumfacpr", "cfacpr", "dlyshrout", "shrout"],
    "factor": ["dlyshrout", "shrout"],
}
PREFIX = {
    "forecasts": ("ibes",), "actuals": ("ibes",),
    "ibes_link": ("wrdsapps", "wrdsapp"), "daily": ("crsp",), "factor": ("crsp",),
    "market": ("crsp",), "names": ("crsp",), "ccm": ("crsp",),
    "fundamentals": ("comp",),
}


def quote(value):
    if not re.fullmatch(r"[a-z_][a-z_0-9]*", value):
        raise DataError(f"Unsupported SQL identifier: {value!r}")
    return f'"{value}"'


def table_sql(name):
    parts = name.split(".")
    if len(parts) != 2:
        raise DataError("Table overrides must use schema.table")
    return ".".join(map(quote, parts))


def discover(connection, overrides):
    """Resolve only dated link tables and source-specific column contracts."""
    with connection.cursor() as cursor:
        cursor.execute("""
            SELECT table_schema, table_name, column_name
            FROM information_schema.columns
            WHERE table_schema LIKE 'ibes%%' OR table_schema LIKE 'crsp%%'
               OR table_schema LIKE 'comp%%' OR table_schema LIKE 'wrdsapp%%'
        """)
        catalog = {}
        for schema, table, column in cursor:
            catalog.setdefault(f"{schema}.{table}", set()).add(column)
    result = {}
    for role, (preferred, aliases) in SPECS.items():
        if role == "factor" and result["daily"].get("cfacpr") and result["daily"].get("shrout"):
            continue
        candidates = [overrides[role]] if role in overrides else sorted(
            (name for name in catalog
             if name.split(".")[0].startswith(PREFIX[role])
             and name.split(".")[1] in preferred),
            key=lambda name: (
                preferred.index(name.split(".")[1]),
                name.split(".")[0] not in ("ibes", "crsp", "comp"),
                name,
            ),
        )
        for name in candidates:
            table_sql(name)
            available = catalog.get(name, set())
            mapping = {
                output: next((col for col in choices if col in available), None)
                for output, choices in aliases.items()
            }
            if role == "factor" and not result["daily"].get("shrout"):
                mapping["shrout"] = next(
                    (col for col in ("dlyshrout", "shrout") if col in available), None
                )
            if all(mapping.values()):
                result[role] = {"table": name, **mapping}
                for column in OPTIONAL.get(role, []):
                    if column in available:
                        result[role][column] = column
                if role in ("daily", "factor"):
                    result[role]["shrout"] = next(
                        (col for col in ("dlyshrout", "shrout") if col in available), None
                    )
                if role == "daily":
                    result[role]["cfacpr"] = next(
                        (col for col in ("dlycumfacpr", "cfacpr") if col in available), None
                    )
                break
        if role not in result:
            details = [
                f"{name} has columns {', '.join(sorted(catalog.get(name, set())))}"
                for name in candidates
            ]
            raise DataError(
                f"No accessible {role} table matches the required fields. "
                f"Expected tables {preferred}. "
                + ("; ".join(details) if details else "No candidate tables are visible.")
                + f" An equivalent table can be selected with --table {role}=schema.table."
            )
    return result


def col(source, field, alias):
    return f"{alias}.{quote(source[field])}"


def select(source, alias, fields):
    return ", ".join(f"{col(source, name, alias)} AS {quote(name)}" for name in fields)


def forecast_currency(source, alias):
    """Interpret the U.S. Detail blank-currency convention, excluding CAD flags."""
    currency = col(source, "curr", alias)
    if "usfirm" not in source or "currfl" not in source:
        return currency
    return (
        f"CASE WHEN NULLIF(TRIM({currency}), '') IS NULL "
        f"AND CAST({col(source, 'usfirm', alias)} AS TEXT) = '1' "
        f"AND NULLIF(TRIM({col(source, 'currfl', alias)}), '') IS NULL "
        f"THEN 'USD' ELSE {currency} END"
    )


def plans(sources):
    """Build parameterized, read-only extracts restricted to eligible securities."""
    forecasts = sources["forecasts"]
    actuals = sources["actuals"]
    link = sources["ibes_link"]
    daily = sources["daily"]
    market = sources["market"]
    names = sources["names"]
    ccm = sources["ccm"]
    fund = sources["fundamentals"]

    actual_filter = (
        f"{col(actuals, 'measure', 'a')} = 'EPS' "
        f"AND {col(actuals, 'pdicity', 'a')} = 'QTR' "
        f"AND {col(actuals, 'curr', 'a')} = 'USD'"
    )
    # Preserve all releases of selected quarters, so revisions never replace the
    # first announcement merely because it falls outside the requested sample.
    event_quarters = (
        f"SELECT {col(actuals, 'ticker', 'a')}, {col(actuals, 'pends', 'a')} "
        f"FROM {table_sql(actuals['table'])} a WHERE {actual_filter} "
        f"AND {col(actuals, 'anndats', 'a')} BETWEEN %(study_start)s AND %(study_end)s"
    )
    selected_actual = (
        f"EXISTS (SELECT 1 FROM ({event_quarters}) q(ticker, period) "
        f"WHERE q.ticker = {col(actuals, 'ticker', 'a')} "
        f"AND q.period = {col(actuals, 'pends', 'a')})"
    )
    universe = (
        f"SELECT DISTINCT {col(link, 'permno', 'l')} AS permno "
        f"FROM {table_sql(link['table'])} l "
        f"WHERE {col(link, 'score', 'l')} <= %(max_score)s "
        f"AND ({col(link, 'sdate', 'l')} IS NULL OR {col(link, 'sdate', 'l')} <= %(study_end)s) "
        f"AND ({col(link, 'edate', 'l')} IS NULL OR {col(link, 'edate', 'l')} >= %(forecast_start)s) "
        f"AND EXISTS (SELECT 1 FROM ({event_quarters}) q(ticker, period) "
        f"WHERE q.ticker = {col(link, 'ticker', 'l')})"
    )
    eligible = lambda expression: f"{expression} IN ({universe})"
    queries = {}
    fields = list(SPECS["actuals"][1]) + (["anntims"] if "anntims" in actuals else [])
    queries["ibes_actuals"] = (
        f"SELECT {select(actuals, 'a', fields)} FROM {table_sql(actuals['table'])} a "
        f"WHERE {actual_filter} AND {selected_actual}", None,
    )
    fields = list(SPECS["forecasts"][1]) + (["pdf"] if "pdf" in forecasts else [])
    currency = forecast_currency(forecasts, "f")
    forecast_fields = select(forecasts, "f", [name for name in fields if name != "curr"])
    queries["ibes_forecasts"] = (
        f"SELECT {forecast_fields}, {currency} AS curr FROM {table_sql(forecasts['table'])} f "
        f"WHERE {col(forecasts, 'measure', 'f')} = 'EPS' "
        f"AND ({currency}) = 'USD' "
        f"AND CAST({col(forecasts, 'fpi', 'f')} AS TEXT) IN ('6','7','8','9','N','O','P','Q','Y') "
        f"AND {col(forecasts, 'anndats', 'f')} BETWEEN %(forecast_start)s AND %(study_end)s "
        f"AND EXISTS (SELECT 1 FROM ({event_quarters}) q(ticker, period) "
        f"WHERE q.ticker = {col(forecasts, 'ticker', 'f')} "
        f"AND q.period = {col(forecasts, 'fpedats', 'f')})",
        col(forecasts, "anndats", "f"),
    )
    queries["ibes_crsp_link"] = (
        f"SELECT {select(link, 'l', SPECS['ibes_link'][1])} "
        f"FROM {table_sql(link['table'])} l WHERE {eligible(col(link, 'permno', 'l'))}", None,
    )
    queries["ccm_link"] = (
        f"SELECT {select(ccm, 'c', SPECS['ccm'][1])} FROM {table_sql(ccm['table'])} c "
        f"WHERE {eligible(col(ccm, 'lpermno', 'c'))}", None,
    )
    daily_fields = select(daily, "d", SPECS["daily"][1])
    join = ""
    if not daily.get("cfacpr") or not daily.get("shrout"):
        factor = sources["factor"]
        join = (
            f" LEFT JOIN {table_sql(factor['table'])} p "
            f"ON {col(daily, 'permno', 'd')} = {col(factor, 'permno', 'p')} "
            f"AND {col(daily, 'date', 'd')} = {col(factor, 'date', 'p')}"
        )
    factor_value = (
        col(daily, "cfacpr", "d") if daily.get("cfacpr") else col(sources["factor"], "cfacpr", "p")
    )
    shares_value = (
        col(daily, "shrout", "d") if daily.get("shrout") else col(sources["factor"], "shrout", "p")
    )
    queries["crsp_daily"] = (
        f"SELECT {daily_fields}, {shares_value} AS shrout, {factor_value} AS cfacpr "
        f"FROM {table_sql(daily['table'])} d{join} "
        f"WHERE {col(daily, 'date', 'd')} BETWEEN %(market_start)s AND %(market_end)s "
        f"AND {eligible(col(daily, 'permno', 'd'))}", col(daily, "date", "d"),
    )
    queries["crsp_market"] = (
        f"SELECT {select(market, 'm', SPECS['market'][1])} FROM {table_sql(market['table'])} m "
        f"WHERE {col(market, 'date', 'm')} BETWEEN %(market_start)s AND %(market_end)s",
        col(market, "date", "m"),
    )
    queries["crsp_names"] = (
        f"SELECT {select(names, 'n', SPECS['names'][1])} FROM {table_sql(names['table'])} n "
        f"WHERE {eligible(col(names, 'permno', 'n'))} "
        f"AND {col(names, 'namedt', 'n')} <= %(market_end)s "
        f"AND ({col(names, 'nameendt', 'n')} IS NULL "
        f"OR {col(names, 'nameendt', 'n')} >= %(market_start)s)", None,
    )
    queries["compustat_quarterly"] = (
        f"SELECT {select(fund, 'f', SPECS['fundamentals'][1])} "
        f"FROM {table_sql(fund['table'])} f "
        f"WHERE {col(fund, 'datadate', 'f')} BETWEEN %(fund_start)s AND %(study_end)s "
        + " ".join(
            f"AND {col(fund, field, 'f')} = '{value}'"
            for field, value in (
                ("curcdq", "USD"), ("indfmt", "INDL"), ("datafmt", "STD"), ("popsrc", "D"), ("consol", "C"),
            )
        )
        + f" AND EXISTS (SELECT 1 FROM {table_sql(ccm['table'])} c "
        f"WHERE {col(ccm, 'gvkey', 'c')} = {col(fund, 'gvkey', 'f')} "
        f"AND {col(ccm, 'linktype', 'c')} IN ('LC','LU') "
        f"AND {col(ccm, 'linkprim', 'c')} IN ('P','C') "
        f"AND {eligible(col(ccm, 'lpermno', 'c'))})",
        col(fund, "datadate", "f"),
    )
    return queries


def parameters(study):
    return {
        "study_start": study.start, "study_end": study.end,
        "forecast_start": study.start - timedelta(days=study.forecast_days),
        "market_start": study.start - timedelta(days=550),
        "market_end": study.end + timedelta(days=150),
        "fund_start": study.start - timedelta(days=study.max_fundamentals_age + 100),
        "max_score": study.max_ibes_score,
    }


def announcement_clock(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, time):
        seconds = value.hour * 3600 + value.minute * 60 + value.second
    elif isinstance(value, timedelta):
        seconds = value.total_seconds()
    elif isinstance(value, str) and ":" in value:
        parts = value.split(":")
        seconds = int(parts[0]) * 3600 + int(parts[1]) * 60 + (float(parts[2]) if len(parts) > 2 else 0)
    else:
        seconds = float(value)
    if not 0 <= seconds < 86400:
        raise DataError("I/B/E/S announcement time is outside a 24-hour day")
    # Midnight placeholders are treated as unknown, conservatively.
    if seconds == 0:
        return None
    seconds = int(seconds)
    return f"{seconds // 3600:02}:{seconds % 3600 // 60:02}:{seconds % 60:02}"


def normalize(frame, name, closes):
    frame = frame.copy()
    if name == "ibes_actuals" and "anntims" in frame:
        frame["anntims"] = frame["anntims"].map(announcement_clock)
    if name == "crsp_names":
        # CRSP's official CIZ mapping: https://www.crsp.org/wp-content/uploads/ShareCode.html
        common = (
            frame["securitytype"].eq("EQTY") & frame["securitysubtype"].eq("COM")
            & frame["sharetype"].eq("NS") & frame["usincflg"].eq("Y")
            & frame["issuertype"].isin(["CORP", "ACOR"])
        )
        frame["shrcd"] = 0
        frame.loc[common & frame["issuertype"].eq("ACOR"), "shrcd"] = 10
        frame.loc[common & frame["issuertype"].eq("CORP"), "shrcd"] = 11
        frame["exchcd"] = frame["primaryexch"].map({"N": 1, "A": 2, "Q": 3}).fillna(0).astype(int)
        # Preserve original CIZ flags so the conversion remains auditable.
        frame = frame[[
            "permno", "namedt", "nameendt", "shrcd", "exchcd",
            "securitytype", "securitysubtype", "sharetype", "usincflg",
            "issuertype", "primaryexch",
        ]]
    if name == "crsp_daily":
        # Documented legacy-style missing-return sentinels can appear in extracts.
        frame["ret"] = frame["ret"].replace([-44, -55, -66, -77, -88, -99], float("nan"))
    for field in ("sdate", "edate", "linkdt", "linkenddt", "namedt", "nameendt"):
        if field in frame:
            text = frame[field].astype("string")
            frame[field] = text.mask(text.gt("2262-04-11") | text.lt("1677-09-22"))
    if name == "crsp_market":
        frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
        frame["close_time"] = frame["date"].map(closes)
        if frame["close_time"].isna().any():
            raise DataError("CRSP market dates differ from the NYSE calendar. Inspect the source mapping.")
    return frame


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def batches(params, date_column):
    if date_column is None:
        yield "all", params
        return
    first = min(params["market_start"], params["fund_start"], params["forecast_start"])
    for year in range(first.year, params["market_end"].year + 1):
        yield str(year), {**params, "batch_start": date(year, 1, 1), "batch_end": date(year + 1, 1, 1)}


def extract(connection, work, queries, params, closes):
    manifest = {}
    for name, (query, date_column) in queries.items():
        parts = []
        for label, bound in batches(params, date_column):
            path = work / f"{name}-{label}.csv.gz"
            checkpoint = path.with_suffix(".json")
            # Explicit normalization version avoids invalidating unrelated extracts
            # when query planning or validation code changes.
            signature = hashlib.sha256(json.dumps(
                [2 if name == "crsp_names" else 1, query, bound], sort_keys=True, default=str,
            ).encode()).hexdigest()
            legacy_signature = hashlib.sha256(json.dumps(
                ["ef3db70f77bf004030093614c3f3d1eeaf2d5ba45d9cb03f79aabf70b44d85f5",
                 query, bound], sort_keys=True, default=str,
            ).encode()).hexdigest()
            metadata = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
            if (path.exists() and metadata.get("signature") in ((signature,) if name == "crsp_names" else (signature, legacy_signature))
                    and metadata.get("sha256") == sha256(path)):
                print(f"Using completed {name} {label}", flush=True)
            else:
                print(f"Downloading {name} {label} ...", flush=True)
                sql = query
                if date_column:
                    sql += f" AND {date_column} >= %(batch_start)s AND {date_column} < %(batch_end)s"
                partial = path.with_suffix(".part")
                rows = 0
                with connection.transaction():
                    with connection.cursor(name="bmgt347_export") as cursor, gzip.open(partial, "wt", newline="") as stream:
                        cursor.execute(sql, bound)
                        values = cursor.fetchmany(100_000)
                        columns = [item.name for item in cursor.description]
                        first_chunk = True
                        while values or first_chunk:
                            frame = normalize(pd.DataFrame(values, columns=columns), name, closes)
                            frame.to_csv(stream, index=False, header=first_chunk, date_format="%Y-%m-%d")
                            rows += len(frame)
                            first_chunk = False
                            values = cursor.fetchmany(100_000)
                partial.replace(path)
                metadata = {
                    "signature": signature, "sha256": sha256(path), "rows": rows,
                    "completed_utc": datetime.now(timezone.utc).isoformat(),
                }
                checkpoint.write_text(json.dumps(metadata, indent=2))
            manifest[path.name] = metadata
            parts.append(path)

        destination = work / f"{name}.csv.gz"
        with gzip.open(destination, "wt", newline="") as output:
            for index, part in enumerate(parts):
                with gzip.open(part, "rt", newline="") as source:
                    if index:
                        next(source)
                    shutil.copyfileobj(source, output)
        if name in ("ibes_actuals", "ibes_forecasts"):
            count = sum(manifest[part.name]["rows"] for part in parts)
            if count == 0:
                raise DataError(f"No eligible {name} records returned. Check source currency and frequency flags.")
    return manifest


def connect(username):
    try:
        import psycopg
    except ImportError as exc:
        raise DataError("Install the dependencies with python -m pip install -r requirements.txt") from exc
    user = username or input("WRDS username: ").strip()
    if not user:
        raise DataError("A WRDS username is required")
    password = getpass.getpass("WRDS password (hidden): ")
    print("Connecting to WRDS. Approve your institution's MFA request if prompted.", flush=True)
    try:
        return psycopg.connect(
            host="wrds-pgdata.wharton.upenn.edu", port=9737, dbname="wrds",
            user=user, password=password, sslmode="require", connect_timeout=60,
            autocommit=True, options="-c default_transaction_read_only=on",
            application_name="bmgt347-local-pipeline",
        )
    except psycopg.Error:
        raise DataError(
            "WRDS connection failed. Check your username, password, MFA approval, "
            "network access and permission for WRDS PostgreSQL connections."
        ) from None
    finally:
        password = None


def download(connection, config, destination, overrides, check_only=False):
    import pandas_market_calendars as calendars

    study = Study.load(config)
    if study.crsp_format != "ciz" or study.fundamentals != "rdq":
        raise DataError("Direct download uses CIZ and Compustat RDQ. Use config.wrds.toml.")
    sources = discover(connection, overrides)
    print("Accessible WRDS tables:")
    for role, source in sources.items():
        print(f"  {role}: {source['table']}")
    if check_only:
        return
    params = parameters(study)
    schedule = calendars.get_calendar("NYSE").schedule(
        start_date=params["market_start"], end_date=params["market_end"],
    )
    closes = dict(zip(
        schedule.index.strftime("%Y-%m-%d"),
        schedule["market_close"].dt.tz_convert("America/New_York").dt.strftime("%H:%M:%S"),
    ))
    queries = plans(sources)
    config_hash = hashlib.sha256(config.read_bytes()).hexdigest()
    identity = {"config_sha256": config_hash, "sources": sources, "params": params}
    identity = json.loads(json.dumps(identity, default=str))
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise DataError(f"{destination} already exists. Use its files offline or choose a new --output-dir.")
    work = destination.parent / f".{destination.name}.wrds-download"
    work.mkdir(exist_ok=True)
    lock = work / "download.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise DataError(
            f"A download owns {lock}. If the earlier process was terminated, remove that lock and retry."
        ) from None
    os.close(descriptor)
    try:
        settings = work / "identity.json"
        if settings.exists():
            previous = json.loads(settings.read_text())
            if any(previous[key] != identity[key] for key in ("config_sha256", "params")):
                raise DataError("Saved download uses different study settings. Choose a new --output-dir.")
            # Source mappings are encoded in each query signature. Changed
            # mappings invalidate only the affected extracts.
        settings.write_text(json.dumps(identity, indent=2))
        checkpoints = extract(connection, work, queries, params, closes)
        from . import clean_compustat, clean_crsp, clean_ibes, links

        print("Validating downloaded inputs ...", flush=True)
        ibes = clean_ibes.load(work, study)
        if ibes[0].empty or ibes[1].empty:
            raise DataError("WRDS returned no forecasts or actuals for the requested sample.")
        # Validate one source at a time to avoid retaining every dataset twice.
        del ibes
        clean_crsp.load(work, study)
        clean_compustat.load(work, study)
        links.load(work, study)
        # Only publish the eight canonical files, after every extract validates.
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            ready = Path(temporary) / "raw"
            ready.mkdir()
            hashes = {}
            for name in queries:
                source = work / f"{name}.csv.gz"
                shutil.copy2(source, ready / source.name)
                hashes[source.name] = sha256(source)
            manifest = {
                **identity, "checkpoints": checkpoints, "input_sha256": hashes,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
                "calendar": {"name": "NYSE", "version": calendars.__version__},
                "accounting": "Standard Compustat with RDQ lag; later restatements may be present.",
                "announcement_time": "Source wall clock retained; zero/midnight treated as unknown.",
            }
            (ready / "download_manifest.json").write_text(json.dumps(manifest, indent=2))
            ready.rename(destination)
    finally:
        lock.unlink(missing_ok=True)
    print(f"Saved validated WRDS inputs to {destination}", flush=True)


def repair_names(connection, config, destination, overrides):
    """Refresh metadata in a published download, retaining its other inputs."""
    from .clean_crsp import load_names

    study = Study.load(config)
    manifest_path = destination / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["config_sha256"] != sha256(config):
        raise DataError("The repair configuration must match the original download.")
    target = destination / "crsp_names.csv.gz"
    if manifest["input_sha256"].get(target.name) != sha256(target):
        raise DataError("Published metadata changed after download. Preserve it and use a fresh destination.")
    sources = discover(connection, overrides)
    query = plans(sources)["crsp_names"]
    work = destination.parent / f".{destination.name}.wrds-download"
    work.mkdir(exist_ok=True)
    lock = work / "download.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise DataError(f"A download owns {lock}. Wait for that process to finish.") from None
    os.close(descriptor)
    try:
        checkpoints = extract(connection, work, {"crsp_names": query}, parameters(study), {})
        names = load_names(work)
        eligible = names["shrcd"].isin([10, 11]) & names["exchcd"].isin([1, 2, 3])
        if not eligible.any():
            raise DataError("Repaired metadata still contains no eligible common stocks.")
        print(f"Validated metadata with {int(eligible.sum())} eligible historical intervals.", flush=True)
        manifest["sources"]["names"] = sources["names"]
        manifest["checkpoints"].update(checkpoints)
        manifest.setdefault("repairs", []).append({
            "file": target.name,
            "previous_sha256": manifest["input_sha256"][target.name],
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "reason": "Correct CIZ EQTY/COM/NS common-stock mapping.",
        })
        manifest["input_sha256"][target.name] = sha256(work / target.name)
        # Replace the file and its provenance together, restoring both on failure.
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            staging = Path(temporary)
            backup = staging / "old.csv.gz"
            shutil.copy2(target, backup)
            original_manifest = manifest_path.read_bytes()
            replacement = staging / target.name
            shutil.copy2(work / target.name, replacement)
            new_manifest = staging / "download_manifest.json"
            new_manifest.write_text(json.dumps(manifest, indent=2))
            try:
                replacement.replace(target)
                new_manifest.replace(manifest_path)
            except BaseException:
                backup.replace(target)
                restore = staging / "restore.json"
                restore.write_bytes(original_manifest)
                restore.replace(manifest_path)
                raise
    finally:
        lock.unlink(missing_ok=True)
    print(f"Repaired security metadata in {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", help="WRDS username. Password is prompted locally.")
    parser.add_argument("--config", type=Path, default=Path("config.wrds.toml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--repair-names", action="store_true", help="Repair only metadata in an existing local download.")
    parser.add_argument("--check-access", action="store_true", help="Inspect source tables without downloading.")
    parser.add_argument("--table", action="append", default=[], metavar="ROLE=SCHEMA.TABLE")
    parser.add_argument("--run", action="store_true", help="Build the event panel and descriptive tables after download.")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/wrds"))
    parser.add_argument("--analysis-dir", type=Path, default=Path("outputs/tables/wrds"))
    args = parser.parse_args()
    connection = None
    try:
        overrides = {}
        for item in args.table:
            role, separator, table = item.partition("=")
            if not separator or role not in SPECS:
                raise DataError(f"--table requires one of {list(SPECS)} followed by =schema.table")
            table_sql(table)
            overrides[role] = table
        if args.repair_names and args.check_access:
            raise DataError("Choose either --repair-names or --check-access.")
        if args.repair_names and not (args.output_dir / "download_manifest.json").is_file():
            raise DataError("--repair-names requires an existing WRDS download with its manifest.")
        if not args.check_access:
            targets = [] if args.repair_names else [args.output_dir]
            if args.run:
                targets.extend([args.run_dir, args.analysis_dir])
            for target in targets:
                if target.exists():
                    raise DataError(f"{target} already exists. Choose a fresh destination.")
        # Fail before asking for credentials when optional dependencies are missing.
        import pandas_market_calendars  # noqa: F401

        study = Study.load(args.config)
        if study.crsp_format != "ciz" or study.fundamentals != "rdq":
            raise DataError("Direct download uses CIZ and Compustat RDQ. Use config.wrds.toml.")
        connection = connect(args.username)
        if args.repair_names:
            repair_names(connection, args.config, args.output_dir, overrides)
        else:
            download(connection, args.config, args.output_dir, overrides, args.check_access)
        connection.close()
        connection = None
        if args.run and not args.check_access:
            from .merge_data import run
            from ..analysis.descriptive import summarize
            from .storage import publish

            run(args.output_dir, args.config, args.run_dir)
            panel = pd.read_csv(args.run_dir / "event_panel.csv")
            if panel.empty:
                raise DataError("No retained events. Review the event exclusions before running analysis.")
            publish(args.analysis_dir, summarize(panel))
            print(f"Saved descriptive tables to {args.analysis_dir}")
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f"error: {exc}\n")
    except Exception as exc:
        # Database exception strings may contain connection details. Keep the
        # on-screen failure actionable without printing raw connection objects.
        location = traceback.extract_tb(exc.__traceback__)[-1]
        where = f"{Path(location.filename).name}:{location.lineno} in {location.name}"
        if connection is None:
            parser.exit(2, f"error: Local processing failed at {where}: "
                        f"{type(exc).__name__}: {exc}. Saved local inputs remain available.\n")
        parser.exit(2, f"error: WRDS operation failed at {where} ({type(exc).__name__}). "
                    "Completed downloads are saved for retry. Check table permissions and connectivity.\n")
    finally:
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    main()
