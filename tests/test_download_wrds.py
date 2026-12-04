"""Exercise WRDS extraction without credentials or licensed observations."""

from contextlib import nullcontext, redirect_stdout
from datetime import date, time
import io
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
import pandas_market_calendars as calendars

from examples.make_demo import write_demo
from src.data.common import DataError, Study
from src.data import download_wrds as downloader

ROOT = Path(__file__).resolve().parents[1]


def source_catalog():
    result = {}
    for role, (tables, aliases) in downloader.SPECS.items():
        schema = "ibes" if role in ("forecasts", "actuals") else (
            "wrdsapps_link_crsp_ibes" if role == "ibes_link" else (
                "comp" if role == "fundamentals" else "crsp"
            )
        )
        table = f"{schema}.{tables[0]}"
        columns = [values[0] for values in aliases.values()]
        columns += downloader.OPTIONAL.get(role, [])
        result[role] = (table, set(columns))
    return result


class FakeCursor:
    def __init__(self, connection):
        self.connection = connection
        self.values = []
        self.description = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        if "information_schema.columns" in sql:
            self.values = [
                (*table.split("."), column)
                for table, columns in self.connection.catalog.values()
                for column in columns
            ]
            return
        self.connection.calls += 1
        if self.connection.fail_on == self.connection.calls:
            raise OSError("simulated interruption")
        table = ".".join(re.search(r'FROM "([^"]+)"\."([^"]+)"', sql).groups())
        frame = self.connection.frames[table].copy()
        if params and "batch_start" in params:
            field = next(field for field in ("date", "anndats", "datadate") if field in frame)
            days = pd.to_datetime(frame[field])
            frame = frame[days.ge(pd.Timestamp(params["batch_start"])) & days.lt(pd.Timestamp(params["batch_end"]))]
        self.description = [SimpleNamespace(name=name) for name in frame]
        self.values = list(frame.itertuples(index=False, name=None))

    def fetchmany(self, count):
        result, self.values = self.values[:count], self.values[count:]
        return result

    def __iter__(self):
        return iter(self.values)


class FakeConnection:
    def __init__(self, frames=None):
        self.catalog = source_catalog()
        self.frames = frames or {}
        self.calls = 0
        self.fail_on = None
        self.closed = False

    def cursor(self, **kwargs):
        return FakeCursor(self)

    def transaction(self):
        return nullcontext()

    def close(self):
        self.closed = True


class DownloadTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_discovery_and_parameterized_plans(self):
        sources = downloader.discover(FakeConnection(), {})
        queries = downloader.plans(sources)
        self.assertEqual(len(queries), 8)
        self.assertIn("%(study_start)s", queries["ibes_actuals"][0])
        self.assertNotIn("LEFT JOIN", queries["crsp_daily"][0])
        self.assertNotIn("factor", sources)
        # When daily factors are separate, the planner joins both security and date.
        connection = FakeConnection()
        connection.catalog["daily"][1].difference_update(["cfacpr", "dlycumfacpr"])
        sources = downloader.discover(connection, {})
        query = downloader.plans(sources)["crsp_daily"][0]
        self.assertIn("LEFT JOIN", query)
        self.assertIn('d."dlycaldt" = p."dlycaldt"', query)

    def test_forecast_currency_uses_usfirm_and_canadian_flag(self):
        sources = downloader.discover(FakeConnection(), {})
        expression = downloader.forecast_currency(sources["forecasts"], "f")
        self.assertIn('f."usfirm"', expression)
        self.assertIn('f."currfl"', expression)
        self.assertIn("THEN 'USD'", expression)
        query = downloader.plans(sources)["ibes_forecasts"][0]
        self.assertIn(expression + " AS curr", query)
        self.assertIn("AND (" + expression + ") = 'USD'", query)
        explicit_only = {"curr": "curr"}
        self.assertEqual(downloader.forecast_currency(explicit_only, "f"), 'f."curr"')

    def test_daily_shares_alias_and_separate_share_history(self):
        connection = FakeConnection()
        connection.catalog["daily"][1].discard("dlyshrout")
        sources = downloader.discover(connection, {})
        self.assertEqual(sources["daily"]["shrout"], "shrout")
        self.assertIn('d."shrout" AS shrout', downloader.plans(sources)["crsp_daily"][0])
        connection.catalog["daily"][1].discard("shrout")
        sources = downloader.discover(connection, {})
        query = downloader.plans(sources)["crsp_daily"][0]
        self.assertIn("LEFT JOIN", query)
        self.assertIn('p."dlyshrout" AS shrout', query)

    def test_layout_error_reports_visible_columns(self):
        connection = FakeConnection()
        connection.catalog["daily"][1].discard("dlyprc")
        with self.assertRaisesRegex(DataError, "crsp.dsf_v2 has columns"):
            downloader.discover(connection, {})

    def test_undated_links_and_unsafe_overrides_rejected(self):
        connection = FakeConnection()
        connection.catalog["ibes_link"][1].remove("sdate")
        with self.assertRaisesRegex(DataError, "ibes_link"):
            downloader.discover(connection, {})
        with self.assertRaises(DataError):
            downloader.table_sql("ibes.actu;drop")
        with self.assertRaises(DataError):
            downloader.table_sql("ibes")

    def test_announcement_time_and_ciz_normalization(self):
        self.assertEqual(downloader.announcement_clock(57660), "16:01:00")
        self.assertEqual(downloader.announcement_clock(time(8, 30)), "08:30:00")
        self.assertIsNone(downloader.announcement_clock(0))
        with self.assertRaises(DataError):
            downloader.announcement_clock(90000)
        frame = pd.DataFrame({
            "permno": [1, 2], "namedt": [date(2020, 1, 1)] * 2,
            "nameendt": [date(9999, 12, 31), None],
            "securitytype": ["EQTY", "EQTY"], "securitysubtype": ["COM", "COM"],
            "sharetype": ["NS", "AD"], "usincflg": ["Y", "N"],
            "issuertype": ["CORP", "CORP"], "primaryexch": ["Q", "N"],
        })
        result = downloader.normalize(frame, "crsp_names", {})
        self.assertEqual(result["shrcd"].tolist(), [11, 0])
        self.assertEqual(result["exchcd"].tolist(), [3, 1])
        self.assertTrue(result["nameendt"].isna().all())

    def test_early_close_and_calendar_mismatch(self):
        schedule = calendars.get_calendar("NYSE").schedule("2023-11-24", "2023-11-24")
        closes = {
            "2023-11-24": schedule["market_close"].dt.tz_convert("America/New_York").iloc[0].strftime("%H:%M:%S")
        }
        self.assertEqual(closes["2023-11-24"], "13:00:00")
        frame = pd.DataFrame({"date": [date(2023, 11, 24)], "vwretd": [0.01]})
        self.assertEqual(downloader.normalize(frame, "crsp_market", closes).iloc[0].close_time, "13:00:00")
        with self.assertRaises(DataError):
            downloader.normalize(frame, "crsp_market", {})

    def test_completed_batches_resume_and_corruption_redownloads(self):
        connection = FakeConnection({
            "ibes.actu_epsus": pd.DataFrame({"ticker": ["ZZTEST"], "value": [1.4]}),
        })
        work = self.root / "work"
        work.mkdir()
        queries = {"ibes_actuals": ('SELECT ticker, value FROM "ibes"."actu_epsus" a WHERE TRUE', None)}
        with redirect_stdout(io.StringIO()):
            downloader.extract(connection, work, queries, {}, {})
            downloader.extract(connection, work, queries, {}, {})
        self.assertEqual(connection.calls, 1)
        (work / "ibes_actuals-all.csv.gz").write_bytes(b"corrupted")
        with redirect_stdout(io.StringIO()):
            downloader.extract(connection, work, queries, {}, {})
        self.assertEqual(connection.calls, 2)

    def test_interrupted_extract_does_not_mark_failed_part_complete(self):
        connection = FakeConnection({
            "ibes.actu_epsus": pd.DataFrame({"ticker": ["ZZTEST"], "value": [1.4]}),
        })
        work = self.root / "work"
        work.mkdir()
        queries = {
            "ibes_actuals": ('SELECT ticker, value FROM "ibes"."actu_epsus" a WHERE TRUE', None),
            "ibes_forecasts": ('SELECT ticker, value FROM "ibes"."actu_epsus" a WHERE TRUE', None),
        }
        connection.fail_on = 2
        with redirect_stdout(io.StringIO()), self.assertRaises(OSError):
            downloader.extract(connection, work, queries, {}, {})
        self.assertTrue((work / "ibes_actuals-all.csv.json").exists())
        self.assertFalse((work / "ibes_forecasts-all.csv.json").exists())
        connection.fail_on = None
        with redirect_stdout(io.StringIO()):
            downloader.extract(connection, work, queries, {}, {})
        self.assertEqual(connection.calls, 3)

    def test_local_password_prompt_and_sanitized_connection_failure(self):
        import psycopg

        with patch.object(downloader.getpass, "getpass", return_value="private-test-password"), patch.object(
            psycopg, "connect", return_value=FakeConnection()
        ) as open_connection, redirect_stdout(io.StringIO()):
            downloader.connect("test-user")
        self.assertEqual(open_connection.call_args.kwargs["password"], "private-test-password")
        self.assertEqual(open_connection.call_args.kwargs["sslmode"], "require")
        self.assertIn("read_only", open_connection.call_args.kwargs["options"])
        with patch.object(downloader.getpass, "getpass", return_value="private-test-password"), patch.object(
            psycopg, "connect", side_effect=psycopg.OperationalError("private-test-password")
        ), redirect_stdout(io.StringIO()):
            with self.assertRaises(DataError) as caught:
                downloader.connect("test-user")
        self.assertNotIn("private-test-password", str(caught.exception))

    def test_mocked_login_download_pipeline_and_analysis(self):
        raw = self.root / "fixture"
        write_demo(raw)
        config = self.root / "config.toml"
        text = (ROOT / "config.wrds.toml").read_text().replace(
            "start = 2005-01-01", "start = 2023-01-01"
        ).replace("end = 2025-12-31", "end = 2023-12-31")
        config.write_text(text)
        connection = FakeConnection()
        filenames = {
            "forecasts": "ibes_forecasts", "actuals": "ibes_actuals",
            "ibes_link": "ibes_crsp_link", "daily": "crsp_daily",
            "market": "crsp_market", "names": "crsp_names",
            "ccm": "ccm_link", "fundamentals": "compustat_quarterly",
        }
        schedule = calendars.get_calendar("NYSE").schedule("2022-01-01", "2024-05-31")
        dates = set(schedule.index.strftime("%Y-%m-%d"))
        for role, name in filenames.items():
            frame = pd.read_csv(raw / f"{name}.csv", keep_default_na=False)
            frame = frame.replace("", None)
            if role in ("daily", "market"):
                frame = frame[frame["date"].isin(dates)]
            if role == "market":
                frame = frame[["date", "vwretd"]]
            if role == "names":
                frame = frame.drop(columns=["shrcd", "exchcd"]).assign(
                    securitytype="EQTY", securitysubtype="COM", sharetype="NS",
                    usincflg="Y", issuertype="CORP", primaryexch="Q",
                )
            if role == "fundamentals":
                frame["gvkey"] = frame["gvkey"].astype(str).str.zfill(6)
                frame = frame.drop(columns="available_date")
            if role == "ccm":
                frame["gvkey"] = frame["gvkey"].astype(str).str.zfill(6)
            connection.frames[connection.catalog[role][0]] = frame
        output = self.root / "download"
        run = self.root / "run"
        analysis = self.root / "tables"
        argv = [
            "download_wrds", "--config", str(config), "--output-dir", str(output),
            "--run", "--run-dir", str(run), "--analysis-dir", str(analysis),
        ]
        with patch("sys.argv", argv), patch.object(downloader, "connect", return_value=connection), redirect_stdout(io.StringIO()):
            downloader.main()
        self.assertTrue(connection.closed)
        manifest = json.loads((output / "download_manifest.json").read_text())
        self.assertEqual(len(manifest["input_sha256"]), 8)
        panel = pd.read_csv(run / "event_panel.csv")
        self.assertEqual(len(panel), 1)
        self.assertAlmostEqual(panel.iloc[0].sue, 0.015)
        self.assertEqual(len(list(analysis.glob("*.csv"))), 7)
        metadata_path = output / "crsp_names.csv.gz"
        old = pd.read_csv(metadata_path)
        old["shrcd"] = 0
        old.to_csv(metadata_path, index=False, compression="gzip")
        manifest["input_sha256"][metadata_path.name] = downloader.sha256(metadata_path)
        (output / "download_manifest.json").write_text(json.dumps(manifest))
        calls_before = connection.calls
        with redirect_stdout(io.StringIO()):
            downloader.repair_names(connection, config, output, {})
        repaired = pd.read_csv(metadata_path)
        self.assertEqual(repaired["shrcd"].tolist(), [11])
        repaired_manifest = json.loads((output / "download_manifest.json").read_text())
        self.assertEqual(repaired_manifest["input_sha256"][metadata_path.name], downloader.sha256(metadata_path))
        self.assertEqual(len(repaired_manifest["repairs"]), 1)
        self.assertEqual(connection.calls, calls_before)  # validated corrected checkpoint reused



if __name__ == "__main__":
    unittest.main()
