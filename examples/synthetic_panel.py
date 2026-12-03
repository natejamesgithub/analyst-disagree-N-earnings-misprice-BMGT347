"""Generate an invented event panel with a known data-generating process."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.storage import publish
from src.features.abnormal_returns import PATH_DAYS

ANNOUNCE = 1.5
INTERACTION_0 = 8.0
DRIFT = 0.4
INTERACTION_DRIFT = 6.0


def make_synthetic(firms=200, quarters=40, seed=0, daily_noise=0.01):
    rng = np.random.default_rng(seed)
    periods = pd.period_range("2005Q1", periods=quarters, freq="Q")
    n = firms * quarters
    permno = np.tile(np.arange(10001, 10001 + firms), quarters)
    period = periods.repeat(firms)
    pends = period.end_time.normalize()
    announcement = pends + pd.to_timedelta(rng.integers(20, 45, n), unit="D")
    # Keep announcements on weekdays so the dates look like sessions.
    announcement = announcement + pd.to_timedelta(
        np.where(announcement.weekday >= 5, 7 - announcement.weekday, 0), unit="D",
    )

    firm_size = rng.normal(7, 1.5, firms)
    log_cap = np.tile(firm_size, quarters) + rng.normal(0, 0.2, n)
    analysts = np.maximum(2, rng.poisson(np.exp(1.6 + 0.3 * (log_cap - 7))))
    dispersion = np.exp(rng.normal(-2.6, 0.7, n))
    price = np.exp(rng.normal(3.3, 0.6, n))
    consensus = price * rng.normal(0.015, 0.008, n)
    sue = rng.normal(0, 0.004 + 0.04 * dispersion / (1 + dispersion), n)
    sue[rng.random(n) < 0.08] = 0.0

    days = np.arange(PATH_DAYS[0], PATH_DAYS[1] + 1)
    noise = rng.normal(0, daily_noise, (n, len(days)))
    jump = ANNOUNCE * sue + INTERACTION_0 * sue * dispersion
    drift = (DRIFT * sue + INTERACTION_DRIFT * sue * dispersion) / 59
    path = noise
    path[:, days == 0] += jump[:, None]
    path[:, days >= 2] += drift[:, None]

    def window(left, right):
        return path[:, (days >= left) & (days <= right)].sum(axis=1)

    cap = np.exp(log_cap)
    panel = pd.DataFrame({
        "ticker": [f"Z{p}" for p in permno],
        "pends": pends.strftime("%Y-%m-%d"),
        "announcement_date": announcement.strftime("%Y-%m-%d"),
        "event_date": announcement.strftime("%Y-%m-%d"),
        "permno": permno,
        "consensus_eps": consensus,
        "forecast_std_eps": dispersion * np.abs(consensus),
        "analyst_count": analysts,
        "price": price,
        "market_cap_millions": cap,
        "log_market_cap": log_cap,
        "sue": sue,
        "abs_sue": np.abs(sue),
        "dispersion": dispersion,
        "dispersion_price": dispersion * np.abs(consensus) / price,
        "sue_x_dispersion": sue * dispersion,
        "momentum": rng.normal(0.08, 0.3, n),
        "volatility": np.exp(rng.normal(-3.8, 0.4, n)),
        "book_to_market": np.where(rng.random(n) < 0.05, np.nan, np.exp(rng.normal(-0.8, 0.6, n))),
        "abret_0": path[:, days == 0][:, 0],
        "car_m1_p1": window(-1, 1),
        "car_p2_p20": window(2, 20),
        "car_p2_p60": window(2, 60),
    })
    paths = pd.DataFrame({
        "permno": np.repeat(permno, len(days)),
        "pends": np.repeat(panel["pends"].to_numpy(), len(days)),
        "day": np.tile(days, n),
        "abret": path.ravel(),
    })
    return panel, paths


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("directory", type=Path, help="A new output directory")
    cli.add_argument("--firms", type=int, default=200)
    cli.add_argument("--quarters", type=int, default=40)
    cli.add_argument("--seed", type=int, default=0)
    args = cli.parse_args()
    panel, paths = make_synthetic(args.firms, args.quarters, args.seed)
    publish(args.directory, {"event_panel": panel, "event_abnormal_returns": paths})
    print(f"Wrote {len(panel)} synthetic events to {args.directory}")


if __name__ == "__main__":
    main()