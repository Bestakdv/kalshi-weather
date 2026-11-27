"""Backtest summary tables, charts and the Markdown report."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kweather.backtest.run import (
    FORECASTERS,
    GAUSSIAN,
    BacktestResult,
    params_hash,
)
from kweather.evaluation import reliability, stats

LABELS = {
    "clim": "Climatology",
    "raw": "Raw model mean",
    "ngr": "NGR model",
    "mkt": "Market (proportional)",
    "mkt_pow": "Market (power)",
    "used": "Blend (p_used)",
}
DECISION_LABELS = {
    "d1_2320": "Day before, 23:20 UTC",
    "d1_1520": "Day before, 15:20 UTC",
    "d0_1220": "Same day, 12:20 UTC",
}
# Reference categorical palette, light mode (slots 1-3), plus text and surface tokens.
SERIES = {"ngr": "#2a78d6", "mkt": "#eb6834", "used": "#1baf7a"}
TEXT, TEXT_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
TRIALS_COLUMNS = (
    "ts",
    "hash",
    "params",
    "n_events_holdout",
    "logloss_used",
    "logloss_mkt",
    "logloss_ngr",
    "dm_p_used_vs_mkt",
    "edge_slope",
    "edge_slope_lo",
    "edge_slope_hi",
)


@dataclass(frozen=True)
class Comparison:
    label: str
    n_days: int
    mean_diff: float
    lo: float
    hi: float
    dm_stat: float
    dm_p: float


# ---------- numbers ----------


def common_sample(events: pd.DataFrame) -> pd.DataFrame:
    """City-day-decisions where every forecaster has a probability."""
    cols = [f"logloss_{f}" for f in FORECASTERS]
    return events.dropna(subset=cols)


def score_table(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in FORECASTERS:
        row: dict[str, Any] = {
            "forecaster": LABELS[f],
            "log loss": events[f"logloss_{f}"].mean(),
            "Brier": events[f"brier_{f}"].mean(),
            "RPS": events[f"rps_{f}"].mean(),
            "CRPS (°F)": events[f"crps_{f}"].mean() if f in GAUSSIAN else np.nan,
        }
        rows.append(row)
    table = pd.DataFrame(rows)
    brier = {f: events[f"brier_{f}"] for f in FORECASTERS}
    table["Brier skill vs climatology"] = [
        stats_skill(brier[f], brier["clim"]) for f in FORECASTERS
    ]
    table["Brier skill vs market"] = [stats_skill(brier[f], brier["mkt"]) for f in FORECASTERS]
    return table


def stats_skill(score: pd.Series, ref: pd.Series) -> float:
    from kweather.evaluation.scores import skill_score

    return float(skill_score(score.to_numpy(float), ref.to_numpy(float)))


def compare(events: pd.DataFrame, a: str, b: str, label: str, seed: int = 0) -> Comparison:
    """Paired log-loss difference a - b, averaged across cities (and decisions) by date."""
    daily = (events[f"logloss_{a}"] - events[f"logloss_{b}"]).groupby(events["climate_date"]).mean()
    d = daily.sort_index().to_numpy(float)
    if len(d) < 3:
        nan = float("nan")
        return Comparison(label, len(d), nan, nan, nan, nan, nan)
    mean, lo, hi = stats.block_bootstrap_ci(d, seed=seed)
    stat, p = stats.diebold_mariano(d)
    return Comparison(label, len(d), mean, lo, hi, stat, p)


def edge_slope(brackets: pd.DataFrame, seed: int = 0) -> tuple[float, float, float, int]:
    b = brackets.dropna(subset=["p_ngr", "p_mkt"])
    if b["climate_date"].nunique() < 10:
        nan = float("nan")
        return nan, nan, nan, len(b)
    x = (b["p_ngr"] - b["p_mkt"]).to_numpy(float)
    y = (b["outcome"] - b["p_mkt"]).to_numpy(float)
    dates = pd.to_datetime(b["climate_date"]).to_numpy()
    slope, lo, hi = stats.edge_slope(x, y, dates, seed=seed)
    return slope, lo, hi, len(b)


def passes_alert_bar(
    cmp_used: Comparison, slope_ci: tuple[float, float, float, int]
) -> tuple[bool, str]:
    """The pre-agreed rule for moving on to alerts, evaluated on the holdout.

    Pass if the blend's log loss is at or below the market's, or if the edge-bucket slope
    CI lies entirely above 0 (the model's disagreement with the market carries information).
    """
    if cmp_used.mean_diff <= 0:
        return True, "blend log loss is at or below the market's on the holdout"
    if slope_ci[1] > 0:
        return True, "the edge-bucket slope CI lies above 0"
    return False, "blend log loss is above the market's and the edge-slope CI does not lie above 0"


def trade_summary(trades: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    filled = trades[trades["filled"]]
    if filled.empty:
        return pd.DataFrame(columns=[*by, "trades", "win rate", "P&L ($)", "P&L per trade ($)"])
    g = filled.groupby(list(by))
    out = pd.DataFrame(
        {
            "trades": g.size(),
            "win rate": g["won"].mean(),
            "P&L ($)": g["pnl"].sum(),
            "P&L per trade ($)": g["pnl"].mean(),
        }
    ).reset_index()
    return out


# ---------- charts ----------


def _style(ax: Any) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)
    ax.title.set_color(TEXT)


def _fig(ncols: int = 1, width: float = 6.4, height: float = 4.0) -> tuple[Any, Any]:
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), facecolor=SURFACE)
    return fig, axes


def chart_reliability(brackets: pd.DataFrame, path: Path) -> None:
    b = brackets.dropna(subset=["p_ngr", "p_mkt", "p_used"])
    fig, axes = _fig(3, 12.0, 4.2)
    groups = (b["icao"].astype(str) + "|" + b["climate_date"].astype(str)).to_numpy()
    y = b["outcome"].to_numpy(float)
    for ax, f in zip(axes, ("ngr", "mkt", "used"), strict=True):
        p = b[f"p_{f}"].to_numpy(float)
        table = reliability.reliability_table(p, y, n_bins=10)
        edges = np.asarray(table.attrs["edges"], dtype=float)
        bars = reliability.consistency_bars(p, groups, edges, seed=0)
        ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle="--")
        ax.fill_between(
            table["p_mean"], bars["lo"], bars["hi"], color=SERIES[f], alpha=0.15, linewidth=0
        )
        ax.plot(
            table["p_mean"],
            table["obs_freq"],
            color=SERIES[f],
            linewidth=2,
            marker="o",
            markersize=5,
        )
        ax.set_title(LABELS[f], fontsize=11)
        ax.set_xlabel("forecast probability")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        _style(ax)
    axes[0].set_ylabel("observed frequency")
    fig.suptitle("Reliability, all bracket-days (band = 95% consistency range)", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def chart_pit(events: pd.DataFrame, path: Path) -> None:
    e = events.dropna(subset=["cli_high_f", "mu_ngr", "sigma_ngr"])
    u = reliability.pit_gaussian_integer(
        e["cli_high_f"].to_numpy(float),
        e["mu_ngr"].to_numpy(float),
        e["sigma_ngr"].to_numpy(float),
        seed=0,
    )
    counts = reliability.pit_histogram(u, n_bins=10)
    fig, ax = _fig()
    ax.bar(
        np.arange(10) / 10 + 0.05, counts / max(len(u), 1) * 10, width=0.096, color=SERIES["ngr"]
    )
    ax.axhline(1.0, color=TEXT_2, linewidth=1, linestyle="--")
    ax.set_xlabel("PIT value")
    ax.set_ylabel("density (1 = calibrated)")
    ax.set_title(f"NGR randomized PIT (n = {len(u)})", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def chart_edge(brackets: pd.DataFrame, slope: float, path: Path) -> None:
    b = brackets.dropna(subset=["p_ngr", "p_mkt"])
    x = (b["p_ngr"] - b["p_mkt"]).to_numpy(float)
    y = (b["outcome"] - b["p_mkt"]).to_numpy(float)
    fig, ax = _fig()
    if len(x) >= 20:
        edges = np.unique(np.quantile(x, np.linspace(0, 1, 16)))
        idx = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
        bx = np.array([x[idx == i].mean() for i in range(len(edges) - 1)])
        by = np.array([y[idx == i].mean() for i in range(len(edges) - 1)])
        ax.plot(
            bx, by, color=SERIES["ngr"], marker="o", markersize=6, linewidth=0, label="binned mean"
        )
        grid = np.linspace(x.min(), x.max(), 50)
        ax.plot(grid, slope * grid, color=TEXT_2, linewidth=1.5, label=f"slope {slope:.2f}")
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_2)
    ax.axhline(0, color=GRID, linewidth=1)
    ax.axvline(0, color=GRID, linewidth=1)
    ax.set_xlabel("model minus market probability")
    ax.set_ylabel("outcome minus market probability")
    ax.set_title("Does the model's disagreement with the market pay?", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def chart_logloss_time(events: pd.DataFrame, path: Path) -> None:
    e = common_sample(events)
    fig, ax = _fig(1, 8.0, 4.0)
    for f in ("ngr", "mkt", "used"):
        s = e.groupby("climate_date")[f"logloss_{f}"].mean()
        s.index = pd.to_datetime(s.index)
        r = s.sort_index().rolling("30D").mean()
        ax.plot(r.index, r.to_numpy(), color=SERIES[f], linewidth=2, label=LABELS[f])
    ax.set_ylabel("log loss, 30-day rolling mean")
    ax.set_title("Log loss over time (lower is better)", fontsize=11)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_2)
    _style(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def chart_pnl(trades: pd.DataFrame, path: Path) -> None:
    fig, ax = _fig(1, 8.0, 4.0)
    colors = {"taker": SERIES["mkt"], "maker": SERIES["ngr"]}
    for variant in ("taker", "maker"):
        t = trades[(trades["variant"] == variant) & trades["filled"]]
        if t.empty:
            continue
        s = t.groupby("climate_date")["pnl"].sum()
        s.index = pd.to_datetime(s.index)
        ax.plot(
            s.index,
            s.sort_index().cumsum().to_numpy(),
            color=colors[variant],
            linewidth=2,
            label=variant,
        )
    ax.axhline(0, color=GRID, linewidth=1)
    ax.set_ylabel("cumulative P&L ($, 1 contract per trade)")
    ax.set_title("Simulated paper P&L", fontsize=11)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_2)
    _style(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


# ---------- markdown ----------


def _md(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else format(v, floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _cmp_table(cmps: Sequence[Comparison]) -> str:
    df = pd.DataFrame(
        [
            {
                "comparison": c.label,
                "days": c.n_days,
                "mean daily difference": c.mean_diff,
                "95% CI": f"[{c.lo:.4f}, {c.hi:.4f}]",
                "DM statistic": c.dm_stat,
                "DM p-value": c.dm_p,
            }
            for c in cmps
        ]
    )
    return _md(df)


def write_report(result: BacktestResult, out_dir: Path, now: datetime | None = None) -> Path:
    """Write backtest.md and its charts into out_dir and append a row to trials.csv."""
    now = now or datetime.now(UTC)
    out_dir.mkdir(parents=True, exist_ok=True)
    charts = out_dir / "charts"
    charts.mkdir(exist_ok=True)

    ev = result.events
    br = result.brackets
    common = common_sample(ev)
    keys = common[["event_ticker", "decision"]]
    br_common = br.merge(keys, on=["event_ticker", "decision"])
    dev, hold = common[~common["holdout"]], common[common["holdout"]]
    br_dev, br_hold = br_common[~br_common["holdout"]], br_common[br_common["holdout"]]

    chart_reliability(br_common, charts / "reliability.png")
    chart_pit(ev, charts / "pit.png")
    slope_all = edge_slope(br_common)
    chart_edge(br_common, slope_all[0], charts / "edge_slope.png")
    chart_logloss_time(ev, charts / "logloss_over_time.png")
    chart_pnl(result.trades, charts / "pnl.png")

    hold_used = compare(hold, "used", "mkt", "blend minus market")
    hold_ngr = compare(hold, "ngr", "mkt", "NGR minus market")
    dev_used = compare(dev, "used", "mkt", "blend minus market")
    dev_ngr = compare(dev, "ngr", "mkt", "NGR minus market")
    slope_hold = edge_slope(br_hold)
    slope_dev = edge_slope(br_dev)
    passed, why = passes_alert_bar(hold_used, slope_hold)

    h = params_hash(result.params)
    lines: list[str] = [
        "# Backtest results",
        "",
        f"Generated {now:%Y-%m-%d %H:%M} UTC · config hash `{h}` · "
        f"trial {_trial_count(out_dir) + 1} in `trials.csv`.",
        "",
        "Every settled daily-high market is scored at three decision times. The model is refit "
        "monthly on days whose official high was already published, forecasts come from runs "
        "that were available at decision time, and market prices come from the last hourly "
        "candle at or before decision time. The final holdout is every "
        "event from 2026-08-01 on; nothing was tuned on it.",
        "",
        "## Verdict on the holdout",
        "",
        f"**{'Passes' if passed else 'Does not pass'}** the pre-agreed bar for building alerts: "
        f"{why}.",
        "",
        _cmp_table([hold_used, hold_ngr]),
        "",
        f"Edge-bucket slope (holdout): {slope_hold[0]:.3f}, 95% CI "
        f"[{slope_hold[1]:.3f}, {slope_hold[2]:.3f}], {slope_hold[3]} bracket-days.",
        "",
        "Negative differences favor the model. CIs come from a 7-day moving-block bootstrap "
        "(2,000 resamples); the Diebold-Mariano test uses the Harvey-Leybourne-Newbold correction.",
        "",
        "## Data",
        "",
        f"- Scored city-day-decisions: {len(ev)} (with a usable market price: {len(common)}; "
        f"holdout {len(hold)}).",
        f"- Stations: {', '.join(sorted(ev['icao'].unique())) if len(ev) else 'none'}.",
        f"- Date range: {ev['climate_date'].min()} to {ev['climate_date'].max()}."
        if len(ev)
        else "- Date range: none.",
        f"- Monthly fits: {len(result.fits)}.",
        f"- Skipped events: {result.skipped or 'none'}.",
        "",
    ]
    for name, sub in (("Holdout (2026-08-01 on)", hold), ("Development (before 2026-08-01)", dev)):
        lines += [f"## Scores: {name}", ""]
        if sub.empty:
            lines += ["No events.", ""]
            continue
        lines += ["All decision times together:", "", _md(score_table(sub)), ""]
        for d, label in DECISION_LABELS.items():
            part = sub[sub["decision"] == d]
            if part.empty:
                continue
            t = score_table(part)[["forecaster", "log loss", "Brier", "RPS"]]
            lines += [f"**{label}** ({len(part)} city-days)", "", _md(t), ""]
    lines += [
        "## Development-period comparisons",
        "",
        _cmp_table([dev_used, dev_ngr]),
        "",
        f"Edge-bucket slope (development): {slope_dev[0]:.3f}, 95% CI "
        f"[{slope_dev[1]:.3f}, {slope_dev[2]:.3f}].",
        "",
        "## Calibration",
        "",
        "![Reliability](charts/reliability.png)",
        "",
        "![PIT histogram](charts/pit.png)",
        "",
        "![Edge-bucket slope](charts/edge_slope.png)",
        "",
        "![Log loss over time](charts/logloss_over_time.png)",
        "",
        "## Trading simulation",
        "",
        "One contract per qualifying bracket under the live edge rules (fees included, minimum "
        "edge after fees, never both sides of a bracket). Taker trades fill at the ask at "
        "decision time. Maker trades rest one cent inside the spread and count as filled only if "
        "an hourly candle that starts after the decision and ends by the cancel-by time shows a "
        "trade at the limit or better; queue position is ignored, so maker results are "
        "optimistic. Order-book depth is unknown, so the visible-size rule is not applied. "
        "Brackets on books quoted only at 1¢/99¢ are excluded.",
        "",
        "![P&L](charts/pnl.png)",
        "",
    ]
    tr = result.trades
    if tr.empty:
        lines += ["No qualifying trades.", ""]
    else:
        tr = tr.assign(
            period=np.where(tr["holdout"], "holdout", "development"),
            month=pd.to_datetime(tr["climate_date"]).dt.strftime("%Y-%m"),
            price_bucket=pd.cut(
                tr["price"],
                [0, 0.1, 0.3, 0.7, 0.9, 1.0],
                labels=["<10¢", "10-30¢", "30-70¢", "70-90¢", ">90¢"],
            ).astype(str),
        )
        lines += [
            "By period and variant:",
            "",
            _md(trade_summary(tr, ["period", "variant"]), ".3f"),
            "",
            "By city (holdout and development together):",
            "",
            _md(trade_summary(tr, ["variant", "icao"]), ".3f"),
            "",
            "By side:",
            "",
            _md(trade_summary(tr, ["variant", "side"]), ".3f"),
            "",
            "By price bucket:",
            "",
            _md(trade_summary(tr, ["variant", "price_bucket"]), ".3f"),
            "",
            "By month:",
            "",
            _md(trade_summary(tr, ["variant", "month"]), ".3f"),
            "",
        ]
    lines += [
        "## Settings",
        "",
        "```",
        *[f"{k}: {v}" for k, v in sorted(result.params.items())],
        "```",
        "",
    ]
    md_path = out_dir / "backtest.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    _append_trial(
        out_dir / "trials.csv",
        {
            "ts": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hash": h,
            "params": result.params,
            "n_events_holdout": len(hold),
            "logloss_used": hold["logloss_used"].mean() if len(hold) else "",
            "logloss_mkt": hold["logloss_mkt"].mean() if len(hold) else "",
            "logloss_ngr": hold["logloss_ngr"].mean() if len(hold) else "",
            "dm_p_used_vs_mkt": hold_used.dm_p,
            "edge_slope": slope_hold[0],
            "edge_slope_lo": slope_hold[1],
            "edge_slope_hi": slope_hold[2],
        },
    )
    return md_path


def _trial_count(out_dir: Path) -> int:
    path = out_dir / "trials.csv"
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8", newline="") as fh:
        return max(sum(1 for _ in fh) - 1, 0)


def _append_trial(path: Path, row: dict[str, Any]) -> None:
    import json

    new = not path.is_file()
    with path.open("a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if new:
            w.writerow(TRIALS_COLUMNS)
        out = []
        for c in TRIALS_COLUMNS:
            v = row[c]
            if isinstance(v, dict):
                v = json.dumps(v, sort_keys=True)
            elif isinstance(v, float):
                v = "" if np.isnan(v) else f"{v:.6f}"
            out.append(v)
        w.writerow(out)
