"""Backtest the intraday momentum rules.

The scan uses the open of the first minute and the close of the last minute
before the entry. The buy fills at the entry minute's open. A trailing stop
is judged on each minute's low before that same minute can set a new high.
When the buy-price exit is on, that stop is the filled buy price and starts
on the minute after the buy. The trail is still measured from the entry open.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

NY = "America/New_York"
BAR_COLUMNS = ["symbol", "timestamp", "open", "high", "low", "close", "volume", "trade_count"]


class BacktestCancelled(Exception):
    """Raised when the user stops a run."""


@dataclass(frozen=True)
class BacktestParams:
    bars_dir: Path
    start: date
    end: date
    starting_cash: float = 100_000.0
    top_n: int = 10
    volume_multiple: float = 2.0
    lookback_days: int = 20
    trail_percent: float = 0.5
    breakeven: bool = False
    slippage_bps: float = 5.0
    commission_per_share: float = 0.0
    scan_start: time = time(9, 30)
    entry_time: time = time(10, 0)
    flatten_time: time = time(15, 55)
    ranking: str = "gain"
    output_dir: Path | None = None


@dataclass(frozen=True)
class Trade:
    session: date
    symbol: str
    shares: int
    entry_minute: int
    entry_price: float
    exit_minute: int
    exit_price: float
    reason: str
    pnl: float
    return_pct: float


@dataclass
class BacktestResult:
    params: BacktestParams
    trades: list[Trade]
    equity_points: list[tuple[datetime, float]]
    stats: dict
    report_dir: Path


def list_sessions(bars_dir: Path) -> list[date]:
    if not bars_dir.is_dir():
        return []
    sessions: list[date] = []
    for path in bars_dir.glob("*.parquet"):
        try:
            sessions.append(date.fromisoformat(path.stem))
        except ValueError:
            continue
    return sorted(sessions)


def validate_params(params: BacktestParams) -> None:
    if params.entry_time <= params.scan_start:
        raise ValueError("Entry time has to be after the scan start.")
    if params.flatten_time <= params.entry_time:
        raise ValueError("The flatten time has to be after the entry time.")
    if params.top_n < 1:
        raise ValueError("The top list has to include at least one stock.")
    if params.lookback_days < 1:
        raise ValueError("Lookback has to be at least one session.")
    if params.starting_cash <= 0:
        raise ValueError("Starting cash has to be positive.")
    if params.trail_percent < 0 or params.slippage_bps < 0 or params.commission_per_share < 0:
        raise ValueError("Trail, slippage, and commission cannot be negative.")
    if params.start > params.end:
        raise ValueError("The start date is after the end date.")
    if params.ranking not in {"gain", "mix"}:
        raise ValueError("Ranking has to be percent gain or the one-third mix.")

    sessions = list_sessions(params.bars_dir)
    if not sessions:
        raise ValueError(f"No session files in {params.bars_dir}")
    trade_days = [day for day in sessions if params.start <= day <= params.end]
    if not trade_days:
        raise ValueError("That date range has no saved sessions.")
    prior = [day for day in sessions if day < params.start]
    if len(prior) < params.lookback_days:
        earliest = (
            sessions[params.lookback_days].isoformat()
            if len(sessions) > params.lookback_days
            else "not available in this folder"
        )
        raise ValueError(
            f"The volume average needs {params.lookback_days} sessions before "
            f"{params.start.isoformat()}. This folder has {len(prior)}. "
            f"The earliest start date for that lookback is {earliest}."
        )


def run_backtest(params: BacktestParams, log=None, progress=None, cancel=None) -> BacktestResult:
    validate_params(params)
    say = log or (lambda _message: None)
    tick = progress or (lambda _done, _total: None)

    def stopped() -> None:
        if cancel is not None and cancel.is_set():
            raise BacktestCancelled()

    sessions = list_sessions(params.bars_dir)
    trade_days = [day for day in sessions if params.start <= day <= params.end]
    warmup = [day for day in sessions if day < params.start][-params.lookback_days :]
    load_days = warmup + trade_days
    say(
        f"Trading {trade_days[0].isoformat()} through {trade_days[-1].isoformat()}. "
        f"Volume warmup is {warmup[0].isoformat()} through {warmup[-1].isoformat()}."
    )
    say(
        "A stop is filled from the minute low. That minute does not also raise the high."
    )
    tick(0, 0)
    stopped()
    scan_start = _minute(params.scan_start)
    entry_minute = _minute(params.entry_time)
    trade_keys = {day.isoformat() for day in trade_days}
    morning_parts = []
    entry_opens: dict[tuple[str, str], float] = {}
    symbols_seen: set[str] = set()
    bar_count = 0
    say(f"Reading {len(load_days)} session files, one day at a time.")
    for index, day in enumerate(load_days, start=1):
        stopped()
        say(f"Reading {day.isoformat()}, {index} of {len(load_days)}.")
        day_frame = _read_day(params.bars_dir, day)
        bar_count += len(day_frame)
        symbols_seen.update(day_frame["symbol"].astype(str).unique())
        morning_parts.append(_morning_stats(day_frame, scan_start, entry_minute))
        if day.isoformat() in trade_keys:
            entry_opens.update(_entry_opens(day_frame, entry_minute))
        del day_frame
        tick(index, len(load_days))
    stopped()
    say(f"Loaded {bar_count:,} bars across {len(symbols_seen)} symbols.")

    morning = pd.concat(morning_parts, ignore_index=True)
    del morning_parts
    session_keys = [day.isoformat() for day in load_days]
    symbols = sorted(morning["symbol"].unique())
    volume = (
        morning.pivot(index="session", columns="symbol", values="volume")
        .reindex(index=session_keys, columns=symbols)
    )
    # Days before a symbol's first print stay empty. Later gaps count as zero volume.
    seen = volume.notna().cumsum() > 0
    prior_avg = volume.fillna(0.0).where(seen).shift(1).rolling(
        params.lookback_days, min_periods=params.lookback_days
    ).mean()
    gain = (
        morning.pivot(index="session", columns="symbol", values="gain")
        .reindex(index=session_keys, columns=symbols)
    )
    trades_count = None
    trade_avg = None
    if params.ranking == "mix":
        trades_count = (
            morning.pivot(index="session", columns="symbol", values="trade_count")
            .reindex(index=session_keys, columns=symbols)
        )
        trade_seen = trades_count.notna().cumsum() > 0
        trade_avg = trades_count.fillna(0.0).where(trade_seen).shift(1).rolling(
            params.lookback_days, min_periods=params.lookback_days
        ).mean()
        say(
            "Eligible names are ranked by equal parts of percent gain, "
            "relative volume, and relative trade count."
        )
    closes = _session_closes(params.bars_dir)
    member_map = _membership(params.bars_dir)
    if member_map:
        say("Each session is ranked from the S&P 500 members that morning.")

    slip = params.slippage_bps / 10_000
    trail = params.trail_percent / 100
    equity = float(params.starting_cash)
    trades: list[Trade] = []
    points: list[tuple[datetime, float]] = [
        (datetime.combine(trade_days[0], time(9, 30)), equity)
    ]
    say("Scan ready. Running the sessions.")

    for index, session in enumerate(trade_days, start=1):
        stopped()
        key = session.isoformat()
        allowed = member_map.get(key) if member_map else None
        if member_map and allowed is None:
            say(f"{key}  no membership row")
            equity_unchanged = True
        else:
            equity_unchanged = False
        if equity_unchanged:
            picks = []
        elif params.ranking == "mix":
            picks = _rank_mix(
                _limit(gain.loc[key], allowed),
                _limit(volume.loc[key], allowed),
                _limit(prior_avg.loc[key], allowed),
                _limit(trades_count.loc[key], allowed),
                _limit(trade_avg.loc[key], allowed),
                params.volume_multiple,
                params.top_n,
            )
        else:
            picks = _rank_day(
                _limit(gain.loc[key], allowed),
                _limit(volume.loc[key], allowed),
                _limit(prior_avg.loc[key], allowed),
                params.volume_multiple,
                params.top_n,
            )
        buyable = []
        for symbol, gain_pct in picks:
            entry_open = entry_opens.get((key, symbol))
            if entry_open is None or entry_open <= 0:
                say(f"{key}  skipped {symbol}: no trade at the entry minute")
                continue
            buyable.append((symbol, gain_pct, float(entry_open)))

        day_pnl = 0.0
        bought: list[str] = []
        if buyable:
            allocation = equity / len(buyable)
            day_frame = _read_day(params.bars_dir, session)
            flatten_minute = _flatten_minute(params.flatten_time, closes.get(session, time(16, 0)))
            for symbol, _gain_pct, entry_open in buyable:
                entry_fill = entry_open * (1 + slip)
                shares = int(allocation // entry_fill)
                if shares < 1:
                    say(f"{key}  skipped {symbol}: price is above its equal slice of the account")
                    continue
                bars = _symbol_bars(day_frame, symbol, entry_minute)
                if bars is None:
                    say(f"{key}  skipped {symbol}: no bars after the entry")
                    continue
                outcome = _simulate_exit(
                    bars,
                    entry_minute,
                    flatten_minute,
                    trail,
                    params.breakeven,
                    slip,
                )
                if outcome is None:
                    say(f"{key}  skipped {symbol}: no exit bar")
                    continue
                exit_fill, exit_minute, reason = outcome
                commission = params.commission_per_share * shares * 2
                pnl = (exit_fill - entry_fill) * shares - commission
                trades.append(
                    Trade(
                        session=session,
                        symbol=symbol,
                        shares=shares,
                        entry_minute=entry_minute,
                        entry_price=entry_fill,
                        exit_minute=exit_minute,
                        exit_price=exit_fill,
                        reason=reason,
                        pnl=pnl,
                        return_pct=(exit_fill / entry_fill - 1) * 100,
                    )
                )
                day_pnl += pnl
                bought.append(symbol)
            del day_frame

        equity += day_pnl
        points.append((datetime.combine(session, time(16, 0)), equity))
        if bought:
            say(
                f"{key}  bought {len(bought)}: {', '.join(bought)}  "
                f"day P&L {_money(day_pnl)}"
            )
        else:
            say(f"{key}  no buys")
        tick(index, len(trade_days))

    stats = _stats(trades, [value for _stamp, value in points], params.starting_cash, trade_days)
    result = BacktestResult(params, trades, points, stats, Path())
    result.report_dir = _save_report(result)
    say(
        f"Finished. Equity {_money(stats['ending_equity'])} "
        f"({stats['return_pct'] * 100:+.2f}%). "
        f"Trades {stats['trades']}. Report {result.report_dir}"
    )
    return result


def _read_day(bars_dir: Path, day: date) -> pd.DataFrame:
    path = bars_dir / f"{day.isoformat()}.parquet"
    frame = pq.read_table(path, columns=BAR_COLUMNS).to_pandas()
    stamps = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(NY)
    work = pd.DataFrame(
        {
            "symbol": frame["symbol"].astype("string"),
            "session": day.isoformat(),
            "minute": (stamps.dt.hour * 60 + stamps.dt.minute).astype("int16"),
            "open": frame["open"].to_numpy(dtype="float64"),
            "high": frame["high"].to_numpy(dtype="float64"),
            "low": frame["low"].to_numpy(dtype="float64"),
            "close": frame["close"].to_numpy(dtype="float64"),
            "volume": frame["volume"].to_numpy(dtype="float64"),
            "trade_count": frame["trade_count"].to_numpy(dtype="float64"),
        }
    )
    return work.sort_values(["symbol", "minute"], kind="mergesort")


def _morning_stats(frame: pd.DataFrame, scan_start: int, entry_minute: int) -> pd.DataFrame:
    window = frame[(frame["minute"] >= scan_start) & (frame["minute"] < entry_minute)]
    stats = (
        window.groupby(["session", "symbol"], sort=False)
        .agg(
            open_px=("open", "first"),
            end_px=("close", "last"),
            volume=("volume", "sum"),
            trade_count=("trade_count", "sum"),
            first_minute=("minute", "min"),
            last_minute=("minute", "max"),
        )
        .reset_index()
    )
    complete = stats[
        (stats["first_minute"] == scan_start)
        & (stats["last_minute"] == entry_minute - 1)
        & (stats["open_px"] > 0)
    ].copy()
    complete["gain"] = (complete["end_px"] - complete["open_px"]) / complete["open_px"]
    return complete


def _entry_opens(frame: pd.DataFrame, entry_minute: int) -> dict[tuple[str, str], float]:
    rows = frame.loc[frame["minute"] == entry_minute, ["session", "symbol", "open"]]
    rows = rows.drop_duplicates(["session", "symbol"], keep="first")
    return {
        (session, symbol): price
        for session, symbol, price in rows.itertuples(index=False, name=None)
    }


def _membership(bars_dir: Path) -> dict[str, set[str]]:
    path = bars_dir.parent / "membership.csv"
    if not path.exists():
        return {}
    frame = pd.read_csv(path, dtype=str)
    grouped: dict[str, set[str]] = {}
    for session, symbols in frame.groupby("date")["symbol"]:
        grouped[str(session)] = set(symbols.tolist())
    return grouped


def _limit(series: pd.Series, allowed: set[str] | None) -> pd.Series:
    if allowed is None:
        return series
    keep = [name for name in series.index if name in allowed]
    return series.reindex(keep)


def _rank_day(gain: pd.Series, volume: pd.Series, average: pd.Series, multiple: float, top_n: int):
    mask = (
        gain.notna()
        & volume.notna()
        & average.notna()
        & (gain > 0)
        & (average > 0)
        & (volume >= multiple * average)
    )
    chosen = gain[mask]
    if chosen.empty:
        return []
    table = chosen.rename("gain").reset_index()
    if "symbol" not in table.columns:
        table = table.rename(columns={table.columns[0]: "symbol"})
    table = table.sort_values(["gain", "symbol"], ascending=[False, True]).head(top_n)
    return list(zip(table["symbol"].tolist(), table["gain"].tolist()))


def _rank_mix(
    gain: pd.Series,
    volume: pd.Series,
    average: pd.Series,
    trades: pd.Series,
    trade_average: pd.Series,
    multiple: float,
    top_n: int,
):
    mask = (
        gain.notna()
        & volume.notna()
        & average.notna()
        & trades.notna()
        & trade_average.notna()
        & (gain > 0)
        & (average > 0)
        & (trade_average > 0)
        & (volume >= multiple * average)
    )
    if not bool(mask.any()):
        return []
    chosen = gain[mask]
    table = pd.DataFrame(
        {
            "symbol": chosen.index.astype(str),
            "gain": chosen.to_numpy(),
            "relative_volume": (volume[mask] / average[mask]).to_numpy(),
            "relative_trades": (trades[mask] / trade_average[mask]).to_numpy(),
        }
    )
    table["score"] = (
        table["gain"].rank(ascending=False, method="average")
        + table["relative_volume"].rank(ascending=False, method="average")
        + table["relative_trades"].rank(ascending=False, method="average")
    ) / 3
    table = table.sort_values(["score", "symbol"], ascending=[True, True]).head(top_n)
    return list(zip(table["symbol"].tolist(), table["gain"].tolist()))


def _symbol_bars(day_frame: pd.DataFrame | None, symbol: str, entry_minute: int):
    if day_frame is None:
        return None
    rows = day_frame.loc[day_frame["symbol"] == symbol, ["minute", "open", "high", "low", "close"]]
    rows = rows.loc[rows["minute"] >= entry_minute]
    if rows.empty:
        return None
    return (
        rows["minute"].to_numpy(),
        rows["open"].to_numpy(),
        rows["high"].to_numpy(),
        rows["low"].to_numpy(),
        rows["close"].to_numpy(),
    )


def _simulate_exit(bars, entry_minute: int, flatten_minute: int, trail: float, breakeven: bool, slip: float):
    minutes, opens, highs, lows, closes = bars
    start = None
    for index, minute in enumerate(minutes):
        if int(minute) == entry_minute:
            start = index
            break
    if start is None:
        return None

    entry_ref = float(opens[start])
    if entry_ref <= 0:
        return None
    entry_fill = entry_ref * (1 + slip)
    high_water = entry_ref

    for index in range(start, len(minutes)):
        minute = int(minutes[index])
        bar_open = float(opens[index])
        bar_high = float(highs[index])
        bar_low = float(lows[index])
        if minute == entry_minute:
            # The buy minute keeps the trail. Its low is at or below the open,
            # so a buy-price stop on this minute would sell every trade at once.
            stop, reason = _stop(high_water, trail, False, entry_fill)
            if bar_low <= stop:
                raw = bar_open if bar_open <= stop else stop
                return raw * (1 - slip), minute, reason
            high_water = max(high_water, bar_high)
            continue
        if minute >= flatten_minute:
            return bar_open * (1 - slip), minute, "flatten"
        stop, reason = _stop(high_water, trail, breakeven, entry_fill)
        if bar_open <= stop:
            return bar_open * (1 - slip), minute, reason
        if bar_low <= stop:
            return stop * (1 - slip), minute, reason
        high_water = max(high_water, bar_high)

    last = len(minutes) - 1
    return float(closes[last]) * (1 - slip), int(minutes[last]), "flatten"


def _stop(high_water: float, trail: float, breakeven: bool, buy_price: float) -> tuple[float, str]:
    trail_stop = high_water * (1 - trail)
    if breakeven and trail_stop < buy_price:
        return buy_price, "breakeven"
    return trail_stop, "trail"


def _session_closes(bars_dir: Path) -> dict[date, time]:
    closes: dict[date, time] = {}
    for path in (bars_dir / "calendar.csv", bars_dir.parent / "calendar.csv"):
        if not path.exists():
            continue
        calendar = pd.read_csv(path)
        for row in calendar.itertuples(index=False):
            try:
                closes[date.fromisoformat(str(row.date))] = _parse_hhmm(str(row.close))
            except (ValueError, AttributeError):
                continue
        break
    return closes


def _flatten_minute(flatten_time: time, session_close: time) -> int:
    flatten = _minute(flatten_time)
    close = _minute(session_close)
    if flatten >= close:
        return close - 5
    return flatten


def _stats(trades: list[Trade], equity: list[float], starting_cash: float, trade_days: list[date]) -> dict:
    ending = equity[-1]
    net = ending - starting_cash
    wins = [trade.pnl for trade in trades if trade.pnl > 0]
    losses = [trade.pnl for trade in trades if trade.pnl < 0]
    gross_win = sum(wins)
    gross_loss = -sum(losses)
    peak = equity[0]
    max_dd = 0.0
    for value in equity:
        peak = max(peak, value)
        if peak > 0:
            max_dd = max(max_dd, (peak - value) / peak)
    return {
        "starting_cash": starting_cash,
        "ending_equity": ending,
        "net_profit": net,
        "return_pct": (net / starting_cash) if starting_cash else 0.0,
        "max_drawdown_pct": max_dd,
        "trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": (len(wins) / len(trades)) if trades else 0.0,
        "avg_win": (gross_win / len(wins)) if wins else None,
        "avg_loss": (gross_loss / len(losses)) if losses else None,
        "profit_factor": (gross_win / gross_loss) if gross_loss else None,
        "avg_trade": (net / len(trades)) if trades else None,
        "sessions": len(trade_days),
        "sessions_with_trades": len({trade.session for trade in trades}),
    }


def _save_report(result: BacktestResult) -> Path:
    params = result.params
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = params.output_dir if params.output_dir is not None else params.bars_dir.parent / "reports"
    rank_name = "mix" if params.ranking == "mix" else "gain"
    folder = root / f"{stamp}_top{params.top_n}_trail{params.trail_percent:.2f}_{rank_name}"
    folder.mkdir(parents=True, exist_ok=True)
    trades = pd.DataFrame(
        [
            {
                "date": trade.session.isoformat(),
                "symbol": trade.symbol,
                "shares": trade.shares,
                "entry_time": _hhmm(trade.entry_minute),
                "entry_price": round(trade.entry_price, 4),
                "exit_time": _hhmm(trade.exit_minute),
                "exit_price": round(trade.exit_price, 4),
                "reason": trade.reason,
                "pnl": round(trade.pnl, 2),
                "return_pct": round(trade.return_pct, 4),
            }
            for trade in result.trades
        ]
    )
    trades.to_csv(folder / "trades.csv", index=False)
    pd.DataFrame(
        {
            "time": [stamp.isoformat(sep=" ") for stamp, _value in result.equity_points],
            "equity": [round(value, 2) for _stamp, value in result.equity_points],
        }
    ).to_csv(folder / "equity.csv", index=False)
    summary = {
        "stats": result.stats,
        "params": {
            "start": params.start.isoformat(),
            "end": params.end.isoformat(),
            "starting_cash": params.starting_cash,
            "top_n": params.top_n,
            "ranking": params.ranking,
            "volume_multiple": params.volume_multiple,
            "lookback_days": params.lookback_days,
            "trail_percent": params.trail_percent,
            "breakeven": params.breakeven,
            "slippage_bps": params.slippage_bps,
            "commission_per_share": params.commission_per_share,
            "scan_start": params.scan_start.strftime("%H:%M"),
            "entry_time": params.entry_time.strftime("%H:%M"),
            "flatten_time": params.flatten_time.strftime("%H:%M"),
            "bars_dir": str(params.bars_dir),
            "output_dir": str(root),
        },
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (folder / "summary.txt").write_text(_summary_text(summary), encoding="utf-8")
    return folder


def _summary_text(summary: dict) -> str:
    stats = summary["stats"]
    params = summary["params"]
    lines = [
        "Intraday momentum backtest",
        f"Period: {params['start']} to {params['end']}",
        f"Starting cash: {_money(stats['starting_cash'])}",
        f"Ending equity: {_money(stats['ending_equity'])}",
        f"Net profit: {_money(stats['net_profit'])}",
        f"Return: {stats['return_pct'] * 100:.2f}%",
        f"Max drawdown: {stats['max_drawdown_pct'] * 100:.2f}%",
        f"Trades: {stats['trades']}",
        f"Win rate: {stats['win_rate'] * 100:.1f}%",
        f"Average win: {_optional_money(stats['avg_win'])}",
        f"Average loss: {_optional_money(None if stats['avg_loss'] is None else -stats['avg_loss'])}",
        f"Profit factor: {_optional_number(stats['profit_factor'])}",
        f"Sessions: {stats['sessions']}",
        f"Sessions with trades: {stats['sessions_with_trades']}",
        "",
        "Settings",
        f"Top list: {params['top_n']}",
        f"Ranking: {_ranking_text(params.get('ranking', 'gain'))}",
        f"Volume multiple: {params['volume_multiple']}",
        f"Lookback sessions: {params['lookback_days']}",
        f"Trail: {params['trail_percent']}%",
        f"Sell at buy price: {'yes' if params['breakeven'] else 'no'}",
        f"Slippage: {params['slippage_bps']} bps",
        f"Commission per share: {params['commission_per_share']}",
        f"Scan start: {params['scan_start']}",
        f"Entry: {params['entry_time']}",
        f"Flatten: {params['flatten_time']}",
    ]
    return "\n".join(lines) + "\n"


def _ranking_text(ranking: str) -> str:
    if ranking == "mix":
        return "one-third percent gain, one-third relative volume, one-third relative trade count"
    return "percent gain"


def _parse_hhmm(value: str) -> time:
    hour, minute = value.strip().split(":")[:2]
    return time(int(hour), int(minute))


def _minute(value: time) -> int:
    return value.hour * 60 + value.minute


def _hhmm(minute: int) -> str:
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _money(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


def _optional_money(value: float | None) -> str:
    return "n/a" if value is None else _money(value)


def _optional_number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"
