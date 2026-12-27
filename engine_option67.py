"""Backtest options 6 and 7 on the fixed 20-stock list.

At the entry time, buy every name whose price is above the 9:30 open.
The rise is measured through the close of the minute before entry, and the
buy is the entry minute open. Cash is split evenly across the names that
can be bought, using the cash on hand at the entry. Sales are applied
after every buy at that entry is finished. The sale is a 0.50% trail from
the high since the buy, or the filled buy price once that exit is active.
Each name is bought once.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

NY = "America/New_York"
BAR_COLUMNS = ["symbol", "timestamp", "open", "high", "low", "close"]
SYMBOLS = [
    "AAPL",
    "NVDA",
    "MSFT",
    "GOOGL",
    "AMZN",
    "AVGO",
    "META",
    "TSLA",
    "BRK.B",
    "LLY",
    "WMT",
    "MU",
    "AMD",
    "JPM",
    "V",
    "XOM",
    "JNJ",
    "MA",
    "CSCO",
    "ABBV",
]


class BacktestCancelled(Exception):
    """Raised when the user stops a run."""


@dataclass(frozen=True)
class BacktestParams:
    bars_dir: Path
    start: date
    end: date
    starting_cash: float = 100_000.0
    entry_time: time = time(12, 0)
    trail_percent: float = 0.50
    breakeven: bool = True
    slippage_bps: float = 5.0
    commission_per_share: float = 0.0
    scan_start: time = time(9, 30)
    flatten_time: time = time(15, 55)
    output_dir: Path | None = None
    symbols: tuple[str, ...] = field(default_factory=lambda: tuple(SYMBOLS))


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


@dataclass
class _Candidate:
    symbol: str
    gain: float
    entry_open: float
    bars: tuple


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
    if params.flatten_time <= params.scan_start:
        raise ValueError("The flatten time has to be after the scan start.")
    if params.entry_time <= params.scan_start:
        raise ValueError("The entry time has to be after the scan start.")
    if params.flatten_time <= params.entry_time:
        raise ValueError("The flatten time has to be after the entry time.")
    if params.trail_percent <= 0:
        raise ValueError("The trail has to be above zero.")
    if params.starting_cash <= 0:
        raise ValueError("Starting cash has to be above zero.")
    if not params.symbols:
        raise ValueError("The stock list is empty.")


def option_label(entry_time: time) -> str:
    if entry_time == time(12, 0):
        return "6"
    if entry_time == time(15, 0):
        return "7"
    return "6/7"


def run_backtest(params: BacktestParams, log=None, progress=None, cancel=None) -> BacktestResult:
    validate_params(params)
    say = log or (lambda _message: None)
    tick = progress or (lambda _done, _total: None)

    def stopped() -> None:
        if cancel is not None and cancel.is_set():
            raise BacktestCancelled()

    sessions = list_sessions(params.bars_dir)
    trade_days = [day for day in sessions if params.start <= day <= params.end]
    if not trade_days:
        raise ValueError("That date range has no saved sessions.")

    closes = _session_closes(params.bars_dir)
    slip = params.slippage_bps / 10_000
    trail = params.trail_percent / 100
    cash = float(params.starting_cash)
    trades: list[Trade] = []
    points: list[tuple[datetime, float]] = [
        (datetime.combine(trade_days[0], time(9, 30)), cash)
    ]
    label = option_label(params.entry_time)
    say(
        f"Option {label}. Trading {trade_days[0].isoformat()} through {trade_days[-1].isoformat()} "
        f"on {len(params.symbols)} names."
    )
    say(
        "A name is bought at the entry open when its price is above the 9:30 open. "
        "Cash is split evenly across the names that can be bought."
    )
    tick(0, 0)

    for index, session in enumerate(trade_days, start=1):
        stopped()
        day_trades, cash, note = _run_day(
            params,
            session,
            cash,
            closes.get(session, time(16, 0)),
            slip,
            trail,
            say,
        )
        trades.extend(day_trades)
        points.append((datetime.combine(session, time(16, 0)), cash))
        if day_trades:
            day_pnl = sum(trade.pnl for trade in day_trades)
            say(f"{session.isoformat()}  {len(day_trades)} trades  day P&L {_money(day_pnl)}")
        elif note:
            say(note)
        else:
            say(f"{session.isoformat()}  no buys")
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


def _run_day(params, session, cash, session_close, slip, trail, say):
    entry = _minute(params.entry_time)
    scan = _minute(params.scan_start)
    flatten = _flatten_minute(params.flatten_time, session_close)
    close_minute = _minute(session_close)
    if entry >= close_minute or entry >= flatten:
        return [], cash, f"{session.isoformat()}  no buys: the entry time is at or after the close"

    frame = _read_day(params.bars_dir, session, params.symbols)
    books = _books(frame)
    candidates: list[_Candidate] = []
    for symbol in params.symbols:
        book = books.get(symbol, {})
        gain = _morning_gain(book, scan, entry)
        if gain is None or gain <= 0:
            continue
        entry_bar = book.get(entry)
        if entry_bar is None or entry_bar[0] <= 0:
            say(f"{session.isoformat()}  skipped {symbol}: no trade at the entry minute")
            continue
        bars = _bars_from(book, entry)
        if bars is None:
            say(f"{session.isoformat()}  skipped {symbol}: no bars after the entry")
            continue
        outcome = _simulate_exit(bars, entry, flatten, trail, params.breakeven, slip)
        if outcome is None:
            say(f"{session.isoformat()}  skipped {symbol}: no exit bar")
            continue
        candidates.append(_Candidate(symbol, gain, float(entry_bar[0]), bars))

    candidates.sort(key=lambda item: (-item.gain, item.symbol))
    chosen = _affordable(candidates, cash, slip, params.commission_per_share, session, say)
    if not chosen:
        return [], cash, None

    allocation = cash / len(chosen)
    trades: list[Trade] = []
    spent = 0.0
    day_pnl = 0.0
    for candidate in chosen:
        entry_fill = candidate.entry_open * (1 + slip)
        shares = int(allocation // entry_fill) if entry_fill > 0 else 0
        cost = shares * entry_fill + params.commission_per_share * shares
        if shares < 1 or cost > cash - spent + 1e-9:
            say(f"{session.isoformat()}  skipped {candidate.symbol}: price is above its equal slice of the account")
            continue
        outcome = _simulate_exit(candidate.bars, entry, flatten, trail, params.breakeven, slip)
        if outcome is None:
            continue
        exit_fill, exit_minute, reason = outcome
        commission = params.commission_per_share * shares * 2
        pnl = (exit_fill - entry_fill) * shares - commission
        spent += cost
        day_pnl += pnl
        trades.append(
            Trade(
                session=session,
                symbol=candidate.symbol,
                shares=shares,
                entry_minute=entry,
                entry_price=entry_fill,
                exit_minute=exit_minute,
                exit_price=exit_fill,
                reason=reason,
                pnl=pnl,
                return_pct=(exit_fill / entry_fill - 1) * 100,
            )
        )
    return trades, cash + day_pnl, None


def _affordable(candidates, cash, slip, commission_per_share, session, say):
    chosen = list(candidates)
    while chosen:
        allocation = cash / len(chosen)
        kept = []
        dropped = False
        for candidate in chosen:
            fill = candidate.entry_open * (1 + slip)
            shares = int(allocation // fill) if fill > 0 else 0
            cost = shares * fill + commission_per_share * shares
            if shares < 1 or cost > allocation + 1e-9:
                say(
                    f"{session.isoformat()}  skipped {candidate.symbol}: "
                    "price is above its equal slice of the account"
                )
                dropped = True
                continue
            kept.append(candidate)
        if not dropped:
            return kept
        chosen = kept
    return []


def _morning_gain(book: dict[int, tuple[float, float, float, float]], scan: int, entry: int) -> float | None:
    start = book.get(scan)
    previous = book.get(entry - 1)
    if start is None or previous is None or start[0] <= 0:
        return None
    return (previous[3] - start[0]) / start[0]


def _bars_from(book: dict[int, tuple[float, float, float, float]], entry: int):
    minutes = sorted(minute for minute in book if minute >= entry)
    if not minutes:
        return None
    opens = []
    highs = []
    lows = []
    closes = []
    for minute in minutes:
        bar_open, bar_high, bar_low, bar_close = book[minute]
        opens.append(bar_open)
        highs.append(bar_high)
        lows.append(bar_low)
        closes.append(bar_close)
    return minutes, opens, highs, lows, closes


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


def _read_day(bars_dir: Path, day: date, symbols: tuple[str, ...]) -> pd.DataFrame:
    path = bars_dir / f"{day.isoformat()}.parquet"
    frame = pq.read_table(path, columns=BAR_COLUMNS).to_pandas()
    frame = frame[frame["symbol"].astype(str).isin(symbols)].copy()
    stamps = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(NY)
    frame["symbol"] = frame["symbol"].astype(str)
    frame["minute"] = (stamps.dt.hour * 60 + stamps.dt.minute).astype("int16")
    return frame.sort_values(["symbol", "minute"], kind="mergesort")


def _books(frame: pd.DataFrame) -> dict[str, dict[int, tuple[float, float, float, float]]]:
    books: dict[str, dict[int, tuple[float, float, float, float]]] = {}
    for row in frame.itertuples(index=False):
        books.setdefault(str(row.symbol), {})[int(row.minute)] = (
            float(row.open),
            float(row.high),
            float(row.low),
            float(row.close),
        )
    return books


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
    label = option_label(params.entry_time)
    folder = root / (
        f"{stamp}_option{label}_trail{params.trail_percent:.2f}_slip{params.slippage_bps:g}"
    )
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
            "symbols": list(params.symbols),
            "entry_time": params.entry_time.strftime("%H:%M"),
            "option": label,
            "trail_percent": params.trail_percent,
            "breakeven": params.breakeven,
            "slippage_bps": params.slippage_bps,
            "commission_per_share": params.commission_per_share,
            "scan_start": params.scan_start.strftime("%H:%M"),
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
        f"Option {params['option']} backtest",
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
        f"Stocks: {', '.join(params['symbols'])}",
        "List: fixed 20 largest companies as of 2026-12-18, Alphabet as GOOGL",
        f"Buy: names above the 9:30 open, at the {params['entry_time']} open",
        "Rise window: 9:30 open through the close of the minute before entry",
        "Allocation: cash split evenly across the names that can be bought",
        f"Trail: {params['trail_percent']}% from the high since the buy",
        f"Sell at buy price: {'yes' if params['breakeven'] else 'no'}",
        f"Slippage: {params['slippage_bps']} bps",
        f"Commission per share: {params['commission_per_share']}",
        f"Scan start: {params['scan_start']}",
        f"Entry: {params['entry_time']}",
        f"Flatten: {params['flatten_time']}",
        "Rebuy: no",
        "Volume filter: off",
    ]
    return "\n".join(lines) + "\n"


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
