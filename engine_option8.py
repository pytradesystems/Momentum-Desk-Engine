"""Backtest option 8 on the point-in-time S&P 500.

A stock qualifies when its latest close is up by at least 0.15% over one
minute, 0.30% over three minutes, or 0.50% over five minutes. The buy is
the next minute open. Each buy uses 10% of the cash still free. The sale
is a 0.50% trail from the high since the buy, or the filled buy price once
that exit is active. After a sale, momentum measurement starts again on
the following minute.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

NY = "America/New_York"
BAR_COLUMNS = ["symbol", "timestamp", "open", "high", "low", "close"]
WINDOWS = ((1, 0.15), (3, 0.30), (5, 0.50))


class BacktestCancelled(Exception):
    """Raised when the user stops a run."""


@dataclass(frozen=True)
class BacktestParams:
    bars_dir: Path
    start: date
    end: date
    starting_cash: float = 100_000.0
    minute_1_percent: float = 0.15
    minute_3_percent: float = 0.30
    minute_5_percent: float = 0.50
    trail_percent: float = 0.50
    allocation_percent: float = 10.0
    breakeven: bool = True
    slippage_bps: float = 5.0
    commission_per_share: float = 0.0
    scan_start: time = time(9, 30)
    flatten_time: time = time(15, 55)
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


@dataclass
class _Position:
    shares: int
    entry_minute: int
    entry_open: float
    entry_fill: float
    high_water: float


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
    if params.minute_1_percent <= 0 or params.minute_3_percent <= 0 or params.minute_5_percent <= 0:
        raise ValueError("Each momentum threshold has to be above zero.")
    if params.trail_percent <= 0:
        raise ValueError("The trail has to be above zero.")
    if not 0 < params.allocation_percent <= 100:
        raise ValueError("The allocation has to be between 0 and 100 percent.")
    if params.starting_cash <= 0:
        raise ValueError("Starting cash has to be above zero.")
    if params.start > params.end:
        raise ValueError("The start date is after the end date.")
    membership = params.bars_dir.parent / "membership.csv"
    if not membership.is_file():
        raise ValueError("The S&P 500 membership file was not found.")
    sessions = list_sessions(params.bars_dir)
    if not sessions:
        raise ValueError(f"No session files in {params.bars_dir}")
    trade_days = [day for day in sessions if params.start <= day <= params.end]
    if not trade_days:
        raise ValueError("That date range has no saved sessions.")


def run_backtest(params: BacktestParams, log=None, progress=None, cancel=None) -> BacktestResult:
    validate_params(params)
    say = log or (lambda _message: None)
    tick = progress or (lambda _done, _total: None)

    def stopped() -> None:
        if cancel is not None and cancel.is_set():
            raise BacktestCancelled()

    sessions = list_sessions(params.bars_dir)
    trade_days = [day for day in sessions if params.start <= day <= params.end]
    closes = _session_closes(params.bars_dir)
    members = _membership(params.bars_dir)
    slip = params.slippage_bps / 10_000
    trail = params.trail_percent / 100
    allocation = params.allocation_percent / 100
    thresholds = (
        (1, params.minute_1_percent / 100),
        (3, params.minute_3_percent / 100),
        (5, params.minute_5_percent / 100),
    )
    cash = float(params.starting_cash)
    trades: list[Trade] = []
    points: list[tuple[datetime, float]] = [
        (datetime.combine(trade_days[0], time(9, 30)), cash)
    ]
    say(
        f"Trading {trade_days[0].isoformat()} through {trade_days[-1].isoformat()} "
        "on the S&P 500 members that morning."
    )
    say(
        "A buy waits for a 1, 3, or 5 minute close-to-close rise, then fills at the next minute open. "
        "Each buy uses a share of the cash still free."
    )
    tick(0, 0)

    for index, session in enumerate(trade_days, start=1):
        stopped()
        allowed = members.get(session.isoformat())
        if not allowed:
            say(f"{session.isoformat()}  no membership row")
            points.append((datetime.combine(session, time(16, 0)), cash))
            tick(index, len(trade_days))
            continue
        day_trades, cash = _run_day(
            params,
            session,
            cash,
            allowed,
            closes.get(session, time(16, 0)),
            slip,
            trail,
            allocation,
            thresholds,
        )
        trades.extend(day_trades)
        points.append((datetime.combine(session, time(16, 0)), cash))
        if day_trades:
            day_pnl = sum(trade.pnl for trade in day_trades)
            say(f"{session.isoformat()}  {len(day_trades)} trades  day P&L {_money(day_pnl)}")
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


def _run_day(params, session, cash, allowed, session_close, slip, trail, allocation, thresholds):
    frame = _read_day(params.bars_dir, session, allowed)
    books = _books(frame)
    symbols = sorted(symbol for symbol in allowed if symbol in books)
    scan = _minute(params.scan_start)
    flatten = _flatten_minute(params.flatten_time, session_close)
    last_minute = max((max(book) for book in books.values() if book), default=scan)
    ready = {symbol: scan for symbol in symbols}
    positions: dict[str, _Position] = {}
    pending: list[tuple[float, str]] = []
    trades: list[Trade] = []

    for minute in range(scan, last_minute + 1):
        if minute >= flatten:
            for symbol in list(positions):
                exit_bar = _bar_at_or_after(books.get(symbol, {}), minute)
                if exit_bar is None:
                    exit_bar = _last_bar(books.get(symbol, {}))
                    if exit_bar is None:
                        continue
                    exit_minute, _open, _high, _low, close = exit_bar
                    cash, trade = _close_position(
                        session, symbol, positions.pop(symbol), exit_minute, close * (1 - slip), "flatten", cash, params
                    )
                else:
                    exit_minute, bar_open, _high, _low, _close = exit_bar
                    cash, trade = _close_position(
                        session,
                        symbol,
                        positions.pop(symbol),
                        exit_minute,
                        bar_open * (1 - slip),
                        "flatten",
                        cash,
                        params,
                    )
                trades.append(trade)
            pending.clear()
            break

        for _score, symbol in pending:
            if symbol in positions:
                continue
            bar = books.get(symbol, {}).get(minute)
            if bar is None or bar[0] <= 0:
                continue
            bar_open = bar[0]
            fill = bar_open * (1 + slip)
            budget = cash * allocation
            shares = int(budget // fill) if fill > 0 else 0
            if shares < 1:
                continue
            cost = shares * fill + params.commission_per_share * shares
            if cost > cash + 1e-9:
                continue
            cash -= cost
            positions[symbol] = _Position(shares, minute, bar_open, fill, bar_open)
        pending = []

        for symbol in list(positions):
            position = positions[symbol]
            bar = books.get(symbol, {}).get(minute)
            if bar is None:
                continue
            bar_open, bar_high, bar_low = bar[0], bar[1], bar[2]
            sold = _maybe_exit(position, minute, bar_open, bar_high, bar_low, trail, params.breakeven, slip)
            if sold is None:
                continue
            exit_fill, reason = sold
            cash, trade = _close_position(
                session, symbol, positions.pop(symbol), minute, exit_fill, reason, cash, params
            )
            trades.append(trade)
            ready[symbol] = minute + 1

        if minute + 1 >= flatten:
            continue

        signals: list[tuple[float, str]] = []
        for symbol in symbols:
            if symbol in positions:
                continue
            if minute < ready[symbol]:
                continue
            score = _momentum_score(books[symbol], minute, ready[symbol], thresholds)
            if score is not None:
                signals.append((score, symbol))
        signals.sort(key=lambda item: (-item[0], item[1]))
        pending = signals

    for symbol in list(positions):
        exit_bar = _last_bar(books.get(symbol, {}))
        if exit_bar is None:
            continue
        exit_minute, _open, _high, _low, close = exit_bar
        cash, trade = _close_position(
            session, symbol, positions.pop(symbol), exit_minute, close * (1 - slip), "flatten", cash, params
        )
        trades.append(trade)

    return trades, cash


def _momentum_score(book, minute: int, ready_minute: int, thresholds) -> float | None:
    current = book.get(minute)
    if current is None or current[3] <= 0:
        return None
    score = None
    for lookback, threshold in thresholds:
        earlier_minute = minute - lookback
        if earlier_minute < ready_minute:
            continue
        earlier = book.get(earlier_minute)
        if earlier is None or earlier[3] <= 0:
            continue
        gain = current[3] / earlier[3] - 1
        if gain + 1e-12 >= threshold:
            ratio = gain / threshold
            score = ratio if score is None else max(score, ratio)
    return score


def _maybe_exit(position, minute, bar_open, bar_high, bar_low, trail, breakeven, slip):
    if minute == position.entry_minute:
        stop = position.high_water * (1 - trail)
        if bar_low <= stop:
            raw = bar_open if bar_open <= stop else stop
            return raw * (1 - slip), "trail"
        position.high_water = max(position.high_water, bar_high)
        return None
    stop, reason = _stop(position.high_water, trail, breakeven, position.entry_fill)
    if bar_open <= stop:
        return bar_open * (1 - slip), reason
    if bar_low <= stop:
        return stop * (1 - slip), reason
    position.high_water = max(position.high_water, bar_high)
    return None


def _stop(high_water: float, trail: float, breakeven: bool, buy_price: float) -> tuple[float, str]:
    trail_stop = high_water * (1 - trail)
    if breakeven and trail_stop < buy_price:
        return buy_price, "breakeven"
    return trail_stop, "trail"


def _close_position(session, symbol, position, exit_minute, exit_fill, reason, cash, params):
    commission = params.commission_per_share * position.shares * 2
    proceeds = position.shares * exit_fill - params.commission_per_share * position.shares
    cash += proceeds
    pnl = (exit_fill - position.entry_fill) * position.shares - commission
    trade = Trade(
        session=session,
        symbol=symbol,
        shares=position.shares,
        entry_minute=position.entry_minute,
        entry_price=position.entry_fill,
        exit_minute=exit_minute,
        exit_price=exit_fill,
        reason=reason,
        pnl=pnl,
        return_pct=(exit_fill / position.entry_fill - 1) * 100,
    )
    return cash, trade


def _read_day(bars_dir: Path, day: date, symbols: set[str]) -> pd.DataFrame:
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


def _bar_at_or_after(book: dict[int, tuple[float, float, float, float]], minute: int):
    later = [item for item in book if item >= minute]
    if not later:
        return None
    chosen = min(later)
    open_, high, low, close = book[chosen]
    return chosen, open_, high, low, close


def _last_bar(book: dict[int, tuple[float, float, float, float]]):
    if not book:
        return None
    chosen = max(book)
    open_, high, low, close = book[chosen]
    return chosen, open_, high, low, close


def _membership(bars_dir: Path) -> dict[str, set[str]]:
    path = bars_dir.parent / "membership.csv"
    frame = pd.read_csv(path, dtype=str)
    grouped: dict[str, set[str]] = {}
    for session, symbols in frame.groupby("date")["symbol"]:
        grouped[str(session)] = set(symbols.tolist())
    return grouped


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
    folder = root / f"{stamp}_option8_trail{params.trail_percent:.2f}_slip{params.slippage_bps:g}"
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
            "minute_1_percent": params.minute_1_percent,
            "minute_3_percent": params.minute_3_percent,
            "minute_5_percent": params.minute_5_percent,
            "trail_percent": params.trail_percent,
            "allocation_percent": params.allocation_percent,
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
        "Option 8 backtest",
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
        "Universe: point-in-time S&P 500 members that morning",
        f"1-minute increase: {params['minute_1_percent']}%",
        f"3-minute increase: {params['minute_3_percent']}%",
        f"5-minute increase: {params['minute_5_percent']}%",
        "Buy: next minute open after the rise",
        "Rank: largest increase divided by its own threshold",
        f"Allocation: {params['allocation_percent']}% of cash still free",
        f"Trail: {params['trail_percent']}% from the high since the buy",
        f"Sell at buy price: {'yes' if params['breakeven'] else 'no'}",
        f"Slippage: {params['slippage_bps']} bps",
        f"Commission per share: {params['commission_per_share']}",
        f"Scan start: {params['scan_start']}",
        f"Flatten: {params['flatten_time']}",
        "Rebuy: momentum measurement restarts after a sale",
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
