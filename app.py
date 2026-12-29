"""Website API for the option 1-8 backtests.

Options 1-4 use the copied S&P 500 engine. Option 5 uses the copied
20-stock rebound engine. Options 6 and 7 use the copied 20-stock
entry engine. Option 8 uses the copied short-term momentum engine.
This server accepts settings, runs one backtest at a time, and
returns progress, the equity curve, and the trades.
"""

from __future__ import annotations

import os
import threading
import uuid
from datetime import date, datetime, time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import engine_option1_4 as sp500
import engine_option5 as option5
import engine_option6_7 as option67
import engine_option8 as option8

ROOT = Path(__file__).resolve().parent
DEFAULT_BARS = Path(os.environ.get("BARS_DIR", ROOT / "data" / "bars"))
REPORTS = Path(os.environ.get("REPORTS_DIR", ROOT / "data" / "reports"))
PAGE_SIZE = 100
READY_OPTIONS = {1, 2, 3, 4, 5, 6, 7, 8}
TOP20_ENTRY = {6: "12:00", 7: "15:00"}
SP500_OPTIONS = {
    1: {"ranking": "mix", "entry_time": "12:00"},
    2: {"ranking": "mix", "entry_time": "15:00"},
    3: {"ranking": "gain", "entry_time": "12:00"},
    4: {"ranking": "gain", "entry_time": "15:00"},
}

app = FastAPI(title="Momentum Desk backtest")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_methods=["*"],
    allow_headers=["*"],
)

_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_active_id: str | None = None


class RunRequest(BaseModel):
    option: int = 5
    start: date
    end: date
    starting_cash: float = Field(default=100_000.0, gt=0)
    rise_percent: float = Field(default=0.50, gt=0)
    minute_1_percent: float = Field(default=0.15, gt=0)
    minute_3_percent: float = Field(default=0.30, gt=0)
    minute_5_percent: float = Field(default=0.50, gt=0)
    trail_percent: float = Field(default=0.25, gt=0)
    allocation_percent: float = Field(default=10.0, gt=0, le=100)
    top_n: int = Field(default=10, ge=1, le=50)
    volume_multiple: float = Field(default=2.0, gt=0)
    lookback_days: int = Field(default=20, ge=1, le=120)
    ranking: str = "mix"
    entry_time: str = "12:00"
    breakeven: bool = True
    slippage_bps: float = Field(default=1.0, ge=0)
    commission_per_share: float = Field(default=0.0, ge=0)
    scan_start: str = "09:30"
    flatten_time: str = "15:55"


def _parse_hhmm(value: str) -> time:
    hour, minute = value.strip().split(":")[:2]
    return time(int(hour), int(minute))


def _job_view(job: dict) -> dict:
    return {
        "id": job["id"],
        "option": job["option"],
        "status": job["status"],
        "progress_done": job["progress_done"],
        "progress_total": job["progress_total"],
        "log": job["log"][-400:],
        "error": job["error"],
        "stats": job["stats"],
        "equity": job["equity"],
        "report_dir": job["report_dir"],
        "trade_count": job["trade_count"],
        "params": job["params"],
        "outcomes": _outcomes(job["trades"]) if job["status"] == "finished" else None,
    }


def _require_calendar() -> None:
    if not (DEFAULT_BARS.parent / "calendar.csv").is_file() and not (DEFAULT_BARS / "calendar.csv").is_file():
        raise HTTPException(status_code=500, detail="The session calendar was not found.")


def _require_sp500_files() -> None:
    membership = DEFAULT_BARS.parent / "membership.csv"
    if not membership.is_file():
        raise HTTPException(status_code=500, detail="The S&P 500 membership file was not found.")
    _require_calendar()


def _build_params(request: RunRequest):
    try:
        scan_start = _parse_hhmm(request.scan_start)
        flatten_time = _parse_hhmm(request.flatten_time)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Scan start and flatten must be HH:MM.") from exc

    if request.option == 8:
        _require_sp500_files()
        return option8, option8.BacktestParams(
            bars_dir=DEFAULT_BARS,
            output_dir=REPORTS,
            start=request.start,
            end=request.end,
            starting_cash=request.starting_cash,
            minute_1_percent=request.minute_1_percent,
            minute_3_percent=request.minute_3_percent,
            minute_5_percent=request.minute_5_percent,
            trail_percent=request.trail_percent,
            allocation_percent=request.allocation_percent,
            breakeven=request.breakeven,
            slippage_bps=request.slippage_bps,
            commission_per_share=request.commission_per_share,
            scan_start=scan_start,
            flatten_time=flatten_time,
        )

    if request.option == 5:
        return option5, option5.BacktestParams(
            bars_dir=DEFAULT_BARS,
            output_dir=REPORTS,
            start=request.start,
            end=request.end,
            starting_cash=request.starting_cash,
            rise_percent=request.rise_percent,
            trail_percent=request.trail_percent,
            allocation_percent=request.allocation_percent,
            breakeven=request.breakeven,
            slippage_bps=request.slippage_bps,
            commission_per_share=request.commission_per_share,
            scan_start=scan_start,
            flatten_time=flatten_time,
        )

    if request.option in TOP20_ENTRY:
        try:
            entry_time = _parse_hhmm(TOP20_ENTRY[request.option])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Entry time must be HH:MM.") from exc
        _require_calendar()
        return option67, option67.BacktestParams(
            bars_dir=DEFAULT_BARS,
            output_dir=REPORTS,
            start=request.start,
            end=request.end,
            starting_cash=request.starting_cash,
            entry_time=entry_time,
            trail_percent=request.trail_percent,
            breakeven=request.breakeven,
            slippage_bps=request.slippage_bps,
            commission_per_share=request.commission_per_share,
            scan_start=scan_start,
            flatten_time=flatten_time,
        )

    preset = SP500_OPTIONS[request.option]
    try:
        entry_time = _parse_hhmm(preset["entry_time"])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Entry time must be HH:MM.") from exc
    _require_sp500_files()
    return sp500, sp500.BacktestParams(
        bars_dir=DEFAULT_BARS,
        output_dir=REPORTS,
        start=request.start,
        end=request.end,
        starting_cash=request.starting_cash,
        top_n=request.top_n,
        volume_multiple=request.volume_multiple,
        lookback_days=request.lookback_days,
        trail_percent=request.trail_percent,
        breakeven=request.breakeven,
        slippage_bps=request.slippage_bps,
        commission_per_share=request.commission_per_share,
        scan_start=scan_start,
        entry_time=entry_time,
        flatten_time=flatten_time,
        ranking=preset["ranking"],
    )


@app.get("/api/meta")
def meta() -> dict:
    sessions = option5.list_sessions(DEFAULT_BARS)
    if not sessions:
        raise HTTPException(status_code=500, detail="No session files were found.")
    start = next((day for day in sessions if day >= date(2024, 1, 2)), sessions[0])
    return {
        "options": sorted(READY_OPTIONS),
        "symbols": list(option5.SYMBOLS),
        "bars_dir": str(DEFAULT_BARS),
        "first_session": sessions[0].isoformat(),
        "last_session": sessions[-1].isoformat(),
        "default_start": start.isoformat(),
        "default_end": sessions[-1].isoformat(),
        "sessions": len(sessions),
    }


@app.post("/api/backtests")
def start_backtest(request: RunRequest) -> dict:
    global _active_id
    if request.option not in READY_OPTIONS:
        raise HTTPException(status_code=400, detail="That option cannot run yet.")
    if request.end < request.start:
        raise HTTPException(status_code=400, detail="The end date has to be on or after the start date.")

    engine, params = _build_params(request)
    try:
        engine.validate_params(params)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with _lock:
        if _active_id and _jobs[_active_id]["status"] in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="A backtest is already running.")
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "option": request.option,
            "status": "queued",
            "progress_done": 0,
            "progress_total": 0,
            "log": [],
            "error": None,
            "stats": None,
            "equity": None,
            "trades": [],
            "report_dir": None,
            "trade_count": 0,
            "params": request.model_dump(mode="json"),
            "cancel": threading.Event(),
        }
        _jobs[job_id] = job
        _active_id = job_id

    thread = threading.Thread(target=_run_job, args=(job_id, engine, params), daemon=True)
    thread.start()
    return _job_view(job)


@app.get("/api/backtests/{job_id}")
def get_backtest(job_id: str) -> dict:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="That backtest was not found.")
    return _job_view(job)


@app.post("/api/backtests/{job_id}/cancel")
def cancel_backtest(job_id: str) -> dict:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="That backtest was not found.")
    job["cancel"].set()
    job["log"].append(_stamp("Stopping after the current session."))
    return _job_view(job)


@app.get("/api/backtests/{job_id}/trades")
def get_trades(
    job_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=PAGE_SIZE, ge=1, le=500),
    symbol: str = "",
    outcome: str = "",
    reason: str = "",
    sort: str = "date",
    desc: bool = True,
) -> dict:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="That backtest was not found.")
    rows = list(job["trades"])
    if symbol:
        needle = symbol.strip().upper()
        rows = [row for row in rows if needle in row["symbol"]]
    if outcome == "win":
        rows = [row for row in rows if row["pnl"] > 0]
    elif outcome == "loss":
        rows = [row for row in rows if row["pnl"] < 0]
    elif outcome == "flat":
        rows = [row for row in rows if row["pnl"] == 0]
    if reason in {"trail", "breakeven", "flatten"}:
        rows = [row for row in rows if row["reason"] == reason]
    sort_key = {
        "date": lambda row: (row["date"], row["exit_time"], row["symbol"]),
        "symbol": lambda row: row["symbol"],
        "shares": lambda row: row["shares"],
        "pnl": lambda row: row["pnl"],
    }.get(sort, lambda row: (row["date"], row["exit_time"], row["symbol"]))
    rows.sort(key=sort_key, reverse=desc)
    page = rows[offset : offset + limit]
    return {"total": len(rows), "offset": offset, "limit": limit, "trades": page}


@app.get("/api/backtests/{job_id}/trades.csv")
def download_trades(job_id: str):
    job = _jobs.get(job_id)
    if job is None or not job["report_dir"]:
        raise HTTPException(status_code=404, detail="That report was not found.")
    path = Path(job["report_dir"]) / "trades.csv"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="The trade file was not found.")
    return FileResponse(path, filename="trades.csv", media_type="text/csv")


DIST = ROOT / "frontend" / "dist"
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")


def _run_job(job_id: str, engine, params) -> None:
    global _active_id
    job = _jobs[job_id]
    job["status"] = "running"

    def log(message: str) -> None:
        job["log"].append(_stamp(message))

    def progress(done: int, total: int) -> None:
        job["progress_done"] = done
        job["progress_total"] = total

    try:
        result = engine.run_backtest(params, log=log, progress=progress, cancel=job["cancel"])
    except (option5.BacktestCancelled, option67.BacktestCancelled, sp500.BacktestCancelled, option8.BacktestCancelled):
        job["status"] = "stopped"
        job["log"].append(_stamp("Stopped. No report was saved for the partial run."))
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        job["log"].append(_stamp(str(exc)))
    else:
        job["stats"] = result.stats
        job["equity"] = [
            {"time": stamp.isoformat(sep=" "), "equity": round(value, 2)}
            for stamp, value in result.equity_points
        ]
        job["trades"] = [
            {
                "date": trade.session.isoformat(),
                "symbol": trade.symbol,
                "shares": trade.shares,
                "entry_time": f"{trade.entry_minute // 60:02d}:{trade.entry_minute % 60:02d}",
                "entry_price": round(trade.entry_price, 4),
                "exit_time": f"{trade.exit_minute // 60:02d}:{trade.exit_minute % 60:02d}",
                "exit_price": round(trade.exit_price, 4),
                "reason": trade.reason,
                "pnl": round(trade.pnl, 2),
                "return_pct": round(trade.return_pct, 4),
            }
            for trade in result.trades
        ]
        job["trade_count"] = len(job["trades"])
        job["report_dir"] = str(result.report_dir)
        job["status"] = "finished"
    finally:
        with _lock:
            if _active_id == job_id:
                _active_id = None


def _outcomes(trades: list[dict]) -> dict:
    counts = {"win": 0, "flat": 0, "loss": 0, "trail": 0, "breakeven": 0, "flatten": 0}
    for row in trades:
        if row["pnl"] > 0:
            counts["win"] += 1
        elif row["pnl"] < 0:
            counts["loss"] += 1
        else:
            counts["flat"] += 1
        if row["reason"] in counts:
            counts[row["reason"]] += 1
    return counts


def _stamp(message: str) -> str:
    return f"{datetime.now().strftime('%H:%M:%S')}  {message}"
