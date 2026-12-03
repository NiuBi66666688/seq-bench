"""FastAPI app for the leaderboard.

    python -m bench.web            # http://127.0.0.1:8000
    python -m bench.web --port 8010 --db bench.db

Two JSON endpoints back a plain-JavaScript table:

    GET /api/leaderboard    -> every stored run, best AUROC first
    GET /api/summaries      -> per (model, dataset) mean +/- 95% interval
    GET /api/runs/{id}      -> folds, length buckets and the OOF confusion matrix
"""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .data import RAW_SPLICE, dataset_info
from .store import Store

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
DEFAULT_DB = ROOT / "bench.db"


def create_app(db_path: str | Path | None = None) -> FastAPI:
    db = Path(db_path) if db_path else DEFAULT_DB
    app = FastAPI(title="seq-bench leaderboard", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (WEB_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/leaderboard")
    def leaderboard() -> dict:
        store = Store(db).init()
        rows = store.leaderboard()
        return {
            "runs": rows,
            "count": len(rows),
            "db": str(db),
            "datasets": dataset_info(),
        }

    @app.get("/api/summaries")
    def summaries() -> dict:
        store = Store(db).init()
        rows = store.summaries()
        return {"summaries": rows, "count": len(rows), "db": str(db)}

    @app.get("/api/runs/{run_id}")
    def run_detail(run_id: int) -> dict:
        store = Store(db).init()
        detail = store.run_detail(run_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"run {run_id} not found")
        detail["dataset_info"] = dataset_info().get(detail["dataset"], {})
        return detail

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, "db": str(db), "raw_splice_present": RAW_SPLICE.exists()}

    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
    return app


app = create_app()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.web")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", default=str(DEFAULT_DB))
    args = parser.parse_args(argv)
    uvicorn.run(create_app(args.db), host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
