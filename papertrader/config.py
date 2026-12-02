"""Configuration, paths and time helpers."""
from __future__ import annotations

import copy
import json
import os
import tomllib
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"

MARKET_OPEN = time(9, 15)
MARKET_CLOSE = time(15, 30)


def now_ist() -> datetime:
    fake = os.environ.get("PAPERTRADER_NOW")  # for tests / replays: "2026-12-02T10:30"
    if fake:
        return datetime.fromisoformat(fake).replace(tzinfo=IST)
    return datetime.now(IST)


def parse_hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def load_settings(path: str | Path | None = None) -> dict:
    with open(path or CONFIG_DIR / "settings.toml", "rb") as f:
        return tomllib.load(f)


class Paths:
    """All runtime files live under PAPERTRADER_HOME (default ./runtime)."""

    def __init__(self, home: str | Path | None = None):
        self.home = Path(home or os.environ.get("PAPERTRADER_HOME") or ROOT / "runtime").resolve()
        self.state = self.home / "state"
        self.journal = self.home / "journal"
        self.reports = self.home / "reports"
        self.research = self.home / "research"
        self.cache = self.home / "cache"
        for p in (self.state, self.journal, self.reports / "daily", self.research, self.cache):
            p.mkdir(parents=True, exist_ok=True)
        gi = self.home / ".gitignore"
        if not gi.exists():
            gi.write_text("cache/\n*.tmp\n")

    # state files
    @property
    def portfolio(self) -> Path:
        return self.state / "portfolio.json"

    @property
    def params(self) -> Path:
        return self.state / "params.json"

    @property
    def universe(self) -> Path:
        return self.state / "universe.json"

    @property
    def plan(self) -> Path:
        return self.state / "plan.json"

    @property
    def agent(self) -> Path:
        return self.state / "agent.json"

    @property
    def overrides(self) -> Path:
        """Optional human/LLM research overrides (avoid list, sector tilts, notes)."""
        return self.state / "overrides.json"


def read_json(path: Path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return copy.deepcopy(default)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=str)
    os.replace(tmp, path)
