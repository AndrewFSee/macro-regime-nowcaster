"""Every series as it was originally released, for real-time backtests.

Publication lags say *when* a number appeared; this supplies *what* it said.
FRED's archive (ALFRED) returns every release of a series in one request, so
the releases are downloaded once and sliced locally by date.

Three kinds of series need different treatment:

* **Revised series** come from ALFRED, which began archiving them at very
  different times. Before its first archived release a series raises
  :class:`NotPublishedError` and is left out of that month's panel.
* **CFNAI** is archived only from May 2011, but the Chicago Fed publishes its
  own record of every release since January 2001. That covers the gap.
* **Market prices and rates** are not revised, so today's values stand in.

``values="revised"`` is the control: for the same date it returns the same
observation dates with today's numbers, so two panels built with the two
settings differ by revisions alone. The exception is history FRED has since
withdrawn, which has no figure today: WRESBAL before December 2002.
"""

from __future__ import annotations

import io
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from loguru import logger

# Quoted or averaged from market quotes, and not revised after publication.
# DTWEXBGS, NFCI and STLFSI2 are financial but re-estimated, so not here.
NEVER_REVISED = frozenset({
    "GS10", "TB3MS", "BAA", "AAA", "DFF", "DGS2", "DGS10", "T10Y2Y",
    "T10Y3M", "BAA10Y", "AAA10Y", "TEDRATE", "BAMLH0A0HYM2", "VIXCLS",
    "SP500", "DCOILWTICO", "DCOILBRENTEU", "T5YIE", "T10YIE",
    "MORTGAGE30US",
})

# CFNAI's first release in the Chicago Fed's record, so no month before this
# can be tested on original data.
FIRST_CFNAI_RELEASE = "2001-03-05"

_ALFRED_URL = "https://api.stlouisfed.org/fred/series/observations"
_CHICAGO_PAGE = (
    "https://www.chicagofed.org/research/data/cfnai/historical-data-live"
)
_PAGE_ROWS = 100_000
_COLUMNS = ["date", "value", "released", "superseded"]


class NotPublishedError(LookupError):
    """No archived release of the series existed on the requested date."""


class VintageClient:
    """Drop-in for ``FREDClient`` that serves archived releases.

    Parameters
    ----------
    release_dir : str | Path
        Where :func:`download_releases` wrote its files.
    market_client : object
        Client supplying the series in ``NEVER_REVISED``.
    values : {"original", "revised"}
        Figures as first known, or today's figures for the same dates.
    """

    def __init__(
        self, release_dir: str | Path, market_client: Any,
        values: str = "original",
    ) -> None:
        if values not in ("original", "revised"):
            raise ValueError(f"values must be original or revised, got {values!r}")
        self.release_dir = Path(release_dir)
        self.market_client = market_client
        self.values = values
        self._releases: dict[str, pd.DataFrame] = {}

    def get_series(
        self,
        series_id: str,
        start_date: str | None = None,
        end_date: str | None = None,
        *,
        as_of: str | pd.Timestamp | None = None,
    ) -> pd.Series:
        if as_of is None:
            # Defaulting to today would hand a backtest the revised figures
            # without a word, which is what this class exists to prevent.
            raise ValueError(f"{series_id}: VintageClient needs an as_of date")
        as_of = pd.Timestamp(as_of)

        if series_id in NEVER_REVISED:
            end = min(as_of, pd.Timestamp(end_date or as_of)).strftime("%Y-%m-%d")
            return self.market_client.get_series(
                series_id, start_date=start_date, end_date=end
            )

        table = self._load(series_id)
        day = int(as_of.strftime("%Y%m%d"))
        known = table[(table["released"] <= day) & (table["superseded"] >= day)]
        if known.empty:
            raise NotPublishedError(
                f"no archived release of {series_id} by {as_of.date()}"
            )
        series = known.set_index("date")["value"]
        if self.values == "revised":
            newest = table[table["superseded"] == table["superseded"].max()]
            series = newest.set_index("date")["value"].reindex(series.index)
        series = series.dropna().sort_index()
        series.index = pd.to_datetime(series.index.astype(str), format="%Y%m%d")
        series.name = series_id
        if start_date:
            series = series.loc[start_date:]
        if end_date:
            series = series.loc[:end_date]
        return series

    def _load(self, series_id: str) -> pd.DataFrame:
        if series_id not in self._releases:
            path = self.release_dir / f"{series_id}.csv"
            if not path.exists():
                raise NotPublishedError(f"no archived releases of {series_id}")
            table = pd.read_csv(path)
            # Dates as YYYYMMDD integers: compact, as NFCI alone has nearly a
            # million rows, and able to hold ALFRED's open-ended 9999-12-31.
            for col in ("date", "released", "superseded"):
                table[col] = table[col].str.replace("-", "").astype("int32")
            self._releases[series_id] = table
        return self._releases[series_id]


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------


def download_releases(
    series_id: str, api_key: str, since: str = "2000-12-01",
    request_delay: float = 0.55,
) -> pd.DataFrame | None:
    """Every release of *series_id* from *since*, or None if not archived."""
    rows: list[dict] = []
    while True:
        time.sleep(request_delay)  # FRED allows 120 requests a minute
        reply = requests.get(_ALFRED_URL, timeout=60, params={
            "series_id": series_id, "api_key": api_key, "file_type": "json",
            "realtime_start": since, "realtime_end": "9999-12-31",
            "limit": _PAGE_ROWS, "offset": len(rows),
        })
        body = reply.json()
        if reply.status_code != 200:
            message = body.get("error_message", "")
            if "does not exist in ALFRED" in message:
                return None
            # Not raise_for_status(): its message contains the key.
            raise RuntimeError(
                f"FRED returned {reply.status_code} for {series_id}: {message}"
            )
        rows += body["observations"]
        if len(rows) >= body["count"] or not body["observations"]:
            break
    table = pd.DataFrame(rows).rename(columns={
        "realtime_start": "released", "realtime_end": "superseded",
    })
    table["value"] = pd.to_numeric(table["value"], errors="coerce")
    return table[_COLUMNS]


def download_chicago_cfnai() -> pd.DataFrame:
    """CFNAI releases from 2001 to 2011, from the Chicago Fed."""
    headers = {"User-Agent": "Mozilla/5.0"}
    page = requests.get(_CHICAGO_PAGE, headers=headers, timeout=30)
    page.raise_for_status()
    link = re.search(r'/-/media/[^"]*cfnai-realtime-1-xlsx[^"]*', page.text)
    if link is None:
        raise RuntimeError(f"no CFNAI real-time file linked from {_CHICAGO_PAGE}")
    url = "https://www.chicagofed.org" + link.group(0).replace("&amp;", "&")
    book = requests.get(url, headers=headers, timeout=60)
    book.raise_for_status()
    sheets = pd.read_excel(io.BytesIO(book.content), sheet_name=None, header=None)
    return parse_chicago_cfnai(sheets["cfnai_realtime"], sheets["release_dates"])


def parse_chicago_cfnai(
    values: pd.DataFrame, release_dates: pd.DataFrame,
) -> pd.DataFrame:
    """Turn the Chicago Fed's one-column-per-release sheet into releases.

    A column such as ``CF12001`` holds the whole index as released for
    January 2001. ``CF312001`` is the three-month average for the same month,
    which the model computes itself.
    """
    start = release_dates.index[release_dates[0] == "release_date"][-1]
    dates = release_dates.loc[start + 1:, [0, 1]].dropna()
    released = {
        (pd.Timestamp(m).year, pd.Timestamp(m).month):
            pd.Timestamp(r).strftime("%Y-%m-%d")
        for r, m in dates.itertuples(index=False)
    }
    month = pd.to_datetime(values.iloc[1:, 0])
    parts = []
    for col, name in values.iloc[0].items():
        found = re.fullmatch(r"CF(1[0-2]|[1-9])((?:19|20)\d\d)", str(name))
        if not found:
            continue
        when = released.get((int(found[2]), int(found[1])))
        if when is None:
            continue
        parts.append(pd.DataFrame({
            "date": month.dt.strftime("%Y-%m-01"),
            "value": pd.to_numeric(values[col].iloc[1:], errors="coerce"),
            "released": when,
        }).dropna())
    if not parts:
        raise ValueError("no CFNAI releases found in the Chicago Fed file")
    parts.sort(key=lambda p: p["released"].iloc[0])
    for this, following in zip(parts, parts[1:], strict=False):
        last_day = pd.Timestamp(following["released"].iloc[0]) - pd.Timedelta(days=1)
        this["superseded"] = last_day.strftime("%Y-%m-%d")
    parts[-1]["superseded"] = "9999-12-31"
    return pd.concat(parts, ignore_index=True)[_COLUMNS]


def splice_releases(early: pd.DataFrame, late: pd.DataFrame) -> pd.DataFrame:
    """Use *early* until *late* begins, then *late*."""
    switch = late["released"].min()
    last_day = (pd.Timestamp(switch) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    early = early[early["released"] < switch].copy()
    early["superseded"] = early["superseded"].clip(upper=last_day)
    return pd.concat([early, late], ignore_index=True)


def save_all_releases(
    series_ids: list[str], api_key: str, release_dir: str | Path,
    refresh: bool = False,
) -> list[str]:
    """Download every revised series; return those with no archive at all.

    Files already there are kept unless *refresh*, so an interrupted
    download continues where it stopped.
    """
    release_dir = Path(release_dir)
    release_dir.mkdir(parents=True, exist_ok=True)
    missing = []
    for series_id in series_ids:
        path = release_dir / f"{series_id}.csv"
        if series_id in NEVER_REVISED or (path.exists() and not refresh):
            continue
        table = download_releases(series_id, api_key)
        if table is None:
            missing.append(series_id)
            continue
        if series_id == "CFNAI":
            table = splice_releases(download_chicago_cfnai(), table)
        # Renamed into place, so a file that exists is a complete one.
        partial = path.with_suffix(".partial")
        table.to_csv(partial, index=False)
        partial.replace(path)
        logger.info(
            f"{series_id}: {len(table)} rows, releases from "
            f"{table['released'].min()}"
        )
    return missing
