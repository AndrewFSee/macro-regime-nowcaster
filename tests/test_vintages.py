"""Original-release data must be original, and its absence must be loud."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.data_pipeline import DataPipeline
from src.data.vintages import (
    NEVER_REVISED,
    NotPublishedError,
    VintageClient,
    parse_chicago_cfnai,
    splice_releases,
)

OPEN = "9999-12-31"


class _Market:
    def get_series(self, series_id, start_date=None, end_date=None):
        idx = pd.date_range("2000-01-01", "2020-12-01", freq="MS")
        return pd.Series(1.0, index=idx, name=series_id).loc[start_date:end_date]


@pytest.fixture
def release_dir(tmp_path):
    # January first printed 100, was revised to 90, then February appeared.
    pd.DataFrame(
        [
            ("2005-01-01", 100.0, "2005-02-04", "2005-03-03"),
            ("2005-01-01", 90.0, "2005-03-04", OPEN),
            ("2005-02-01", 95.0, "2005-03-04", "2005-04-07"),
            ("2005-02-01", 80.0, "2005-04-08", OPEN),
        ],
        columns=["date", "value", "released", "superseded"],
    ).to_csv(tmp_path / "PAYEMS.csv", index=False)
    return tmp_path


def _client(release_dir, values="original"):
    return VintageClient(release_dir, _Market(), values)


def test_returns_the_figures_known_on_the_day(release_dir):
    client = _client(release_dir)
    assert client.get_series("PAYEMS", as_of="2005-02-28").tolist() == [100.0]
    assert client.get_series("PAYEMS", as_of="2005-03-31").tolist() == [90.0, 95.0]


def test_a_release_counts_from_the_day_it_came_out(release_dir):
    client = _client(release_dir)
    assert client.get_series("PAYEMS", as_of="2005-03-03").tolist() == [100.0]
    assert client.get_series("PAYEMS", as_of="2005-03-04").tolist() == [90.0, 95.0]


def test_revised_control_changes_values_and_not_dates(release_dir):
    original = _client(release_dir).get_series("PAYEMS", as_of="2005-02-28")
    revised = _client(release_dir, "revised").get_series("PAYEMS", as_of="2005-02-28")
    assert revised.index.equals(original.index)
    assert revised.tolist() == [90.0]


def test_before_the_first_release_raises(release_dir):
    with pytest.raises(NotPublishedError):
        _client(release_dir).get_series("PAYEMS", as_of="2005-02-03")
    with pytest.raises(NotPublishedError):
        _client(release_dir).get_series("NOSUCH", as_of="2005-02-28")


def test_a_request_without_a_date_is_refused(release_dir):
    with pytest.raises(ValueError, match="as_of"):
        _client(release_dir).get_series("PAYEMS")


def test_market_series_stop_at_the_as_of_date(release_dir):
    assert "GS10" in NEVER_REVISED
    series = _client(release_dir).get_series("GS10", as_of="2005-03-31")
    assert series.index[-1] == pd.Timestamp("2005-03-01")


@pytest.mark.parametrize("missing", DataPipeline.RAW_LEVEL_SERIES)
def test_a_vintage_run_refuses_to_go_without_a_threshold_input(missing):
    """Otherwise its signal becomes 0.5 and is averaged as a reading."""

    class _Archive:
        def get_series(self, code, start_date=None, end_date=None, as_of=None):
            if code == missing:
                raise NotPublishedError(code)
            idx = pd.date_range("2000-01-01", periods=60, freq="MS")
            return pd.Series(range(60), index=idx, dtype=float)

    pipeline = DataPipeline(_Archive(), use_vintages=True)
    with pytest.raises(RuntimeError, match=missing):
        pipeline.run(end_date="2005-12-31")


def test_gdp_target_uses_the_vintage():
    """It was fetched with no date, so a 2008 run was fitted on today's GDP."""
    from src.models.nowcaster import Nowcaster

    asked = []

    class _Client:
        def get_series(self, code, start_date=None, end_date=None, **kwargs):
            asked.append(kwargs)
            raise RuntimeError("stop here")

    pipeline = DataPipeline(_Client(), use_vintages=True)
    pipeline.as_of_ = "2008-12-31"
    factors = pd.DataFrame(
        {"f": range(60)}, index=pd.date_range("2003-01-31", periods=60, freq="ME"),
    )
    Nowcaster(pipeline=pipeline)._calibrate_gdp(factors, factors)
    assert asked == [{"as_of": "2008-12-31"}]


def _chicago_sheets():
    values = pd.DataFrame([
        ["Date", "CF12001", "CF312001", "CF22001", "CF322001"],
        [pd.Timestamp("2000-12-31"), -0.5, -9.0, -0.6, -9.0],
        [pd.Timestamp("2001-01-31"), -0.7, -9.0, -0.8, -9.0],
        [pd.Timestamp("2001-02-28"), None, None, -0.9, -9.0],
    ])
    releases = pd.DataFrame([
        ["Key", None],
        ["release_date", "Date of CFNAI release"],
        [None, None],
        ["release_date", "cfnai_month"],
        [pd.Timestamp("2001-03-05"), pd.Timestamp("2001-01-01")],
        [pd.Timestamp("2001-04-03"), pd.Timestamp("2001-02-01")],
    ])
    return values, releases


def test_chicago_file_skips_the_three_month_average():
    table = parse_chicago_cfnai(*_chicago_sheets())
    assert -9.0 not in table["value"].tolist()
    assert sorted(table["released"].unique()) == ["2001-03-05", "2001-04-03"]
    first = table[table["released"] == "2001-03-05"]
    assert first["value"].tolist() == [-0.5, -0.7]
    assert set(first["superseded"]) == {"2001-04-02"}


def test_splice_leaves_one_release_in_force_each_day():
    early = parse_chicago_cfnai(*_chicago_sheets())
    late = pd.DataFrame(
        [("2001-02-01", -1.0, "2001-04-20", OPEN)], columns=early.columns,
    )
    both = splice_releases(early, late)
    for day, expected in [("2001-04-19", 3), ("2001-04-20", 1)]:
        live = both[(both["released"] <= day) & (both["superseded"] >= day)]
        assert len(live) == expected, day
        assert not live["date"].duplicated().any()
