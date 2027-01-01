"""Every path that reports the model's output must fit it on one sample.

The walk-forward panel was fitted on data from 1947, the live nowcast from
1980 and the dashboard from 2000. Nothing failed: each rendered a plausible
number, but on the same December 2026 data they gave GDP nowcasts of 2.4%,
2.2% and 0.7%, and only the first configuration had been measured.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from scripts.build_features import default_pipeline_start
from src.data.data_pipeline import DataPipeline

ROOT = Path(__file__).resolve().parents[1]
VALIDATED = DataPipeline.DEFAULT_START_DATE


def _source(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_config_start_matches_the_pipeline_default():
    """The CLI and the hub publisher read the config."""
    settings = yaml.safe_load(_source("config/settings.yaml"))
    assert settings["data"]["start_date"] == VALIDATED


@pytest.mark.parametrize("start", ["1967-01-31", "2000-01-31", "2020-01-31"])
def test_panel_rows_do_not_depend_on_where_the_panel_starts(start):
    """1967-01-31 is the documented build; the others must share its sample."""
    assert default_pipeline_start(start) == VALIDATED


def test_an_earlier_panel_still_gets_its_run_up():
    assert default_pipeline_start("1960-01-31") == "1940-01-31"


@pytest.mark.parametrize(
    "path", ["scripts/run_nowcast.py", "scripts/publish_to_hub.py"]
)
def test_live_paths_fall_back_to_the_validated_start(path):
    source = _source(path)
    assert "DataPipeline.DEFAULT_START_DATE" in source
    assert "1980-01-01" not in source


def test_dashboard_fits_on_the_default_sample():
    """The sidebar date sets the chart axis and must not reach the model."""
    calls = re.findall(r"DataPipeline\(([^)]*)\)", _source("src/dashboard/app.py"))
    assert calls, "could not find the dashboard's DataPipeline call"
    for args in calls:
        assert "start_date" not in args, (
            f"the dashboard overrides the sample start: DataPipeline({args})"
        )
