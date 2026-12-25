import pandas as pd
import pytest

from traffic_ai.analytics import occupancy_timeline, replay_observed_signals
from traffic_ai.lanes import Lane
from traffic_ai.signals import SignalConfig


def test_observations_pivot_without_duplicate_global_totals():
    frame = pd.DataFrame([
        {"time_s": t, "lane": lane, "vehicles": n, "unique_total": 9}
        for t in (0., 10.) for lane, n in (("A", 3), ("B", 6))
    ])
    wide = occupancy_timeline(frame)
    assert wide.to_dict("list") == {"time_s": [0., 10.], "A": [3, 3], "B": [6, 6]}


def test_replay_aggregates_capacity_and_has_no_future_lookahead():
    lanes = [Lane("A", ((0, 0), (.5, 0), (.5, 1), (0, 1)), 10),
             Lane("B", ((.5, 0), (1, 0), (1, 1), (.5, 1)), 20)]
    timeline = pd.DataFrame([
        {"time_s": t, "lane": lane, "vehicles": n}
        for t, n in ((0., 0), (20., 5)) for lane in ("A", "B")
    ])
    result = replay_observed_signals(timeline, lanes, {"A": "East", "B": "East"}, SignalConfig(), 1)
    assert result["demands"]["East"] == pytest.approx(10 / 30)
    # No demand existed until t=20: no EW green could have been allocated earlier.
    assert result["signal"]["phase"] == "NS"
    assert result["signal"]["stage"] == "yellow"
    assert result["time"] == 20
