"""Transform measured video samples into charts and safe advisory signal replay."""
from __future__ import annotations

import pandas as pd

from traffic_ai.lanes import Lane
from traffic_ai.signals import DIRECTIONS, SignalConfig, SignalController


def occupancy_timeline(timeline: pd.DataFrame) -> pd.DataFrame:
    """One row per sampled video timestamp; never sum repeated global totals."""
    if timeline.empty:
        return pd.DataFrame(columns=["time_s"])
    return timeline.pivot(index="time_s", columns="lane", values="vehicles").reset_index().rename_axis(columns=None)


def replay_observed_signals(timeline: pd.DataFrame, lanes: list[Lane], mapping: dict[str, str],
                            config: SignalConfig, sample_index: int) -> dict:
    """Causal zero-order-hold replay: each sample applies until the next sample.

    Per-approach demand is total observed occupancy / total configured capacity.
    This is an advisory controller state, never a measured physical signal.
    """
    controller = SignalController(config, mode="adaptive")
    demand = dict.fromkeys(DIRECTIONS, 0.)
    capacities = dict.fromkeys(DIRECTIONS, 0)
    for lane in lanes:
        if mapping[lane.name] not in DIRECTIONS:
            raise ValueError("Every lane needs a valid compass mapping.")
        capacities[mapping[lane.name]] += lane.capacity
    previous_time = 0.
    groups = list(timeline.groupby("time_s", sort=True))
    if not groups or not 0 <= sample_index < len(groups):
        raise ValueError("Choose a valid observed sample index.")
    for timestamp, sample in groups[:sample_index + 1]:
        controller.step(float(timestamp) - previous_time, demand)
        occupancy = dict.fromkeys(DIRECTIONS, 0.)
        for _, row in sample.iterrows():
            occupancy[mapping[row["lane"]]] += float(row["vehicles"])
        demand = {d: occupancy[d] / capacities[d] if capacities[d] else 0. for d in DIRECTIONS}
        controller.step(0., demand)
        previous_time = float(timestamp)
    return {"signal": controller.snapshot(), "time": previous_time, "demands": demand}
