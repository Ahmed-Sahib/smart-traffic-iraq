import math

import pytest

from traffic_ai.signals import SignalConfig, SignalController


def test_manual_request_obeys_minimum_green_and_full_clearance():
    controller = SignalController(mode="manual")
    controller.step(7, requested_phase="EW")
    assert controller.snapshot()["colors"]["North"] == "green"
    controller.step(1)
    assert controller.stage == "yellow"
    controller.step(3)
    assert controller.stage == "all_red"
    assert set(controller.snapshot()["colors"].values()) == {"red"}
    controller.step(1)
    assert controller.phase == "EW"
    assert controller.stage == "green"
    assert controller.pending_phase is None


@pytest.mark.parametrize("mode", ["adaptive", "fixed", "manual"])
def test_no_conflicting_greens_and_every_switch_has_clearance(mode):
    controller = SignalController(mode=mode)
    for _ in range(2400):
        snapshot = controller.step(.25, {"North": 1, "South": 1, "East": .05, "West": .05})
        colors = snapshot["colors"]
        assert not (colors["North"] == "green" and colors["East"] == "green")
        assert colors["North"] == colors["South"]
        assert colors["East"] == colors["West"]
        assert snapshot["remaining"] >= 0
    stages = [event["stage"] for event in controller.events]
    assert stages == ["yellow", "all_red", "green"] * (len(stages) // 3) + ["yellow", "all_red", "green"][:len(stages) % 3]
    last_green = 0
    for event in controller.events:
        if event["stage"] == "yellow":
            duration = event["time"] - last_green
            assert controller.config.min_green - 1e-8 <= duration <= controller.config.max_green + 1e-8
        elif event["stage"] == "green":
            last_green = event["time"]


def test_adaptive_heavy_demand_extends_green_and_low_demand_served():
    controller = SignalController()
    controller.step(8, {"North": 1, "South": 1, "East": .01, "West": .01})
    assert controller.stage == "green"
    assert controller.snapshot()["target_green"] > 35
    controller.step(40, {"North": 1, "South": 1, "East": .01, "West": .01})
    assert any(event["phase"] == "EW" and event["stage"] == "green" for event in controller.events)


def test_manual_maximum_hold_and_red_deadline_prevent_starvation():
    cfg = SignalConfig(max_green=60, fixed_green=25, max_red=35)
    controller = SignalController(cfg, "manual")
    for _ in range(800):
        controller.step(.25, {"North": 1, "East": 1})
        assert max(controller.red_age.values()) <= cfg.max_red + 1e-8
    assert any(event["phase"] == "EW" and event["stage"] == "green" for event in controller.events)


def test_large_step_preserves_exact_clearance_durations():
    controller = SignalController(mode="fixed")
    controller.step(300)
    events = controller.events
    for index, event in enumerate(events[:-1]):
        duration = events[index + 1]["time"] - event["time"]
        if event["stage"] == "yellow":
            assert duration == pytest.approx(controller.config.yellow)
        elif event["stage"] == "all_red":
            assert duration == pytest.approx(controller.config.all_red)


def test_invalid_configuration_and_inputs_are_rejected():
    with pytest.raises(ValueError):
        SignalConfig(min_green=30, fixed_green=25)
    with pytest.raises(ValueError):
        SignalConfig(yellow=0)
    with pytest.raises(ValueError):
        SignalController().step(math.nan)
    with pytest.raises(ValueError):
        SignalController().step(1, {"North": -1})
    with pytest.raises(ValueError):
        SignalController().request_phase("EW")


def test_impossible_red_bound_for_fixed_schedule_is_rejected():
    with pytest.raises(ValueError, match="Maximum red"):
        SignalConfig(min_green=8, fixed_green=25, max_red=20)
    # Equality is achievable: one opposing fixed green and two clearances.
    config = SignalConfig(min_green=8, fixed_green=25, max_red=33)
    controller = SignalController(config, mode="fixed")
    for _ in range(400):
        controller.step(.5)
        assert max(controller.red_age.values()) <= config.max_red + 1e-8


def test_reversing_manual_request_during_yellow_cannot_skip_clearance():
    controller = SignalController(mode="manual")
    controller.step(8, requested_phase="EW")
    controller.step(1, requested_phase="NS")
    assert controller.stage == "yellow"
    assert controller.elapsed == pytest.approx(1)
    controller.step(3)
    assert (controller.phase, controller.stage) == ("EW", "green")
    assert controller.pending_phase == "NS"
    controller.step(8)
    assert (controller.phase, controller.stage) == ("EW", "yellow")
    controller.step(4)
    assert (controller.phase, controller.stage) == ("NS", "green")
