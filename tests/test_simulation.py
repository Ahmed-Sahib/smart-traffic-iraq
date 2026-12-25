import pytest

from traffic_ai.simulation import Arrival, SimulationConfig, TrafficSimulation, generate_arrivals, run_comparison


def test_comparison_replays_identical_arrivals_without_drops():
    result = run_comparison(SimulationConfig(duration=180))
    assert result.fixed.arrivals == result.adaptive.arrivals
    assert result.fixed.arrivals is not None
    assert result.fixed.metrics()["arrivals"] == result.adaptive.metrics()["arrivals"]
    assert result.fixed.metrics()["class_counts"] == result.adaptive.metrics()["class_counts"]
    for sim in (result.fixed, result.adaptive):
        metrics = sim.metrics()
        assert metrics["arrivals"] == metrics["completed"] + metrics["exiting"] + metrics["queue_length"] + metrics["approaching"]
        assert metrics["throughput"] == metrics["completed"]
        assert metrics["stopline_departures"] == metrics["completed"] + metrics["exiting"]
        assert metrics["unserved"] == metrics["queue_length"] + metrics["approaching"]
        assert metrics["total_waiting_time"] >= 0
        assert metrics["average_queue_length"] >= 0
    assert len(result.as_rows()) == 2


def test_identical_seed_reproducibility_and_distinct_seed_changes_arrivals():
    config = SimulationConfig(duration=90)
    assert generate_arrivals(config) == generate_arrivals(config)
    assert generate_arrivals(config) != generate_arrivals(SimulationConfig(duration=90, seed=7))


def test_waiting_time_includes_unserved_vehicles_at_end_of_horizon():
    schedule = [Arrival(0, "East", "car", 1), Arrival(1, "East", "truck", 2)]
    sim = TrafficSimulation(SimulationConfig(duration=10, approach_time=1), "fixed", schedule).run()
    metrics = sim.metrics()
    assert metrics["throughput"] == 0
    assert metrics["queue_length"] == 2
    assert metrics["total_waiting_time"] == pytest.approx((10 - 1) + (10 - 2))
    assert metrics["average_waiting_time"] == pytest.approx(8.5)
    assert metrics["average_served_wait"] == 0


def test_metrics_are_independent_of_dashboard_frame_interval():
    config = SimulationConfig(duration=60)
    reference = TrafficSimulation(config).run()
    fractional = TrafficSimulation(config)
    for _ in range(200):
        fractional.step(.3)
    a, b = reference.metrics(), fractional.metrics()
    for key in ("throughput", "arrivals", "queue_length", "average_waiting_time", "average_queue_length"):
        assert a[key] == pytest.approx(b[key], abs=1e-7)


def test_empty_stream_and_fractional_duration_finish_cleanly():
    config = SimulationConfig(duration=2.7, arrival_rates={d: 0 for d in ("North", "East", "South", "West")})
    sim = TrafficSimulation(config).run()
    assert sim.finished
    assert sim.time == pytest.approx(2.7)
    assert sim.metrics()["average_waiting_time"] == 0
    assert sim.metrics()["throughput"] == 0
    assert sim.history[-1]["time"] == pytest.approx(2.7)


def test_snapshots_have_real_vehicle_states_and_bounded_density():
    sim = TrafficSimulation(SimulationConfig(duration=100))
    sim.step(50)
    snap = sim.snapshot()
    assert snap["source"] == "SIMULATED"
    assert all(0 <= density <= 100 for density in snap["densities"].values())
    ids = [vehicle["id"] for vehicle in snap["vehicles"]]
    assert len(ids) == len(set(ids))
    assert len(ids) == snap["metrics"]["unfinished"]
    assert all(0 <= v["progress"] <= 1 for v in snap["vehicles"])
    assert all(v["state"] in {"approaching", "queued", "exiting"} for v in snap["vehicles"])


def test_invalid_rates_rejected():
    with pytest.raises(ValueError):
        SimulationConfig(arrival_rates={"North": 10})


@pytest.mark.parametrize("seed", [1, 42, 317])
@pytest.mark.parametrize("rates", [(0, 0, 0, 0), (15, 15, 15, 15), (60, 2, 45, 1)])
def test_multiple_seeded_demand_patterns_preserve_safety_and_wait_accounting(seed, rates):
    config = SimulationConfig(duration=90, seed=seed,
                              arrival_rates=dict(zip(("North", "East", "South", "West"), rates)))
    for mode in ("fixed", "adaptive"):
        sim = TrafficSimulation(config, mode)
        while not sim.finished:
            snap = sim.step(.5)
            metrics = snap["metrics"]
            colors = snap["signal"]["colors"]
            assert not (colors["North"] == "green" and colors["East"] == "green")
            assert metrics["arrivals"] == metrics["completed"] + metrics["unfinished"]
            assert metrics["unfinished"] == metrics["queue_length"] + metrics["approaching"] + metrics["exiting"]
            assert metrics["total_waiting_time"] == pytest.approx(metrics["average_queue_length"] * sim.time, abs=1e-6)
