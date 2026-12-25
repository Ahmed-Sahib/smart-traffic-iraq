"""Deterministic, straight-through traffic microsimulation for a university demo.

Arrival streams are seeded synthetic data, not calibrated Iraqi traffic. Both
controllers in a comparison receive exactly the same timestamped arrivals.
Queues have no hidden drops: excess demand remains in the queue, while the
visualization may show only the nearest vehicles.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
import random
from typing import Iterable, Mapping

from traffic_ai.signals import DIRECTIONS, SignalConfig, SignalController


@dataclass(frozen=True)
class SimulationConfig:
    duration: float = 300.0
    seed: int = 42
    arrival_rates: Mapping[str, float] = field(default_factory=lambda: {
        "North": 19.0, "East": 7.0, "South": 16.0, "West": 6.0,
    })
    signal_config: SignalConfig = field(default_factory=SignalConfig)
    headway: float = 2.0
    approach_time: float = 6.0
    exit_time: float = 4.0
    queue_capacity: int = 20

    def __post_init__(self) -> None:
        for value in (self.duration, self.headway, self.approach_time, self.exit_time):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Simulation durations and headway must be positive and finite.")
        if self.queue_capacity < 1:
            raise ValueError("Queue capacity must be positive.")
        if set(self.arrival_rates) != set(DIRECTIONS):
            raise ValueError("Provide arrival rates for North, East, South and West.")
        if not all(math.isfinite(x) and x >= 0 for x in self.arrival_rates.values()):
            raise ValueError("Arrival rates must be finite, nonnegative vehicles per minute.")
        object.__setattr__(self, "arrival_rates", dict(self.arrival_rates))


@dataclass(frozen=True)
class Arrival:
    time: float
    approach: str
    kind: str = "car"
    id: int = 0


@dataclass
class _Vehicle:
    arrival: Arrival
    ready_at: float
    departed_at: float | None = None


def generate_arrivals(config: SimulationConfig) -> tuple[Arrival, ...]:
    """Independent exponential inter-arrivals at the configured per-minute rates."""
    rng = random.Random(config.seed)
    raw: list[tuple[float, str, str]] = []
    for approach in DIRECTIONS:
        rate = config.arrival_rates[approach]
        if rate <= 0:
            continue
        time = rng.expovariate(rate / 60.0)
        while time <= config.duration:
            kind = rng.choices(("car", "motorcycle", "bus", "truck"),
                               weights=(73, 17, 4, 6), k=1)[0]
            raw.append((time, approach, kind))
            time += rng.expovariate(rate / 60.0)
    raw.sort()
    return tuple(Arrival(time, approach, kind, i + 1)
                 for i, (time, approach, kind) in enumerate(raw))


class TrafficSimulation:
    """Single-lane incoming approaches with opposing straight-through service.

    ``throughput`` and ``completed`` count vehicles that reached the outgoing
    road boundary. ``stopline_departures`` also includes vehicles still exiting. The primary mean
    wait includes every arrival, with accrued waiting for unfinished vehicles;
    a separate served mean is provided to expose end-of-horizon censoring.
    """

    def __init__(self, config: SimulationConfig | None = None, mode: str = "adaptive",
                 arrivals: Iterable[Arrival] | None = None):
        self.config = config or SimulationConfig()
        self.arrivals = tuple(arrivals) if arrivals is not None else generate_arrivals(self.config)
        if any(a.approach not in DIRECTIONS or not math.isfinite(a.time) or a.time < 0
               for a in self.arrivals):
            raise ValueError("Invalid arrival schedule.")
        if len({a.id for a in self.arrivals}) != len(self.arrivals):
            raise ValueError("Arrival IDs must be unique.")
        self.arrivals = tuple(sorted(self.arrivals, key=lambda a: (a.time, a.id)))
        self.signal = SignalController(self.config.signal_config, mode)
        self.controller = self.signal
        self.time = 0.0
        self.queues = {direction: deque() for direction in DIRECTIONS}
        self._cursor = 0
        self._vehicles: dict[int, _Vehicle] = {}
        self._approaching: dict[int, _Vehicle] = {}
        self._ready: list[tuple[float, int]] = []
        self._exiting: dict[int, _Vehicle] = {}
        self._exits: list[tuple[float, int]] = []
        self._next_departure = {direction: 0.0 for direction in DIRECTIONS}
        self._served = 0
        self._completed = 0
        self._served_wait = 0.0
        self._queue_area = 0.0
        self._max_queue = 0
        self._next_history = 1.0
        self._class_counts = {kind: 0 for kind in ("car", "motorcycle", "bus", "truck")}
        self.history: list[dict] = []
        self._process_events()
        self.history.append(self._history_row())

    @property
    def finished(self) -> bool:
        return self.time >= self.config.duration - 1e-8

    def set_mode(self, mode: str) -> None:
        self.signal.set_mode(mode)

    def _process_events(self) -> None:
        while self._cursor < len(self.arrivals) and self.arrivals[self._cursor].time <= self.time + 1e-9:
            arrival = self.arrivals[self._cursor]
            self._cursor += 1
            vehicle = _Vehicle(arrival, arrival.time + self.config.approach_time)
            self._vehicles[arrival.id] = vehicle
            self._approaching[arrival.id] = vehicle
            self._class_counts.setdefault(arrival.kind, 0)
            self._class_counts[arrival.kind] += 1
            heapq.heappush(self._ready, (vehicle.ready_at, arrival.id))
        while self._ready and self._ready[0][0] <= self.time + 1e-9:
            _, vehicle_id = heapq.heappop(self._ready)
            vehicle = self._approaching.pop(vehicle_id)
            self.queues[vehicle.arrival.approach].append(vehicle_id)
        while self._exits and self._exits[0][0] <= self.time + 1e-9:
            _, vehicle_id = heapq.heappop(self._exits)
            self._exiting.pop(vehicle_id)
            self._completed += 1
        # A newly arrived demand can shorten adaptive green immediately, but
        # every change still enters yellow before a competing approach serves.
        self.signal.step(0.0, self._demands())
        colors = self.signal.snapshot()["colors"]
        for approach in DIRECTIONS:
            if (colors[approach] == "green" and self.queues[approach]
                    and self._next_departure[approach] <= self.time + 1e-9):
                vehicle_id = self.queues[approach].popleft()
                vehicle = self._vehicles[vehicle_id]
                vehicle.departed_at = self.time
                self._served += 1
                self._served_wait += max(0.0, self.time - vehicle.ready_at)
                self._exiting[vehicle_id] = vehicle
                heapq.heappush(self._exits, (self.time + self.config.exit_time, vehicle_id))
                self._next_departure[approach] = self.time + self.config.headway
        self._max_queue = max(self._max_queue, sum(len(q) for q in self.queues.values()))
        self.signal.step(0.0, self._demands())

    def _demands(self) -> dict[str, float]:
        # Occupancy ratio is lane-specific density; approaching vehicles count
        # as well, allowing green to anticipate vehicles nearing the stop line.
        incoming = {direction: 0 for direction in DIRECTIONS}
        for vehicle in self._approaching.values():
            incoming[vehicle.arrival.approach] += 1
        return {direction: (len(self.queues[direction]) + incoming[direction]) / self.config.queue_capacity
                for direction in DIRECTIONS}

    def step(self, dt: float = 1.0, manual_phase: str | None = None) -> dict:
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("Simulation step must be finite and nonnegative.")
        if manual_phase is not None:
            self.signal.request_phase(manual_phase)
            self.signal.step(0.0, self._demands())
        target = min(self.config.duration, self.time + dt)
        while self.time < target - 1e-9:
            # A bounded integration step plus exact event boundaries keeps
            # arrivals, queue waiting and headway independent of UI frame rate.
            advance = min(0.25, target - self.time, self._next_history - self.time)
            events = []
            signal_remaining = self.signal.snapshot()["remaining"]
            if signal_remaining > 1e-9:
                events.append(self.time + signal_remaining)
            if self._cursor < len(self.arrivals):
                events.append(self.arrivals[self._cursor].time)
            if self._ready:
                events.append(self._ready[0][0])
            if self._exits:
                events.append(self._exits[0][0])
            for direction in DIRECTIONS:
                if self.queues[direction] and self._next_departure[direction] > self.time + 1e-9:
                    events.append(self._next_departure[direction])
            future = [event - self.time for event in events if event > self.time + 1e-9]
            if future:
                advance = min(advance, min(future))
            self._queue_area += sum(len(q) for q in self.queues.values()) * advance
            self.signal.step(advance, self._demands())
            self.time += advance
            self._process_events()
            if self.time >= self._next_history - 1e-8:
                self.history.append(self._history_row())
                self._next_history += 1.0
        return self.snapshot()

    def run(self) -> "TrafficSimulation":
        while not self.finished:
            self.step(min(1.0, self.config.duration - self.time))
        if not self.history or abs(self.history[-1]["time"] - self.time) > 1e-8:
            self.history.append(self._history_row())
        return self

    def metrics(self) -> dict:
        accrued = sum(max(0.0, self.time - self._vehicles[i].ready_at)
                      for queue in self.queues.values() for i in queue)
        total_wait = self._served_wait + accrued
        queue_length = sum(len(queue) for queue in self.queues.values())
        average = total_wait / self._cursor if self._cursor else 0.0
        served_average = self._served_wait / self._served if self._served else 0.0
        return {
            "arrivals": self._cursor, "throughput": self._completed,
            "stopline_departures": self._served,
            "completed": self._completed, "queue_length": queue_length, "total_queue": queue_length,
            "approaching": len(self._approaching), "exiting": len(self._exiting),
            "unfinished": self._cursor - self._completed,
            "unserved": self._cursor - self._served,
            "average_waiting_time": average, "average_wait": average, "avg_wait": average,
            "average_served_wait": served_average, "avg_served_wait": served_average,
            "total_waiting_time": total_wait,
            "average_queue_length": self._queue_area / self.time if self.time else 0.0,
            "max_queue_length": self._max_queue,
            "throughput_per_hour": self._completed * 3600 / self.time if self.time else 0.0,
            "class_counts": dict(self._class_counts),
        }

    def _history_row(self) -> dict:
        metrics = self.metrics()
        return {"time": self.time, "queue_length": metrics["queue_length"],
                "total_queue": metrics["queue_length"], "average_wait": metrics["average_wait"],
                "average_waiting_time": metrics["average_waiting_time"],
                "avg_wait": metrics["avg_wait"], "throughput": metrics["throughput"],
                "arrivals": metrics["arrivals"],
                **{direction: len(self.queues[direction]) for direction in DIRECTIONS},
                **{f"queue_{direction}": len(self.queues[direction]) for direction in DIRECTIONS}}

    def snapshot(self) -> dict:
        vehicles = []
        for vehicle in self._approaching.values():
            vehicles.append({"id": vehicle.arrival.id, "approach": vehicle.arrival.approach,
                             "kind": vehicle.arrival.kind, "state": "approaching",
                             "progress": min(1.0, max(0.0, (self.time - vehicle.arrival.time) / self.config.approach_time)),
                             "queue_index": -1})
        for direction, queue in self.queues.items():
            for index, vehicle_id in enumerate(queue):
                vehicle = self._vehicles[vehicle_id]
                vehicles.append({"id": vehicle_id, "approach": direction,
                                 "kind": vehicle.arrival.kind, "state": "queued",
                                 "progress": 1.0, "queue_index": index})
        for vehicle in self._exiting.values():
            vehicles.append({"id": vehicle.arrival.id, "approach": vehicle.arrival.approach,
                             "kind": vehicle.arrival.kind, "state": "exiting",
                             "progress": min(1.0, max(0.0, (self.time - vehicle.departed_at) / self.config.exit_time)),
                             "queue_index": -1})
        signal = self.signal.snapshot()
        demand = self._demands()
        densities = {direction: min(100.0, demand[direction] * 100.0) for direction in DIRECTIONS}
        return {
            "time": self.time, "elapsed": self.time, "finished": self.finished,
            "mode": self.signal.mode, "queues": {d: len(q) for d, q in self.queues.items()},
            "densities": densities,
            "congestion": {d: "Heavy" if v >= 70 else "Moderate" if v >= 35 else "Light"
                           for d, v in densities.items()},
            "signal": signal, "signals": signal["colors"],
            "phase_remaining": signal["remaining"], "vehicles": vehicles,
            "metrics": self.metrics(), "source": "SIMULATED",
        }


@dataclass
class ComparisonResult:
    fixed: TrafficSimulation
    adaptive: TrafficSimulation

    def as_rows(self) -> list[dict]:
        return [{"Controller": label,
                 "Average wait (s)": sim.metrics()["average_waiting_time"],
                 "Average queue (vehicles)": sim.metrics()["average_queue_length"],
                 "Final queue (vehicles)": sim.metrics()["queue_length"],
                 "Throughput (vehicles)": sim.metrics()["throughput"],
                 "Arrivals (vehicles)": sim.metrics()["arrivals"],
                 "Unserved (vehicles)": sim.metrics()["unserved"],
                 "Still exiting (vehicles)": sim.metrics()["exiting"],
                 "Maximum queue (vehicles)": sim.metrics()["max_queue_length"],
                 "Mean served wait (s)": sim.metrics()["average_served_wait"]}
                for label, sim in (("Fixed time", self.fixed), ("AI adaptive", self.adaptive))]


def run_comparison(config: SimulationConfig | None = None) -> ComparisonResult:
    config = config or SimulationConfig()
    arrivals = generate_arrivals(config)
    fixed = TrafficSimulation(config, "fixed", arrivals).run()
    adaptive = TrafficSimulation(config, "adaptive", arrivals).run()
    return ComparisonResult(fixed, adaptive)
