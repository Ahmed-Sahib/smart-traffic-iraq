"""Safe, bounded two-phase signal logic for an academic intersection model.

Only opposing straight-through approaches share green.  Every phase change
passes through yellow and then all-red, including manual requests.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

DIRECTIONS = ("North", "East", "South", "West")
PHASES = {"NS": ("North", "South"), "EW": ("East", "West")}


@dataclass(frozen=True)
class SignalConfig:
    min_green: float = 8.0
    max_green: float = 40.0
    fixed_green: float = 25.0
    yellow: float = 3.0
    all_red: float = 1.0
    max_red: float = 70.0

    def __post_init__(self) -> None:
        values = (self.min_green, self.max_green, self.fixed_green,
                  self.yellow, self.all_red, self.max_red)
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError("All signal durations must be finite and positive.")
        if not self.min_green <= self.fixed_green <= self.max_green:
            raise ValueError("Fixed green must lie between minimum and maximum green.")
        if self.max_red < self.fixed_green + 2 * (self.yellow + self.all_red):
            raise ValueError("Maximum red must allow fixed green and both clearance intervals.")


class SignalController:
    """Finite-state signal controller; call :meth:`step` with lane densities.

    ``remaining`` is an estimated countdown during adaptive green, because new
    demand may change its target.  Yellow/all-red countdowns are exact.  Manual
    mode requests obey minimum green and clearance; maximum green and the red
    bound still prevent indefinite holds.
    """

    def __init__(self, config: SignalConfig | None = None, mode: str = "adaptive"):
        self.config = config or SignalConfig()
        self.phase = "NS"
        self.stage = "green"
        self.elapsed = 0.0
        self.time = 0.0
        self.pending_phase: str | None = None
        self.red_age = {"NS": 0.0, "EW": 0.0}
        self._demands = {direction: 0.0 for direction in DIRECTIONS}
        self.events: list[dict] = []
        self.set_mode(mode)

    def set_mode(self, mode: str) -> None:
        if mode not in {"fixed", "adaptive", "manual"}:
            raise ValueError("Mode must be fixed, adaptive, or manual.")
        self.mode = mode
        if mode != "manual":
            self.pending_phase = None

    @property
    def opposite(self) -> str:
        return "EW" if self.phase == "NS" else "NS"

    def request_phase(self, phase: str) -> None:
        if phase not in PHASES:
            raise ValueError("Requested phase must be NS or EW.")
        if self.mode != "manual":
            raise ValueError("Phase requests are available only in manual mode.")
        self.pending_phase = phase

    def _green_limit(self) -> float:
        cfg = self.config
        own = sum(self._demands[x] for x in PHASES[self.phase])
        opposing = sum(self._demands[x] for x in PHASES[self.opposite])
        if self.mode == "fixed":
            return cfg.fixed_green
        if self.mode == "manual":
            target = cfg.min_green if self.pending_phase == self.opposite else cfg.max_green
        elif opposing <= 0:
            target = cfg.max_green
        elif own <= 0:
            target = cfg.min_green
        else:
            target = cfg.min_green + (cfg.max_green - cfg.min_green) * own / (own + opposing)
        # Reserve yellow and all-red so the opposing green starts by max_red.
        red_deadline = self.elapsed + cfg.max_red - self.red_age[self.opposite] - cfg.yellow - cfg.all_red
        return max(cfg.min_green, min(cfg.max_green, target, red_deadline))

    def _duration(self) -> float:
        if self.stage == "green":
            return self._green_limit()
        return self.config.yellow if self.stage == "yellow" else self.config.all_red

    def _transition(self) -> None:
        if self.stage == "green":
            self.stage = "yellow"
        elif self.stage == "yellow":
            self.stage = "all_red"
        else:
            self.phase = self.opposite
            self.stage = "green"
            self.red_age[self.phase] = 0.0
            if self.pending_phase == self.phase:
                self.pending_phase = None
        self.elapsed = 0.0
        self.events.append({"time": self.time, "phase": self.phase, "stage": self.stage})

    def step(self, dt: float, demands: Mapping[str, float] | None = None,
             requested_phase: str | None = None) -> dict:
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("Time step must be finite and nonnegative.")
        if demands is not None:
            values = {direction: float(demands.get(direction, 0.0)) for direction in DIRECTIONS}
            if not all(math.isfinite(x) and x >= 0 for x in values.values()):
                raise ValueError("Lane demand must be finite and nonnegative.")
            self._demands = values
        if requested_phase is not None:
            self.request_phase(requested_phase)
        remaining = dt
        # Consume every transition even if a caller supplies a large time step.
        while remaining > 1e-10 or self._duration() - self.elapsed <= 1e-10:
            until_boundary = max(0.0, self._duration() - self.elapsed)
            if until_boundary <= 1e-10:
                self._transition()
                continue
            advance = min(remaining, until_boundary)
            for phase in PHASES:
                if self.stage == "green" and phase == self.phase:
                    self.red_age[phase] = 0.0
                else:
                    self.red_age[phase] += advance
            self.elapsed += advance
            self.time += advance
            remaining -= advance
            if self.elapsed + 1e-10 >= self._duration():
                self._transition()
        return self.snapshot()

    def snapshot(self) -> dict:
        colors = {direction: "red" for direction in DIRECTIONS}
        if self.stage != "all_red":
            for direction in PHASES[self.phase]:
                colors[direction] = self.stage
        return {
            "phase": self.phase, "stage": self.stage, "mode": self.mode,
            "colors": colors, "remaining": max(0.0, self._duration() - self.elapsed),
            "elapsed": self.elapsed, "time": self.time,
            "pending_phase": self.pending_phase,
            "target_green": self._green_limit(), "red_age": dict(self.red_age),
        }
