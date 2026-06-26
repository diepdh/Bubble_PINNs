"""Event functions for the dimensional Rayleigh-Plesset reference solver."""

from __future__ import annotations

from collections.abc import Callable, Mapping


def collapse_event(params: Mapping[str, float]) -> Callable[[float, list[float]], float]:
    """Detect the local minimum when V crosses from negative to positive."""

    def event(_t: float, state: list[float]) -> float:
        return float(state[1])

    event.terminal = True
    event.direction = 1.0
    return event


def rebound_event(params: Mapping[str, float]) -> Callable[[float, list[float]], float]:
    """Detect the local maximum after rebound when V crosses from positive to negative."""

    def event(_t: float, state: list[float]) -> float:
        return float(state[1])

    event.terminal = False
    event.direction = -1.0
    return event


def radius_guard_event(params: Mapping[str, float]) -> Callable[[float, list[float]], float]:
    """Stop integration before the solution reaches an unsafe radius floor."""
    radius_floor = float(params["eta_R"]) * float(params["R0"])

    def event(_t: float, state: list[float]) -> float:
        return float(state[0]) - radius_floor

    event.terminal = True
    event.direction = -1.0
    return event
