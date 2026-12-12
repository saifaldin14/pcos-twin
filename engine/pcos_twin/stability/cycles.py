"""Ovulation and cycle detection on simulated trajectories.

Ovulation is scored clinically: one ovulation per luteal episode in which serum
progesterone rises above 3 ng/mL (the mid-luteal criterion used in ovulation-induction
trials such as Legro 2014). The cumulative ovulation state ``OV`` of the model is a
smooth surrogate of the same count and is used where gradients are required.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

P4_OVULATION_THRESHOLD = 3.0  # ng/mL


@dataclass(frozen=True)
class CycleSummary:
    n_ovulations: int
    ovulation_days: list[float]
    cycle_lengths: list[float]
    mean_cycle_length: float | None
    ovulatory: bool
    window: tuple[float, float]

    def to_dict(self) -> dict:
        return asdict(self)


def ovulation_times(ts: np.ndarray, P4: np.ndarray, threshold: float = P4_OVULATION_THRESHOLD,
                    min_separation: float = 10.0) -> np.ndarray:
    ts = np.asarray(ts)
    P4 = np.asarray(P4)
    up = np.where((P4[1:] >= threshold) & (P4[:-1] < threshold))[0] + 1
    times: list[float] = []
    for i in up:
        if not times or ts[i] - times[-1] >= min_separation:
            times.append(float(ts[i]))
    return np.asarray(times)


def summarise_cycles(ts: np.ndarray, P4: np.ndarray, t_from: float | None = None,
                     t_to: float | None = None, min_ovulations: int = 2) -> CycleSummary:
    ts = np.asarray(ts)
    a = float(ts[0]) if t_from is None else t_from
    b = float(ts[-1]) if t_to is None else t_to
    times = ovulation_times(ts, P4)
    times = times[(times >= a) & (times <= b)]
    lengths = np.diff(times).tolist()
    return CycleSummary(
        n_ovulations=int(times.size),
        ovulation_days=[round(float(t), 2) for t in times],
        cycle_lengths=[round(float(x), 2) for x in lengths],
        mean_cycle_length=float(np.mean(lengths)) if lengths else None,
        ovulatory=bool(times.size >= min_ovulations),
        window=(a, b),
    )


def ovulation_rate_per_cycle(ts: np.ndarray, P4: np.ndarray, t_from: float, t_to: float,
                             cycle_days: float = 30.0) -> float:
    """Ovulations per treatment-cycle-length window (comparable to per-cycle trial rates)."""
    times = ovulation_times(ts, P4)
    n = np.sum((times >= t_from) & (times < t_to))
    n_cycles = max((t_to - t_from) / cycle_days, 1e-9)
    return float(min(n / n_cycles, 1.0))
