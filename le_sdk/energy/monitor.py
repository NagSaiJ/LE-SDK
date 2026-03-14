"""Energy monitoring and performance logging."""

from __future__ import annotations

import time
from typing import Dict

from le_sdk.config import CoreConfig
from le_sdk.utils import estimate_energy


class EnergyMonitor:
    def __init__(self, config: CoreConfig):
        self.config = config
        self.start_time = 0.0
        self.end_time = 0.0
        self.start_cpu = 0.0
        self.end_cpu = 0.0
        self.metrics: Dict[str, float] = {}

    def __enter__(self) -> "EnergyMonitor":
        self.start_time = time.perf_counter()
        self.start_cpu = time.process_time()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.end_time = time.perf_counter()
        self.end_cpu = time.process_time()
        latency = self.end_time - self.start_time
        cpu_time = self.end_cpu - self.start_cpu
        cpu_util = (cpu_time / latency * 100.0) if latency > 0 else 0.0
        energy = estimate_energy(latency, cpu_util, self.config.cpu_tdp_watts)
        self.metrics = {
            "latency_s": round(latency, 6),
            "cpu_tdp_watts": self.config.cpu_tdp_watts,
            "cpu_time_s": round(cpu_time, 6),
            **energy,
        }
        self._log_metrics()

    def _log_metrics(self) -> None:
        line = (
            f"latency_s={self.metrics['latency_s']} "
            f"energy_j={self.metrics['energy_j']} "
            f"cpu_power_watts={self.metrics['cpu_power_watts']}\n"
        )
        with open(self.config.energy_log_path, "a", encoding="utf-8") as handle:
            handle.write(line)
