"""MCTS bütçe, istatistik ve rollout politikası ortak arayüzleri."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass

from env.base import GameState


@dataclass(frozen=True, slots=True)
class SearchBudget:
    """Hamle başına arama bütçesi (eşit simülasyon veya eşit wall-clock zaman).

    En az bir bütçe (`sim_budget` veya `time_budget_ms`) pozitif olarak verilmelidir.
    İkisi birlikte verilirse önce dolan sınır aramayı durdurur.
    """

    sim_budget: int | None = None
    time_budget_ms: float | None = None

    def __post_init__(self) -> None:
        if self.sim_budget is None and self.time_budget_ms is None:
            raise ValueError("sim_budget veya time_budget_ms alanlarından en az biri belirtilmelidir.")
        if self.sim_budget is not None and self.sim_budget <= 0:
            raise ValueError(f"sim_budget pozitif olmalıdır, verilen: {self.sim_budget}")
        if self.time_budget_ms is not None and self.time_budget_ms <= 0:
            raise ValueError(f"time_budget_ms pozitif olmalıdır, verilen: {self.time_budget_ms}")

    @classmethod
    def simulations(cls, count: int) -> SearchBudget:
        return cls(sim_budget=count)

    @classmethod
    def wall_clock(cls, ms: float) -> SearchBudget:
        return cls(time_budget_ms=ms)


@dataclass(frozen=True, slots=True)
class SearchStats:
    """Bir karar (hamle seçimi) sırasında ölçülen arama istatistikleri."""

    chosen_move: int
    simulations: int
    elapsed_ms: float
    root_visits: int = 0


class RolloutPolicy(ABC):
    """MCTS simülasyon (rollout) aşaması için tak-çıkar politika sözleşmesi."""

    @abstractmethod
    def select_move(self, state: GameState, rng: random.Random) -> int:
        """Rollout sırasında mevcut durumda oynanacak bir sonraki hamleyi seçer."""

    def simulate(self, state: GameState, rng: random.Random) -> int:
        """Verilen durumun kopyası üzerinde oyun sonuna kadar simülasyon yapar.

        Dönüş değeri: `PLAYER_1` (1), `PLAYER_2` (2) veya `DRAW` (0).
        """
        sim_state = state.clone()
        while not sim_state.is_terminal():
            move = self.select_move(sim_state, rng)
            sim_state.apply_move(move)
        result = sim_state.winner()
        if result is None:
            raise RuntimeError("Terminal durumda winner() None döndü.")
        return result
