"""Tüm oyun ajanları için ortak arayüz (Baseline, Handcrafted, Grid-C, GA, Alpha-Beta)."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod

from env.base import GameState
from mcts.base import SearchBudget, SearchStats


class Agent(ABC):
    """Connect Four oynayabilen herhangi bir karar verici ajan sözleşmesi."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Deney loglarında ve grafiklerde kullanılacak benzersiz ajan adı."""

    @abstractmethod
    def select_move_with_stats(
        self,
        state: GameState,
        budget: SearchBudget,
        rng: random.Random,
    ) -> SearchStats:
        """Verilen bütçe altında hamle seçer ve çalışma istatistiklerini döndürür."""

    def select_move(
        self,
        state: GameState,
        budget: SearchBudget,
        rng: random.Random,
    ) -> int:
        """Yalnızca seçilen sütun indeksini döndüren kısayol metot."""
        return self.select_move_with_stats(state, budget, rng).chosen_move
