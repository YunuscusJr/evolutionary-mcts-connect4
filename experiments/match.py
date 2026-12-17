"""İki ajan arasında standart ve tekrarlanabilir maç yürütücü."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

from agents.base import Agent
from env.base import DRAW, PLAYER_1, PLAYER_2, GameState
from mcts.base import SearchBudget


@dataclass(frozen=True, slots=True)
class MatchResult:
    """Tek bir maçın sonuç ve çıkarım maliyeti özeti."""

    player1: str
    player2: str
    winner: int
    total_moves: int
    p1_moves: int
    p2_moves: int
    p1_total_ms: float
    p2_total_ms: float
    p1_avg_ms: float
    p2_avg_ms: float
    p1_avg_sims: float
    p2_avg_sims: float
    opening_id: str | None
    seed: int

    def score_for(self, player: int) -> float:
        """Verilen oyuncu (PLAYER_1 veya PLAYER_2) için maç puanını döndürür."""
        if player not in (PLAYER_1, PLAYER_2):
            raise ValueError(f"Geçersiz oyuncu kimliği: {player}")
        if self.winner == DRAW:
            return 0.5
        return 1.0 if self.winner == player else 0.0


def play_match(
    initial_state: GameState,
    agent1: Agent,
    agent2: Agent,
    budget1: SearchBudget,
    budget2: SearchBudget,
    seed: int,
    opening_id: str | None = None,
) -> MatchResult:
    """Verilen başlangıç durumundan iki ajanı karşılaştırır ve istatistikleri toplar.

    `initial_state` değiştirilmez (klonlanır). Her iki ajana `seed`'den türetilmiş
    bağımsız `random.Random` nesneleri verilerek tam tekrarlanabilirlik sağlanır.
    """
    state = initial_state.clone()
    master_rng = random.Random(seed)
    rng1 = random.Random(master_rng.randrange(1 << 63))
    rng2 = random.Random(master_rng.randrange(1 << 63))

    p1_moves = 0
    p2_moves = 0
    p1_total_ms = 0.0
    p2_total_ms = 0.0
    p1_total_sims = 0
    p2_total_sims = 0

    while not state.is_terminal():
        turn = state.current_player
        legal = state.legal_moves()
        t0 = time.perf_counter()

        if turn == PLAYER_1:
            stats = agent1.select_move_with_stats(state.clone(), budget1, rng1)
            elapsed_ms = stats.elapsed_ms if stats.elapsed_ms > 0.0 else (time.perf_counter() - t0) * 1000.0
            p1_moves += 1
            p1_total_ms += elapsed_ms
            p1_total_sims += stats.simulations
        elif turn == PLAYER_2:
            stats = agent2.select_move_with_stats(state.clone(), budget2, rng2)
            elapsed_ms = stats.elapsed_ms if stats.elapsed_ms > 0.0 else (time.perf_counter() - t0) * 1000.0
            p2_moves += 1
            p2_total_ms += elapsed_ms
            p2_total_sims += stats.simulations
        else:
            raise RuntimeError(f"Beklenmeyen current_player değeri: {turn}")

        if stats.chosen_move not in legal:
            raise ValueError(
                f"Oyuncu {turn} ({agent1.name if turn == PLAYER_1 else agent2.name}) "
                f"geçersiz hamle seçti: {stats.chosen_move} (yasal hamleler: {legal})"
            )
        state.apply_move(stats.chosen_move)

    winner = state.winner()
    if winner is None:
        raise RuntimeError("Maç bitti ancak winner() None döndü.")

    return MatchResult(
        player1=agent1.name,
        player2=agent2.name,
        winner=winner,
        total_moves=p1_moves + p2_moves,
        p1_moves=p1_moves,
        p2_moves=p2_moves,
        p1_total_ms=p1_total_ms,
        p2_total_ms=p2_total_ms,
        p1_avg_ms=(p1_total_ms / p1_moves) if p1_moves else 0.0,
        p2_avg_ms=(p2_total_ms / p2_moves) if p2_moves else 0.0,
        p1_avg_sims=(p1_total_sims / p1_moves) if p1_moves else 0.0,
        p2_avg_sims=(p2_total_sims / p2_moves) if p2_moves else 0.0,
        opening_id=opening_id,
        seed=seed,
    )
