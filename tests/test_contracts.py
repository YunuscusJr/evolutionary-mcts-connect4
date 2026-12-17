"""Aşama 0 ortak arayüz (sözleşme) birim testleri."""

from __future__ import annotations

import math
import random
import unittest

from agents.base import Agent
from env.base import DRAW, PLAYER_1, PLAYER_2, GameState, MoveFeatures
from evolution.chromosome import (
    DEFAULT_C,
    DEFAULT_TAU,
    GENE_BOUNDS,
    GENE_NAMES,
    AblationMode,
    Chromosome,
)
from experiments.match import play_match
from mcts.base import RolloutPolicy, SearchBudget, SearchStats


class _MockGameState(GameState):
    """Sözleşme testleri için deterministik mini oyun (5 hamlede PLAYER_1 kazanır, 0 sütunu seçilirse beraberlik)."""

    def __init__(
        self,
        moves: list[int] | None = None,
        current_player: int = PLAYER_1,
        max_moves: int = 5,
    ) -> None:
        self._moves: list[int] = list(moves) if moves else []
        self._current_player = current_player
        self._max_moves = max_moves

    @property
    def current_player(self) -> int:
        return self._current_player

    @property
    def move_count(self) -> int:
        return len(self._moves)

    def legal_moves(self) -> list[int]:
        if self.is_terminal():
            return []
        return [0, 1, 2]

    def apply_move(self, col: int) -> None:
        if self.is_terminal() or col not in (0, 1, 2):
            raise ValueError(f"Geçersiz hamle: {col}")
        self._moves.append(col)
        self._current_player = PLAYER_2 if self._current_player == PLAYER_1 else PLAYER_1

    def clone(self) -> _MockGameState:
        return _MockGameState(self._moves, self._current_player, self._max_moves)

    def is_terminal(self) -> bool:
        return len(self._moves) >= self._max_moves

    def winner(self) -> int | None:
        if not self.is_terminal():
            return None
        if all(m == 0 for m in self._moves):
            return DRAW
        return PLAYER_1 if sum(self._moves) % 2 == 1 else PLAYER_2

    def state_key(self) -> tuple[tuple[int, ...], int]:
        return (tuple(self._moves), self._current_player)

    def render(self) -> str:
        return f"moves={self._moves}, turn={self._current_player}"


class _RandomMockPolicy(RolloutPolicy):
    def select_move(self, state: GameState, rng: random.Random) -> int:
        return rng.choice(state.legal_moves())


class _RandomMockAgent(Agent):
    def __init__(self, agent_name: str, fixed_move: int | None = None) -> None:
        self._name = agent_name
        self._fixed_move = fixed_move

    @property
    def name(self) -> str:
        return self._name

    def select_move_with_stats(
        self,
        state: GameState,
        budget: SearchBudget,
        rng: random.Random,
    ) -> SearchStats:
        move = self._fixed_move if self._fixed_move is not None else rng.choice(state.legal_moves())
        sims = budget.sim_budget if budget.sim_budget is not None else 10
        return SearchStats(chosen_move=move, simulations=sims, elapsed_ms=0.5, root_visits=sims)


class TestSearchBudget(unittest.TestCase):
    def test_valid_constructors(self) -> None:
        b1 = SearchBudget.simulations(250)
        self.assertEqual(b1.sim_budget, 250)
        self.assertIsNone(b1.time_budget_ms)

        b2 = SearchBudget.wall_clock(50.0)
        self.assertIsNone(b2.sim_budget)
        self.assertEqual(b2.time_budget_ms, 50.0)

    def test_invalid_budgets_raise(self) -> None:
        with self.assertRaises(ValueError):
            SearchBudget()
        with self.assertRaises(ValueError):
            SearchBudget(sim_budget=0)
        with self.assertRaises(ValueError):
            SearchBudget(time_budget_ms=-5.0)


class TestChromosomeContract(unittest.TestCase):
    def test_feature_and_weight_alignment(self) -> None:
        feats = MoveFeatures(1.0, 2.0, 3.0, 4.0, 5.0)
        chrom = Chromosome.handcrafted()
        self.assertEqual(len(feats.as_tuple()), len(chrom.rollout_weights()))
        self.assertEqual(len(chrom.to_vector()), len(GENE_NAMES))

    def test_clamping_and_roundtrip(self) -> None:
        chrom = Chromosome.from_vector([99.0, -5.0, 5.0, 12.0, 0.5, 1.0, 0.01])
        self.assertEqual(chrom.c, GENE_BOUNDS["c"][1])
        self.assertEqual(chrom.w_win, GENE_BOUNDS["w_win"][0])
        self.assertEqual(chrom.w_three, GENE_BOUNDS["w_three"][1])
        self.assertEqual(chrom.tau, GENE_BOUNDS["tau"][0])

        rebuilt = Chromosome.from_dict(chrom.to_dict())
        self.assertEqual(chrom, rebuilt)

    def test_ablation_invariants(self) -> None:
        rng = random.Random(123)

        ga_c = Chromosome.random(rng, mode=AblationMode.GA_C)
        self.assertFalse(ga_c.uses_heuristic_rollout())
        self.assertEqual(ga_c.rollout_weights(), (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(ga_c.tau, DEFAULT_TAU)

        ga_rollout = Chromosome.random(rng, mode=AblationMode.GA_ROLLOUT)
        self.assertTrue(math.isclose(ga_rollout.c, DEFAULT_C))
        self.assertTrue(ga_rollout.uses_heuristic_rollout())

        ga_full = Chromosome.random(rng, mode=AblationMode.GA_FULL)
        for name, val in zip(GENE_NAMES, ga_full.to_vector()):
            lo, hi = GENE_BOUNDS[name]
            self.assertGreaterEqual(val, lo)
            self.assertLessEqual(val, hi)

    def test_baseline_uses_random_rollout(self) -> None:
        base = Chromosome.baseline()
        self.assertTrue(math.isclose(base.c, DEFAULT_C))
        self.assertFalse(base.uses_heuristic_rollout())


class TestRolloutAndMatchContract(unittest.TestCase):
    def test_rollout_simulate_does_not_mutate_original(self) -> None:
        state = _MockGameState()
        policy = _RandomMockPolicy()
        winner = policy.simulate(state, random.Random(7))
        self.assertIn(winner, (PLAYER_1, PLAYER_2, DRAW))
        self.assertEqual(state.move_count, 0)

    def test_play_match_reproducible_and_collects_stats(self) -> None:
        state = _MockGameState(max_moves=5)
        a1 = _RandomMockAgent("agent_a")
        a2 = _RandomMockAgent("agent_b")
        budget = SearchBudget.simulations(100)

        r1 = play_match(state, a1, a2, budget, budget, seed=42, opening_id="op_01")
        r2 = play_match(state, a1, a2, budget, budget, seed=42, opening_id="op_01")

        self.assertEqual(r1, r2)
        self.assertEqual(state.move_count, 0)
        self.assertEqual(r1.total_moves, 5)
        self.assertEqual(r1.p1_moves, 3)
        self.assertEqual(r1.p2_moves, 2)
        self.assertEqual(r1.p1_avg_sims, 100.0)
        self.assertEqual(r1.p2_avg_sims, 100.0)
        self.assertEqual(r1.score_for(PLAYER_1) + r1.score_for(PLAYER_2), 1.0)

    def test_play_match_rejects_illegal_move(self) -> None:
        state = _MockGameState()
        bad_agent = _RandomMockAgent("bad", fixed_move=99)
        good_agent = _RandomMockAgent("good", fixed_move=0)
        budget = SearchBudget.simulations(10)

        with self.assertRaises(ValueError):
            play_match(state, bad_agent, good_agent, budget, budget, seed=1)


if __name__ == "__main__":
    unittest.main()
