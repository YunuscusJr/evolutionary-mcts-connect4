"""Aşama 1 birim testleri: Bitboard Connect Four, özellik çıkarıcı ve açılış üretici."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from env.base import DRAW, PLAYER_1, PLAYER_2
from env.connect_four import ConnectFourState, has_won_bitboard
from env.features import WINDOWS_BY_BIT_INDEX, ConnectFourFeatureExtractor
from env.openings import generate_openings, load_openings, save_openings
from evolution.chromosome import Chromosome


class TestConnectFourState(unittest.TestCase):
    def test_initial_state(self) -> None:
        state = ConnectFourState()
        self.assertEqual(state.current_player, PLAYER_1)
        self.assertEqual(state.move_count, 0)
        self.assertEqual(state.legal_moves(), [0, 1, 2, 3, 4, 5, 6])
        self.assertFalse(state.is_terminal())
        self.assertIsNone(state.winner())

    def test_vertical_win_player1(self) -> None:
        state = ConnectFourState.from_moves([0, 1, 0, 1, 0, 1, 0])
        self.assertTrue(state.is_terminal())
        self.assertEqual(state.winner(), PLAYER_1)
        self.assertEqual(state.legal_moves(), [])

    def test_horizontal_win_player2(self) -> None:
        # P1 üst üste 0'a oynarken P2 satır 0'da 1-2-3-4 sütunlarını tamamlar
        state = ConnectFourState.from_moves([0, 1, 0, 2, 0, 3, 6, 4])
        self.assertTrue(state.is_terminal())
        self.assertEqual(state.winner(), PLAYER_2)

    def test_positive_diagonal_win(self) -> None:
        # P1: (0,0), (1,1), (2,2), (3,3)
        moves = [
            0,  # P1 (0,0)
            1,  # P2 (1,0)
            1,  # P1 (1,1)
            2,  # P2 (2,0)
            2,  # P1 (2,1)
            3,  # P2 (3,0)
            2,  # P1 (2,2)
            3,  # P2 (3,1)
            3,  # P1 (3,2)
            6,  # P2 (6,0)
            3,  # P1 (3,3) -> çapraz /
        ]
        state = ConnectFourState.from_moves(moves)
        self.assertTrue(state.is_terminal())
        self.assertEqual(state.winner(), PLAYER_1)

    def test_negative_diagonal_win(self) -> None:
        # P1: (3,0), (2,1), (1,2), (0,3)
        moves = [
            3,  # P1 (3,0)
            2,  # P2 (2,0)
            2,  # P1 (2,1)
            1,  # P2 (1,0)
            1,  # P1 (1,1)
            0,  # P2 (0,0)
            1,  # P1 (1,2)
            0,  # P2 (0,1)
            0,  # P1 (0,2)
            6,  # P2 (6,0)
            0,  # P1 (0,3) -> çapraz \
        ]
        state = ConnectFourState.from_moves(moves)
        self.assertTrue(state.is_terminal())
        self.assertEqual(state.winner(), PLAYER_1)

    def test_sentinel_bits_prevent_column_wraparound(self) -> None:
        # Sütun 0'ın üst 2 hücresi (bit 4, 5) + Sütun 1'in alt 2 hücresi (bit 7, 8)
        # Sentinel bit 6 boş olduğu için dikey kaydırma bunları 4'lü saymamalı.
        bb = (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8)
        self.assertFalse(has_won_bitboard(bb))

        # Sütun 0 satır 5 (bit 5) + bit 11, 17, 23 (negatif çapraz gibi görünen sarmalanma)
        bb_diag = (1 << 5) | (1 << 11) | (1 << 17) | (1 << 23)
        # Gerçekte bunlar (0,5), (1,4), (2,3), (3,2) -> geçerli çaprazdır!
        self.assertTrue(has_won_bitboard(bb_diag))

        # Geçersiz sarmalanma: (0,0)=0, (0,6)=sentinel, (1,5)=12, (2,4)=18, (3,3)=24
        bb_wrap = (1 << 0) | (1 << 12) | (1 << 18) | (1 << 24)
        self.assertFalse(has_won_bitboard(bb_wrap))

    def test_full_board_draw(self) -> None:
        # 2'li blok örüntüsü (hiçbir yönde 4'lü oluşturmadan 42 taşı doldurur)
        row_even = [0, 2, 1, 3, 4, 6, 5]
        row_odd = [0, 2, 1, 3, 4, 6, 5]
        moves = (row_even + row_odd) * 3
        self.assertEqual(len(moves), 42)

        state = ConnectFourState.from_moves(moves)
        self.assertTrue(state.is_terminal())
        self.assertEqual(state.winner(), DRAW)
        self.assertEqual(state.move_count, 42)
        self.assertEqual(state.legal_moves(), [])

    def test_illegal_moves_raise(self) -> None:
        state = ConnectFourState()
        with self.assertRaises(ValueError):
            state.apply_move(-1)
        with self.assertRaises(ValueError):
            state.apply_move(7)

        # Sütun 0'ı doldur (6 taş — P1/P2 dönüşümlü olduğu için kazanan çıkmaz)
        for _ in range(6):
            state.apply_move(0)
        self.assertNotIn(0, state.legal_moves())
        with self.assertRaises(ValueError):
            state.apply_move(0)

        # Terminal durumda yeni hamle yasak
        won = ConnectFourState.from_moves([0, 1, 0, 1, 0, 1, 0])
        with self.assertRaises(ValueError):
            won.apply_move(2)

    def test_clone_isolation_and_state_key(self) -> None:
        original = ConnectFourState.from_moves([3, 3, 2])
        cloned = original.clone()
        self.assertEqual(original.state_key(), cloned.state_key())
        self.assertEqual(original, cloned)

        cloned.apply_move(4)
        self.assertEqual(original.move_count, 3)
        self.assertEqual(cloned.move_count, 4)
        self.assertNotEqual(original.state_key(), cloned.state_key())
        self.assertIn("0 1 2 3 4 5 6", original.render())


class TestConnectFourFeatureExtractor(unittest.TestCase):
    def setUp(self) -> None:
        self.extractor = ConnectFourFeatureExtractor()

    def test_total_unique_windows_is_69(self) -> None:
        unique_windows = {w for group in WINDOWS_BY_BIT_INDEX for w in group}
        self.assertEqual(len(unique_windows), 69)

    def test_immediate_win_and_block(self) -> None:
        # P1: 0, 1, 2 (sütun 3 anında kazanır)
        # P2: 4, 5, 6 (sütun 3 aynı zamanda P2'nin tehdidini de bloklar!)
        state = ConnectFourState.from_moves([0, 4, 1, 5, 2, 6])
        feats = self.extractor.extract(state, 3)
        self.assertEqual(feats.f_win, 1.0)
        self.assertEqual(feats.f_block, 1.0)
        self.assertEqual(feats.f_center, 1.0)

        # Sadece blok (P1 henüz kazanamıyor ama P2 sütun 3'te kazanmak üzere)
        block_state = ConnectFourState.from_moves([0, 4, 0, 5, 1, 6])
        block_feats = self.extractor.extract(block_state, 3)
        self.assertEqual(block_feats.f_win, 0.0)
        self.assertEqual(block_feats.f_block, 1.0)

    def test_open_three_and_two_ignore_blocked_windows(self) -> None:
        # P1: sütun 1 ve 2 (satır 0). P2: sütun 0 (satır 0) ve sütun 6 (satır 0).
        # Sütun 3'e oynandığında:
        # - (0,1,2,3) penceresi P2 tarafından engellendi -> sayılmaz
        # - (1,2,3,4) penceresi açık 3'lü olur -> f_three += 1
        # - (2,3,4,5) penceresi açık 2'li olur -> f_two += 1
        state = ConnectFourState.from_moves([1, 0, 2, 6])
        feats = self.extractor.extract(state, 3)
        self.assertEqual(feats.f_win, 0.0)
        self.assertEqual(feats.f_block, 0.0)
        self.assertEqual(feats.f_three, 1.0)
        self.assertGreaterEqual(feats.f_two, 1.0)

    def test_center_scores_and_scoring_consistency(self) -> None:
        state = ConnectFourState()
        all_feats = self.extractor.extract_all(state)
        self.assertEqual(all_feats[3].f_center, 1.0)
        self.assertEqual(all_feats[0].f_center, 0.0)
        self.assertEqual(all_feats[6].f_center, 0.0)
        self.assertAlmostEqual(all_feats[2].f_center, all_feats[4].f_center)

        weights = Chromosome.handcrafted().rollout_weights()
        scored = dict(self.extractor.score_legal_moves(state, weights))
        for col, feat in all_feats.items():
            expected = sum(w * f for w, f in zip(weights, feat.as_tuple()))
            self.assertAlmostEqual(scored[col], expected)


class TestOpenings(unittest.TestCase):
    def test_disjoint_deterministic_openings(self) -> None:
        train1, test1 = generate_openings(train_count=20, test_count=40, min_plies=2, max_plies=4, seed=42)
        train2, test2 = generate_openings(train_count=20, test_count=40, min_plies=2, max_plies=4, seed=42)

        self.assertEqual(train1, train2)
        self.assertEqual(test1, test2)
        self.assertEqual(len(train1), 20)
        self.assertEqual(len(test1), 40)

        train_keys = set()
        for op in train1:
            s = op.to_state()
            self.assertFalse(s.is_terminal())
            self.assertGreaterEqual(s.move_count, 2)
            self.assertLessEqual(s.move_count, 4)
            train_keys.add(s.state_key())

        test_keys = set()
        for op in test1:
            s = op.to_state()
            self.assertFalse(s.is_terminal())
            self.assertGreaterEqual(s.move_count, 2)
            self.assertLessEqual(s.move_count, 4)
            test_keys.add(s.state_key())

        self.assertEqual(len(train_keys), 20)
        self.assertEqual(len(test_keys), 40)
        self.assertTrue(train_keys.isdisjoint(test_keys))

    def test_save_and_load_roundtrip(self) -> None:
        train, test = generate_openings(train_count=5, test_count=10, seed=7)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "openings.json"
            save_openings(path, train, test)
            loaded_train, loaded_test = load_openings(path)
            self.assertEqual(train, loaded_train)
            self.assertEqual(test, loaded_test)


if __name__ == "__main__":
    unittest.main()
