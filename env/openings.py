"""Eğitim (train) ve ayrılmış test (held-out) açılış pozisyonları üreticisi."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from env.connect_four import ConnectFourState


@dataclass(frozen=True, slots=True)
class Opening:
    """Belirli bir hamle dizisiyle tanımlanan Connect Four açılış pozisyonu."""

    opening_id: str
    moves: tuple[int, ...]

    def to_state(self) -> ConnectFourState:
        """Bu açılış pozisyonundan taze bir `ConnectFourState` üretir."""
        return ConnectFourState.from_moves(self.moves)

    def to_dict(self) -> dict[str, object]:
        return {
            "opening_id": self.opening_id,
            "moves": list(self.moves),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Opening:
        opening_id = str(data["opening_id"])
        raw_moves = data["moves"]
        if not isinstance(raw_moves, list):
            raise ValueError("Opening 'moves' alanı liste olmalıdır.")
        return cls(opening_id=opening_id, moves=tuple(int(m) for m in raw_moves))


def generate_openings(
    train_count: int = 20,
    test_count: int = 40,
    min_plies: int = 2,
    max_plies: int = 4,
    seed: int = 42,
) -> tuple[list[Opening], list[Opening]]:
    """Kesin olarak ayrık (disjoint) eğitim ve held-out test açılış setleri üretir.

    Tüm pozisyonlar benzersiz tahta durumuna (`state_key`) sahiptir ve
    bitmemiş (*non-terminal*) durumdadır.
    """
    if train_count < 0 or test_count < 0:
        raise ValueError("train_count ve test_count negatif olamaz.")
    if min_plies < 1 or max_plies < min_plies:
        raise ValueError("Geçersiz ply aralığı: 1 <= min_plies <= max_plies olmalıdır.")

    total_needed = train_count + test_count
    rng = random.Random(seed)
    seen_keys: set[tuple[int, int, int]] = set()
    collected_moves: list[tuple[int, ...]] = []

    max_attempts = max(1000, total_needed * 100)
    attempts = 0

    while len(collected_moves) < total_needed and attempts < max_attempts:
        attempts += 1
        plies = rng.randint(min_plies, max_plies)
        state = ConnectFourState()
        moves: list[int] = []
        valid = True

        for _ in range(plies):
            legal = state.legal_moves()
            if not legal:
                valid = False
                break
            col = rng.choice(legal)
            state.apply_move(col)
            moves.append(col)
            if state.is_terminal():
                valid = False
                break

        if not valid:
            continue

        key = state.state_key()
        if key in seen_keys:
            continue

        seen_keys.add(key)
        collected_moves.append(tuple(moves))

    if len(collected_moves) < total_needed:
        raise RuntimeError(
            f"İstenen {total_needed} benzersiz açılış üretilemedi "
            f"(üretilen: {len(collected_moves)}, aralık: {min_plies}..{max_plies})."
        )

    train_openings = [
        Opening(opening_id=f"train_{i:03d}", moves=moves)
        for i, moves in enumerate(collected_moves[:train_count])
    ]
    test_openings = [
        Opening(opening_id=f"test_{i:03d}", moves=moves)
        for i, moves in enumerate(collected_moves[train_count:])
    ]
    return train_openings, test_openings


def save_openings(
    path: str | Path,
    train_openings: list[Opening],
    test_openings: list[Opening],
) -> None:
    """Eğitim ve test açılış setlerini JSON dosyasına kaydeder."""
    payload = {
        "train": [op.to_dict() for op in train_openings],
        "test": [op.to_dict() for op in test_openings],
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_openings(path: str | Path) -> tuple[list[Opening], list[Opening]]:
    """JSON dosyasından eğitim ve test açılış setlerini yükler."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    train_openings = [Opening.from_dict(item) for item in data["train"]]
    test_openings = [Opening.from_dict(item) for item in data["test"]]
    return train_openings, test_openings
