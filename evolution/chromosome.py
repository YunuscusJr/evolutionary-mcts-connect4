"""Evolutionary MCTS için kromozom temsili ve ablasyon modları.

Kromozom vektörü:
    [c, w_win, w_block, w_three, w_two, w_center, tau]
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

DEFAULT_C: float = math.sqrt(2.0)
DEFAULT_TAU: float = 1.0

GENE_NAMES: tuple[str, ...] = (
    "c",
    "w_win",
    "w_block",
    "w_three",
    "w_two",
    "w_center",
    "tau",
)

GENE_BOUNDS: dict[str, tuple[float, float]] = {
    "c": (0.1, 3.0),
    "w_win": (0.0, 10.0),
    "w_block": (0.0, 10.0),
    "w_three": (0.0, 10.0),
    "w_two": (0.0, 10.0),
    "w_center": (0.0, 10.0),
    "tau": (0.1, 5.0),
}


class AblationMode(str, Enum):
    """Evrimsel bileşenlerin etkisini izole etmek için ablasyon modları."""

    GA_C = "ga_c"              # Yalnızca UCT C katsayısı evrimleşir (rastgele rollout)
    GA_ROLLOUT = "ga_rollout"  # C = sqrt(2) sabit; yalnızca rollout ağırlıkları + tau evrimleşir
    GA_FULL = "ga_full"        # C + rollout ağırlıkları + tau birlikte evrimleşir


def _clamp_gene(name: str, value: float) -> float:
    low, high = GENE_BOUNDS[name]
    return max(low, min(high, float(value)))


@dataclass(frozen=True, slots=True)
class Chromosome:
    """MCTS seçim (C) ve rollout politikası (ağırlıklar + sıcaklık) parametreleri."""

    c: float
    w_win: float
    w_block: float
    w_three: float
    w_two: float
    w_center: float
    tau: float = DEFAULT_TAU

    def rollout_weights(self) -> tuple[float, float, float, float, float]:
        """`MoveFeatures.as_tuple()` ile aynı sırada 5 rollout ağırlığını döndürür."""
        return (self.w_win, self.w_block, self.w_three, self.w_two, self.w_center)

    def uses_heuristic_rollout(self) -> bool:
        """En az bir rollout ağırlığı sıfırdan büyükse True döndürür."""
        return any(w > 0.0 for w in self.rollout_weights())

    def to_vector(self) -> list[float]:
        return [
            self.c,
            self.w_win,
            self.w_block,
            self.w_three,
            self.w_two,
            self.w_center,
            self.tau,
        ]

    def clamp(self) -> Chromosome:
        """Tüm genleri tanımlı `GENE_BOUNDS` sınırlarına kırpar."""
        return Chromosome(
            c=_clamp_gene("c", self.c),
            w_win=_clamp_gene("w_win", self.w_win),
            w_block=_clamp_gene("w_block", self.w_block),
            w_three=_clamp_gene("w_three", self.w_three),
            w_two=_clamp_gene("w_two", self.w_two),
            w_center=_clamp_gene("w_center", self.w_center),
            tau=_clamp_gene("tau", self.tau),
        )

    def apply_ablation(self, mode: AblationMode) -> Chromosome:
        """Verilen ablasyon moduna göre sabitlenmesi gereken genleri uygular."""
        clamped = self.clamp()
        if mode is AblationMode.GA_C:
            return Chromosome(
                c=clamped.c,
                w_win=0.0,
                w_block=0.0,
                w_three=0.0,
                w_two=0.0,
                w_center=0.0,
                tau=DEFAULT_TAU,
            )
        if mode is AblationMode.GA_ROLLOUT:
            return Chromosome(
                c=DEFAULT_C,
                w_win=clamped.w_win,
                w_block=clamped.w_block,
                w_three=clamped.w_three,
                w_two=clamped.w_two,
                w_center=clamped.w_center,
                tau=clamped.tau,
            )
        return clamped

    def to_dict(self) -> dict[str, float]:
        return dict(zip(GENE_NAMES, self.to_vector()))

    @classmethod
    def from_vector(
        cls,
        values: Sequence[float],
        mode: AblationMode = AblationMode.GA_FULL,
    ) -> Chromosome:
        if len(values) != len(GENE_NAMES):
            raise ValueError(f"Kromozom {len(GENE_NAMES)} gen bekler, verilen: {len(values)}")
        raw = cls(*(float(v) for v in values))
        return raw.apply_ablation(mode)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, float],
        mode: AblationMode = AblationMode.GA_FULL,
    ) -> Chromosome:
        missing = [name for name in GENE_NAMES if name not in data]
        if missing:
            raise ValueError(f"Eksik gen alanları: {missing}")
        return cls.from_vector([data[name] for name in GENE_NAMES], mode=mode)

    @classmethod
    def random(
        cls,
        rng: random.Random,
        mode: AblationMode = AblationMode.GA_FULL,
    ) -> Chromosome:
        """Verilen `rng` ve ablasyon moduna uygun rastgele kromozom üretir."""
        values = [rng.uniform(*GENE_BOUNDS[name]) for name in GENE_NAMES]
        return cls.from_vector(values, mode=mode)

    @classmethod
    def baseline(cls) -> Chromosome:
        """Standart MCTS (C = sqrt(2), rastgele rollout)."""
        return cls(
            c=DEFAULT_C,
            w_win=0.0,
            w_block=0.0,
            w_three=0.0,
            w_two=0.0,
            w_center=0.0,
            tau=DEFAULT_TAU,
        )

    @classmethod
    def handcrafted(cls) -> Chromosome:
        """El yapımı (handcrafted) Connect Four sezgisel MCTS kontrol kromozomu."""
        return cls(
            c=DEFAULT_C,
            w_win=10.0,
            w_block=8.0,
            w_three=2.0,
            w_two=0.5,
            w_center=0.5,
            tau=0.5,
        )
