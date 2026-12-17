"""Oyun ortamı ve özellik çıkarıcı için ortak arayüz (Aşama 0 sözleşmesi)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable
from dataclasses import dataclass

PLAYER_1: int = 1
PLAYER_2: int = 2
DRAW: int = 0


@dataclass(frozen=True, slots=True)
class MoveFeatures:
    """Connect Four aday hamlesi için 5 temel sezgisel özellik.

    Alan sırası, `Chromosome.rollout_weights()` sırasıyla birebir eşleşir:
    `(f_win, f_block, f_three, f_two, f_center)`.
    """

    f_win: float
    f_block: float
    f_three: float
    f_two: float
    f_center: float

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return (self.f_win, self.f_block, self.f_three, self.f_two, self.f_center)


class GameState(ABC):
    """MCTS, GA ve ajanların ortak kullandığı soyut oyun durumu arayüzü.

    Üye 1, Connect Four bitboard motorunu bu arayüzü uygulayarak geliştirir.
    Üye 2, evrimsel algoritma ve deney kodlarını yalnızca bu sözleşmeye bağlı yazar.
    """

    ROWS: int = 6
    COLS: int = 7

    @property
    @abstractmethod
    def current_player(self) -> int:
        """Hamle sırasındaki oyuncu (`PLAYER_1` veya `PLAYER_2`)."""

    @property
    @abstractmethod
    def move_count(self) -> int:
        """Şimdiye kadar oynanan toplam hamle sayısı."""

    @abstractmethod
    def legal_moves(self) -> list[int]:
        """Oynanabilir sütun indekslerinin listesi (0..COLS-1)."""

    @abstractmethod
    def apply_move(self, col: int) -> None:
        """Verilen sütuna hamleyi yerinde (in-place) uygular.

        Geçersiz sütun veya bitmiş oyun durumunda `ValueError` fırlatmalıdır.
        """

    @abstractmethod
    def clone(self) -> GameState:
        """Mevcut durumun bağımsız (izole) bir kopyasını döndürür."""

    @abstractmethod
    def is_terminal(self) -> bool:
        """Oyun bittiyse (kazanan varsa veya tahta doluysa) `True` döndürür."""

    @abstractmethod
    def winner(self) -> int | None:
        """Kazananı döndürür: `PLAYER_1`, `PLAYER_2`, `DRAW` (beraberlik) veya `None` (devam ediyor)."""

    @abstractmethod
    def state_key(self) -> Hashable:
        """Durumu benzersiz temsil eden hash'lenebilir anahtar (ör. bitboard çifti)."""

    @abstractmethod
    def render(self) -> str:
        """Tahtayı okunabilir metin olarak döndürür."""


class FeatureExtractor(ABC):
    """Connect Four hamleleri için özellik çıkarıcı sözleşmesi."""

    @abstractmethod
    def extract(self, state: GameState, col: int) -> MoveFeatures:
        """Verilen durumdaki `col` hamlesinin 5 özelliğini döndürür."""

    def extract_all(self, state: GameState) -> dict[int, MoveFeatures]:
        """Tüm yasal hamlelerin özelliklerini döndürür (hız için override edilebilir)."""
        return {col: self.extract(state, col) for col in state.legal_moves()}
