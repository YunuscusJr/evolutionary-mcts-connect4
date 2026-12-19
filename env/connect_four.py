"""6x7 Connect Four için 64-bit bitboard tabanlı hızlı oyun motoru.

Bit yerleşimi (sütun başına 6 oynanabilir satır + 1 koruyucu/sentinel bit = 7 bit):

    satır 5:  5  12  19  26  33  40  47
    satır 4:  4  11  18  25  32  39  46
    satır 3:  3  10  17  24  31  38  45
    satır 2:  2   9  16  23  30  37  44
    satır 1:  1   8  15  22  29  36  43
    satır 0:  0   7  14  21  28  35  42
    sütun:    0   1   2   3   4   5   6

Sentinel bitleri (6, 13, 20, 27, 34, 41, 48) her zaman 0 kalır; böylece
yatay, dikey ve çapraz bit kaydırmaları asla komşu sütuna taşmaz.
"""

from __future__ import annotations

from collections.abc import Sequence

from env.base import DRAW, PLAYER_1, PLAYER_2, GameState

ROWS: int = 6
COLS: int = 7
STRIDE: int = ROWS + 1  # 7 (6 satır + 1 sentinel bit)
MAX_MOVES: int = ROWS * COLS  # 42

BOTTOM_MASKS: tuple[int, ...] = tuple(1 << (col * STRIDE) for col in range(COLS))
TOP_MASKS: tuple[int, ...] = tuple(1 << (col * STRIDE + ROWS - 1) for col in range(COLS))
COL_MASKS: tuple[int, ...] = tuple(((1 << ROWS) - 1) << (col * STRIDE) for col in range(COLS))
BOARD_MASK: int = sum(COL_MASKS)


def has_won_bitboard(bitboard: int) -> bool:
    """Verilen oyuncu bitboard'ında 4'lü dizilim olup olmadığını O(1) sürede kontrol eder."""
    # Dikey (+1)
    m = bitboard & (bitboard >> 1)
    if m & (m >> 2):
        return True
    # Yatay (+7)
    m = bitboard & (bitboard >> STRIDE)
    if m & (m >> (2 * STRIDE)):
        return True
    # Pozitif çapraz / (+8)
    m = bitboard & (bitboard >> (STRIDE + 1))
    if m & (m >> (2 * (STRIDE + 1))):
        return True
    # Negatif çapraz \ (+6)
    m = bitboard & (bitboard >> (STRIDE - 1))
    if m & (m >> (2 * (STRIDE - 1))):
        return True
    return False


class ConnectFourState(GameState):
    """Bitboard tabanlı 6×7 Connect Four durumu (`GameState` uygulaması)."""

    ROWS: int = ROWS
    COLS: int = COLS

    __slots__ = (
        "_p1_mask",
        "_p2_mask",
        "_total_mask",
        "_current_player",
        "_move_count",
        "_winner",
    )

    def __init__(
        self,
        p1_mask: int = 0,
        p2_mask: int = 0,
        current_player: int = PLAYER_1,
        move_count: int = 0,
        winner: int | None = None,
    ) -> None:
        self._p1_mask: int = p1_mask
        self._p2_mask: int = p2_mask
        self._total_mask: int = p1_mask | p2_mask
        self._current_player: int = current_player
        self._move_count: int = move_count
        self._winner: int | None = winner

    @classmethod
    def from_moves(cls, moves: Sequence[int]) -> ConnectFourState:
        """Verilen hamle dizisini sırayla uygulayarak yeni bir tahta oluşturur."""
        state = cls()
        for col in moves:
            state.apply_move(col)
        return state

    @property
    def current_player(self) -> int:
        return self._current_player

    @property
    def move_count(self) -> int:
        return self._move_count

    @property
    def total_mask(self) -> int:
        """İki oyuncunun toplam taş bitboard'ı."""
        return self._total_mask

    def player_mask(self, player: int) -> int:
        """İstenen oyuncunun (`PLAYER_1` veya `PLAYER_2`) taş bitboard'ını döndürür."""
        if player == PLAYER_1:
            return self._p1_mask
        if player == PLAYER_2:
            return self._p2_mask
        raise ValueError(f"Geçersiz oyuncu kimliği: {player}")

    def bit_for_move(self, col: int) -> int:
        """`col` sütununa taş bırakıldığında dolacak hücrenin tekil bit maskesini döndürür.

        Sütun doluysa `0` döndürür.
        """
        if not 0 <= col < COLS:
            raise ValueError(f"Geçersiz sütun indeksi: {col} (0..{COLS - 1} olmalı)")
        return (self._total_mask + BOTTOM_MASKS[col]) & COL_MASKS[col]

    def can_play(self, col: int) -> bool:
        """Oyun bitmemişse ve `col` sütunu dolu değilse `True` döndürür."""
        return (
            self._winner is None
            and 0 <= col < COLS
            and (self._total_mask & TOP_MASKS[col]) == 0
        )

    def legal_moves(self) -> list[int]:
        if self._winner is not None:
            return []
        total = self._total_mask
        return [col for col in range(COLS) if (total & TOP_MASKS[col]) == 0]

    def apply_move(self, col: int) -> None:
        if self._winner is not None:
            raise ValueError("Bitmiş bir oyuna yeni hamle yapılamaz.")
        if not 0 <= col < COLS:
            raise ValueError(f"Geçersiz sütun indeksi: {col} (0..{COLS - 1} olmalı)")

        move_bit = (self._total_mask + BOTTOM_MASKS[col]) & COL_MASKS[col]
        if move_bit == 0:
            raise ValueError(f"Sütun {col} tamamen dolu.")

        self._total_mask |= move_bit
        self._move_count += 1

        if self._current_player == PLAYER_1:
            self._p1_mask |= move_bit
            if has_won_bitboard(self._p1_mask):
                self._winner = PLAYER_1
            elif self._move_count >= MAX_MOVES:
                self._winner = DRAW
            self._current_player = PLAYER_2
        else:
            self._p2_mask |= move_bit
            if has_won_bitboard(self._p2_mask):
                self._winner = PLAYER_2
            elif self._move_count >= MAX_MOVES:
                self._winner = DRAW
            self._current_player = PLAYER_1

    def clone(self) -> ConnectFourState:
        return ConnectFourState(
            p1_mask=self._p1_mask,
            p2_mask=self._p2_mask,
            current_player=self._current_player,
            move_count=self._move_count,
            winner=self._winner,
        )

    def is_terminal(self) -> bool:
        return self._winner is not None

    def winner(self) -> int | None:
        return self._winner

    def state_key(self) -> tuple[int, int, int]:
        return (self._p1_mask, self._p2_mask, self._current_player)

    def cell_at(self, row: int, col: int) -> int:
        """Belirtilen `(row, col)` hücresindeki oyuncuyu (`0`, `PLAYER_1`, `PLAYER_2`) döndürür."""
        if not (0 <= row < ROWS and 0 <= col < COLS):
            raise ValueError(f"Geçersiz hücre koordinatı: ({row}, {col})")
        bit = 1 << (col * STRIDE + row)
        if self._p1_mask & bit:
            return PLAYER_1
        if self._p2_mask & bit:
            return PLAYER_2
        return 0

    def render(self) -> str:
        symbols = {0: ".", PLAYER_1: "X", PLAYER_2: "O"}
        lines: list[str] = []
        for row in range(ROWS - 1, -1, -1):
            row_cells = [symbols[self.cell_at(row, col)] for col in range(COLS)]
            lines.append("| " + " ".join(row_cells) + " |")
        lines.append("+-" + "--" * COLS + "+")
        lines.append("  " + " ".join(str(c) for c in range(COLS)))
        return "\n".join(lines)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ConnectFourState):
            return NotImplemented
        return self.state_key() == other.state_key()

    def __repr__(self) -> str:
        return (
            f"ConnectFourState(move_count={self._move_count}, "
            f"current_player={self._current_player}, winner={self._winner})"
        )
