"""Bitboard tabanlı hızlı Connect Four hamle özellik çıkarıcısı.

Her aday hamle için 5 temel özellik hesaplanır (`MoveFeatures`):
    1. `f_win`: Hamle anında 4'lü tamamlayıp kazandırıyor mu? (0.0 veya 1.0)
    2. `f_block`: Hamle rakibin anında kazanma tehdidini engelliyor mu? (0.0 veya 1.0)
    3. `f_three`: Hamle oyuncuya kaç yeni açık 3'lü pencere oluşturuyor?
    4. `f_two`: Hamle oyuncuya kaç yeni açık 2'li pencere oluşturuyor?
    5. `f_center`: Sütunun merkeze yakınlık skoru [0.0, 1.0] (sütun 3 -> 1.0).

Tüm hesaplamalar önceden üretilmiş 69 kazanma penceresi ve C-seviyesi
`int.bit_count()` ile tahta kopyalamadan yapılır.
"""

from __future__ import annotations

from collections.abc import Sequence

from env.base import PLAYER_1, PLAYER_2, FeatureExtractor, GameState, MoveFeatures
from env.connect_four import BOTTOM_MASKS, COL_MASKS, COLS, ROWS, STRIDE, ConnectFourState

CENTER_SCORES: tuple[float, ...] = tuple(
    1.0 - abs(col - (COLS - 1) / 2.0) / ((COLS - 1) / 2.0) for col in range(COLS)
)


def _build_windows_by_bit_index() -> tuple[tuple[int, ...], ...]:
    """6×7 tahtadaki 69 adet 4'lü pencereyi hücre bit indeksine göre indeksler."""
    windows: list[int] = []

    # Yatay pencereler (6 satır × 4 başlangıç sütunu = 24)
    for row in range(ROWS):
        for col in range(COLS - 3):
            mask = 0
            for k in range(4):
                mask |= 1 << ((col + k) * STRIDE + row)
            windows.append(mask)

    # Dikey pencereler (7 sütun × 3 başlangıç satırı = 21)
    for col in range(COLS):
        for row in range(ROWS - 3):
            mask = 0
            for k in range(4):
                mask |= 1 << (col * STRIDE + row + k)
            windows.append(mask)

    # Pozitif çapraz / pencereler (4 × 3 = 12)
    for col in range(COLS - 3):
        for row in range(ROWS - 3):
            mask = 0
            for k in range(4):
                mask |= 1 << ((col + k) * STRIDE + (row + k))
            windows.append(mask)

    # Negatif çapraz \ pencereler (4 × 3 = 12)
    for col in range(COLS - 3):
        for row in range(3, ROWS):
            mask = 0
            for k in range(4):
                mask |= 1 << ((col + k) * STRIDE + (row - k))
            windows.append(mask)

    by_bit: list[list[int]] = [[] for _ in range(COLS * STRIDE)]
    for mask in windows:
        m = mask
        while m:
            lsb = m & -m
            by_bit[lsb.bit_length() - 1].append(mask)
            m ^= lsb

    return tuple(tuple(lst) for lst in by_bit)


WINDOWS_BY_BIT_INDEX: tuple[tuple[int, ...], ...] = _build_windows_by_bit_index()


def _extract_raw_from_bitboards(
    me: int,
    opp: int,
    total_mask: int,
    col: int,
) -> tuple[float, float, float, float, float]:
    """Saf bitboard değerlerinden 5 hamle özelliğini nesne ayırmadan hesaplar."""
    move_bit = (total_mask + BOTTOM_MASKS[col]) & COL_MASKS[col]
    if move_bit == 0:
        raise ValueError(f"Sütun {col} dolu olduğu için özellik çıkarılamaz.")

    bit_index = move_bit.bit_length() - 1
    f_win = 0.0
    f_block = 0.0
    three_count = 0
    two_count = 0

    for win_mask in WINDOWS_BY_BIT_INDEX[bit_index]:
        opp_bits = win_mask & opp
        if opp_bits == 0:
            my_cnt = (win_mask & me).bit_count()
            if my_cnt == 3:
                f_win = 1.0
            elif my_cnt == 2:
                three_count += 1
            elif my_cnt == 1:
                two_count += 1
        elif (win_mask & me) == 0:
            if opp_bits.bit_count() == 3:
                f_block = 1.0

    return (f_win, f_block, float(three_count), float(two_count), CENTER_SCORES[col])


class ConnectFourFeatureExtractor(FeatureExtractor):
    """Connect Four bitboard durumları için hızlı `FeatureExtractor` uygulaması."""

    def extract(self, state: GameState, col: int) -> MoveFeatures:
        if not isinstance(state, ConnectFourState):
            raise TypeError(f"ConnectFourState bekleniyor, verilen: {type(state).__name__}")
        if state.is_terminal():
            raise ValueError("Bitmiş bir durum için hamle özelliği çıkarılamaz.")
        if not 0 <= col < COLS:
            raise ValueError(f"Geçersiz sütun indeksi: {col}")

        me_player = state.current_player
        opp_player = PLAYER_2 if me_player == PLAYER_1 else PLAYER_1
        raw = _extract_raw_from_bitboards(
            me=state.player_mask(me_player),
            opp=state.player_mask(opp_player),
            total_mask=state.total_mask,
            col=col,
        )
        return MoveFeatures(*raw)

    def extract_all(self, state: GameState) -> dict[int, MoveFeatures]:
        if not isinstance(state, ConnectFourState):
            raise TypeError(f"ConnectFourState bekleniyor, verilen: {type(state).__name__}")
        if state.is_terminal():
            return {}

        me_player = state.current_player
        opp_player = PLAYER_2 if me_player == PLAYER_1 else PLAYER_1
        me = state.player_mask(me_player)
        opp = state.player_mask(opp_player)
        total = state.total_mask

        features: dict[int, MoveFeatures] = {}
        for col in state.legal_moves():
            features[col] = MoveFeatures(*_extract_raw_from_bitboards(me, opp, total, col))
        return features

    def score_legal_moves(
        self,
        state: ConnectFourState,
        weights: Sequence[float],
    ) -> list[tuple[int, float]]:
        """Rollout hızı için tüm yasal hamleleri doğrudan ağırlıklı skorla döndürür."""
        if len(weights) != 5:
            raise ValueError(f"5 rollout ağırlığı bekleniyor, verilen: {len(weights)}")
        if state.is_terminal():
            return []

        w_win, w_block, w_three, w_two, w_center = weights
        me_player = state.current_player
        opp_player = PLAYER_2 if me_player == PLAYER_1 else PLAYER_1
        me = state.player_mask(me_player)
        opp = state.player_mask(opp_player)
        total = state.total_mask

        scored: list[tuple[int, float]] = []
        for col in range(COLS):
            move_bit = (total + BOTTOM_MASKS[col]) & COL_MASKS[col]
            if move_bit == 0:
                continue
            f_win, f_block, f_three, f_two, f_center = _extract_raw_from_bitboards(
                me, opp, total, col
            )
            score = (
                w_win * f_win
                + w_block * f_block
                + w_three * f_three
                + w_two * f_two
                + w_center * f_center
            )
            scored.append((col, score))
        return scored
