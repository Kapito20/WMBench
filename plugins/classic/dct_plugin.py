"""
Algorytm: Chang-DCT-2007 (ukrywanie w ciągach zer skwantowanych współczynników DCT).
Źródło naukowe: C.-C. Chang, C.-C. Lin, C.-S. Tseng, W.-L. Tai, "Reversible hiding in
DCT-based compressed images", Information Sciences 177 (2007) 2768–2786,
DOI: 10.1016/j.ins.2007.02.019.
Domena: DCT (blokowa 8x8 kanału Y).
Typ ekstrakcji: Blind.

Opis działania i mapowanie pseudokodu:
- Krok 1 (Pre-processing): podział Y na 64 × 64 bloki 8x8, kolejność bloków z permutacji
  ``seed`` → ``_split_blocks``, ``_block_order``; równanie (1), 2-D DCT → ``_forward_dct``.
- Krok 2 (kwantyzacja): tablica z rys. 2 przemnożona przez ``quant_scale`` (§3.4, rys. 9)
  → ``_set_steps``, ``_quantize``.
- Krok 3 (zbiory R_i, rys. 4): przekątne równoległe do głównej, od najwyższej częstotliwości
  do niższych, bez DC; R1: (7,7)…(1,1), R2: (7,6)…(1,0), R3: (6,7)…(0,1), …, R9: (3,7)…(0,4)
  → ``_diagonal_set_positions``. Długość ciągu zer b_i od najwyższej częstotliwości
  → ``_leading_zero_run``; z_{i,1} = r_{i,b}, z_{i,2} = r_{i,b-1}.
- Krok 4 (warunki niejednoznaczne, §3.1.1–3.1.3): równanie (4) – warunek A, (5) – warunek B,
  (6) – warunek C → ``_eliminate_ambiguity``, ``_increase_magnitude``.
- Krok 5 (Embedding, przypadek 1, równanie (3)): dla b_i ≥ 2 z_{i,2} = 0 dla bitu 0 albo
  losowo ±1 dla bitu 1 → ``_embed_set_bit``; zbiór z b_i < 2 (przypadek 2) nie niesie bitu.
- Krok 6 (Post-processing): dekwantyzacja, IDCT, kompensacja obcinania, złożenie bloków,
  ``clip/round/uint8`` → ``_inverse_dct``, ``_compensate_clipping``, ``_merge_blocks``.
- Krok 7 (Extraction, §3.2, reguły 1–6): ten sam podział, kolejność i kwantyzacja; bit
  ze zbioru według pierwszego niezerowego współczynnika od najwyższej częstotliwości
  → ``_extract_set_bit``.
- Równania (7)–(9) (odtworzenie nośnika) – nieużywane, patrz „Odstępstwa”; równania
  (10)–(11) (PSNR, MSE) to ocena jakości liczona w ``core.metrics``.

Ograniczenia i pojemność:
- Jeden bit na zbiór z b_i ≥ 2; pojemność zależy od obrazu i wynosi co najwyżej
  4096 · ``num_sets`` (domyślnie 8192 bitów; profile A i B). Bity niemieszczące się
  w obrazie nie są osadzane, a ``extract()`` dopełnia wynik zerami.
- Metoda jest krucha: atak zmieniający status ciągu zer choćby jednego zbioru przesuwa
  wszystkie kolejne bity (osadzanie sekwencyjne w zbiorach osadzalnych).
- Hiperparametry domyślne: seed=42, quant_scale=0.7 (rys. 9; profil A na src/example.png:
  PSNR 40,95 dB z logo src/logo.png), num_sets=2. Profil B przy tej samej sile: PSNR 35,58 dB, SSIM 0,943.

Odstępstwa od artykułu:
- Kwantowane są wyłącznie współczynniki pierwszych ``num_sets`` zbiorów w blokach niosących
  bity, a nie cały obraz: nośnikiem benchmarku jest nieskompresowany PNG, a pełna
  kwantyzacja JPEG sama obniżyłaby PSNR poniżej 40 dB. Brak kodowania długości serii
  i Huffmana (etapy bezstratne, bez wpływu na bity).
- Tablica kwantyzacji to rys. 2 przemnożony jednolicie przez ``quant_scale`` zamiast mnożnika
  0.7 tylko dla pasma średnich i wysokich częstotliwości (rys. 9); kwantowane są tylko
  pozycje zbiorów, więc oba warianty różnią się jedynie zakresem pozycji. Wartość domyślna
  0.7 z artykułu daje bez zmian PSNR 40 ± 1 dB (kalibracja na src/example.png).
- Kompensacja obcinania (brak w artykule): po IDCT blok jest przesuwany o stałą tak, by
  mieścił się w [0, 255] → ``_compensate_clipping``. Stała zmienia tylko DC, które nie należy
  do żadnego zbioru; bez niej ±1 osadzone w płaskich nasyconych blokach (0 lub 255) traciło
  połowę amplitudy po ``np.clip`` i odczytywało się jako 0 (BER ≈ 0,02–0,04 bez ataku).
- Kolejność bloków to permutacja ``np.random.default_rng(seed)`` (artykuł: „predetermined
  order”), aby ładunek krótszy od pojemności rozkładał zniekształcenie na cały obraz.
- Domyślnie ``num_sets`` = 2 (L = 2) zamiast L = 9 z eksperymentów artykułu: dwa zbiory
  na blok wystarczają z zapasem dla profilu B, a L = 9 daje w artykule PSNR < 30 dB.
- Nieistniejący współczynnik r_{i,j+1} (gdy pierwszy niezerowy jest ostatnim w zbiorze)
  traktowany jest w regułach 1–3 jako niezerowy, zgodnie z warunkiem j ≤ k_i równania (4);
  inaczej reguła 1 odczytałaby 1 ze zbioru z osadzonym 0.
- Warunki A, B i C korygują każde x ≠ 0 (tak jak w ich definicji), nie tylko ±1 z przykładu,
  bo reguły odtwarzania (7)–(9) zmniejszają moduł bez względu na jego wartość.
- Procedura odtwarzania nośnika (§3.3) nie jest zaimplementowana: kontrakt wtyczki nie ma
  etapu odtwarzania, a benchmark mierzy wyłącznie ekstrakcję znaku.
- Losowy znak ±1 z równania (3) pochodzi z ``np.random.default_rng(seed)``.
- Nośnikiem jest kanał Y z pomostu YCbCr; artykuł używa obrazów szarych (dla obrazu szarego
  na wejściu aplikacji oba są identyczne).
"""

from typing import Any

import cv2
import numpy as np

from plugins.base_plugin import BasePlugin

COVER_SIZE: int = 512
BLOCK_SIZE: int = 8
BLOCKS_PER_SIDE: int = COVER_SIZE // BLOCK_SIZE
BLOCK_COUNT: int = BLOCKS_PER_SIDE * BLOCKS_PER_SIDE
PIXEL_MAX: float = 255.0
MIN_EMBEDDABLE_ZERO_RUN: int = 2
SET_DIAGONAL_OFFSETS: tuple[int, ...] = (0, -1, 1, -2, 2, -3, 3, -4, 4)
MIN_SETS: int = 1
MAX_SETS: int = len(SET_DIAGONAL_OFFSETS)
MIN_SEED: int = 0
MAX_SEED: int = 2**31 - 1
MIN_QUANT_SCALE: float = 0.1
MAX_QUANT_SCALE: float = 4.0

STANDARD_LUMINANCE_TABLE: np.ndarray = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)

PLUGIN_CONFIG: dict[str, Any] = {
    "name": "DCT-RDH",
    "version": "1.0.0",
    "summary": "ukrywanie bitów w ciągach zer skwantowanych współczynników transformaty kosinusowej bloków 8x8",
    "source": {
        "title": "Reversible hiding in DCT-based compressed images",
        "authors": ["C.-C. Chang", "C.-C. Lin", "C.-S. Tseng", "W.-L. Tai"],
        "year": 2007,
        "venue": "Information Sciences 177, s. 2768–2786",
        "identifier": "DOI 10.1016/j.ins.2007.02.019",
    },
    "domain": "DCT",
    "supported_colorspaces": ["Grayscale"],
    "supported_profiles": ["Profile_A", "Profile_B"],
    "max_capacity_bits": BLOCK_COUNT * 2,
    "is_blind": True,
    "requires_gpu": False,
    "params": {
        "seed": {"default": 42, "type": "int", "min": MIN_SEED, "max": MAX_SEED, "tunable": False,
                 "description": "Ziarno permutacji bloków i losowego znaku ±1 z równania (3)."},
        "quant_scale": {"default": 0.7, "type": "float", "min": MIN_QUANT_SCALE, "max": MAX_QUANT_SCALE, "tunable": True,
                        "description": "Mnożnik tablicy kwantyzacji z rys. 2 (artykuł: 0.7, rys. 9); "
                                       "większa wartość monotonicznie zwiększa zniekształcenie."},
        "num_sets": {"default": 2, "type": "int", "min": MIN_SETS, "max": MAX_SETS, "tunable": True, "symbol": "L",
                     "description": "Liczba zbiorów R_1..R_L na blok (L z artykułu); "
                                    "pojemność maksymalna = 4096 · L bitów."},
    },
}


def _diagonal_set_positions(offset: int) -> tuple[np.ndarray, np.ndarray]:
    """Zwraca współrzędne zbioru R_i (rys. 4) od najwyższej do najniższej częstotliwości.

    Args:
        offset: Przesunięcie przekątnej ``kolumna − wiersz``.

    Returns:
        Para tablic (wiersze, kolumny) bez składowej DC.
    """
    rows = [
        row
        for row in range(BLOCK_SIZE - 1, -1, -1)
        if 0 <= row + offset < BLOCK_SIZE and (row, row + offset) != (0, 0)
    ]
    row_indices = np.array(rows, dtype=np.intp)
    return row_indices, row_indices + offset


class WatermarkPlugin(BasePlugin):
    """Znakowanie bitem na zbiór przekątny przez modyfikację ciągu zer skwantowanych współczynników DCT."""

    def __init__(self, seed: int = 42, quant_scale: float = 0.7, num_sets: int = 2) -> None:
        """Wyznacza zbiory R_1..R_L i kroki kwantyzacji ich współczynników.

        Raises:
            ValueError: Parametr poza zakresem zadeklarowanym w ``PLUGIN_CONFIG["params"]``.
        """
        self._require_in_range("seed", seed, MIN_SEED, MAX_SEED)
        self._require_in_range("quant_scale", quant_scale, MIN_QUANT_SCALE, MAX_QUANT_SCALE)
        self._require_in_range("num_sets", num_sets, MIN_SETS, MAX_SETS)
        self.seed = seed
        self.quant_scale = quant_scale
        self.num_sets = num_sets
        self._sets = [
            (rows, cols, self._set_steps(rows, cols))
            for rows, cols in map(_diagonal_set_positions, SET_DIAGONAL_OFFSETS[:num_sets])
        ]

    def effective_capacity_bits(self) -> int:
        """Górna granica pojemności przy bieżących parametrach: wszystkie zbiory osadzalne."""
        return BLOCK_COUNT * self.num_sets

    def embed(self, image: np.ndarray, payload_bits: np.ndarray) -> np.ndarray:
        """Osadza bity w kolejnych zbiorach osadzalnych bloków w kolejności permutacji.

        Args:
            image: Kanał Y ``(512, 512)``, ``uint8``.
            payload_bits: Wektor ``(N,)`` bitów ``{0, 1}``.

        Returns:
            Kanał Y ze znakiem wodnym ``(512, 512)``, ``uint8``.
        """
        self._validate_image(image)
        bits = self._validate_payload(payload_bits)
        blocks = self._split_blocks(image.astype(np.float64))
        rng = np.random.default_rng(self.seed)
        next_bit = 0
        for block_index in self._block_order(rng):
            if next_bit >= bits.size:
                break
            coefficients = self._forward_dct(blocks[block_index])
            for rows, cols, steps in self._sets:
                if next_bit >= bits.size:
                    break
                levels = self._eliminate_ambiguity(self._quantize(coefficients[rows, cols], steps))
                if self._leading_zero_run(levels) >= MIN_EMBEDDABLE_ZERO_RUN:
                    levels = self._embed_set_bit(levels, int(bits[next_bit]), rng)
                    next_bit += 1
                coefficients[rows, cols] = levels * steps
            blocks[block_index] = self._compensate_clipping(self._inverse_dct(coefficients))
        watermarked = self._merge_blocks(blocks)
        return np.clip(np.round(watermarked), 0, 255).astype(np.uint8)

    def extract(
        self,
        watermarked_image: np.ndarray,
        expected_length: int = 1024,
        reference_image: np.ndarray | None = None,
    ) -> np.ndarray:
        """Odczytuje bity ze zbiorów osadzalnych w tej samej kolejności bloków co ``embed()``.

        Bity, których nie znaleziono w obrazie, są dopełniane zerami.

        Args:
            watermarked_image: Kanał Y ``(512, 512)``, ``uint8``, potencjalnie po ataku.
            expected_length: Liczba bitów do wyodrębnienia (1024 / 4096 dla profili A / B).
            reference_image: Ignorowany (wtyczka ślepa).

        Returns:
            Wektor ``(expected_length,)`` o wartościach ``{0, 1}``, ``uint8``.
        """
        self._validate_image(watermarked_image)
        if expected_length < 0:
            raise ValueError(f"expected_length musi być nieujemne, otrzymano: {expected_length}.")
        blocks = self._split_blocks(watermarked_image.astype(np.float64))
        extracted = np.zeros(expected_length, dtype=np.uint8)
        next_bit = 0
        for block_index in self._block_order(np.random.default_rng(self.seed)):
            if next_bit >= expected_length:
                break
            coefficients = self._forward_dct(blocks[block_index])
            for rows, cols, steps in self._sets:
                if next_bit >= expected_length:
                    break
                bit = self._extract_set_bit(self._quantize(coefficients[rows, cols], steps))
                if bit is not None:
                    extracted[next_bit] = bit
                    next_bit += 1
        return extracted

    def _set_steps(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        return STANDARD_LUMINANCE_TABLE[rows, cols] * self.quant_scale

    @staticmethod
    def _block_order(rng: np.random.Generator) -> np.ndarray:
        return rng.permutation(BLOCK_COUNT)

    @staticmethod
    def _split_blocks(channel: np.ndarray) -> np.ndarray:
        grid = channel.reshape(BLOCKS_PER_SIDE, BLOCK_SIZE, BLOCKS_PER_SIDE, BLOCK_SIZE).swapaxes(1, 2)
        return grid.reshape(BLOCK_COUNT, BLOCK_SIZE, BLOCK_SIZE).copy()

    @staticmethod
    def _merge_blocks(blocks: np.ndarray) -> np.ndarray:
        grid = blocks.reshape(BLOCKS_PER_SIDE, BLOCKS_PER_SIDE, BLOCK_SIZE, BLOCK_SIZE).swapaxes(1, 2)
        return grid.reshape(COVER_SIZE, COVER_SIZE)

    @staticmethod
    def _forward_dct(block: np.ndarray) -> np.ndarray:
        # cv2.dct to ortonormalna 2-D DCT-II, identyczna z równaniem (1) dla bloku 8x8.
        return cv2.dct(block.astype(np.float32)).astype(np.float64)

    @staticmethod
    def _inverse_dct(coefficients: np.ndarray) -> np.ndarray:
        return cv2.idct(coefficients.astype(np.float32)).astype(np.float64)

    @staticmethod
    def _compensate_clipping(block: np.ndarray) -> np.ndarray:
        """Przesuwa jasność bloku tak, by ``np.clip`` nie obcinał modyfikacji współczynników AC.

        Stała dodana do bloku zmienia tylko DC, które nie należy do żadnego zbioru R_i.
        """
        low, high = float(block.min()), float(block.max())
        if high - low > PIXEL_MAX:
            shift = PIXEL_MAX / 2 - (high + low) / 2
        else:
            shift = max(0.0, -low) - max(0.0, high - PIXEL_MAX)
        return block + shift

    @staticmethod
    def _quantize(values: np.ndarray, steps: np.ndarray) -> np.ndarray:
        return np.rint(values / steps).astype(np.int64)

    @staticmethod
    def _leading_zero_run(levels: np.ndarray) -> int:
        nonzero = np.flatnonzero(levels)
        return int(nonzero[0]) if nonzero.size else levels.size

    def _eliminate_ambiguity(self, levels: np.ndarray) -> np.ndarray:
        """Usuwa warunki niejednoznaczne A, B i C (§3.1.1–3.1.3) przed osadzaniem."""
        corrected = levels.copy()
        run = self._leading_zero_run(corrected)
        # Warunek A, równanie (4): (0, …, 0, x, 0) z b ≥ 2 – po osadzeniu 0 reguła 1 odczytałaby x = ±1 jako bit 1.
        if run >= MIN_EMBEDDABLE_ZERO_RUN and run + 1 < corrected.size and corrected[run + 1] == 0:
            self._increase_magnitude(corrected, run)
        # Warunek B, równanie (5): (x, 0, …) – zbiór bez bitu, który reguła 1 uznałaby za bit 1.
        elif run == 0 and corrected[1] == 0:
            self._increase_magnitude(corrected, 0)
        # Warunek C, równanie (6): (0, x, 0, …) – jak warunek B dla b = 1.
        elif run == 1 and corrected[2] == 0:
            self._increase_magnitude(corrected, 1)
        return corrected

    @staticmethod
    def _increase_magnitude(levels: np.ndarray, index: int) -> None:
        levels[index] += np.sign(levels[index])

    @staticmethod
    def _embed_set_bit(levels: np.ndarray, bit: int, rng: np.random.Generator) -> np.ndarray:
        """Równanie (3): z_{i,2} = r_{i,b-1} przyjmuje 0 dla bitu 0 albo losowo ±1 dla bitu 1."""
        marked = levels.copy()
        z2_index = WatermarkPlugin._leading_zero_run(levels) - MIN_EMBEDDABLE_ZERO_RUN
        marked[z2_index] = rng.choice((-1, 1)) if bit else 0
        return marked

    @staticmethod
    def _extract_set_bit(levels: np.ndarray) -> int | None:
        """Reguły 1–6 z §3.2; ``None`` oznacza zbiór bez bitu."""
        nonzero = np.flatnonzero(levels)
        if nonzero.size == 0:
            return 0
        first = int(nonzero[0])
        successor_is_zero = first + 1 < levels.size and levels[first + 1] == 0
        if abs(levels[first]) == 1 and successor_is_zero:
            return 1
        # Reguły 2 i 4: dwa zera przed pierwszym niezerowym (indeks ≥ 2) oznaczają osadzone 0.
        if first >= MIN_EMBEDDABLE_ZERO_RUN:
            return 0
        return None
