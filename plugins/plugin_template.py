"""
Szablon wtyczki WATERapp: działający przykład, który przechodzi
``test_plugin.py``. Skopiuj go jako ``<klucz>_plugin.py`` (klucz: małe litery ASCII, cyfry i ``_``),
a następnie zastąp ten docstring, ``PLUGIN_CONFIG`` i metody kroków (``_block_means``,
``_quantize_means``, ``_decode_means``) algorytmem z artykułu. Zachowaj sygnatury ``__init__()``,
``embed()`` i ``extract()``, walidację pomocnikami ``BasePlugin`` (``_validate_image``,
``_validate_payload``, ``_require_in_range``, ``_require_choice``) z granicami
parametrów ze stałych modułu użytych też w ``PLUGIN_CONFIG["params"]``, osadzanie pierwszych
``effective_capacity_bits()`` bitów z dopełnieniem zerami w ``extract()`` oraz końcowe
``clip/round/uint8``. Gdy pojemność zależy od ``params`` (np. poziom dekompozycji), nadpisz
``effective_capacity_bits()`` tak, by przy wartościach domyślnych zwracała ``max_capacity_bits``.

Algorytm: QIM średniej bloku 8x8 (Chen-Wornell-QIM-2001).
Źródło naukowe: B. Chen, G. W. Wornell, "Quantization Index Modulation: A Class of Provably Good
Methods for Digital Watermarking and Information Embedding", IEEE Transactions on Information
Theory 47(4), 2001, s. 1423–1443, DOI 10.1109/18.923725.
Domena: Spatial (kanał Y z pomostu YCbCr).
Typ ekstrakcji: ślepa (is_blind=True).

Opis działania i mapowanie pseudokodu:
- Krok 1 (Pre-processing): siatka 64 x 64 bloków 8x8 kanału Y; bit ``i`` ładunku trafia do bloku
  ``order[i]`` permutacji z ``seed`` → ``_block_order``, ``_block_means``.
- Krok 2 (Embedding): modulacja z ditherem (DM-QIM), kwantyzator bitu ``b`` z przesunięciem
  ``d_b = ±Δ/4``: ``m' = Δ · round((m − d_b) / Δ) + d_b``; cały blok przesuwany o ``m' − m``
  → ``_quantize_means``.
- Krok 3 (Post-processing): kompensacja obcinania – punkt kraty poza ``[0, 255]``
  zastępuje sąsiedni punkt tej samej kraty, a różnicę średniej utraconą przez ``np.clip`` przejmują
  piksele nienasycone bloku → ``_feasible_targets``, ``_shift_blocks``; na końcu ``clip/round/uint8``.
- Krok 4 (Extraction): bit = indeks kraty ``d_b`` najbliższej średniej odebranego bloku
  → ``_decode_means``.

Ograniczenia i pojemność:
- 4096 bloków × 1 bit = 4096 bitów (profile A i B).
- Przesunięcie bloku mieści się w ``[−Δ/2, Δ/2]`` (poza kompensacją obcinania), więc
  ``MSE ≈ Δ² / 12`` na blok nośny; kalibracja na ``src/example.png`` dla profilu A:
  ``Δ = 15`` daje PSNR (RGB) 40,39 dB i SSIM 0,958 (``Δ = 14``: 40,49 dB; ``Δ = 16``: 39,59 dB).
- Hiperparametry domyślne: delta=15.0, seed=42.

Odstępstwa od artykułu:
- Artykuł definiuje QIM dla dowolnego wektora nośnego; szablon kwantuje średnią bloku 8x8 kanału Y,
  bo uśredniona po 64 pikselach jest odporna na zaokrąglenie ±1 pomostu YCbCr.
- Kompensacja obcinania nie występuje w artykule (sygnał nośny bez ograniczeń zakresu).
"""

from typing import Any

import numpy as np

from plugins.base_plugin import BasePlugin

COVER_SIZE: int = 512
BLOCK_SIZE: int = 8
BLOCKS_PER_SIDE: int = COVER_SIZE // BLOCK_SIZE
BLOCK_COUNT: int = BLOCKS_PER_SIDE * BLOCKS_PER_SIDE
MIN_SEED: int = 0
MAX_SEED: int = 2**31 - 1
MIN_DELTA: float = 1.0
MAX_DELTA: float = 64.0
PIXEL_MIN: float = 0.0
PIXEL_MAX: float = 255.0
CLIP_COMPENSATION_STEPS: int = 8

PLUGIN_CONFIG: dict[str, Any] = {
    "name": "QIM",
    "version": "1.0.0",
    "summary": "kwantyzacja z ditherem średniej jasności bloków 8x8 kanału Y",
    "source": {
        "title": "Quantization Index Modulation: A Class of Provably Good Methods for Digital Watermarking "
                 "and Information Embedding",
        "authors": ["B. Chen", "G. W. Wornell"],
        "year": 2001,
        "venue": "IEEE Transactions on Information Theory 47(4), s. 1423–1443",
        "identifier": "DOI 10.1109/18.923725",
    },
    "domain": "Spatial",
    "supported_colorspaces": ["Grayscale"],
    "supported_profiles": ["Profile_A", "Profile_B"],
    "max_capacity_bits": BLOCK_COUNT,
    "is_blind": True,
    "requires_gpu": False,
    "params": {
        "delta": {"default": 15.0, "type": "float", "min": MIN_DELTA, "max": MAX_DELTA, "tunable": True,
                  "symbol": "Δ",
                  "description": "Krok kwantyzacji średniej bloku; większe Δ zwiększa zniekształcenie i odporność."},
        "seed": {"default": 42, "type": "int", "min": MIN_SEED, "max": MAX_SEED, "tunable": False,
                 "description": "Klucz: ziarno permutacji przypisującej bity blokom."},
    },
}


class WatermarkPlugin(BasePlugin):
    """Kwantyzacja z ditherem średniej jasności bloków 8x8 kanału Y (szablon wtyczki)."""

    def __init__(self, delta: float = 15.0, seed: int = 42) -> None:
        """Zapamiętuje krok kwantyzacji i wyznacza kolejność bloków nośnych.

        Raises:
            ValueError: Parametr spoza zakresu zadeklarowanego w ``PLUGIN_CONFIG["params"]``,
                nieskończony (``NaN``, ``inf``) albo typu ``bool``.
        """
        self._require_in_range("delta", delta, MIN_DELTA, MAX_DELTA)
        self._require_in_range("seed", seed, MIN_SEED, MAX_SEED)
        self.delta = float(delta)
        self.seed = int(seed)
        self._order = self._block_order()

    def embed(self, image: np.ndarray, payload_bits: np.ndarray) -> np.ndarray:
        """Osadza po jednym bicie w średniej kolejnych bloków permutacji.

        Ładunek dłuższy niż ``effective_capacity_bits()`` jest osadzany w pierwszych
        ``effective_capacity_bits()`` bitach.

        Args:
            image: Kanał Y ``(512, 512)``, ``uint8``.
            payload_bits: Wektor ``(N,)`` o wartościach ``{0, 1}``, ``uint8``.

        Returns:
            Kanał Y ze znakiem wodnym ``(512, 512)``, ``uint8``.

        Raises:
            TypeError: Obraz lub ładunek nie jest obiektem ``np.ndarray``.
            ValueError: Błędny typ danych lub kształt obrazu albo ładunku, bity spoza ``{0, 1}``.
        """
        self._validate_image(image)
        bits = self._validate_payload(payload_bits)[: self.effective_capacity_bits()]
        blocks = self._to_blocks(image.astype(np.float64))
        carriers = self._order[: bits.size]
        means = self._block_means(blocks)[carriers]
        targets = self._feasible_targets(self._quantize_means(means, bits))
        blocks[carriers] = self._shift_blocks(blocks[carriers], targets)
        watermarked = self._from_blocks(blocks)
        return np.clip(np.round(watermarked), 0, 255).astype(np.uint8)

    def extract(
        self,
        watermarked_image: np.ndarray,
        expected_length: int = 1024,
        reference_image: np.ndarray | None = None,
    ) -> np.ndarray:
        """Odczytuje bity z najbliższej kraty kwantyzatora średniej każdego bloku.

        Bity powyżej ``effective_capacity_bits()`` są dopełniane zerami.

        Args:
            watermarked_image: Kanał Y ``(512, 512)``, ``uint8``, potencjalnie po ataku.
            expected_length: Liczba bitów do wyodrębnienia (1024 / 4096 dla profili A / B).
            reference_image: Ignorowany (wtyczka ślepa).

        Returns:
            Wektor ``(expected_length,)`` o wartościach ``{0, 1}``, ``uint8``.

        Raises:
            TypeError: Obraz nie jest obiektem ``np.ndarray``.
            ValueError: Błędny typ danych lub kształt obrazu albo ujemne ``expected_length``.
        """
        self._validate_image(watermarked_image)
        if expected_length < 0:
            raise ValueError(f"expected_length musi być nieujemne, otrzymano: {expected_length}.")
        readable = min(expected_length, self.effective_capacity_bits())
        means = self._block_means(self._to_blocks(watermarked_image.astype(np.float64)))
        extracted = np.zeros(expected_length, dtype=np.uint8)
        extracted[:readable] = self._decode_means(means[self._order[:readable]])
        return extracted

    def _block_order(self) -> np.ndarray:
        return np.random.default_rng(self.seed).permutation(BLOCK_COUNT)

    def _dither(self, bits: np.ndarray) -> np.ndarray:
        """Przesunięcia krat ``d_0 = −Δ/4`` i ``d_1 = +Δ/4`` (artykuł, dither modulation)."""
        return np.where(bits == 1, self.delta / 4.0, -self.delta / 4.0)

    def _quantize_means(self, means: np.ndarray, bits: np.ndarray) -> np.ndarray:
        dither = self._dither(bits)
        return self.delta * np.round((means - dither) / self.delta) + dither

    def _feasible_targets(self, targets: np.ndarray) -> np.ndarray:
        """Punkt kraty poza zakresem pikseli zastępuje sąsiedni punkt tej samej kraty (odległy o Δ)."""
        lowered = np.where(targets > PIXEL_MAX, targets - self.delta, targets)
        return np.where(lowered < PIXEL_MIN, lowered + self.delta, lowered)

    @staticmethod
    def _shift_blocks(blocks: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Przesuwa bloki do średnich ``targets``; różnicę utraconą przez obcinanie przejmują piksele nienasycone."""
        shifted = blocks + (targets - blocks.mean(axis=(1, 2)))[:, np.newaxis, np.newaxis]
        for _ in range(CLIP_COMPENSATION_STEPS):
            shifted = np.clip(shifted, PIXEL_MIN, PIXEL_MAX)
            shifted += (targets - shifted.mean(axis=(1, 2)))[:, np.newaxis, np.newaxis]
        return shifted

    def _decode_means(self, means: np.ndarray) -> np.ndarray:
        distance_to_zero = np.abs(means - self._quantize_means(means, np.zeros(means.size, dtype=np.uint8)))
        distance_to_one = np.abs(means - self._quantize_means(means, np.ones(means.size, dtype=np.uint8)))
        return (distance_to_one < distance_to_zero).astype(np.uint8)

    @staticmethod
    def _to_blocks(channel: np.ndarray) -> np.ndarray:
        grid = channel.reshape(BLOCKS_PER_SIDE, BLOCK_SIZE, BLOCKS_PER_SIDE, BLOCK_SIZE)
        return grid.swapaxes(1, 2).reshape(BLOCK_COUNT, BLOCK_SIZE, BLOCK_SIZE).copy()

    @staticmethod
    def _from_blocks(blocks: np.ndarray) -> np.ndarray:
        grid = blocks.reshape(BLOCKS_PER_SIDE, BLOCKS_PER_SIDE, BLOCK_SIZE, BLOCK_SIZE)
        return grid.swapaxes(1, 2).reshape(COVER_SIZE, COVER_SIZE)

    @staticmethod
    def _block_means(blocks: np.ndarray) -> np.ndarray:
        return blocks.mean(axis=(1, 2))
