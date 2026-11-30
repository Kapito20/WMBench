"""
Algorytm: STDM – spread-transform dither modulation w średnim paśmie bloków 8x8 DCT (Chen-Wornell-STDM-2001).
Źródło naukowe: B. Chen, G. W. Wornell, "Quantization Index Modulation: A Class of Provably Good
Methods for Digital Watermarking and Information Embedding", IEEE Transactions on Information
Theory 47(4), 2001, s. 1423–1443, DOI 10.1109/18.923725 (§V-B, równania (6), (7) i (27); dither §V-A ii).
Domena: DCT (kanał Y z pomostu YCbCr).
Typ ekstrakcji: ślepa (is_blind=True).

Opis działania i mapowanie pseudokodu:
- Krok 1 (Pre-processing): siatka 64 x 64 bloków 8x8 kanału Y; bit ``i`` ładunku trafia do bloku
  ``order[i]`` permutacji z ``seed``; ortonormalna DCT-II 2D bloku (``scipy.fft.dctn``,
  ``norm="ortho"`` – ta sama transformata co ``cv2.dct``) → ``_to_blocks``, ``_forward_dct``.
- Krok 2 (Wektor hosta x): ``L`` współczynników średniego pasma o kolejnych pozycjach zigzag
  ``band_start … band_start + L − 1`` (domyślnie 10–25) → ``_band_positions``, ``_band``.
- Krok 3 (Równanie (6), rzut): ``x̃ = xᵀv``, gdzie ``v`` to pseudolosowy wektor rozpraszający o
  jednostkowej energii (``±1/√L``, osobny dla każdego bloku, z ``seed``) → ``_spreading_vectors``, ``_project``.
- Krok 4 (§V-A ii, dither): ``d[0]`` pseudolosowy, jednostajny w ``[−Δ/2, Δ/2)`` dla każdego bloku,
  ``d[1] = d[0] + Δ/2`` dla ``d[0] < 0``, inaczej ``d[0] − Δ/2`` (``|d[1] − d[0]| = Δ/2``) → ``_dither``.
- Krok 5 (Równanie (27), osadzanie): ``s̃ = q(x̃ + d(m)) − d(m)``, ``q`` – jednostajny kwantyzator
  skalarny o kroku ``Δ`` → ``_quantize_projections``.
- Krok 6 (Równanie (7), rekonstrukcja): ``s = x + (s̃ − x̃)·v`` w paśmie, pozostałe współczynniki bez
  zmian, IDCT bloku → ``_reconstruct_band``, ``_inverse_dct``.
- Krok 7 (Post-processing): kompensacja obcinania – naprzemienne rzutowanie (POCS)
  na kostkę ``[0, 255]^64`` i hiperpłaszczyznę ``⟨s, p⟩ = s̃``, gdzie ``p = IDCT(v)`` to wzorzec
  rozpraszający w dziedzinie pikseli (DCT jest unitarna, więc ``⟨blok, p⟩ = x̃``); punkt kraty poza
  zakresem osiągalnym w kostce zastępuje sąsiedni punkt tej samej kraty (odległy o ``Δ``)
  → ``_spreading_patterns``, ``_feasible_targets``, ``_shift_blocks``; na końcu ``clip/round/uint8``.
- Krok 8 (Ekstrakcja, §V-B): ``ỹ = yᵀv`` odebranego bloku; bit = indeks ``m`` kraty
  ``q(· + d(m)) − d(m)`` najbliższej ``ỹ`` (dekoder minimalnej odległości) → ``_decode_projections``.

Ograniczenia i pojemność:
- 4096 bloków × 1 bit = 4096 bitów (profile A i B); pojemność nie zależy od ``params``.
- Zniekształcenie: przy ditherze jednostajnym błąd kwantyzacji rzutu jest jednostajny w
  ``[−Δ/2, Δ/2]`` niezależnie od hosta (artykuł, przypis 10), więc ``E[(s̃ − x̃)²] = Δ²/12``
  (równanie (24)); unitarna DCT i ``‖v‖ = 1`` dają ``MSE = Δ² / (12 · 64)`` na piksel bloku nośnego,
  rozłożone wyłącznie wzdłuż ``v`` (rys. 6). Ten sam MSE co QIM średniej bloku z krokiem ``Δ / 8``.
- Kalibracja na profilu A: ``Δ = 132`` daje PSNR (RGB) 40,08 dB i SSIM 0,957
  (``Δ = 128``: 40,35 dB; ``Δ = 136``: 39,82 dB). Zestaw kontrolny: odtworzony pomost YCbCr BT.601 i
  obraz ``astronaut`` (``skimage.data``), na którym szablon QIM z ``Δ = 15`` daje 40,22 dB wobec
  40,39 dB na ``src/example.png`` – do potwierdzenia: ``test.py --profile A --psnr-range 39 41``.
  Profil B przy tej samej ``Δ``: 34,02 dB, SSIM 0,834 (4× więcej bloków nośnych).
- Odporność (profil A, ``Δ = 132``, BER; zestaw kontrolny ataków, nie ``core.attack_mgr``): JPEG Q75/Q50 0,000/0,001, szum gaussowski σ = 5 0,000,
  jasność +20 0,005 (pasmo bez DC); filtracja dolnoprzepustowa (mediana 3x3 0,33, rozmycie 3x3 0,23,
  skalowanie 0,5 0,43) niszczy średnie pasmo – niższe ``band_start`` (np. 3) zmniejsza te wartości
  do 0,15 / 0,06 / 0,24 kosztem widoczności w gładkich obszarach.
- Zakres ``Δ``: ``[8, 255]``. Dolna granica – poniżej ``Δ ≈ 8`` modyfikacja pikseli ginie w zaokrągleniu
  do ``uint8`` (BER bez ataku 0,06 dla ``Δ = 6``, 0,39 dla ``Δ = 4``); górna – gwarancja, że cel
  przesunięty o ``Δ`` w ``_feasible_targets`` leży w zakresie osiągalnym w ``[0, 255]^64``.
- Hiperparametry domyślne: delta=132.0, band_start=10, band_length=16, seed=42.

Odstępstwa od artykułu:
- Artykuł definiuje STDM dla dowolnego wektora hosta i rzutu na ``v``; tu wektorem hosta jest
  ``L`` współczynników średniego pasma DCT bloku 8x8 kanału Y (artykuł nie wskazuje transformaty),
  a ``v`` ma postać ``±1/√L`` – pseudolosową, jak zaleca §V-B dla rozproszenia zniekształcenia.
- Wektor ``v`` i dither ``d[0]`` są osobne dla każdego bloku (artykuł: „the two dither sequences need
  not be the same for each length-L block”); oba wynikają wyłącznie z ``seed``, nie z ładunku.
- Kodowanie bez korekcji błędów (przypadek „uncoded”, ``z_i = b_i``, ``k_u/k_c = 1``).
- Kompensacja obcinania do ``[0, 255]`` nie występuje w artykule (sygnał bez ograniczeń zakresu);
  zmienia ona próbki tylko w blokach nasyconych i zachowuje rzut ``s̃``.
"""

from typing import Any

import numpy as np
from scipy.fft import dctn, idctn

from plugins.base_plugin import BasePlugin

COVER_SIZE: int = 512
BLOCK_SIZE: int = 8
BLOCKS_PER_SIDE: int = COVER_SIZE // BLOCK_SIZE
BLOCK_COUNT: int = BLOCKS_PER_SIDE * BLOCKS_PER_SIDE
COEFFICIENTS_PER_BLOCK: int = BLOCK_SIZE * BLOCK_SIZE
MIN_SEED: int = 0
MAX_SEED: int = 2**31 - 1
MIN_DELTA: float = 8.0
"""Poniżej Δ ≈ 8 zmiana piksela (≤ Δ/2 · max|p|) ginie w zaokrągleniu do uint8: BER bez ataku 0,06 dla Δ = 6, 0,39 dla Δ = 4."""
MAX_DELTA: float = 255.0
"""Δ ≤ 255 gwarantuje, że przesunięcie celu o Δ w ``_feasible_targets`` zawsze trafia w zakres osiągalny."""
MIN_BAND_START: int = 1
MAX_BAND_START: int = 48
MIN_BAND_LENGTH: int = 1
MAX_BAND_LENGTH: int = 16
PIXEL_MIN: float = 0.0
PIXEL_MAX: float = 255.0
CLIP_COMPENSATION_STEPS: int = 16
DCT_AXES: tuple[int, int] = (1, 2)
ZIGZAG: tuple[tuple[int, int], ...] = tuple(
    sorted(
        ((row, col) for row in range(BLOCK_SIZE) for col in range(BLOCK_SIZE)),
        key=lambda rc: (rc[0] + rc[1], rc[0] if (rc[0] + rc[1]) % 2 else -rc[0]),
    )
)
"""Kolejność zigzag JPEG pozycji (wiersz, kolumna) bloku 8x8; indeks 0 to DC."""

PLUGIN_CONFIG: dict[str, Any] = {
    "name": "DCT-STDM",
    "version": "1.0.0",
    "summary": "kwantyzacja z ditherem rzutu średniego pasma bloków 8x8 DCT kanału Y na pseudolosowy wektor rozpraszający",
    "source": {
        "title": "Quantization Index Modulation: A Class of Provably Good Methods for Digital Watermarking "
                 "and Information Embedding",
        "authors": ["B. Chen", "G. W. Wornell"],
        "year": 2001,
        "venue": "IEEE Transactions on Information Theory 47(4), s. 1423–1443",
        "identifier": "DOI 10.1109/18.923725",
    },
    "domain": "DCT",
    "supported_colorspaces": ["Grayscale"],
    "supported_profiles": ["Profile_A", "Profile_B"],
    "max_capacity_bits": BLOCK_COUNT,
    "is_blind": True,
    "requires_gpu": False,
    "params": {
        "delta": {"default": 132.0, "type": "float", "min": MIN_DELTA, "max": MAX_DELTA, "tunable": True,
                  "symbol": "Δ",
                  "description": "Krok kwantyzatora rzutu z równania (27); większe Δ zwiększa zniekształcenie (MSE = Δ²/768 na blok) i odporność."},
        "band_length": {"default": 16, "type": "int", "min": MIN_BAND_LENGTH, "max": MAX_BAND_LENGTH,
                        "tunable": True, "symbol": "L",
                        "description": "Długość L wektora hosta (liczba współczynników pasma); większe L rozprasza zniekształcenie na więcej częstotliwości przy tym samym MSE."},
        "band_start": {"default": 10, "type": "int", "min": MIN_BAND_START, "max": MAX_BAND_START,
                       "tunable": False,
                       "description": "Indeks zigzag pierwszego współczynnika pasma (1 = pierwszy AC); wyższe pasmo jest mniej widoczne i słabiej odporne na JPEG."},
        "seed": {"default": 42, "type": "int", "min": MIN_SEED, "max": MAX_SEED, "tunable": False,
                 "description": "Klucz: ziarno permutacji bloków, wektorów rozpraszających v i ditheru d[0]."},
    },
}


class WatermarkPlugin(BasePlugin):
    """STDM (Chen i Wornell, 2001, §V-B) w średnim paśmie bloków 8x8 DCT kanału Y."""

    def __init__(self, delta: float = 132.0, band_length: int = 16, band_start: int = 10, seed: int = 42) -> None:
        """Zapamiętuje parametry i wyprowadza z ``seed`` kolejność bloków, wektory ``v`` i dither ``d[0]``.

        Raises:
            ValueError: Parametr spoza zakresu zadeklarowanego w ``PLUGIN_CONFIG["params"]``,
                nieskończony (``NaN``, ``inf``) albo typu ``bool``.
        """
        self._require_in_range("delta", delta, MIN_DELTA, MAX_DELTA)
        self._require_in_range("band_length", band_length, MIN_BAND_LENGTH, MAX_BAND_LENGTH)
        self._require_in_range("band_start", band_start, MIN_BAND_START, MAX_BAND_START)
        self._require_in_range("seed", seed, MIN_SEED, MAX_SEED)
        self.delta = float(delta)
        self.band_length = int(band_length)
        self.band_start = int(band_start)
        self.seed = int(seed)
        self._rows, self._cols = self._band_positions()
        rng = np.random.default_rng(self.seed)
        self._order = rng.permutation(BLOCK_COUNT)
        self._spreading = self._spreading_vectors(rng)
        self._dither_unit = rng.uniform(-0.5, 0.5, BLOCK_COUNT)

    def embed(self, image: np.ndarray, payload_bits: np.ndarray) -> np.ndarray:
        """Osadza po jednym bicie w rzucie pasma DCT kolejnych bloków permutacji.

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
        spreading = self._spreading[carriers]
        coefficients = self._forward_dct(blocks[carriers])
        projections = self._project(self._band(coefficients), spreading)
        dither = self._dither(carriers, bits)
        patterns = self._spreading_patterns(spreading)
        targets = self._feasible_targets(self._quantize_projections(projections, dither), patterns)
        marked = self._inverse_dct(self._reconstruct_band(coefficients, spreading, targets - projections))
        blocks[carriers] = self._shift_blocks(marked, patterns, targets)
        watermarked = self._from_blocks(blocks)
        return np.clip(np.round(watermarked), 0, 255).astype(np.uint8)

    def extract(
        self,
        watermarked_image: np.ndarray,
        expected_length: int = 1024,
        reference_image: np.ndarray | None = None,
    ) -> np.ndarray:
        """Odczytuje bity dekoderem minimalnej odległości od krat ``d(0)`` i ``d(1)`` rzutu ``ỹ = yᵀv``.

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
        carriers = self._order[:readable]
        blocks = self._to_blocks(watermarked_image.astype(np.float64))
        projections = self._project(self._band(self._forward_dct(blocks[carriers])), self._spreading[carriers])
        extracted = np.zeros(expected_length, dtype=np.uint8)
        extracted[:readable] = self._decode_projections(projections, carriers)
        return extracted

    def _band_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Pozycje (wiersz, kolumna) współczynników pasma: zigzag ``band_start … band_start + L − 1``."""
        band = np.array(ZIGZAG[self.band_start : self.band_start + self.band_length])
        return band[:, 0], band[:, 1]

    def _spreading_vectors(self, rng: np.random.Generator) -> np.ndarray:
        """Wektory ``v`` o jednostkowej energii, ``±1/√L``, po jednym na blok (artykuł, §V-B)."""
        signs = 2.0 * rng.integers(0, 2, size=(BLOCK_COUNT, self.band_length)) - 1.0
        return signs / np.sqrt(self.band_length)

    @staticmethod
    def _forward_dct(blocks: np.ndarray) -> np.ndarray:
        return dctn(blocks, type=2, axes=DCT_AXES, norm="ortho")

    @staticmethod
    def _inverse_dct(coefficients: np.ndarray) -> np.ndarray:
        return idctn(coefficients, type=2, axes=DCT_AXES, norm="ortho")

    def _band(self, coefficients: np.ndarray) -> np.ndarray:
        """Wektor hosta ``x`` (``n × L``) z pasma współczynników DCT."""
        return coefficients[:, self._rows, self._cols]

    @staticmethod
    def _project(band: np.ndarray, spreading: np.ndarray) -> np.ndarray:
        """Równanie (6): ``x̃ = xᵀv``."""
        return np.einsum("nk,nk->n", band, spreading)

    def _dither(self, carriers: np.ndarray, bits: np.ndarray) -> np.ndarray:
        """§V-A ii: ``d[0] ~ U[−Δ/2, Δ/2)``, ``d[1] = d[0] ± Δ/2`` (znak przeciwny do ``d[0]``)."""
        dither_zero = self.delta * self._dither_unit[carriers]
        dither_one = np.where(dither_zero < 0, dither_zero + self.delta / 2.0, dither_zero - self.delta / 2.0)
        return np.where(bits == 1, dither_one, dither_zero)

    def _quantize_projections(self, projections: np.ndarray, dither: np.ndarray) -> np.ndarray:
        """Równanie (27): ``s̃ = q(x̃ + d(m)) − d(m)``, ``q(t) = Δ · round(t / Δ)``."""
        return self.delta * np.round((projections + dither) / self.delta) - dither

    def _reconstruct_band(self, coefficients: np.ndarray, spreading: np.ndarray, change: np.ndarray) -> np.ndarray:
        """Równanie (7): ``s = x + (s̃ − x̃)·v`` w paśmie; pozostałe współczynniki bez zmian."""
        marked = coefficients.copy()
        marked[:, self._rows, self._cols] += change[:, np.newaxis] * spreading
        return marked

    def _spreading_patterns(self, spreading: np.ndarray) -> np.ndarray:
        """Wzorce ``p = IDCT(v)`` w dziedzinie pikseli (``‖p‖ = 1``, ``⟨blok, p⟩ = x̃``)."""
        placed = np.zeros((spreading.shape[0], BLOCK_SIZE, BLOCK_SIZE))
        placed[:, self._rows, self._cols] = spreading
        return self._inverse_dct(placed)

    def _feasible_targets(self, targets: np.ndarray, patterns: np.ndarray) -> np.ndarray:
        """Punkt kraty poza zakresem ``⟨s, p⟩`` osiągalnym w ``[0, 255]^64`` zastępuje sąsiedni punkt tej samej kraty."""
        lowest = PIXEL_MAX * np.minimum(patterns, 0.0).sum(axis=(1, 2))
        highest = PIXEL_MAX * np.maximum(patterns, 0.0).sum(axis=(1, 2))
        lowered = np.where(targets > highest, targets - self.delta, targets)
        return np.where(lowered < lowest, lowered + self.delta, lowered)

    @staticmethod
    def _shift_blocks(blocks: np.ndarray, patterns: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """POCS: obcięcie do ``[0, 255]`` i rzut na hiperpłaszczyznę ``⟨s, p⟩ = s̃`` wzdłuż ``p``."""
        shifted = blocks.copy()
        for _ in range(CLIP_COMPENSATION_STEPS):
            shifted = np.clip(shifted, PIXEL_MIN, PIXEL_MAX)
            residual = targets - np.einsum("nij,nij->n", shifted, patterns)
            shifted += residual[:, np.newaxis, np.newaxis] * patterns
        return shifted

    def _decode_projections(self, projections: np.ndarray, carriers: np.ndarray) -> np.ndarray:
        """Dekoder minimalnej odległości: bit kraty ``q(· + d(m)) − d(m)`` najbliższej ``ỹ``."""
        zeros = np.zeros(carriers.size, dtype=np.uint8)
        ones = np.ones(carriers.size, dtype=np.uint8)
        distance_to_zero = np.abs(projections - self._quantize_projections(projections, self._dither(carriers, zeros)))
        distance_to_one = np.abs(projections - self._quantize_projections(projections, self._dither(carriers, ones)))
        return (distance_to_one < distance_to_zero).astype(np.uint8)

    @staticmethod
    def _to_blocks(channel: np.ndarray) -> np.ndarray:
        grid = channel.reshape(BLOCKS_PER_SIDE, BLOCK_SIZE, BLOCKS_PER_SIDE, BLOCK_SIZE)
        return grid.swapaxes(1, 2).reshape(BLOCK_COUNT, BLOCK_SIZE, BLOCK_SIZE).copy()

    @staticmethod
    def _from_blocks(blocks: np.ndarray) -> np.ndarray:
        grid = blocks.reshape(BLOCKS_PER_SIDE, BLOCKS_PER_SIDE, BLOCK_SIZE, BLOCK_SIZE)
        return grid.swapaxes(1, 2).reshape(COVER_SIZE, COVER_SIZE)
