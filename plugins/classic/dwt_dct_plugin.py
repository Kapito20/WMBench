"""
Algorytm: Singh-DWT-DCT-2017 (multiplikatywna modulacja największych współczynników
średnich częstotliwości DCT bloków aproksymacji DWT).
Źródło naukowe: A. K. Singh, "Improved hybrid algorithm for robust and imperceptible multiple
watermarking using digital images", Multimedia Tools and Applications 76 (2017), s. 8881–8900,
DOI: 10.1007/s11042-016-3514-z.
Domena: DWT-DCT (aproksymacja pierwszego poziomu DWT kanału Y, DCT blokowa 8x8).
Typ ekstrakcji: Non-Blind (nieślepa; wymaga oryginalnego nośnika ``reference_image``, jak równanie (12)
artykułu).

Opis działania i mapowanie pseudokodu:
- §4.1 STEP 3: pierwszy poziom DWT nośnika falką Haar, ``pywt.dwt2(..., mode="periodization")``
  → ``_decompose``. Podpasmo A_c artykułu (aproksymacja) odpowiada tablicy ``cA`` z ``pywt``;
  podpasma H_c, V_c, D_c (``cH``, ``cV``, ``cD``) pozostają nietknięte.
- §4.1 STEP 4: DCT podpasma A_c → ``_block_dct`` (bloki 8x8, DCT ortonormalna).
- §4.3: znak dodawany do największych współczynników podpasma → ``_select_carriers``
  (największe |f| wśród współczynników średnich częstotliwości, wyznaczane z nośnika).
- Równanie (11): f'(m, n) = f(m, n) + α·f(m, n)·w(k), w(k) ∈ {−1, +1} → ``_modulate_carriers``.
- §4.1 STEP 8: odwrotna DCT, potem odwrotna DWT, ``clip/round/uint8`` → ``_block_idct``,
  ``_reconstruct``.
- Równanie (12) i w_e(k) = sgn(w_r(k)): w_r(k) = (f'(m, n) − f(m, n)) / (α·f(m, n)), gdzie f
  pochodzi z DWT-DCT oryginalnego nośnika (``reference_image``) → ``_demodulate_carriers``.
- Równania (7)–(10) (PSNR, MSE, NC, BER) to ocena wyniku liczona w ``core.metrics``.

Ograniczenia i pojemność:
- Jednostka nośna: współczynnik DCT o sumie indeksów u + v ∈ [3, 6] w bloku 8x8 podpasma
  ``cA`` 256x256: 32 · 32 · 15 = 15 360 bitów (profile A i B). Bity powyżej pojemności nie
  są osadzane, a ``extract()`` dopełnia wynik zerami.
- Zbiór nośników zależy od długości ładunku: N bitów trafia do N największych |f| nośnika,
  więc profil B sięga po słabsze współczynniki niż profil A.
- Zmiana c współczynnika DCT bloku 8x8 w ``cA`` rozkłada się na obszar 16x16 pikseli z
  amplitudą ≤ c/8; przy c < 4 zaokrąglenie do ``uint8`` przywraca oryginalne piksele i bit
  znika w całości, stąd dolny próg ``min_change``.
- Hiperparametry domyślne: seed=42, wavelet="haar" (artykuł), alpha=0,21 (kalibracja: PSNR
  40 ± 1 dB na src/example.png), min_change=8,0.

Odstępstwa od artykułu:
- Ładunek bitowy zamiast logo-obrazu: ścieżka obrazowa artykułu (§4.1 STEP 5–7, §4.2) osadza
  wartości osobliwe znaku S_c + α·S_w i do ekstrakcji potrzebuje U_w, V_w znaku, co jest
  zakazanymi danymi z ładunku. Bity są osadzane regułą (11)–(12) z
  §4.3–4.4 artykułu (ścieżka tekstowa), przeniesioną do dziedziny DWT-DCT ścieżki obrazowej.
- Bez SVD: dla ortonormalnej DCT wartości osobliwe C·A·Cᵀ są równe wartościom osobliwym A,
  więc SVD współczynników DCT sprowadza schemat do DWT-SVD (wtyczka ``dwt_svd``), a krok DCT nie
  miałby wpływu na wynik.
- DCT blokowa 8x8 zamiast DCT całego podpasma A_c: jednostki nośne to bloki 8x8 podpasma,
  lokalny wybór współczynników średnich częstotliwości.
- Nośniki: współczynniki średnich częstotliwości (u + v ∈ [3, 6]) bloków ``cA`` zamiast
  największych współczynników podpasma diagonalnego drugiego poziomu; artykuł osadza w
  aproksymacji tylko logo, a pasmo średnie omija składową DC (jasność bloku) i najwyższe
  częstotliwości usuwane przez JPEG.
- Dolny próg zmiany: |f' − f| = max(α·|f|, ``min_change``) ze znakiem w(k)·sgn(f); artykuł
  nie rozważa strefy martwej zaokrąglenia (sekcja „Ograniczenia”). Dla f = 0 przyjęto
  sgn(f) = +1. Reguła odczytu (12) jest równoważna znakowi (f' − f)·sgn(f).
- Kolejność bitów: bit i trafia do nośnika o numerze ``permutation(N)[i]`` na liście N
  największych |f| (klucz ``seed``).
- Brak szyfrowania (5)–(6): kontrakt przenosi gotowy wektor bitów, a aplikacja nie szyfruje ładunku.
- Brak kompensacji obcinania do [0, 255] (artykuł jej nie przewiduje): w blokach obejmujących
  pełny zakres jasności obcięcie zmienia odczyt pojedynczych bitów profilu B.
- α = 0,21 zamiast 0,05 z tabel 2–3: wartość z artykułu dotyczy innej reguły (SVD) i na
  src/example.png daje PSNR powyżej 41 dB.
- Nośnikiem jest kanał Y z pomostu YCbCr o rozmiarze 512x512; artykuł używa obrazów szarych.
"""

from typing import Any

import numpy as np
import pywt
from scipy.fft import dctn, idctn

from plugins.base_plugin import BasePlugin

COVER_SIZE: int = 512
PADDING_MODE: str = "periodization"
BLOCK_SIZE: int = 8
APPROXIMATION_SIZE: int = COVER_SIZE // 2
BLOCKS_PER_SIDE: int = APPROXIMATION_SIZE // BLOCK_SIZE
MID_BAND_MIN_INDEX_SUM: int = 3
MID_BAND_MAX_INDEX_SUM: int = 6
WAVELET_CHOICES: list[str] = ["haar", "db2", "db3", "db4", "db5", "sym4", "coif2"]
MIN_SEED: int = 0
MAX_SEED: int = 2**31 - 1
MIN_ALPHA: float = 0.001
MAX_ALPHA: float = 0.9
MIN_MIN_CHANGE: float = 0.0
MAX_MIN_CHANGE: float = 64.0


def _mid_band_positions() -> np.ndarray:
    """Płaskie indeksy (u·8 + v) współczynników średnich częstotliwości bloku 8x8."""
    rows, cols = np.indices((BLOCK_SIZE, BLOCK_SIZE))
    index_sum = rows + cols
    return np.flatnonzero((index_sum >= MID_BAND_MIN_INDEX_SUM) & (index_sum <= MID_BAND_MAX_INDEX_SUM))


MID_BAND: np.ndarray = _mid_band_positions()
CAPACITY_BITS: int = BLOCKS_PER_SIDE * BLOCKS_PER_SIDE * MID_BAND.size

PLUGIN_CONFIG: dict[str, Any] = {
    "name": "DWT-DCT",
    "version": "1.0.0",
    "summary": "multiplikatywna modulacja największych współczynników średnich częstotliwości transformaty "
               "kosinusowej bloków aproksymacji falkowej",
    "source": {
        "title": "Improved hybrid algorithm for robust and imperceptible multiple watermarking using digital images",
        "authors": ["A. K. Singh"],
        "year": 2017,
        "venue": "Multimedia Tools and Applications 76, s. 8881–8900",
        "identifier": "DOI 10.1007/s11042-016-3514-z",
    },
    "domain": "DWT-DCT",
    "supported_colorspaces": ["Grayscale"],
    "supported_profiles": ["Profile_A", "Profile_B"],
    "max_capacity_bits": CAPACITY_BITS,
    "is_blind": False,
    "requires_gpu": False,
    "params": {
        "seed": {"default": 42, "type": "int", "min": MIN_SEED, "max": MAX_SEED, "tunable": False,
                 "description": "Klucz: ziarno permutacji przypisującej bity nośnikom."},
        "wavelet": {"default": "haar", "type": "str", "choices": WAVELET_CHOICES, "tunable": False,
                    "description": "Falka pierwszego poziomu DWT (artykuł: Haar)."},
        "alpha": {"default": 0.21, "type": "float", "min": MIN_ALPHA, "max": MAX_ALPHA, "tunable": True, "symbol": "α",
                  "description": "Siła α z równania (11): względna zmiana współczynnika; "
                                 "większa α monotonicznie zwiększa zniekształcenie i odporność."},
        "min_change": {"default": 8.0, "type": "float", "min": MIN_MIN_CHANGE, "max": MAX_MIN_CHANGE, "tunable": False,
                       "description": "Dolny próg |f' − f| chroniący bit przed strefą martwą "
                                      "zaokrąglenia do uint8 (odstępstwo od artykułu)."},
    },
}


class WatermarkPlugin(BasePlugin):
    """Nieślepe znakowanie przez modulację współczynników DCT bloków aproksymacji DWT."""

    def __init__(
        self,
        seed: int = 42,
        wavelet: str = "haar",
        alpha: float = 0.21,
        min_change: float = 8.0,
    ) -> None:
        """Zapamiętuje klucz, falkę i siłę osadzania.

        Raises:
            ValueError: Parametr poza zakresem lub zbiorem zadeklarowanym w ``PLUGIN_CONFIG["params"]``.
        """
        self._require_in_range("seed", seed, MIN_SEED, MAX_SEED)
        self._require_in_range("alpha", alpha, MIN_ALPHA, MAX_ALPHA)
        self._require_in_range("min_change", min_change, MIN_MIN_CHANGE, MAX_MIN_CHANGE)
        self._require_choice("wavelet", wavelet, WAVELET_CHOICES)
        self.seed = seed
        self.wavelet = wavelet
        self.alpha = alpha
        self.min_change = min_change

    def embed(self, image: np.ndarray, payload_bits: np.ndarray) -> np.ndarray:
        """Osadza bity w największych współczynnikach średnich częstotliwości DCT podpasma ``cA``.

        Args:
            image: Kanał Y ``(512, 512)``, ``uint8``.
            payload_bits: Wektor ``(N,)`` bitów ``{0, 1}``.

        Returns:
            Kanał Y ze znakiem wodnym ``(512, 512)``, ``uint8``.
        """
        self._validate_image(image)
        bits = self._validate_payload(payload_bits)[:CAPACITY_BITS]
        if bits.size == 0:
            return image.copy()
        approximation, details = self._decompose(image)
        coefficients = self._block_dct(approximation).reshape(-1)
        carriers = self._select_carriers(coefficients, bits.size)
        coefficients[carriers] = self._modulate_carriers(coefficients[carriers], bits)
        marked_approximation = self._block_idct(coefficients.reshape(-1, BLOCK_SIZE, BLOCK_SIZE))
        return self._reconstruct(marked_approximation, details)

    def extract(
        self,
        watermarked_image: np.ndarray,
        expected_length: int = 1024,
        reference_image: np.ndarray | None = None,
    ) -> np.ndarray:
        """Odczytuje bity ze znaku zmiany nośników względem oryginalnego nośnika.

        Args:
            watermarked_image: Kanał Y ``(512, 512)``, ``uint8``, potencjalnie po ataku.
            expected_length: Liczba bitów do wyodrębnienia (1024 / 4096 dla profili A / B).
            reference_image: Oryginalny kanał Y nośnika ``(512, 512)``, ``uint8``.

        Returns:
            Wektor ``(expected_length,)`` o wartościach ``{0, 1}``, ``uint8``; bity powyżej
            pojemności są zerami.

        Raises:
            ValueError: Brak ``reference_image`` lub niepoprawne wejście.
        """
        if reference_image is None:
            raise ValueError("Wtyczka nieślepa: extract() wymaga reference_image (oryginalnego nośnika).")
        self._validate_image(watermarked_image, "watermarked_image")
        self._validate_image(reference_image, "reference_image")
        if expected_length < 0:
            raise ValueError(f"expected_length musi być nieujemne, otrzymano: {expected_length}.")
        extracted = np.zeros(expected_length, dtype=np.uint8)
        embedded_length = min(expected_length, CAPACITY_BITS)
        if embedded_length == 0:
            return extracted
        original = self._block_dct(self._decompose(reference_image)[0]).reshape(-1)
        received = self._block_dct(self._decompose(watermarked_image)[0]).reshape(-1)
        carriers = self._select_carriers(original, embedded_length)
        extracted[:embedded_length] = self._demodulate_carriers(received[carriers], original[carriers])
        return extracted

    def _decompose(self, channel: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        """§4.1 STEP 3: ``(cA, (cH, cV, cD))`` pierwszego poziomu DWT."""
        approximation, details = pywt.dwt2(channel.astype(np.float64), self.wavelet, mode=PADDING_MODE)
        return approximation, details

    def _reconstruct(self, approximation: np.ndarray, details: tuple[np.ndarray, ...]) -> np.ndarray:
        """§4.1 STEP 8: odwrotna DWT i kwantyzacja do ``uint8``."""
        watermarked = pywt.idwt2((approximation, details), self.wavelet, mode=PADDING_MODE)
        return np.clip(np.round(watermarked), 0, 255).astype(np.uint8)

    @staticmethod
    def _block_dct(approximation: np.ndarray) -> np.ndarray:
        """§4.1 STEP 4: ortonormalna DCT bloków 8x8 podpasma, wynik ``(1024, 8, 8)`` rastrowo."""
        blocks = approximation.reshape(BLOCKS_PER_SIDE, BLOCK_SIZE, BLOCKS_PER_SIDE, BLOCK_SIZE).swapaxes(1, 2)
        return dctn(blocks.reshape(-1, BLOCK_SIZE, BLOCK_SIZE), axes=(1, 2), norm="ortho")

    @staticmethod
    def _block_idct(coefficients: np.ndarray) -> np.ndarray:
        """Odwrotna DCT bloków i złożenie podpasma ``(256, 256)``."""
        blocks = idctn(coefficients, axes=(1, 2), norm="ortho")
        grid = blocks.reshape(BLOCKS_PER_SIDE, BLOCKS_PER_SIDE, BLOCK_SIZE, BLOCK_SIZE).swapaxes(1, 2)
        return grid.reshape(APPROXIMATION_SIZE, APPROXIMATION_SIZE)

    def _select_carriers(self, original_coefficients: np.ndarray, payload_length: int) -> np.ndarray:
        """§4.3: indeksy nośników bitów 0..N−1 wśród N największych |f| pasma średniego.

        Wybór zależy wyłącznie od oryginalnego nośnika, więc ``extract()`` odtwarza go z
        ``reference_image``.
        """
        band_indices = (
            np.arange(BLOCKS_PER_SIDE * BLOCKS_PER_SIDE)[:, None] * BLOCK_SIZE * BLOCK_SIZE + MID_BAND
        ).ravel()
        strongest = band_indices[
            np.argsort(-np.abs(original_coefficients[band_indices]), kind="stable")[:payload_length]
        ]
        return strongest[np.random.default_rng(self.seed).permutation(payload_length)]

    @staticmethod
    def _polarity(original: np.ndarray) -> np.ndarray:
        """sgn(f) z przyjęciem +1 dla f = 0."""
        return np.where(original >= 0, 1.0, -1.0)

    def _modulate_carriers(self, original: np.ndarray, bits: np.ndarray) -> np.ndarray:
        """Równanie (11): f' = f + α·f·w(k), z dolnym progiem |f' − f| ≥ ``min_change``."""
        antipodal = 2.0 * bits.astype(np.float64) - 1.0
        magnitude = np.maximum(self.alpha * np.abs(original), self.min_change)
        return original + antipodal * self._polarity(original) * magnitude

    def _demodulate_carriers(self, received: np.ndarray, original: np.ndarray) -> np.ndarray:
        """Równanie (12): bit 1, gdy sgn((f' − f) / (α·f)) = +1, czyli (f' − f)·sgn(f) > 0."""
        return ((received - original) * self._polarity(original) > 0).astype(np.uint8)
