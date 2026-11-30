"""
Algorytm: Kundur-DWT-1998 (kwantyzacja środkowego współczynnika trójki szczegółów h, v, d).
Źródło naukowe: D. Kundur, D. Hatzinakos, "Digital watermarking using multiresolution wavelet
decomposition", Proc. IEEE ICASSP 1998, vol. 5, s. 2969–2972, DOI: 10.1109/ICASSP.1998.678149.
Domena: DWT (wielopoziomowa, podpasma szczegółów kanału Y).
Typ ekstrakcji: Blind.

Opis działania i mapowanie pseudokodu:
- Krok 1 (Stage I): L-poziomowa DWT kanału Y, ``pywt.wavedec2(..., mode="periodization")``
  → ``_decompose``. Podpasma artykułu odpowiadają tablicom ``pywt``: h (poziome) → ``cH``,
  v (pionowe) → ``cV``, d (diagonalne) → ``cD``; aproksymacja f_{a,L} → ``cA`` (nietknięta).
  Trójki (h, v, d) pozycji (m, n) poziomu l → ``_stack_detail_bands``.
- Krok 2 (klucz): przypisanie bitu do każdej pozycji poziomu przez permutację ``seed``
  → ``_assign_bits_to_positions``, ``_level_assignments``.
- Równanie (1): sortowanie trójki f_k1 ≤ f_k2 ≤ f_k3 → ``_sort_triples``.
- Równanie (2): Δ = (f_k3 − f_k1) / (2Q − 1) → ``_bin_width``.
- Rys. 2 (Stage II): f_k2 przesuwany do najbliższego węzła f_k1 + k·Δ o nieparzystym k
  dla bitu 1 i parzystym k dla bitu 0 (−1 artykułu) → ``_quantize_middle``.
- Krok 3 (Stage III): odwrotna DWT, ``clip/round/uint8`` → ``_reconstruct``.
- Równanie (3) i §2.2 p. 2 (ekstrakcja): to samo sortowanie, najbliższy węzeł do r_k2,
  bit = parzystość jego numeru → ``_read_node_parity``.
- §2.2 p. 3: głosowanie większościowe po powtórzeniach, remis rozstrzyga losowanie
  → ``_majority_vote``. Tryby ekstrakcji z §4 (wszystkie poziomy / tylko najgrubszy)
  → parametr ``extraction_levels``.
- Równanie (4) (współczynnik korelacji ρ = NCC dla bitów ±1) i analiza z §3 (P_fp, P_fn)
  to ocena wyniku liczona w ``core.metrics``.

Ograniczenia i pojemność:
- Pojemność = liczba pozycji najgrubszego poziomu: (512 / 2^L)² (L = 3: 4096 bitów,
  profile A i B; L = 4: 1024 bity). Każdy poziom niesie komplet bitów, więc bit ma
  4^(L−l) powtórzeń na poziomie l (profil A, L = 3: 64 + 16 + 4 = 84 głosy).
- Oznaczane są wszystkie pozycje niezależnie od długości ładunku, więc zniekształcenie
  (PSNR) nie zależy od profilu. Bity powyżej pojemności nie są osadzane, a ``extract()``
  dopełnia wynik zerami.
- Margines błędu Δ/2 zależy od lokalnego kontrastu trójki: w gładkich obszarach siatka
  jest bardzo gęsta, dlatego metoda jest wrażliwa na szum i kompresję.
- Tryb ``extraction_levels="coarsest"`` (rys. 3) pomija głosy drobnych poziomów, najbardziej
  podatnych na ataki: średni BER profilu A na 6 obrazach po JPEG 0,29 → 0,10, po rozmyciu
  gaussowskim 0,29 → 0,07, kosztem BER 0,005 bez ataku.
- Hiperparametry domyślne: seed=42, wavelet="db5" (Daubechies 10-pt z §4), level=3,
  q=3 (kalibracja: PSNR 40 ± 1 dB na src/example.png),
  extraction_levels="all".

Odstępstwa od artykułu:
- Klucz: zamiast losowej maski binarnej wybierającej pozycje oznaczane są wszystkie pozycje,
  a klucz ``seed`` to osobna permutacja na każdym poziomie przypisująca pozycji bit
  ``i mod N``; dzięki temu każdy poziom zawiera komplet bitów i możliwa jest ekstrakcja
  z samego najgrubszego poziomu (tryb „coarsest” z §4).
- Domyślnie Q = 3 zamiast Q = 4 z §4: Q = 4 daje na src/example.png PSNR powyżej 41 dB,
  a benchmark porównuje wtyczki przy PSNR 40 ± 1 dB.
- Bity {0, 1} zamiast {−1, 1}: 0 odpowiada −1 (węzły o parzystym k).
- Pozycje z Δ = 0 (trzy równe współczynniki) nie przenoszą bitu i nie głosują; artykuł
  tego przypadku nie rozważa.
- Węzeł docelowy jest ograniczany do [f_k1, f_k3] (k ∈ [bit, 2Q − 2 + bit]), aby f_k2
  pozostał współczynnikiem środkowym, a dekoder odtworzył tę samą siatkę.
- Remis w głosowaniu rozstrzyga ``np.random.default_rng(seed)`` (deterministycznie).
- Brak kompensacji obcinania do [0, 255] i zaokrąglenia do uint8 (artykuł ich nie
  rozważa); błąd ±0,5 piksela jest pokrywany przez głosowanie większościowe (BER = 0 bez
  ataku w trybie „all” dla profilu A; profil B ma 21 głosów na bit i na src/example.png
  BER 0,0078 bez ataku – pozycje z małym Δ w gładkich obszarach).
- Nośnikiem jest kanał Y z pomostu YCbCr o rozmiarze 512x512; artykuł używa obrazu
  szarego „barb”.
"""

from typing import Any

import numpy as np
import pywt

from plugins.base_plugin import BasePlugin

COVER_SIZE: int = 512
PADDING_MODE: str = "periodization"
MIN_BIN_WIDTH: float = 1e-9
MIN_SEED: int = 0
MAX_SEED: int = 2**31 - 1
MIN_LEVEL: int = 1
MAX_LEVEL: int = 4
DEFAULT_LEVEL: int = 3
MIN_Q: int = 1
MAX_Q: int = 32
WAVELET_CHOICES: list[str] = ["haar", "db2", "db3", "db4", "db5", "db6", "db8", "sym4", "coif2"]
EXTRACTION_LEVEL_CHOICES: list[str] = ["all", "coarsest"]


def _coarsest_position_count(level: int) -> int:
    """Liczba pozycji (m, n) najgrubszego poziomu dekompozycji obrazu 512x512."""
    side = COVER_SIZE >> level
    return side * side


PLUGIN_CONFIG: dict[str, Any] = {
    "name": "DWT",
    "version": "1.0.0",
    "summary": "kwantyzacja środkowego współczynnika trójki szczegółów poziomych, pionowych i diagonalnych "
               "wielopoziomowej transformaty falkowej",
    "source": {
        "title": "Digital watermarking using multiresolution wavelet decomposition",
        "authors": ["D. Kundur", "D. Hatzinakos"],
        "year": 1998,
        "venue": "Proc. IEEE ICASSP 1998, vol. 5, s. 2969–2972",
        "identifier": "DOI 10.1109/ICASSP.1998.678149",
    },
    "domain": "DWT",
    "supported_colorspaces": ["Grayscale"],
    "supported_profiles": ["Profile_A", "Profile_B"],
    "max_capacity_bits": _coarsest_position_count(DEFAULT_LEVEL),
    "is_blind": True,
    "requires_gpu": False,
    "params": {
        "seed": {"default": 42, "type": "int", "min": MIN_SEED, "max": MAX_SEED, "tunable": False,
                 "description": "Klucz: ziarno permutacji przypisującej bity pozycjom każdego poziomu "
                                "oraz losowania przy remisie głosów."},
        "wavelet": {"default": "db5", "type": "str", "choices": WAVELET_CHOICES, "tunable": False,
                    "description": "Falka dekompozycji (artykuł: Daubechies 10-pt = db5)."},
        "level": {"default": DEFAULT_LEVEL, "type": "int", "min": MIN_LEVEL, "max": MAX_LEVEL, "tunable": True,
                  "symbol": "L",
                  "description": "Liczba poziomów dekompozycji L; pojemność = (512 / 2^L)^2 bitów."},
        "q": {"default": 3, "type": "int", "min": MIN_Q, "max": MAX_Q, "tunable": True, "symbol": "Q",
              "description": "Parametr kwantyzacji Q z równania (2); większe Q zagęszcza siatkę "
                             "i monotonicznie zmniejsza zniekształcenie oraz odporność."},
        "extraction_levels": {"default": "all", "type": "str", "choices": EXTRACTION_LEVEL_CHOICES, "tunable": True,
                              "description": "Poziomy głosujące przy ekstrakcji (rozdz. 4 i rys. 3 artykułu): "
                                             "wszystkie albo tylko najgrubszy; coarsest zwiększa odporność na JPEG, "
                                             "szum i filtrację "
                                             "kosztem mniejszej liczby głosów na bit, bez wpływu na zniekształcenie."},
    },
}


class WatermarkPlugin(BasePlugin):
    """Ślepe znakowanie przez kwantyzację środkowego z trzech współczynników szczegółów DWT."""

    def __init__(
        self,
        seed: int = 42,
        wavelet: str = "db5",
        level: int = DEFAULT_LEVEL,
        q: int = 3,
        extraction_levels: str = "all",
    ) -> None:
        """Zapamiętuje klucz i parametry dekompozycji.

        Raises:
            ValueError: Parametr poza zakresem lub zbiorem zadeklarowanym w ``PLUGIN_CONFIG["params"]``.
        """
        self._require_in_range("seed", seed, MIN_SEED, MAX_SEED)
        self._require_in_range("level", level, MIN_LEVEL, MAX_LEVEL)
        self._require_in_range("q", q, MIN_Q, MAX_Q)
        self._require_choice("wavelet", wavelet, WAVELET_CHOICES)
        self._require_choice("extraction_levels", extraction_levels, EXTRACTION_LEVEL_CHOICES)
        self.seed = seed
        self.wavelet = wavelet
        self.level = level
        self.q = q
        self.extraction_levels = extraction_levels

    def effective_capacity_bits(self) -> int:
        """Pojemność przy bieżących parametrach: liczba pozycji najgrubszego poziomu."""
        return _coarsest_position_count(self.level)

    def embed(self, image: np.ndarray, payload_bits: np.ndarray) -> np.ndarray:
        """Osadza komplet bitów w trójkach szczegółów każdego poziomu DWT.

        Args:
            image: Kanał Y ``(512, 512)``, ``uint8``.
            payload_bits: Wektor ``(N,)`` bitów ``{0, 1}``.

        Returns:
            Kanał Y ze znakiem wodnym ``(512, 512)``, ``uint8``.
        """
        self._validate_image(image)
        bits = self._validate_payload(payload_bits)[: self.effective_capacity_bits()]
        if bits.size == 0:
            return image.copy()
        coefficients = self._decompose(image)
        detail_levels = coefficients[1:]
        assignments = self._level_assignments(detail_levels, bits.size, np.random.default_rng(self.seed))
        marked_levels = [
            self._unstack_detail_bands(
                self._quantize_middle(self._stack_detail_bands(bands), bits[assignment]),
                bands[0].shape,
            )
            for bands, assignment in zip(detail_levels, assignments)
        ]
        return self._reconstruct([coefficients[0], *marked_levels])

    def extract(
        self,
        watermarked_image: np.ndarray,
        expected_length: int = 1024,
        reference_image: np.ndarray | None = None,
    ) -> np.ndarray:
        """Odczytuje bity głosowaniem większościowym po pozycjach, które je przenoszą.

        Args:
            watermarked_image: Kanał Y ``(512, 512)``, ``uint8``, potencjalnie po ataku.
            expected_length: Liczba bitów do wyodrębnienia (1024 / 4096 dla profili A / B).
            reference_image: Ignorowany (wtyczka ślepa).

        Returns:
            Wektor ``(expected_length,)`` o wartościach ``{0, 1}``, ``uint8``; bity powyżej
            pojemności są zerami.
        """
        self._validate_image(watermarked_image)
        if expected_length < 0:
            raise ValueError(f"expected_length musi być nieujemne, otrzymano: {expected_length}.")
        extracted = np.zeros(expected_length, dtype=np.uint8)
        embedded_length = min(expected_length, self.effective_capacity_bits())
        if embedded_length == 0:
            return extracted
        detail_levels = self._decompose(watermarked_image)[1:]
        rng = np.random.default_rng(self.seed)
        assignments = self._level_assignments(detail_levels, embedded_length, rng)
        voting_levels = 1 if self.extraction_levels == "coarsest" else len(detail_levels)
        votes = np.zeros(embedded_length)
        for bands, assignment in zip(detail_levels[:voting_levels], assignments):
            bits, usable = self._read_node_parity(self._stack_detail_bands(bands))
            votes += np.bincount(
                assignment[usable], weights=2.0 * bits[usable] - 1.0, minlength=embedded_length
            )
        extracted[:embedded_length] = self._majority_vote(votes, rng)
        return extracted

    def _decompose(self, channel: np.ndarray) -> list[Any]:
        """Stage I: ``[cA_L, (cH_L, cV_L, cD_L), …, (cH_1, cV_1, cD_1)]``."""
        return pywt.wavedec2(channel.astype(np.float64), self.wavelet, mode=PADDING_MODE, level=self.level)

    def _reconstruct(self, coefficients: list[Any]) -> np.ndarray:
        """Stage III: odwrotna DWT i kwantyzacja do ``uint8``."""
        watermarked = pywt.waverec2(coefficients, self.wavelet, mode=PADDING_MODE)
        return np.clip(np.round(watermarked), 0, 255).astype(np.uint8)

    @staticmethod
    def _stack_detail_bands(bands: tuple[np.ndarray, ...]) -> np.ndarray:
        """Układa podpasma ``(cH, cV, cD)`` w tablicę trójek ``(P, 3)``."""
        return np.stack(bands, axis=-1).reshape(-1, 3)

    @staticmethod
    def _unstack_detail_bands(triples: np.ndarray, shape: tuple[int, ...]) -> tuple[np.ndarray, ...]:
        """Odtwarza podpasma ``(cH, cV, cD)`` z tablicy trójek."""
        return tuple(np.moveaxis(triples.reshape(*shape, 3), -1, 0))

    @classmethod
    def _level_assignments(
        cls, detail_levels: list[Any], payload_length: int, rng: np.random.Generator
    ) -> list[np.ndarray]:
        """Indeks bitu dla każdej pozycji każdego poziomu, od najgrubszego.

        Permutacje wszystkich poziomów są losowane zawsze w tej samej kolejności, aby stan
        ``rng`` po nich nie zależał od trybu ekstrakcji.
        """
        return [
            cls._assign_bits_to_positions(bands[0].size, payload_length, rng) for bands in detail_levels
        ]

    @staticmethod
    def _assign_bits_to_positions(
        position_count: int, payload_length: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Pozycja o numerze ``i`` w tajnej permutacji przenosi bit ``i mod N``."""
        assignment = np.empty(position_count, dtype=np.int64)
        assignment[rng.permutation(position_count)] = np.arange(position_count) % payload_length
        return assignment

    @staticmethod
    def _sort_triples(triples: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Równania (1) i (3): zwraca f_k1, f_k3 i kolumnę współczynnika środkowego f_k2."""
        rows = np.arange(len(triples))
        order = np.argsort(triples, axis=1)
        return triples[rows, order[:, 0]], triples[rows, order[:, 2]], order[:, 1]

    def _bin_width(self, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        """Równanie (2): Δ = (f_k3 − f_k1) / (2Q − 1)."""
        return (high - low) / (2 * self.q - 1)

    def _quantize_middle(self, triples: np.ndarray, bits: np.ndarray) -> np.ndarray:
        """Rys. 2: przesuwa f_k2 do najbliższego węzła f_k1 + k·Δ o parzystości k równej bitowi."""
        low, high, middle_column = self._sort_triples(triples)
        delta = self._bin_width(low, high)
        usable = delta > MIN_BIN_WIDTH
        rows = np.flatnonzero(usable)
        bits = bits[usable].astype(np.float64)
        low, delta, middle_column = low[usable], delta[usable], middle_column[usable]
        position = (triples[rows, middle_column] - low) / delta
        node = bits + 2 * np.round((position - bits) / 2)
        # k ∈ [bit, 2Q − 2 + bit] utrzymuje węzeł w [f_k1, f_k3], więc kolejność trójki się nie zmienia.
        node = np.clip(node, bits, 2 * self.q - 2 + bits)
        marked = triples.copy()
        marked[rows, middle_column] = low + node * delta
        return marked

    def _read_node_parity(self, triples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """§2.2 p. 2: parzystość numeru węzła najbliższego r_k2 oraz maska pozycji z Δ > 0."""
        ordered = np.sort(triples, axis=1)
        low, middle, high = ordered[:, 0], ordered[:, 1], ordered[:, 2]
        delta = self._bin_width(low, high)
        usable = delta > MIN_BIN_WIDTH
        node = np.round((middle - low) / np.where(usable, delta, 1.0))
        return node.astype(np.int64) % 2, usable

    @staticmethod
    def _majority_vote(votes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """§2.2 p. 3: bit o przewadze głosów; remis rozstrzyga losowanie."""
        random_guess = rng.integers(0, 2, size=votes.size)
        return np.where(votes == 0, random_guess, votes > 0).astype(np.uint8)
