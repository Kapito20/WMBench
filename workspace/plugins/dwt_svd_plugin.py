"""
Algorytm: CCQ-SVD (Clipping-Compensated Quantized SVD), ślepy wariant LaiTsai-DWT-SVD-2010
(kwantyzacja QIM największej wartości osobliwej bloków 4x4 podpasm LH i HL pierwszego poziomu DWT).
Źródło naukowe: C.-C. Lai, C.-C. Tsai, "Digital Image Watermarking Using Discrete Wavelet
Transform and Singular Value Decomposition", IEEE Transactions on Instrumentation and
Measurement 59(11) (2010), s. 3060–3063, DOI: 10.1109/TIM.2010.2066770.
Domena: DWT-SVD (podpasma LH i HL pierwszego poziomu DWT kanału Y, SVD blokowe 4x4).
Typ ekstrakcji: Blind.

Opis działania i mapowanie pseudokodu (§II-C artykułu):
- Osadzanie, krok 1: jednopoziomowa DWT Haar, ``pywt.dwt2(..., mode="periodization")``
  → ``_decompose``. Podpasmo LH artykułu odpowiada tablicy ``cH``, HL – tablicy ``cV``
  z ``pywt``; ``cA`` i ``cD`` (LL, HH) pozostają nietknięte.
- Równanie (1): A^k = U^k·S^k·V^kᵀ, k ∈ {LH, HL} → ``_split_blocks``, ``_block_svd``
  (SVD każdego bloku 4x4 podpasma, ``np.linalg.svd`` na stosie bloków).
- Krok 3: W = W¹ + W², pierwsza połowa ładunku trafia do LH, druga do HL → ``_split_payload``.
- Równanie (2): S^k + α·W^k → kwantyzacja QIM największej wartości osobliwej S[0] bloku
  z krokiem Δ (``delta``): bit b ↦ najbliższy węzeł kraty Δ·(m + b/2) nie mniejszy od S[1]
  → ``_quantize_largest``.
- Równanie (3): A*^k = U^k·S_W^k·V^kᵀ → ``_recompose_blocks``, ``_merge_blocks``.
- Krok 6: odwrotna DWT z dwoma zmienionymi i dwoma niezmienionymi podpasmami, kompensacja
  obcinania, ``clip/round/uint8`` → ``_reconstruct``, ``_compensate_clipping``.
- Ekstrakcja, kroki 1–2 i równanie (4): ten sam potok DWT → bloki → SVD odebranego obrazu.
- Równanie (5) W*^k = (D*^k − S^k)/α → reguła najbliższego węzła: bit = parzystość
  round(2·S*[0]/Δ) → ``_decode_largest``.
- Krok 5: W* = W*¹ + W*² → konkatenacja bitów z LH i HL w ``extract()``.

Ograniczenia i pojemność:
- Jednostka nośna: blok 4x4 podpasma 256x256 (64 · 64 = 4096 bloków na podpasmo), jeden bit
  na blok, dwa podpasma: 8192 bitów (profile A i B). Bity powyżej pojemności nie są osadzane,
  a ``extract()`` dopełnia wynik zerami.
- Oznaczane są tylko bloki niosące bity, więc zniekształcenie rośnie z długością ładunku:
  profil B przy tej samej Δ ma PSNR niższy o ok. 6 dB niż profil A.
- Zmiana S[0] o d zmienia blok o d·u₁v₁ᵀ (norma Frobeniusa d), a po odwrotnej DWT Haar
  obszar 8x8 pikseli o tę samą energię; błąd zaokrąglenia do ``uint8`` przesuwa S[0]
  o pojedyncze jednostki, czyli znacznie mniej niż margines Δ/4.
- Kompensacja obcinania kosztuje na src/example.png ok. 4 dB PSNR (profil A: 44,5 → 40,4 dB
  na Y przy Δ = 52), bo przesuwa całe bloki 8x8 pikseli w obszarach nasyconych; bez niej
  BER bez ataku wynosi 0,0107.
- Falka jest stała (Haar, jak w artykule): kompensacja obcinania wymaga, by blok 8x8 pikseli
  był dokładnym nośnikiem bloków 4x4 podpasm, co zachodzi tylko dla Haar.
- Hiperparametry domyślne: seed=42, delta=52,0 (kalibracja: PSNR 40 ± 1 dB na
  src/example.png).

Odstępstwa od artykułu:
- Ładunek bitowy i wariant ślepy QIM zamiast addytywnego S^k + α·W^k
  z obrazem znaku: ekstrakcja (krok 3, D*^k = U_W^k·S*^k·V_W^kᵀ) wymaga U_W, V_W
  wyznaczonych z SVD macierzy S^k + α·W^k, czyli zakazanych danych z ładunku (atak
  niejednoznaczności), a równanie (5) dodatkowo S^k oryginału.
- SVD bloków 4x4 zamiast SVD całego podpasma: podpasmo 256x256 ma tylko 256 wartości
  osobliwych, a jedna wartość osobliwa niesie jeden bit (512 bitów na dwa podpasma < 1024
  bitów profilu A).
- Kolejność bloków to permutacja ``np.random.default_rng(seed)`` osobno w każdym podpasmie,
  aby ładunek krótszy od pojemności rozkładał zniekształcenie na cały obraz.
- Wymuszenie S'[0] ≥ S[1] (węzeł kraty podnoszony o Δ, gdy S'[0] < S[1]): bez tego największą
  wartością osobliwą zrekonstruowanego bloku byłaby S[1] i ekstrakcja odczytałaby inną wartość.
  Nierówność jest celowo nieostra: równość zachodzi tylko w bloku zerowym
  (S = 0; na src/example.png czarne obszary, 80 nośników profilu A), który dla bitu 0 pozostaje
  zerowy i odczytuje się poprawnie także po rozmyciu. Ostra nierówność nadałaby mu S'[0] = Δ,
  a kompensacja obcinania przesunęłaby czarny obszar 8x8 o ok. +26: PSNR profilu A 40,37 → 36,80 dB
  bez zysku odporności (powrót do 40 dB wymagałby Δ = 36 dla wszystkich nośników).
- Skutek wariantu QIM – brak niezmienniczości względem skalowania amplitudy: rozmycie gaussowskie
  3x3 tłumi S[0] bloków LH i HL o czynnik γ (mediana 0,31–0,44 na obrazach zbioru ``classic``).
  W gładkich obszarach S[0] nośnika < Δ/2, więc bity leżą na najniższych węzłach: bit 1 na Δ/2,
  bit 0 na Δ. Dla γ ∈ [1/4, 1/2) odczyt round(2·γ·S'[0]/Δ) zamienia je miejscami (Δ → bit 1,
  Δ/2 → bit 0), stąd BER > 0,5 zamiast ≈ 0,5: 0,747 na gładkim 4.2.01_splash (86 % nośników
  z S[0] < Δ/2, mediana γ 0,31), 0,555 na teksturowanym 4.2.03_mandrill. To własność kraty QIM,
  nie błąd implementacji; odporność na tę klasę ataków wymagałaby kwantyzacji niezmienniczej
  względem skali (np. RDM), której artykuł nie przewiduje.
- Kompensacja obcinania (brak w artykule): po odwrotnej DWT każdy blok 8x8 pikseli jest
  przesuwany o stałą tak, by mieścił się w [0, 255] → ``_compensate_clipping``. Stała
  zmienia tylko LL, więc S[0] bloków LH i HL zostaje nietknięte; bez niej ``np.clip``
  w obszarach nasyconych niszczył część modyfikacji (BER 0,0107 bez ataku).
- Siła ``delta`` jest krokiem kraty w jednostkach współczynników DWT, a nie współczynnikiem
  skali α ∈ [0,01; 0,09] z tabel I–II, który odnosi się do wartości pikseli obrazu znaku.
- Nośnikiem jest kanał Y z pomostu YCbCr o rozmiarze 512x512; artykuł używa szarej Leny
  256x256 i znaku 128x128.

Różnice względem wariantu najbliższego artykułowi O. Jane, E. Elbaşı, H. G. İlk (2014, DOI:
10.1016/S1665-6423(14)70091-4; wtyczka użytkownika o kluczu ``nblind_dwt_svd``); wspólne są tylko
pierwszy poziom DWT Haar i rozkład SVD:
- Podpasmo: LH i HL zamiast LL.
- SVD: bloki 4x4 (8192 bloki) zamiast jednego rozkładu podpasma 256x256.
- Reguła: kwantyzacja QIM największej wartości osobliwej bloku zamiast U·(S + α·W)·Vᵀ z obrazem znaku W.
- Odczyt: ślepy, z parzystości węzła kraty, zamiast rzutu Uᵀ·LL*·V − S na bazę SVD oryginału
  (``reference_image``) z progiem TH = 0,5.
- Pojemność i redundancja: 8192 bity po jednym bloku na bit zamiast 4096 bitów po 64 (profil A) albo
  16 (profil B) elementów W z głosowaniem większościowym.
- Siła: krok Δ = 52 zamiast współczynnika α = 7,0; tutaj PSNR spada z liczbą bitów (profil B o ok. 6 dB),
  tam zależy od udziału jedynek w ładunku.
- Obcinanie do [0, 255]: kompensacja bloków 8x8 pikseli; wariant artykułu jej nie ma.
- Klucz ``seed`` (permutacja bloków) istnieje tylko tutaj; wariant artykułu nie ma klucza.
"""

from typing import Any

import numpy as np
import pywt

from plugins.base_plugin import BasePlugin

COVER_SIZE: int = 512
PADDING_MODE: str = "periodization"
BLOCK_SIZE: int = 4
SUBBAND_SIZE: int = COVER_SIZE // 2
BLOCKS_PER_SIDE: int = SUBBAND_SIZE // BLOCK_SIZE
BLOCKS_PER_SUBBAND: int = BLOCKS_PER_SIDE * BLOCKS_PER_SIDE
CARRIER_SUBBANDS: int = 2
CAPACITY_BITS: int = CARRIER_SUBBANDS * BLOCKS_PER_SUBBAND
WAVELET: str = "haar"
PIXEL_BLOCK_SIZE: int = 2 * BLOCK_SIZE
PIXEL_BLOCKS_PER_SIDE: int = COVER_SIZE // PIXEL_BLOCK_SIZE
PIXEL_MAX: float = 255.0
MIN_SEED: int = 0
MAX_SEED: int = 2**31 - 1
MIN_DELTA: float = 4.0
MAX_DELTA: float = 512.0

PLUGIN_CONFIG: dict[str, Any] = {
    "name": "CCQ-SVD",
    "version": "1.0.0",
    "summary": "kwantyzacja QIM największej wartości osobliwej bloków 4x4 podpasm LH i HL pierwszego poziomu "
               "transformaty falkowej",
    "source": {
        "title": "Digital Image Watermarking Using Discrete Wavelet Transform and Singular Value Decomposition",
        "authors": ["C.-C. Lai", "C.-C. Tsai"],
        "year": 2010,
        "venue": "IEEE Transactions on Instrumentation and Measurement 59(11), s. 3060–3063",
        "identifier": "DOI 10.1109/TIM.2010.2066770",
    },
    "domain": "DWT-SVD",
    "supported_colorspaces": ["Grayscale"],
    "supported_profiles": ["Profile_A", "Profile_B"],
    "max_capacity_bits": CAPACITY_BITS,
    "is_blind": True,
    "requires_gpu": False,
    "params": {
        "seed": {"default": 42, "type": "int", "min": MIN_SEED, "max": MAX_SEED, "tunable": False,
                 "description": "Klucz: ziarno permutacji bloków w podpasmach LH i HL."},
        "delta": {"default": 52.0, "type": "float", "min": MIN_DELTA, "max": MAX_DELTA, "tunable": True, "symbol": "Δ",
                  "description": "Krok kraty QIM Δ największej wartości osobliwej bloku; "
                                 "większa Δ zwiększa zniekształcenie i odporność."},
    },
}


class WatermarkPlugin(BasePlugin):
    """Ślepe znakowanie przez QIM największej wartości osobliwej bloków podpasm LH i HL."""

    def __init__(self, seed: int = 42, delta: float = 52.0) -> None:
        """Zapamiętuje klucz i krok kwantyzacji.

        Raises:
            ValueError: Parametr poza zakresem lub zbiorem zadeklarowanym w ``PLUGIN_CONFIG["params"]``.
        """
        self._require_in_range("seed", seed, MIN_SEED, MAX_SEED)
        self._require_in_range("delta", delta, MIN_DELTA, MAX_DELTA)
        self.seed = seed
        self.delta = delta

    def embed(self, image: np.ndarray, payload_bits: np.ndarray) -> np.ndarray:
        """Osadza połowy ładunku w blokach podpasm LH i HL przez QIM wartości S[0].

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
        approximation, (horizontal, vertical, diagonal) = self._decompose(image)
        block_orders = self._block_orders()
        marked_subbands = [
            self._embed_subband(subband, half, order)
            for subband, half, order in zip((horizontal, vertical), self._split_payload(bits), block_orders)
        ]
        return self._reconstruct(approximation, (marked_subbands[0], marked_subbands[1], diagonal))

    def extract(
        self,
        watermarked_image: np.ndarray,
        expected_length: int = 1024,
        reference_image: np.ndarray | None = None,
    ) -> np.ndarray:
        """Odczytuje bity z parzystości najbliższego węzła kraty wartości S[0] bloków.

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
        embedded_length = min(expected_length, CAPACITY_BITS)
        if embedded_length == 0:
            return extracted
        _, (horizontal, vertical, _) = self._decompose(watermarked_image)
        halves = self._half_lengths(embedded_length)
        decoded = [
            self._decode_largest(self._block_svd(self._split_blocks(subband)[order[:length]])[1][:, 0])
            for subband, length, order in zip((horizontal, vertical), halves, self._block_orders())
        ]
        extracted[:embedded_length] = np.concatenate(decoded)
        return extracted

    def _decompose(self, channel: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        """Krok 1: ``(cA, (cH, cV, cD))`` pierwszego poziomu DWT; LH = ``cH``, HL = ``cV``."""
        approximation, details = pywt.dwt2(channel.astype(np.float64), WAVELET, mode=PADDING_MODE)
        return approximation, details

    def _reconstruct(self, approximation: np.ndarray, details: tuple[np.ndarray, ...]) -> np.ndarray:
        """Krok 6: odwrotna DWT, kompensacja obcinania i kwantyzacja do ``uint8``."""
        watermarked = pywt.idwt2((approximation, details), WAVELET, mode=PADDING_MODE)
        return np.clip(np.round(self._compensate_clipping(watermarked)), 0, 255).astype(np.uint8)

    @staticmethod
    def _compensate_clipping(channel: np.ndarray) -> np.ndarray:
        """Przesuwa każdy blok 8x8 pikseli o stałą tak, by mieścił się w [0, 255].

        Blok 8x8 pikseli to dokładnie nośnik bloków 4x4 podpasm Haar, a stała zmienia w nim
        tylko ``cA`` (detale Haar stałej są zerowe), więc S[0] bloków LH i HL zostaje
        nietknięte. Blok o rozpiętości > 255 jest centrowany.
        """
        blocks = channel.reshape(PIXEL_BLOCKS_PER_SIDE, PIXEL_BLOCK_SIZE, PIXEL_BLOCKS_PER_SIDE, PIXEL_BLOCK_SIZE)
        low = blocks.min(axis=(1, 3), keepdims=True)
        high = blocks.max(axis=(1, 3), keepdims=True)
        fitting_shift = np.where(low < 0, -low, np.where(high > PIXEL_MAX, PIXEL_MAX - high, 0.0))
        centering_shift = (PIXEL_MAX - low - high) / 2.0
        shift = np.where(high - low > PIXEL_MAX, centering_shift, fitting_shift)
        return (blocks + shift).reshape(COVER_SIZE, COVER_SIZE)

    def _block_orders(self) -> tuple[np.ndarray, np.ndarray]:
        """Permutacje bloków podpasm LH i HL wyznaczone z ``seed``."""
        rng = np.random.default_rng(self.seed)
        return rng.permutation(BLOCKS_PER_SUBBAND), rng.permutation(BLOCKS_PER_SUBBAND)

    @staticmethod
    def _half_lengths(payload_length: int) -> tuple[int, int]:
        """Krok 3: liczba bitów W¹ (LH) i W² (HL); nieparzysty nadmiar trafia do LH."""
        first = (payload_length + 1) // 2
        return first, payload_length - first

    def _split_payload(self, bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Krok 3: W = W¹ + W² jako dwie kolejne połowy wektora bitów."""
        first, _ = self._half_lengths(bits.size)
        return bits[:first], bits[first:]

    def _embed_subband(self, subband: np.ndarray, bits: np.ndarray, order: np.ndarray) -> np.ndarray:
        """Równania (1)–(3) dla jednego podpasma: SVD bloków, QIM S[0], złożenie."""
        blocks = self._split_blocks(subband)
        carriers = order[: bits.size]
        left, singular, right = self._block_svd(blocks[carriers])
        singular[:, 0] = self._quantize_largest(singular[:, 0], singular[:, 1], bits)
        blocks[carriers] = self._recompose_blocks(left, singular, right)
        return self._merge_blocks(blocks)

    @staticmethod
    def _split_blocks(subband: np.ndarray) -> np.ndarray:
        """Podział podpasma ``(256, 256)`` na bloki ``(4096, 4, 4)`` rastrowo."""
        grid = subband.reshape(BLOCKS_PER_SIDE, BLOCK_SIZE, BLOCKS_PER_SIDE, BLOCK_SIZE).swapaxes(1, 2)
        return grid.reshape(BLOCKS_PER_SUBBAND, BLOCK_SIZE, BLOCK_SIZE).copy()

    @staticmethod
    def _merge_blocks(blocks: np.ndarray) -> np.ndarray:
        """Złożenie bloków ``(4096, 4, 4)`` w podpasmo ``(256, 256)``."""
        grid = blocks.reshape(BLOCKS_PER_SIDE, BLOCKS_PER_SIDE, BLOCK_SIZE, BLOCK_SIZE).swapaxes(1, 2)
        return grid.reshape(SUBBAND_SIZE, SUBBAND_SIZE)

    @staticmethod
    def _block_svd(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Równania (1) i (4): ``U, S, Vᵀ`` każdego bloku; S malejąco."""
        left, singular, right = np.linalg.svd(blocks)
        return left, singular, right

    @staticmethod
    def _recompose_blocks(left: np.ndarray, singular: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Równanie (3): U·diag(S')·Vᵀ dla stosu bloków."""
        return left @ (singular[:, :, None] * right)

    def _quantize_largest(self, largest: np.ndarray, second: np.ndarray, bits: np.ndarray) -> np.ndarray:
        """Zastępstwo równania (2): najbliższy węzeł Δ·(m + b/2) nie mniejszy od S[1].

        Węzły tego samego bitu leżą co Δ, więc podniesienie o Δ zachowuje bit i kolejność
        malejącą wartości osobliwych wymaganą przez odczyt S[0] w ekstrakcji. Równość z S[1]
        nie zamienia kolejności i zachodzi tylko w bloku zerowym, który dla bitu 0 pozostaje
        zerowy.
        """
        offset = bits.astype(np.float64) * self.delta / 2.0
        quantized = np.round((largest - offset) / self.delta) * self.delta + offset
        return np.where(quantized < second, quantized + self.delta, quantized)

    def _decode_largest(self, largest: np.ndarray) -> np.ndarray:
        """Zastępstwo równania (5): parzystość najbliższego węzła kraty Δ/2 to bit."""
        return (np.round(2.0 * largest / self.delta).astype(np.int64) % 2).astype(np.uint8)
