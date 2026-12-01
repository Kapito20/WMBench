"""
Algorytm: COCOA (Content and Contrast Aware Visible Watermarking w dziedzinie DWT).
Źródło naukowe: M.-J. Tsai, "A visible watermarking algorithm based on the content and contrast
aware (COCOA) technique", Journal of Visual Communication and Image Representation 20 (2009),
s. 323–338, DOI: 10.1016/j.jvcir.2009.03.011.
Domena: DWT (5-poziomowa biortogonalna transformata falkowa CDF 9/7 kanału Y).
Typ ekstrakcji: Non-Blind (nieślepa; znak wodny jest z definicji widoczny dla oka, a metoda
``extract()`` realizuje dokładne algebraiczne odwrócenie równania (10) z użyciem oryginalnego
nośnika ``reference_image`` w celu zgodności z kontraktem ``BasePlugin``).

Opis działania i mapowanie pseudokodu (§3.1–§3.3.1 artykułu):
- Krok 1 (§3.3.1 p. 1): konwersja RGB → YCbCr i przekazanie kanału luminancji Y (512x512)
  wykonywana jest przez ``ImageManager`` (``supported_colorspaces = ["Grayscale"]``).
- Krok 2 (§3.3.1 p. 2): 5-poziomowa biortogonalna DWT 9/7 (``bior4.4``) kanału Y nośnika (X)
  oraz przeskalowanego do 512x512 obrazu logo znaku wodnego (S) → ``_decompose``,
  ``_bits_to_watermark_image``.
- Krok 3 (§3.1, rys. 2(b), tabela 1, równ. 9): wyznaczenie wag globalnych ``α_{λ,θ}`` i
  ``β_{λ,θ}`` z 11-elementowej maski CSF (``CSF_WEIGHTS``) oraz amplitud funkcji bazowych
  falki 9/7 (``BASIS_AMPLITUDES``) z ograniczeniem ``β_{λ,θ} ≤ beta_cap`` (domyślnie 0,2)
  i ``α_{λ,θ} = 1 − β_{λ,θ}`` → ``_subband_weights``.
- Krok 4 (§3.2.2, równ. 6): obliczenie stacjonarnej funkcji widoczności szumu NVF dla modelu
  uogólnionego rozkładu Gaussa (GG) w oknie 3x3 z parametrem kształtu ``γ = 0,65`` osobno dla
  każdego podpasma → ``_stationary_gg_nvf``.
- Krok 5 (§3.3.1 p. 3, równ. 10): połączenie współczynników DWT nośnika i znaku:
  ``Y = α·X + (1 − NVF)·β·S + NVF·K·S`` (domyślnie ``K = 0,08``) → ``_blend_subband``.
- Krok 6 (§3.3.1 p. 4): 5-poziomowa odwrotna DWT 9/7 i końcowe ``clip/round/uint8``
  → ``_reconstruct``.
- Ekstrakcja (odwrócenie równ. 10 dla kontraktu benchmarku): ``Ŝ = (Y − α·X) / ((1 − NVF)·β + NVF·K)``,
  odwrotna 5-poziomowa DWT 9/7, przeskalowanie do siatki logo i progowanie → ``_invert_subband``.

Ograniczenia i pojemność:
- Algorytm jest metodą **znakowania widocznego**: celem jest czytelne, półprzezroczyste nałożenie
  logo na obraz przy zachowaniu detali tła (PSNR ≈ 30–33 dB, zgodnie z Tabelą 2 artykułu: Lena
  31,6–32,7 dB, Baboon 30,2–31,0 dB). Celowo nie spełnia progu kalibracji znaków niewidocznych
  (40 ± 1 dB, SSIM ≥ 0,95) – bramka ``test_plugin.py`` zgłasza dla niego oczekiwane ostrzeżenie.
- Kontrakt bitowy: Profil A (1024 bity → logo 32x32 skalowane do 512x512) i Profil B (4096 bitów
  → logo 64x64 skalowane do 512x512); maksymalna pojemność 4096 bitów.
- Hiperparametry domyślne (wartości z artykułu): ``flat_strength=0.08`` (K z równ. 10),
  ``gamma_shape=0.65`` (γ z §3.3), ``beta_cap=0.2`` (ograniczenie β z równ. 9).

Odstępstwa od artykułu:
- Wejście znaku wodnego: artykuł przyjmuje gotowy obraz logo w skali szarości (np. 512x512);
  w kontrakcie ``BasePlugin`` logo przekazywane jest jako wektor bitów ``payload_bits``
  (32x32 lub 64x64), który wtyczka rzutuje na obraz 512x512 (0/255) przed krokiem DWT.
- Tryb brzegowy DWT: ``mode="periodization"``, aby wymiary podpasm
  na 5 poziomach były dokładnie potęgami dwójki (16x16 … 256x256) bez rozszerzania rozmiarów.
- Równanie (6) NVF zapisane w algebraicznie równoważnej postaci bez dzielenia przez zero dla
  płaskich okien (``|x − x̄| = 0`` daje dokładnie ``NVF = 1`` bez ``NaN``/``inf``).
- Metoda ``extract()``: artykuł dotyczy znakowania widocznego (weryfikacja wzrokowa) i nie
  definiuje ekstraktora bitów; zaimplementowano dokładne nieślepe odwrócenie równania (10)
  wymagające wyłącznie ``reference_image``, aby wtyczka spełniała kontrakt ``BasePlugin``.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import pywt
from scipy.ndimage import uniform_filter
from scipy.special import gamma as gamma_function

from plugins.base_plugin import BasePlugin

COVER_SIZE: int = 512
WAVELET: str = "bior4.4"
DECOMPOSITION_LEVELS: int = 5
PADDING_MODE: str = "periodization"
PROFILE_A_SIDE: int = 32
PROFILE_B_SIDE: int = 64
PROFILE_A_BITS: int = PROFILE_A_SIDE * PROFILE_A_SIDE
CAPACITY_BITS: int = PROFILE_B_SIDE * PROFILE_B_SIDE
PIXEL_MAX: float = 255.0
BINARY_THRESHOLD: float = 127.5
NVF_WINDOW_SIZE: int = 3
CSF_MAX_WEIGHT: float = 7.20
EQ9_OFFSET: float = 0.4
MIN_VARIANCE: float = 1e-12
MIN_DENOMINATOR: float = 1e-12

MIN_FLAT_STRENGTH: float = 0.01
MAX_FLAT_STRENGTH: float = 0.30
DEFAULT_FLAT_STRENGTH: float = 0.08
MIN_GAMMA_SHAPE: float = 0.30
MAX_GAMMA_SHAPE: float = 1.00
DEFAULT_GAMMA_SHAPE: float = 0.65
MIN_BETA_CAP: float = 0.05
MAX_BETA_CAP: float = 0.50
DEFAULT_BETA_CAP: float = 0.20

CSF_WEIGHTS: dict[tuple[str, int], float] = {
    ("LL", 5): 3.78,
    ("HL", 5): 3.48,
    ("LH", 5): 3.48,
    ("HH", 5): 3.21,
    ("HL", 4): 3.55,
    ("LH", 4): 3.55,
    ("HH", 4): 3.48,
    ("HL", 3): 5.30,
    ("LH", 3): 5.30,
    ("HH", 3): 7.20,
    ("HL", 2): 4.74,
    ("LH", 2): 4.74,
    ("HH", 2): 3.75,
    ("HL", 1): 2.33,
    ("LH", 1): 2.33,
    ("HH", 1): 1.00,
}
"""11 unikalnych wag maski CSF dla 5-poziomowej dekompozycji DWT (rys. 2(b) artykułu)."""

BASIS_AMPLITUDES: dict[str, tuple[float, ...]] = {
    "LL": (0.62171, 0.34537, 0.18004, 0.09140, 0.045943),
    "HL": (0.67234, 0.41317, 0.22726, 0.11792, 0.059758),
    "LH": (0.67234, 0.41317, 0.22726, 0.11792, 0.059758),
    "HH": (0.72709, 0.49428, 0.28688, 0.15214, 0.077727),
}
"""Amplitudy funkcji bazowych A_{λ,θ} dla 5-poziomowej falki 9/7 (Tabela 1 artykułu, poziomy 1–5)."""

DETAIL_ORIENTATIONS: tuple[str, str, str] = ("LH", "HL", "HH")

PLUGIN_CONFIG: dict[str, Any] = {
    "name": "COCOA",
    "version": "1.0.0",
    "summary": "widoczne znakowanie adaptacyjne w 5-poziomowej DWT 9/7 z maskowaniem CSF i funkcją NVF (1:1)",
    "source": {
        "title": "A visible watermarking algorithm based on the content and contrast aware (COCOA) technique",
        "authors": ["M.-J. Tsai"],
        "year": 2009,
        "venue": "Journal of Visual Communication and Image Representation 20, s. 323–338",
        "identifier": "DOI 10.1016/j.jvcir.2009.03.011",
    },
    "domain": "DWT",
    "supported_colorspaces": ["Grayscale"],
    "supported_profiles": ["Profile_A", "Profile_B"],
    "max_capacity_bits": CAPACITY_BITS,
    "is_blind": False,
    "requires_gpu": False,
    "params": {
        "flat_strength": {
            "default": DEFAULT_FLAT_STRENGTH,
            "type": "float",
            "min": MIN_FLAT_STRENGTH,
            "max": MAX_FLAT_STRENGTH,
            "tunable": True,
            "symbol": "K",
            "description": "Siła K w obszarach gładkich (równ. 10, artykuł: 0,08); większe K zwiększa widoczność znaku i obniża PSNR.",
        },
        "gamma_shape": {
            "default": DEFAULT_GAMMA_SHAPE,
            "type": "float",
            "min": MIN_GAMMA_SHAPE,
            "max": MAX_GAMMA_SHAPE,
            "tunable": True,
            "symbol": "γ",
            "description": "Parametr kształtu rozkładu uogólnionego Gaussa dla NVF (równ. 6, artykuł: 0,65); reguluje czułość na tekstury.",
        },
        "beta_cap": {
            "default": DEFAULT_BETA_CAP,
            "type": "float",
            "min": MIN_BETA_CAP,
            "max": MAX_BETA_CAP,
            "tunable": True,
            "symbol": "β_max",
            "description": "Górne ograniczenie współczynnika modulacji β_{λ,θ} (równ. 9, artykuł: 0,2); większe β_max wzmacnia kontury znaku.",
        },
    },
}


class WatermarkPlugin(BasePlugin):
    """Widoczne znakowanie COCOA (Tsai 2009) z nieślepą ekstrakcją odwrotną dla kontraktu BasePlugin."""

    def __init__(
        self,
        flat_strength: float = DEFAULT_FLAT_STRENGTH,
        gamma_shape: float = DEFAULT_GAMMA_SHAPE,
        beta_cap: float = DEFAULT_BETA_CAP,
    ) -> None:
        """Waliduje parametry HVS i wyznacza stałą normalizacyjną η(γ) z równania (6).

        Raises:
            ValueError: Parametr spoza zakresu zadeklarowanego w ``PLUGIN_CONFIG["params"]``,
                nieskończony albo typu ``bool``.
        """
        self._require_in_range("flat_strength", flat_strength, MIN_FLAT_STRENGTH, MAX_FLAT_STRENGTH)
        self._require_in_range("gamma_shape", gamma_shape, MIN_GAMMA_SHAPE, MAX_GAMMA_SHAPE)
        self._require_in_range("beta_cap", beta_cap, MIN_BETA_CAP, MAX_BETA_CAP)
        self.flat_strength = float(flat_strength)
        self.gamma_shape = float(gamma_shape)
        self.beta_cap = float(beta_cap)
        self._eta_gamma = math.sqrt(float(gamma_function(3.0 / self.gamma_shape) / gamma_function(1.0 / self.gamma_shape)))

    def embed(self, image: np.ndarray, payload_bits: np.ndarray) -> np.ndarray:
        """Nakłada widoczny, półprzezroczysty znak wodny metodą COCOA w 5-poziomowej DWT 9/7.

        Args:
            image: Kanał Y ``(512, 512)``, ``uint8``.
            payload_bits: Wektor ``(N,)`` bitów ``{0, 1}``, ``uint8`` reprezentujący obraz logo.

        Returns:
            Kanał Y z widocznym znakiem wodnym ``(512, 512)``, ``uint8``.

        Raises:
            TypeError: Obraz lub ładunek nie jest obiektem ``np.ndarray``.
            ValueError: Niepoprawny typ, kształt obrazu albo wartości ładunku.
        """
        self._validate_image(image)
        bits = self._validate_payload(payload_bits)[:CAPACITY_BITS]
        if bits.size == 0:
            return image.copy()
        watermark_image = self._bits_to_watermark_image(bits)
        host_coeffs = self._decompose(image.astype(np.float64))
        mark_coeffs = self._decompose(watermark_image)
        composite: list[Any] = [self._blend_subband(host_coeffs[0], mark_coeffs[0], "LL", DECOMPOSITION_LEVELS)]
        for level_index in range(1, DECOMPOSITION_LEVELS + 1):
            level = DECOMPOSITION_LEVELS + 1 - level_index
            blended_details = tuple(
                self._blend_subband(host_band, mark_band, orientation, level)
                for host_band, mark_band, orientation in zip(
                    host_coeffs[level_index], mark_coeffs[level_index], DETAIL_ORIENTATIONS
                )
            )
            composite.append(blended_details)
        return self._reconstruct(composite)

    def extract(
        self,
        watermarked_image: np.ndarray,
        expected_length: int = 1024,
        reference_image: np.ndarray | None = None,
    ) -> np.ndarray:
        """Odtwarza wektor bitów logo przez nieślepe odwrócenie równania (10) z użyciem ``reference_image``.

        Args:
            watermarked_image: Kanał Y ``(512, 512)``, ``uint8``, potencjalnie po ataku.
            expected_length: Liczba bitów do wyodrębnienia (1024 lub 4096).
            reference_image: Oryginalny kanał Y nośnika ``(512, 512)``, ``uint8``.

        Returns:
            Wektor ``(expected_length,)`` bitów ``{0, 1}``, ``uint8``; bity powyżej pojemności
            dopełniane są zerami.

        Raises:
            TypeError: Obraz nie jest obiektem ``np.ndarray``.
            ValueError: Brak ``reference_image``, błędny typ/kształt obrazu lub ujemne ``expected_length``.
        """
        if reference_image is None:
            raise ValueError("Wtyczka nieślepa COCOA: extract() wymaga reference_image (oryginalnego nośnika).")
        self._validate_image(watermarked_image, "watermarked_image")
        self._validate_image(reference_image, "reference_image")
        if expected_length < 0:
            raise ValueError(f"expected_length musi być nieujemne, otrzymano: {expected_length}.")
        extracted = np.zeros(expected_length, dtype=np.uint8)
        readable = min(expected_length, CAPACITY_BITS)
        if readable == 0:
            return extracted

        host_coeffs = self._decompose(reference_image.astype(np.float64))
        marked_coeffs = self._decompose(watermarked_image.astype(np.float64))
        recovered_coeffs: list[Any] = [
            self._invert_subband(marked_coeffs[0], host_coeffs[0], "LL", DECOMPOSITION_LEVELS)
        ]
        for level_index in range(1, DECOMPOSITION_LEVELS + 1):
            level = DECOMPOSITION_LEVELS + 1 - level_index
            recovered_details = tuple(
                self._invert_subband(marked_band, host_band, orientation, level)
                for marked_band, host_band, orientation in zip(
                    marked_coeffs[level_index], host_coeffs[level_index], DETAIL_ORIENTATIONS
                )
            )
            recovered_coeffs.append(recovered_details)

        recovered_image = pywt.waverec2(recovered_coeffs, WAVELET, mode=PADDING_MODE)
        side = self._grid_side(readable)
        downsampled = cv2.resize(recovered_image, (side, side), interpolation=cv2.INTER_AREA)
        extracted[:readable] = (downsampled.ravel()[:readable] >= BINARY_THRESHOLD).astype(np.uint8)
        return extracted

    @staticmethod
    def _grid_side(bit_count: int) -> int:
        return PROFILE_A_SIDE if bit_count <= PROFILE_A_BITS else PROFILE_B_SIDE

    def _bits_to_watermark_image(self, bits: np.ndarray) -> np.ndarray:
        """Rzutuje wektor bitów na obraz logo w skali szarości (0 / 255) o wymiarach 512x512."""
        side = self._grid_side(bits.size)
        padded = np.zeros(side * side, dtype=np.float64)
        padded[: bits.size] = bits.astype(np.float64) * PIXEL_MAX
        logo_grid = padded.reshape(side, side)
        return cv2.resize(logo_grid, (COVER_SIZE, COVER_SIZE), interpolation=cv2.INTER_NEAREST)

    @staticmethod
    def _decompose(channel: np.ndarray) -> list[Any]:
        """§3.3.1 p. 2: 5-poziomowa biortogonalna transformata DWT 9/7 (CDF 9/7 = ``bior4.4``)."""
        return pywt.wavedec2(channel, WAVELET, mode=PADDING_MODE, level=DECOMPOSITION_LEVELS)

    @staticmethod
    def _reconstruct(coefficients: list[Any]) -> np.ndarray:
        """§3.3.1 p. 4: odwrotna DWT 9/7 i rzutowanie na ``uint8``."""
        reconstructed = pywt.waverec2(coefficients, WAVELET, mode=PADDING_MODE)
        return np.clip(np.round(reconstructed), 0, 255).astype(np.uint8)

    def _subband_weights(self, orientation: str, level: int) -> tuple[float, float]:
        """Równanie (9): współczynniki globalne ``α_{λ,θ}`` i ``β_{λ,θ}`` z maski CSF i Tabeli 1."""
        csf_weight = CSF_WEIGHTS[(orientation, level)]
        amplitude = BASIS_AMPLITUDES[orientation][level - 1]
        raw_beta = (EQ9_OFFSET + ((CSF_MAX_WEIGHT - csf_weight) ** 2) / (CSF_MAX_WEIGHT**2)) * amplitude
        beta = min(raw_beta, self.beta_cap)
        alpha = 1.0 - beta
        return alpha, beta

    def _stationary_gg_nvf(self, subband: np.ndarray) -> np.ndarray:
        """Równanie (6): stacjonarna funkcja widoczności szumu NVF w oknie 3x3 (rozkład GG).

        Równoważny zapis ``g·η^g / (g·η^g + σ_x²·|ρ|^{2−g})`` eliminuje dzielenie przez zero
        w punktach płaskich ``|x − x̄| = 0``, zwracając graniczną wartość ``NVF = 1``.
        """
        global_variance = float(np.var(subband))
        if global_variance <= MIN_VARIANCE:
            return np.ones_like(subband, dtype=np.float64)
        local_mean = uniform_filter(subband, size=NVF_WINDOW_SIZE, mode="reflect")
        normalized_deviation = np.abs(subband - local_mean) / math.sqrt(global_variance)
        numerator = self.gamma_shape * (self._eta_gamma**self.gamma_shape)
        denominator = numerator + global_variance * np.power(normalized_deviation, 2.0 - self.gamma_shape)
        return numerator / denominator

    def _blend_subband(
        self, host_subband: np.ndarray, mark_subband: np.ndarray, orientation: str, level: int
    ) -> np.ndarray:
        """Równanie (10): ``Y = α·X + (1 − NVF)·β·S + NVF·K·S``."""
        alpha, beta = self._subband_weights(orientation, level)
        nvf = self._stationary_gg_nvf(host_subband)
        return alpha * host_subband + (1.0 - nvf) * beta * mark_subband + nvf * self.flat_strength * mark_subband

    def _invert_subband(
        self, marked_subband: np.ndarray, host_subband: np.ndarray, orientation: str, level: int
    ) -> np.ndarray:
        """Algebraiczne odwrócenie równania (10) dla znanego nośnika ``host_subband``."""
        alpha, beta = self._subband_weights(orientation, level)
        nvf = self._stationary_gg_nvf(host_subband)
        effective_weight = np.maximum((1.0 - nvf) * beta + nvf * self.flat_strength, MIN_DENOMINATOR)
        return (marked_subband - alpha * host_subband) / effective_weight
