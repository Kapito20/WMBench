"""
Algorytm: Jane-Elbasi-Ilk-DWT-SVD-2014 w wariancie z referencją nośnika (addytywne osadzenie obrazu
znaku w bazie SVD podpasma LL pierwszego poziomu DWT).
Źródło naukowe: O. Jane, E. Elbaşı, H. G. İlk, "Hybrid Non-Blind Watermarking Based on DWT and SVD",
Journal of Applied Research and Technology 12(4) (2014), s. 750–761, DOI: 10.1016/S1665-6423(14)70091-4.
Domena: DWT-SVD (podpasmo LL pierwszego poziomu DWT kanału Y, pełne SVD 256x256).
Typ ekstrakcji: Non-Blind (nieślepa, wymaga ``reference_image``).

Opis działania i mapowanie pseudokodu (rozdz. 4–5 artykułu):
- Osadzanie, krok 1: jednopoziomowa DWT Haar → ``_decompose``; LL = ``cA``.
- Osadzanie, krok 2: LL = U_LL·S_LL·V_LLᵀ → ``_reference_basis``.
- Osadzanie, krok 3: S_D = S_LL + α·W, W ∈ {0, 1}^(256x256) → ``_embed_matrix``; obraz W powstaje
  z ładunku w ``_watermark_matrix``.
- Osadzanie, krok 5: LL' = U_LL·S_D·V_LLᵀ → ``_embed_matrix`` (krok 4 pominięty, zob. różnice 1 i 2).
- Osadzanie, krok 6: odwrotna DWT i ``clip/round/uint8`` → ``_reconstruct``.
- Ekstrakcja, krok 1: DWT odebranego obrazu → ``_decompose``.
- Ekstrakcja, kroki 2–4: W* = (U_LLᵀ·LL*·V_LL − S_LL)/α, baza z ``reference_image`` → ``_estimate_matrix``.
- Ekstrakcja, krok 5: element ≥ TH daje 1; bit jest głosem większości elementów komórki → ``_decode_bits``.

Ograniczenia i pojemność:
- Bit zajmuje komórkę obrazu W: 8x8 elementów (profil A, redundancja 64) albo 4x4 (profil B, redundancja 16);
  pojemność 4096 bitów.
- Zniekształcenie ‖ΔLL‖² = α²·(liczba jedynek W) zależy od gęstości ładunku, a nie od profilu.
- Znak wektorów osobliwych jest normalizowany, aby baza z ``embed()`` i ``extract()`` była identyczna
  także dla różnych bibliotek LAPACK.
- Hiperparametry domyślne: alpha=7,0, threshold=0,5. Kalibracja na src/example.png (profil A):
  α = 6 / 7 / 7,5 / 8 → 42,13 / 40,82 / 40,23 / 39,68 dB i SSIM 0,966 / 0,956 / 0,951 / 0,946;
  wybrano 7,0 ze względu na zapas do progu SSIM 0,95.

Różnice między tym wariantem a wariantem najbliższym oryginałowi (kroki 1:1 z artykułu; pomiar na
4.2.07_peppers, znak „BC” 256x256, α = 20):
1. Drugie SVD (krok 4). Oryginał: S_LL + α·W = U_SSL·S_SSL·V_SSLᵀ. Wariant: brak.
2. Rekonstrukcja LL (krok 5). Oryginał: U_LL·S_SSL·V_LLᵀ z macierzą diagonalną, czyli zmieniają się tylko
   wartości osobliwe. Wariant: U_LL·(S_LL + α·W)·V_LLᵀ z macierzą pełną, czyli LL + α·U_LL·W·V_LLᵀ.
3. Miejsce informacji o znaku. Oryginał: głównie w kluczach U_SSL, V_SSL. Wariant: w obrazie.
4. Dane do ekstrakcji. Oryginał: U_SSL, V_SSL i S_LL zależne od ładunku (zakazane w kontrakcie wtyczek).
   Wariant: wyłącznie ``reference_image``.
5. Ekstrakcja (kroki 2–3). Oryginał: S_w z SVD LL*, następnie U_SSL·S_w·V_SSLᵀ. Wariant: U_LLᵀ·LL*·V_LL.
6. Zniekształcenie. Oryginał: 49,15 dB (w artykule 50,17). Wariant: 35,09 dB, stąd α = 7,0 zamiast 20–23.
7. Fałszywy alarm: NSR znaku „odczytanego” z nieoznaczonego oryginału. Oryginał: 0,997. Wariant: ≤ 0.
8. Klucze obcego znaku (atak niejednoznaczności). Oryginał: odczytuje obcy znak (NSR ≥ 0,9998).
   Wariant: nie ma kluczy zależnych od znaku.
9. Odporność zmierzona (NSR po JPEG Q = 25 / obrocie o 20°). Oryginał: 0,999 / 0,996, ale z powodu
   punktu 7 niemiarodajna. Wariant: 0,306 / −0,991.
10. Znak. Oryginał: logo binarne 256x256. Wariant: ładunek 32x32 albo 64x64 powiększony do 256x256,
    a bit rozstrzyga głosowanie większościowe.
"""

from typing import Any

import numpy as np
import pywt

from plugins.base_plugin import BasePlugin

COVER_SIZE: int = 512
SUBBAND_SIZE: int = COVER_SIZE // 2
WAVELET: str = "haar"
PADDING_MODE: str = "periodization"
PROFILE_A_SIDE: int = 32
PROFILE_B_SIDE: int = 64
PROFILE_A_BITS: int = PROFILE_A_SIDE * PROFILE_A_SIDE
CAPACITY_BITS: int = PROFILE_B_SIDE * PROFILE_B_SIDE
MAJORITY: float = 0.5
MIN_ALPHA: float = 1.0
MAX_ALPHA: float = 64.0
DEFAULT_ALPHA: float = 7.0
MIN_THRESHOLD: float = 0.1
MAX_THRESHOLD: float = 1.0
DEFAULT_THRESHOLD: float = 0.5

PLUGIN_CONFIG: dict[str, Any] = {
    "name": "nBLIND-DWT-SVD",
    "version": "1.0.0",
    "summary": "addytywne osadzenie obrazu znaku w bazie SVD podpasma LL pierwszego poziomu transformaty falkowej",
    "source": {
        "title": "Hybrid Non-Blind Watermarking Based on DWT and SVD",
        "authors": ["O. Jane", "E. Elbaşı", "H. G. İlk"],
        "year": 2014,
        "venue": "Journal of Applied Research and Technology 12(4), s. 750–761",
        "identifier": "DOI 10.1016/S1665-6423(14)70091-4",
    },
    "domain": "DWT-SVD",
    "supported_colorspaces": ["Grayscale"],
    "supported_profiles": ["Profile_A", "Profile_B"],
    "max_capacity_bits": CAPACITY_BITS,
    "is_blind": False,
    "requires_gpu": False,
    "params": {
        "alpha": {"default": DEFAULT_ALPHA, "type": "float", "min": MIN_ALPHA, "max": MAX_ALPHA, "tunable": True,
                  "symbol": "α", "description": "Współczynnik skali α znaku dodawanego do macierzy S podpasma LL; "
                                                "większa α zwiększa zniekształcenie i odporność."},
        "threshold": {"default": DEFAULT_THRESHOLD, "type": "float", "min": MIN_THRESHOLD, "max": MAX_THRESHOLD,
                      "tunable": True, "symbol": "TH",
                      "description": "Próg binaryzacji TH elementu odczytanej macierzy znaku (artykuł: 0,5)."},
    },
}


class WatermarkPlugin(BasePlugin):
    """Nieślepe znakowanie addytywne w bazie SVD podpasma LL oryginału."""

    def __init__(self, alpha: float = DEFAULT_ALPHA, threshold: float = DEFAULT_THRESHOLD) -> None:
        """Zapamiętuje współczynnik skali i próg binaryzacji.

        Raises:
            ValueError: Parametr poza zakresem zadeklarowanym w ``PLUGIN_CONFIG["params"]``.
        """
        self._require_in_range("alpha", alpha, MIN_ALPHA, MAX_ALPHA)
        self._require_in_range("threshold", threshold, MIN_THRESHOLD, MAX_THRESHOLD)
        self.alpha = float(alpha)
        self.threshold = float(threshold)

    def embed(self, image: np.ndarray, payload_bits: np.ndarray) -> np.ndarray:
        """Dodaje α·W w bazie SVD podpasma LL obrazu nośnego.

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
        marked = self._embed_matrix(approximation, self._watermark_matrix(bits))
        return self._reconstruct(marked, details)

    def extract(
        self,
        watermarked_image: np.ndarray,
        expected_length: int = 1024,
        reference_image: np.ndarray | None = None,
    ) -> np.ndarray:
        """Odczytuje bity z różnicy podpasm LL w bazie SVD oryginału.

        Args:
            watermarked_image: Kanał Y ``(512, 512)``, ``uint8``, potencjalnie po ataku.
            expected_length: Liczba bitów do wyodrębnienia.
            reference_image: Oryginalny kanał Y nośnika ``(512, 512)``, ``uint8``.

        Returns:
            Wektor ``(expected_length,)`` bitów ``{0, 1}``, ``uint8``; bity powyżej pojemności są zerami.

        Raises:
            ValueError: Brak ``reference_image`` albo ujemne ``expected_length``.
        """
        if reference_image is None:
            raise ValueError("Wtyczka nieślepa wymaga reference_image (oryginalny obraz nośny).")
        self._validate_image(watermarked_image)
        self._validate_image(reference_image, "reference_image")
        if expected_length < 0:
            raise ValueError(f"expected_length musi być nieujemne, otrzymano: {expected_length}.")
        extracted = np.zeros(expected_length, dtype=np.uint8)
        embedded_length = min(expected_length, CAPACITY_BITS)
        if embedded_length == 0:
            return extracted
        received, _ = self._decompose(watermarked_image)
        reference, _ = self._decompose(reference_image)
        extracted[:embedded_length] = self._decode_bits(self._estimate_matrix(received, reference), embedded_length)
        return extracted

    @staticmethod
    def _decompose(channel: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        """Krok 1: ``(LL, (cH, cV, cD))`` pierwszego poziomu DWT Haar."""
        approximation, details = pywt.dwt2(channel.astype(np.float64), WAVELET, mode=PADDING_MODE)
        return approximation, details

    @staticmethod
    def _reconstruct(approximation: np.ndarray, details: tuple[np.ndarray, ...]) -> np.ndarray:
        """Krok 6: odwrotna DWT i kwantyzacja do ``uint8``."""
        watermarked = pywt.idwt2((approximation, details), WAVELET, mode=PADDING_MODE)
        return np.clip(np.round(watermarked), 0, 255).astype(np.uint8)

    @staticmethod
    def _reference_basis(approximation: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Krok 2: U, S, Vᵀ z dodatnim największym co do modułu elementem każdej kolumny U.

        Para (u_i, v_i) jest wyznaczona z dokładnością do wspólnego znaku, a element (i, j) znaku
        zmienia znak razem z u_i lub v_j, więc baza musi być jednoznaczna.
        """
        left, singular, right = np.linalg.svd(approximation)
        peaks = left[np.argmax(np.abs(left), axis=0), np.arange(SUBBAND_SIZE)]
        signs = np.where(peaks < 0, -1.0, 1.0)
        return left * signs, singular, right * signs[:, None]

    def _embed_matrix(self, approximation: np.ndarray, watermark: np.ndarray) -> np.ndarray:
        """Kroki 3 i 5: U·(S + α·W)·Vᵀ."""
        left, singular, right = self._reference_basis(approximation)
        return left @ (np.diag(singular) + self.alpha * watermark) @ right

    def _estimate_matrix(self, received: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Ekstrakcja, kroki 2–4: (Uᵀ·LL*·V − S)/α w bazie oryginału."""
        left, singular, right = self._reference_basis(reference)
        return (left.T @ received @ right.T - np.diag(singular)) / self.alpha

    @staticmethod
    def _grid_side(bit_count: int) -> int:
        return PROFILE_A_SIDE if bit_count <= PROFILE_A_BITS else PROFILE_B_SIDE

    def _watermark_matrix(self, bits: np.ndarray) -> np.ndarray:
        """Obraz znaku W 256x256: ładunek 32x32 albo 64x64 powiększony przez powielenie elementów."""
        side = self._grid_side(bits.size)
        grid = np.zeros(side * side, dtype=np.float64)
        grid[: bits.size] = bits
        cell = SUBBAND_SIZE // side
        return np.kron(grid.reshape(side, side), np.ones((cell, cell)))

    def _decode_bits(self, estimate: np.ndarray, bit_count: int) -> np.ndarray:
        """Ekstrakcja, krok 5: binaryzacja progiem TH i głos większości elementów komórki."""
        side = self._grid_side(bit_count)
        cell = SUBBAND_SIZE // side
        votes = (estimate >= self.threshold).reshape(side, cell, side, cell).mean(axis=(1, 3))
        return (votes.ravel()[:bit_count] >= MAJORITY).astype(np.uint8)
