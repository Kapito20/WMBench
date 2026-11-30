"""
Algorytm: LSB-3/4 (Bamatraf-LSB-2010), punkt odniesienia projektu.
Źródło naukowe: A. Bamatraf, R. Ibrahim, M. N. B. Mohd Salleh, "Digital Watermarking
Algorithm Using LSB", 2010 International Conference on Computer Applications and
Industrial Electronics (ICCAIE 2010), Kuala Lumpur, s. 155–159, IEEE, ISBN 978-1-4244-9055-4.
Domena: Spatial (płaszczyzny bitowe kanału Y).
Typ ekstrakcji: Blind.

Opis działania i mapowanie pseudokodu:
- Krok 1 (Pre-processing): siatka pikseli nośnych z rys. 3: start w punkcie
  ``y = 200, x = 1`` (MATLAB), skok ``x = x + 5``, a po przekroczeniu krawędzi
  ``y = y + 5, x = 1``. Kolejność rastrowa, wiersz po wierszu → ``_carrier_pixels``.
- Krok 2 (Embedding): rys. 3 "put w(i,j) in the fourth LSB, put w(i,j+1) in the
  third LSB": bit ``2k`` ładunku zastępuje 4. LSB, bit ``2k+1`` zastępuje 3. LSB
  piksela ``k`` siatki → ``_write_bit_plane``.
- Krok 3 (Post-processing): operacje są całkowitoliczbowe, wynik jest już ``uint8``;
  końcowe ``clip/round/uint8`` zgodnie z kontraktem.
- Krok 4 (Extraction): rys. 4, odczyt 4. i 3. LSB tych samych pikseli w tej samej
  kolejności i przeplot bitów → ``_read_bit_plane``.
- Równania (1) i (2) (PSNR, MSE) to ocena jakości, liczona w ``core.metrics``.

Ograniczenia i pojemność:
- Domyślna siatka: wiersze 199, 204, …, 509 (63) × kolumny 0, 5, …, 510 (103) = 6489
  pikseli × 2 bity = 12 978 bitów; profile A (1024) i B (4096).
- Zmiana 3. i 4. LSB to błąd do ±12 poziomów na piksel nośny; dla losowych bitów
  ``E[ΔY²] = 0.5 · 4² + 0.5 · 8² = 40``, czyli PSNR (Y) = 10·log10(255² · 512² / (40 · N/2))
  dla N bitów: 59,2 dB (profil A) i 53,2 dB (profil B); Bamatraf i in. podają dla 512x512
  61,1–61,8 dB (128 B) i 52,5–52,8 dB (1023 B). Siła jest stała (bez kalibracji PSNR 40 dB).
- Metoda jest krucha: każda zmiana wartości piksela z przeniesieniem przez bit 2
  (np. 7 → 8 przy ±1 z kompresji lub szumu) przekłamuje odczyt.
- Hiperparametry domyślne: start_row=199, start_col=0, step=5, lower_bit_plane=2.

Odstępstwa od artykułu:
- Pominięto 10-bitowy nagłówek długości w pierwszych pięciu pikselach siatki: długość
  ładunku przekazuje kontrakt (``expected_length``), a nagłówek uszkodzony atakiem
  zmieniałby liczbę odczytanych bitów; dane zaczynają się od pierwszego piksela siatki.
- Ładunek to wektor bitów profilu A/B zamiast tekstu ASCII, więc limit 1023 znaków
  nie obowiązuje; ograniczeniem jest pojemność siatki.
- Pseudokod ekstrakcji (rys. 4) pomija warunek ``if x > m`` przejścia do kolejnego
  wiersza siatki; ekstrakcja używa tej samej sekwencji współrzędnych co osadzanie,
  bo inaczej bity spoza pierwszego wiersza byłyby czytane spoza obrazu.
- Współrzędne MATLAB (od 1) przeliczono na indeksy NumPy (od 0): ``y = 200`` →
  wiersz 199, ``x = 1`` → kolumna 0.
- Nośnikiem jest kanał Y z pomostu YCbCr zamiast obrazu szarego; dla obrazu szarego
  na wejściu aplikacji oba są identyczne.
- Stałe artykułu (punkt startowy, skok siatki, para płaszczyzn bitowych) są
  hiperparametrami z wartościami domyślnymi z artykułu; ``lower_bit_plane=0`` daje
  klasyczny 2-bitowy LSB.
"""

from typing import Any

import numpy as np

from plugins.base_plugin import BasePlugin

COVER_SIZE: int = 512
BITS_PER_PIXEL: int = 2
MIN_PIXEL_INDEX: int = 0
MAX_PIXEL_INDEX: int = COVER_SIZE - 1
MIN_STEP: int = 1
MAX_STEP: int = COVER_SIZE - 1
MIN_LOWER_BIT_PLANE: int = 0
MAX_LOWER_BIT_PLANE: int = 6

PLUGIN_CONFIG: dict[str, Any] = {
    "name": "LSB",
    "version": "1.0.0",
    "summary": "zapis dwóch bitów znaku w trzeciej i czwartej najmłodszej płaszczyźnie bitowej pikseli "
               "rzadkiej siatki kanału Y",
    "source": {
        "title": "Digital Watermarking Algorithm Using LSB",
        "authors": ["A. Bamatraf", "R. Ibrahim", "M. N. B. Mohd Salleh"],
        "year": 2010,
        "venue": "2010 International Conference on Computer Applications and Industrial Electronics "
                 "(ICCAIE 2010), Kuala Lumpur, IEEE, s. 155–159",
        "identifier": "ISBN 978-1-4244-9055-4",
    },
    "domain": "Spatial",
    "supported_colorspaces": ["Grayscale"],
    "supported_profiles": ["Profile_A", "Profile_B"],
    "max_capacity_bits": 12978,
    "is_blind": True,
    "requires_gpu": False,
    "params": {
        "start_row": {"default": 199, "type": "int", "min": MIN_PIXEL_INDEX, "max": MAX_PIXEL_INDEX, "tunable": False,
                      "description": "Wiersz pierwszego piksela siatki (artykuł: y = 200 w MATLAB)."},
        "start_col": {"default": 0, "type": "int", "min": MIN_PIXEL_INDEX, "max": MAX_PIXEL_INDEX, "tunable": False,
                      "description": "Kolumna pierwszego piksela siatki (artykuł: x = 1 w MATLAB)."},
        "step": {"default": 5, "type": "int", "min": MIN_STEP, "max": MAX_STEP, "tunable": True,
                 "description": "Odstęp pikseli nośnych w wierszu i między wierszami siatki."},
        "lower_bit_plane": {"default": 2, "type": "int", "min": MIN_LOWER_BIT_PLANE, "max": MAX_LOWER_BIT_PLANE,
                            "tunable": True,
                            "description": "Niższa z dwóch płaszczyzn bitowych (2 = 3. LSB, wyższa = 4. LSB); "
                                           "większa wartość monotonicznie zwiększa zniekształcenie."},
    },
}


class WatermarkPlugin(BasePlugin):
    """Znakowanie dwoma bitami na piksel w 3. i 4. LSB rzadkiej siatki pikseli kanału Y."""

    def __init__(self, start_row: int = 199, start_col: int = 0, step: int = 5, lower_bit_plane: int = 2) -> None:
        """Wyznacza siatkę pikseli nośnych i parę płaszczyzn bitowych.

        Raises:
            ValueError: Parametr poza zakresem zadeklarowanym w ``PLUGIN_CONFIG["params"]``.
        """
        self._require_in_range("start_row", start_row, MIN_PIXEL_INDEX, MAX_PIXEL_INDEX)
        self._require_in_range("start_col", start_col, MIN_PIXEL_INDEX, MAX_PIXEL_INDEX)
        self._require_in_range("step", step, MIN_STEP, MAX_STEP)
        self._require_in_range("lower_bit_plane", lower_bit_plane, MIN_LOWER_BIT_PLANE, MAX_LOWER_BIT_PLANE)
        self.start_row = start_row
        self.start_col = start_col
        self.step = step
        self.lower_bit_plane = lower_bit_plane
        self.upper_bit_plane = lower_bit_plane + 1
        self._rows, self._cols = self._carrier_pixels()

    def effective_capacity_bits(self) -> int:
        """Pojemność siatki przy bieżących parametrach."""
        return self._rows.size * BITS_PER_PIXEL

    def embed(self, image: np.ndarray, payload_bits: np.ndarray) -> np.ndarray:
        """Osadza bity ładunku w 4. i 3. LSB kolejnych pikseli siatki.

        Ładunek dłuższy niż pojemność siatki jest osadzany w pierwszych ``effective_capacity_bits()`` bitach.

        Args:
            image: Kanał Y ``(512, 512)``, ``uint8``.
            payload_bits: Wektor ``(N,)`` o wartościach ``{0, 1}``, ``uint8``.

        Returns:
            Kanał Y ze znakiem wodnym ``(512, 512)``, ``uint8``.
        """
        self._validate_image(image)
        bits = self._validate_payload(payload_bits)[: self.effective_capacity_bits()]
        watermarked = image.copy()
        upper_bits, lower_bits = bits[0::2], bits[1::2]
        self._write_bit_plane(watermarked, upper_bits, self.upper_bit_plane)
        self._write_bit_plane(watermarked, lower_bits, self.lower_bit_plane)
        return np.clip(np.round(watermarked), 0, 255).astype(np.uint8)

    def extract(
        self,
        watermarked_image: np.ndarray,
        expected_length: int = 1024,
        reference_image: np.ndarray | None = None,
    ) -> np.ndarray:
        """Odczytuje 4. i 3. LSB pikseli siatki i przeplata je w wektor bitów.

        Bity powyżej ``effective_capacity_bits()`` są dopełniane zerami.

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
        readable = min(expected_length, self.effective_capacity_bits())
        extracted = np.zeros(expected_length, dtype=np.uint8)
        extracted[0:readable:2] = self._read_bit_plane(watermarked_image, self.upper_bit_plane, (readable + 1) // 2)
        extracted[1:readable:2] = self._read_bit_plane(watermarked_image, self.lower_bit_plane, readable // 2)
        return extracted

    def _carrier_pixels(self) -> tuple[np.ndarray, np.ndarray]:
        rows = np.arange(self.start_row, COVER_SIZE, self.step)
        cols = np.arange(self.start_col, COVER_SIZE, self.step)
        row_grid, col_grid = np.meshgrid(rows, cols, indexing="ij")
        return row_grid.ravel(), col_grid.ravel()

    def _write_bit_plane(self, image: np.ndarray, bits: np.ndarray, plane: int) -> None:
        rows, cols = self._rows[: bits.size], self._cols[: bits.size]
        cleared = image[rows, cols] & np.uint8(~(1 << plane) & 0xFF)
        image[rows, cols] = cleared | (bits << plane).astype(np.uint8)

    def _read_bit_plane(self, image: np.ndarray, plane: int, n_bits: int) -> np.ndarray:
        values = image[self._rows[:n_bits], self._cols[:n_bits]]
        return ((values >> plane) & 1).astype(np.uint8)
