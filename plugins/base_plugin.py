"""Abstrakcyjny kontrakt wtyczki znakowania wodnego WMBench-ET.

Każda wtyczka w ``plugins/`` definiuje klasę ``WatermarkPlugin`` dziedziczącą
po ``BasePlugin`` oraz słownik ``PLUGIN_CONFIG`` na poziomie modułu
Obraz w przestrzeni wtyczki to ``uint8`` o kształcie ``(512, 512)`` (kanał Y) lub ``(512, 512, 3)``
(RGB), a ładunek – wektor ``uint8`` bitów ``{0, 1}``. Chronione pomocniki walidacji
(``_validate_image``, ``_validate_payload``, ``_require_in_range``, ``_require_choice``) ujednolicają
typy wyjątków wszystkich wtyczek: ``TypeError`` dla obiektu spoza ``np.ndarray``, ``ValueError`` dla
błędnego typu danych, kształtu, bitów i wartości parametrów.
"""

import math
import sys
from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping
from numbers import Integral, Real
from typing import Any

import numpy as np

PLUGIN_CONFIG_NAME: str = "PLUGIN_CONFIG"
CAPACITY_CONFIG_KEY: str = "max_capacity_bits"
COLORSPACES_CONFIG_KEY: str = "supported_colorspaces"
RGB_COLORSPACE: str = "RGB"
COVER_SIZE: int = 512
LUMINANCE_SHAPE: tuple[int, int] = (COVER_SIZE, COVER_SIZE)
RGB_SHAPE: tuple[int, int, int] = (COVER_SIZE, COVER_SIZE, 3)
BIT_VALUES: tuple[int, int] = (0, 1)


class BasePlugin(ABC):
    """Wspólny interfejs osadzania i ekstrakcji znaku wodnego w pamięci RAM."""

    @abstractmethod
    def embed(self, image: np.ndarray, payload_bits: np.ndarray) -> np.ndarray:
        """Osadza wektor bitów w obrazie nośnym bez modyfikacji wejścia w miejscu.

        Args:
            image: Obraz nośny ``uint8`` o kształcie ``(512, 512)`` (kanał Y)
                lub ``(512, 512, 3)`` (RGB).
            payload_bits: Wektor ``uint8`` o kształcie ``(N,)`` z wartościami ``{0, 1}``.

        Returns:
            Obraz ``uint8`` o kształcie identycznym z ``image``, zakończony
            ``np.clip(np.round(img), 0, 255).astype(np.uint8)``.
        """

    @abstractmethod
    def extract(
        self,
        watermarked_image: np.ndarray,
        expected_length: int = 1024,
        reference_image: np.ndarray | None = None,
    ) -> np.ndarray:
        """Wyodrębnia wektor bitów znaku wodnego z obrazu.

        Args:
            watermarked_image: Obraz ``uint8`` o kształcie ``(512, 512)`` lub
                ``(512, 512, 3)``, potencjalnie zdegradowany atakami.
            expected_length: Liczba bitów do wyodrębnienia (długość profilu ładunku).
            reference_image: Oryginalny nośnik w przestrzeni wtyczki, przekazywany
                wyłącznie wtyczkom z ``is_blind=False``; wtyczka nieślepa zgłasza
                ``ValueError`` przy ``None``, wtyczka ślepa go ignoruje.

        Returns:
            Wektor ``uint8`` o kształcie ``(expected_length,)`` z wartościami ``{0, 1}``.
        """

    def effective_capacity_bits(self) -> int:
        """Rzeczywista pojemność w bitach przy bieżących parametrach instancji.

        Domyślnie ``PLUGIN_CONFIG["max_capacity_bits"]`` modułu wtyczki; wtyczka, której
        pojemność zależy od ``params`` (np. ``level``, ``step``, ``num_sets``), nadpisuje tę metodę.
        """
        return int(_plugin_config(type(self))[CAPACITY_CONFIG_KEY])

    def _validate_image(self, image: Any, name: str = "image") -> None:
        """Sprawdza obraz w przestrzeni wtyczki.

        Oczekiwany kształt wynika z pierwszego elementu ``PLUGIN_CONFIG["supported_colorspaces"]``:
        ``(512, 512, 3)`` dla ``"RGB"``, w pozostałych przypadkach ``(512, 512)`` (kanał Y).

        Args:
            image: Obraz nośny, oznakowany lub referencyjny.
            name: Nazwa argumentu w komunikacie błędu (np. ``"reference_image"``).

        Raises:
            TypeError: ``image`` nie jest obiektem ``np.ndarray``.
            ValueError: Typ danych inny niż ``uint8`` albo kształt inny niż przestrzeń wtyczki.
        """
        if not isinstance(image, np.ndarray):
            raise TypeError(f"{name} musi być obiektem numpy.ndarray, otrzymano: {type(image).__name__}.")
        if image.dtype != np.uint8:
            raise ValueError(f"{name}: wymagany typ uint8, otrzymano: {image.dtype}.")
        expected_shape = _image_shape(type(self))
        if image.shape != expected_shape:
            raise ValueError(f"{name}: oczekiwano kształtu {expected_shape}, otrzymano: {image.shape}.")

    @staticmethod
    def _validate_payload(payload_bits: Any) -> np.ndarray:
        """Sprawdza wektor bitów ładunku i zwraca jego kopię.

        Kopia chroni wejście przed modyfikacją w miejscu przez kroki ``embed()``.

        Raises:
            TypeError: ``payload_bits`` nie jest obiektem ``np.ndarray``.
            ValueError: Typ danych inny niż ``uint8``, kształt inny niż ``(N,)`` albo wartości spoza ``{0, 1}``.
        """
        if not isinstance(payload_bits, np.ndarray):
            raise TypeError(f"payload_bits musi być obiektem numpy.ndarray, otrzymano: {type(payload_bits).__name__}.")
        if payload_bits.dtype != np.uint8:
            raise ValueError(f"payload_bits: wymagany typ uint8, otrzymano: {payload_bits.dtype}.")
        if payload_bits.ndim != 1:
            raise ValueError(f"payload_bits: oczekiwano wektora (N,), otrzymano kształt {payload_bits.shape}.")
        if not np.isin(payload_bits, BIT_VALUES).all():
            raise ValueError("payload_bits może zawierać wyłącznie bity 0 i 1.")
        return payload_bits.copy()

    @staticmethod
    def _require_in_range(name: str, value: Any, low: float, high: float) -> None:
        """Sprawdza parametr liczbowy względem przedziału domkniętego ``[low, high]``.

        Granice ``low`` i ``high`` pochodzą z jednego źródła: stałych modułu wtyczki użytych też
        w ``PLUGIN_CONFIG["params"]``.

        Raises:
            ValueError: ``value`` jest typu ``bool``, nie jest liczbą rzeczywistą, jest nieskończona
                (``NaN``, ``±inf``) albo leży poza ``[low, high]``.
        """
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"Parametr {name}={value!r} musi być liczbą (bool nie jest liczbą parametru).")
        # Liczby całkowite są zawsze skończone; math.isfinite() zgłasza OverflowError dla int > float max.
        if not isinstance(value, Integral) and not math.isfinite(value):
            raise ValueError(f"Parametr {name}={value!r} musi być liczbą skończoną.")
        if not low <= value <= high:
            raise ValueError(f"Parametr {name}={value} poza zakresem [{low}, {high}].")

    @staticmethod
    def _require_choice(name: str, value: Any, choices: Collection[Any]) -> None:
        """Sprawdza parametr wyliczeniowy względem listy ``choices``.

        Raises:
            ValueError: ``value`` spoza ``choices``.
        """
        allowed = tuple(choices)
        if value not in allowed:
            raise ValueError(f"Parametr {name}={value!r} spoza {list(allowed)}.")


def _image_shape(plugin_class: type[BasePlugin]) -> tuple[int, ...]:
    colorspaces = _plugin_config(plugin_class).get(COLORSPACES_CONFIG_KEY) or ()
    return RGB_SHAPE if colorspaces and colorspaces[0] == RGB_COLORSPACE else LUMINANCE_SHAPE


def _plugin_config(plugin_class: type[BasePlugin]) -> Mapping[str, Any]:
    module = sys.modules.get(plugin_class.__module__)
    config = getattr(module, PLUGIN_CONFIG_NAME, None)
    if config is None:
        # Moduł wczytany z pliku bez rejestracji w sys.modules (test.py dla wtyczki spoza projektu):
        # jego przestrzeń nazw to globals metody embed() zdefiniowanej w klasie wtyczki.
        config = plugin_class.embed.__globals__.get(PLUGIN_CONFIG_NAME)
    if not isinstance(config, Mapping):
        raise TypeError(f"Moduł {plugin_class.__module__} nie definiuje słownika {PLUGIN_CONFIG_NAME}.")
    return config
