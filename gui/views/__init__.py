"""Wspólne komponenty widoków GUI: kafelki, nagłówek, okna Eksploratora, kontrolki, tabele i podglądy.

Moduł zawiera wyłącznie
prezentację oraz odczyt plików sesji; obliczenia na obrazach (mapa różnic, binaryzacja
logo, sprowadzenie do 512x512) i metrykach wykonuje ``core``.

Konfiguracja wspólna: Osadzanie, Atak i Lab rysują te same kontrolki
z kluczami ``config-*``. Wartość początkowa trafia do ``st.session_state`` przed
utworzeniem kontrolki (``_seed``), a ``persist_configuration`` w ``gui/app.py`` utrwala
zarejestrowane klucze przed każdym przebiegiem strony, bo Streamlit usuwa stan kontrolek,
których nie narysowano. Argumenty silnika buduje ``shared_configuration`` wyłącznie ze stanu,
więc widok uruchamia dokładnie to, co pokazują kontrolki.

Klucze ``st.session_state`` kontrolek parametrów i zakresów buduje wyłącznie para pomocników
``_param_key`` i ``_range_key``; tych samych kluczy używają kontrolki i odczyt stanu
(``_state_params``, ``_state_plugin_requests``, ``_state_attacks``). Ścieżki (``display_path``,
``project_path``), listę obrazów folderu (``image_files``) i składnię CLI dostarcza ``core``.

Okna wyboru plików (``tkinter.filedialog``: Eksplorator Windows, okno Tk na Linuksie) powstają
na ukrytym oknie ``tkinter.Tk`` z atrybutem ``-topmost`` w wątku skryptu Streamlit i są
niszczone po wyborze; serwer działa wyłącznie na ``localhost``, więc okno otwiera się na
komputerze użytkownika. ``tkinter`` jest importowany dopiero przy pierwszym oknie: na Ubuntu
bez pakietu ``python3-tk`` GUI raz na proces serwera instaluje go przez ``apt-get`` (``sudo -n``
albo okno hasła ``pkexec``), a gdy to niemożliwe, pokazuje polecenie instalacji.
"""

import functools
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import plotly.colors
import plotly.express as px
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from core import attack_mgr, engine, image_mgr, metrics, payload_mgr, report_mgr, storage_mgr
from core.image_mgr import image_files
from core.storage_mgr import display_path, project_path

DATASETS_DIR: Path = storage_mgr.WORKSPACE_DIR / "datasets"
UPLOADS_DIR: Path = storage_mgr.uploads_dir()
DEFAULT_COVER: Path = storage_mgr.PROJECT_ROOT / "src" / "example.png"
CURRENT_SESSION_LABEL: str = storage_mgr.CURRENT_DIR_NAME
CLI_PREFIX: str = "python -m cli.cli_app"
"""Wywołanie CLI z korzenia repozytorium (okno „Pomoc”, odpowiednik CLI planu analizy w Lab)."""
SAVED_SESSION_PREFIX: str = f"{storage_mgr.SAVED_DIR_NAME}/"
FOLDER_LABEL_SUFFIX: str = "/"
LISTED_FOLDER_IMAGES_MAX: int = 50
FOLDER_PREVIEW_IMAGES: int = 4
FOLDER_PREVIEW_COLUMNS: int = 2

SLIDER_INT_SPAN_MAX: int = 1000
SLIDER_FLOAT_STEPS_MAX: int = 10_000
FLOAT_BASE_DIVISOR_EXP: int = 2
QUEUE_GRID_COLUMNS: int = 3
ATTACK_GRID_COLUMNS: int = 4
ATTACK_PANEL_GRID_COLUMNS: int = 3
"""Kolumny siatki kafelków kaskad w prawej kolumnie (2/3 szerokości) kreatora zakładki ``Atak``."""
RANGE_BADGE_COLOR: str = "orange"
RANGE_BADGE_ERROR_COLOR: str = "red"
FLOAT_DECIMALS: int = 3
FLOAT_STEP: float = 10.0**-FLOAT_DECIMALS
FLOAT_FORMAT: str = f"%.{FLOAT_DECIMALS}f"
KERNEL_STEP: int = 2
RANGE_DEFAULT_POINTS: int = 10
RANGE_PREVIEW_MAX: int = 8
RANGE_READABILITY_WARNING_MAX: int = 15
RANGE_MIN_VALID_VALUES: int = 2

LOGO_PREVIEW_SIZE: int = 128
MARK_DISPLAY_SIZE: int = image_mgr.COVER_SIZE
DIFFERENCE_COLOR_SCALE: str = "inferno"
DIFFERENCE_SCALE_TITLE: str = "|Δ| [poziomy jasności]"
DIFFERENCE_LEVELS: int = 256
DIFFERENCE_SCALE_BAR_HEIGHT: int = 12
HEATMAP_COLORSCALE_KEY: str = "view-heatmap-colorscale"
CHART_BACKGROUND_KEY: str = "view-chart-background"
CHART_BACKGROUND_DARK: str = "Ciemne"
CHART_BACKGROUND_LIGHT: str = "Jasne"
CHART_BACKGROUNDS: tuple[str, str] = (CHART_BACKGROUND_DARK, CHART_BACKGROUND_LIGHT)
FONT_SIZE_KEY: str = "view-font-size"
BROWSER_FONT_PX: int = 16
FONT_SIZE_STANDARD: str = "Standardowa"
FONT_SIZE_MEDIUM: str = "Powiększona"
FONT_SIZE_LARGE: str = "Duża"
DEFAULT_FONT_SIZE: str = FONT_SIZE_LARGE
IMAGE_SIZE_KEY: str = "view-image-size"
IMAGE_SIZE_SMALL: str = "Małe"
IMAGE_SIZE_MEDIUM: str = "Średnie"
IMAGE_SIZE_LARGE: str = "Duże"
IMAGE_MAX_WIDTHS_REM: Mapping[str, float] = {IMAGE_SIZE_SMALL: 9.0, IMAGE_SIZE_MEDIUM: 13.0, IMAGE_SIZE_LARGE: 18.0}
"""Najwięcej szerokości obrazu wiersza ``image_row`` [rem]: limit rośnie z czcionką okna „Styl” i z Ctrl ±."""
DEFAULT_IMAGE_SIZE: str = IMAGE_SIZE_MEDIUM
IMAGE_CELL_MARKER: str = "image-cell"
"""Część klucza kafelka obrazu w ``image_row``, której szukają reguły limitu wielkości w ``gui/theme.css``."""
GRID_COLUMNS: int = 4
IMAGE_ROW_MAX: int = 6

TILE_NEUTRAL: str = "neutral"
TILE_INPUT: str = "input"
TILE_RESULT: str = "result"
TILE_REFERENCE: str = "reference"
TILE_ROLES: frozenset[str] = frozenset({TILE_NEUTRAL, TILE_INPUT, TILE_RESULT, TILE_REFERENCE})
TILE_KEY_INVALID_CHARACTERS: re.Pattern[str] = re.compile(r"[^a-z0-9-]+")
DANGER_KEY_PREFIX: str = "danger-"
TILE_HEIGHT_CONTENT: str = "content"
TILE_HEIGHT_FILL_ROW: str = "stretch"
TILE_PAGE_SIZE: int = 10
"""Najwięcej kafelków z obrazami na stronie siatki (macierz etapów ``Lab``, łańcuchy ataków ``Atak``)."""
PAGE_TOP_SUFFIX: str = "-top"
PAGE_BOTTOM_SUFFIX: str = "-bottom"
# st.error interpretuje Markdown: w ścieżce Windows "\_" staje się "_", a "_…_" kursywą.
MARKDOWN_SPECIAL_CHARACTERS: re.Pattern[str] = re.compile(r"([\\`*_{}\[\]()#+\-.!|~<>$:])")

EXPLORER_LOCK: threading.Lock = threading.Lock()
# Filtr okna Tk na Linuksie rozróżnia wielkość liter (np. IMG_0001.JPG), filtr Eksploratora Windows nie.
EXPLORER_IMAGE_FILETYPES: tuple[tuple[str, str], ...] = (
    (
        "Obrazy",
        " ".join(
            f"*{variant}"
            for extension in sorted(image_mgr.IMAGE_EXTENSIONS)
            for variant in ((extension,) if sys.platform == "win32" else (extension, extension.upper()))
        ),
    ),
)
TKINTER_APT_PACKAGE: str = "python3-tk"
"""Pakiet Debian/Ubuntu z ``tkinter`` dla domyślnego ``python3`` systemu (inny Python z ``/usr``: ``python3.X-tk``)."""
SYSTEM_PYTHON: Path = Path("/usr/bin/python3")
GRAPHICAL_SESSION_VARIABLES: tuple[str, ...] = ("DISPLAY", "WAYLAND_DISPLAY")
TKINTER_INSTALL_TIMEOUT_S: int = 600
PDF_FILETYPES: tuple[tuple[str, str], ...] = (("Raport PDF", "*.pdf"),)
EXPLORER_PLUGIN_FILETYPES: tuple[tuple[str, str], ...] = (("Wtyczka Python", "*.py"),)

ROLE_ORIGINAL: str = "Obraz oryginalny"
ROLE_IMPORTED: str = "Obraz wczytany (512x512)"
ROLE_EMBEDDED: str = "Obraz ze znakiem"
ROLE_ATTACKED: str = "Obraz po ataku"
ROLE_RECOVERED_MARK: str = "Znak odzyskany"
ROLE_REFERENCE_MARK: str = "Znak wzorcowy"
ROLE_EMBEDDING_MAP: str = "Mapa różnic: oryginał → ze znakiem"
ROLE_ATTACK_MAP: str = "Mapa różnic: ze znakiem → po ataku"
ROLE_OWN_IMAGE: str = "Obraz własny"

IMAGE_QUERY: str = "image"

SOURCE_SESSION: str = "Bieżąca sesja"
SOURCE_OWN_FILE: str = "Plik własny"
SOURCES: tuple[str, ...] = (SOURCE_SESSION, SOURCE_OWN_FILE)
SESSION_CAPTION_IMAGES: int = 3
SUMMARY_LIST_ENUM_MAX: int = 4
SUMMARY_SUBGROUP_MAX: int = 4
SUMMARY_STEP_REL_TOL: float = 1e-6
SUMMARY_STEP_ABS_TOL: float = 1e-9
FPR_NO_ATTACKS_NOTE: str = "Plan FPR: odczyt z obrazów nieznakowanych (bez osadzania i ataków)."
NONE_VARIANT_NOTE: str = (
    f"Wariant `{metrics.NO_ATTACK}` (ocena obrazu ze znakiem bez ataku) jest wykonywany zawsze, także przy pustej liście ataków."
)
PDF_SAVE_TITLE: str = "Zapisz raport PDF"

REGION_FIELDS: tuple[str, ...] = ("x", "y", "width", "height")
IMPORT_REGION_TEXTS: Mapping[str, tuple[str, str]] = {
    "x": ("x [px]", "Kolumna lewego górnego narożnika obszaru w pikselach obrazu wczytanego."),
    "y": ("y [px]", "Wiersz lewego górnego narożnika obszaru w pikselach obrazu wczytanego."),
    "width": ("szerokość [px]", "Szerokość obszaru w pikselach obrazu wczytanego."),
    "height": ("wysokość [px]", "Wysokość obszaru w pikselach obrazu wczytanego."),
}
REGION_PREVIEW_MAX_SIDE: int = 1024
REGION_CHART_HEIGHT: int = 360
REGION_OUTLINE_COLOR: str = "#22D3EE"
REGION_OUTLINE_WIDTH: int = 2
IMPORT_CACHE_ENTRIES: int = 16

CONFIG_PREFIX: str = "config"
CONFIG_REGISTRY_KEY: str = "config-registry"
CONFIG_PAGE_KEY: str = "config-page"
CONFIG_SOURCE_KIND_KEY: str = "config-source-kind"
CONFIG_IMAGE_KEY: str = "config-image"
CONFIG_FOLDER_KEY: str = "config-folder"
CONFIG_PROFILE_KEY: str = "config-profile"
CONFIG_PAYLOAD_KEY: str = "config-payload"
CONFIG_LOGO_KEY: str = "config-logo"
CONFIG_SEED_KEY: str = "config-seed"
CONFIG_SIGNATURE_TEXT_KEY: str = "config-signature-text"
CONFIG_SIGNATURE_BITS_KEY: str = "config-signature-bits"
CONFIG_PLUGIN_RANGE_KEY: str = "config-plugin-range"
CONFIG_ATTACK_RANGE_KEY: str = "config-attack-range"
CONFIG_PLAN_KEY: str = "config-plan"
CONFIG_FPR_BENCHMARK_KEY: str = "config-fpr-benchmark"
PLAN_SINGLE: str = "Analiza pojedyncza"
PLAN_COMPARE: str = "Porównanie algorytmów"
PLAN_ATTACK_SWEEP: str = "Odporność w funkcji parametru ataku"
PLAN_PLUGIN_SWEEP: str = "Kompromis parametr wtyczki – jakość"
PLAN_FPR: str = "Analiza FPR (obrazy nieznakowane)"
PLAN_PRESET: str = "Wczytaj preset"
PRESET_PLAN_TO_LABEL: Mapping[str, str] = {
    "single": PLAN_SINGLE,
    "compare": PLAN_COMPARE,
    "attack_sweep": PLAN_ATTACK_SWEEP,
    "plugin_sweep": PLAN_PLUGIN_SWEEP,
    "fpr": PLAN_FPR,
}
LABEL_TO_PRESET_PLAN: Mapping[str, str] = {label: key for key, label in PRESET_PLAN_TO_LABEL.items()}
SOURCE_KIND_IMAGE: str = "Jeden obraz"
SOURCE_KIND_FOLDER: str = "Folder"
SOURCE_KINDS: tuple[str, ...] = (SOURCE_KIND_IMAGE, SOURCE_KIND_FOLDER)
SOURCE_KIND_HELP: str = "Jeden obraz – nośnik analizy pojedynczej (Lab); folder – zbiór badania statystycznego (plany badania w Lab)."

ATTACK_EDITOR_KEY: str = "attack-step-editor"
ATTACK_EDITOR_GENERATION_KEY: str = "attack-step-editor-generation"
ATTACK_LIST_SUFFIX: str = "attack-list"
ATTACK_LIST_NEXT_ID_SUFFIX: str = "attack-list-next-id"
SHARED_ATTACK_LIST_KEY: str = f"{CONFIG_PREFIX}-{ATTACK_LIST_SUFFIX}"
DEFAULT_EDITOR_ATTACK: str = attack_mgr.attack_names()[0]
SEED_PARAM: str = "seed"
CROP_ATTACK: str = "cropping"
CROP_RESYNC_PARAM: str = "oracle_resync"
CROP_FRACTION_PARAM: str = "fraction"
CROP_REGION_MIN_SIZE: int = 1
CROP_MODE_REGION: str = "Fragment zaznaczony myszą"
CROP_MODE_FRACTION: str = "Bez obszaru (wariant fraction)"
CROP_MODES: tuple[str, ...] = (CROP_MODE_REGION, CROP_MODE_FRACTION)
FULL_REGION: tuple[int, int, int, int] = (0, 0, image_mgr.COVER_SIZE, image_mgr.COVER_SIZE)
EMPTY_REGION: tuple[int, int, int, int] = (0, 0, 0, 0)
ATTACK_PREVIEW_CACHE_ENTRIES: int = 64
RANGE_BOUNDS: tuple[str, ...] = ("start", "stop", "step")
RANGE_ENABLED: str = "enabled"
RANGE_TARGET: str = "target"
KEY_SEPARATOR: str = "-"
PROFILE_PREFIX: str = "Profile_"
VISIBLE_WATERMARK_PATTERN: re.Pattern[str] = re.compile(
    r"\b(?:widoczn\w*\s+znakowani\w*|znakowani\w*\s+widoczn\w*|visible\s+watermark\w*)",
    re.IGNORECASE,
)
STATEFUL_PLUGIN_PATTERN: re.Pattern[str] = re.compile(
    r"\b(?:klucz\w*\s+u_w|u_w\s*,\s*v_w|extraction\s+keys?|stanow\w*\s+ekstrakcj\w*)",
    re.IGNORECASE,
)
STATEFUL_PLUGIN_ATTRS: tuple[str, ...] = ("set_extraction_keys", "get_extraction_keys")

YES: str = "tak"
NO: str = "nie"
BLIND_EXTRACTION: str = "ślepa"
NON_BLIND_EXTRACTION: str = "nieślepa"
MISSING_VALUE: str = "—"
ALL_OPTION: str = "Wszystkie"
"""Pozycja „wszystkie wartości” filtrów ``all_or_one_choice``."""
THOUSANDS_MIN: int = 10_000
# Twarda spacja: liczba z odstępem tysięcy nie łamie się między wierszami chipu ani stopki.
THOUSANDS_SEPARATOR: str = " "
PARAMS_DISPLAY_SEPARATOR: str = ", "
CASCADE_DISPLAY_SEPARATOR: str = " + "
CITATION_TWO_AUTHORS: str = " i "
CITATION_ET_AL: str = " i in."
NO_ATTACK_HELP: str = f"Wariant `{metrics.NO_ATTACK}`: ekstrakcja z obrazu ze znakiem, bez ataku."
SIGNATURE_MODE_LABEL: str = "Podpis tekstowy (SHA3)"
PAYLOAD_MODE_HELP: str = (
    f"`{engine.PAYLOAD_LOGO}` – bity z binaryzacji pliku logo w rozmiarze profilu; "
    f"`{engine.PAYLOAD_RANDOM}` – bity pseudolosowe z ziarna i nazwy obrazu nośnego; "
    f"{SIGNATURE_MODE_LABEL} (`{engine.PAYLOAD_SIGNATURE}`) – skrót SHA3-256 tekstu powtórzony na nośniku profilu, "
    "odczytywany głosowaniem większościowym kopii."
)
SIGNATURE_TEXT_LABEL: str = "Treść podpisu"
SIGNATURE_TEXT_HELP: str = (
    f"Tekst deklarowany, do {payload_mgr.SIGNATURE_TEXT_MAX_CHARS} znaków: obraz podpisuje skrót SHA3-256 tekstu "
    "po normalizacji Unicode NFC, więc z obrazu nie odczytuje się tekstu, tylko potwierdza tekst deklarowany. "
    "Białe znaki na początku i końcu tekstu są obcinane."
)
SIGNATURE_TEXT_PLACEHOLDER: str = "np. WATERapp 2026"
SIGNATURE_BITS_LABEL: str = "Długość podpisu L [bity]"
SIGNATURE_BITS_HELP: str = (
    "Pierwsze L bitów skrótu SHA3-256. Nośnik profilu (N bitów) mieści r = N / L kopii podpisu, a odczyt "
    "rozstrzyga każdy bit większością głosów kopii: krótszy podpis ma więcej kopii, dłuższy – mniejsze ryzyko kolizji."
)
SIGNATURE_TEXT_MISSING: str = "treść podpisu"
SIGNATURE_MIN_COPIES: int = 3
SIGNATURE_PREVIEW_HEIGHT_REM: float = 13.5
"""Stała wysokość kafelka podpisu wzorcowego [rem]: w pikselach rośnie z czcionką okna „Styl” jak tekst kafelka."""
SIGNATURE_TEXT_PREVIEW_CHARS: int = 40
SIGNATURE_DIGEST_GROUP: int = 8
ROLE_REFERENCE_SIGNATURE: str = "Podpis wzorcowy"
ROLE_DECODED_SIGNATURE: str = "Podpis odczytany"
SIGNATURE_EXPECTED_CAPTION: str = "Skrót oczekiwany"
SIGNATURE_DECODED_CAPTION: str = "Skrót odczytany"
SIGNATURE_HAMMING_HELP: str = "Odległość Hamminga HD podpisu odczytanego od wzorcowego i długość podpisu L."
SIGNATURE_TAU_HELP: str = (
    f"Próg weryfikacji τ_L: największe e z P(Bin(L, 1/2) ≤ e) ≤ α = {metrics.FPR_TARGET:.1%}; "
    "podpis jest potwierdzony, gdy HD ≤ τ_L."
)
SIGNATURE_COPIES_HELP: str = "Liczba kopii podpisu na nośniku profilu: r = N / L (N – liczba bitów profilu)."
SIGNATURE_FALSE_ALARM_HELP: str = (
    "Prawdopodobieństwo fałszywego potwierdzenia odczytu losowego: P_fa = P(Bin(L, 1/2) ≤ τ_L)."
)
SIGNATURE_VERIFIED_HELP: str = "Podpis potwierdzony: HD ≤ τ_L (obraz podpisano tekstem deklarowanym)."
SIGNATURE_EXACT_HELP: str = "Odczyt dokładny: HD = 0 (podpis przetrwał bez błędu bitu)."
SIGNATURE_RAW_BER_HELP: str = "BER kanału: nośnik powtórzonego podpisu przed głosowaniem większościowym."
SIGNATURE_TIES_HELP: str = (
    "Remisy: pozycje podpisu z równą liczbą głosów 0 i 1 przy parzystej liczbie kopii; rozstrzyga kopia pierwsza."
)
SIGNATURE_MISSING_READOUT: str = "Brak odczytu podpisu (plik 3_extracted/)."
SIGNATURE_VERDICT_LABELS: Mapping[bool, tuple[str, str]] = {
    False: ("podpis potwierdzony", "odczyt dokładny"),
    True: ("potwierdzony", "dokładny"),
}
"""Etykiety chipów werdyktu panelu podpisu: pełne i krótkie (``compact`` – wąska kolumna siatki ``Lab``)."""
PAYLOAD_SEED_HELP: str = (
    f"Ziarno generatora bitów trybu `{engine.PAYLOAD_RANDOM}`; ten sam obraz nośny i to samo ziarno dają ten sam ładunek."
)
CROP_MODE_HELP: str = (
    "Fragment zaznaczony myszą staje się nowym obrazem 512x512; bez obszaru atak zeruje brzeg obrazu "
    "obejmujący ułamek `fraction` powierzchni (wariant `fraction`)."
)
RANGE_BOUND_HELP: Mapping[str, str] = {
    "start": "Pierwsza wartość parametru w zakresie.",
    "stop": "Ostatnia wartość parametru (włącznie, gdy wypada na krok).",
    "step": "Odstęp kolejnych wartości zakresu.",
}
PASSED_COLUMN: str = "passed"
PLUGIN_COLUMN: str = "plugin"
PAYLOAD_MODES: tuple[str, ...] = (engine.PAYLOAD_LOGO, engine.PAYLOAD_RANDOM, engine.PAYLOAD_SIGNATURE)
PAYLOAD_MODE_LABELS: Mapping[str, str] = {
    engine.PAYLOAD_LOGO: engine.PAYLOAD_LOGO,
    engine.PAYLOAD_RANDOM: engine.PAYLOAD_RANDOM,
    engine.PAYLOAD_SIGNATURE: SIGNATURE_MODE_LABEL,
}
RESULTS_CACHE_ENTRIES: int = 8

USER_INPUT_ERRORS: tuple[type[Exception], ...] = (
    ValueError,
    KeyError,
    FileNotFoundError,
    FileExistsError,
    PermissionError,
    TypeError,
)

PluginRequest = tuple[str, dict[str, Any]]
AttackCascade = list[tuple[str, dict[str, Any]]]
RegionValues = tuple[int, int, int, int]
Badge = tuple[str, str] | tuple[str, str, str | None]
ParamHelpRow = tuple[str, Any, str]


@dataclass(frozen=True)
class FontScale:
    """Wielkość czcionki z okna „Styl”: rozmiar bazowy aplikacji [px] i mnożnik czcionek wykresów ``Analiza``."""

    root_px: int
    chart_scale: float

    @property
    def app_scale(self) -> float:
        """Mnożnik czcionki aplikacji względem domyślnych 16 px przeglądarki."""
        return self.root_px / BROWSER_FONT_PX


FONT_SCALES: Mapping[str, FontScale] = {
    FONT_SIZE_STANDARD: FontScale(BROWSER_FONT_PX, 1.0),
    FONT_SIZE_MEDIUM: FontScale(20, 1.5),
    FONT_SIZE_LARGE: FontScale(24, 2.0),
}


@dataclass(frozen=True)
class PayloadSettings:
    """Profil i źródło ładunku konfiguracji wspólnej (argumenty ``profile``, ``payload_mode``, ``seed`` silnika).

    ``text`` i ``signature_bits`` – treść podpisu (po obcięciu białych znaków) i długość ``L`` trybu ``signature``.
    """

    profile: str
    mode: str
    seed: int
    text: str = ""
    signature_bits: int = payload_mgr.DEFAULT_SIGNATURE_BITS

    @property
    def is_signature(self) -> bool:
        """Czy ładunek jest podpisem tekstowym (tryb ``signature``)."""
        return self.mode == engine.PAYLOAD_SIGNATURE

    @property
    def signature_options(self) -> dict[str, Any]:
        """Argumenty ``text`` i ``signature_bits`` funkcji silnika; poza trybem ``signature`` – pusty słownik."""
        if not self.is_signature:
            return {}
        return {"text": self.text, "signature_bits": self.signature_bits}


@dataclass(frozen=True)
class SignaturePreview:
    """Podgląd podpisu przed osadzeniem: skrót szesnastkowy, ``L``, liczba kopii ``r = N / L``, ``τ_L`` i ``P_fa``."""

    digest: str
    signature_bits: int
    carrier_bits: int
    copies: int
    tau_bits: int
    false_alarm: float


@dataclass(frozen=True)
class QueueEntry:
    """Wpis listy algorytmów analizy: stały identyfikator (część kluczy kontrolek, nie pozycja) i klucz wtyczki."""

    entry_id: int
    plugin: str


@dataclass(frozen=True)
class ImageCell:
    """Komórka wiersza obrazów: rola kafelka, nazwa roli obrazu i obraz.

    ``image`` to plik, tablica ``uint8`` 512x512 albo ``None`` (brak pliku). ``source`` – treść
    dymku podpisu (dla pliku domyślnie jego ścieżka). ``scale_max`` – górna granica paska
    skali mapy różnic; ``None`` dla obrazów bez skali. ``placeholder`` – treść komórki
    zastępczej wyświetlanej zamiast obrazu celowo pominiętego (np. wariant ``none`` w Lab).
    ``panel`` – zawartość tekstowa rysowana zamiast obrazu (panel podpisu sesji ``signature``).
    """

    tile_role: str
    role: str
    image: Path | np.ndarray | None
    source: str = ""
    scale_max: int | None = None
    placeholder: str = ""
    panel: Callable[[], None] | None = None

    @property
    def help_text(self) -> str:
        """Ścieżka pliku albo opis źródła obrazu wyświetlany w dymku podpisu."""
        if self.source:
            return self.source
        return display_path(self.image) if isinstance(self.image, Path) else self.role

    @property
    def available(self) -> bool:
        """Czy obraz istnieje (tablica albo istniejący plik)."""
        if isinstance(self.image, Path):
            return self.image.is_file()
        return self.image is not None


@dataclass(frozen=True)
class PreviewSource:
    """Plik, na którym edytor kroku ataku liczy podgląd, i nazwa jego roli."""

    path: Path
    role: str


@dataclass(frozen=True)
class FloatControlSpec:
    """Adaptacyjny krok, precyzja i typ kontrolki parametru ``float``."""

    step: float
    decimals: int
    use_slider: bool

    @property
    def format(self) -> str:
        """Format liczbowy ``st.slider`` / ``st.number_input`` bez artefaktów zmiennoprzecinkowych."""
        return f"%.{self.decimals}f"


@dataclass(frozen=True)
class AttackEntry:
    """Pozycja listy ataków i kaskad: stały identyfikator (część kluczy kontrolek, nie pozycja) i lista kroków."""

    cascade_id: int
    steps: AttackCascade


@dataclass(frozen=True)
class RangeValidation:
    """Wynik walidacji na żywo zakresu ``start..stop..step``."""

    text: str
    values: tuple[int | float, ...]
    error: str | None = None

    @property
    def valid(self) -> bool:
        """Czy zakres jest poprawny i gotowy do przekazania silnikowi."""
        return self.error is None

    @property
    def count(self) -> int:
        """Liczba wyliczonych wartości zakresu."""
        return len(self.values)


@dataclass(frozen=True)
class StepEditorTarget:
    """Otwarty edytor kroku: lista ataków, stały identyfikator pozycji (``None`` – nowy atak) i krok (``None`` – nowy krok).

    ``generation`` tworzy nowe klucze kontrolek przy każdym otwarciu, więc edytor startuje od wartości kroku.
    """

    prefix: str
    cascade_id: int | None
    step: int | None
    generation: int


@dataclass(frozen=True)
class RangeTarget:
    """Parametr siły ataku jednoetapowego wybrany do zakresu ``start..stop..step``.

    ``cascade_id`` to stały identyfikator pozycji listy ataków (nie przesuwa się po usunięciu innej pozycji),
    ``number`` to bieżący numer pozycji na liście (od 1), a ``default`` – bieżąca wartość parametru w kroku.
    """

    cascade_id: int
    number: int
    attack: str
    param: str
    low: float
    high: float
    is_int: bool
    default: int | float | None = None

    @property
    def label(self) -> str:
        """Etykieta pozycji wyboru: ``#<numer> · <atak>.<parametr>``."""
        return f"#{self.number} · {self.attack}.{self.param}"

    @property
    def key(self) -> str:
        """Fragment kluczy kontrolek zakresu: stały dla pozycji ``cascade_id`` i parametru."""
        return f"{self.cascade_id}-{self.attack}-{self.param}"


@dataclass(frozen=True)
class StageLink:
    """Przejście do zakładki pod wynikami etapu: strona, etykieta, opcjonalne ``st.query_params`` i dymek."""

    page: str
    label: str
    query_params: Mapping[str, str] | None = None
    help: str | None = None


@dataclass(frozen=True)
class AttackRange:
    """Zakres parametru ataku jednoetapowego ustawiony w kafelku: cel, tekst ``start..stop..step`` i wynik walidacji."""

    target: RangeTarget
    text: str
    validation: RangeValidation


@dataclass(frozen=True)
class PluginRangeTarget:
    """Parametr wpisu listy algorytmów wybrany do zakresu ``start..stop..step``.

    ``number`` to bieżąca pozycja wpisu (``#n``); ``entry_id`` – stały identyfikator wpisu.
    """

    entry_id: int
    number: int
    plugin: str
    param: str

    @property
    def key(self) -> str:
        """Wartość listy wyboru i fragment kluczy pól zakresu – stały przy usuwaniu innych wpisów."""
        return f"{self.entry_id}-{self.param}"

    @property
    def label(self) -> str:
        """Etykieta pozycji wyboru: ``#n · <name> · <symbol (nazwa)>``."""
        spec = _plugin_schema(self.plugin).get(self.param, {})
        return f"#{self.number} · {plugin_label(self.plugin)} · {plugin_param_label(self.param, spec)}"


@dataclass(frozen=True)
class PluginRange:
    """Aktywny zakres parametru wpisu listy algorytmów: cel, tekst ``start..stop..step`` i wynik walidacji."""

    target: PluginRangeTarget
    text: str
    validation: RangeValidation


@dataclass(frozen=True)
class PluginChoice:
    """Lista algorytmów konfiguracji wspólnej i aktywne zakresy parametrów w kafelkach wpisów."""

    entries: list[QueueEntry]
    range_targets: tuple[PluginRangeTarget, ...] = ()
    ranges: tuple[PluginRange, ...] = ()

    @property
    def range_enabled(self) -> bool:
        """Czy co najmniej jeden wpis listy algorytmów ma włączony zakres parametru."""
        return bool(self.range_targets)


@dataclass(frozen=True)
class AttackChoice:
    """Lista kaskad konfiguracji wspólnej i aktywne niezależne zakresy na kafelkach ataków jednoetapowych."""

    entries: list[AttackEntry]
    ranges: tuple[AttackRange, ...] = ()

    @property
    def cascades(self) -> list[AttackCascade]:
        """Kaskady jako listy kroków w kolejności listy ataków."""
        return [list(entry.steps) for entry in self.entries]

    @property
    def range_targets(self) -> tuple[RangeTarget, ...]:
        """Cele wszystkich aktywnych zakresów parametrów ataków."""
        return tuple(item.target for item in self.ranges)

    @property
    def range_enabled(self) -> bool:
        """Czy co najmniej jeden atak jednoetapowy ma włączony zakres parametru."""
        return bool(self.ranges)


@dataclass(frozen=True)
class PluginSummaryItem:
    """Zwięzły opis wariantu albo grupy wariantów jednej wtyczki w podsumowaniu konfiguracji sesji."""

    plugin: str
    params_text: str
    params_help: str
    count: int


@dataclass(frozen=True)
class SharedConfiguration:
    """Konfiguracja wspólna zakładek odczytana ze ``st.session_state``: argumenty silnika.

    ``plugins`` i ``attacks`` zawierają tekst zakresu ``start..stop..step`` w miejscu wartości
    parametru objętego zakresem (rozwinięcie wykonuje ``core``).
    """

    source_kind: str
    image: Path | None
    folder: Path | None
    payload: PayloadSettings
    logo: Path
    plugins: list[PluginRequest]
    attacks: list[AttackCascade]

    @property
    def embedding_source(self) -> Path | None:
        """Źródło etapu ``embed`` w zakładce Osadzanie: obraz albo folder według przełącznika źródła."""
        return self.folder if self.source_kind == SOURCE_KIND_FOLDER else self.image


def page_header(title: str, description: str) -> DeltaGenerator:
    """Nagłówek widoku: tytuł i jedno zdanie roli widoku | rząd przycisków.

    Returns:
        Poziomy kontener prawej kolumny na przyciski nawigacji i eksportu widoku.
    """
    title_column, actions_column = st.columns([3, 1], vertical_alignment="center")
    with title_column:
        st.header(title)
        st.caption(description)
    with actions_column:
        return st.container(horizontal=True, horizontal_alignment="right")


def tile(role: str, identifier: str, fill_row: bool = False, height: int | None = None) -> DeltaGenerator:
    """Kafelek ``st.container(border=True)`` z kluczem ``tile-<rola>-<identyfikator>`` (rola z ``gui/theme.css``).

    Identyfikator jest sprowadzany do znaków ``[a-z0-9-]``, bo klucz staje się klasą CSS ``st-key-*``.
    ``fill_row`` – kafelek w kolumnie siatki dorównuje wysokością najwyższemu kafelkowi wiersza
    (``height="stretch"``); ``height`` – stała wysokość w pikselach (np. podgląd podpisu w kroku ładunku).

    Raises:
        ValueError: Nieznana rola kafelka.
    """
    if role not in TILE_ROLES:
        raise ValueError(f"Nieznana rola kafelka {role!r}; dozwolone: {sorted(TILE_ROLES)}.")
    slug = TILE_KEY_INVALID_CHARACTERS.sub("-", identifier.lower()).strip("-")
    resolved: int | str = height if height is not None else TILE_HEIGHT_FILL_ROW if fill_row else TILE_HEIGHT_CONTENT
    return st.container(border=True, key=f"tile-{role}-{slug}", height=resolved)


def danger_key(key: str) -> str:
    """Klucz przycisku usuwania: prefiks ``danger-`` nadaje mu czerwony styl z ``gui/theme.css``."""
    return f"{DANGER_KEY_PREFIX}{key}"


def panel(label: str, key: str, expanded: bool) -> DeltaGenerator:
    """Panel zwijany konfiguracji widoku ze stanem w ``st.session_state[key]``.

    ``expanded`` ustawia stan początkowy przy pierwszym wyświetleniu widoku (gdy ``key`` nie ma
    jeszcze w ``st.session_state``). Do ``st.expander`` trafia stałe ``expanded=False``, aby zmiana
    warunku początkowego (np. jednorazowe ``?plan=1``) nie zmieniała tożsamości widżetu i nie
    zwijała otwartego panelu przy interakcjach wewnątrz. Przycisk akcji zwija panel funkcją zwrotną
    ``collapse_panel``, więc wyniki zajmują całą szerokość.
    """
    if key not in st.session_state:
        st.session_state[key] = expanded
    return st.expander(label, expanded=False, key=key, on_change="rerun")


def collapse_panel(key: str) -> None:
    """Funkcja zwrotna przycisku akcji: zwija panel ``key`` przed przebiegiem skryptu z akcją."""
    st.session_state[key] = False


@st.fragment
def lazy_expander(label: str, key: str, body: Callable[[], None]) -> None:
    """Zwinięty panel budujący zawartość dopiero po rozwinięciu; rozwinięcie przebudowuje tylko ten panel."""
    expander = st.expander(label, key=key, on_change="rerun")
    if expander.open:
        with expander:
            body()


@contextmanager
def paginated[T](items: Sequence[T], key: str, noun: str, page_size: int = TILE_PAGE_SIZE) -> Iterator[Sequence[T]]:
    """Bieżąca strona ``items`` z paskiem ``st.pagination`` nad i pod kafelkami, gdy pozycji jest więcej niż ``page_size``.

    Siatka buduje wyłącznie kafelki bieżącej strony, więc setki kombinacji sesji nie wydłużają przebiegu skryptu
    ani strony. Zapamiętana strona spoza bieżącej liczby stron (np. po zawężeniu filtra) wraca do pierwszej.
    """
    pages = math.ceil(len(items) / page_size)
    if pages <= 1:
        yield items
        return
    if st.session_state.get(key, 1) > pages:
        st.session_state.pop(key, None)
    page = st.session_state.get(key, 1)
    first = (page - 1) * page_size
    shown = items[first : first + page_size]
    caption = f"{noun} {first + 1}–{first + len(shown)} z {len(items)}"
    _page_bar(pages, page, key, PAGE_TOP_SUFFIX, caption)
    yield shown
    _page_bar(pages, page, key, PAGE_BOTTOM_SUFFIX, caption)


def _page_bar(pages: int, page: int, key: str, position: str, caption: str) -> None:
    # Strona leży pod kluczem zwykłym, a klucz paska zawiera numer strony: po zmianie strony oba paski powstają
    # na nowo z ``default=page``. Zapis wartości do klucza ``st.pagination`` (``default`` zawsze ustawiony)
    # wywołałby ostrzeżenie Streamlit o wartości domyślnej nadpisanej przez Session State API.
    widget_key = f"{key}{position}-{page}"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.pagination(pages, default=page, key=widget_key, on_change=_store_page, args=(widget_key, key))
        st.caption(caption)


def _store_page(widget_key: str, key: str) -> None:
    st.session_state[key] = st.session_state[widget_key]


def source_control(key: str) -> str:
    """Wybór źródła: „Bieżąca sesja” (domyślnie) albo „Plik własny” – funkcja bez zmiany sesji."""
    return st.segmented_control("Źródło", SOURCES, default=SOURCE_SESSION, required=True, key=key)


def badge_row(badges: Sequence[Badge]) -> None:
    """Rząd chipów ``st.badge`` (tekst, kolor, opcjonalny dymek ``help``) w jednej linii."""
    with st.container(horizontal=True):
        for label, color, *help_text in badges:
            st.badge(label, color=color, help=help_text[0] if help_text else None)


def plugin_label(key: str) -> str:
    """Nazwa algorytmu w widokach: ``report_mgr.plugin_name`` – ta sama co w raporcie PDF."""
    return report_mgr.plugin_name(key)


def short_citation(source: Mapping[str, Any]) -> str:
    """Cytat skrócony ``source``: „Singh, 2017”, „Kundur i Hatzinakos, 1998”, „Chang i in., 2007”."""
    surnames = [_surname(str(author)) for author in source["authors"]]
    if len(surnames) == 1:
        authors = surnames[0]
    elif len(surnames) == 2:
        authors = CITATION_TWO_AUTHORS.join(surnames)
    else:
        authors = f"{surnames[0]}{CITATION_ET_AL}"
    return f"{authors}, {source['year']}"


def plugin_chip(key: str) -> Badge:
    """Chip algorytmu (``blue``) z dymkiem „<cytat skrócony>: <summary>.”."""
    info = _plugin_registry().get(key)
    if info is None:
        return plugin_label(key), "blue"
    return plugin_label(key), "blue", f"{short_citation(info.config['source'])}: {info.description}."


def plugin_badges(key: str, params: Mapping[str, Any]) -> list[Badge]:
    """Chip algorytmu i chip parametrów ``nazwa=wartość, …`` z opisem każdego parametru w dymku."""
    badges = [plugin_chip(key)]
    if params:
        badges.append((format_plugin_params(key, params), "gray", plugin_params_help(key, params)))
    return badges


def plugin_params(key: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """``params`` w kolejności deklaracji ``PLUGIN_CONFIG["params"]`` (kolejność kontrolek).

    ``results.csv`` i nazwy plików przechowują ``params`` z kluczami posortowanymi (``storage_mgr.canonical_json``),
    więc bez tego porządku ten sam chip miałby w różnych widokach inną kolejność parametrów.
    """
    declared = [name for name in _plugin_schema(key) if name in params]
    return {name: params[name] for name in [*declared, *(name for name in params if name not in declared)]}


def format_plugin_params(key: str, params: Mapping[str, Any]) -> str:
    """Parametry wtyczki do wyświetlenia w kolejności deklaracji: ``nazwa=wartość, nazwa=wartość``."""
    return format_params(plugin_params(key, params))


def plugin_params_help(key: str, params: Mapping[str, Any]) -> str:
    """Dymek chipu parametrów wtyczki: ``symbol (nazwa) = wartość – opis`` z ``PLUGIN_CONFIG["params"]``."""
    schema = _plugin_schema(key)
    rows = [
        (plugin_param_label(name, schema.get(name, {})), value, str(schema.get(name, {}).get("description", "")))
        for name, value in plugin_params(key, params).items()
    ]
    return params_help(rows)


def attack_params_help(name: str, params: Mapping[str, Any]) -> str:
    """Dymek parametrów kroku ataku: ``nazwa = wartość – opis`` z ``attack_mgr.PARAM_INFO``."""
    texts = attack_mgr.PARAM_INFO.get(name, {})
    return params_help(
        [(param, value, texts[param].description if param in texts else "") for param, value in params.items()]
    )


def params_help(rows: Sequence[ParamHelpRow]) -> str:
    """Treść dymku parametrów: lista Markdown z wierszem ``etykieta = wartość – opis`` na parametr."""
    return "\n".join(
        f"- {label} = {format_value(value)}" + (f" – {description}" if description else "")
        for label, value, description in rows
    )


def attack_chip(cascade: AttackCascade) -> Badge:
    """Chip ataku ``nazwa(param=wartość, …)``, kroki kaskady połączone `` + ``, z opisami parametrów w dymku.

    Pusta kaskada to wariant ``none`` (ekstrakcja z obrazu ze znakiem).
    """
    if not cascade:
        return metrics.NO_ATTACK, "gray", NO_ATTACK_HELP
    if len(cascade) == 1:
        name, params = cascade[0]
        return cascade_label(cascade), "gray", attack_params_help(name, params)
    sections = [
        f"{step_role(position, name)}\n\n{attack_params_help(name, params)}"
        for position, (name, params) in enumerate(cascade, start=1)
    ]
    return cascade_label(cascade), "gray", "\n\n".join(sections)


def details(lines: Sequence[str]) -> None:
    """Zwinięty panel „Szczegóły” kafelka: nazwy ról → ścieżki plików i parametry operacji."""
    with st.expander("Szczegóły"):
        st.markdown("\n".join(f"- {line}" for line in lines))


def image_row(cells: Sequence[ImageCell], key: str, columns: int | None = None) -> None:
    """Wiersz obrazów równej wielkości: kafelek z rolą na komórkę i podpis nazwą roli.

    Każdy obraz ma 512x512 px i szerokość kolumny, najwyżej limit ``IMAGE_MAX_WIDTHS_REM`` z okna „Styl”
    (reguła kafelka ``IMAGE_CELL_MARKER`` w ``gui/theme.css``), więc wszystkie wyświetlają się w tej samej
    wielkości. ``columns`` – liczba kolumn wiersza (domyślnie liczba komórek, najwyżej
    ``IMAGE_ROW_MAX``); wolne kolumny zostają puste, a dłuższa lista zawija się do kolejnego wiersza.
    """
    count = min(max(columns or len(cells), 1), IMAGE_ROW_MAX)
    for start in range(0, len(cells), count):
        row = cells[start : start + count]
        for offset, (column, cell) in enumerate(zip(st.columns(count), row)):
            with column, tile(cell.tile_role, f"{key}-{IMAGE_CELL_MARKER}-{start + offset}", fill_row=True):
                _render_image_cell(cell)


def difference_cell(reference: Path, compared: Path, role: str, zmax: int | None = None) -> ImageCell:
    """Komórka mapy różnic pary plików (``metrics.difference_map``) w skali ``inferno`` od 0 do ``zmax``.

    ``zmax`` – wspólny górny kraniec skali siatki (Lab); domyślnie największa wartość mapy.
    """
    source = f"{display_path(reference)} → {display_path(compared)}"
    if not (reference.is_file() and compared.is_file()):
        return ImageCell(TILE_NEUTRAL, role, None, source)
    colored, scale = _difference_image(
        str(reference), reference.stat().st_mtime_ns, str(compared), compared.stat().st_mtime_ns, zmax
    )
    return ImageCell(TILE_NEUTRAL, role, colored, source, scale)


def difference_scale(zmax: int) -> None:
    """Pasek skali mapy różnic: gradient tablicy barw i zakres ``0 … zmax``."""
    st.image(_difference_scale_bar(), width="stretch", alt=f"Skala barw mapy różnic od 0 do {zmax}")
    st.caption(f"`0 … {zmax}`  {DIFFERENCE_SCALE_TITLE}")


def embedding_quality(cover: Path, embedded: Path) -> tuple[float, float] | None:
    """PSNR i SSIM pary nośnik → obraz ze znakiem (``metrics.psnr``, ``metrics.ssim`` jak w ``evaluate()``).

    Podgląd w RAM buforowany po (ścieżka, czas modyfikacji); ``None`` bez pary plików.
    """
    if not (cover.is_file() and embedded.is_file()):
        return None
    return _embedding_quality(str(cover), cover.stat().st_mtime_ns, str(embedded), embedded.stat().st_mtime_ns)


def reference_mark(
    manifest: Mapping[str, Any], image_name: str, size: int | None = MARK_DISPLAY_SIZE
) -> tuple[np.ndarray, str]:
    """Znak wzorcowy obrazu sesji w rozmiarze ``size`` px (``None`` – rozmiar rzeczywisty) i jego źródło.

    Wzorzec liczy ``report_mgr.reference_logo`` (ten sam co w raporcie PDF): tryb ``logo`` – logo
    z manifestu po binaryzacji profilu; tryb ``random`` – bity dla nazwy obrazu i ziarna jako obraz.
    """
    payload = manifest["payload"]
    profile = str(manifest["profile"])
    if payload["mode"] == engine.PAYLOAD_RANDOM:
        mark = _reference_mark(storage_mgr.canonical_json(dict(payload)), profile, image_name, 0, size)
        return mark, f"{engine.PAYLOAD_RANDOM}:seed={payload['seed']} · {image_name}"
    logo = project_path(payload["logo"])
    mark = _reference_mark(storage_mgr.canonical_json(dict(payload)), profile, image_name, logo.stat().st_mtime_ns, size)
    return mark, display_path(logo)


def heatmap_colorscale() -> str:
    """Wybrana percepcyjna skala barw map ciepła z okna „Styl” (domyślnie ``inferno``)."""
    value = st.session_state.get(HEATMAP_COLORSCALE_KEY, report_mgr.DEFAULT_HEATMAP_COLORSCALE)
    if value in report_mgr.HEATMAP_COLORSCALES:
        return str(value)
    return report_mgr.DEFAULT_HEATMAP_COLORSCALE


def light_chart_background() -> bool:
    """Czy w oknie „Styl” wybrano jasne tło wykresów ``Analiza`` (domyślnie ciemne)."""
    return st.session_state.get(CHART_BACKGROUND_KEY) == CHART_BACKGROUND_LIGHT


def font_scale() -> FontScale:
    """Wielkość czcionki wybrana w oknie „Styl” (domyślnie ``DEFAULT_FONT_SIZE``)."""
    return FONT_SCALES.get(st.session_state.get(FONT_SIZE_KEY, DEFAULT_FONT_SIZE), FONT_SCALES[DEFAULT_FONT_SIZE])


def image_max_width_rem() -> float:
    """Limit szerokości obrazów ``image_row`` wybrany w oknie „Styl” [rem] (domyślnie ``DEFAULT_IMAGE_SIZE``)."""
    size = st.session_state.get(IMAGE_SIZE_KEY, DEFAULT_IMAGE_SIZE)
    return IMAGE_MAX_WIDTHS_REM.get(size, IMAGE_MAX_WIDTHS_REM[DEFAULT_IMAGE_SIZE])


def apply_style_settings() -> None:
    """Rozmiar bazowy czcionki aplikacji i limit szerokości obrazów z okna „Styl”.

    ``theme.baseFontSize`` działa wyłącznie z ``config.toml``, a rozmiary tekstu i odstępów Streamlit są w ``rem``,
    więc zmiana ``font-size`` korzenia dokumentu skaluje całą aplikację w trakcie działania. Limit obrazów w ``rem``
    (zmienna ``--image-max-width`` z ``gui/theme.css``) rośnie razem z czcionką, także przy powiększeniu Ctrl ±.
    """
    st.html(
        f"<style>html:root {{ font-size: {font_scale().root_px}px !important; "
        f"--image-max-width: {image_max_width_rem():g}rem; }}</style>"
    )


def render_style_settings() -> None:
    """Okno ``st.popover("Styl")`` obok „Pomocy”: sekcje „Czcionka”, „Obrazy” i „Wykresy”."""
    st.markdown("**Czcionka**")
    st.segmented_control(
        "Wielkość czcionki",
        list(FONT_SCALES),
        default=DEFAULT_FONT_SIZE,
        required=True,
        width="stretch",
        key=FONT_SIZE_KEY,
        help=" · ".join(
            f"{label}: aplikacja {scale.root_px} px, wykresy ×{scale.chart_scale:g}" for label, scale in FONT_SCALES.items()
        ),
    )
    st.markdown("**Obrazy**")
    st.segmented_control(
        "Wielkość obrazów",
        list(IMAGE_MAX_WIDTHS_REM),
        default=DEFAULT_IMAGE_SIZE,
        required=True,
        width="stretch",
        key=IMAGE_SIZE_KEY,
        help="Najwięcej szerokości obrazu w wierszach kafelków; rośnie z wielkością czcionki. "
        + " · ".join(f"{label}: {width:g} rem" for label, width in IMAGE_MAX_WIDTHS_REM.items()),
    )
    st.markdown("**Wykresy**")
    _render_chart_settings()


def _render_chart_settings() -> None:
    st.segmented_control(
        "Tło wykresów",
        CHART_BACKGROUNDS,
        default=CHART_BACKGROUND_DARK,
        required=True,
        key=CHART_BACKGROUND_KEY,
        width="stretch",
        help="Tło wykresów zakładki Analiza. Jasne poprawia czytelność na projektorze i na zrzutach ekranu; PDF jest zawsze jasny.",
    )
    selected = st.segmented_control(
        "Skala barw map ciepła",
        report_mgr.HEATMAP_COLORSCALES,
        default=report_mgr.DEFAULT_HEATMAP_COLORSCALE,
        required=True,
        key=HEATMAP_COLORSCALE_KEY,
        width="stretch",
        help="Percepcyjnie jednorodna skala barw (bez czerwono-zielonej RdYlGn_r), rozróżnialna przy deuteranopii i protanopii.",
    )
    resolved = selected if selected in report_mgr.HEATMAP_COLORSCALES else report_mgr.DEFAULT_HEATMAP_COLORSCALE
    st.image(
        colorscale_bar(resolved),
        width="stretch",
        alt=f"Pasek gradientu skali barw {resolved} od 0 do {metrics.RANDOM_GUESS_BER} BER",
    )
    


def export_pdf_report(session: Path, initial_name: str, compare_session: Path | None = None) -> None:
    """Okno „Zapisz jako”, a po wyborze pliku zapis bajtów ``report_mgr.export_pdf`` sesji (jak CLI ``report --pdf``).

    Wywoływana wyłącznie w gałęzi przycisku akcji; anulowanie okna nie zmienia niczego.
    """
    target = explorer_save_file(PDF_SAVE_TITLE, initial_name, PDF_FILETYPES)
    if target is None:
        return
    with input_errors(), st.spinner("Generowanie raportu PDF"):
        target.write_bytes(
            report_mgr.export_pdf(
                session,
                heatmap_colorscale=heatmap_colorscale(),
                compare_session=compare_session,
            )
        )
        st.success(f"Zapisano raport PDF: `{target}`")


def cover_source_choices(include_folders: bool = True) -> dict[str, Path]:
    """Obrazy nośne do wyboru: etykieta (ścieżka względna, folder z ``/``) → ścieżka.

    Kolejność: ``src/example.png``, foldery i obrazy ``workspace/datasets/``, foldery i obrazy
    ``workspace/uploads/<nazwa>/``, obrazy ``workspace/uploads/``. Obrazy folderu liczącego ponad
    ``LISTED_FOLDER_IMAGES_MAX`` plików (np. zbiory COCO, BOWS2) są dostępne wyłącznie jako cały folder.
    """
    choices = {display_path(DEFAULT_COVER): DEFAULT_COVER}
    for folder in [*dataset_folders(include_uploads=False), *upload_folders()]:
        images = image_files(folder)
        if include_folders:
            choices[folder_label(folder)] = folder
        if len(images) <= LISTED_FOLDER_IMAGES_MAX:
            choices.update({display_path(image): image for image in images})
    choices.update({display_path(image): image for image in image_files(UPLOADS_DIR)})
    return choices


def folder_label(folder: Path) -> str:
    """Etykieta folderu na liście wyboru: ścieżka względna z końcowym ``/``."""
    return f"{display_path(folder)}{FOLDER_LABEL_SUFFIX}"


def choice_control(
    label: str,
    choices: Mapping[str, Path | None],
    key: str,
    help_text: str | None = None,
) -> Path | None:
    """``st.selectbox`` etykiet ``choices`` z kluczem stanu; wybór, którego już nie ma na liście, wraca do pierwszej pozycji.

    Pozycja o wartości ``None`` oznacza brak pliku (np. opcjonalne logo wzorcowe); pusta lista → ``None``.
    """
    if not choices:
        return None
    if st.session_state.get(key) not in choices:
        st.session_state.pop(key, None)
    _seed(key, next(iter(choices)))
    return choices[st.selectbox(label, list(choices), key=key, help=help_text)]


def explorer_open_images(title: str, multiple: bool = True) -> list[Path]:
    """Okno Eksploratora „Otwórz” z filtrem ``image_mgr.IMAGE_EXTENSIONS``; anulowanie → pusta lista."""
    with _explorer_window() as window:
        if window is None:
            return []
        if multiple:
            selected = window.dialogs.askopenfilenames(parent=window.root, title=title, filetypes=EXPLORER_IMAGE_FILETYPES)
        else:
            single = window.dialogs.askopenfilename(parent=window.root, title=title, filetypes=EXPLORER_IMAGE_FILETYPES)
            selected = (single,) if single else ()
    return [Path(path) for path in selected]


def explorer_open_plugin(title: str) -> Path | None:
    """Okno Eksploratora „Otwórz” z filtrem ``*.py`` (wtyczka użytkownika); anulowanie → ``None``."""
    with _explorer_window() as window:
        if window is None:
            return None
        selected = window.dialogs.askopenfilename(parent=window.root, title=title, filetypes=EXPLORER_PLUGIN_FILETYPES)
    return Path(selected) if selected else None


def explorer_save_file(title: str, initial_name: str, filetypes: Sequence[tuple[str, str]]) -> Path | None:
    """Okno Eksploratora „Zapisz jako”; ``None`` po anulowaniu."""
    extension = Path(initial_name).suffix
    with _explorer_window() as window:
        if window is None:
            return None
        selected = window.dialogs.asksaveasfilename(
            parent=window.root,
            title=title,
            initialfile=initial_name,
            defaultextension=extension,
            filetypes=list(filetypes),
        )
    return Path(selected) if selected else None


def explorer_choose_folder(title: str) -> Path | None:
    """Okno Eksploratora wyboru folderu; ``None`` po anulowaniu."""
    with _explorer_window() as window:
        if window is None:
            return None
        selected = window.dialogs.askdirectory(parent=window.root, title=title, mustexist=False)
    return Path(selected) if selected else None


def folder_choice_control(key: str, title: str) -> Path | None:
    """Przycisk „Wybierz folder…” (poza formularzem) i wybrana ścieżka zapamiętana jako definicja formularza."""
    if st.button("Wybierz folder…", key=f"{key}-button", type="secondary", width="stretch"):
        chosen = explorer_choose_folder(title)
        if chosen is not None:
            st.session_state[key] = str(chosen)
    stored = st.session_state.get(key)
    return Path(stored) if stored else None


def image_import_control(key: str, logo: bool = False, label: str = "Wczytaj z dysku…") -> list[Path]:
    """Wczytanie plików z dysku przez okno Eksploratora z podglądem przed zatwierdzeniem.

    „Wczytaj z dysku…” zapamiętuje wybrane pliki. Obraz: na podglądzie obrazu oryginalnego
    zaznacza się myszą obszar (pola ``x``, ``y``, szerokość, wysokość są widoczne i edytowalne),
    a obok widać wynik reguły 512x512 dla obszaru (``image_mgr.to_cover``) i opis operacji;
    bez obszaru – kadr środkowy całego obrazu. Logo – plik bez zmiany rozmiaru. „Zatwierdź”
    wywołuje ``storage_mgr.import_files`` (obraz → ``workspace/uploads/``, logo → ``workspace/payloads/``).

    Returns:
        Ścieżki plików zapisanych w tym przebiegu skryptu (pusta lista bez zatwierdzenia).
    """
    _image_import_button(key, logo, label)
    return _image_import_pending(key, logo)


def folder_import_control(key: str) -> Path | None:
    """„Wczytaj folder…” z podglądem przed zatwierdzeniem – jedyny przycisk wczytania w trybie „Folder”.

    Podgląd podaje folder docelowy ``workspace/uploads/<nazwa>/``, liczbę obrazów, pozycje pominięte
    (podfoldery, pliki innego typu) i pierwsze obrazy po regule 512x512 (cały obraz, bez obszaru);
    „Zatwierdź” wywołuje ``storage_mgr.import_folder`` z paskiem postępu.

    Returns:
        Folder docelowy wczytanego folderu (``None`` bez zatwierdzenia).
    """
    _folder_import_button(key)
    return _folder_import_pending(key)


def confirm_cancel_buttons(key: str, confirm_label: str, ready: bool) -> tuple[bool, bool]:
    """Para „<confirm_label>” | „Anuluj” w jednym wierszu bez zawijania, oba o równej szerokości.

    Returns:
        Kliknięcie przycisku zatwierdzenia i kliknięcie „Anuluj” w tym przebiegu skryptu.
    """
    with st.container(horizontal=True, wrap=False):
        confirm = st.button(confirm_label, key=f"{key}-confirm", type="primary", width="stretch", disabled=not ready)
        cancel = st.button("Anuluj", key=f"{key}-cancel", type="secondary", width="stretch")
    return confirm, cancel


def _image_import_button(key: str, logo: bool = False, label: str = "Wczytaj z dysku…") -> None:
    if st.button(label, key=f"{key}-open", type="secondary", width="stretch", wrap=True):
        selected = explorer_open_images("Wybierz logo" if logo else "Wybierz obrazy")
        if selected:
            _clear_import(key)
            st.session_state[f"{key}-pending"] = [str(path) for path in selected]


def _image_import_pending(key: str, logo: bool = False) -> list[Path]:
    pending = [Path(path) for path in st.session_state.get(f"{key}-pending", [])]
    if not pending:
        return []
    imported: list[Path] = []
    with tile(TILE_INPUT, f"{key}-import"):
        st.markdown("**Podgląd wczytania**")
        regions: list[image_mgr.CropRegion | None] | None = None
        preview_ready = False
        with input_errors():
            if logo:
                _logo_import_preview(pending)
            else:
                regions = _image_import_preview(key, pending)
            preview_ready = True
        confirm, cancel = confirm_cancel_buttons(key, "Zatwierdź", preview_ready)
        if confirm:
            with input_errors():
                files = storage_mgr.import_files(pending, logo=logo, regions=regions)
                imported = [file.target for file in files]
                _clear_import(key)
                st.success(
                    "Wczytano: " + "; ".join(f"`{display_path(file.target)}` ({file.describe()})" for file in files)
                )
        if cancel:
            _clear_import(key)
            st.rerun()
    return imported


def _folder_import_button(key: str) -> None:
    if st.button("Wczytaj folder…", key=f"{key}-open", type="secondary", width="stretch", wrap=True):
        chosen = explorer_choose_folder("Wybierz folder obrazów do analizy zbiorczej")
        if chosen is not None:
            st.session_state[f"{key}-pending"] = str(chosen)


def _folder_import_pending(key: str) -> Path | None:
    pending_key = f"{key}-pending"
    pending = st.session_state.get(pending_key)
    if not pending:
        return None
    imported: Path | None = None
    with tile(TILE_INPUT, f"{key}-import"):
        st.markdown("**Podgląd wczytania folderu**")
        preview_ready = False
        with input_errors():
            _folder_import_preview(storage_mgr.scan_import_folder(pending))
            preview_ready = True
        confirm, cancel = confirm_cancel_buttons(key, "Zatwierdź", preview_ready)
        if confirm:
            with input_errors(), progress_bar() as on_progress:
                folder = storage_mgr.import_folder(pending, on_progress=on_progress)
                imported = folder.target
                st.session_state.pop(pending_key, None)
                st.success(f"Wczytano folder `{display_path(folder.target)}/`: {folder.describe()}")
        if cancel:
            st.session_state.pop(pending_key, None)
            st.rerun()
    return imported


def stage_links(links: Sequence[StageLink]) -> None:
    """Przejścia do kolejnych zakładek jako przyciski pomocnicze w jednym wierszu równej szerokości.

    Przycisk zmienia wyłącznie stronę (``st.switch_page`` z ``query_params``); dane przekazuje sesja plikowa.
    """
    for column, link in zip(st.columns(len(links)), links):
        with column:
            clicked = st.button(
                link.label, key=f"stage-link-{Path(link.page).stem}", type="secondary", width="stretch", help=link.help
            )
        if clicked:
            st.switch_page(link.page, query_params=dict(link.query_params or {}))


def role_caption(role: str, path: Path | str) -> None:
    """Podpis obrazu nazwą roli z pełną ścieżką pliku w dymku ikony ``?``."""
    st.caption(role, help=display_path(path))


def own_image_step(title: str, import_key: str, image_key: str, hint: str) -> Path | None:
    """Krok „Obraz własny” funkcji na pliku własnym (Atak, Ekstrakcja).

    „Wczytaj z dysku…” zapisuje plik w ``workspace/uploads/`` i ustawia go jako wybraną pozycję listy
    wczytanych plików; pod listą podgląd obrazu z rolą „Obraz własny”. ``hint`` – podpis bez wczytanego pliku.

    Returns:
        Wybrany obraz własny albo ``None``, gdy w ``workspace/uploads/`` nie ma obrazów.
    """
    st.markdown(f"**{title}**")
    imported = image_import_control(import_key)
    if imported:
        st.session_state[image_key] = display_path(imported[0])
    uploads = {display_path(path): path for path in image_files(UPLOADS_DIR)}
    source = choice_control("Obraz własny (wczytane pliki)", uploads, image_key)
    if source is None:
        st.caption(hint)
        return None
    with input_errors():
        st.image(source_image(source), width="stretch", alt=f"{ROLE_OWN_IMAGE}: {source.name}")
        role_caption(ROLE_OWN_IMAGE, source)
        details([f"{ROLE_OWN_IMAGE} → `{display_path(source)}`"])
    return source


def cover_preview(path: Path) -> None:
    """Podgląd pojedynczego nośnika (Osadzanie, Lab): obraz po regule 512x512, podpis roli i opis reguły w „Szczegółach”."""
    with input_errors():
        st.image(source_image(path), width="stretch", alt=f"{ROLE_ORIGINAL}: {path.name}")
        role_caption(ROLE_ORIGINAL, path)
        details(
            [
                f"{ROLE_ORIGINAL} → `{display_path(path)}`",
                f"Reguła 512x512: `{cover_description(path)}`",
            ]
        )


def dataset_folders(include_uploads: bool = True) -> list[Path]:
    """Foldery z obrazem: ``workspace/datasets/`` (rekurencyjnie), ``workspace/uploads/`` i ``workspace/uploads/<nazwa>/``."""
    folders: list[Path] = []
    for root, subdirectories, files in os.walk(DATASETS_DIR):
        subdirectories.sort()
        if any(image_mgr.is_image_name(name) for name in files):
            folders.append(Path(root))
    if include_uploads:
        if image_files(UPLOADS_DIR):
            folders.append(UPLOADS_DIR)
        folders.extend(upload_folders())
    return folders


def upload_folders() -> list[Path]:
    """Foldery wczytane z dysku ``workspace/uploads/<nazwa>/`` z obrazem; bez katalogów tymczasowych importu (``.``)."""
    if not UPLOADS_DIR.is_dir():
        return []
    with os.scandir(UPLOADS_DIR) as entries:
        names = sorted(entry.name for entry in entries if entry.is_dir() and not entry.name.startswith("."))
    return [UPLOADS_DIR / name for name in names if image_files(UPLOADS_DIR / name)]


def logo_files() -> list[Path]:
    """Domyślne logo silnika (``src/logo.png``) oraz pliki logo z ``workspace/payloads/``."""
    return [engine.DEFAULT_LOGO, *image_files(storage_mgr.payloads_dir())]


def session_choices() -> dict[str, Path]:
    """Sloty sesji ``storage_mgr.session_slots()``: etykieta (``current``, ``previous``, ``saved/<nazwa>``) → katalog."""
    return {session_slot_label(slot["slot"]): Path(slot["path"]) for slot in storage_mgr.session_slots()}


def session_slot_label(slot: str) -> str:
    """Etykieta slotu sesji na liście wyboru: ``current``, ``previous`` albo ``saved/<nazwa>``."""
    return slot if slot in storage_mgr.RESERVED_SESSION_NAMES else f"{SAVED_SESSION_PREFIX}{slot}"


def session_stage_images(session: Path, stages: Sequence[str]) -> list[Path]:
    """Obrazy wskazanych katalogów etapów sesji (bieżącej lub zapisanej) w kolejności etapów."""
    return [path for stage in stages for path in image_files(session / stage)]


def current_manifest() -> dict[str, Any] | None:
    """Manifest bieżącej sesji albo ``None``, gdy sesja nie ma ``manifest.json``."""
    if not storage_mgr.manifest_path(storage_mgr.current_dir()).is_file():
        return None
    return storage_mgr.read_manifest()


def current_results() -> pd.DataFrame | None:
    """Wiersze ``results.csv`` bieżącej sesji albo ``None``, gdy plik nie istnieje."""
    if not storage_mgr.results_path(storage_mgr.current_dir()).is_file():
        return None
    return storage_mgr.read_results()


def session_results(session: Path) -> pd.DataFrame | None:
    """Wiersze ``results.csv`` sesji (bieżącej lub zapisanej) buforowane po czasie modyfikacji pliku."""
    path = storage_mgr.results_path(session)
    if not path.is_file():
        return None
    return _session_results(str(session), path.stat().st_mtime_ns)


def session_summary(session: Path) -> pd.DataFrame | None:
    """Raport zbiorczy ``metrics.summarize_results`` sesji buforowany po czasie modyfikacji ``results.csv``."""
    path = storage_mgr.results_path(session)
    if not path.is_file():
        return None
    return _session_summary(str(session), path.stat().st_mtime_ns)


def manifest_image_names(manifest: Mapping[str, Any]) -> list[str]:
    """Nazwy plików obrazów źródłowych analizy (wartości kolumny ``image``)."""
    return [Path(image).name for image in manifest["images"]]


def image_choice(manifest: Mapping[str, Any], key: str, label: str = "Obraz do podglądu") -> str:
    """Filtr obrazu źródłowego siatki: ``ALL_OPTION`` (domyślnie) albo nazwa jednego obrazu (``all_or_one_choice``)."""
    return all_or_one_choice(label, key, manifest_image_names(manifest), str)


def image_chips(manifest: Mapping[str, Any], selected: str, image_name: str) -> list[Badge]:
    """Chip nazwy obrazu źródłowego kafelka – tylko przy filtrze ``ALL_OPTION`` w sesji wieloobrazowej."""
    if selected != ALL_OPTION or len(manifest["images"]) < 2:
        return []
    return [(image_name, "gray", "Obraz źródłowy analizy")]


def manifest_plugins(manifest: Mapping[str, Any]) -> list[PluginRequest]:
    """Algorytmy sesji jako pary (klucz wtyczki, ``params``), także dla wtyczki użytkownika usuniętej po analizie.

    Klucz wynika z nazwy pliku w manifeście (``manifest_plugin_key``), bez wczytywania wtyczki,
    więc widoki wyników sesji działają, gdy pliku wtyczki już nie ma.
    """
    return [(manifest_plugin_key(plugin), dict(plugin["params"])) for plugin in manifest["plugins"]]


def manifest_cascades(manifest: Mapping[str, Any]) -> list[AttackCascade]:
    """Kaskady ataków sesji jako listy kroków (nazwa, parametry) – ``engine.manifest_cascades``."""
    return engine.manifest_cascades(manifest)


def cover_file(image_name: str) -> Path:
    """Nośnik obrazu źródłowego w ``0_cover/`` bieżącej sesji."""
    return _stage_file(storage_mgr.COVER_STAGE, storage_mgr.cover_stem(image_name))


def embedded_file(image_name: str, plugin_key: str, params: Mapping[str, Any]) -> Path:
    """Obraz ze znakiem kombinacji obraz × wtyczka w ``1_embedded/`` bieżącej sesji."""
    return _stage_file(storage_mgr.EMBEDDED_STAGE, storage_mgr.embedded_stem(image_name, plugin_key, params))


def attacked_file(embedded: Path, cascade: AttackCascade) -> Path:
    """Obraz po ataku lub kaskadzie w ``2_attacked/`` bieżącej sesji."""
    return _stage_file(storage_mgr.ATTACKED_STAGE, storage_mgr.attacked_stem(embedded.stem, cascade))


def row_cascade(row: Mapping[str, Any]) -> AttackCascade:
    """Kaskada ataków wiersza ``results.csv`` (``report_mgr.row_cascade``); pusta dla ``none``."""
    return report_mgr.row_cascade(row)


def row_embedded_file(row: Mapping[str, Any]) -> Path:
    """Obraz ze znakiem w ``1_embedded/`` dla wiersza ``results.csv``."""
    return embedded_file(row["image"], row["plugin"], json.loads(row["params"]))


def row_attacked_file(row: Mapping[str, Any]) -> Path:
    """Obraz poddany ekstrakcji: ``2_attacked/`` albo ``1_embedded/`` dla wariantu ``none``."""
    embedded = row_embedded_file(row)
    cascade = row_cascade(row)
    return attacked_file(embedded, cascade) if cascade else embedded


def extracted_file(row: Mapping[str, Any]) -> Path:
    """Odzyskane logo w ``3_extracted/`` bieżącej sesji dla wiersza ``results.csv`` (``report_mgr.recovered_mark_path``)."""
    return report_mgr.recovered_mark_path(storage_mgr.current_dir(), row)


def attack_label(row: Mapping[str, Any]) -> str:
    """Atak wiersza wyników do wyświetlenia (``cascade_label``) albo ``none``."""
    return cascade_label(row_cascade(row)) or metrics.NO_ATTACK


def cascade_label(cascade: AttackCascade) -> str:
    """Kaskada do wyświetlenia: ``jpeg(quality=50) + median(kernel=3)``; pusta – pusty napis."""
    return CASCADE_DISPLAY_SEPARATOR.join(step_chip(name, params) for name, params in cascade)


def find_result_row(
    results: pd.DataFrame | None,
    image_name: str,
    plugin_key: str,
    params: Mapping[str, Any],
    attack: str = metrics.NO_ATTACK,
) -> dict[str, Any] | None:
    """Wiersz ``results.csv`` kombinacji obraz × wtyczka × atak albo ``None``."""
    if results is None:
        return None
    matches = results[
        (results["image"] == image_name)
        & (results["plugin"] == plugin_key)
        & (results["params"] == storage_mgr.canonical_json(dict(params)))
        & (results["attack"] == attack)
    ]
    return None if matches.empty else matches.iloc[0].to_dict()


def format_params(params: Mapping[str, Any]) -> str:
    """Parametry do wyświetlenia: ``nazwa=wartość, nazwa=wartość``."""
    return PARAMS_DISPLAY_SEPARATOR.join(f"{name}={format_value(value)}" for name, value in params.items())


def format_value(value: Any) -> str:
    """Wartość do wyświetlenia: liczba całkowita ≥ 10 000 z odstępem tysięcy, pozostałe bez zmian."""
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) >= THOUSANDS_MIN:
        return f"{value:,}".replace(",", THOUSANDS_SEPARATOR)
    return str(value)


def options_key(prefix: str, options: Sequence[Any]) -> str:
    """Klucz kontrolki filtra zależny od listy opcji: nowa lista (inna sesja) zaczyna od wszystkich pozycji.

    Opcje mogą być krotkami (warianty algorytmu); ``storage_mgr.params_hash`` zapisuje je w JSON jak listy.
    """
    return f"{prefix}-{storage_mgr.params_hash(list(options))}"


def all_or_one_choice(label: str, key: str, values: Sequence[str], format_value: Callable[[str], str]) -> str:
    """Filtr ``ALL_OPTION`` albo jedna wartość (macierz etapów ``Lab``, sekcja odporności ``Analiza``).

    Lista wyboru tylko przy co najmniej dwóch wartościach; wybór spoza bieżącej listy (inna sesja) wraca do ``ALL_OPTION``.
    """
    if len(values) < 2:
        return ALL_OPTION
    options = [ALL_OPTION, *values]
    if st.session_state.get(key) not in options:
        st.session_state.pop(key, None)
    return st.selectbox(
        label, options, key=key, format_func=lambda option: option if option == ALL_OPTION else format_value(option)
    )


def attack_option_label(attack: str) -> str:
    """Nazwa ataku na liście wyboru; kroki kaskady rozdzielone jak w chipach (``jpeg + median``)."""
    return attack.replace(storage_mgr.CASCADE_SEPARATOR, CASCADE_DISPLAY_SEPARATOR)


def all_or_one_mask(column: pd.Series, selected: str) -> pd.Series:
    """Maska wierszy filtra ``all_or_one_choice``: wszystkie wiersze albo wiersze o wybranej wartości."""
    return column.notna() if selected == ALL_OPTION else column == selected


def format_payload(payload: Mapping[str, Any]) -> str:
    """Sekcja ``payload`` manifestu: tryb i ziarno, plik logo albo długość i (skrócony) tekst podpisu."""
    if payload.get("mode") == engine.PAYLOAD_RANDOM:
        return f"{engine.PAYLOAD_RANDOM}, seed={payload.get('seed')}"
    if payload.get("mode") == engine.PAYLOAD_SIGNATURE:
        text = str(payload.get("text") or "")
        shown = text if len(text) <= SIGNATURE_TEXT_PREVIEW_CHARS else f"{text[:SIGNATURE_TEXT_PREVIEW_CHARS]}…"
        return f"{engine.PAYLOAD_SIGNATURE}, L={payload.get('signature_bits')}, „{shown}”"
    return f"{engine.PAYLOAD_LOGO}, {payload.get('logo')}"


def format_metric(column: str, value: Any) -> str:
    """Wartość metryki z liczbą miejsc po przecinku z ``metrics.METRIC_DECIMALS`` (``report_mgr.format_metric``, jak w CLI i PDF)."""
    return report_mgr.format_metric(column, value)


def yes_no(value: Any) -> str:
    """Wartość logiczna jako ``tak``/``nie`` (kolumna ``passed`` odczytana przez ``storage_mgr.as_bool``, ``is_blind``)."""
    return YES if storage_mgr.as_bool(value) else NO


def extraction_kind(info: engine.PluginInfo) -> str:
    """Rodzaj ekstrakcji wtyczki: ``ślepa`` albo ``nieślepa`` (wymaga obrazu oryginalnego)."""
    return BLIND_EXTRACTION if info.is_blind else NON_BLIND_EXTRACTION


def supported_profile_names(info: engine.PluginInfo) -> tuple[str, ...]:
    """Krótkie nazwy obsługiwanych profili ładunku wtyczki (np. ``("A",)`` lub ``("A", "B")``)."""
    return tuple(str(profile).removeprefix(PROFILE_PREFIX) for profile in info.config["supported_profiles"])


def is_visible_watermark_plugin(info: engine.PluginInfo) -> bool:
    """Czy wtyczka należy do klasy znakowania widocznego (np. COCOA, poza zakresem kalibracji ~40 dB)."""
    if info.config.get("is_visible") is True or str(info.config.get("visibility", "")).lower() == "visible":
        return True
    title = str(info.config.get("source", {}).get("title", ""))
    return bool(VISIBLE_WATERMARK_PATTERN.search(info.description) or VISIBLE_WATERMARK_PATTERN.search(title))


def is_stateful_plugin(info: engine.PluginInfo) -> bool:
    """Czy wtyczka wymaga danych pomocniczych/kluczy z osadzania (niezgodna z bezstanową ekstrakcją)."""
    if info.config.get("stateless") is False or bool(info.config.get("requires_extraction_keys")):
        return True
    if any(hasattr(info.plugin_class, attr) for attr in STATEFUL_PLUGIN_ATTRS):
        return True
    return bool(STATEFUL_PLUGIN_PATTERN.search(info.description))


def profile_label(name: str) -> str:
    """Opis profilu ładunku z ``payload_mgr.PROFILES``."""
    profile = payload_mgr.PROFILES[name]
    return f"{name} – {profile.n_bits} bitów, logo {profile.side}x{profile.side} px"


def profile_help() -> str:
    """Dymek wyboru profilu: liczba bitów i wymiary logo każdego profilu z ``payload_mgr.PROFILES``."""
    profiles = "; ".join(profile_label(name) for name in payload_mgr.PROFILES)
    return f"Długość ładunku znaku: {profiles}. Algorytm musi deklarować profil w supported_profiles."


def profile_control(key: str) -> str:
    """Wybór profilu ładunku (domyślnie ``engine.DEFAULT_PROFILE``)."""
    _seed(key, engine.DEFAULT_PROFILE)
    return st.segmented_control(
        "Profil ładunku",
        list(payload_mgr.PROFILES),
        format_func=profile_label,
        required=True,
        help=profile_help(),
        key=key,
        width="stretch",
    )


def payload_mode_control(key: str, default_mode: str = engine.PAYLOAD_LOGO) -> str:
    """Wybór trybu ładunku ``logo`` / ``random`` / „Podpis tekstowy (SHA3)” z opisem w dymku."""
    _seed(key, default_mode)
    return st.segmented_control(
        "Tryb ładunku", PAYLOAD_MODES, format_func=PAYLOAD_MODE_LABELS.get, required=True, help=PAYLOAD_MODE_HELP, key=key
    )


def signature_text_control(key: str) -> str:
    """Pole treści podpisu (``max_chars`` z ``payload_mgr``); białe znaki na brzegach obcina funkcja zwrotna pola.

    Returns:
        Treść podpisu po obcięciu białych znaków (pusta, gdy pole jest puste).
    """
    _seed(key, "")
    st.text_input(
        SIGNATURE_TEXT_LABEL,
        key=key,
        max_chars=payload_mgr.SIGNATURE_TEXT_MAX_CHARS,
        placeholder=SIGNATURE_TEXT_PLACEHOLDER,
        help=SIGNATURE_TEXT_HELP,
        on_change=_strip_text_state,
        args=(key,),
    )
    return signature_text(key)


def signature_text(key: str) -> str:
    """Treść podpisu ze stanu kontrolki ``key`` po obcięciu białych znaków (``payload_mgr.clean_signature_text``)."""
    value = st.session_state.get(key, "")
    return payload_mgr.clean_signature_text(value) if isinstance(value, str) else ""


def signature_bits_control(key: str) -> int:
    """Wybór długości podpisu ``L`` z ``payload_mgr.SIGNATURE_LENGTHS`` (domyślnie ``DEFAULT_SIGNATURE_BITS``)."""
    _seed(key, payload_mgr.DEFAULT_SIGNATURE_BITS)
    return int(
        st.segmented_control(
            SIGNATURE_BITS_LABEL,
            payload_mgr.SIGNATURE_LENGTHS,
            required=True,
            help=SIGNATURE_BITS_HELP,
            key=key,
            width="stretch",
        )
    )


def signature_preview_values(text: str, signature_bits: int, profile_name: str) -> SignaturePreview | None:
    """Podgląd podpisu z ``core``: skrót SHA3-256 tekstu obcięty do ``L`` bitów, ``r = N / L``, ``τ_L`` i ``P_fa(τ_L)``.

    Returns:
        Podgląd albo ``None`` dla pustego tekstu (po obcięciu białych znaków).

    Raises:
        ValueError: Tekst ponad limit znaków albo ``L`` spoza ``payload_mgr.SIGNATURE_LENGTHS``.
    """
    if not payload_mgr.clean_signature_text(text):
        return None
    profile = payload_mgr.get_profile(profile_name)
    tau_bits = metrics.signature_threshold(signature_bits)
    return SignaturePreview(
        digest=payload_mgr.signature_hex(payload_mgr.signature_bits(text, signature_bits)),
        signature_bits=signature_bits,
        carrier_bits=profile.n_bits,
        copies=profile.n_bits // signature_bits,
        tau_bits=tau_bits,
        false_alarm=metrics.binomial_fpr(signature_bits, tau_bits / signature_bits),
    )


def signature_preview_badges(preview: SignaturePreview) -> list[Badge]:
    """Chipy podglądu podpisu: ``L``, ``r = N/L``, ``τ_L`` i ``P_fa`` z opisami w dymkach."""
    return [
        (f"L = {preview.signature_bits}", "gray", SIGNATURE_BITS_HELP),
        (f"r = {preview.carrier_bits}/{preview.signature_bits} = {preview.copies}", "gray", SIGNATURE_COPIES_HELP),
        (f"τ_L = {preview.tau_bits}", "gray", SIGNATURE_TAU_HELP),
        (f"P_fa = {preview.false_alarm:.1e}", "gray", SIGNATURE_FALSE_ALARM_HELP),
    ]


def signature_preview(preview: SignaturePreview | None, identifier: str) -> None:
    """Kafelek podpisu wzorcowego o stałej wysokości (zamiast podglądu logo): skrót w ``st.code`` i chipy podglądu.

    Stała wysokość (``SIGNATURE_PREVIEW_HEIGHT_REM`` w pikselach czcionki z okna „Styl”) nie zależy od tekstu ani ``L``,
    więc wpisywanie tekstu i zmiana długości podpisu nie zmieniają wysokości kafelka ładunku i jego sąsiadów.
    """
    with tile(TILE_REFERENCE, identifier, height=round(SIGNATURE_PREVIEW_HEIGHT_REM * font_scale().root_px)):
        st.caption(ROLE_REFERENCE_SIGNATURE, help="SHA3-256 tekstu po obcięciu białych znaków i NFC, pierwsze L bitów.")
        if preview is None:
            st.caption("Wpisz treść podpisu, aby zobaczyć skrót SHA3-256 obcięty do L bitów.")
            return
        st.code(preview.digest, language=None, wrap_lines=True)
        badge_row(signature_preview_badges(preview))


def payload_missing(payload: PayloadSettings, step: str) -> list[str]:
    """Brakujący wybór kroku ładunku (W17): treść podpisu w trybie ``signature``; ``step`` – nazwa kroku w komunikacie."""
    if payload.is_signature and not payload.text:
        return [f"{SIGNATURE_TEXT_MISSING} ({step})"]
    return []


def payload_warnings(payload: PayloadSettings) -> list[str]:
    """Nieblokujące ostrzeżenie trybu ``signature``: profil mieści mniej niż ``SIGNATURE_MIN_COPIES`` kopii podpisu."""
    if not payload.is_signature:
        return []
    copies = payload_mgr.get_profile(payload.profile).n_bits // payload.signature_bits
    if copies >= SIGNATURE_MIN_COPIES:
        return []
    return [
        f"Profil {payload.profile} mieści r = {copies} kopii podpisu L = {payload.signature_bits}: przy r < "
        f"{SIGNATURE_MIN_COPIES} głosowanie większościowe nie koryguje błędów kanału (wybierz krótszy podpis)."
    ]


def signature_panel(readout: report_mgr.SignatureReadout | None, compact: bool = False) -> None:
    """Panel podpisu zamiast znaku odzyskanego: skróty oczekiwany i odczytany (różne cyfry na czerwono) i chipy werdyktu.

    ``compact`` – wąska kolumna (siatka 5 kolumn ``Lab``): krótkie etykiety werdyktów, pełne nazwy w dymkach.
    """
    if readout is None:
        st.caption(SIGNATURE_MISSING_READOUT)
        return
    st.caption(SIGNATURE_EXPECTED_CAPTION)
    st.markdown(digest_markdown(readout.expected_digest))
    st.caption(SIGNATURE_DECODED_CAPTION)
    st.markdown(digest_markdown(readout.decoded_digest, readout.differing_digits))
    badge_row(signature_badges(readout, compact))


def digest_markdown(digest: str, differing: Sequence[bool] = ()) -> str:
    """Skrót szesnastkowy w grupach po ``SIGNATURE_DIGEST_GROUP`` cyfr; cyfry różne od oczekiwanych jako ``:red[…]``."""
    groups: list[str] = []
    for start in range(0, len(digest), SIGNATURE_DIGEST_GROUP):
        end = start + SIGNATURE_DIGEST_GROUP
        runs = _digit_runs(digest[start:end], differing[start:end])
        groups.append("".join(f":red[**{run}**]" if marked else run for marked, run in runs))
    return " ".join(groups)


def _digit_runs(digits: str, differing: Sequence[bool]) -> list[tuple[bool, str]]:
    """Kolejne odcinki cyfr o tym samym oznaczeniu różnicy (brak oznaczenia – cyfra zgodna)."""
    runs: list[tuple[bool, str]] = []
    for index, digit in enumerate(digits):
        marked = bool(differing[index]) if index < len(differing) else False
        if runs and runs[-1][0] == marked:
            runs[-1] = (marked, runs[-1][1] + digit)
        else:
            runs.append((marked, digit))
    return runs


def signature_badges(readout: report_mgr.SignatureReadout, compact: bool = False) -> list[Badge]:
    """Chipy panelu podpisu: ``HD/L``, ``τ_L``, werdykty, BER kanału przed głosowaniem i liczba remisów.

    ``compact`` – etykiety werdyktów bez rzeczownika („potwierdzony: tak”, „dokładny: tak”), które mieszczą się
    w wąskiej kolumnie bez ucięcia wartości.
    """
    verified, exact = SIGNATURE_VERDICT_LABELS[compact]
    return [
        (f"HD/L {readout.hamming}/{readout.signature_bits}", "gray", SIGNATURE_HAMMING_HELP),
        (f"τ_L {readout.tau_bits}", "gray", SIGNATURE_TAU_HELP),
        (f"{verified}: {yes_no(readout.verified)}", "green" if readout.verified else "red", SIGNATURE_VERIFIED_HELP),
        (f"{exact}: {yes_no(readout.exact)}", "green" if readout.exact else "red", SIGNATURE_EXACT_HELP),
        (f"BER kanału {format_metric('ber', readout.raw_ber)}", "gray", SIGNATURE_RAW_BER_HELP),
        (f"remisy {readout.ties}", "gray", SIGNATURE_TIES_HELP),
    ]


def signature_readout_from_check(check: engine.SignatureCheck, raw_ber: float | None) -> report_mgr.SignatureReadout:
    """Panel podpisu pliku własnego z wyniku ``engine.extract_file(…, text=…)`` (BER kanału z ``FileExtraction.ber``)."""
    return report_mgr.SignatureReadout(
        expected_digest=check.expected_digest,
        decoded_digest=check.decoded_digest,
        signature_bits=check.signature_bits,
        copies=check.copies,
        ties=check.ties,
        hamming=check.hamming,
        tau_bits=check.tau_bits,
        verified=check.verified,
        exact=check.exact,
        raw_ber=float("nan") if raw_ber is None else float(raw_ber),
    )


def session_signature_readout(
    manifest: Mapping[str, Any], row: Mapping[str, Any], capacities: Mapping[tuple[str, ...], int]
) -> report_mgr.SignatureReadout | None:
    """Panel podpisu wiersza ``results.csv`` sesji ``signature`` z nośnika ``3_extracted/`` (``report_mgr.signature_readout``).

    ``capacities`` – pojemność ``capacity_bits`` wierszy ``signature_results.csv`` (``signature_capacities``); brak
    wiersza – długość profilu. Odczyt buforowany po czasie modyfikacji pliku nośnika.
    """
    extracted = extracted_file(row)
    if not extracted.is_file():
        return None
    capacity = capacities.get(signature_row_key(row))
    return _session_signature_readout(
        str(extracted), extracted.stat().st_mtime_ns, storage_mgr.canonical_json(dict(manifest["payload"])), str(manifest["profile"]), capacity
    )


def signature_row_key(row: Mapping[str, Any]) -> tuple[str, ...]:
    """Klucz łączący wiersz ``results.csv`` z wierszem ``signature_results.csv`` (``engine.SIGNATURE_ROW_KEYS``)."""
    return tuple(str(row[column]) for column in engine.SIGNATURE_ROW_KEYS)


def signature_capacities(session: Path) -> dict[tuple[str, ...], int]:
    """Pojemność ``capacity_bits`` wierszy podpisanych ``signature_results.csv`` sesji według ``signature_row_key``."""
    path = storage_mgr.signature_results_path(session)
    if not path.is_file():
        return {}
    return _signature_capacities(str(session), path.stat().st_mtime_ns)


def session_signature_results(session: Path) -> pd.DataFrame:
    """Wiersze ``signature_results.csv`` sesji buforowane po czasie modyfikacji; brak pliku – pusta ramka."""
    path = storage_mgr.signature_results_path(session)
    if not path.is_file():
        return storage_mgr.read_signature_results(session)
    return _session_signature_results(str(session), path.stat().st_mtime_ns)


def payload_seed_control(label: str, key: str) -> int:
    """Ziarno trybu ``random`` (pole liczbowe ≥ 0) z opisem w dymku."""
    _seed(key, payload_mgr.DEFAULT_RANDOM_SEED)
    return int(st.number_input(label, min_value=0, step=1, help=PAYLOAD_SEED_HELP, key=key))


def persist_configuration(page: str) -> None:
    """Utrwala konfigurację wspólną przed przebiegiem strony (wywołanie w ``gui/app.py``).

    Streamlit usuwa stan kontrolki, której nie narysowano w przebiegu; ponowne przypisanie
    zarejestrowanych kluczy zamienia go w stan zwykły, który przetrwa przejście między
    zakładkami. Zmiana zakładki zamyka edytor kroku ataku, bo lista ataków jest wspólna.
    """
    for key in st.session_state.get(CONFIG_REGISTRY_KEY, set()):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
    if st.session_state.get(CONFIG_PAGE_KEY) != page:
        _close_step_editor()
        st.session_state[CONFIG_PAGE_KEY] = page


def image_source_step(view: str, kinds: Sequence[str]) -> Path | None:
    """Krok obrazu nośnego konfiguracji wspólnej: obraz (``config-image``) lub folder (``config-folder``).

    Przy dwóch rodzajach (Osadzanie) wybór rodzaju to ``config-source-kind``; Lab używa obrazu
    w analizie pojedynczej, a folderu w planach badania statystycznego. Przyciski wczytania z dysku mają klucze
    widoku ``view``; wczytany plik lub folder staje się wybraną pozycją wspólnej listy.

    Returns:
        Wybrany obraz albo folder; ``None``, gdy nie ma folderu z obrazami.
    """
    kind = kinds[0]
    if len(kinds) > 1:
        _seed(CONFIG_SOURCE_KIND_KEY, kinds[0])
        kind = st.segmented_control(
            "Źródło obrazów", kinds, required=True, help=SOURCE_KIND_HELP, key=CONFIG_SOURCE_KIND_KEY
        )
    if kind == SOURCE_KIND_FOLDER:
        imported_folder = folder_import_control(f"{view}-folder-import")
        if imported_folder is not None:
            st.session_state[CONFIG_FOLDER_KEY] = display_path(imported_folder)
        return dataset_folder_control(CONFIG_FOLDER_KEY)
    imported = image_import_control(f"{view}-import")
    if imported:
        st.session_state[CONFIG_IMAGE_KEY] = display_path(imported[0])
    return choice_control("Obraz", cover_source_choices(include_folders=False), CONFIG_IMAGE_KEY)


def payload_step(view: str) -> PayloadSettings:
    """Krok ładunku konfiguracji wspólnej: profil, tryb, logo z wczytaniem i podglądem, ziarno ``random`` albo podpis.

    Podgląd pokazuje ładunek wybranego profilu (logo po binaryzacji w rozmiarze profilu); w trybie ``signature``
    – kafelek podpisu wzorcowego o stałej wysokości (skrót, ``L``, ``r``, ``τ_L``, ``P_fa``) bez obrazu.
    """
    profile = profile_control(CONFIG_PROFILE_KEY)
    mode = payload_mode_control(CONFIG_PAYLOAD_KEY)
    if mode == engine.PAYLOAD_RANDOM:
        seed = payload_seed_control("Ziarno trybu random (seed)", CONFIG_SEED_KEY)
        st.caption("Bity losowe zależą od ziarna i nazwy obrazu nośnego.")
        return PayloadSettings(profile, mode, seed)
    if mode == engine.PAYLOAD_SIGNATURE:
        return _signature_step(view, profile)
    imported = image_import_control(f"{view}-logo-import", logo=True, label="Wczytaj logo…")
    if imported:
        st.session_state[CONFIG_LOGO_KEY] = display_path(imported[0])
    logo = choice_control("Plik logo", logo_choices(), CONFIG_LOGO_KEY)
    side = payload_mgr.PROFILES[profile].side
    with input_errors():
        logo_preview(payload_logo(logo, profile))
        st.caption(ROLE_REFERENCE_MARK, help=display_path(logo))
        details(
            [
                f"{ROLE_REFERENCE_MARK} → `{display_path(logo)}`",
                f"Ładunek profilu {profile}: logo `{side}x{side}` px po binaryzacji Otsu",
            ]
        )
    return PayloadSettings(profile, mode, _stored(CONFIG_SEED_KEY, payload_mgr.DEFAULT_RANDOM_SEED))


def _signature_step(view: str, profile: str) -> PayloadSettings:
    """Tryb ``signature`` kroku ładunku: treść podpisu, długość ``L`` i kafelek podpisu wzorcowego."""
    text = signature_text_control(CONFIG_SIGNATURE_TEXT_KEY)
    length = signature_bits_control(CONFIG_SIGNATURE_BITS_KEY)
    preview: SignaturePreview | None = None
    with input_errors():
        preview = signature_preview_values(text, length, profile)
    signature_preview(preview, f"{view}-signature-preview")
    details(
        [
            f"{ROLE_REFERENCE_SIGNATURE} → SHA3-256 tekstu (obcięte białe znaki, NFC), pierwsze `{length}` bitów",
            f"Nośnik profilu {profile}: podpis powtórzony `r = N / L` razy, kopia `k` na pozycjach `k·L … k·L + L − 1`",
            "Odczyt: głosowanie większościowe kopii, weryfikacja `HD ≤ τ_L`, odczyt dokładny `HD = 0`",
        ]
    )
    return PayloadSettings(profile, engine.PAYLOAD_SIGNATURE, _stored(CONFIG_SEED_KEY, payload_mgr.DEFAULT_RANDOM_SEED), text, length)


def logo_choices() -> dict[str, Path]:
    """Pliki logo do wyboru: ``src/logo.png`` i ``workspace/payloads/`` (etykieta – ścieżka względna)."""
    return {display_path(path): path for path in logo_files()}


def default_attacks() -> list[AttackCascade]:
    """8 ataków klasycznych z parametrami domyślnymi – lista startowa konfiguracji wspólnej (bez importu ``torch``).

    Ataki DL (``attack_mgr.dl_attack_names()``) są dostępne w edytorze kroku przez „Dodaj atak”.
    """
    return [[(name, attack_mgr.resolve_params(name))] for name in attack_mgr.classical_attack_names()]


def attack_count_label() -> str:
    """Liczba ataków z podziałem rodzin, np. „8 klasycznych + 1 DL”."""
    return f"{len(attack_mgr.classical_attack_names())} klasycznych + {len(attack_mgr.dl_attack_names())} DL"


def plugin_steps(plugins: Mapping[str, engine.PluginInfo], *, allow_ranges: bool = True) -> list[QueueEntry]:
    """Lista algorytmów konfiguracji wspólnej (``plugin_queue_editor``); zakres parametru w kafelku przy ``allow_ranges``."""
    entries = plugin_queue_editor(plugins, CONFIG_PREFIX)
    if entries:
        if allow_ranges:
            st.caption(
                "Zakres parametru ustawisz niezależnie w kafelku każdego algorytmu; ten sam algorytm możesz dodać "
                "ponownie, aby zbadać drugi parametr."
            )
        else:
            st.caption(
                "W tym planie algorytmy działają ze stałymi parametrami; ten sam algorytm możesz dodać "
                "ponownie z innymi parametrami."
            )
    return entries


def attack_steps(
    preview: PreviewSource | None,
    grid: DeltaGenerator,
    *,
    allow_ranges: bool = True,
    columns: int = ATTACK_GRID_COLUMNS,
) -> AttackChoice:
    """Lista ataków konfiguracji wspólnej (domyślnie 8 ataków klasycznych) i siatka ``columns`` kolumn kafelków w ``grid``.

    Kafelki listy trafiają do ``grid`` – siatki obok albo pod sekcją wyboru widoku; każdy kafelek ataku
    jednoetapowego ma własny, niezależny przełącznik „Zakres parametru” (gdy ``allow_ranges=True``).
    """
    entries = attack_list_control(CONFIG_PREFIX, preview, default=default_attacks())
    return cascade_grid(
        CONFIG_PREFIX, entries, grid, editable=preview is not None, allow_ranges=allow_ranges, columns=columns
    )


def range_missing(attack_choice: AttackChoice | None) -> list[str]:
    """Brakujące lub błędne zakresy parametrów ataków blokujące uruchomienie akcji."""
    if attack_choice is None:
        return []
    return [
        f"poprawnego zakresu {item.target.label} ({item.validation.error})"
        for item in attack_choice.ranges
        if not item.validation.valid
    ]


def plugin_range_missing(plugin_choice: PluginChoice | None) -> list[str]:
    """Błędne zakresy parametrów wtyczek blokujące uruchomienie akcji."""
    if plugin_choice is None:
        return []
    return [
        f"poprawnego zakresu {item.target.label} ({item.validation.error})"
        for item in plugin_choice.ranges
        if not item.validation.valid
    ]


def adaptive_float_spec(low: float, high: float, default: float | None = None) -> FloatControlSpec:
    """Adaptacyjny krok, precyzja i typ kontrolki liczby ``float``.

    Krok bazowy ``10^(floor(log10(max − min)) − 2)`` daje 100–1000 podziałek; gdy ``default``
    nie jest wielokrotnością kroku bazowego (od ``low``), dobiera ``10^(−d)`` dla precyzji ``default``
    do limitu ``SLIDER_FLOAT_STEPS_MAX`` podziałek, a powyżej przełącza na ``st.number_input``.
    """
    span = float(high) - float(low)
    if span <= 0.0:
        return FloatControlSpec(1.0, 0, False)
    base_exp = math.floor(math.log10(span)) - FLOAT_BASE_DIVISOR_EXP
    base_step = Decimal(10) ** base_exp
    base_decimals = max(0, -base_exp)
    if default is not None:
        dec_low = Decimal(str(low))
        dec_high = Decimal(str(high))
        dec_default = Decimal(str(default))
        if (dec_default - dec_low) % base_step != 0:
            fine_decimals = max(_decimal_places(dec_default), _decimal_places(dec_low))
            fine_step = Decimal(10) ** (-fine_decimals)
            if (dec_high - dec_low) / fine_step <= SLIDER_FLOAT_STEPS_MAX:
                return FloatControlSpec(float(fine_step), fine_decimals, True)
            return FloatControlSpec(float(base_step), max(base_decimals, fine_decimals), False)
    return FloatControlSpec(float(base_step), base_decimals, True)


def validate_range(
    text: str,
    *,
    is_int: bool,
    low: float,
    high: float,
    odd_only: bool = False,
    min_values: int = RANGE_MIN_VALID_VALUES,
) -> RangeValidation:
    """Walidacja na żywo zakresu ``start..stop..step`` z wyliczeniem wartości przez ``engine.range_values``."""
    parts = text.split(engine.RANGE_SEPARATOR)
    if len(parts) != len(RANGE_BOUNDS):
        return RangeValidation(text, (), "Zakres musi mieć postać start..stop..step.")
    try:
        start_d, stop_d, step_d = (Decimal(part.strip()) for part in parts)
    except InvalidOperation:
        return RangeValidation(text, (), "Wartości start, stop i step muszą być liczbami.")
    if step_d <= 0:
        return RangeValidation(text, (), "Krok (step) musi być większy od 0.")
    if start_d >= stop_d:
        return RangeValidation(text, (), "Wartość start musi być mniejsza od stop.")
    if odd_only:
        if start_d != start_d.to_integral_value() or stop_d != stop_d.to_integral_value() or step_d != step_d.to_integral_value():
            return RangeValidation(text, (), "Parametr wymaga liczb całkowitych.")
        if int(step_d) % KERNEL_STEP != 0:
            return RangeValidation(text, (), "Parametr wymaga parzystego kroku (step), aby wartości były nieparzyste.")
        if int(start_d) % 2 == 0:
            return RangeValidation(text, (), "Wartość start musi być nieparzysta (np. 1, 3, 5).")
    try:
        values = engine.range_values(text, int if is_int else float)
    except ValueError as error:
        return RangeValidation(text, (), str(error))
    if any(float(value) < float(low) - 1e-12 or float(value) > float(high) + 1e-12 for value in values):
        return RangeValidation(text, (), f"Wartości wykraczają poza dziedzinę {format_value(low)} … {format_value(high)}.")
    if odd_only and any(int(value) % 2 == 0 for value in values):
        return RangeValidation(text, (), "Parametr wymaga wyłącznie nieparzystych wartości.")
    if len(values) < min_values:
        word = "wartość" if len(values) == 1 else "wartości"
        return RangeValidation(
            text,
            tuple(values),
            f"Zakres daje tylko {len(values)} {word} (wymagane co najmniej {min_values}) – zmniejsz step lub rozszerz przedział.",
        )
    return RangeValidation(text, tuple(values), None)


def validate_plugin_range(
    info: engine.PluginInfo, param: str, text: str, *, min_values: int = RANGE_MIN_VALID_VALUES
) -> RangeValidation:
    """Walidacja zakresu parametru wtyczki na podstawie schematu ``PLUGIN_CONFIG["params"]``."""
    spec = info.config["params"][param]
    return validate_range(text, is_int=spec["type"] == "int", low=spec["min"], high=spec["max"], min_values=min_values)


def format_range_values(values: Sequence[int | float]) -> str:
    """Skrócony podgląd wartości zakresu: wszystkie dla ≤ 8, inaczej trzy pierwsze, ``…`` i ostatnia."""
    if len(values) <= RANGE_PREVIEW_MAX:
        return ", ".join(format_value(value) for value in values)
    head = ", ".join(format_value(value) for value in values[:3])
    return f"{head}, …, {format_value(values[-1])}"


def range_value_count(value: Any) -> int:
    """Liczba wartości zakresu ``start..stop..step`` z ``engine.range_values``.

    Liczba wartości nie zależy od typu parametru, więc zakres rozwija się jako ``float``.

    Returns:
        Liczba wartości; 0 dla wartości niebędącej zakresem albo zakresu odrzucanego przez ``core``.
    """
    if not engine.is_range(value):
        return 0
    try:
        return len(engine.range_values(value, float))
    except ValueError:
        return 0


def plan_control(plans: Sequence[str], descriptions: Mapping[str, str], help_text: str) -> str:
    """Wybór „Plan analizy” w Lab z opisem wybranego planu pod kontrolką.

    Klucz ``config-plan`` należy do konfiguracji wspólnej: wybór przetrwa zmianę zakładki,
    a „Wyczyść bieżącą sesję” przywraca pierwszy plan z ``plans``.
    """
    _seed(CONFIG_PLAN_KEY, plans[0])
    plan = st.segmented_control(
        "Plan analizy",
        plans,
        required=True,
        key=CONFIG_PLAN_KEY,
        help=help_text,
        width="stretch",
        wrap=True,
    )
    st.caption(descriptions[plan])
    return plan


def shared_configuration(
    plugins: Mapping[str, engine.PluginInfo],
    *,
    allow_plugin_ranges: bool = True,
    allow_attack_ranges: bool = True,
) -> SharedConfiguration:
    """Konfiguracja wspólna zbudowana wyłącznie ze ``st.session_state``.

    Widoki przekazują ją silnikowi, więc akcja ma te same wartości co kontrolki. Wartości
    jeszcze nieustawione przyjmują wartości domyślne kontrolek. Flagi ``allow_plugin_ranges``
    i ``allow_attack_ranges`` pozwalają ściśle wyizolować zakresy aktywnego planu w Lab
    (wyłączone zakresy z innych planów nie trafiają do konfiguracji ani do CLI).
    """
    images = cover_source_choices(include_folders=False)
    folders = {display_path(folder): folder for folder in dataset_folders()}
    payload = PayloadSettings(
        _stored(CONFIG_PROFILE_KEY, engine.DEFAULT_PROFILE),
        _stored(CONFIG_PAYLOAD_KEY, engine.PAYLOAD_LOGO),
        int(_stored(CONFIG_SEED_KEY, payload_mgr.DEFAULT_RANDOM_SEED)),
        signature_text(CONFIG_SIGNATURE_TEXT_KEY),
        int(_stored(CONFIG_SIGNATURE_BITS_KEY, payload_mgr.DEFAULT_SIGNATURE_BITS)),
    )
    logos = logo_choices()
    return SharedConfiguration(
        source_kind=_stored(CONFIG_SOURCE_KIND_KEY, SOURCE_KIND_IMAGE),
        image=images.get(_stored(CONFIG_IMAGE_KEY, ""), DEFAULT_COVER),
        folder=folders.get(_stored(CONFIG_FOLDER_KEY, ""), next(iter(folders.values()), None)),
        payload=payload,
        logo=logos.get(_stored(CONFIG_LOGO_KEY, ""), engine.DEFAULT_LOGO),
        plugins=_state_plugin_requests(plugins, include_ranges=allow_plugin_ranges),
        attacks=_state_attacks(include_ranges=allow_attack_ranges),
    )


def preset_payload_section(mode: str, *, seed: int, logo: str, text: str, signature_bits: int) -> dict[str, Any]:
    """Sekcja ``payload`` presetu: plik logo, ziarno ``random`` albo tekst i długość podpisu (jak CLI ``preset save``)."""
    if mode == engine.PAYLOAD_LOGO:
        return {"mode": engine.PAYLOAD_LOGO, "seed": None, "logo": logo}
    if mode == engine.PAYLOAD_SIGNATURE:
        return {"mode": engine.PAYLOAD_SIGNATURE, "seed": None, "logo": None, "text": text, "signature_bits": int(signature_bits)}
    return {"mode": engine.PAYLOAD_RANDOM, "seed": int(seed), "logo": None}


def build_preset_payload(
    name: str,
    description: str,
    plan_key: str,
    source: Path,
    config: SharedConfiguration,
    with_attacks: bool,
) -> dict[str, Any]:
    """Serializuje bieżącą konfigurację wspólną do słownika zgodnego ze schematem ``storage_mgr.save_preset``."""
    payload_section = preset_payload_section(
        config.payload.mode,
        seed=config.payload.seed,
        logo=display_path(config.logo),
        text=config.payload.text,
        signature_bits=config.payload.signature_bits,
    )
    attacks = (
        [[{"name": step_name, "params": dict(step_params)} for step_name, step_params in cascade] for cascade in config.attacks]
        if with_attacks
        else []
    )
    return {
        "name": name,
        "description": description.strip(),
        "plan": plan_key,
        "source": display_path(source),
        "profile": config.payload.profile,
        "payload": payload_section,
        "plugins": [{"plugin": key, "params": dict(params)} for key, params in config.plugins],
        "attacks": attacks,
        "with_attacks": bool(with_attacks),
    }


def shared_lab_preset_context(
    plugins: Mapping[str, engine.PluginInfo],
) -> tuple[str, Path | None, SharedConfiguration, bool]:
    """Odczytuje aktywny plan Lab, nośnik, konfigurację (z izolacją zakresów planu) i ``with_attacks`` ze stanu.

    Używane w zakładce Sesja przy zapisie bieżącej konfiguracji Lab jako presetu, bez importowania ``lab.py``.
    """
    stored_plan = str(_stored(CONFIG_PLAN_KEY, PLAN_SINGLE))
    plan_label = stored_plan if stored_plan in LABEL_TO_PRESET_PLAN else PLAN_SINGLE
    plan_key = LABEL_TO_PRESET_PLAN[plan_label]
    uses_folder = plan_key != "single"
    allow_plugin_ranges = plan_key == "plugin_sweep"
    allow_attack_ranges = plan_key == "attack_sweep"
    with_attacks = True if plan_key != "fpr" else bool(_stored(CONFIG_FPR_BENCHMARK_KEY, False))
    config = shared_configuration(
        plugins,
        allow_plugin_ranges=allow_plugin_ranges,
        allow_attack_ranges=allow_attack_ranges,
    )
    source = config.folder if uses_folder else config.image
    return plan_key, source, config, with_attacks


def build_preset_from_manifest(name: str, description: str, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Buduje słownik presetu z ``manifest.json`` bieżącej sesji (np. po przywróceniu zapisanej sesji)."""
    mode = str(manifest.get("mode", engine.MODE_SINGLE))
    images = [str(item) for item in manifest.get("images", [])]
    if not images:
        raise ValueError("Bieżąca sesja nie ma zapisanych obrazów w manifeście.")
    if mode == engine.MODE_SINGLE:
        plan_key = "single"
        source = display_path(project_path(images[0]))
    else:
        plan_key = "fpr" if mode == engine.MODE_FPR else "compare"
        source = display_path(project_path(images[0]).parent)
    attacks = [
        [{"name": str(step["name"]), "params": dict(step.get("params", {}))} for step in cascade]
        for cascade in manifest.get("attacks", [])
        if cascade
    ]
    with_attacks = True if plan_key != "fpr" else bool(attacks)
    raw_payload = manifest.get("payload", {})
    payload_section = preset_payload_section(
        str(raw_payload.get("mode", engine.PAYLOAD_RANDOM)),
        seed=int(raw_payload.get("seed") if raw_payload.get("seed") is not None else payload_mgr.DEFAULT_RANDOM_SEED),
        logo=display_path(project_path(raw_payload["logo"])) if raw_payload.get("logo") else display_path(engine.DEFAULT_LOGO),
        text=str(raw_payload.get("text") or ""),
        signature_bits=int(raw_payload.get("signature_bits") or payload_mgr.DEFAULT_SIGNATURE_BITS),
    )
    return {
        "name": name,
        "description": description.strip(),
        "plan": plan_key,
        "source": source,
        "profile": str(manifest.get("profile", engine.DEFAULT_PROFILE)),
        "payload": payload_section,
        "plugins": [{"plugin": manifest_plugin_key(item), "params": dict(item.get("params", {}))} for item in manifest.get("plugins", [])],
        "attacks": attacks if with_attacks else [],
        "with_attacks": with_attacks,
    }


def apply_preset_to_state(
    preset: Mapping[str, Any],
    plugins: Mapping[str, engine.PluginInfo],
    *,
    plan_label: str,
    uses_folder: bool,
    allow_plugin_ranges: bool,
    allow_attack_ranges: bool,
) -> list[str]:
    """Wpisuje konfigurację presetu do ``st.session_state`` (wywoływana przed utworzeniem kontrolek).

    Czyści stare klucze parametrów i zakresów, waliduje istnienie nośnika, logo, wtyczek i ataków
    oraz egzekwuje izolację zakresów aktywnego planu. Zwraca listę ostrzeżeń dla brakujących zasobów.
    """
    warnings: list[str] = []
    _close_step_editor()
    _set_config_key(CONFIG_PLAN_KEY, plan_label)
    _set_config_key(CONFIG_SOURCE_KIND_KEY, SOURCE_KIND_FOLDER if uses_folder else SOURCE_KIND_IMAGE)
    warnings.extend(_apply_preset_source(str(preset["source"]), uses_folder))
    warnings.extend(_apply_preset_payload(str(preset["profile"]), preset["payload"]))
    warnings.extend(_apply_preset_plugins(preset.get("plugins", []), plugins, allow_plugin_ranges=allow_plugin_ranges))
    warnings.extend(
        _apply_preset_attacks(
            preset.get("attacks", []),
            with_attacks=bool(preset.get("with_attacks", True)),
            allow_attack_ranges=allow_attack_ranges,
        )
    )
    return warnings


def _set_config_key(key: str, value: Any) -> None:
    st.session_state[key] = value
    if key.startswith(f"{CONFIG_PREFIX}-"):
        st.session_state.setdefault(CONFIG_REGISTRY_KEY, set()).add(key)


def _purge_config_prefixes(prefixes: tuple[str, ...]) -> None:
    registry: set[str] = st.session_state.get(CONFIG_REGISTRY_KEY, set())
    for key in [item for item in list(st.session_state) if item.startswith(prefixes)]:
        registry.discard(key)
        st.session_state.pop(key, None)
    for key in [item for item in list(registry) if item.startswith(prefixes)]:
        registry.discard(key)


def _apply_preset_source(stored_source: str, uses_folder: bool) -> list[str]:
    source_path = project_path(stored_source)
    label = display_path(source_path)
    if uses_folder:
        folders = {display_path(folder): folder for folder in dataset_folders()}
        if label in folders:
            _set_config_key(CONFIG_FOLDER_KEY, label)
            return []
        return [f"Folder źródłowy presetu `{stored_source}` nie istnieje lub nie zawiera obrazów – pozostawiono domyślny folder."]
    images = cover_source_choices(include_folders=False)
    if label in images:
        _set_config_key(CONFIG_IMAGE_KEY, label)
        return []
    return [f"Obraz źródłowy presetu `{stored_source}` nie istnieje na liście obrazów – pozostawiono domyślny obraz."]


def _apply_preset_payload(profile: str, payload: Mapping[str, Any]) -> list[str]:
    warnings: list[str] = []
    if profile in payload_mgr.PROFILES:
        _set_config_key(CONFIG_PROFILE_KEY, profile)
    else:
        warnings.append(f"Nieznany profil presetu `{profile}` – pozostawiono domyślny profil.")
    mode = str(payload.get("mode", engine.PAYLOAD_LOGO))
    if mode in PAYLOAD_MODES:
        _set_config_key(CONFIG_PAYLOAD_KEY, mode)
    seed = payload.get("seed")
    _set_config_key(CONFIG_SEED_KEY, int(seed) if seed is not None else payload_mgr.DEFAULT_RANDOM_SEED)
    if mode == engine.PAYLOAD_SIGNATURE:
        _set_config_key(CONFIG_SIGNATURE_TEXT_KEY, payload_mgr.clean_signature_text(str(payload.get("text") or "")))
        _set_config_key(CONFIG_SIGNATURE_BITS_KEY, int(payload.get("signature_bits") or payload_mgr.DEFAULT_SIGNATURE_BITS))
    if mode == engine.PAYLOAD_LOGO:
        stored_logo = payload.get("logo")
        logos = logo_choices()
        if stored_logo:
            logo_label = display_path(project_path(str(stored_logo)))
            if logo_label in logos:
                _set_config_key(CONFIG_LOGO_KEY, logo_label)
            else:
                _set_config_key(CONFIG_LOGO_KEY, display_path(engine.DEFAULT_LOGO))
                warnings.append(f"Plik logo presetu `{stored_logo}` nie istnieje – użyto domyślnego logo.")
        else:
            _set_config_key(CONFIG_LOGO_KEY, display_path(engine.DEFAULT_LOGO))
    return warnings


def _apply_preset_plugins(
    raw_plugins: Sequence[Mapping[str, Any]],
    plugins: Mapping[str, engine.PluginInfo],
    *,
    allow_plugin_ranges: bool,
) -> list[str]:
    warnings: list[str] = []
    old_entries = queue_entries(CONFIG_PREFIX)
    old_prefixes = (
        f"{CONFIG_PLUGIN_RANGE_KEY}{KEY_SEPARATOR}",
        *(f"{_entry_key_prefix(CONFIG_PREFIX, entry.entry_id)}{KEY_SEPARATOR}" for entry in old_entries),
    )
    _purge_config_prefixes(old_prefixes)
    new_entries: list[QueueEntry] = []
    for item in raw_plugins:
        key = str(item["plugin"])
        info = plugins.get(key)
        if info is None:
            warnings.append(f"Pominięto wtyczkę `{key}` z presetu: nie jest zainstalowana w rejestrze.")
            continue
        entry_id = len(new_entries) + 1
        new_entries.append(QueueEntry(entry_id, key))
        schema = info.config["params"]
        range_params = set(plugin_range_params(info))
        entry_prefix = _entry_key_prefix(CONFIG_PREFIX, entry_id)
        for param, value in item.get("params", {}).items():
            if param not in schema:
                warnings.append(f"Pominięto nieznany parametr `{param}` wtyczki `{info.display_name}`.")
                continue
            spec = schema[param]
            if engine.is_range(value):
                if not allow_plugin_ranges:
                    warnings.append(f"Zakres parametru `{info.display_name}.{param}` został zignorowany w tym planie.")
                    continue
                if param not in range_params:
                    warnings.append(f"Parametr `{info.display_name}.{param}` nie obsługuje zakresu – użyto wartości domyślnej.")
                    continue
                is_int = spec["type"] == "int"
                parsed = _parse_range_bounds(str(value), is_int=is_int)
                if parsed is None:
                    warnings.append(f"Niepoprawny zapis zakresu `{info.display_name}.{param}={value}` – użyto wartości domyślnej.")
                    continue
                _set_range_bounds(
                    _range_key(CONFIG_PLUGIN_RANGE_KEY, entry_id, info.key, param),
                    parsed,
                    low=spec["min"],
                    high=spec["max"],
                    is_int=is_int,
                    step_unit=1.0 if is_int else adaptive_float_spec(float(spec["min"]), float(spec["max"]), float(spec["default"])).step,
                )
                _set_config_key(_entry_range_enabled_key(entry_id), True)
                _set_config_key(_entry_range_target_key(entry_id), param)
                continue
            if param in info.tunable_params:
                _set_config_key(_param_key(entry_prefix, param), _coerce_widget_param(spec, value))
    st.session_state[_queue_key(CONFIG_PREFIX)] = new_entries
    st.session_state[_queue_next_id_key(CONFIG_PREFIX)] = len(new_entries) + 1
    return warnings


def _apply_preset_attacks(
    raw_attacks: Sequence[Sequence[Mapping[str, Any]]],
    *,
    with_attacks: bool,
    allow_attack_ranges: bool,
) -> list[str]:
    warnings: list[str] = []
    _purge_config_prefixes((f"{CONFIG_ATTACK_RANGE_KEY}{KEY_SEPARATOR}",))
    if not with_attacks and not raw_attacks:
        return warnings
    available = set(attack_mgr.attack_names())
    new_entries: list[AttackEntry] = []
    for cascade in raw_attacks:
        steps: AttackCascade = []
        ranged_step: tuple[str, str, str] | None = None
        valid_cascade = True
        for step in cascade:
            name = str(step["name"])
            if name not in available:
                warnings.append(f"Pominięto nieznany atak `{name}` z presetu.")
                valid_cascade = False
                break
            raw_params = dict(step.get("params", {}))
            scalar = {k: v for k, v in raw_params.items() if not engine.is_range(v)}
            ranged = {k: str(v) for k, v in raw_params.items() if engine.is_range(v)}
            try:
                resolved = attack_mgr.resolve_params(name, scalar)
            except (KeyError, ValueError) as error:
                warnings.append(f"Pominięto atak `{name}` z presetu ({error}).")
                valid_cascade = False
                break
            if ranged:
                if len(cascade) == 1 and ranged_step is None:
                    param_name, range_text = next(iter(ranged.items()))
                    ranged_step = (name, param_name, range_text)
                else:
                    warnings.append(f"Zignorowano zakres na kroku kaskady `{name}`.")
            steps.append((name, resolved))
        if not valid_cascade or not steps:
            continue
        cascade_id = len(new_entries) + 1
        entry = AttackEntry(cascade_id, steps)
        new_entries.append(entry)
        if ranged_step is not None:
            name, param_name, range_text = ranged_step
            if not allow_attack_ranges:
                warnings.append(f"Zakres parametru `{name}.{param_name}` został zignorowany w tym planie.")
                continue
            targets = {target.param: target for target in step_range_targets(name, steps[0][1], cascade_id=cascade_id, number=len(new_entries))}
            target = targets.get(param_name)
            if target is None:
                warnings.append(f"Parametr `{name}.{param_name}` nie obsługuje zakresu – użyto wartości stałej.")
                continue
            parsed = _parse_range_bounds(range_text, is_int=target.is_int)
            if parsed is None:
                warnings.append(f"Niepoprawny zapis zakresu `{name}.{param_name}={range_text}` – użyto wartości stałej.")
                continue
            odd_only = param_name in attack_mgr.ODD_PARAMS
            step_unit, _, _ = _attack_range_domain(target)
            _set_range_bounds(
                _range_key(CONFIG_ATTACK_RANGE_KEY, target.key),
                parsed,
                low=target.low,
                high=target.high,
                is_int=target.is_int,
                step_unit=step_unit,
                odd_only=odd_only,
            )
            _set_config_key(_attack_range_enabled_key(cascade_id), True)
            _set_config_key(_attack_range_target_key(cascade_id), param_name)
    st.session_state[_attack_list_key(CONFIG_PREFIX)] = new_entries
    st.session_state[_attack_next_id_key(CONFIG_PREFIX)] = len(new_entries) + 1
    return warnings


def _coerce_widget_param(spec: Mapping[str, Any], value: Any) -> Any:
    if "choices" in spec:
        return value if value in spec["choices"] else spec["default"]
    declared = spec["type"]
    if declared == "bool":
        return bool(value)
    if declared == "int":
        number = int(value)
        low, high = spec.get("min"), spec.get("max")
        if low is not None:
            number = max(int(low), number)
        if high is not None:
            number = min(int(high), number)
        return number
    if declared == "float":
        number = float(value)
        low, high = spec.get("min"), spec.get("max")
        if low is not None:
            number = max(float(low), number)
        if high is not None:
            number = min(float(high), number)
        return _param_value(spec, number)
    return str(value)


def _parse_range_bounds(text: str, *, is_int: bool) -> tuple[int | float, int | float, int | float] | None:
    parts = text.split(engine.RANGE_SEPARATOR)
    if len(parts) != len(RANGE_BOUNDS):
        return None
    try:
        decimals = [Decimal(part.strip()) for part in parts]
    except InvalidOperation:
        return None
    if is_int:
        if any(val != val.to_integral_value() for val in decimals):
            return None
        return int(decimals[0]), int(decimals[1]), int(decimals[2])
    return float(decimals[0]), float(decimals[1]), float(decimals[2])


def _set_range_bounds(
    bounds_key: str,
    values: tuple[int | float, int | float, int | float],
    *,
    low: float,
    high: float,
    is_int: bool,
    step_unit: float,
    odd_only: bool = False,
) -> None:
    cast = int if is_int else float
    unit = cast(KERNEL_STEP if odd_only else (1 if is_int else step_unit))
    step_min = cast(KERNEL_STEP if odd_only else unit)
    step_max = max(cast(high - low), step_min)
    bounds = {
        "start": (cast(low), cast(high)),
        "stop": (cast(low), cast(high)),
        "step": (step_min, step_max),
    }
    for name, raw_val in zip(RANGE_BOUNDS, values, strict=True):
        minimum, maximum = bounds[name]
        clamped = min(max(cast(raw_val), minimum), maximum)
        _set_config_key(_param_key(bounds_key, name), clamped)


def session_configuration(session: Path) -> None:
    """Konfiguracja sesji ``session`` z ``manifest.json`` w kafelku „Źródło wyników”.

    Podpis: faktyczne pliki wyników (``results.csv`` / ``fpr_results.csv``), data utworzenia i tryb analizy;
    pod nim obrazy, ładunek, zwinięte grupy algorytmów oraz ataków (dla samego planu FPR – informacja o braku
    osadzania i ataków) oraz zwinięty expander z pełną listą, gdy jakakolwiek sekcja została skrócona.
    """
    results_file = storage_mgr.results_path(session)
    fpr_file = storage_mgr.fpr_results_path(session)
    has_results = results_file.is_file()
    has_fpr = fpr_file.is_file()
    location = _session_result_locations(session, has_results, has_fpr)
    if not storage_mgr.manifest_path(session).is_file():
        st.caption(f"{location} · sesja nie ma manifest.json.")
        return
    manifest = storage_mgr.read_manifest(session)
    created = str(manifest.get("created", "")).replace("T", " ")
    mode = str(manifest.get("mode", ""))
    st.caption(f"{location} · utworzona {created} · tryb analizy: {mode}")
    images = manifest_image_names(manifest)
    _configuration_lines(
        [
            (f"Obrazy ({len(images)})", _image_names_text(images)),
            ("Ładunek", f"profil `{manifest['profile']}` · `{format_payload(manifest['payload'])}`"),
        ]
    )
    requests = [(manifest_plugin_key(plugin), dict(plugin["params"])) for plugin in manifest.get("plugins", [])]
    plugins_compacted = session_plugins_summary(requests)
    is_fpr_only = mode == engine.MODE_FPR and not has_results
    cascades = manifest_cascades(manifest)
    if is_fpr_only:
        st.caption(FPR_NO_ATTACKS_NOTE)
        attacks_compacted = False
    else:
        attacks_compacted = session_attacks_summary(cascades)
    images_compacted = len(images) > SESSION_CAPTION_IMAGES
    if images_compacted or plugins_compacted or attacks_compacted:
        session_details_expander(
            images if images_compacted else (),
            requests if plugins_compacted else (),
            cascades if attacks_compacted else (),
        )


def session_plugins_summary(requests: Sequence[PluginRequest]) -> bool:
    """Kompaktowy rząd chipów algorytmów sesji ze zwijaniem zakresów parametrów; zwraca, czy lista została skrócona."""
    st.markdown(f"**Algorytmy ({len(requests)})**")
    if not requests:
        st.caption("Brak algorytmów.")
        return False
    items, compacted = summarize_plugin_requests(requests)
    badge_row([_plugin_summary_badge(item) for item in items])
    return compacted


def session_attacks_summary(cascades: Sequence[AttackCascade], include_none: bool = True) -> bool:
    """Kompaktowy rząd chipów ataków i kaskad ze zwijaniem zakresów parametrów; zwraca, czy lista została skrócona."""
    heading = f"**Ataki i kaskady ({len(cascades)} + {metrics.NO_ATTACK})**" if include_none else f"**Ataki i kaskady ({len(cascades)})**"
    st.markdown(heading)
    chips, compacted = summarize_attack_cascades(cascades)
    all_chips = [attack_chip([]), *chips] if include_none else (chips or [attack_chip([])])
    badge_row(all_chips)
    return compacted


def format_param_series(values: Sequence[Any]) -> str:
    """Zwięzły zapis serii co najmniej 2 wartości parametru: zakres ze stałym krokiem albo lista/przedział."""
    if _all_finite_numbers(values):
        ordered = sorted(values, key=float)
        unique_numbers = _deduplicate_values(ordered)
        if len(unique_numbers) >= 3:
            step = _uniform_step(unique_numbers)
            if step is not None:
                step_text = _format_step(step, unique_numbers)
                return f"{format_value(unique_numbers[0])}..{format_value(unique_numbers[-1])} [krok {step_text}, {len(unique_numbers)}×]"
        if len(unique_numbers) <= SUMMARY_LIST_ENUM_MAX:
            return "{" + PARAMS_DISPLAY_SEPARATOR.join(format_value(value) for value in unique_numbers) + "}"
        return f"{format_value(unique_numbers[0])}…{format_value(unique_numbers[-1])} [{len(unique_numbers)}×]"
    unique_values = _deduplicate_values(values)
    if len(unique_values) <= SUMMARY_LIST_ENUM_MAX:
        return "{" + PARAMS_DISPLAY_SEPARATOR.join(format_value(value) for value in unique_values) + "}"
    return f"{len(unique_values)} wartości"


def summarize_plugin_requests(requests: Sequence[PluginRequest]) -> tuple[list[PluginSummaryItem], bool]:
    """Grupuje wpisy wtyczek w zwięzłe opisy zakresów/wariantów po ``(wtyczka, stałe parametry)``."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for key, params in requests:
        grouped.setdefault(key, []).append(plugin_params(key, params))
    items: list[PluginSummaryItem] = []
    compacted = False
    for key, param_sets in grouped.items():
        plugin_items, plugin_compacted = _summarize_single_plugin_variants(key, param_sets)
        items.extend(plugin_items)
        compacted = compacted or plugin_compacted
    return items, compacted


def summarize_attack_cascades(cascades: Sequence[AttackCascade]) -> tuple[list[Badge], bool]:
    """Grupuje kaskady o tej samej sekwencji kroków w zwięzłe chipy zakresów parametrów."""
    grouped: dict[tuple[str, ...], list[AttackCascade]] = {}
    for cascade in cascades:
        signature = tuple(name for name, _ in cascade)
        grouped.setdefault(signature, []).append(cascade)
    chips: list[Badge] = []
    compacted = False
    for signature, group in grouped.items():
        group_chips, group_compacted = _summarize_attack_signature_group(signature, group)
        chips.extend(group_chips)
        compacted = compacted or group_compacted
    return chips, compacted


def dataset_folder_control(key: str) -> Path | None:
    """Wybór folderu obrazów z ``workspace/datasets/`` i ``workspace/uploads/``; ``None`` (z komunikatem), gdy brak obrazów.

    Wybór, którego już nie ma na liście (folder bez obrazów), wraca do pierwszej pozycji.
    """
    folders = {display_path(folder): folder for folder in dataset_folders()}
    if not folders:
        st.info("Brak folderów obrazów. Wczytaj obraz lub folder z dysku.")
        return None
    return choice_control("Folder obrazów (zbiory danych i foldery wczytane z dysku)", folders, key)


def plugin_param_label(name: str, spec: Mapping[str, Any]) -> str:
    """Etykieta kontrolki parametru: ``symbol (nazwa)`` z ``PLUGIN_CONFIG``, bez symbolu – sama nazwa."""
    symbol = spec.get("symbol")
    return f"{symbol} ({name})" if symbol else name


def plugin_param_title(key: str, name: str) -> str:
    """``plugin_param_label`` parametru wtyczki z rejestru; parametr spoza rejestru – sama nazwa."""
    return plugin_param_label(name, _plugin_schema(key).get(name, {}))


def plugin_param_control(name: str, spec: Mapping[str, Any], key: str) -> Any:
    """Kontrolka hiperparametru wtyczki; typ i zakres wyłącznie z ``PLUGIN_CONFIG["params"]``.

    ``int`` o zakresie ≤ 1000 → suwak, ``float`` → suwak z krokiem adaptacyjnym (``adaptive_float_spec``;
    pole liczbowe powyżej ``SLIDER_FLOAT_STEPS_MAX`` podziałek), ``int`` o szerszym zakresie (``seed``)
    → pole liczbowe, ``choices`` → lista wyboru.
    """
    label = plugin_param_label(name, spec)
    default = spec["default"]
    description = spec.get("description")
    if "choices" in spec:
        _seed(key, default)
        return st.selectbox(label, list(spec["choices"]), help=description, key=key)
    declared_type = spec["type"]
    if declared_type == "bool":
        _seed(key, bool(default))
        return st.checkbox(label, help=description, key=key)
    low, high = spec.get("min"), spec.get("max")
    if _is_float_slider(spec):
        float_spec = adaptive_float_spec(float(low), float(high), float(default))
        _seed(key, float(default))
        if float_spec.use_slider:
            value = st.slider(
                label,
                min_value=float(low),
                max_value=float(high),
                step=float_spec.step,
                format=float_spec.format,
                help=description,
                key=key,
            )
        else:
            value = st.number_input(
                label,
                min_value=float(low),
                max_value=float(high),
                step=float_spec.step,
                format=float_spec.format,
                help=description,
                key=key,
            )
        return _param_value(spec, value)
    if declared_type == "int" and low is not None and high is not None and high - low <= SLIDER_INT_SPAN_MAX:
        _seed(key, int(default))
        return st.slider(label, min_value=int(low), max_value=int(high), step=1, help=description, key=key)
    if declared_type in ("int", "float"):
        cast = int if declared_type == "int" else float
        _seed(key, cast(default))
        value = st.number_input(
            label,
            min_value=_optional(low, cast),
            max_value=_optional(high, cast),
            step=cast(1) if declared_type == "int" else None,
            help=description,
            key=key,
        )
        return cast(value)
    _seed(key, str(default))
    return st.text_input(label, help=description, key=key)


def plugin_params_controls(
    info: engine.PluginInfo, key_prefix: str, ranged: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Parametry wtyczki: kontrolki sterowalnych, chipy stałych.

    Klucz kontrolki to ``<key_prefix>-<nazwa parametru>``. Parametr stały przyjmuje ``default``,
    więc wynik zawiera komplet ``params`` w kolejności deklaracji. ``ranged`` – parametry
    zastąpione tekstem zakresu ``start..stop..step`` (kontrolka zakresu stoi nad blokiem).
    """
    schema: Mapping[str, Mapping[str, Any]] = info.config["params"]
    values: dict[str, Any] = dict(ranged or {})
    for name in info.tunable_params:
        if name not in values:
            values[name] = plugin_param_control(name, schema[name], _param_key(key_prefix, name))
    fixed_params_badges(info)
    return {name: values.get(name, spec["default"]) for name, spec in schema.items()}


def plugin_range_params(info: engine.PluginInfo) -> list[str]:
    """Parametry sterowalne wtyczki dostępne dla zakresu: ``int`` lub ``float`` z granicami ``min`` i ``max``."""
    schema: Mapping[str, Mapping[str, Any]] = info.config["params"]
    return [
        name
        for name in info.tunable_params
        if schema[name]["type"] in ("int", "float") and "choices" not in schema[name]
        and schema[name].get("min") is not None and schema[name].get("max") is not None
    ]


def plugin_range_bounds_control(
    info: engine.PluginInfo,
    param: str,
    entry_id: int,
    *,
    min_values: int = RANGE_MIN_VALID_VALUES,
    warn_dense: bool = True,
) -> tuple[str, RangeValidation]:
    """Kontrolka zakresu parametru wpisu ``entry_id`` listy algorytmów: pola ``start``, ``stop``, ``step``.

    Granice pól pochodzą z ``PLUGIN_CONFIG["params"]``; klucze pól buduje ``_range_key`` tak samo jak odczyt
    stanu w ``_state_plugin_requests``.

    Returns:
        Para ``(tekst start..stop..step, wynik walidacji na żywo)``.
    """
    spec: Mapping[str, Any] = info.config["params"][param]
    is_int, step_unit, decimals, defaults = _plugin_range_domain(spec)
    low, high = spec["min"], spec["max"]
    domain = f"{plugin_label(info.key)} {plugin_param_label(param, spec)}"
    bounds_key = _range_key(CONFIG_PLUGIN_RANGE_KEY, entry_id, info.key, param)
    text = _range_bounds_inputs(domain, low, high, is_int, step_unit, decimals, defaults, bounds_key)
    validation = validate_plugin_range(info, param, text, min_values=min_values)
    _render_range_feedback(
        f"{info.key}{engine.ATTACK_NAME_SEPARATOR}{param}", text, validation, cli_hint="`--plugin`", warn_dense=warn_dense
    )
    return text, validation


def fixed_params_badges(info: engine.PluginInfo) -> None:
    """Chipy parametrów stałych (``tunable=False``) z wartością domyślną i opisem w dymku."""
    fixed = {name: spec for name, spec in info.config["params"].items() if name not in info.tunable_params}
    if not fixed:
        return
    st.caption("Parametry stałe (wartości domyślne)")
    with st.container(horizontal=True):
        for name, spec in fixed.items():
            st.badge(f"{name}={format_value(spec['default'])}", color="gray", help=spec.get("description"))


def queue_entries(key_prefix: str) -> list[QueueEntry]:
    """Wpisy listy algorytmów w kolejności dodania (definicja przed akcją w ``st.session_state``)."""
    return list(st.session_state.get(_queue_key(key_prefix), []))


def plugin_queue_editor(plugins: Mapping[str, engine.PluginInfo], key_prefix: str) -> list[QueueEntry]:
    """Lista algorytmów analizy: wybór wtyczki z „Dodaj do analizy” i podpis przy pustej liście.

    Ta sama wtyczka może wystąpić kilka razy – każdy wpis to osobna gałąź z własnymi ``params``.
    Wpisy z przyciskiem „Usuń” pokazuje wyłącznie siatka ``plugin_queue_tiles``, więc kolumna wyboru
    nie powiela listy. Wpis wtyczki usuniętej z rejestru (wtyczka użytkownika) jest pomijany.
    """
    choice_key = f"{key_prefix}-queue-choice"
    if st.session_state.get(choice_key) not in plugins:
        st.session_state.pop(choice_key, None)
    if plugins:
        _seed(choice_key, next(iter(plugins)))
    choice_column, add_column = st.columns([2, 1], vertical_alignment="bottom")
    with choice_column:
        choice = st.selectbox("Algorytm", list(plugins), format_func=plugin_label, key=choice_key)
    with add_column:
        st.button(
            "Dodaj do analizy",
            key=f"{key_prefix}-queue-add",
            type="secondary",
            width="stretch",
            disabled=choice is None,
            on_click=_add_queue_entry,
            args=(key_prefix,),
        )
    entries = [entry for entry in queue_entries(key_prefix) if entry.plugin in plugins]
    if not entries:
        st.caption("Brak algorytmów w analizie: wybierz algorytm i kliknij „Dodaj do analizy”.")
    return entries


def plugin_queue_tiles(
    entries: Sequence[QueueEntry],
    plugins: Mapping[str, engine.PluginInfo],
    key_prefix: str,
    *,
    allow_ranges: bool = True,
    min_range_values: int = RANGE_MIN_VALID_VALUES,
    warn_dense: bool = True,
) -> PluginChoice:
    """Siatka kafelków wpisów listy algorytmów z niezależnym zakresem parametru na kafelek.

    Kafelek wpisu: nagłówek ``#n · <name> · <cytat skrócony>``, przełącznik „Zakres parametru” (gdy
    ``allow_ranges=True`` i wtyczka ma parametr liczbowy z granicami) z wyborem parametru i polami
    ``start``, ``stop``, ``step`` w miejscu suwaka tego parametru, kontrolki pozostałych parametrów
    sterowalnych z kluczem ``<key_prefix>-<id wpisu>-<parametr>``, chipy parametrów stałych i czerwony
    przycisk „Usuń” przypięty do dołu kafelka (``st.space("stretch")``, jedna linia przycisków w wierszu
    siatki) – jedyne miejsce usuwania wpisu (po stałym identyfikatorze, więc wartości kontrolek
    pozostałych wpisów się nie przesuwają).
    """
    numbered = list(enumerate(entries, start=1))
    range_targets: list[PluginRangeTarget] = []
    active_ranges: list[PluginRange] = []
    for start in range(0, len(numbered), QUEUE_GRID_COLUMNS):
        row = numbered[start : start + QUEUE_GRID_COLUMNS]
        for column, (number, entry) in zip(st.columns(QUEUE_GRID_COLUMNS), row):
            info = plugins[entry.plugin]
            with column, tile(TILE_INPUT, f"{key_prefix}-entry-{entry.entry_id}", fill_row=True):
                range_params = plugin_range_params(info) if allow_ranges else ()
                enabled = False
                if range_params:
                    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                        st.markdown(f"**#{number} · {plugin_title(info)}**")
                        enabled_key = _entry_range_enabled_key(entry.entry_id)
                        _seed(enabled_key, False)
                        enabled = st.checkbox(
                            "Zakres parametru",
                            key=enabled_key,
                            help=(
                                "Jeden parametr tego wpisu zastąpiony zakresem start..stop..step; silnik tworzy gałąź "
                                "na każdą wartość. Możesz włączyć zakresy niezależnie na kilku kafelkach."
                            ),
                        )
                else:
                    st.markdown(f"**#{number} · {plugin_title(info)}**")
                st.caption(plugin_footer(info))
                ranged: dict[str, str] = {}
                if enabled:
                    ranged, active = _entry_range_fields(
                        entry, number, info, range_params, min_values=min_range_values, warn_dense=warn_dense
                    )
                    if active is not None:
                        range_targets.append(active.target)
                        active_ranges.append(active)
                plugin_params_controls(info, _entry_key_prefix(key_prefix, entry.entry_id), ranged=ranged)
                st.space("stretch")
                st.button(
                    "Usuń",
                    key=danger_key(f"{key_prefix}-queue-remove-{entry.entry_id}"),
                    type="secondary",
                    width="stretch",
                    on_click=_remove_queue_entry,
                    args=(key_prefix, entry.entry_id),
                )
    return PluginChoice(list(entries), tuple(range_targets), tuple(active_ranges))


def plugin_title(info: engine.PluginInfo) -> str:
    """Tytuł kafelka algorytmu: ``<name> · <cytat skrócony>`` (np. „DCT-RDH · Chang i in., 2007”)."""
    return f"{plugin_label(info.key)} · {short_citation(info.config['source'])}"


def plugin_footer(info: engine.PluginInfo) -> str:
    """Pojemność z jednostką w etykiecie i rodzaj ekstrakcji: „Pojemność [bit] `8192` · Ekstrakcja `ślepa`”."""
    return (
        f"Pojemność [bit] `{format_value(info.max_capacity_bits)}` · Ekstrakcja `{extraction_kind(info)}`"
    )


def queue_distinct(requests: Sequence[PluginRequest]) -> bool:
    """Gotowość listy algorytmów: wpisy tej samej wtyczki z identycznymi ``params`` jako ``st.info`` z numerami.

    ``core`` scaliłby takie wpisy po cichu w jedną gałąź. Kontrolki konfiguracji wspólnej leżą
    poza ``st.form``, więc wynik ``False`` wyłącza przycisk akcji w tym samym przebiegu.
    """
    groups = _duplicate_groups(requests)
    for numbers in groups:
        listed = ", ".join(f"#{number}" for number in numbers)
        name = plugin_label(requests[numbers[0] - 1][0])
        st.info(
            f"Wpisy {listed} ({name}) mają identyczne parametry – silnik wykonałby jedną "
            "gałąź. Zmień parametr jednego z wpisów albo usuń wpis."
        )
    return not groups


def attack_param_control(attack: str, name: str, default: Any, key: str) -> Any:
    """Kontrolka parametru ataku: granice wyłącznie z ``attack_mgr.PARAM_RANGES``.

    ``int`` → suwak o kroku 1, ``kernel`` → suwak o kroku 2 (wartości nieparzyste), ``float`` → suwak
    z krokiem adaptacyjnym (``adaptive_float_spec``), ``seed`` → pole liczbowe, ``bool`` → pole wyboru.
    Wartość ``float`` jest zaokrąglana do precyzji kroku. Etykieta ``<etykieta> (nazwa)`` i opis w dymku
    pochodzą z ``attack_mgr.PARAM_INFO``.
    """
    label, description = attack_param_texts(attack, name)
    if isinstance(default, bool):
        _seed(key, default)
        return st.checkbox(label, help=description, key=key)
    low, high = attack_mgr.PARAM_RANGES[attack][name]
    range_help = f"{description} Zakres {format_value(low)} … {format_value(high)}."
    if name == SEED_PARAM:
        _seed(key, int(default))
        return int(st.number_input(label, min_value=int(low), max_value=int(high), step=1, help=range_help, key=key))
    if isinstance(default, int):
        _seed(key, default)
        step = KERNEL_STEP if name in attack_mgr.ODD_PARAMS else 1
        return st.slider(label, min_value=int(low), max_value=int(high), step=step, help=range_help, key=key)
    float_spec = adaptive_float_spec(float(low), float(high), float(default))
    _seed(key, float(default))
    if float_spec.use_slider:
        value = st.slider(
            label,
            min_value=float(low),
            max_value=float(high),
            step=float_spec.step,
            format=float_spec.format,
            help=range_help,
            key=key,
        )
    else:
        value = st.number_input(
            label,
            min_value=float(low),
            max_value=float(high),
            step=float_spec.step,
            format=float_spec.format,
            help=range_help,
            key=key,
        )
    return round(float(value), float_spec.decimals)


def attack_param_texts(attack: str, name: str) -> tuple[str, str]:
    """Etykieta kontrolki ``<etykieta> (nazwa)`` i opis parametru ataku z ``attack_mgr.PARAM_INFO``."""
    info = attack_mgr.PARAM_INFO.get(attack, {}).get(name)
    if info is None:
        return name, ""
    return f"{info.label} ({name})", info.description


def attack_float_decimals(low: float, high: float, default: float | None = None) -> int:
    """Liczba miejsc po przecinku kroku kontrolki ``float`` ataku z reguły adaptacyjnej (``adaptive_float_spec``)."""
    return adaptive_float_spec(low, high, default).decimals


def step_role(position: int, name: str) -> str:
    """Nazwa roli obrazu po kroku kaskady: „Krok k: <atak>”."""
    return f"Krok {position}: {name}"


def step_chip(name: str, params: Mapping[str, Any]) -> str:
    """Chip kroku na liście kaskad: ``nazwa(param=wartość, …)``."""
    return f"{name}({format_params(params)})"


def attack_list_control(
    key_prefix: str,
    preview: PreviewSource | None,
    default: Sequence[AttackCascade] = (),
) -> list[AttackEntry]:
    """Lista pozycji ataków ze stałymi identyfikatorami ``cascade_id`` i edytorem kroku ataku.

    Każda pozycja listy (pojedynczy atak to kaskada z jednym krokiem) ma stały identyfikator
    ``cascade_id``, więc usunięcie wcześniejszego ataku nie przesuwa zakresów ani kluczy sąsiednich
    kafelków. Kafelki pozycji rysuje ``cascade_grid`` pod wierszem wyboru widoku; w kolumnie wyboru
    zostaje przycisk „Dodaj atak”, więc lista nie rozciąga sąsiednich kafelków wiersza.

    Returns:
        Pozycje ``AttackEntry`` z kompletem parametrów (``attack_mgr.resolve_params``).
    """
    entries = _attack_entries(key_prefix, default=default)
    editable = preview is not None
    if not entries:
        st.caption("Lista ataków jest pusta: „Dodaj atak” otwiera edytor kroku.")
    st.button(
        "Dodaj atak",
        key=f"{key_prefix}-add-attack",
        type="secondary",
        width="stretch",
        disabled=not editable,
        on_click=_open_step_editor,
        args=(key_prefix, None, None),
    )
    if not editable:
        st.caption("Edytor kroku wymaga obrazu do podglądu.")
    target = st.session_state.get(ATTACK_EDITOR_KEY)
    if target is not None and target.prefix == key_prefix:
        if preview is None:
            _close_step_editor()
        else:
            _step_editor(target, preview)
    return entries


def cascade_chain(path: Path, cascade: AttackCascade) -> list[np.ndarray]:
    """Obraz źródłowy (reguła 512x512) i obraz po każdym kroku kaskady (``attack_mgr.cascade_steps``).

    Podgląd w RAM buforowany po (ścieżka, czas modyfikacji, kaskada).
    """
    return _cascade_chain(str(path), path.stat().st_mtime_ns, storage_mgr.canonical_json(cascade))


def step_range_targets(
    name: str,
    params: Mapping[str, Any],
    *,
    cascade_id: int = 0,
    number: int = 1,
) -> list[RangeTarget]:
    """Parametry siły kroku ataku jednoetapowego dostępne dla zakresu ``start..stop..step``.

    Wyklucza parametry logiczne (``oracle_resync``), ziarna losowe (``seed``) oraz nieaktywne pola
    ``cropping`` (``x, y, width, height`` w trybie ``fraction``; ``fraction`` w trybie zaznaczonego obszaru).
    """
    ranges = attack_mgr.PARAM_RANGES[name]
    crop_region = name == CROP_ATTACK and _cropping_uses_region(params)
    targets: list[RangeTarget] = []
    for param, value in params.items():
        if isinstance(value, bool) or param == SEED_PARAM or param not in ranges:
            continue
        if name == CROP_ATTACK:
            if crop_region and param == CROP_FRACTION_PARAM:
                continue
            if not crop_region and param in REGION_FIELDS:
                continue
        low, high = ranges[param]
        if crop_region and param in ("width", "height"):
            low = max(int(low), CROP_REGION_MIN_SIZE)
        targets.append(RangeTarget(cascade_id, number, name, param, low, high, isinstance(value, int), value))
    return targets


def attack_range_targets(cascades: Sequence[AttackEntry | AttackCascade]) -> list[RangeTarget]:
    """Parametry siły wszystkich ataków jednoetapowych listy (kaskady wielokrokowe bez zakresów GUI)."""
    targets: list[RangeTarget] = []
    for number, item in enumerate(cascades, start=1):
        if isinstance(item, AttackEntry):
            cascade_id, steps = item.cascade_id, item.steps
        else:
            cascade_id, steps = number, item
        if len(steps) != 1:
            continue
        name, params = steps[0]
        targets.extend(step_range_targets(name, params, cascade_id=cascade_id, number=number))
    return targets


def attack_range_bounds_control(
    target: RangeTarget,
    *,
    min_values: int = RANGE_MIN_VALID_VALUES,
    warn_dense: bool = True,
) -> tuple[str, RangeValidation]:
    """Kontrolka zakresu parametru ataku: pola ``start``, ``stop``, ``step`` z granicami ``PARAM_RANGES``.

    Klucze pól buduje ``_range_key`` tak samo jak odczyt stanu w ``_state_attacks``.

    Returns:
        Para ``(tekst start..stop..step, wynik walidacji na żywo)``.
    """
    step_unit, decimals, defaults = _attack_range_domain(target)
    domain = f"{target.attack}.{target.param}"
    odd_only = target.param in attack_mgr.ODD_PARAMS
    bounds_key = _range_key(CONFIG_ATTACK_RANGE_KEY, target.key)
    text = _range_bounds_inputs(
        domain, target.low, target.high, target.is_int, step_unit, decimals, defaults, bounds_key, odd_only=odd_only
    )
    validation = validate_range(
        text, is_int=target.is_int, low=target.low, high=target.high, odd_only=odd_only, min_values=min_values
    )
    _render_range_feedback(f"{target.attack}.{target.param}", text, validation, warn_dense=warn_dense)
    return text, validation


def with_attack_range(cascades: Sequence[AttackCascade], target: RangeTarget, text: str) -> list[AttackCascade]:
    """Lista ataków z parametrem pozycji ``target.number`` zastąpionym tekstem zakresu."""
    ranged = [list(cascade) for cascade in cascades]
    index = target.number - 1
    name, params = ranged[index][0]
    ranged[index][0] = (name, {**params, target.param: text})
    return ranged


@contextmanager
def input_errors() -> Iterator[None]:
    """Błąd danych wejściowych zgłoszony przez ``core`` jako pojedynczy ``st.error``; widok działa dalej."""
    try:
        yield
    except USER_INPUT_ERRORS as error:
        message = error.args[0] if isinstance(error, KeyError) and error.args else error
        st.error(f"{type(error).__name__}: {plain_text(str(message))}")


def action_ready(missing: Sequence[str]) -> bool:
    """Gotowość przycisku akcji: brakujące wybory jako ``st.info``, bez wywołania ``core``.

    Wynik ``False`` wyłącza przycisk główny, więc pusty wybór nie uruchamia etapu, nie zwija
    panelu i nie kończy się komunikatem błędu silnika.
    """
    if missing:
        st.info(f"Nie wybrano: {', '.join(missing)}. Uzupełnij wybór, aby uruchomić.")
    return not missing


def session_plugins_caption(manifest: Mapping[str, Any]) -> str:
    """Dynamiczny opis algorytmów sesji bez powtarzania nazwy wtyczki dla wariantów zakresu parametrów."""
    requests = manifest_plugins(manifest)
    if not requests:
        return "algorytmy: brak"
    unique_plugins = list(dict.fromkeys(key for key, _ in requests))
    items, _ = summarize_plugin_requests(requests)
    if len(unique_plugins) == 1:
        parts = [
            f"{plugin_label(item.plugin)} ({item.params_text})" if item.params_text else plugin_label(item.plugin)
            for item in items
        ]
        return f"algorytm: {', '.join(parts)}"
    counts: dict[str, int] = {}
    for item in items:
        counts[item.plugin] = counts.get(item.plugin, 0) + 1
    parts = [
        f"{plugin_label(item.plugin)} ({item.params_text})"
        if (item.count > 1 or counts[item.plugin] > 1) and item.params_text
        else plugin_label(item.plugin)
        for item in items
    ]
    return f"algorytmy: {', '.join(parts)}"


def session_caption(manifest: Mapping[str, Any]) -> None:
    """Podpis sekcji wyników: którą sesję prezentuje widok (utworzenie, obrazy, wtyczki z ``manifest.json``)."""
    created = str(manifest.get("created", "")).replace("T", " ")
    images = manifest_image_names(manifest)
    st.caption(
        f"Bieżąca sesja z {created} · obrazy ({len(images)}): {_image_names_text(images)} · "
        f"{session_plugins_caption(manifest)}"
    )


def manifest_plugin_key(plugin: Mapping[str, Any]) -> str:
    """Klucz wtyczki wpisu ``plugins`` manifestu (nazwa pliku bez ``_plugin.py``), także dla wtyczki usuniętej."""
    return Path(plugin["path"]).name.removesuffix(engine.PLUGIN_FILE_SUFFIX)


def plain_text(text: str) -> str:
    """Tekst wyświetlany dosłownie w elemencie Markdown (``st.error``): znaki specjalne poprzedzone ``\\``."""
    return MARKDOWN_SPECIAL_CHARACTERS.sub(r"\\\1", text)


@contextmanager
def progress_bar() -> Iterator[engine.ProgressCallback]:
    """Pasek postępu zasilany funkcją zwrotną ``on_progress(done, total)`` silnika, usuwany po etapie."""
    bar = st.progress(0.0, text="Przygotowanie etapu")

    def on_progress(done: int, total: int) -> None:
        fraction = min(done / total, 1.0) if total else 1.0
        bar.progress(fraction, text=f"Wykonano {done} / {total}")

    try:
        yield on_progress
    finally:
        bar.empty()


@contextmanager
def pipeline_progress() -> Iterator[tuple[engine.ProgressCallback, engine.ProgressCallback]]:
    """Pasek postępu operacji oraz status z postępem obliczania metryk (``evaluate``), usuwane po zakończeniu."""
    bar = st.progress(0.0, text="Przygotowanie etapu")
    metrics_slot = st.empty()
    metrics_status: Any = None
    metrics_bar: DeltaGenerator | None = None

    def on_progress(done: int, total: int) -> None:
        fraction = min(done / total, 1.0) if total else 1.0
        bar.progress(fraction, text=f"Wykonano {done} / {total}")

    def on_evaluate_progress(done: int, total: int) -> None:
        nonlocal metrics_status, metrics_bar
        fraction = min(done / total, 1.0) if total else 1.0
        text = f"Obliczanie metryk (PSNR, SSIM, BER, NCC): {done} / {total}"
        if metrics_status is None:
            metrics_status = metrics_slot.status("Obliczanie metryk (PSNR, SSIM, BER, NCC)…", expanded=True)
            metrics_bar = metrics_status.progress(fraction, text=text)
        elif metrics_bar is not None:
            metrics_bar.progress(fraction, text=text)
        if total == 0 or done >= total:
            metrics_status.update(label=f"Obliczono metryki ({done} / {total})", state="complete", expanded=False)

    try:
        yield on_progress, on_evaluate_progress
    finally:
        bar.empty()
        metrics_slot.empty()


def stage_errors(errors: Sequence[str]) -> None:
    """Błędy wykonania kombinacji (``StageReport.errors``) w jednym zwiniętym panelu."""
    if not errors:
        return
    with st.expander(f"Błędy wykonania ({len(errors)})"):
        st.caption(f"Szczegóły: {display_path(storage_mgr.errors_log_path())}")
        for error in errors:
            st.text(error)


def results_table(results: pd.DataFrame) -> None:
    """Tabela ``results.csv``: nazwy kolumn bez tłumaczenia, liczby według ``metrics.METRIC_DECIMALS``.

    Kolumna ``plugin`` pokazuje nazwę algorytmu (``plugin_label``); dane ``results.csv`` pozostają bez zmian.
    """
    display = results.assign(
        **{PASSED_COLUMN: results[PASSED_COLUMN].map(yes_no), PLUGIN_COLUMN: plugin_labels(results[PLUGIN_COLUMN])}
    )
    column_config = {
        column: st.column_config.NumberColumn(column, format=f"%.{decimals}f")
        for column, decimals in metrics.METRIC_DECIMALS.items()
    }
    st.dataframe(display, hide_index=True, column_config=column_config, alt=f"Wiersze {storage_mgr.RESULTS_NAME}")


def plugin_labels(keys: pd.Series) -> pd.Series:
    """Kolumna kluczy wtyczek jako nazwy algorytmów (``plugin_label``) – wyłącznie do wyświetlenia."""
    return keys.map(plugin_label)


def cached_difference_map(reference: Path, compared: Path) -> np.ndarray | None:
    """Mapa ``metrics.difference_map`` pary plików, buforowana po (ścieżka, czas modyfikacji)."""
    if not (reference.is_file() and compared.is_file()):
        return None
    return _difference_map(str(reference), reference.stat().st_mtime_ns, str(compared), compared.stat().st_mtime_ns)


def payload_logo(path: Path, profile_name: str) -> np.ndarray:
    """Logo w postaci osadzanych bitów profilu, powiększone do ``512x512`` px."""
    return _payload_logo(str(path), path.stat().st_mtime_ns, profile_name)


def session_logo(path: Path, size: int | None = MARK_DISPLAY_SIZE) -> np.ndarray:
    """Logo z ``3_extracted/`` w rozmiarze ``size`` px (domyślnie ``512x512``, ``None`` – rozmiar rzeczywisty), buforowane po mtime."""
    return _session_logo(str(path), path.stat().st_mtime_ns, size)


def logo_preview(logo: np.ndarray) -> None:
    """Kompaktowy podgląd logo o stałej szerokości ``LOGO_PREVIEW_SIZE``.

    Stała wysokość podglądu nie rozciąga kafelka ładunku i jego sąsiadów przy przełączaniu ``logo ↔ random``.
    """
    st.image(logo, width=LOGO_PREVIEW_SIZE, alt="Podgląd logo ładunku")


def enlarge_logo(logo: np.ndarray, size: int = MARK_DISPLAY_SIZE) -> np.ndarray:
    """Logo powiększone całkowitą krotnością do ``size`` px (domyślnie ``512x512``, ``report_mgr.enlarge_logo``)."""
    return report_mgr.enlarge_logo(logo, size)


def source_image(path: Path) -> np.ndarray:
    """Obraz źródłowy jako nośnik ``512x512`` RGB (``image_mgr.load_image``), buforowany po czasie modyfikacji."""
    return _source_image(str(path), path.stat().st_mtime_ns)


def cover_description(path: Path) -> str:
    """Opis reguły 512x512 dla pliku obrazu (``image_mgr.cover_operation``), np. „512x512 px: bez zmian”."""
    return _cover_description(str(path), path.stat().st_mtime_ns)


@dataclass(frozen=True)
class _ExplorerWindow:
    root: Any
    """Ukryte okno ``tkinter.Tk``, rodzic okna dialogowego."""
    dialogs: ModuleType
    """Moduł ``tkinter.filedialog``."""


@contextmanager
def _explorer_window() -> Iterator[_ExplorerWindow | None]:
    # Jedno okno naraz: kolejne kliknięcie podczas otwartego okna nie tworzy drugiego interpretera Tcl.
    if not EXPLORER_LOCK.acquire(blocking=False):
        yield None
        return
    try:
        tkinter = _load_tkinter()
        if tkinter is None:
            st.error(_tkinter_missing_message())
            yield None
            return
        try:
            root = tkinter.Tk()
        except tkinter.TclError as error:
            st.error(
                f"Nie można otworzyć okna wyboru plików ({plain_text(str(error))}). "
                "Serwer GUI musi działać w sesji graficznej (zmienna `DISPLAY`)."
            )
            yield None
            return
        try:
            root.withdraw()
            root.attributes("-topmost", True)
            root.update()
            yield _ExplorerWindow(root, tkinter.filedialog)
        finally:
            root.destroy()
    finally:
        EXPLORER_LOCK.release()


def _load_tkinter() -> ModuleType | None:
    """Moduł ``tkinter`` z załadowanym ``tkinter.filedialog``; ``None``, gdy brak go także po próbie instalacji."""
    try:
        return _import_tkinter()
    except ImportError:
        _install_tkinter()
    # Moduł doinstalowany po starcie serwera (automatycznie albo ręcznie) jest widoczny bez restartu GUI.
    importlib.invalidate_caches()
    try:
        return _import_tkinter()
    except ImportError:
        return None


def _import_tkinter() -> ModuleType:
    importlib.import_module("tkinter.filedialog")
    return importlib.import_module("tkinter")


def _tkinter_apt_package() -> str | None:
    """Pakiet apt z ``tkinter`` dla interpretera serwera; ``None`` poza Linuksem i dla Pythona spoza ``/usr`` (pyenv, conda)."""
    if not sys.platform.startswith("linux") or Path(sys.base_prefix) != Path("/usr"):
        return None
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    return TKINTER_APT_PACKAGE if SYSTEM_PYTHON.resolve().name == version else f"{version}-tk"


@functools.cache
def _install_tkinter() -> None:
    """Jedna próba na proces serwera: ``apt-get install`` pakietu z ``tkinter`` jako root, ``sudo -n`` albo ``pkexec``.

    ``pkexec`` pokazuje okno hasła środowiska graficznego, więc działa tylko w sesji graficznej;
    bez uprawnień instalacja jest pomijana, a widok podaje polecenie (``_tkinter_missing_message``).
    """
    package = _tkinter_apt_package()
    apt_get = shutil.which("apt-get")
    if package is None or apt_get is None:
        return
    command = [apt_get, "install", "-y", package]
    sudo = shutil.which("sudo")
    pkexec = shutil.which("pkexec")
    if os.geteuid() == 0:
        elevated = command
    elif sudo is not None and subprocess.run([sudo, "-n", "true"], capture_output=True, check=False).returncode == 0:
        elevated = [sudo, "-n", *command]
    elif pkexec is not None and any(os.environ.get(name) for name in GRAPHICAL_SESSION_VARIABLES):
        elevated = [pkexec, *command]
    else:
        return
    with st.spinner(f"Instalacja modułu tkinter (pakiet {package}) dla okien wyboru plików…"):
        try:
            subprocess.run(elevated, capture_output=True, check=False, timeout=TKINTER_INSTALL_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return


def _tkinter_missing_message() -> str:
    package = _tkinter_apt_package()
    if package is None:
        return (
            f"Okna wyboru plików wymagają modułu `tkinter`, którego brak w interpreterze "
            f"{plain_text(sys.executable)}. Zainstaluj Pythona z komponentem Tcl/Tk "
            "(Windows: instalator python.org, opcja „tcl/tk and IDLE”) i uruchom GUI ponownie."
        )
    return (
        "Okna wyboru plików wymagają modułu `tkinter`, którego nie udało się zainstalować automatycznie. "
        f"Zainstaluj go poleceniem `sudo apt install {package}` i kliknij przycisk ponownie (bez restartu GUI)."
    )


def _image_import_preview(key: str, pending: Sequence[Path]) -> list[image_mgr.CropRegion | None]:
    st.caption(
        "Zaznacz myszą prostokąt na obrazie oryginalnym; każde nowe zaznaczenie zastępuje obszar, "
        "a pola pod obrazem można edytować."
    )
    generation = st.session_state.setdefault(f"{key}-generation", 0)
    stored: dict[int, RegionValues] = st.session_state.setdefault(f"{key}-regions", {})
    index = 0
    if len(pending) > 1:
        index = st.selectbox(
            "Plik do kadrowania",
            range(len(pending)),
            format_func=lambda position: pending[position].name,
            key=f"{key}-file-{generation}",
        )
    source = pending[index]
    mtime_ns = source.stat().st_mtime_ns
    preview, shape = _import_thumbnail(str(source), mtime_ns)
    center = _region_values(image_mgr.center_region(shape))
    stored[index] = region_selector(
        preview,
        shape,
        f"{key}-region-{generation}-{index}",
        ROLE_ORIGINAL,
        source,
        initial=stored.get(index, center),
        reset_values=center,
    )
    region = _chosen_region(stored[index], shape)
    cover, description = _region_cover_preview(str(source), mtime_ns, region)
    st.image(cover, width="stretch", alt=f"{ROLE_IMPORTED}: {source.name}")
    role_caption(ROLE_IMPORTED, storage_mgr.import_target(source))
    st.caption(f"`{description}`")
    regions = [
        _chosen_region(stored[position], _import_thumbnail(str(path), path.stat().st_mtime_ns)[1])
        if position in stored
        else None
        for position, path in enumerate(pending)
    ]
    with st.expander("Szczegóły"):
        st.markdown(
            "\n".join(
                f"- `{display_path(path)}` → `{display_path(storage_mgr.import_target(path))}`: "
                + (region.describe() if region else "kadr środkowy całego obrazu")
                for path, region in zip(pending, regions, strict=True)
            )
        )
    return regions


def region_selector(
    preview: image_mgr.Thumbnail,
    shape: tuple[int, int],
    field_prefix: str,
    role: str,
    path: Path,
    initial: RegionValues,
    reset_values: RegionValues,
    reset_label: str = "Kadr środkowy",
    field_texts: Mapping[str, tuple[str, str]] = IMPORT_REGION_TEXTS,
) -> RegionValues:
    """Zaznaczenie obszaru myszą na obrazie i pola ``x``, ``y``, szerokość, wysokość.

    Prostokąt narysowany na ``st.plotly_chart(on_select=…, selection_mode="box")`` przelicza
    ``attack_mgr.region_from_box`` (granice obrazu ``shape``) i wpisuje w pola, które pozostają
    edytowalne; bieżący obszar z pól jest rysowany na obrazie, więc obrys zawsze odpowiada
    wartościom pól. Przycisk ``reset_label`` wpisuje ``reset_values``. Kontrolki leżą poza
    ``st.form``: zmieniają wyłącznie podgląd w RAM. ``initial`` odtwarza pola, których stan
    Streamlit usunął, gdy komponent nie był wyświetlany. ``field_texts`` – etykieta i dymek
    każdego pola (wczytanie z dysku albo parametry ``cropping`` z ``attack_mgr.PARAM_INFO``).

    Returns:
        ``(x, y, width, height)`` w pikselach obrazu.
    """
    st.button(
        reset_label,
        key=f"{field_prefix}-reset",
        type="secondary",
        width="stretch",
        on_click=_set_region_fields,
        args=(field_prefix, reset_values),
    )
    for name, initial_value in zip(REGION_FIELDS, initial, strict=True):
        st.session_state.setdefault(f"{field_prefix}-{name}", initial_value)
    _region_chart(preview, shape, field_prefix, tuple(st.session_state[f"{field_prefix}-{name}"] for name in REGION_FIELDS))
    role_caption(role, path)
    height, width = shape
    bounds = {"x": (0, width - 1), "y": (0, height - 1), "width": (1, width), "height": (1, height)}
    values: dict[str, int] = {}
    cells = [cell for _ in range(2) for cell in st.columns(2)]
    for cell, name in zip(cells, REGION_FIELDS, strict=True):
        low, high = bounds[name]
        label, description = field_texts[name]
        with cell:
            values[name] = int(
                st.number_input(
                    label, min_value=low, max_value=high, step=1, help=description, key=f"{field_prefix}-{name}"
                )
            )
    return tuple(values[name] for name in REGION_FIELDS)


def _region_chart(
    preview: image_mgr.Thumbnail, shape: tuple[int, int], field_prefix: str, values: RegionValues
) -> None:
    # Edycja uchwytami przywróconego po przeładowaniu zaznaczenia nie zawsze trafia do Streamlit,
    # dlatego uchwyty są wyłączone, a po każdym zaznaczeniu wykres powstaje
    # od nowa (nowy klucz) – kolejne zaznaczenie jest zawsze nowym zdarzeniem.
    chart_round = st.session_state.setdefault(f"{field_prefix}-chart-round", 0)
    chart_key = f"{field_prefix}-chart-{chart_round}"
    figure = px.imshow(preview.pixels, binary_string=True)
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    figure.update_traces(hoverinfo="skip")
    x_edges, y_edges = preview.to_preview(image_mgr.CropRegion(*values))
    figure.add_shape(
        type="rect",
        x0=x_edges[0],
        x1=x_edges[1],
        y0=y_edges[0],
        y1=y_edges[1],
        line={"color": REGION_OUTLINE_COLOR, "width": REGION_OUTLINE_WIDTH},
    )
    figure.update_layout(height=REGION_CHART_HEIGHT, margin={"l": 0, "r": 0, "t": 0, "b": 0})
    st.plotly_chart(
        figure,
        theme="streamlit",
        key=chart_key,
        on_select=functools.partial(_apply_box_selection, field_prefix, chart_key, preview, shape),
        alt="Obraz do zaznaczenia prostokątnego obszaru",
        selection_mode="box",
        config={"editSelection": False, "displaylogo": False},
    )


def _render_image_cell(cell: ImageCell) -> None:
    if cell.panel is not None:
        cell.panel()
    elif cell.placeholder:
        st.info(cell.placeholder)
    elif cell.available:
        st.image(str(cell.image) if isinstance(cell.image, Path) else cell.image, width="stretch", alt=cell.role)
    else:
        st.caption("Brak obrazu")
    st.caption(cell.role, help=cell.help_text)
    if cell.scale_max is not None:
        difference_scale(cell.scale_max)


@functools.cache
@functools.cache
def colorscale_palette(colorscale: str) -> np.ndarray:
    """Tablica 256 barw RGB ``uint8`` percepcyjnej skali ``colorscale`` (Plotly)."""
    colors = plotly.colors.sample_colorscale(colorscale, DIFFERENCE_LEVELS)
    return np.array([plotly.colors.unlabel_rgb(color) for color in colors]).round().astype(np.uint8)


@functools.cache
def colorscale_bar(colorscale: str) -> np.ndarray:
    """Poziomy pasek gradientu skali ``colorscale`` (``DIFFERENCE_SCALE_BAR_HEIGHT × 256 × 3`` ``uint8``)."""
    return np.repeat(colorscale_palette(colorscale)[np.newaxis], DIFFERENCE_SCALE_BAR_HEIGHT, axis=0)


def _difference_palette() -> np.ndarray:
    return colorscale_palette(DIFFERENCE_COLOR_SCALE)


@functools.cache
def _difference_scale_bar() -> np.ndarray:
    return colorscale_bar(DIFFERENCE_COLOR_SCALE)


def _colorize_difference(difference: np.ndarray, zmax: int) -> np.ndarray:
    """Indeks tablicy barw: wartość mapy znormalizowana do ``zmax`` (0 → pierwsza barwa, ``zmax`` → ostatnia)."""
    return _difference_palette()[(difference.astype(np.uint32) * (DIFFERENCE_LEVELS - 1)) // zmax]


def _logo_import_preview(pending: Sequence[Path]) -> None:
    st.caption("Logo trafia na listę plików logo bez zmiany rozmiaru.")
    for column, source in zip(st.columns(min(len(pending), GRID_COLUMNS)), pending[:GRID_COLUMNS]):
        with column:
            st.image(
                _original_image(str(source), source.stat().st_mtime_ns),
                width="stretch",
                alt=f"{ROLE_REFERENCE_MARK}: {source.name}",
            )
            role_caption(ROLE_REFERENCE_MARK, source)
    if len(pending) > GRID_COLUMNS:
        st.caption(f"Podgląd {GRID_COLUMNS} z {len(pending)} plików.")
    with st.expander("Szczegóły"):
        st.markdown(
            "\n".join(
                f"- `{display_path(source)}` → `{display_path(storage_mgr.import_target(source, logo=True))}`"
                for source in pending
            )
        )


def _folder_import_preview(contents: storage_mgr.FolderContents) -> None:
    images = contents.images
    st.markdown(
        f"Folder `{display_path(contents.source)}` → `{display_path(contents.target)}/`: obrazów `{len(images)}`, "
        "każdy sprowadzany do 512x512 jako kadr środkowy całego obrazu."
    )
    if contents.target.exists():
        st.warning("Folder docelowy już istnieje i zostanie zastąpiony w całości.")
    skipped = contents.describe_skipped()
    if skipped:
        st.caption(f"Pominięto {skipped}.")
    previews = images[:FOLDER_PREVIEW_IMAGES]
    for start in range(0, len(previews), FOLDER_PREVIEW_COLUMNS):
        row = previews[start : start + FOLDER_PREVIEW_COLUMNS]
        for column, source in zip(st.columns(FOLDER_PREVIEW_COLUMNS), row):
            with column:
                cover, description = _region_cover_preview(str(source), source.stat().st_mtime_ns, None)
                st.image(cover, width="stretch", alt=f"{ROLE_IMPORTED}: {source.name}")
                role_caption(ROLE_IMPORTED, source)
                st.caption(f"`{description}`")
    if len(images) > len(previews):
        st.caption(f"Podgląd {len(previews)} z {len(images)} obrazów.")
    listed = images[:LISTED_FOLDER_IMAGES_MAX]
    lines = [f"`{source.name}` → `{display_path(contents.target / source.stem)}.png`" for source in listed]
    if len(images) > len(listed):
        lines.append(f"… i {len(images) - len(listed)} kolejnych obrazów")
    details(lines)


def _apply_box_selection(
    field_prefix: str, chart_key: str, preview: image_mgr.Thumbnail, shape: tuple[int, int]
) -> None:
    boxes = st.session_state[chart_key]["selection"].get("box") or []
    if boxes:
        x_range, y_range = preview.to_original(boxes[-1]["x"], boxes[-1]["y"])
        region = attack_mgr.region_from_box(x_range, y_range, shape=shape)
        if region["width"] and region["height"]:
            _set_region_fields(field_prefix, tuple(region[name] for name in REGION_FIELDS))
    st.session_state[f"{field_prefix}-chart-round"] += 1


def _set_region_fields(field_prefix: str, values: RegionValues) -> None:
    for name, value in zip(REGION_FIELDS, values, strict=True):
        st.session_state[f"{field_prefix}-{name}"] = value


def _region_values(region: image_mgr.CropRegion) -> RegionValues:
    return (region.x, region.y, region.width, region.height)


def _chosen_region(values: RegionValues, shape: tuple[int, int]) -> image_mgr.CropRegion | None:
    """Obszar do importu; kadr środkowy (``image_mgr.center_region``) → ``None``, czyli reguła jak w CLI bez ``--region``."""
    return None if values == _region_values(image_mgr.center_region(shape)) else image_mgr.CropRegion(*values)


def _clear_import(key: str) -> None:
    """Usuwa wybrane pliki i obszary; nowa generacja kluczy zeruje pola i zaznaczenie na wykresie."""
    st.session_state.pop(f"{key}-pending", None)
    st.session_state.pop(f"{key}-regions", None)
    st.session_state[f"{key}-generation"] = st.session_state.get(f"{key}-generation", 0) + 1


@st.cache_data(show_spinner=False)
def _original_image(path: str, mtime_ns: int) -> np.ndarray:
    return image_mgr.load_original_rgb(path)


@st.cache_data(show_spinner=False, max_entries=IMPORT_CACHE_ENTRIES)
def _import_thumbnail(path: str, mtime_ns: int) -> tuple[image_mgr.Thumbnail, tuple[int, int]]:
    original = _original_image(path, mtime_ns)
    return image_mgr.thumbnail(original, REGION_PREVIEW_MAX_SIDE), original.shape[:2]


@st.cache_data(show_spinner=False, max_entries=IMPORT_CACHE_ENTRIES)
def _region_cover_preview(
    path: str, mtime_ns: int, region: image_mgr.CropRegion | None
) -> tuple[np.ndarray, str]:
    original = _original_image(path, mtime_ns)
    return image_mgr.to_cover(original, region), image_mgr.cover_operation(original.shape, region).describe()


@st.cache_data(show_spinner=False)
def _difference_map(reference: str, reference_mtime_ns: int, compared: str, compared_mtime_ns: int) -> np.ndarray:
    return metrics.difference_map(image_mgr.load_image(reference), image_mgr.load_image(compared))


@st.cache_data(show_spinner=False)
def _difference_image(
    reference: str, reference_mtime_ns: int, compared: str, compared_mtime_ns: int, zmax: int | None = None
) -> tuple[np.ndarray, int]:
    difference = _difference_map(reference, reference_mtime_ns, compared, compared_mtime_ns)
    scale = max(zmax or 1, int(difference.max()))
    return _colorize_difference(difference, scale), scale


@st.cache_data(show_spinner=False)
def _embedding_quality(cover: str, cover_mtime_ns: int, embedded: str, embedded_mtime_ns: int) -> tuple[float, float]:
    cover_image = image_mgr.load_image(cover)
    embedded_image = image_mgr.load_image(embedded)
    return metrics.psnr(cover_image, embedded_image), metrics.ssim(cover_image, embedded_image)


@st.cache_data(show_spinner=False)
def _reference_mark(
    payload_json: str, profile_name: str, image_name: str, logo_mtime_ns: int, size: int | None = MARK_DISPLAY_SIZE
) -> np.ndarray:
    """Znak wzorcowy buforowany po ładunku manifestu, profilu, obrazie, mtime logo i rozmiarze (``None`` – rzeczywisty)."""
    manifest = {"payload": json.loads(payload_json), "profile": profile_name}
    raw = report_mgr.reference_logo(manifest, image_name)
    return raw if size is None else enlarge_logo(raw, size)


@st.cache_data(show_spinner=False)
def _payload_logo(path: str, mtime_ns: int, profile_name: str) -> np.ndarray:
    profile = payload_mgr.get_profile(profile_name)
    bits = payload_mgr.logo_to_bits(payload_mgr.load_logo(path), profile)
    return enlarge_logo(payload_mgr.bits_to_logo(bits, profile))


@st.cache_data(show_spinner=False)
def _session_logo(path: str, mtime_ns: int, size: int | None) -> np.ndarray:
    raw = payload_mgr.load_logo(path)
    return raw if size is None else enlarge_logo(raw, size)


@st.cache_data(show_spinner=False)
def _source_image(path: str, mtime_ns: int) -> np.ndarray:
    return image_mgr.load_image(path)


@st.cache_data(show_spinner=False)
def _cover_description(path: str, mtime_ns: int) -> str:
    return image_mgr.cover_operation(image_mgr.load_original_rgb(path).shape).describe()


@st.cache_data(show_spinner=False, max_entries=RESULTS_CACHE_ENTRIES)
def _session_results(session: str, mtime_ns: int) -> pd.DataFrame:
    return storage_mgr.read_results(Path(session))


@st.cache_data(show_spinner=False, max_entries=RESULTS_CACHE_ENTRIES)
def _session_summary(session: str, mtime_ns: int) -> pd.DataFrame:
    return metrics.summarize_results(_session_results(session, mtime_ns))


@st.cache_data(show_spinner=False, max_entries=RESULTS_CACHE_ENTRIES)
def _session_signature_results(session: str, mtime_ns: int) -> pd.DataFrame:
    return storage_mgr.read_signature_results(Path(session))


@st.cache_data(show_spinner=False, max_entries=RESULTS_CACHE_ENTRIES)
def _signature_capacities(session: str, mtime_ns: int) -> dict[tuple[str, ...], int]:
    rows = _session_signature_results(session, mtime_ns)
    marked = rows[rows["marked"].map(storage_mgr.as_bool)] if not rows.empty else rows
    return {signature_row_key(row): int(row["capacity_bits"]) for row in marked.to_dict(orient="records")}


@st.cache_data(show_spinner=False)
def _session_signature_readout(
    path: str, mtime_ns: int, payload_json: str, profile_name: str, capacity: int | None
) -> report_mgr.SignatureReadout | None:
    manifest = {"payload": json.loads(payload_json), "profile": profile_name}
    return report_mgr.signature_readout(Path(path), manifest, capacity)


def _strip_text_state(key: str) -> None:
    """Funkcja zwrotna pola tekstu podpisu: obcięcie białych znaków na brzegach przed przebiegiem skryptu."""
    value = st.session_state.get(key)
    if isinstance(value, str):
        st.session_state[key] = payload_mgr.clean_signature_text(value)


def cascade_grid(
    key_prefix: str,
    entries: Sequence[AttackEntry],
    grid: DeltaGenerator,
    editable: bool,
    *,
    allow_ranges: bool = True,
    min_range_values: int = RANGE_MIN_VALID_VALUES,
    warn_dense: bool = True,
    columns: int = ATTACK_GRID_COLUMNS,
) -> AttackChoice:
    """Siatka kafelków listy kaskad: ``columns`` kolumn w ``grid``, od lewej do prawej.

    Każdy kafelek ataku jednoetapowego może mieć własny, niezależny zakres parametru (gdy ``allow_ranges=True``);
    chip kroku i tag zakresu aktualizują się w tym samym przebiegu co pola ``start``, ``stop``, ``step``.
    """
    active_ranges: list[AttackRange] = []
    numbered = list(enumerate(entries, start=1))
    with grid:
        for start in range(0, len(numbered), columns):
            row = numbered[start : start + columns]
            for column, (number, entry) in zip(st.columns(columns), row):
                with column:
                    active = _render_cascade_entry(
                        key_prefix,
                        number,
                        entry,
                        editable,
                        allow_ranges=allow_ranges,
                        min_range_values=min_range_values,
                        warn_dense=warn_dense,
                    )
                    if active is not None:
                        active_ranges.append(active)
    return AttackChoice(list(entries), tuple(active_ranges))


def range_badge(attack_range: AttackRange) -> Badge:
    """Tag pozycji objętej zakresem: liczba wariantów z walidacji i wartości w dymku."""
    target = attack_range.target
    domain = f"{target.attack}.{target.param}"
    validation = attack_range.validation
    if not validation.valid:
        return (f"Zakres {domain} · błędny", RANGE_BADGE_ERROR_COLOR, plain_text(validation.error or ""))
    listed = ", ".join(format_value(value) for value in validation.values)
    return (
        f"Zakres {domain} · {validation.count} wariantów",
        RANGE_BADGE_COLOR,
        f"Silnik wykona tę pozycję jako {validation.count} osobnych ataków: {target.param} = {listed}. "
        "W statystyce równego ważenia warianty tworzą jedną kategorię ataku.",
    )


def _render_cascade_entry(
    key_prefix: str,
    number: int,
    entry: AttackEntry,
    editable: bool,
    *,
    allow_ranges: bool,
    min_range_values: int = RANGE_MIN_VALID_VALUES,
    warn_dense: bool = True,
) -> AttackRange | None:
    """Kafelek pozycji listy kaskad: nagłówek, chipy kroków, sekcja zakresu, a na dole przyciski 2+1.

    Tag zakresu i chip kroku leżą nad polami zakresu, choć powstają po nich (slot ``header_slot``), bo pokazują
    bieżące wartości pól. ``st.space("stretch")`` przypina przyciski do dołu kafelka, więc wiersze „Edytuj | Usuń”
    i „Dodaj krok” sąsiednich kafelków (``fill_row``) leżą na jednej linii. W kaskadzie para „Edytuj | Usuń”
    zostaje pod chipem swojego kroku, a na dole leży „Dodaj krok”.
    """
    cascade = entry.steps
    single_step = len(cascade) == 1
    kind = "atak" if single_step else f"kaskada, {len(cascade)} kroki wykonywane po kolei"
    with tile(TILE_NEUTRAL, f"{key_prefix}-cascade-{entry.cascade_id}", fill_row=True):
        st.markdown(f"**{number}.** {kind}")
        header_slot = st.container()
        active_range = (
            _attack_entry_range_controls(entry, number, min_values=min_range_values, warn_dense=warn_dense)
            if allow_ranges and single_step
            else None
        )
        with header_slot:
            if active_range is not None:
                badge_row([range_badge(active_range)])
            for position, (name, params) in enumerate(cascade):
                display_params = (
                    {**params, active_range.target.param: active_range.text}
                    if active_range is not None and position == 0
                    else params
                )
                st.badge(
                    f"{position + 1}. {step_chip(name, display_params)}",
                    color="gray",
                    help=attack_params_help(name, display_params),
                )
                if not single_step:
                    _step_buttons(key_prefix, entry.cascade_id, position, editable)
        st.space("stretch")
        if single_step:
            _step_buttons(key_prefix, entry.cascade_id, 0, editable)
        st.button(
            "Dodaj krok",
            key=f"{key_prefix}-add-step-{entry.cascade_id}",
            type="secondary",
            width="stretch",
            disabled=not editable,
            on_click=_open_step_editor,
            args=(key_prefix, entry.cascade_id, None),
        )
    return active_range


def _step_buttons(key_prefix: str, cascade_id: int, position: int, editable: bool) -> None:
    """Wiersz 1 symetrii 2+1: „Edytuj” i czerwony „Usuń” kroku, równe połowy szerokości bez zawijania."""
    with st.container(horizontal=True, wrap=False, vertical_alignment="center"):
        st.button(
            "Edytuj",
            key=f"{key_prefix}-edit-{cascade_id}-{position}",
            type="secondary",
            width="stretch",
            disabled=not editable,
            on_click=_open_step_editor,
            args=(key_prefix, cascade_id, position),
        )
        st.button(
            "Usuń",
            key=danger_key(f"{key_prefix}-remove-{cascade_id}-{position}"),
            type="secondary",
            width="stretch",
            on_click=_remove_step,
            args=(key_prefix, cascade_id, position),
        )


def _close_step_editor() -> None:
    """Zamknięcie edytora kroku: zatwierdzenie, „Anuluj” albo kliknięcie poza oknem (``on_dismiss``)."""
    st.session_state.pop(ATTACK_EDITOR_KEY, None)


@st.dialog("Krok ataku", width="large", on_dismiss=_close_step_editor)
def _step_editor(target: StepEditorTarget, preview: PreviewSource) -> None:
    """Edytor kroku ataku: wybór ataku, kontrolki parametrów i podgląd kroku w RAM.

    Obrazem źródłowym kroku jest plik ``preview`` po krokach poprzedzających edytowany krok
    (``attack_mgr.cascade_steps``). Kontrolki leżą poza ``st.form`` (wyjątek od formularzy akcji):
    zmieniają wyłącznie podgląd, a edytor nie wywołuje silnika i nie zapisuje plików.
    """
    entries = _attack_entries(target.prefix)
    entry_index = _attack_entry_index(entries, target.cascade_id) if target.cascade_id is not None else None
    if target.cascade_id is not None and entry_index is None:
        _close_step_editor()
        return
    cascade = entries[entry_index].steps if entry_index is not None else []
    position = len(cascade) if target.step is None else target.step
    prior = cascade[:position]
    initial_name, initial_params = cascade[target.step] if target.step is not None else (DEFAULT_EDITOR_ATTACK, {})
    key = f"{ATTACK_EDITOR_KEY}-{target.generation}"
    st.caption(
        f"{_editor_title(target, position, (entry_index or 0) + 1)} · "
        "podgląd bez zapisu do sesji."
    )
    names = attack_mgr.attack_names()
    name = st.selectbox("Atak", names, index=names.index(initial_name), key=f"{key}-attack")
    values = attack_mgr.resolve_params(name, initial_params if name == initial_name else None)
    source_role = step_role(position, prior[-1][0]) if prior else preview.role
    result_role = step_role(position + 1, name)
    prior_json = storage_mgr.canonical_json(prior)

    valid = False
    with input_errors():
        mtime_ns = preview.path.stat().st_mtime_ns
        source = _cascade_chain(str(preview.path), mtime_ns, prior_json)[-1]
        params = _step_param_controls(name, values, f"{key}-{name}", source, PreviewSource(preview.path, source_role))
        attacked, difference, zmax = _step_preview(
            str(preview.path), mtime_ns, prior_json, name, storage_mgr.canonical_json(params)
        )
        help_text = f"Podgląd w RAM: {display_path(preview.path)}"
        image_row(
            [
                ImageCell(TILE_INPUT, source_role, source, help_text),
                ImageCell(TILE_RESULT, result_role, attacked, help_text),
                ImageCell(TILE_NEUTRAL, f"Mapa różnic: {source_role} → {result_role}", difference, help_text, zmax),
            ],
            key=f"{key}-preview",
        )
        valid = True
    confirm, cancel = confirm_cancel_buttons(key, "Zatwierdź krok", valid)
    if confirm and valid:
        with input_errors():
            _store_step(target, (name, attack_mgr.resolve_params(name, params)))
            _close_step_editor()
            st.rerun()
    if cancel:
        _close_step_editor()
        st.rerun()


def _editor_title(target: StepEditorTarget, position: int, number: int) -> str:
    if target.cascade_id is None:
        return "Nowy atak"
    action = "edycja kroku" if target.step is not None else "nowy krok"
    return f"Pozycja {number} listy, {action} {position + 1}"


def _step_param_controls(
    name: str, values: Mapping[str, Any], key: str, source: np.ndarray, source_info: PreviewSource
) -> dict[str, Any]:
    if name == CROP_ATTACK:
        return _cropping_controls(values, key, source, source_info)
    return {param: attack_param_control(name, param, value, f"{key}-{param}") for param, value in values.items()}


def _cropping_controls(
    values: Mapping[str, Any], key: str, source: np.ndarray, source_info: PreviewSource
) -> dict[str, Any]:
    """Parametry ``cropping``: fragment zaznaczony myszą (``region_selector``) albo wariant ``fraction``.

    Zaznaczenie przelicza ``attack_mgr.region_from_box`` na siatce 512x512; „Bez obszaru” daje
    ``width = height = 0``, czyli wariant ``fraction`` ataku ``cropping``.
    """
    current = tuple(int(values[field]) for field in REGION_FIELDS)
    has_region = current != EMPTY_REGION
    mode = st.segmented_control(
        "Obszar",
        CROP_MODES,
        default=CROP_MODE_REGION if has_region else CROP_MODE_FRACTION,
        required=True,
        help=CROP_MODE_HELP,
        key=f"{key}-mode",
    )
    oracle_resync = attack_param_control(CROP_ATTACK, CROP_RESYNC_PARAM, bool(values[CROP_RESYNC_PARAM]), f"{key}-{CROP_RESYNC_PARAM}")
    if mode == CROP_MODE_FRACTION:
        fraction = attack_param_control(CROP_ATTACK, CROP_FRACTION_PARAM, values[CROP_FRACTION_PARAM], f"{key}-fraction")
        region = EMPTY_REGION
    else:
        fraction = values[CROP_FRACTION_PARAM]
        region = region_selector(
            image_mgr.thumbnail(source, REGION_PREVIEW_MAX_SIDE),
            source.shape[:2],
            f"{key}-region",
            source_info.role,
            source_info.path,
            initial=current if has_region else FULL_REGION,
            reset_values=FULL_REGION,
            reset_label="Cały obraz",
            field_texts={field: attack_param_texts(CROP_ATTACK, field) for field in REGION_FIELDS},
        )
    return {
        **dict(zip(REGION_FIELDS, region, strict=True)),
        CROP_RESYNC_PARAM: oracle_resync,
        CROP_FRACTION_PARAM: fraction,
    }


def _cropping_uses_region(params: Mapping[str, Any]) -> bool:
    """Czy krok ``cropping`` pracuje w trybie zaznaczonego obszaru (``width > 0`` i ``height > 0``)."""
    return int(params.get("width", 0)) > 0 and int(params.get("height", 0)) > 0


def _attack_list_key(key_prefix: str) -> str:
    return f"{key_prefix}-{ATTACK_LIST_SUFFIX}"


def _attack_next_id_key(key_prefix: str) -> str:
    return f"{key_prefix}-{ATTACK_LIST_NEXT_ID_SUFFIX}"


def _attack_entries(key_prefix: str, default: Sequence[AttackCascade] = ()) -> list[AttackEntry]:
    """Pozycje listy ataków ze stałymi identyfikatorami ``cascade_id`` (migruje ewentualną surową listę kaskad)."""
    list_key = _attack_list_key(key_prefix)
    next_key = _attack_next_id_key(key_prefix)
    if list_key not in st.session_state:
        entries = [
            AttackEntry(cascade_id, [(name, dict(params)) for name, params in cascade])
            for cascade_id, cascade in enumerate(default, start=1)
        ]
        st.session_state[list_key] = entries
        st.session_state[next_key] = len(entries) + 1
        return list(entries)
    raw = st.session_state[list_key]
    if raw and not isinstance(raw[0], AttackEntry):
        migrated = [
            AttackEntry(cascade_id, [(name, dict(params)) for name, params in cascade])
            for cascade_id, cascade in enumerate(raw, start=1)
        ]
        st.session_state[list_key] = migrated
        st.session_state[next_key] = max(int(st.session_state.get(next_key, 1)), len(migrated) + 1)
        return list(migrated)
    st.session_state.setdefault(next_key, max((entry.cascade_id for entry in raw), default=0) + 1)
    return list(raw)


def _attack_entry_index(entries: Sequence[AttackEntry], cascade_id: int) -> int | None:
    return next((index for index, entry in enumerate(entries) if entry.cascade_id == cascade_id), None)


def _forget_attack_range_keys(cascade_id: int) -> None:
    _forget_keys((f"{_range_key(CONFIG_ATTACK_RANGE_KEY, cascade_id)}{KEY_SEPARATOR}",))


def _open_step_editor(key_prefix: str, cascade_id: int | None, step: int | None) -> None:
    generation = st.session_state.get(ATTACK_EDITOR_GENERATION_KEY, 0) + 1
    st.session_state[ATTACK_EDITOR_GENERATION_KEY] = generation
    st.session_state[ATTACK_EDITOR_KEY] = StepEditorTarget(key_prefix, cascade_id, step, generation)


def _store_step(target: StepEditorTarget, step: tuple[str, dict[str, Any]]) -> None:
    entries = _attack_entries(target.prefix)
    list_key = _attack_list_key(target.prefix)
    next_key = _attack_next_id_key(target.prefix)
    if target.cascade_id is None:
        cascade_id = int(st.session_state.get(next_key, max((e.cascade_id for e in entries), default=0) + 1))
        entries.append(AttackEntry(cascade_id, [step]))
        st.session_state[next_key] = cascade_id + 1
    else:
        index = _attack_entry_index(entries, target.cascade_id)
        if index is None:
            return
        entry = entries[index]
        steps = list(entry.steps)
        if target.step is None:
            steps.append(step)
            # Kaskady wielokrokowe nie obsługują przełącznika zakresu GUI.
            _forget_attack_range_keys(entry.cascade_id)
        else:
            old_name = steps[target.step][0]
            steps[target.step] = step
            if len(steps) == 1 and old_name != step[0]:
                _forget_attack_range_keys(entry.cascade_id)
        entries[index] = AttackEntry(entry.cascade_id, steps)
    st.session_state[list_key] = entries


def _remove_step(key_prefix: str, cascade_id: int, step: int) -> None:
    entries = _attack_entries(key_prefix)
    index = _attack_entry_index(entries, cascade_id)
    if index is None:
        return
    entry = entries[index]
    steps = list(entry.steps)
    del steps[step]
    if steps:
        entries[index] = AttackEntry(entry.cascade_id, steps)
    else:
        del entries[index]
        _forget_attack_range_keys(cascade_id)
    st.session_state[_attack_list_key(key_prefix)] = entries


def _decimal_places(value: Decimal) -> int:
    normalized = value.normalize()
    exponent = normalized.as_tuple().exponent
    return max(0, -int(exponent)) if isinstance(exponent, int) else 0


def _default_range(
    low: float,
    high: float,
    is_int: bool,
    step_unit: float,
    decimals: int,
    default: int | float | None = None,
    *,
    odd_only: bool = False,
) -> tuple[int | float, int | float, int | float]:
    """Domyślny zakres ``min..max`` z krokiem dającym ``RANGE_DEFAULT_POINTS`` (10) równomiernie rozłożonych punktów."""
    del default
    start_d = Decimal(str(low))
    stop_d = Decimal(str(high))
    if odd_only:
        if int(start_d) % 2 == 0:
            start_d += 1
        if int(stop_d) % 2 == 0:
            stop_d -= 1
    span_d = stop_d - start_d
    unit_d = Decimal(KERNEL_STEP if odd_only else (1 if is_int else str(step_unit)))
    if span_d <= unit_d:
        step_d = unit_d
    else:
        raw_step = span_d / Decimal(RANGE_DEFAULT_POINTS - 1)
        lower_units = max(1, int(raw_step // unit_d))
        candidates = [lower_units * unit_d]
        upper_step = (lower_units + 1) * unit_d
        if upper_step <= span_d:
            candidates.append(upper_step)
        step_d = min(
            candidates,
            key=lambda step: (
                abs((int(span_d // step) + 1) - RANGE_DEFAULT_POINTS),
                int(span_d // step) + 1 > RANGE_DEFAULT_POINTS,
            ),
        )
    if is_int:
        return int(start_d), int(stop_d), int(step_d)
    return round(float(start_d), decimals), round(float(stop_d), decimals), round(float(step_d), decimals)


def _attack_range_domain(target: RangeTarget) -> tuple[float, int, tuple[int | float, int | float, int | float]]:
    """Krok kontrolki, precyzja i domyślny zakres ``min..max`` (10 punktów) parametru ataku."""
    odd_only = target.param in attack_mgr.ODD_PARAMS
    if target.is_int:
        step_unit = float(KERNEL_STEP if odd_only else 1)
        decimals = 0
    else:
        float_spec = adaptive_float_spec(target.low, target.high, float(target.default) if target.default is not None else None)
        step_unit = float_spec.step
        decimals = float_spec.decimals
    defaults = _default_range(
        target.low, target.high, target.is_int, step_unit, decimals, target.default, odd_only=odd_only
    )
    return step_unit, decimals, defaults


def _range_bounds_inputs(
    domain: str,
    low: float,
    high: float,
    is_int: bool,
    step_unit: float,
    decimals: int,
    defaults: tuple[int | float, int | float, int | float],
    key_prefix: str,
    *,
    odd_only: bool = False,
) -> str:
    """Pola ``start``, ``stop`` (wiersz 1, 2 kolumny) i ``step`` (wiersz 2, pełna szerokość kafelka)."""
    cast = int if is_int else float
    unit = cast(KERNEL_STEP if odd_only else (1 if is_int else step_unit))
    step_min = cast(KERNEL_STEP if odd_only else unit)
    bounds = {
        "start": (cast(low), cast(high)),
        "stop": (cast(low), cast(high)),
        "step": (step_min, max(cast(high - low), step_min)),
    }
    domain_help = f"Dziedzina {domain}: {format_value(cast(low))} … {format_value(cast(high))}."
    fmt = None if is_int else f"%.{decimals}f"

    def render_field(name: str, default: int | float) -> int | float:
        minimum, maximum = bounds[name]
        key = _param_key(key_prefix, name)
        _seed(key, cast(default))
        return st.number_input(
            name,
            min_value=minimum,
            max_value=maximum,
            step=unit,
            format=fmt,
            help=f"{RANGE_BOUND_HELP[name]} {domain_help}",
            key=key,
        )

    start_col, stop_col = st.columns(2)
    with start_col:
        start_val = render_field("start", defaults[0])
    with stop_col:
        stop_val = render_field("stop", defaults[1])
    step_val = render_field("step", defaults[2])
    return _range_text((start_val, stop_val, step_val), is_int, decimals)


def _render_range_feedback(
    param_label: str,
    text: str,
    validation: RangeValidation,
    *,
    cli_hint: str | None = None,
    warn_dense: bool = True,
) -> None:
    """Walidacja na żywo pod polami ``start``, ``stop``, ``step``: lista wartości albo komunikat błędu."""
    if not validation.valid:
        badge_row([("Zakres błędny", RANGE_BADGE_ERROR_COLOR, validation.error)])
        st.caption(f":red[{validation.error}]")
        return
    preview = format_range_values(validation.values)
    hint = f" · {cli_hint}" if cli_hint else ""
    st.caption(f"`{param_label}={text}` · `{validation.count}` wartości: `{preview}`{hint}")
    if validation.count > RANGE_READABILITY_WARNING_MAX:
        if warn_dense:
            st.warning(
                f"Zakres ma {validation.count} wartości (> {RANGE_READABILITY_WARNING_MAX}) – "
                "wykresy mogą stracić czytelność."
            )
        else:
            st.caption(f":orange[Gęsty zakres (> {RANGE_READABILITY_WARNING_MAX} wartości) – szczegóły nad przyciskiem uruchomienia.]")


def _range_text(values: Sequence[int | float], is_int: bool, decimals: int) -> str:
    """Tekst zakresu ``start..stop..step`` w składni opcji CLI (``float`` z ``decimals`` miejscami)."""
    if is_int:
        return engine.RANGE_SEPARATOR.join(str(int(value)) for value in values)
    return engine.RANGE_SEPARATOR.join(f"{round(float(value), decimals):.{decimals}f}" for value in values)


def _stored_range_text(
    key_prefix: str, is_int: bool, decimals: int, defaults: tuple[int | float, int | float, int | float]
) -> str:
    """Tekst zakresu z wartości pól ``start``, ``stop``, ``step`` w stanie (odpowiednik ``_range_bounds_inputs``)."""
    values = [_stored(_param_key(key_prefix, name), default) for name, default in zip(RANGE_BOUNDS, defaults, strict=True)]
    return _range_text(values, is_int, decimals)


@st.cache_data(show_spinner=False, max_entries=ATTACK_PREVIEW_CACHE_ENTRIES)
def _cascade_chain(path: str, mtime_ns: int, cascade_json: str) -> list[np.ndarray]:
    image = image_mgr.load_image(path)
    cascade = [(name, params) for name, params in json.loads(cascade_json)]
    return [image, *attack_mgr.cascade_steps(image, cascade)] if cascade else [image]


@st.cache_data(show_spinner=False, max_entries=ATTACK_PREVIEW_CACHE_ENTRIES)
def _step_preview(
    path: str, mtime_ns: int, prior_json: str, name: str, params_json: str
) -> tuple[np.ndarray, np.ndarray, int]:
    """Obraz po kroku (``attack_mgr.apply_attack``) i mapa ``metrics.difference_map`` pary w barwach skali."""
    source = _cascade_chain(path, mtime_ns, prior_json)[-1]
    attacked = attack_mgr.apply_attack(source, name, json.loads(params_json))
    difference = metrics.difference_map(source, attacked)
    zmax = max(int(difference.max()), 1)
    return attacked, _colorize_difference(difference, zmax), zmax


def _optional(value: Any, cast: type) -> Any:
    return None if value is None else cast(value)


def _is_float_slider(spec: Mapping[str, Any]) -> bool:
    return spec["type"] == "float" and spec.get("min") is not None and spec.get("max") is not None


def _param_value(spec: Mapping[str, Any], value: Any) -> Any:
    """Wartość kontrolki tak, jak trafia do ``params``.

    Suwak/pole ``float`` jest zaokrąglane do precyzji kroku adaptacyjnego, aby w ``params``
    nie trafiał błąd reprezentacji binarnej (np. 0.30000000000000004).
    """
    if _is_float_slider(spec):
        decimals = adaptive_float_spec(float(spec["min"]), float(spec["max"]), float(spec["default"])).decimals
        return round(float(value), decimals)
    return value


def _state_params(info: engine.PluginInfo, key_prefix: str) -> dict[str, Any]:
    """Komplet ``params`` z wartości kontrolek w ``st.session_state`` (odpowiednik ``plugin_params_controls``)."""
    return {
        name: _param_value(spec, _stored(_param_key(key_prefix, name), spec["default"]))
        if name in info.tunable_params
        else spec["default"]
        for name, spec in info.config["params"].items()
    }


def _param_key(key_prefix: str, name: str) -> str:
    """Klucz kontrolki parametru: ``<prefiks>-<nazwa>`` – parametr wtyczki albo pole ``start``/``stop``/``step`` zakresu.

    Pierwszy z pary pomocników kluczy stanu: używają go kontrolki (``plugin_params_controls``,
    ``_range_bounds_inputs``) i odczyt stanu (``_state_params``, ``_stored_range_text``).
    """
    return f"{key_prefix}{KEY_SEPARATOR}{name}"


def _range_key(base: str, *parts: object) -> str:
    """Klucz kontrolki zakresu ``<base>-<część>-…`` – drugi z pary pomocników kluczy stanu.

    Dla zakresu pozycji ataku: ``_range_key(CONFIG_ATTACK_RANGE_KEY, cascade_id, RANGE_ENABLED)``,
    ``RANGE_TARGET`` oraz ``_range_key(CONFIG_ATTACK_RANGE_KEY, RangeTarget.key)``. Dla zakresu wpisu
    algorytmu: ``_range_key(CONFIG_PLUGIN_RANGE_KEY, id wpisu, RANGE_ENABLED)``, ``RANGE_TARGET`` oraz
    ``_range_key(CONFIG_PLUGIN_RANGE_KEY, id wpisu, wtyczka, parametr)`` (prefiks pól ``start``, ``stop``,
    ``step`` w ``_param_key``). Te same wywołania mają kontrolki zakresu i ``_state_plugin_requests`` /
    ``_state_attacks``.
    """
    return KEY_SEPARATOR.join(str(part) for part in (base, *parts))


def _seed(key: str, default: Any) -> None:
    """Wartość początkowa kontrolki wpisana do stanu przed jej utworzeniem; kontrolka powstaje bez ``value``/``index``.

    Streamlit 1.67 ostrzega, gdy kontrolka ma wartość domyślną i jednocześnie wartość ustawioną
    przez Session State API. Klucz konfiguracji wspólnej (``config-*``) trafia do rejestru
    utrwalanego przez ``persist_configuration``.
    """
    if key not in st.session_state:
        st.session_state[key] = default
    if key.startswith(f"{CONFIG_PREFIX}-"):
        st.session_state.setdefault(CONFIG_REGISTRY_KEY, set()).add(key)


def _stored(key: str, default: Any) -> Any:
    return st.session_state.get(key, default)


def _forget_keys(prefixes: tuple[str, ...]) -> None:
    """Usuwa z rejestru i ze stanu klucze konfiguracji wspólnej o podanych prefiksach (np. kontrolki usuniętego wpisu)."""
    registry: set[str] = st.session_state.get(CONFIG_REGISTRY_KEY, set())
    for key in [key for key in registry if key.startswith(prefixes)]:
        registry.discard(key)
        st.session_state.pop(key, None)


def _target_choice(
    label: str, targets: Mapping[str, Any], key: str, format_func: Callable[[str], str], help_text: str | None = None
) -> str:
    """Lista wyboru parametru zakresu; wybór, którego już nie ma (zmiana listy), wraca do pierwszej pozycji."""
    if st.session_state.get(key) not in targets:
        st.session_state.pop(key, None)
    _seed(key, next(iter(targets)))
    return st.selectbox(label, list(targets), format_func=format_func, help=help_text, key=key)


def _plugin_range_domain(
    spec: Mapping[str, Any],
) -> tuple[bool, float, int, tuple[int | float, int | float, int | float]]:
    """Typ, krok kontrolki, precyzja i domyślny zakres ``min..max`` (10 punktów) parametru wtyczki."""
    is_int = spec["type"] == "int"
    if is_int:
        step_unit = 1.0
        decimals = 0
    else:
        float_spec = adaptive_float_spec(float(spec["min"]), float(spec["max"]), float(spec["default"]))
        step_unit = float_spec.step
        decimals = float_spec.decimals
    defaults = _default_range(spec["min"], spec["max"], is_int, step_unit, decimals, spec["default"])
    return is_int, step_unit, decimals, defaults


def _entry_range_enabled_key(entry_id: int) -> str:
    return _range_key(CONFIG_PLUGIN_RANGE_KEY, entry_id, RANGE_ENABLED)


def _entry_range_target_key(entry_id: int) -> str:
    return _range_key(CONFIG_PLUGIN_RANGE_KEY, entry_id, RANGE_TARGET)


def _attack_range_enabled_key(cascade_id: int) -> str:
    return _range_key(CONFIG_ATTACK_RANGE_KEY, cascade_id, RANGE_ENABLED)


def _attack_range_target_key(cascade_id: int) -> str:
    return _range_key(CONFIG_ATTACK_RANGE_KEY, cascade_id, RANGE_TARGET)


def _attack_entry_range_controls(
    entry: AttackEntry,
    number: int,
    *,
    min_values: int = RANGE_MIN_VALID_VALUES,
    warn_dense: bool = True,
) -> AttackRange | None:
    """Niezależny przełącznik „Zakres parametru” w kafelku ataku jednoetapowego."""
    name, params = entry.steps[0]
    targets = step_range_targets(name, params, cascade_id=entry.cascade_id, number=number)
    if not targets:
        return None
    enabled_key = _attack_range_enabled_key(entry.cascade_id)
    _seed(enabled_key, False)
    enabled = st.checkbox(
        "Zakres parametru",
        key=enabled_key,
        help=(
            "Zastępuje parametr siły tego ataku zakresem start..stop..step; silnik wykona pozycję "
            "jako serię wariantów. Zakresy możesz włączać niezależnie na wielu atakach jednoetapowych."
        ),
    )
    if not enabled:
        return None
    by_param = {target.param: target for target in targets}
    if len(targets) > 1:
        chosen = _target_choice(
            "Parametr zakresu",
            by_param,
            _attack_range_target_key(entry.cascade_id),
            lambda param: attack_param_texts(name, param)[0],
        )
        target = by_param[chosen]
    else:
        target = targets[0]
        st.caption(f"Zakres: {attack_param_texts(name, target.param)[0]}")
    text, validation = attack_range_bounds_control(target, min_values=min_values, warn_dense=warn_dense)
    return AttackRange(target, text, validation)


def _entry_range_fields(
    entry: QueueEntry,
    number: int,
    info: engine.PluginInfo,
    range_params: Sequence[str],
    *,
    min_values: int = RANGE_MIN_VALID_VALUES,
    warn_dense: bool = True,
) -> tuple[dict[str, str], PluginRange | None]:
    """Wybór parametru oraz pola ``start``/``stop``/``step`` zakresu aktywnego wpisu algorytmu."""
    schema: Mapping[str, Mapping[str, Any]] = info.config["params"]
    if len(range_params) > 1:
        param = _target_choice(
            "Parametr zakresu",
            {name: name for name in range_params},
            _entry_range_target_key(entry.entry_id),
            lambda name: plugin_param_label(name, schema[name]),
        )
    else:
        param = range_params[0]
        st.caption(f"Zakres: {plugin_param_label(param, schema[param])}")
    text, validation = plugin_range_bounds_control(
        info, param, entry.entry_id, min_values=min_values, warn_dense=warn_dense
    )
    target = PluginRangeTarget(entry.entry_id, number, entry.plugin, param)
    return {param: text}, PluginRange(target, text, validation)


def _state_entry_range_target(entry: QueueEntry, number: int, info: engine.PluginInfo) -> PluginRangeTarget | None:
    if not _stored(_entry_range_enabled_key(entry.entry_id), False):
        return None
    range_params = plugin_range_params(info)
    if not range_params:
        return None
    chosen = _stored(_entry_range_target_key(entry.entry_id), range_params[0])
    param = chosen if chosen in range_params else range_params[0]
    return PluginRangeTarget(entry.entry_id, number, entry.plugin, param)


def _state_attack_range(entry: AttackEntry, number: int) -> AttackRange | None:
    if len(entry.steps) != 1 or not _stored(_attack_range_enabled_key(entry.cascade_id), False):
        return None
    name, params = entry.steps[0]
    targets = step_range_targets(name, params, cascade_id=entry.cascade_id, number=number)
    if not targets:
        return None
    by_param = {target.param: target for target in targets}
    chosen = _stored(_attack_range_target_key(entry.cascade_id), targets[0].param)
    target = by_param.get(chosen, targets[0])
    _, decimals, defaults = _attack_range_domain(target)
    bounds_key = _range_key(CONFIG_ATTACK_RANGE_KEY, target.key)
    text = _stored_range_text(bounds_key, target.is_int, decimals, defaults)
    validation = validate_range(
        text, is_int=target.is_int, low=target.low, high=target.high, odd_only=target.param in attack_mgr.ODD_PARAMS
    )
    return AttackRange(target, text, validation)


def _state_plugin_requests(
    plugins: Mapping[str, engine.PluginInfo], *, include_ranges: bool = True
) -> list[PluginRequest]:
    """Żądania wtyczek konfiguracji wspólnej ze stanu; przy ``include_ranges=False`` wyłącznie parametry stałe."""
    entries = [entry for entry in queue_entries(CONFIG_PREFIX) if entry.plugin in plugins]
    requests: list[PluginRequest] = []
    for number, entry in enumerate(entries, start=1):
        info = plugins[entry.plugin]
        params = _state_params(info, _entry_key_prefix(CONFIG_PREFIX, entry.entry_id))
        target = _state_entry_range_target(entry, number, info) if include_ranges else None
        if target is not None:
            is_int, _, decimals, defaults = _plugin_range_domain(info.config["params"][target.param])
            bounds_key = _range_key(CONFIG_PLUGIN_RANGE_KEY, entry.entry_id, info.key, target.param)
            params[target.param] = _stored_range_text(bounds_key, is_int, decimals, defaults)
        requests.append((entry.plugin, params))
    return requests


def _state_attacks(*, include_ranges: bool = True) -> list[AttackCascade]:
    """Kaskady konfiguracji wspólnej ze stanu; przy ``include_ranges=False`` wyłącznie parametry stałe."""
    entries = _attack_entries(CONFIG_PREFIX, default=default_attacks())
    cascades: list[AttackCascade] = []
    for number, entry in enumerate(entries, start=1):
        steps = [(name, dict(params)) for name, params in entry.steps]
        active = _state_attack_range(entry, number) if include_ranges else None
        if active is not None:
            name, params = steps[0]
            steps[0] = (name, {**params, active.target.param: active.text})
        cascades.append(steps)
    return cascades


def _session_result_locations(session: Path, has_results: bool, has_fpr: bool) -> str:
    results_text = display_path(storage_mgr.results_path(session))
    fpr_text = display_path(storage_mgr.fpr_results_path(session))
    if has_results and has_fpr:
        return f"{results_text} · {storage_mgr.FPR_RESULTS_NAME}"
    if has_fpr:
        return fpr_text
    return results_text


def session_details_expander(
    images: Sequence[str], requests: Sequence[PluginRequest], cascades: Sequence[AttackCascade]
) -> None:
    """Zwinięty panel pełnych list obrazów, wariantów algorytmów i ataków skróconych w podsumowaniu sesji."""
    with st.expander("Pełna lista parametrów sesji"):
        if images:
            st.markdown(f"**Obrazy ({len(images)})**")
            st.markdown(", ".join(f"`{name}`" for name in images))
        if requests:
            st.markdown(f"**Algorytmy ({len(requests)})**")
            lines = [
                f"- `#{number}` **{plugin_label(key)}**"
                + (f" – `{format_plugin_params(key, params)}`" if params else "")
                for number, (key, params) in enumerate(requests, start=1)
            ]
            st.markdown("\n".join(lines))
        if cascades:
            st.markdown(f"**Ataki i kaskady ({len(cascades)})**")
            st.markdown("\n".join(f"- `#{number}` `{cascade_label(cascade)}`" for number, cascade in enumerate(cascades, start=1)))


def _plugin_summary_badge(item: PluginSummaryItem) -> Badge:
    name = plugin_label(item.plugin)
    label = f"{name} ({item.params_text})" if item.params_text else name
    _, _, *plugin_help = plugin_chip(item.plugin)
    help_parts = [part for part in (plugin_help[0] if plugin_help else "", item.params_help) if part]
    return label, "blue", "\n\n".join(help_parts) if help_parts else None


def _all_finite_numbers(values: Sequence[Any]) -> bool:
    return bool(values) and all(
        isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(float(value)) for value in values
    )


def _deduplicate_values(values: Sequence[Any]) -> list[Any]:
    seen: set[str] = set()
    unique: list[Any] = []
    for value in values:
        marker = storage_mgr.canonical_json(value)
        if marker not in seen:
            seen.add(marker)
            unique.append(value)
    return unique


def _uniform_step(sorted_numbers: Sequence[int | float]) -> float | None:
    steps = [float(second) - float(first) for first, second in zip(sorted_numbers, sorted_numbers[1:])]
    first_step = steps[0]
    if first_step <= 0.0:
        return None
    if all(math.isclose(step, first_step, rel_tol=SUMMARY_STEP_REL_TOL, abs_tol=SUMMARY_STEP_ABS_TOL) for step in steps[1:]):
        return first_step
    return None


def _format_step(step: float, numbers: Sequence[int | float]) -> str:
    if all(isinstance(value, int) and not isinstance(value, bool) for value in numbers):
        return format_value(int(round(step)))
    return f"{step:.10g}"


def _varying_keys(param_sets: Sequence[Mapping[Any, Any]]) -> list[Any]:
    keys = list(dict.fromkeys(name for params in param_sets for name in params))
    return [name for name in keys if len({storage_mgr.canonical_json(params.get(name)) for params in param_sets}) > 1]


def _best_single_key_partition(
    items: Sequence[Mapping[Any, Any]], varying: Sequence[Any]
) -> list[list[Mapping[Any, Any]]] | None:
    """Dzieli listę słowników po stałych kluczach dla jednego zmiennego klucza, minimalizując liczbę grup."""
    best: list[list[Mapping[Any, Any]]] | None = None
    best_score: tuple[int, int] | None = None
    for candidate in varying:
        buckets: dict[str, list[Mapping[Any, Any]]] = {}
        for item in items:
            if candidate not in item:
                buckets = {}
                break
            fixed = {key: value for key, value in item.items() if key != candidate}
            buckets.setdefault(storage_mgr.canonical_json(list(sorted(fixed.items(), key=lambda pair: str(pair[0])))), []).append(item)
        if not buckets:
            continue
        groups = list(buckets.values())
        if len(groups) < len(items):
            singletons = sum(1 for group in groups if len(group) == 1)
            score = (len(groups), singletons)
            if best_score is None or score < best_score:
                best = groups
                best_score = score
    return best


def _summarize_single_plugin_variants(key: str, param_sets: Sequence[dict[str, Any]]) -> tuple[list[PluginSummaryItem], bool]:
    if len(param_sets) == 1:
        params = param_sets[0]
        return [PluginSummaryItem(key, format_plugin_params(key, params), plugin_params_help(key, params), 1)], False
    varying = _varying_keys(param_sets)
    if not varying:
        params = param_sets[0]
        base = format_plugin_params(key, params)
        text = f"{base} ({len(param_sets)}×)" if base else f"{len(param_sets)}×"
        return [PluginSummaryItem(key, text, plugin_params_help(key, params), len(param_sets))], True
    if len(varying) == 1 and all(varying[0] in params for params in param_sets):
        return [_format_plugin_sweep_item(key, param_sets, varying[0])], True
    partition = _best_single_key_partition(param_sets, varying)
    if partition is not None and len(partition) <= SUMMARY_SUBGROUP_MAX:
        sub_items: list[PluginSummaryItem] = []
        for group in partition:
            group_items, _ = _summarize_single_plugin_variants(key, [dict(entry) for entry in group])
            sub_items.extend(group_items)
        return sub_items, True
    if len(param_sets) <= 3:
        return [
            PluginSummaryItem(key, format_plugin_params(key, params), plugin_params_help(key, params), 1) for params in param_sets
        ], False
    summary_text = f"{len(param_sets)} wariantów ({PARAMS_DISPLAY_SEPARATOR.join(varying)})"
    return [PluginSummaryItem(key, summary_text, "", len(param_sets))], True


def _format_plugin_sweep_item(key: str, param_sets: Sequence[Mapping[str, Any]], swept_param: str) -> PluginSummaryItem:
    series = format_param_series([params[swept_param] for params in param_sets])
    reference = plugin_params(key, param_sets[0])
    ordered_parts = [f"{swept_param}={series}"]
    ordered_parts.extend(f"{name}={format_value(value)}" for name, value in reference.items() if name != swept_param)
    schema = _plugin_schema(key)
    help_rows: list[ParamHelpRow] = [
        (plugin_param_label(swept_param, schema.get(swept_param, {})), series, str(schema.get(swept_param, {}).get("description", "")))
    ]
    help_rows.extend(
        (plugin_param_label(name, schema.get(name, {})), value, str(schema.get(name, {}).get("description", "")))
        for name, value in reference.items()
        if name != swept_param
    )
    return PluginSummaryItem(key, PARAMS_DISPLAY_SEPARATOR.join(ordered_parts), params_help(help_rows), len(param_sets))


def _flatten_cascade_params(cascade: AttackCascade) -> dict[tuple[int, str], Any]:
    return {
        (step_index, param_name): value
        for step_index, (_, params) in enumerate(cascade)
        for param_name, value in params.items()
    }


def _summarize_attack_signature_group(signature: tuple[str, ...], group: Sequence[AttackCascade]) -> tuple[list[Badge], bool]:
    if len(group) == 1:
        return [attack_chip(group[0])], False
    flattened = [_flatten_cascade_params(cascade) for cascade in group]
    varying = _varying_keys(flattened)
    if not varying:
        base_label, color, *help_text = attack_chip(group[0])
        return [(f"{base_label} ({len(group)}×)", color, help_text[0] if help_text else None)], True
    if len(varying) == 1 and all(varying[0] in item for item in flattened):
        return [_format_attack_sweep_chip(signature, group, varying[0])], True
    partition = _best_single_key_partition(flattened, varying)
    if partition is not None and len(partition) <= SUMMARY_SUBGROUP_MAX:
        # Odtwarzamy odpowiadające podgrupy kaskad po ich spłaszczonych kluczach.
        by_flat: dict[str, list[AttackCascade]] = {}
        for cascade, flat in zip(group, flattened, strict=True):
            by_flat.setdefault(storage_mgr.canonical_json(list(sorted(flat.items(), key=lambda pair: str(pair[0])))), []).append(cascade)
        chips: list[Badge] = []
        for flat_group in partition:
            sub_cascades: list[AttackCascade] = []
            for flat_item in flat_group:
                key = storage_mgr.canonical_json(list(sorted(flat_item.items(), key=lambda pair: str(pair[0]))))
                if by_flat.get(key):
                    sub_cascades.append(by_flat[key].pop(0))
            sub_chips, _ = _summarize_attack_signature_group(signature, sub_cascades)
            chips.extend(sub_chips)
        return chips, True
    if len(group) <= 3:
        return [attack_chip(cascade) for cascade in group], False
    label = f"{CASCADE_DISPLAY_SEPARATOR.join(signature)} ({len(group)} wariantów)"
    return [(label, "gray", None)], True


def _format_attack_sweep_chip(
    signature: tuple[str, ...], group: Sequence[AttackCascade], swept_key: tuple[int, str]
) -> Badge:
    swept_step, swept_param = swept_key
    series = format_param_series([cascade[swept_step][1][swept_param] for cascade in group])
    reference = group[0]
    step_labels: list[str] = []
    help_sections: list[str] = []
    for step_index, (name, params) in enumerate(reference):
        if step_index == swept_step:
            parts = [f"{swept_param}={series}"]
            parts.extend(f"{param}={format_value(value)}" for param, value in params.items() if param != swept_param)
            step_labels.append(f"{name}({PARAMS_DISPLAY_SEPARATOR.join(parts)})")
            texts = attack_mgr.PARAM_INFO.get(name, {})
            rows: list[ParamHelpRow] = [(swept_param, series, texts[swept_param].description if swept_param in texts else "")]
            rows.extend(
                (param, value, texts[param].description if param in texts else "")
                for param, value in params.items()
                if param != swept_param
            )
            step_help = params_help(rows)
        else:
            step_labels.append(step_chip(name, params))
            step_help = attack_params_help(name, params)
        if len(signature) == 1:
            help_sections.append(step_help)
        else:
            help_sections.append(f"{step_role(step_index + 1, name)}\n\n{step_help}")
    return CASCADE_DISPLAY_SEPARATOR.join(step_labels), "gray", "\n\n".join(help_sections)


def _configuration_lines(lines: Sequence[tuple[str, str]]) -> None:
    st.markdown("\n".join(f"- {label}: {value}" for label, value in lines))


def _image_names_text(names: Sequence[str]) -> str:
    shown = ", ".join(names[:SESSION_CAPTION_IMAGES])
    return shown + ("…" if len(names) > SESSION_CAPTION_IMAGES else "")


def _duplicate_groups(requests: Sequence[PluginRequest]) -> list[list[int]]:
    """Numery (od 1) wpisów o tej samej wtyczce i identycznych ``params``; grupy co najmniej dwóch wpisów."""
    groups: dict[str, list[int]] = {}
    for number, request in enumerate(requests, start=1):
        groups.setdefault(storage_mgr.canonical_json(list(request)), []).append(number)
    return [numbers for numbers in groups.values() if len(numbers) > 1]


def _queue_key(key_prefix: str) -> str:
    return f"{key_prefix}-queue"


def _queue_next_id_key(key_prefix: str) -> str:
    return f"{key_prefix}-queue-next-id"


def _entry_key_prefix(key_prefix: str, entry_id: int) -> str:
    """Prefiks kluczy kontrolek parametrów wpisu listy algorytmów (stały identyfikator wpisu, nie pozycja)."""
    return _param_key(key_prefix, str(entry_id))


def _add_queue_entry(key_prefix: str) -> None:
    plugin = st.session_state.get(f"{key_prefix}-queue-choice")
    if plugin is None:
        return
    entry_id = st.session_state.get(_queue_next_id_key(key_prefix), 1)
    st.session_state[_queue_key(key_prefix)] = [*queue_entries(key_prefix), QueueEntry(entry_id, plugin)]
    st.session_state[_queue_next_id_key(key_prefix)] = entry_id + 1


def _remove_queue_entry(key_prefix: str, entry_id: int) -> None:
    st.session_state[_queue_key(key_prefix)] = [
        entry for entry in queue_entries(key_prefix) if entry.entry_id != entry_id
    ]
    _forget_keys(
        (
            f"{_entry_key_prefix(key_prefix, entry_id)}{KEY_SEPARATOR}",
            f"{_range_key(CONFIG_PLUGIN_RANGE_KEY, entry_id)}{KEY_SEPARATOR}",
        )
    )


@st.cache_resource(show_spinner=False)
def _plugin_registry() -> dict[str, engine.PluginInfo]:
    """Rejestr wtyczek do nazw i opisów w widokach; serwer nie przeładowuje modułów (``fileWatcherType = none``)."""
    return engine.discover_plugins()


def refresh_plugin_registry() -> None:
    """Czyści pamięć rejestru wtyczek i nazw algorytmów po wczytaniu lub usunięciu wtyczki użytkownika (``engine.install_plugin``)."""
    _plugin_registry.clear()
    report_mgr.refresh_plugin_names()


def _plugin_schema(key: str) -> Mapping[str, Mapping[str, Any]]:
    """``PLUGIN_CONFIG["params"]`` wtyczki z rejestru; wtyczka spoza rejestru – pusty schemat."""
    info = _plugin_registry().get(key)
    return info.config["params"] if info is not None else {}


def _surname(author: str) -> str:
    """Nazwisko z zapisu „Inicjały Nazwisko”: słowa po ostatnim inicjale zakończonym kropką."""
    words = author.split()
    initials = [index for index, word in enumerate(words) if word.endswith(".")]
    start = initials[-1] + 1 if initials and initials[-1] + 1 < len(words) else 0
    return " ".join(words[start:])


def _stage_file(stage: str, stem: str) -> Path:
    return storage_mgr.stage_dir(stage) / f"{stem}{storage_mgr.IMAGE_SUFFIX}"
