"""Scenariusze analizy wyników i raport PDF sesji.

``select_results`` zawęża wyniki do wybranej konfiguracji
wykresów (warianty wtyczek i ataki), ``detect_scenarios`` wykrywa scenariusze w ``results.csv``,
``scenario_table`` podaje wartości wykresu według reguły grupowania raportu zbiorczego
(``metrics.summarize_results`` z 95% CI oraz statystykami min i max), ``fpr_tables`` – wartości kafelka
planu analizy FPR z ``fpr_results.csv``, ``compare_sessions`` – zestawienie dwóch sesji
(np. Profil A vs B), a ``export_pdf`` składa raport PDF dowolnego slotu sesji (``matplotlib`` bez
``pyplot``; strony jako figury – ``report_pages``). Moduł jest jedynym źródłem progów, kolejności ataków,
nazw algorytmów, etykiet i formatowania liczb dla CLI, PDF i zakładki Analysis. Moduł wyłącznie czyta sesję.

Kolejność, kolory i nazwy wtyczek wynikają z rejestru wtyczek katalogu roboczego (argument ``workspace``,
domyślnie ``workspace/`` repozytorium): wtyczka użytkownika z ``workspace/plugins/`` ma w raporcie PDF
sesji izolowanej ten sam kolor, kolejność i nazwę co w rejestrze tego katalogu.

Koszt czasowy liczony jest z wierszy ``attack = none``: każde osadzenie występuje w nich
dokładnie raz, a w wierszach z atakiem ten sam czas ``embed()`` jest powtórzony. Wąsy wykresów
obejmują zakres min–max po obrazach: BER nie schodzi poniżej 0, więc wąsy ±σ wychodziłyby
poza dziedzinę metryki. Wyjątkiem jest kompromis niewidoczność–odporność: wąsy to 95% CI
po obrazach, a BER jest równo ważony po kategoriach ataków
osobno w każdej rodzinie ataków (``attack_mgr.attack_family``): kolumny bez przedrostka
obejmują wyłącznie ataki klasyczne, kolumny ``dl_`` – ataki DL.
"""

import colorsys
import functools
import io
import json
import math
import textwrap
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backend_bases import RendererBase
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox
from scipy import stats
from scipy.interpolate import PchipInterpolator

from core import attack_mgr, engine, image_mgr, metrics, payload_mgr, storage_mgr
from core.metrics import METRIC_DECIMALS, NO_ATTACK, SUMMARY_COUNT_COLUMN, SUMMARY_GROUP_COLUMNS, SUMMARY_VALUE_COLUMNS
from core.storage_mgr import WORKSPACE_DIR

SCENARIO_QUALITY: str = "quality"
SCENARIO_ROBUSTNESS: str = "robustness"
SCENARIO_DEGRADATION: str = "degradation"
SCENARIO_TRADEOFF: str = "tradeoff"
SCENARIO_ATTACK_PARAM: str = "attack_param"
SCENARIO_PLUGIN_PARAM: str = "plugin_param"
SCENARIO_BER_MATRIX: str = "ber_matrix"
SCENARIO_MARKS: str = "marks"
SCENARIO_TIMING: str = "timing"
SCENARIO_SIGNATURE_MATRIX: str = "signature_matrix"
SCENARIO_SIGNATURE_GAIN: str = "signature_gain"
SCENARIO_SIGNATURE_HAMMING: str = "signature_hamming"
SCENARIO_SIGNATURE_PARAM: str = "signature_param"
SCENARIO_SIGNATURE_FALSE: str = "signature_false"
SIGNATURE_SCENARIO_KINDS: tuple[str, ...] = (
    SCENARIO_SIGNATURE_MATRIX,
    SCENARIO_SIGNATURE_GAIN,
    SCENARIO_SIGNATURE_HAMMING,
    SCENARIO_SIGNATURE_PARAM,
    SCENARIO_SIGNATURE_FALSE,
)

PLUGIN_SWEEP_QUALITY_METRICS: tuple[str, ...] = ("psnr", "ssim")
PLUGIN_SWEEP_ROBUSTNESS_METRICS: tuple[str, ...] = ("ber", "ncc")
RANDOM_GUESS_METRIC: str = "ber"

SCENARIO_METRICS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        SCENARIO_QUALITY: ("psnr", "ssim"),
        SCENARIO_ROBUSTNESS: ("ber", "ncc"),
        SCENARIO_DEGRADATION: ("attack_psnr", "attack_ssim", "ber", "ncc"),
        SCENARIO_TRADEOFF: ("psnr", "ber"),
        SCENARIO_ATTACK_PARAM: ("ber", "ncc", "attack_psnr"),
        SCENARIO_PLUGIN_PARAM: (*PLUGIN_SWEEP_QUALITY_METRICS, *PLUGIN_SWEEP_ROBUSTNESS_METRICS),
        SCENARIO_BER_MATRIX: ("ber",),
        SCENARIO_MARKS: ("ber", "ncc"),
        SCENARIO_TIMING: ("embed_time_s", "extract_time_s"),
        SCENARIO_SIGNATURE_MATRIX: ("verified_share", "exact_share"),
        SCENARIO_SIGNATURE_GAIN: ("raw_ber", "signature_ber"),
        SCENARIO_SIGNATURE_HAMMING: ("hamming",),
        SCENARIO_SIGNATURE_PARAM: ("verified_share", "exact_share"),
        SCENARIO_SIGNATURE_FALSE: ("verified_share",),
    }
)
"""Metryki prezentowane w scenariuszu (kolumny ``<metryka>_mean``, ``_std``, ``_ci_*``, ``_q1``, ``_median``, ``_q3``, ``_min`` i ``_max`` tabeli;
w macierzy znaków odzyskanych – wartości wiersza ``results.csv`` bez grupowania)."""

TITLE_QUALITY: str = "Niewidoczność wtyczek: PSNR i SSIM"
TITLE_DEGRADATION: str = "Odporność a degradacja obrazu po ataku"
TITLE_TRADEOFF: str = "Kompromis niewidoczność–odporność"
TITLE_ROBUSTNESS_PREFIX: str = "Odporność znakowania na"
"""Początek tytułu scenariusza odporności na atak: „Odporność znakowania na jpeg”."""
TITLE_BER_MATRIX: str = "Średni BER: algorytm × atak"
TITLE_MARKS: str = "Znaki odzyskane: algorytm × atak"
TITLE_TIMING: str = "Koszt obliczeniowy wtyczek"
TITLE_FPR: str = "Fałszywe alarmy (FPR) na obrazach nieznakowanych"
TITLE_FPR_TABLE: str = "Fałszywe alarmy (FPR): empiryczny FPR i referencja dwumianowa"
TITLE_TPR_AT_FPR: str = "TPR@FPR: wykrycie znaku przy docelowym FPR"

MIN_SWEEP_VALUES: int = 3
VALUE_COLUMN: str = "value"
PASSED_SHARE_COLUMN: str = "passed_share"
PLUGIN_LABEL_COLUMN: str = "plugin_label"
ATTACK_LABEL_COLUMN: str = "attack_label"
IMAGE_COLUMN: str = "image"
MEAN_SUFFIX: str = "_mean"
STD_SUFFIX: str = "_std"
CI_LOW_SUFFIX: str = f"_{metrics.CI_LOW}"
CI_HIGH_SUFFIX: str = f"_{metrics.CI_HIGH}"
Q1_SUFFIX: str = "_q1"
MEDIAN_SUFFIX: str = "_median"
Q3_SUFFIX: str = "_q3"
MIN_SUFFIX: str = "_min"
MAX_SUFFIX: str = "_max"
QUANTILE_SPECS: tuple[tuple[str, float], ...] = ((Q1_SUFFIX, 0.25), (MEDIAN_SUFFIX, 0.50), (Q3_SUFFIX, 0.75))
STATISTIC_SUFFIXES: tuple[str, ...] = (
    MEAN_SUFFIX,
    STD_SUFFIX,
    CI_LOW_SUFFIX,
    CI_HIGH_SUFFIX,
    Q1_SUFFIX,
    MEDIAN_SUFFIX,
    Q3_SUFFIX,
    MIN_SUFFIX,
    MAX_SUFFIX,
)
SCENARIO_STATISTICS: tuple[str, ...] = (*metrics.SUMMARY_STATISTICS, *metrics.RANGE_STATISTICS)

UNCERTAINTY_CI: str = "ci"
UNCERTAINTY_IQR: str = "iqr"
UNCERTAINTY_MINMAX: str = "minmax"
UNCERTAINTY_MODES: Mapping[str, str] = MappingProxyType(
    {
        UNCERTAINTY_CI: "95% CI",
        UNCERTAINTY_IQR: "IQR [Q1–Q3]",
        UNCERTAINTY_MINMAX: "min–max",
    }
)
DEFAULT_UNCERTAINTY_MODE: str = UNCERTAINTY_CI

SUBFAMILY_CLASSICAL_ALL: str = "classical_all"
SUBFAMILY_SIGNAL: str = "signal"
SUBFAMILY_GEOMETRIC: str = "geometric"
SUBFAMILY_CASCADES: str = "cascades"
SUBFAMILY_DL: str = "dl"
ATTACK_SUBFAMILIES: Mapping[str, str] = MappingProxyType(
    {
        SUBFAMILY_CLASSICAL_ALL: "Wszystkie klasyczne",
        SUBFAMILY_SIGNAL: "Sygnałowe",
        SUBFAMILY_GEOMETRIC: "Geometryczne",
        SUBFAMILY_CASCADES: "Kaskady",
        SUBFAMILY_DL: "Ataki DL",
    }
)
SUBFAMILY_COLUMN: str = "subfamily"
SUBFAMILY_LABEL_COLUMN: str = "subfamily_label"
ATTACK_STD_SUFFIX: str = "_attack_std"
ATTACK_MIN_SUFFIX: str = "_attack_min"
ATTACK_MAX_SUFFIX: str = "_attack_max"
ATTACK_SPREAD_SUFFIXES: tuple[str, ...] = (ATTACK_STD_SUFFIX, ATTACK_MIN_SUFFIX, ATTACK_MAX_SUFFIX)
"""Rozrzut średnich kategorii ataków w tabeli kompromisu (odchylenie, najlepsza i najgorsza kategoria)."""
ATTACK_COUNT_COLUMN: str = "n_attacks"
FAMILIES: tuple[str, ...] = (attack_mgr.FAMILY_CLASSICAL, attack_mgr.FAMILY_DL)
FAMILY_LABELS: Mapping[str, str] = MappingProxyType({attack_mgr.FAMILY_CLASSICAL: "ataki klasyczne", attack_mgr.FAMILY_DL: "ataki DL"})
DL_COLUMN_PREFIX: str = "dl_"
FAMILY_COLUMN_PREFIXES: Mapping[str, str] = MappingProxyType({attack_mgr.FAMILY_CLASSICAL: "", attack_mgr.FAMILY_DL: DL_COLUMN_PREFIX})
"""Przedrostek kolumn agregatu rodziny ataków (tabela kompromisu, zestawienie sesji). Kolumny ataków klasycznych
zachowują nazwy i definicję sprzed rodziny DL, więc ich wyniki są porównywalne z sesjami bez ataków DL."""
FAMILY_COLUMN: str = "family"
FAMILY_LABEL_COLUMN: str = "family_label"
FAMILY_PLOT_STYLES: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        attack_mgr.FAMILY_CLASSICAL: MappingProxyType({"marker": "o", "linestyle": "-"}),
        attack_mgr.FAMILY_DL: MappingProxyType({"marker": "s", "linestyle": "--"}),
    }
)
"""Znacznik i linia serii rodziny ataków na wykresie kompromisu w PDF (kolor – wtyczka)."""
SUBFAMILY_PDF_STYLES: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        SUBFAMILY_CLASSICAL_ALL: MappingProxyType({"marker": "o", "linestyle": "-"}),
        SUBFAMILY_SIGNAL: MappingProxyType({"marker": "D", "linestyle": "--"}),
        SUBFAMILY_GEOMETRIC: MappingProxyType({"marker": "^", "linestyle": ":"}),
        SUBFAMILY_CASCADES: MappingProxyType({"marker": "P", "linestyle": "-."}),
        SUBFAMILY_DL: MappingProxyType({"marker": "s", "linestyle": "--"}),
    }
)
"""Redundantny znacznik i styl linii podrodziny ataków na wykresach PDF (WCAG 2.2)."""
PDF_PARETO_COLOR: str = "#005F73"
"""Kontrastowy ciemny turkus empirycznej frontiery Pareto na białej kartce PDF (WCAG ≥ 7:1)."""
BER_INVERSION_OVER_COLOR: str = "#0369A1"
"""Kolor ``over`` dla komórek z inwersją bitów (``BER > 0.5``) w macierzy BER PDF (kontrast ≥ 5.5:1 z jasnym tekstem)."""
BER_INVERSION_BORDER_PDF: str = "#0F172A"
"""Kontrastowe obramowanie komórek inwersji bitów (``BER > 0.5``) na mapie ciepła w PDF."""
MISSING_CELL_COLOR: str = "#CBD5E1"
"""Tło komórki mapy ciepła bez wyniku (``NaN``) w PDF i w Analiza; tekst „—” w ``DARK_TEXT_HEX`` (kontrast ≥ 12:1)."""
SINGLE_IMAGE_NOTE: str = "n = 1 – dla pojedynczego obrazu przedział niepewności nie jest określony (wąsy ukryte)."
PDF_COMPARISON_MARKERS: tuple[str, str] = ("o", "D")
PDF_COMPARISON_LINESTYLES: tuple[str, str] = ("-", "--")
PDF_COMPARISON_DODGE: float = 0.14
SERIES_COLUMNS: tuple[str, ...] = ("plugin", "params", "profile", "payload")
"""Kolumny grupujące bez ataku: wariant wtyczki w sesji (profil i ładunek są stałe w sesji)."""
MISSING_VALUE: str = "—"
CELL_LINE_SEPARATOR: str = "\n"
"""Druga linia komórki tekstowej (95% CI raportu zbiorczego, różnica zestawienia sesji) w CLI i PDF."""

ROBUSTNESS_METRIC_NAMES: Mapping[str, str] = MappingProxyType({"ber": "BER", "ncc": "NCC"})
GEOMETRIC_ATTACKS: tuple[str, ...] = ("rotation", "scaling", "cropping")
"""Ataki geometryczne: ich ``attack_psnr`` obejmuje przesunięcie treści."""

COMPARISON_KEY_COLUMNS: tuple[str, ...] = ("plugin", "params")
"""Wariant wtyczki zestawienia dwóch sesji: profil i ładunek należą do sesji, więc nie łączą wierszy."""
FIRST_SUFFIX: str = "_1"
SECOND_SUFFIX: str = "_2"
DELTA_SUFFIX: str = "_delta"
COMPARISON_OVERVIEW_METRICS: tuple[str, ...] = ("capacity_bits", "bpp", "psnr_mean", "ber_mean", f"{DL_COLUMN_PREFIX}ber_mean")
COMPARISON_INTERVAL_METRICS: tuple[str, ...] = ("psnr", "ber")
COMPARISON_ATTACK_METRICS: tuple[str, ...] = ("ber_mean", "ncc_mean")
COMPARISON_DECIMALS: Mapping[str, int] = MappingProxyType(
    {
        "capacity_bits": 0,
        "bpp": METRIC_DECIMALS["bpp"],
        **{f"{metric}{MEAN_SUFFIX}": METRIC_DECIMALS[metric] for metric in ("psnr", "ber", "ncc")},
        f"{DL_COLUMN_PREFIX}ber{MEAN_SUFFIX}": METRIC_DECIMALS["ber"],
    }
)
COMPARISON_LEGEND: str = (
    "W komórkach: sesja 1 → sesja 2 i w drugiej linii Δ = sesja 2 − sesja 1; „—” bez linii Δ – wariant albo atak tylko w jednej sesji. "
    "psnr_mean – PSNR osadzenia (none); ber_mean w tabeli algorytmów – BER po atakach klasycznych równo ważony po kategoriach "
    "ataków (jak na wykresie kompromisu), dl_ber_mean – to samo dla ataków DL (kolumna tylko przy atakach DL w którejś sesji), "
    "w tabeli ataków – średni BER wariantu ataku; n – liczba obrazów."
)
TITLE_COMPARISON: str = "Zestawienie sesji"

FPR_TAU_COLUMN: str = "tau"
BINOMIAL_FPR_COLUMN: str = "binomial_fpr"
BER_RANGE_COLUMN: str = "ber_range"
RATE_DECIMALS: int = 3
TAU_DECIMALS: int = 2
BINOMIAL_TAU_DECIMALS: int = 4
FPR_TEXT_COLUMNS: tuple[str, ...] = (
    "plugin",
    "params",
    SUMMARY_COUNT_COLUMN,
    "capacity_bits",
    metrics.FALSE_POSITIVES_COLUMN,
    metrics.FPR_COLUMN,
    "ber",
    BER_RANGE_COLUMN,
    "ncc",
    metrics.TAU_AT_TARGET_COLUMN,
    BINOMIAL_FPR_COLUMN,
    metrics.BINOMIAL_TAU_COLUMN,
)
TPR_TEXT_COLUMNS: tuple[str, ...] = (
    "plugin",
    "params",
    "attack",
    "attack_params",
    SUMMARY_COUNT_COLUMN,
    metrics.NEGATIVE_COUNT_COLUMN,
    metrics.FPR_COLUMN,
    metrics.TPR_COLUMN,
    metrics.TAU_AT_TARGET_COLUMN,
    metrics.TPR_AT_TARGET_COLUMN,
)
FPR_RULE_OF_THREE_COUNT: int = math.ceil(3.0 / metrics.FPR_TARGET)
"""Reguła trzech (Hanley i Lippman-Hand 1983): przy 0 zdarzeniach na ``N`` próbach górna granica 95% ≈ ``3/N``,
więc zerowy empiryczny FPR potwierdza ``α`` dopiero od ``N ≥ 3/α`` obrazów nieznakowanych."""
FPR_UNCERTAINTY_NOTE: str = (
    f"Zero alarmów potwierdza α dopiero przy N_neg ≥ 3/α = {FPR_RULE_OF_THREE_COUNT} (reguła trzech, Hanley i "
    "Lippman-Hand 1983); przy mniejszej próbie tau_at_target jest progiem empirycznym, a odniesieniem – binomial_tau."
)
FPR_LEGEND: str = (
    f"fpr – udział obrazów nieznakowanych z BER ≤ τ = {metrics.BER_MAX_ATTACKED}, w nawiasie górna granica 95% "
    f"Wilsona (1927); tau_at_target – największy próg siatki z empirycznym FPR ≤ α = {metrics.FPR_TARGET:.1%}; "
    "binomial_fpr – teoretyczny FPR losowej ekstrakcji K = capacity_bits bitów przy τ (Macq i in. 2004); "
    "binomial_tau – próg τ, przy którym ten FPR nie przekracza α. "
    "Wtyczka nieślepa: referencją jest sąsiedni nośnik (reference_image). "
    f"{FPR_UNCERTAINTY_NOTE}"
)
TPR_LEGEND: str = (
    f"tpr, fpr – udział obrazów ze znakiem (results.csv) i nieznakowanych (fpr_results.csv) z BER ≤ τ = "
    f"{metrics.BER_MAX_ATTACKED}; tau_at_target – największy próg siatki z FPR ≤ α = {metrics.FPR_TARGET:.1%} na obrazach "
    "nieznakowanych wariantu; tpr_at_target – TPR@FPR przy tym progu (0, gdy żaden próg nie spełnia α). "
    f"Przy n_negative < 3/α = {FPR_RULE_OF_THREE_COUNT} próg tau_at_target nie potwierdza α (reguła trzech, "
    "Hanley i Lippman-Hand 1983)."
)

SeriesKey = tuple[str, str]
"""Wariant wtyczki: klucz i ``params`` w postaci JSON z ``results.csv``."""

PLUGIN_PALETTE: tuple[str, ...] = (
    "#4e79a7",
    "#f28e2b",
    "#e15759",
    "#76b7b2",
    "#59a14f",
    "#edc948",
    "#b07aa1",
    "#ff9da7",
    "#9c755f",
    "#bab0ac",
)
"""Paleta wtyczek: kolor przypisany według kolejności rejestru (``engine.plugin_keys(workspace)``)."""

GUI_BACKGROUND_HEX: str = "#1E293B"
PDF_BACKGROUND_HEX: str = "#FFFFFF"
LIGHT_TEXT_HEX: str = "#F8FAFC"
DARK_TEXT_HEX: str = "#0F172A"

GUI_PLUGIN_PALETTE: tuple[str, ...] = (
    "#56B4E9",
    "#E69F00",
    "#009E73",
    "#F0E442",
    "#CC79A7",
    "#D55E00",
    "#FFAABB",
    "#BBCC33",
    "#DDDDDD",
    "#99DDFF",
)
"""Paleta ciemnego GUI (Okabe-Ito / Tol, WCAG 2.2 ≥ 3:1 na tle ``#1E293B``)."""

PDF_PLUGIN_PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#332288",
    "#117733",
    "#882255",
    "#AA4499",
    "#999933",
    "#000000",
)
"""Paleta białego druku PDF (Okabe-Ito / Tol, WCAG 2.2 ≥ 3:1 na tle ``#FFFFFF``)."""

GUI_COMPARISON_COLORS: tuple[str, str] = ("#56B4E9", "#E69F00")
PDF_COMPARISON_COLORS: tuple[str, str] = ("#0072B2", "#D55E00")

HEATMAP_COLORSCALES: tuple[str, ...] = ("inferno", "cividis", "viridis", "YlGnBu")
"""Percepcyjnie jednorodne skale barw map ciepła (okno „Wykresy”, ``Analiza`` i raport PDF)."""
DEFAULT_HEATMAP_COLORSCALE: str = HEATMAP_COLORSCALES[0]

PLOTLY_SERIES_MARKERS: tuple[str, ...] = (
    "circle",
    "square",
    "diamond",
    "triangle-up",
    "cross",
    "x",
    "star",
    "pentagon",
)
PLOTLY_LINE_DASHES: tuple[str, ...] = ("solid", "dash", "dot", "dashdot")
PDF_SERIES_MARKERS: tuple[str, ...] = ("o", "s", "D", "^", "P", "X", "*", "p")
PDF_LINE_STYLES: tuple[str, ...] = ("-", "--", ":", "-.")

DEGRADATION_COLOR_SCALE: str = "plasma"
"""Ciągła paleta kolorów dla przebiegu jednego parametru liczbowego wtyczki (Plotly i PDF)."""
DEGRADATION_QUALITY_METRICS: tuple[str, ...] = ("attack_psnr", "attack_ssim")
DEGRADATION_ROBUSTNESS_METRICS: tuple[str, ...] = ("ber", "ncc")
TPR_AT_FPR_METRIC: str = metrics.TPR_AT_TARGET_COLUMN
TPR_AT_FPR_AXIS_TITLE: str = f"TPR@{metrics.FPR_TARGET:.1%}FPR"
BER_INVERSION_TOLERANCE: float = 1e-12
DISTRIBUTION_MIN_N: int = 10
TIMING_LOG_SPAN_RATIO: float = 100.0

APPROXIMATION_METHOD_LABEL: str = "LOESS (lokalna regresja wielomianowa)"
APPROXIMATION_FRAC: float = 0.28
APPROXIMATION_GRID_POINTS: int = 120
ROBUSTNESS_DENSE_GROUP_MAX: int = 8
BAR_LABEL_MAX_ITEMS: int = 12
DENSE_WHISKER_MAX: int = 12
DEGRADATION_WHISKER_MAX_POINTS: int = 25
TRADEOFF_ANNOTATE_MAX: int = 6


class PointLabelOffset(NamedTuple):
    """Położenie etykiety punktu względem znacznika: przesunięcie w pt oraz wyrównanie tekstu."""

    dx: float
    dy: float
    ha: str
    va: str


POINT_LABEL_OFFSETS: tuple[PointLabelOffset, ...] = (
    PointLabelOffset(0.0, 7.0, "center", "bottom"),
    PointLabelOffset(0.0, -7.0, "center", "top"),
    PointLabelOffset(8.0, 0.0, "left", "center"),
    PointLabelOffset(-8.0, 0.0, "right", "center"),
    PointLabelOffset(6.5, 6.5, "left", "bottom"),
    PointLabelOffset(-6.5, 6.5, "right", "bottom"),
    PointLabelOffset(6.5, -6.5, "left", "top"),
    PointLabelOffset(-6.5, -6.5, "right", "top"),
    PointLabelOffset(0.0, 17.0, "center", "bottom"),
    PointLabelOffset(0.0, -17.0, "center", "top"),
    PointLabelOffset(14.0, 14.0, "left", "bottom"),
    PointLabelOffset(-14.0, 14.0, "right", "bottom"),
    PointLabelOffset(14.0, -14.0, "left", "top"),
    PointLabelOffset(-14.0, -14.0, "right", "top"),
    PointLabelOffset(0.0, 27.0, "center", "bottom"),
    PointLabelOffset(0.0, -27.0, "center", "top"),
)
"""Położenia etykiety punktu sprawdzane po kolei aż do pierwszego bez kolizji (``_place_point_labels``)."""
POINT_LABEL_LEADER_MIN_OFFSET: float = 12.0
"""Odległość etykiety od punktu (pt), od której etykieta dostaje linię odniesienia."""
POINT_LABEL_LEADER_COLOR: str = "#64748B"
POINT_LABEL_MARKER_HALF_SIZE: float = 5.5
"""Połowa boku kwadratu (pt) zajmowanego przez znacznik punktu (obrys frontiery Pareto ``s = 115``)."""
POINT_LABEL_OVERLAP_WEIGHT: float = 4.0
"""Waga nakładania na inne etykiety i wyjścia poza oś względem zasłonięcia znacznika punktu."""
POINT_LABEL_DUPLICATE_DISTANCE: float = 24.0
"""Odległość (pt) punktów tego samego wariantu w dwóch rodzinach ataków, poniżej której etykieta jest jedna."""
BER_MATRIX_PDF_MAX_ROWS: int = 24
MAX_MARK_SERIES_PAGE: int = 10
ZERO_FLOOR_MARGIN: float = -0.025
APPROXIMATION_FLOOR_ZERO_METRICS: frozenset[str] = frozenset({"psnr", "attack_psnr", "embed_time_s", "extract_time_s"})

DEGRADATION_SIGNAL_TITLE: str = "Ataki sygnałowe"
DEGRADATION_SIGNAL_DL_TITLE: str = "Ataki sygnałowe i DL"
DEGRADATION_GEOMETRIC_TITLE: str = "Ataki geometryczne"

VARIANT_HATCHES: tuple[str, ...] = ("", "//", "..", "xx", "\\\\")
VARIANT_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v")
ATTACK_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*", "h", "<")
THRESHOLD_LINE_STYLE: Mapping[str, Any] = MappingProxyType({"linestyle": "--", "color": "gray", "linewidth": 0.8})
RANDOM_GUESS_LINE_STYLE: Mapping[str, Any] = MappingProxyType({"linestyle": ":", "color": "dimgray", "linewidth": 1.2})
RANDOM_GUESS_LABEL: str = f"odczyt losowy (BER = {metrics.RANDOM_GUESS_BER})"
SERIES_AXIS_TITLE: str = "Algorytm"

METRIC_AXIS_TITLES: Mapping[str, str] = MappingProxyType(
    {
        "psnr": "PSNR [dB]",
        "ssim": "SSIM",
        "attack_psnr": "PSNR po ataku [dB]",
        "attack_ssim": "SSIM po ataku",
        "ber": "BER",
        "ncc": "NCC",
        "embed_time_s": "Czas embed() [s]",
        "extract_time_s": "Czas extract() [s]",
        TPR_AT_FPR_METRIC: TPR_AT_FPR_AXIS_TITLE,
    }
)


class Threshold(NamedTuple):
    """Próg ``passed`` na wykresie: wartość ze stałych ``core.metrics`` i opis linii."""

    value: float
    label: str


METRIC_THRESHOLDS: Mapping[str, tuple[Threshold, ...]] = MappingProxyType(
    {
        "psnr": (Threshold(metrics.PSNR_MIN_DB, f"PSNR ≥ {metrics.PSNR_MIN_DB} dB"),),
        "ssim": (Threshold(metrics.SSIM_MIN, f"SSIM ≥ {metrics.SSIM_MIN}"),),
        "ber": (
            Threshold(metrics.BER_MAX_ATTACKED, f"BER ≤ {metrics.BER_MAX_ATTACKED} (po ataku)"),
            Threshold(metrics.BER_MAX_UNATTACKED, f"BER ≤ {metrics.BER_MAX_UNATTACKED} ({NO_ATTACK})"),
        ),
        "ncc": (Threshold(metrics.NCC_MIN, f"NCC ≥ {metrics.NCC_MIN}"),),
    }
)
"""Linie progów wykresów raportu PDF i zakładki Analysis (te same wartości i opisy)."""
ATTACKED_BER_THRESHOLDS: tuple[Threshold, ...] = METRIC_THRESHOLDS["ber"][:1]
"""Próg BER po ataku – jedyny próg BER wykresów z samymi wierszami z atakiem (degradacja, kompromis, FPR)."""
THRESHOLD_LABEL_SIZE: float = 6.0
REFERENCE_LABEL_HEADROOM: float = 0.08
"""Zapas osi Y nad najwyższą linią odniesienia (ułamek rozpiętości), aby jej opis nad linią nie wchodził na tytuł panelu."""

A4_PORTRAIT: tuple[float, float] = (8.27, 11.69)
A4_LANDSCAPE: tuple[float, float] = (11.69, 8.27)
POINTS_PER_INCH: float = 72.0
PDF_RC_PARAMS: Mapping[str, Any] = MappingProxyType(
    {"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "axes.unicode_minus": True}
)
FOOTER_HEIGHT: float = 0.03
NOTE_HEIGHT: float = 0.05
NOTE_WRAP: int = 160

TEXT_MARGIN: float = 0.07
TEXT_TOP: float = 0.93
TEXT_LINE_STEP: float = 0.016
TEXT_HEADING_STEP: float = 0.024
TEXT_SECTION_GAP: float = 0.012
TEXT_FIRST_LINE: float = TEXT_TOP - TEXT_HEADING_STEP
TEXT_BOTTOM: float = 0.06
"""Najniższa linia tekstu strony A4: nad stopką (``FOOTER_HEIGHT``), na wysokości dolnej krawędzi tabel."""
TEXT_WRAP: int = 95
TEXT_TITLE_SIZE: float = 15.0
TEXT_HEADING_SIZE: float = 10.5
TEXT_LINE_SIZE: float = 8.5
CONTINUED_SUFFIX: str = " (cd.)"
"""Dopisek tytułu strony i nagłówka sekcji kontynuowanej na kolejnej stronie A4."""

STAGE_BRANCHES_PER_PAGE: int = 4
MAX_STAGE_BRANCHES: int = 8
STAGE_COLUMN_TITLES: tuple[str, ...] = ("Nośnik", "Obraz ze znakiem", "Mapa osadzenia |Δ|", "Znak odzyskany (none)")
STAGE_LABEL_WRAP: int = 28

SUMMARY_LINES_PER_PAGE: int = 54
SUMMARY_ROW_PADDING: float = 0.35
SUMMARY_FONT_SIZE: float = 5.5
SUMMARY_CHAR_WIDTH_PT: float = 3.5
SUMMARY_TABLE_BOX: tuple[float, float, float, float] = (0.03, 0.06, 0.94, 0.86)
SUMMARY_COLUMN_WIDTHS: Mapping[str, float] = MappingProxyType(
    {
        "plugin": 0.05,
        "params": 0.1,
        "profile": 0.03,
        "payload": 0.065,
        "attack": 0.06,
        "attack_params": 0.083,
        SUMMARY_COUNT_COLUMN: 0.02,
        "psnr": 0.074,
        "ssim": 0.074,
        "attack_psnr": 0.074,
        "attack_ssim": 0.074,
        "ber": 0.074,
        "ncc": 0.074,
        "embed_time_s": 0.074,
        "extract_time_s": 0.074,
    }
)
"""Szerokość kolumny tabeli raportu zbiorczego jako ułamek szerokości tabeli (suma 1); kolumna metryki mieści
w jednej linii przedział ``[0.0000; 0.1371]``."""

FPR_COLUMN_WIDTHS: Mapping[str, float] = MappingProxyType(
    {
        "plugin": 0.06,
        "params": 0.14,
        SUMMARY_COUNT_COLUMN: 0.03,
        "capacity_bits": 0.07,
        metrics.FALSE_POSITIVES_COLUMN: 0.07,
        metrics.FPR_COLUMN: 0.09,
        "ber": 0.1,
        BER_RANGE_COLUMN: 0.1,
        "ncc": 0.1,
        metrics.TAU_AT_TARGET_COLUMN: 0.07,
        BINOMIAL_FPR_COLUMN: 0.08,
        metrics.BINOMIAL_TAU_COLUMN: 0.09,
    }
)
TPR_COLUMN_WIDTHS: Mapping[str, float] = MappingProxyType(
    {
        "plugin": 0.08,
        "params": 0.2,
        "attack": 0.1,
        "attack_params": 0.2,
        SUMMARY_COUNT_COLUMN: 0.05,
        metrics.NEGATIVE_COUNT_COLUMN: 0.07,
        metrics.FPR_COLUMN: 0.07,
        metrics.TPR_COLUMN: 0.07,
        metrics.TAU_AT_TARGET_COLUMN: 0.08,
        metrics.TPR_AT_TARGET_COLUMN: 0.08,
    }
)
"""Szerokości kolumn tabel planu FPR na stronie PDF (ułamek szerokości tabeli, suma 1)."""

SIGNATURE_PAYLOAD_PREFIX: str = f"{engine.PAYLOAD_SIGNATURE}:"
TITLE_SIGNATURE_MATRIX: str = "Weryfikacja podpisu: algorytm × atak"
TITLE_SIGNATURE_GAIN: str = "Zysk z głosowania: BER podpisu względem BER kanału"
TITLE_SIGNATURE_HAMMING: str = "Rozkład odległości Hamminga podpisu"
TITLE_SIGNATURE_PARAM_PREFIX: str = "Weryfikacja podpisu w funkcji"
TITLE_SIGNATURE_FALSE: str = "Fałszywa weryfikacja podpisu na obrazach nieznakowanych"
TITLE_SIGNATURE_SUMMARY: str = "Weryfikacja podpisu: udziały z 95% CI Wilsona, średnie ± odchylenie (n)"
SIGNATURE_GROUP_COLUMNS: tuple[str, ...] = (*SUMMARY_GROUP_COLUMNS, "marked")
SIGNATURE_FLAGS: tuple[str, ...] = ("verified", "exact")
SIGNATURE_SHARE_TITLES: Mapping[str, str] = MappingProxyType(
    {"verified": "Podpisy potwierdzone (HD ≤ τ_L)", "exact": "Odczyty dokładne (HD = 0)"}
)
SIGNATURE_COUNT_SUFFIX: str = "_count"
SIGNATURE_SHARE_SUFFIX: str = "_share"
SIGNATURE_BER_METRICS: tuple[str, ...] = ("raw_ber", "signature_ber")
SIGNATURE_COUNT_METRICS: tuple[str, ...] = ("hamming", "ties")
SIGNATURE_MEAN_METRICS: tuple[str, ...] = (*SIGNATURE_BER_METRICS, *SIGNATURE_COUNT_METRICS)
SIGNATURE_COUNT_DECIMALS: int = 2
SIGNATURE_SUMMARY_COLUMNS: tuple[str, ...] = (
    *SIGNATURE_GROUP_COLUMNS,
    PLUGIN_LABEL_COLUMN,
    ATTACK_LABEL_COLUMN,
    "signature_bits",
    "copies",
    "tau_bits",
    SUMMARY_COUNT_COLUMN,
    *(
        f"{flag}{suffix}"
        for flag in SIGNATURE_FLAGS
        for suffix in (
            SIGNATURE_COUNT_SUFFIX,
            SIGNATURE_SHARE_SUFFIX,
            f"{SIGNATURE_SHARE_SUFFIX}{CI_LOW_SUFFIX}",
            f"{SIGNATURE_SHARE_SUFFIX}{CI_HIGH_SUFFIX}",
        )
    ),
    *(f"{metric}{suffix}" for metric in SIGNATURE_BER_METRICS for suffix in (MEAN_SUFFIX, STD_SUFFIX, CI_LOW_SUFFIX, CI_HIGH_SUFFIX)),
    *(f"{metric}{suffix}" for metric in SIGNATURE_COUNT_METRICS for suffix in (MEAN_SUFFIX, STD_SUFFIX)),
)
"""Kolumny ``signature_summary``: grupa z ``marked``, ``L``, ``r``, ``τ_L``, ``n``, liczby i udziały ``verified``/``exact``
z 95% CI Wilsona oraz średnie i odchylenia (dla BER także 95% CI średniej)."""
SIGNATURE_TEXT_COLUMNS: tuple[str, ...] = (
    "plugin",
    "params",
    "attack",
    "attack_params",
    "marked",
    SUMMARY_COUNT_COLUMN,
    "L",
    "r",
    "τ_L",
    *SIGNATURE_FLAGS,
    *SIGNATURE_MEAN_METRICS,
)
SIGNATURE_TEXT_RENAMES: Mapping[str, str] = MappingProxyType({"signature_bits": "L", "copies": "r", "tau_bits": "τ_L"})
SIGNATURE_COLUMN_WIDTHS: Mapping[str, float] = MappingProxyType(
    {
        "plugin": 0.06,
        "params": 0.155,
        "attack": 0.05,
        "attack_params": 0.1,
        "marked": 0.065,
        SUMMARY_COUNT_COLUMN: 0.025,
        "L": 0.025,
        "r": 0.025,
        "τ_L": 0.035,
        "verified": 0.085,
        "exact": 0.085,
        "raw_ber": 0.085,
        "signature_ber": 0.085,
        "hamming": 0.06,
        "ties": 0.06,
    }
)
"""Szerokości kolumn tabeli weryfikacji podpisu na stronie PDF (ułamek szerokości tabeli, suma 1)."""
SIGNATURE_MARKED_LABELS: Mapping[bool, str] = MappingProxyType({True: "podpisany", False: "nieznakowany"})
SIGNATURE_LEGEND: str = (
    "verified – podpis potwierdzony (HD ≤ τ_L, P_fa ≤ 0,1%); exact – odczyt dokładny (HD = 0); udziały k/n z 95% CI "
    "Wilsona; raw_ber – BER kanału przed głosowaniem; signature_ber = HD / L po głosowaniu r kopii; L – długość podpisu, "
    "r – pełne kopie w pojemności, τ_L – próg weryfikacji; ties – remisy głosowania (rozstrzyga kopia pierwsza); nieznakowany – obraz bez znaku "
    "z planu FPR (fałszywa weryfikacja)."
)
P_FA_COLUMN: str = "p_fa"
SIGNATURE_CURVE_POINTS: int = 101
SIGNATURE_CHANNEL_COLUMN: str = "p"
SIGNATURE_THEORY_COLUMN: str = "p_rep"
SIGNATURE_PROBABILITY_COLUMN: str = "probability"
SIGNATURE_GAIN_LABEL_MAX: int = 24
SIGNATURE_GAIN_LABEL_CHARS: int = 24
SIGNATURE_HAMMING_GROUP_COLUMN: str = "hamming_group"
SIGNATURE_HAMMING_BASELINE: str = "podpisane, bez ataku"
SIGNATURE_HAMMING_ATTACKED: str = "podpisane, po ataku"
SIGNATURE_HAMMING_UNMARKED: str = "nieznakowane (plan FPR)"
SIGNATURE_HAMMING_GROUPS: tuple[str, ...] = (SIGNATURE_HAMMING_BASELINE, SIGNATURE_HAMMING_ATTACKED, SIGNATURE_HAMMING_UNMARKED)
STAGE_SIGNATURE_COLUMN_TITLE: str = "Podpis odczytany (none)"
SIGNATURE_DIGEST_LINE_DIGITS: int = 16
SIGNATURE_MONOSPACE_FONT: str = "DejaVu Sans Mono"
SIGNATURE_DIFF_MARK: str = "^"
FPR_TEXT_LEFT_COLUMNS: frozenset[str] = frozenset({"plugin", "params", "attack", "attack_params"})
FPR_JITTER_WIDTH: float = 0.25
FPR_AXIS_MARGIN: float = 0.05
TABLE_LEGEND_BOTTOM: float = FOOTER_HEIGHT
"""Dolna krawędź legendy strony tabeli: nad stopką strony; legenda rośnie w górę i do 3 linii mieści się pod ``TABLE_WITH_LEGEND_BOX``."""
TABLE_LEGEND_WIDTH_CHARACTERS: int = 210
TABLE_WITH_LEGEND_BOX: tuple[float, float, float, float] = (0.03, 0.08, 0.94, 0.84)
"""Ramka tabeli strony z legendą: górna krawędź jak ``SUMMARY_TABLE_BOX``, dolna nad trzema liniami legendy."""

REGISTRY_CACHE_SIZE: int = 8
"""Najwięcej rejestrów nazw wtyczek w pamięci (``workspace/`` aplikacji i katalogi izolowane testów)."""

MAX_MARK_ROWS: int = 10
MAX_MARK_COLUMNS: int = 12
"""Najwięcej wariantów wtyczek (wierszy) i wariantów ataku (kolumn) macierzy znaków na stronie PDF."""


@dataclass(frozen=True)
class Scenario:
    """Scenariusz analizy wykryty w ``results.csv``.

    ``fixed_params`` to ``canonical_json`` pozostałych parametrów ataku lub wtyczki,
    stałych w przebiegu parametru ``param``.
    """

    kind: str
    title: str
    plugin: str | None = None
    attack: str | None = None
    param: str | None = None
    fixed_params: str = "{}"

    @property
    def metrics(self) -> tuple[str, ...]:
        """Metryki prezentowane w scenariuszu."""
        return SCENARIO_METRICS[self.kind]


@dataclass(frozen=True)
class FprTables:
    """Wartości kafelka planu analizy FPR w kolejności rejestru wtyczek.

    ``rows`` – wiersze ``fpr_results.csv`` (rozkład BER bez osadzenia), ``summary`` – ``metrics.summarize_fpr``,
    ``curve`` – krzywa ``FPR(τ)`` z referencją dwumianową na siatce ``metrics.FPR_THRESHOLDS``, ``tpr`` –
    ``metrics.summarize_tpr_at_fpr`` (pusta bez ``results.csv``). Każda tabela ma kolumnę ``plugin_label``.
    """

    rows: pd.DataFrame
    summary: pd.DataFrame
    curve: pd.DataFrame
    tpr: pd.DataFrame


def detect_scenarios(results: pd.DataFrame, workspace: Path = WORKSPACE_DIR) -> list[Scenario]:
    """Scenariusze analizy w stałej kolejności zakładki Analiza (przebiegi w kolejności rejestru wtyczek ``workspace``).

    Jakość osadzenia i koszt czasowy wymagają wierszy ``none``; odporność – jeden scenariusz
    na nazwę ataku (kaskada to jedna nazwa z ``+``); degradacja obrazu po ataku – wiersz
    z atakiem z określonym ``attack_psnr`` lub ``attack_ssim`` (pomijany w sesji z samym
    przekrojem parametru wtyczki na stałych atakach); kompromis niewidoczność–odporność –
    wiersze ``none`` i wiersze z atakiem; przebieg parametru ataku – nadrzędny wspólny scenariusz
    wieloalgorytmiczny (``plugin=None``) oraz trójka wtyczka × atak pojedynczy × parametr z co
    najmniej ``MIN_SWEEP_VALUES`` wartościami przy stałych pozostałych parametrach ataku; przebieg
    parametru wtyczki – para wtyczka × parametr z co najmniej ``MIN_SWEEP_VALUES`` wartościami
    przy stałych pozostałych parametrach; macierz średniego BER – co najmniej jeden atak poza
    ``none``; macierz znaków odzyskanych – dowolne wiersze poza sesją podpisu (``is_signature_results``:
    nośnik powtórzonego skrótu nie jest obrazem znaku). Scenariusze podpisu wykrywa ``detect_signature_scenarios``.
    """
    if results.empty:
        return []
    attacks = ordered_attacks(results["attack"].unique())
    attacked = [attack for attack in attacks if attack != NO_ATTACK]
    has_baseline = NO_ATTACK in attacks
    attack_param_scenarios = _attack_param_scenarios(results, attacked, workspace)
    plugin_param_scenarios = _plugin_param_scenarios(results, workspace)
    scenarios: list[Scenario] = []
    if has_baseline:
        scenarios.append(Scenario(SCENARIO_QUALITY, TITLE_QUALITY))
    scenarios.extend(Scenario(SCENARIO_ROBUSTNESS, f"{TITLE_ROBUSTNESS_PREFIX} {attack}", attack=attack) for attack in attacked)
    if _has_attack_quality(results) and not (plugin_param_scenarios and not attack_param_scenarios):
        scenarios.append(Scenario(SCENARIO_DEGRADATION, TITLE_DEGRADATION))
    if has_baseline and attacked:
        scenarios.append(Scenario(SCENARIO_TRADEOFF, TITLE_TRADEOFF))
    scenarios.extend(attack_param_scenarios)
    scenarios.extend(plugin_param_scenarios)
    if attacked:
        scenarios.append(Scenario(SCENARIO_BER_MATRIX, TITLE_BER_MATRIX))
    if not is_signature_results(results):
        scenarios.append(Scenario(SCENARIO_MARKS, TITLE_MARKS))
    if has_baseline:
        scenarios.append(Scenario(SCENARIO_TIMING, TITLE_TIMING))
    return scenarios


def scenario_table(results: pd.DataFrame, scenario: Scenario, workspace: Path = WORKSPACE_DIR) -> pd.DataFrame:
    """Wartości wykresu scenariusza: grupy raportu zbiorczego z etykietami wtyczki i ataku.

    Wiersze w kolejności rejestru wtyczek ``workspace``, etykiety z nazwami algorytmów tego rejestru.

    Grupowanie po ``plugin, params, profile, payload, attack, attack_params``
    jak w raporcie zbiorczym; dla każdej metryki scenariusza średnia (``_mean``),
    odchylenie próbkowe (``_std``), minimum (``_min``), maksimum (``_max``) i liczebność
    ``n``. Przebiegi parametru mają kolumnę ``value``; macierz średniego BER –
    ``passed_share`` (udział ``passed = tak``). Kompromis grupuje po wariancie wtyczki
    (``SERIES_COLUMNS``): PSNR z wierszy ``none``, BER równo ważony po kategoriach ataków
    osobno dla ataków klasycznych (kolumny bez przedrostka) i DL (``dl_``; postać długa –
    ``tradeoff_families``). Macierz znaków odzyskanych to wiersze ``results.csv`` bez
    grupowania (kolumna ``image``, BER i NCC wiersza).

    Raises:
        ValueError: Nieznany rodzaj scenariusza.
    """
    builders: Mapping[str, Callable[[pd.DataFrame, Scenario, Path], pd.DataFrame]] = {
        SCENARIO_QUALITY: _baseline_table,
        SCENARIO_ROBUSTNESS: _robustness_table,
        SCENARIO_DEGRADATION: _degradation_table,
        SCENARIO_TRADEOFF: _tradeoff_table,
        SCENARIO_ATTACK_PARAM: _attack_param_table,
        SCENARIO_PLUGIN_PARAM: _plugin_param_table,
        SCENARIO_BER_MATRIX: _ber_matrix_table,
        SCENARIO_MARKS: _marks_table,
        SCENARIO_TIMING: _baseline_table,
    }
    if scenario.kind not in builders:
        raise ValueError(f"Nieznany rodzaj scenariusza {scenario.kind!r}; dozwolone: {sorted(builders)}.")
    return builders[scenario.kind](results, scenario, workspace)


def select_results(
    results: pd.DataFrame, series: Collection[SeriesKey] | None = None, attacks: Collection[str] | None = None
) -> pd.DataFrame:
    """Wiersze wybranej konfiguracji wykresów: warianty wtyczek i nazwy ataków.

    Args:
        results: Wiersze ``results.csv``.
        series: Warianty wtyczek (klucz, ``params`` JSON); ``None`` – wszystkie.
        attacks: Nazwy ataków (kaskada – nazwa z ``+``); ``None`` – wszystkie. Wiersze ``none``
            wybranych wariantów zostają zawsze: są odniesieniem jakości osadzenia i kompromisu.
    """
    mask = pd.Series(True, index=results.index)
    if series is not None:
        chosen = set(series)
        in_series = [(plugin, params) in chosen for plugin, params in zip(results["plugin"], results["params"])]
        mask &= pd.Series(in_series, index=results.index, dtype=bool)
    if attacks is not None:
        mask &= results["attack"].isin([*attacks, NO_ATTACK])
    return results[mask].reset_index(drop=True)


def series_keys(results: pd.DataFrame, workspace: Path = WORKSPACE_DIR) -> list[SeriesKey]:
    """Warianty wtyczek wyników w kolejności rejestru ``workspace`` i wartości ``params``."""
    pairs = results[["plugin", "params"]].drop_duplicates()
    return [(str(plugin), str(params)) for plugin, params in _sorted(pairs, ("plugin", "params"), workspace).itertuples(index=False)]


def series_labels(results: pd.DataFrame, workspace: Path = WORKSPACE_DIR) -> dict[SeriesKey, str]:
    """Etykieta wariantu wtyczki: nazwa algorytmu, a przy kilku wariantach także parametry różniące warianty."""
    return _plugin_labels(results, workspace)


def attack_names(results: pd.DataFrame) -> list[str]:
    """Nazwy ataków wyników poza ``none`` w kolejności rejestru (kaskady na końcu)."""
    return [attack for attack in ordered_attacks(results["attack"].unique()) if attack != NO_ATTACK]


def ordered_attacks(attacks: Iterable[str]) -> list[str]:
    """Nazwy ataków bez powtórzeń: ``none``, potem kolejność rejestru ``attack_mgr``; kaskady i nieznane na końcu, alfabetycznie."""
    names = [NO_ATTACK, *attack_mgr.attack_names()]
    return sorted(set(attacks), key=lambda attack: (names.index(attack), "") if attack in names else (len(names), attack))


def attack_rank(column: pd.Series) -> pd.Series:
    """Ranga nazwy ataku według ``ordered_attacks`` – klucz ``sort_values(key=…)`` kolumny ``attack``."""
    ranks = {attack: rank for rank, attack in enumerate(ordered_attacks(column.unique()))}
    return column.map(ranks)


def row_cascade(row: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Kaskada ataków wiersza ``results.csv`` (kolumny ``attack`` i ``attack_params``); pusta dla ``none``."""
    return _cascade(str(row["attack"]), str(row["attack_params"]))


def plugin_name(key: str, workspace: Path = WORKSPACE_DIR) -> str:
    """Nazwa algorytmu do wyświetlenia: ``PluginInfo.display_name`` z rejestru ``workspace``;
    wtyczka spoza rejestru – klucz wielkimi literami."""
    return _registry_names(Path(workspace), engine.plugin_registry_signature(workspace)).get(key, key.upper())


def refresh_plugin_names() -> None:
    """Czyści pamięć nazw algorytmów (po wczytaniu, zastąpieniu lub usunięciu wtyczki użytkownika)."""
    _registry_names.cache_clear()


def scenario_title(scenario: Scenario, robustness_metric: str | None = None, workspace: Path = WORKSPACE_DIR) -> str:
    """Tytuł kafelka scenariusza; przebieg parametru ataku nazywa wybraną metrykę odporności (``None`` – BER i NCC jak w PDF)."""
    if scenario.kind != SCENARIO_ATTACK_PARAM or robustness_metric is None:
        return scenario.title
    if scenario.plugin is None:
        return _attack_param_overview_title(str(scenario.attack), str(scenario.param), scenario.fixed_params)
    return _attack_param_title(
        str(scenario.plugin), str(scenario.attack), str(scenario.param), scenario.fixed_params, (robustness_metric,), workspace
    )


@dataclass(frozen=True)
class DegradationNumericSweep:
    """Przebieg jednego parametru liczbowego pojedynczej wtyczki na wykresie degradacji (ciągła skala kolorów)."""

    plugin_name: str
    param_name: str
    min_value: float
    max_value: float
    values_by_params: Mapping[str, float]


def is_geometric_attack(attack: str) -> bool:
    """Czy atak (lub którykolwiek krok kaskady) jest atakiem geometrycznym (``GEOMETRIC_ATTACKS``)."""
    return any(step in GEOMETRIC_ATTACKS for step in str(attack).split(storage_mgr.CASCADE_SEPARATOR))


def degradation_groups(table: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Podział tabeli degradacji na niepuste grupy: ataki sygnałowe (z DL) oraz ataki geometryczne."""
    if table.empty:
        return []
    geometric_mask = table["attack"].map(is_geometric_attack)
    groups: list[tuple[str, pd.DataFrame]] = []
    signal = table[~geometric_mask]
    if not signal.empty:
        has_dl = any(_attack_family(str(name)) == attack_mgr.FAMILY_DL for name in signal["attack"].unique())
        groups.append((DEGRADATION_SIGNAL_DL_TITLE if has_dl else DEGRADATION_SIGNAL_TITLE, signal))
    geometric = table[geometric_mask]
    if not geometric.empty:
        groups.append((DEGRADATION_GEOMETRIC_TITLE, geometric))
    return groups


def _single_plugin_numeric_sweep(table: pd.DataFrame, workspace: Path = WORKSPACE_DIR) -> DegradationNumericSweep | None:
    """Przebieg jednego parametru liczbowego dla ramki obejmującej dokładnie jedną wtyczkę."""
    unique_params = list(dict.fromkeys(table["params"]))
    if len(unique_params) < 2:
        return None
    parsed = [(params, json.loads(params)) for params in unique_params]
    keys = list(dict.fromkeys(key for _, mapping in parsed for key in mapping))
    varying = [key for key in keys if len({storage_mgr.canonical_json(mapping.get(key)) for _, mapping in parsed}) > 1]
    if len(varying) != 1 or not all(varying[0] in mapping for _, mapping in parsed):
        return None
    param_name = varying[0]
    raw_values = [mapping[param_name] for _, mapping in parsed]
    if not all(isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(float(value)) for value in raw_values):
        return None
    values_by_params = {params: float(mapping[param_name]) for params, mapping in parsed}
    min_value = min(values_by_params.values())
    max_value = max(values_by_params.values())
    if min_value >= max_value:
        return None
    return DegradationNumericSweep(
        plugin_name=plugin_name(str(table["plugin"].iloc[0]), workspace),
        param_name=param_name,
        min_value=min_value,
        max_value=max_value,
        values_by_params=MappingProxyType(values_by_params),
    )


def degradation_numeric_sweep(table: pd.DataFrame, workspace: Path = WORKSPACE_DIR) -> DegradationNumericSweep | None:
    """Dane ciągłej skali kolorów, gdy tabela degradacji obejmuje 1 wtyczkę i co najmniej 2 wartości jednego parametru liczbowego."""
    if table.empty or table["plugin"].nunique() != 1:
        return None
    return _single_plugin_numeric_sweep(table, workspace)


def plugin_numeric_sweeps(table: pd.DataFrame, workspace: Path = WORKSPACE_DIR) -> dict[str, DegradationNumericSweep]:
    """Przebiegi jednego parametru liczbowego dla każdej wtyczki obecnej w tabeli (także przy wielu wtyczkach).

    Wtyczki o pojedynczym wariancie lub zmiennym parametrze nieliczbowym są pomijane – wykresy
    porównawcze prezentują je jako odniesienia obok wtyczek z przebiegiem parametru.
    """
    if table.empty or "plugin" not in table.columns or "params" not in table.columns:
        return {}
    sweeps: dict[str, DegradationNumericSweep] = {}
    for plugin in plugin_order(table["plugin"], workspace):
        subset = table[table["plugin"] == plugin]
        sweep = _single_plugin_numeric_sweep(subset, workspace)
        if sweep is not None:
            sweeps[plugin] = sweep
    return sweeps


def metric_bounds(metric: str | None) -> tuple[float | None, float | None]:
    """Granice dziedziny metryki dla przycinania krzywej aproksymacji (brak wartości ujemnych dla BER/czasów/PSNR)."""
    if metric is None:
        return None, None
    if metric in metrics.METRIC_DOMAINS:
        low, high = metrics.METRIC_DOMAINS[metric]
        return low, high
    if metric in APPROXIMATION_FLOOR_ZERO_METRICS:
        return 0.0, None
    return None, None


def approximation_curve(
    x_values: Sequence[float] | np.ndarray | pd.Series,
    y_values: Sequence[float] | np.ndarray | pd.Series,
    metric: str | None = None,
    frac: float = APPROXIMATION_FRAC,
    grid_points: int = APPROXIMATION_GRID_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Gładka linia aproksymacji LOESS (lokalna regresja wielomianowa z wagami trój sześciennymi) w zakresie danych.

    Krzywa nie ekstrapoluje poza ``[min(x), max(x)]``, obsługuje powtarzające się wartości ``x`` i przycina
    wynik do dziedziny metryki (``metric_bounds``). Dla mniej niż 3 różnych wartości ``x`` zwraca posortowane
    punkty (lub średnie po powtórzonych ``x``).
    """
    raw_x = np.asarray(x_values, dtype=float)
    raw_y = np.asarray(y_values, dtype=float)
    valid = np.isfinite(raw_x) & np.isfinite(raw_y)
    x = raw_x[valid]
    y = raw_y[valid]
    if len(x) < 2:
        return x, y
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if math.isclose(float(x[0]), float(x[-1]), rel_tol=0.0, abs_tol=1e-12):
        return np.array([float(x[0])]), np.array([float(np.mean(y))])
    unique_x = np.unique(x)
    if len(unique_x) == 2:
        means = np.array([float(np.mean(y[x == value])) for value in unique_x])
        return unique_x, means

    n = len(x)
    n_grid = max(32, min(grid_points, n * 4))
    grid = np.linspace(float(x[0]), float(x[-1]), n_grid)
    if len(unique_x) <= 6:
        grouped_y = np.array([float(np.mean(y[x == value])) for value in unique_x], dtype=float)
        smoothed = np.asarray(PchipInterpolator(unique_x, grouped_y)(grid), dtype=float)
    else:
        span = max(frac, min(0.65, 7.0 / n))
        neighbors = min(n, max(7, int(math.ceil(span * n))))
        smoothed = np.empty_like(grid)
        for index, x0 in enumerate(grid):
            distances = np.abs(x - x0)
            bandwidth = float(np.partition(distances, neighbors - 1)[neighbors - 1])
            if bandwidth <= 1e-12:
                smoothed[index] = float(np.mean(y[distances <= 1e-12]))
                continue
            scaled = np.clip(distances / (bandwidth * 1.0001), 0.0, 1.0)
            weights = (1.0 - scaled**3) ** 3
            active = weights > 0.0
            active_unique = len(np.unique(x[active]))
            degree = 2 if active_unique >= 4 else 1
            dx = (x[active] - x0) / bandwidth
            design = np.vstack([dx**power for power in range(degree + 1)]).T
            sqrt_w = np.sqrt(weights[active])
            try:
                coeffs, *_ = np.linalg.lstsq(design * sqrt_w[:, None], y[active] * sqrt_w, rcond=None)
                smoothed[index] = float(coeffs[0])
            except np.linalg.LinAlgError:
                smoothed[index] = float(np.average(y[active], weights=weights[active]))
    low, high = metric_bounds(metric)
    if low is not None:
        smoothed = np.maximum(smoothed, low)
    if high is not None:
        smoothed = np.minimum(smoothed, high)
    return grid, smoothed


def rgba_color(hex_color: str, alpha: float) -> str:
    """Konwersja koloru ``#rrggbb`` na zapis ``rgba(r, g, b, alpha)`` dla półprzezroczystych pasm niepewności."""
    cleaned = hex_color.lstrip("#")
    if len(cleaned) != 6:
        return hex_color
    red, green, blue = (int(cleaned[offset : offset + 2], 16) for offset in (0, 2, 4))
    return f"rgba({red}, {green}, {blue}, {alpha:.3f})"


def representative_series(
    table: pd.DataFrame,
    label_column: str = PLUGIN_LABEL_COLUMN,
    max_items: int = MAX_MARK_SERIES_PAGE,
    workspace: Path = WORKSPACE_DIR,
) -> list[str]:
    """Próbka przekrojowa wariantów dla dużej sesji: wszystkie wtyczki pojedyncze + równomierne punkty przebiegów.

    Gwarantuje obecność wtyczek odniesienia oraz krańców i środka każdego przebiegu bez przekraczania ``max_items``
    (chyba że samych wtyczek jest więcej niż ``max_items``, wtedy po 1 wariancie na wtyczkę).
    """
    all_labels = list(dict.fromkeys(table[label_column]))
    if len(all_labels) <= max_items:
        return all_labels
    by_plugin: list[tuple[str, list[str]]] = []
    for plugin in plugin_order(table["plugin"], workspace):
        labels = list(dict.fromkeys(table.loc[table["plugin"] == plugin, label_column]))
        if labels:
            by_plugin.append((plugin, labels))
    fixed_count = sum(1 for _, labels in by_plugin if len(labels) == 1)
    swept = [(plugin, labels) for plugin, labels in by_plugin if len(labels) > 1]
    remaining = max(len(swept), max_items - fixed_count)
    selected: list[str] = []
    swept_used = 0
    for plugin, labels in by_plugin:
        if len(labels) == 1:
            selected.append(labels[0])
            continue
        swept_left = len(swept) - swept_used
        quota = max(2, round(remaining / max(1, swept_left))) if remaining >= 2 else 1
        quota = min(quota, len(labels))
        indices = sorted({int(round(pos)) for pos in np.linspace(0, len(labels) - 1, quota)})
        selected.extend(labels[index] for index in indices)
        remaining = max(0, remaining - len(indices))
        swept_used += 1
    return selected


def degradation_sweep_note(sweep: DegradationNumericSweep) -> str:
    """Podpis ciągłej skali kolorów dla przebiegu jednego parametru wtyczki na wykresie degradacji (GUI i PDF)."""
    return (
        f"Skala kolorów: {sweep.plugin_name} ({sweep.param_name} od {sweep.min_value:g} do {sweep.max_value:g}); "
        "linia łączy punkty jednego wariantu ataku w kolejności parametru."
    )


def resolve_heatmap_colorscale(colorscale: str | None) -> str:
    """Waliduje nazwę percepcyjnej skali barw map ciepła (``HEATMAP_COLORSCALES``); ``None`` → ``DEFAULT_HEATMAP_COLORSCALE``."""
    resolved = DEFAULT_HEATMAP_COLORSCALE if colorscale is None else str(colorscale)
    if resolved not in HEATMAP_COLORSCALES:
        raise ValueError(f"Nieznana skala barw map ciepła {resolved!r}; dozwolone: {list(HEATMAP_COLORSCALES)}.")
    return resolved


def _srgb_luminance(rgb: tuple[float, float, float]) -> float:
    """Luminancja względna WCAG 2.2 dla składowych sRGB w ``[0, 1]``."""
    channels = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    cleaned = hex_color.lstrip("#")
    return tuple(int(cleaned[offset : offset + 2], 16) / 255.0 for offset in (0, 2, 4))  # type: ignore[return-value]


def wcag_contrast_ratio(first_hex: str, second_hex: str) -> float:
    """Współczynnik kontrastu WCAG 2.2 między dwoma kolorami ``#rrggbb`` (zakres ``[1.0, 21.0]``)."""
    first_lum = _srgb_luminance(_hex_to_rgb(first_hex))
    second_lum = _srgb_luminance(_hex_to_rgb(second_hex))
    lighter, darker = (first_lum, second_lum) if first_lum >= second_lum else (second_lum, first_lum)
    return (lighter + 0.05) / (darker + 0.05)


def heatmap_cell_text_color(
    value: float,
    zmin: float = 0.0,
    zmax: float = metrics.RANDOM_GUESS_BER,
    colorscale: str = DEFAULT_HEATMAP_COLORSCALE,
) -> str:
    """Kolor tekstu w komórce mapy ciepła gwarantujący kontrast WCAG 2.2 ≥ 4.5:1.

    Preferuje kolory motywu (``LIGHT_TEXT_HEX`` ``#F8FAFC`` albo ``DARK_TEXT_HEX`` ``#0F172A``), a dla
    komórek o pośredniej luminancji (np. środek skali ``cividis``) przechodzi na ``#FFFFFF`` lub ``#000000``,
    co matematycznie gwarantuje kontrast ≥ 4.58:1 dla dowolnego koloru w przestrzeni sRGB. Komórka bez
    wyniku (``NaN``) ma tło ``MISSING_CELL_COLOR``, więc dostaje ``DARK_TEXT_HEX``.
    """
    if not math.isfinite(value):
        return DARK_TEXT_HEX
    cmap = matplotlib.colormaps[resolve_heatmap_colorscale(colorscale)]
    span = zmax - zmin
    norm = 0.0 if span <= 0.0 else float(np.clip((value - zmin) / span, 0.0, 1.0))
    cell_hex = to_hex(cmap(norm)[:3])
    light_cr = wcag_contrast_ratio(LIGHT_TEXT_HEX, cell_hex)
    dark_cr = wcag_contrast_ratio(DARK_TEXT_HEX, cell_hex)
    best_theme = LIGHT_TEXT_HEX if light_cr >= dark_cr else DARK_TEXT_HEX
    if max(light_cr, dark_cr) >= 4.5:
        return best_theme
    return "#FFFFFF" if wcag_contrast_ratio("#FFFFFF", cell_hex) >= wcag_contrast_ratio("#000000", cell_hex) else "#000000"


def series_encoding(index: int, *, backend: str = "plotly") -> tuple[str, str]:
    """Redundantna para ``(marker, styl linii)`` dla serii o indeksie ``index`` (``backend``: ``plotly`` albo ``pdf``)."""
    markers = PLOTLY_SERIES_MARKERS if backend == "plotly" else PDF_SERIES_MARKERS
    dashes = PLOTLY_LINE_DASHES if backend == "plotly" else PDF_LINE_STYLES
    marker = markers[index % len(markers)]
    dash = dashes[(index + index // len(markers)) % len(dashes)]
    return marker, dash


def variant_color(base_hex: str, variant: int, total: int, *, dark_theme: bool = False) -> str:
    """Odcień koloru bazowego dla wariantu (``0..total-1``); przy pojedynczym wariancie zwraca ``base_hex`` bez zmian.

    Dla motywu ciemnego (``dark_theme=True``) jasność jest utrzymywana w ``[0.54, 0.84]``, a dla białego druku
    PDF w ``[0.20, 0.54]``, aby zachować czytelny kontrast WCAG 2.2 ≥ 3:1 na tle docelowym.
    """
    if total <= 1:
        return base_hex
    red, green, blue = _hex_to_rgb(base_hex)
    hue, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
    min_l, max_l = (0.54, 0.84) if dark_theme else (0.20, 0.54)
    low = max(min_l, lightness - 0.14)
    high = min(max_l, lightness + 0.14)
    if high <= low:
        low, high = min_l, max_l
    shifted = low + (high - low) * (variant / (total - 1))
    out_r, out_g, out_b = colorsys.hls_to_rgb(hue, shifted, saturation)
    return f"#{round(out_r * 255):02x}{round(out_g * 255):02x}{round(out_b * 255):02x}"


def geometric_note(attacks: Iterable[str]) -> str:
    """Zastrzeżenie wykresu odporności a degradacji obrazu po ataku; pusty napis, gdy wśród ataków nie ma geometrycznych.

    Ataki geometryczne (``GEOMETRIC_ATTACKS``, także jako krok kaskady) przesuwają treść obrazu, więc ich PSNR
    po ataku nie jest porównywalny z PSNR po ataku sygnałowym.
    """
    steps = {step for attack in attacks for step in str(attack).split(storage_mgr.CASCADE_SEPARATOR)}
    present = [attack for attack in GEOMETRIC_ATTACKS if attack in steps]
    if not present:
        return ""
    return (
        f"Zastrzeżenie: PSNR po ataku geometrycznym ({', '.join(present)}) porównuje piksele w tych samych współrzędnych, "
        "więc obejmuje także przesunięcie treści (utratę synchronizacji), a nie tylko degradację widoczną dla oka. "
        "Porównuj punkty w obrębie jednego rodzaju ataku, nie między atakami geometrycznymi i sygnałowymi."
    )


def whiskers(table: pd.DataFrame, metric: str) -> tuple[pd.Series, pd.Series]:
    """Długości wąsów min–max metryki tabeli scenariusza: (średnia − min, max − średnia); brak wartości → 0."""
    return _whisker_lengths(table, metric, MIN_SUFFIX, MAX_SUFFIX)


def confidence_whiskers(table: pd.DataFrame, metric: str) -> tuple[pd.Series, pd.Series]:
    """Długości wąsów 95% CI (wykres kompromisu): (średnia − dolna granica, górna granica − średnia); brak CI → 0."""
    return _whisker_lengths(table, metric, CI_LOW_SUFFIX, CI_HIGH_SUFFIX)


def uncertainty_bounds(table: pd.DataFrame, metric: str, mode: str = DEFAULT_UNCERTAINTY_MODE) -> tuple[pd.Series, pd.Series]:
    """Dolna i górna granica przedziału niepewności (``95% CI``, ``IQR [Q1–Q3]`` albo ``min–max``); ``NaN`` dla ``n < 2``."""
    suffixes = {
        UNCERTAINTY_CI: (CI_LOW_SUFFIX, CI_HIGH_SUFFIX),
        UNCERTAINTY_IQR: (Q1_SUFFIX, Q3_SUFFIX),
        UNCERTAINTY_MINMAX: (MIN_SUFFIX, MAX_SUFFIX),
    }
    if mode not in suffixes:
        raise ValueError(f"Nieznany tryb niepewności {mode!r}; dozwolone: {list(suffixes)}.")
    low_col, high_col = (f"{metric}{suffix}" for suffix in suffixes[mode])
    if low_col not in table.columns or high_col not in table.columns:
        empty = pd.Series(np.nan, index=table.index, dtype=float)
        return empty, empty
    low = pd.to_numeric(table[low_col], errors="coerce").astype(float)
    high = pd.to_numeric(table[high_col], errors="coerce").astype(float)
    if SUMMARY_COUNT_COLUMN in table.columns:
        single = pd.to_numeric(table[SUMMARY_COUNT_COLUMN], errors="coerce").fillna(0) < 2
        low = low.mask(single)
        high = high.mask(single)
    return low, high


def uncertainty_whiskers(table: pd.DataFrame, metric: str, mode: str = DEFAULT_UNCERTAINTY_MODE) -> tuple[pd.Series, pd.Series]:
    """Długości wąsów ``(dół, góra)`` względem średniej dla wybranego trybu niepewności; ``0.0`` dla ``n < 2``."""
    low, high = uncertainty_bounds(table, metric, mode)
    mean = pd.to_numeric(table[f"{metric}{MEAN_SUFFIX}"], errors="coerce").astype(float)
    lower = (mean - low).clip(lower=0.0).fillna(0.0)
    upper = (high - mean).clip(lower=0.0).fillna(0.0)
    return lower, upper


def pareto_frontier(table: pd.DataFrame, x_column: str, y_column: str) -> pd.DataFrame:
    """Empiryczna frontiera Pareto (maksymalizacja ``x_column`` = PSNR, minimalizacja ``y_column`` = BER).

    Zwraca podzbiór niezdominowanych wierszy posortowany rosnąco po ``x_column``.
    """
    if table.empty or x_column not in table.columns or y_column not in table.columns:
        return table.iloc[0:0].copy()
    x_num = pd.to_numeric(table[x_column], errors="coerce")
    y_num = pd.to_numeric(table[y_column], errors="coerce")
    valid = table[np.isfinite(x_num) & np.isfinite(y_num)].copy()
    if valid.empty:
        return valid
    ordered = valid.assign(_px=x_num.loc[valid.index], _py=y_num.loc[valid.index]).sort_values(
        ["_px", "_py"], ascending=[False, True], kind="stable"
    )
    kept_indices: list[Any] = []
    best_y = math.inf
    last_x = math.nan
    for idx, row in ordered.iterrows():
        x_val = float(row["_px"])
        y_val = float(row["_py"])
        if y_val < best_y - 1e-12 or (math.isclose(x_val, last_x, abs_tol=1e-12) and math.isclose(y_val, best_y, abs_tol=1e-12)):
            kept_indices.append(idx)
            best_y = min(best_y, y_val)
            last_x = x_val
    return table.loc[kept_indices].sort_values(x_column, ascending=True, kind="stable").reset_index(drop=True)


def attack_subfamily(attack: str) -> str | None:
    """Podrodzina ataku (``signal``, ``geometric``, ``cascades``, ``dl``); ``None`` dla ``none`` lub nieznanej nazwy."""
    if attack == NO_ATTACK:
        return None
    family = _attack_family(attack)
    if family is None:
        return None
    if family == attack_mgr.FAMILY_DL:
        return SUBFAMILY_DL
    if storage_mgr.CASCADE_SEPARATOR in str(attack):
        return SUBFAMILY_CASCADES
    if is_geometric_attack(attack):
        return SUBFAMILY_GEOMETRIC
    return SUBFAMILY_SIGNAL


def available_attack_subfamilies(results: pd.DataFrame) -> list[str]:
    """Podrodziny ataków obecne w ``results`` w ustalonej kolejności ``ATTACK_SUBFAMILIES``."""
    if results.empty or "attack" not in results.columns:
        return []
    present: set[str] = set()
    for attack in results["attack"].unique():
        sub = attack_subfamily(str(attack))
        if sub is None:
            continue
        present.add(sub)
        if sub != SUBFAMILY_DL:
            present.add(SUBFAMILY_CLASSICAL_ALL)
    return [key for key in ATTACK_SUBFAMILIES if key in present]


def _matches_subfamily(attack: str, subfamily: str) -> bool:
    sub = attack_subfamily(attack)
    if sub is None:
        return False
    if subfamily == SUBFAMILY_CLASSICAL_ALL:
        return sub != SUBFAMILY_DL
    return sub == subfamily


def tradeoff_subfamily_table(
    results: pd.DataFrame,
    subfamilies: Sequence[str] | None = None,
    workspace: Path = WORKSPACE_DIR,
) -> pd.DataFrame:
    """Tabela kompromisu PSNR vs równo ważony BER osobno dla wskazanych podrodzin ataków.

    Zwraca postać długą z kolumnami ``subfamily``, ``subfamily_label``, statystykami ``psnr_*``,
    ``ber_*`` (w tym 95% CI, Q1/mediana/Q3, min–max) oraz ``n`` i ``n_attacks``.
    """
    quality_metric, robustness_metric = SCENARIO_METRICS[SCENARIO_TRADEOFF]
    selected = list(subfamilies) if subfamilies is not None else available_attack_subfamilies(results)
    base_columns = [
        *SERIES_COLUMNS,
        PLUGIN_LABEL_COLUMN,
        SUBFAMILY_COLUMN,
        SUBFAMILY_LABEL_COLUMN,
        *_metric_columns((quality_metric,)),
        *_family_columns(robustness_metric),
    ]
    baseline = results[results["attack"] == NO_ATTACK]
    attacked = results[results["attack"] != NO_ATTACK]
    if baseline.empty or attacked.empty or not selected:
        return pd.DataFrame(columns=base_columns)
    quality = _baseline_quality_summary(baseline, quality_metric)
    labels = _plugin_labels(results, workspace)
    parts: list[pd.DataFrame] = []
    for subfamily in selected:
        if subfamily not in ATTACK_SUBFAMILIES:
            raise ValueError(f"Nieznana podrodzina ataków {subfamily!r}; dozwolone: {list(ATTACK_SUBFAMILIES)}.")
        sub_rows = attacked[attacked["attack"].map(lambda name, sf=subfamily: _matches_subfamily(str(name), sf))]
        if sub_rows.empty:
            continue
        robustness = _equal_weight_robustness(sub_rows, robustness_metric)
        merged = quality.merge(robustness, on=list(SERIES_COLUMNS), how="inner")
        if merged.empty:
            continue
        merged[PLUGIN_LABEL_COLUMN] = [labels[(plugin, params)] for plugin, params in zip(merged["plugin"], merged["params"])]
        merged[SUBFAMILY_COLUMN] = subfamily
        merged[SUBFAMILY_LABEL_COLUMN] = ATTACK_SUBFAMILIES[subfamily]
        parts.append(_sorted(merged, ("plugin", "params"), workspace)[base_columns])
    if not parts:
        return pd.DataFrame(columns=base_columns)
    return pd.concat(parts, ignore_index=True)


def subfamily_summary_table(results: pd.DataFrame, workspace: Path = WORKSPACE_DIR) -> pd.DataFrame:
    """Podsumowanie odporności w podziale na obecne podrodziny ataków (wiersz na wariant wtyczki)."""
    long_table = tradeoff_subfamily_table(results, workspace=workspace)
    if long_table.empty:
        return pd.DataFrame()
    present = [sf for sf in ATTACK_SUBFAMILIES if sf in set(long_table[SUBFAMILY_COLUMN])]
    series_rows = (
        long_table[["plugin", "params", PLUGIN_LABEL_COLUMN, "psnr_mean", "psnr_std", "psnr_ci_low", "psnr_ci_high"]]
        .drop_duplicates(subset=["plugin", "params"])
        .reset_index(drop=True)
    )
    records: list[dict[str, Any]] = []
    for row in series_rows.to_dict("records"):
        record: dict[str, Any] = {
            "plugin": row[PLUGIN_LABEL_COLUMN],
            "PSNR [dB] (none)": _with_second_line(
                format_mean_std("psnr", row["psnr_mean"], row["psnr_std"]),
                format_confidence_interval("psnr", row["psnr_ci_low"], row["psnr_ci_high"]),
                " ",
            ),
        }
        subset = long_table[(long_table["plugin"] == row["plugin"]) & (long_table["params"] == row["params"])]
        for sf in present:
            match = subset[subset[SUBFAMILY_COLUMN] == sf]
            label = f"BER: {ATTACK_SUBFAMILIES[sf]}"
            if match.empty:
                record[label] = MISSING_VALUE
            else:
                item = match.iloc[0]
                cell = _with_second_line(
                    format_mean_std("ber", item["ber_mean"], item["ber_std"]),
                    format_confidence_interval("ber", item["ber_ci_low"], item["ber_ci_high"]),
                    " ",
                )
                record[label] = f"{cell} (k={int(item[ATTACK_COUNT_COLUMN])})"
        records.append(record)
    return pd.DataFrame(records)


def attack_strength_param(points: pd.DataFrame) -> tuple[str, pd.Series] | None:
    """Wykrywa pojedynczy liczbowy parametr siły ataku (bez ``seed`` i ``bool``) zmieniający się w grupie ataku.

    Używane przez wykres degradacji WAVES do sortowania łamanej w kolejności parametru siły ataku
    zamiast sortowania po zaszumionym ``attack_psnr``.
    """
    if points.empty or "attack" not in points.columns or "attack_params" not in points.columns:
        return None
    if points["attack"].nunique() != 1:
        return None
    attack_name = str(points["attack"].iloc[0])
    if storage_mgr.CASCADE_SEPARATOR in attack_name or attack_name == NO_ATTACK:
        return None
    unique_raw = list(dict.fromkeys(points["attack_params"]))
    if len(unique_raw) < 2:
        return None
    parsed = [_single_step_params(str(raw)) for raw in unique_raw]
    if any(not mapping for mapping in parsed):
        return None
    keys = list(dict.fromkeys(key for mapping in parsed for key in mapping if key != "seed"))
    varying = [
        key
        for key in keys
        if len({storage_mgr.canonical_json(mapping.get(key)) for mapping in parsed}) > 1
        and all(
            key in mapping
            and isinstance(mapping[key], int | float)
            and not isinstance(mapping[key], bool)
            and math.isfinite(float(mapping[key]))
            for mapping in parsed
        )
    ]
    if len(varying) != 1:
        return None
    param = varying[0]
    values = points["attack_params"].map(lambda raw: float(_single_step_params(str(raw))[param]))
    return param, values


def attack_strength_table(
    table: pd.DataFrame,
    x_metric: str = "attack_psnr",
    ber_threshold: float = metrics.BER_MAX_ATTACKED,
    workspace: Path = WORKSPACE_DIR,
) -> pd.DataFrame:
    """Tabela siły ataku WAVES (``PSNR@BER=0.15`` albo ``SSIM@BER=0.15``) dla przebiegów parametru ataku.

    Dla każdej pary (wariant algorytmu, atak) z przebiegiem parametru siły (≥ 2 punkty) wyznacza liniowo
    interpolowaną wartość jakości po ataku przy przekroczeniu progu ``ber_threshold`` (domyślnie ``0.15``).
    """
    metric_short = "PSNR" if x_metric == "attack_psnr" else "SSIM"
    unit = " [dB]" if x_metric == "attack_psnr" else ""
    target_col = f"{metric_short}@BER={ber_threshold:.2f}{unit}"
    x_col = f"{x_metric}{MEAN_SUFFIX}"
    y_col = f"ber{MEAN_SUFFIX}"
    columns = [
        SERIES_AXIS_TITLE,
        "Atak",
        "Parametr",
        "Warianty",
        target_col,
        "Zakres BER",
        f"Zakres {metric_short}{unit}",
    ]
    if table.empty or x_col not in table.columns or y_col not in table.columns:
        return pd.DataFrame(columns=columns)
    x_decimals = METRIC_DECIMALS[x_metric]
    ber_decimals = METRIC_DECIMALS["ber"]
    records: list[dict[str, Any]] = []
    for (plugin, params, attack), points in table.groupby(["plugin", "params", "attack"], sort=False):
        sweep = attack_strength_param(points)
        if sweep is None:
            continue
        param_name, param_vals = sweep
        ordered = points.assign(_p=param_vals).sort_values("_p", kind="stable")
        xs = pd.to_numeric(ordered[x_col], errors="coerce").to_numpy(dtype=float)
        ys = pd.to_numeric(ordered[y_col], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(xs) & np.isfinite(ys)
        xs, ys = xs[valid], ys[valid]
        if len(xs) < 2:
            continue
        # Porządkujemy od słabszego ataku (wyższa jakość obrazu) do silniejszego, zachowując kolejność parametru.
        if xs[0] < xs[-1]:
            xs, ys = xs[::-1], ys[::-1]
        if np.all(ys <= ber_threshold):
            crossing = f"< {format_number(float(np.min(xs)), x_decimals)} (odporny)"
        elif np.all(ys > ber_threshold):
            crossing = f"> {format_number(float(np.max(xs)), x_decimals)} (powyżej progu)"
        else:
            interpolated = math.nan
            for idx in range(len(xs) - 1):
                y0, y1 = float(ys[idx]), float(ys[idx + 1])
                if (y0 <= ber_threshold <= y1) or (y1 <= ber_threshold <= y0):
                    if math.isclose(y0, y1, abs_tol=1e-12):
                        interpolated = float(xs[idx])
                    else:
                        t = (ber_threshold - y0) / (y1 - y0)
                        interpolated = float(xs[idx] + t * (xs[idx + 1] - xs[idx]))
                    break
            crossing = format_number(interpolated, x_decimals)
        label = str(ordered[PLUGIN_LABEL_COLUMN].iloc[0]) if PLUGIN_LABEL_COLUMN in ordered.columns else plugin_name(str(plugin), workspace)
        records.append(
            {
                SERIES_AXIS_TITLE: label,
                "Atak": str(attack),
                "Parametr": param_name,
                "Warianty": len(xs),
                target_col: crossing,
                "Zakres BER": f"{format_number(float(np.min(ys)), ber_decimals)} – {format_number(float(np.max(ys)), ber_decimals)}",
                f"Zakres {metric_short}{unit}": f"{format_number(float(np.min(xs)), x_decimals)} – {format_number(float(np.max(xs)), x_decimals)}",
            }
        )
    return pd.DataFrame(records, columns=columns)


def degradation_with_tpr(degradation_table: pd.DataFrame, tpr_table: pd.DataFrame) -> pd.DataFrame:
    """Dołącza ``TPR@0.1%FPR`` (kolumna ``tpr_at_target_mean``) do tabeli degradacji WAVES."""
    if degradation_table.empty or tpr_table.empty or TPR_AT_FPR_METRIC not in tpr_table.columns:
        return degradation_table
    keys = list(SUMMARY_GROUP_COLUMNS)
    tpr_slice = tpr_table[[*keys, TPR_AT_FPR_METRIC]].drop_duplicates(subset=keys).rename(
        columns={TPR_AT_FPR_METRIC: f"{TPR_AT_FPR_METRIC}{MEAN_SUFFIX}"}
    )
    return degradation_table.merge(tpr_slice, on=keys, how="left")


def plugin_param_references(
    results: pd.DataFrame,
    scenario: Scenario,
    workspace: Path = WORKSPACE_DIR,
) -> pd.DataFrame:
    """Stałe wtyczki referencyjne (bez przebiegu liczbowego w sesji) do rysowania poziomych linii w ``plugin_param``."""
    if results.empty or scenario.kind != SCENARIO_PLUGIN_PARAM:
        return pd.DataFrame()
    sweeps = plugin_numeric_sweeps(results, workspace)
    ref_plugins = [plugin for plugin in plugin_order(results["plugin"], workspace) if plugin != scenario.plugin and plugin not in sweeps]
    if not ref_plugins:
        return pd.DataFrame()
    mask = results["plugin"].isin(ref_plugins)
    return _summary_table(results, mask, scenario, workspace, sort_order=("plugin", "params", "attack", "attack_params"))


def should_use_log_timing(table: pd.DataFrame, metrics_to_check: Sequence[str] = ("embed_time_s", "extract_time_s")) -> bool:
    """Czy rozpiętość dodatnich czasów osiąga ≥ 2 rzędy wielkości (sugestia skali ``log10``)."""
    positives: list[float] = []
    for metric in metrics_to_check:
        col = f"{metric}{MEAN_SUFFIX}"
        if col in table.columns:
            vals = pd.to_numeric(table[col], errors="coerce").to_numpy(dtype=float)
            positives.extend(float(v) for v in vals if math.isfinite(v) and v > 0.0)
    if len(positives) < 2:
        return False
    return (max(positives) / min(positives)) >= TIMING_LOG_SPAN_RATIO


def metric_of_column(column: str) -> str:
    """Metryka kolumny tabeli scenariusza (``ber_ci_low`` → ``ber``, ``ber_attack_std`` → ``ber``, ``dl_ber_mean`` → ``ber``);
    inna kolumna – bez zmian (poza przedrostkiem rodziny DL)."""
    unprefixed = column.removeprefix(DL_COLUMN_PREFIX)
    for suffix in (*ATTACK_SPREAD_SUFFIXES, *STATISTIC_SUFFIXES):
        if unprefixed.endswith(suffix):
            return unprefixed.removesuffix(suffix)
    return unprefixed


def tradeoff_families(table: pd.DataFrame) -> pd.DataFrame:
    """Tabela kompromisu w postaci długiej: wiersz na wariant wtyczki × rodzinę ataków z co najmniej jedną kategorią.

    Kolumny agregatu rodziny DL (``dl_…``) przyjmują nazwy kolumn rodziny klasycznej, więc wykres i dymek
    czytają jedną parę kolumn ``<metryka>_mean``, ``n_attacks``; pozostałe kolumny (PSNR osadzenia, etykiety)
    są wspólne. ``family`` – rodzina (``attack_mgr.FAMILY_*``), ``family_label`` – jej opis. Rodziny
    w kolejności ``FAMILIES``.
    """
    robustness_metric = SCENARIO_METRICS[SCENARIO_TRADEOFF][1]
    columns = _family_columns(robustness_metric)
    family_columns = {family: _prefixed(columns, family) for family in FAMILIES}
    parts = []
    for family in FAMILIES:
        others = [column for other in FAMILIES if other != family for column in family_columns[other] if column in table.columns]
        part = table.drop(columns=others).rename(columns=dict(zip(family_columns[family], columns, strict=True)))
        parts.append(
            part[pd.to_numeric(part[ATTACK_COUNT_COLUMN]) > 0].assign(
                **{FAMILY_COLUMN: family, FAMILY_LABEL_COLUMN: FAMILY_LABELS[family]}
            )
        )
    return pd.concat(parts, ignore_index=True)[list(parts[0].columns)]


def family_series_label(name: str, family: str) -> str:
    """Etykieta serii algorytmu w rodzinie ataków (wykres kompromisu): „LSB · ataki klasyczne”, „LSB · ataki DL”."""
    return f"{name} · {FAMILY_LABELS[family]}"


def family_category_chips(families: pd.DataFrame) -> list[str]:
    """Chipy liczby kategorii ataków każdej rodziny obecnej w ``tradeoff_families``: „kategorie (ataki DL) = 2”."""
    return [
        f"kategorie ({FAMILY_LABELS[family]}) = {format_count_range(rows[ATTACK_COUNT_COLUMN])}"
        for family, rows in families.groupby(FAMILY_COLUMN, sort=False)
    ]


def format_count_range(counts: pd.Series) -> str:
    """Liczebność chipu: jedna wartość albo zakres „min–max”."""
    low, high = int(counts.min()), int(counts.max())
    return f"{low}" if low == high else f"{low}–{high}"


def enlarge_logo(logo: np.ndarray, size: int) -> np.ndarray:
    """Logo binarne powiększone całkowitą krotnością (``np.repeat``) do około ``size`` px, bez interpolacji."""
    factor = max(1, size // logo.shape[0])
    return np.repeat(np.repeat(logo, factor, axis=0), factor, axis=1)


def reference_logo(manifest: Mapping[str, Any], image_name: str) -> np.ndarray:
    """Znak wzorcowy obrazu sesji w rozmiarze profilu: logo po binaryzacji albo bity trybu ``random`` jako obraz.

    Raises:
        OSError: Brak pliku logo z manifestu.
        ValueError: Uszkodzone logo albo nieznany profil lub tryb ładunku.
    """
    profile = payload_mgr.get_profile(str(manifest["profile"]))
    bits = engine.PayloadSpec(**manifest["payload"]).bits(image_name, profile)
    return payload_mgr.bits_to_logo(bits, profile)


def has_values(table: pd.DataFrame, column: str) -> bool:
    """Czy kolumna tabeli ma choć jedną wartość skończoną (np. ``attack_psnr_mean`` starszej sesji – nie)."""
    if column not in table.columns:
        return False
    return bool(np.isfinite(pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=float)).any())


def recovered_mark_path(session: Path, row: Mapping[str, Any]) -> Path:
    """Odzyskane logo ``3_extracted/`` sesji ``session`` dla wiersza ``results.csv`` (albo tabeli znaków)."""
    embedded = storage_mgr.embedded_stem(row["image"], row["plugin"], json.loads(row["params"]))
    stem = storage_mgr.attacked_stem(embedded, row_cascade(row))
    return Path(session) / storage_mgr.EXTRACTED_STAGE / f"{stem}{storage_mgr.IMAGE_SUFFIX}"


@dataclass(frozen=True)
class SessionComparison:
    """Zestawienie dwóch sesji (zakładka Analiza, ``report --compare``).

    ``overview`` – wiersz na wariant wtyczki (``COMPARISON_KEY_COLUMNS``): ``capacity_bits``, ``bpp``,
    ``psnr_mean`` osadzenia i ``ber_mean`` po atakach równo ważony po kategoriach (jak wykres kompromisu),
    z granicami 95% CI PSNR i BER oraz ``n``; ``attacks`` – wiersz na wariant wtyczki × wariant ataku
    (z ``none``): ``ber_mean``, ``ncc_mean`` i ``n``. Kolumna ``<miara>_1`` należy do sesji 1, ``_2`` –
    do sesji 2, ``_delta`` = sesja 2 − sesja 1; wariant obecny tylko w jednej sesji ma ``NaN`` po drugiej stronie.
    """

    overview: pd.DataFrame
    attacks: pd.DataFrame


def compare_sessions(first: pd.DataFrame, second: pd.DataFrame, workspace: Path = WORKSPACE_DIR) -> SessionComparison:
    """Zestawienie wyników dwóch sesji o tym samym zbiorze obrazów, np. Profil A vs Profil B.

    Args:
        first: Wiersze ``results.csv`` sesji 1.
        second: Wiersze ``results.csv`` sesji 2.
        workspace: Katalog roboczy rejestru wtyczek (kolejność wierszy i nazwy algorytmów).

    Raises:
        ValueError: Pusta sesja albo różne zbiory obrazów (zestawienie porównuje te same nośniki).
    """
    if first.empty or second.empty:
        raise ValueError("Zestawienie wymaga wyników (results.csv) w obu sesjach.")
    first_images, second_images = set(first[IMAGE_COLUMN]), set(second[IMAGE_COLUMN])
    if first_images != second_images:
        raise ValueError(
            "Sesje mają różne zbiory obrazów – zestawienie porównuje te same nośniki: "
            f"tylko w sesji 1: {sorted(first_images - second_images) or MISSING_VALUE}; "
            f"tylko w sesji 2: {sorted(second_images - first_images) or MISSING_VALUE}."
        )
    labels = _plugin_labels(pd.concat([first, second], ignore_index=True), workspace)
    overview = _paired(
        _comparison_overview(first), _comparison_overview(second), COMPARISON_KEY_COLUMNS, COMPARISON_OVERVIEW_METRICS
    )
    attack_keys = (*COMPARISON_KEY_COLUMNS, "attack", "attack_params")
    attacks = _paired(_comparison_attacks(first), _comparison_attacks(second), attack_keys, COMPARISON_ATTACK_METRICS)
    overview[PLUGIN_LABEL_COLUMN] = [labels[key] for key in zip(overview["plugin"], overview["params"])]
    attacks[PLUGIN_LABEL_COLUMN] = [labels[key] for key in zip(attacks["plugin"], attacks["params"])]
    attacks[ATTACK_LABEL_COLUMN] = [attack_label(attack, params) for attack, params in zip(attacks["attack"], attacks["attack_params"])]
    return SessionComparison(_sorted(overview, COMPARISON_KEY_COLUMNS, workspace), _sorted(attacks, attack_keys, workspace))


def format_comparison(table: pd.DataFrame, measures: Sequence[str], line_separator: str = CELL_LINE_SEPARATOR) -> pd.DataFrame:
    """Tabela zestawienia jako tekst (CLI i GUI): kolumny kluczy, ``n`` i miary w postaci „sesja 1 → sesja 2” + „Δ …”.

    Miara rodziny ataków DL (przedrostek ``dl_``) bez wartości w obu sesjach jest pomijana, więc zestawienie
    sesji bez ataków DL ma te same kolumny co przed wprowadzeniem rodziny DL.

    Args:
        table: ``SessionComparison.overview`` albo ``SessionComparison.attacks``.
        measures: Miary tabeli (``COMPARISON_OVERVIEW_METRICS`` albo ``COMPARISON_ATTACK_METRICS``).
        line_separator: Separator linii komórki: nowa linia w CLI, spacja w GUI.
    """
    keys = [column for column in (*COMPARISON_KEY_COLUMNS, "attack", "attack_params") if column in table.columns]
    text = table[keys].astype(str)
    text[SUMMARY_COUNT_COLUMN] = [
        f"{_format_count(first)} → {_format_count(second)}"
        for first, second in zip(table[f"{SUMMARY_COUNT_COLUMN}{FIRST_SUFFIX}"], table[f"{SUMMARY_COUNT_COLUMN}{SECOND_SUFFIX}"])
    ]
    for measure in measures:
        if measure.startswith(DL_COLUMN_PREFIX) and not any(
            has_values(table, f"{measure}{suffix}") for suffix in (FIRST_SUFFIX, SECOND_SUFFIX)
        ):
            continue
        decimals = COMPARISON_DECIMALS[measure]
        cells = zip(table[f"{measure}{FIRST_SUFFIX}"], table[f"{measure}{SECOND_SUFFIX}"], table[f"{measure}{DELTA_SUFFIX}"])
        text[measure] = [
            _with_second_line(
                f"{format_number(first, decimals)} → {format_number(second, decimals)}",
                "" if pd.isna(delta) else f"Δ {_format_signed(delta, decimals)}",
                line_separator,
            )
            for first, second, delta in cells
        ]
    return text.reset_index(drop=True)


def fpr_tables(fpr_results: pd.DataFrame, results: pd.DataFrame | None = None, workspace: Path = WORKSPACE_DIR) -> FprTables:
    """Wartości kafelka planu FPR z ``fpr_results.csv`` i opcjonalnie ``results.csv`` tej samej sesji.

    Args:
        fpr_results: Wiersze ``fpr_results.csv`` (obrazy nieznakowane).
        results: Wiersze ``results.csv`` (obrazy ze znakiem) – zestawienie ``TPR@FPR``; ``None`` albo
            pusta ramka – tabela ``tpr`` pusta.
        workspace: Katalog roboczy rejestru wtyczek (kolejność wierszy i nazwy algorytmów).
    """
    labels = _plugin_labels(fpr_results, workspace) if not fpr_results.empty else {}
    rows = _sorted(fpr_results, ("plugin", "params", IMAGE_COLUMN), workspace) if not fpr_results.empty else fpr_results
    rows = rows.assign(**{PLUGIN_LABEL_COLUMN: [labels[key] for key in zip(rows["plugin"], rows["params"])]})
    summary = metrics.summarize_fpr(fpr_results)
    if not summary.empty:
        summary = _sorted(summary, ("plugin", "params"), workspace)
    summary = summary.assign(**{PLUGIN_LABEL_COLUMN: [labels[key] for key in zip(summary["plugin"], summary["params"])]})
    tpr = pd.DataFrame(columns=[*metrics.TPR_SUMMARY_COLUMNS, PLUGIN_LABEL_COLUMN, ATTACK_LABEL_COLUMN])
    if results is not None and not results.empty and not fpr_results.empty:
        paired = metrics.summarize_tpr_at_fpr(results, fpr_results)
        if not paired.empty:
            tpr = _sorted(_with_labels(paired, results, workspace), ("plugin", "params", "attack", "attack_params"), workspace)
    return FprTables(rows, summary, _fpr_curve(fpr_results, summary), tpr)


def format_fpr_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Podsumowanie planu FPR jako tekst (CLI, PDF i GUI): kolumny ``FPR_TEXT_COLUMNS``.

    Komórka ``fpr`` podaje udział i górną granicę 95% przedziału Wilsona (``format_fpr_with_upper_bound``).
    """
    ber_decimals = METRIC_DECIMALS["ber"]
    text = pd.DataFrame(
        {
            "plugin": summary["plugin"].astype(str),
            "params": summary["params"].astype(str),
            SUMMARY_COUNT_COLUMN: summary[SUMMARY_COUNT_COLUMN].astype(int).astype(str),
            "capacity_bits": summary["capacity_bits"].astype(int).astype(str),
            metrics.FALSE_POSITIVES_COLUMN: summary[metrics.FALSE_POSITIVES_COLUMN].astype(int).astype(str),
            metrics.FPR_COLUMN: [
                format_fpr_with_upper_bound(false_positives, count)
                for false_positives, count in zip(summary[metrics.FALSE_POSITIVES_COLUMN], summary[SUMMARY_COUNT_COLUMN])
            ],
            "ber": [format_mean_std("ber", mean, std) for mean, std in zip(summary["ber_mean"], summary["ber_std"])],
            BER_RANGE_COLUMN: [
                f"{format_number(low, ber_decimals)} – {format_number(high, ber_decimals)}"
                for low, high in zip(summary["ber_min"], summary["ber_max"])
            ],
            "ncc": [format_mean_std("ncc", mean, std) for mean, std in zip(summary["ncc_mean"], summary["ncc_std"])],
            metrics.TAU_AT_TARGET_COLUMN: [format_number(value, TAU_DECIMALS) for value in summary[metrics.TAU_AT_TARGET_COLUMN]],
            BINOMIAL_FPR_COLUMN: [format_log10_probability(value) for value in summary[metrics.BINOMIAL_FPR_LOG10_COLUMN]],
            metrics.BINOMIAL_TAU_COLUMN: [
                format_number(value, BINOMIAL_TAU_DECIMALS) for value in summary[metrics.BINOMIAL_TAU_COLUMN]
            ],
        },
        columns=list(FPR_TEXT_COLUMNS),
    )
    return text.reset_index(drop=True)


def format_fpr_with_upper_bound(false_positives: int, count: int) -> str:
    """Empiryczny FPR ``k/n`` z górną granicą 95% przedziału Wilsona, np. ``0.000 (≤ 0.037)`` dla ``0/100``."""
    _, upper = metrics.wilson_interval(int(false_positives), int(count))
    return f"{format_number(int(false_positives) / int(count), RATE_DECIMALS)} (≤ {format_number(upper, RATE_DECIMALS)})"


def format_tpr_summary(tpr: pd.DataFrame) -> pd.DataFrame:
    """Zestawienie ``TPR@FPR`` jako tekst (CLI, PDF i GUI): kolumny ``TPR_TEXT_COLUMNS``."""
    text = tpr[["plugin", "params", "attack", "attack_params"]].astype(str)
    for column in (SUMMARY_COUNT_COLUMN, metrics.NEGATIVE_COUNT_COLUMN):
        text[column] = tpr[column].astype(int).astype(str)
    for column in (metrics.FPR_COLUMN, metrics.TPR_COLUMN, metrics.TPR_AT_TARGET_COLUMN):
        text[column] = [format_number(value, RATE_DECIMALS) for value in tpr[column]]
    text[metrics.TAU_AT_TARGET_COLUMN] = [format_number(value, TAU_DECIMALS) for value in tpr[metrics.TAU_AT_TARGET_COLUMN]]
    return text[list(TPR_TEXT_COLUMNS)].reset_index(drop=True)


def format_log10_probability(value: Any) -> str:
    """Prawdopodobieństwo zapisane logarytmem dziesiętnym jako ``m.me±w`` (np. ``8.1e-123``); ``−∞`` → ``0``."""
    number = float(value)
    if math.isnan(number):
        return MISSING_VALUE
    if math.isinf(number):
        return "0" if number < 0 else "∞"
    exponent = math.floor(number)
    mantissa = 10.0 ** (number - exponent)
    if round(mantissa, 1) >= 10.0:
        mantissa /= 10.0
        exponent += 1
    return f"{mantissa:.1f}e{exponent:+03d}"


@dataclass(frozen=True)
class SignatureReadout:
    """Panel podpisu obrazu sesji ``signature``: skróty szesnastkowe, ``HD/L``, próg ``τ_L``, werdykty, BER kanału i remisy."""

    expected_digest: str
    decoded_digest: str
    signature_bits: int
    copies: int
    ties: int
    hamming: int
    tau_bits: int
    verified: bool
    exact: bool
    raw_ber: float

    @property
    def differing_digits(self) -> tuple[bool, ...]:
        """Pozycje cyfr szesnastkowych skrótu odczytanego różnych od oczekiwanego."""
        return differing_digits(self.expected_digest, self.decoded_digest)


def is_signature_session(manifest: Mapping[str, Any]) -> bool:
    """Czy sesja ma ładunek w trybie ``signature`` (podpis tekstowy SHA3)."""
    return (manifest.get("payload") or {}).get("mode") == engine.PAYLOAD_SIGNATURE


def is_signature_results(results: pd.DataFrame) -> bool:
    """Czy wszystkie wiersze ``results.csv`` mają ładunek ``signature`` (nośnik powtórzonego skrótu, nie obraz znaku)."""
    if results.empty or "payload" not in results.columns:
        return False
    return bool(results["payload"].astype(str).str.startswith(SIGNATURE_PAYLOAD_PREFIX).all())


def differing_digits(expected: str, decoded: str) -> tuple[bool, ...]:
    """Dla każdej cyfry skrótu odczytanego: czy różni się od cyfry oczekiwanej (brak cyfry też jest różnicą)."""
    return tuple(
        index >= len(expected) or expected[index] != digit for index, digit in enumerate(decoded)
    )


def signature_summary(signature_results: pd.DataFrame, workspace: Path = WORKSPACE_DIR) -> pd.DataFrame:
    """Weryfikacja podpisu w grupach raportu zbiorczego, osobno dla obrazów podpisanych i nieznakowanych.

    Grupowanie po ``plugin, params, profile, payload, attack, attack_params`` i ``marked``; w grupie:
    ``n``, liczba i udział podpisów potwierdzonych (``verified``) oraz odczytów dokładnych (``exact``)
    z 95% przedziałem Wilsona (``metrics.wilson_interval``), średnie i odchylenia ``raw_ber``,
    ``signature_ber``, ``hamming`` i ``ties`` (dla obu BER także 95% CI średniej). Wiersze w kolejności
    rejestru wtyczek i ataków, podpisane przed nieznakowanymi.
    """
    columns = list(SIGNATURE_SUMMARY_COLUMNS)
    if signature_results.empty:
        return pd.DataFrame(columns=columns)
    records: list[dict[str, Any]] = []
    for keys, group in signature_results.groupby(list(SIGNATURE_GROUP_COLUMNS), sort=False, dropna=False):
        record: dict[str, Any] = dict(zip(SIGNATURE_GROUP_COLUMNS, keys, strict=True))
        count = len(group)
        record.update(
            signature_bits=int(group["signature_bits"].iloc[0]),
            copies=int(group["copies"].min()),
            tau_bits=int(group["tau_bits"].iloc[0]),
        )
        record[SUMMARY_COUNT_COLUMN] = count
        for flag in SIGNATURE_FLAGS:
            successes = int(group[flag].map(storage_mgr.as_bool).sum())
            low, high = metrics.wilson_interval(successes, count)
            record.update(
                {
                    f"{flag}{SIGNATURE_COUNT_SUFFIX}": successes,
                    f"{flag}{SIGNATURE_SHARE_SUFFIX}": successes / count,
                    f"{flag}{SIGNATURE_SHARE_SUFFIX}{CI_LOW_SUFFIX}": low,
                    f"{flag}{SIGNATURE_SHARE_SUFFIX}{CI_HIGH_SUFFIX}": high,
                }
            )
        for metric in SIGNATURE_MEAN_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce")
            record[f"{metric}{MEAN_SUFFIX}"] = float(values.mean())
            record[f"{metric}{STD_SUFFIX}"] = float(values.std(ddof=1)) if count > 1 else float("nan")
        records.append(record)
    table = pd.DataFrame(records)
    for metric in SIGNATURE_BER_METRICS:
        low, high = metrics.confidence_bounds(
            table[f"{metric}{MEAN_SUFFIX}"], table[f"{metric}{STD_SUFFIX}"], table[SUMMARY_COUNT_COLUMN], (0.0, 1.0)
        )
        table[f"{metric}{CI_LOW_SUFFIX}"] = low
        table[f"{metric}{CI_HIGH_SUFFIX}"] = high
    labelled = _sorted(_with_labels(table, signature_results, workspace), ("plugin", "params", "attack", "attack_params"), workspace)
    ordered = labelled.sort_values("marked", ascending=False, kind="stable").reset_index(drop=True)
    return ordered[columns]


def detect_signature_scenarios(signature_results: pd.DataFrame, workspace: Path = WORKSPACE_DIR) -> list[Scenario]:
    """Scenariusze profilu analizy podpisu z ``signature_results.csv`` (ta sama lista w ``Analiza`` i PDF).

    Wiersze podpisane (``marked``) dają macierz weryfikacji algorytm × atak, zysk z głosowania
    i – dla każdego przebiegu parametru ataku (jak ``_attack_param_scenarios``, przegląd wieloalgorytmiczny) –
    weryfikację w funkcji parametru; dowolne wiersze – rozkład ``HD``; wiersze nieznakowane (plan FPR) –
    fałszywą weryfikację.
    """
    if signature_results.empty:
        return []
    marked = signature_results[signature_results["marked"].map(storage_mgr.as_bool)]
    scenarios: list[Scenario] = []
    if not marked.empty:
        scenarios.append(Scenario(SCENARIO_SIGNATURE_MATRIX, TITLE_SIGNATURE_MATRIX))
        scenarios.append(Scenario(SCENARIO_SIGNATURE_GAIN, TITLE_SIGNATURE_GAIN))
    scenarios.append(Scenario(SCENARIO_SIGNATURE_HAMMING, TITLE_SIGNATURE_HAMMING))
    if not marked.empty:
        attacked = [attack for attack in ordered_attacks(marked["attack"].unique()) if attack != NO_ATTACK]
        for sweep in _attack_param_scenarios(marked, attacked, workspace):
            if sweep.plugin is None:
                title = f"{TITLE_SIGNATURE_PARAM_PREFIX} {sweep.attack}.{sweep.param}{_fixed_suffix(sweep.fixed_params)}"
                scenarios.append(Scenario(SCENARIO_SIGNATURE_PARAM, title, None, sweep.attack, sweep.param, sweep.fixed_params))
    if len(marked) < len(signature_results):
        scenarios.append(Scenario(SCENARIO_SIGNATURE_FALSE, TITLE_SIGNATURE_FALSE))
    return scenarios


def signature_scenario_table(
    signature_results: pd.DataFrame, scenario: Scenario, workspace: Path = WORKSPACE_DIR
) -> pd.DataFrame:
    """Wartości scenariusza podpisu.

    Macierz i zysk z głosowania – ``signature_summary`` wierszy podpisanych; rozkład ``HD`` – wiersze
    pliku z kolumną ``hamming_group`` (podpisane bez ataku, podpisane po ataku, nieznakowane) i etykietą
    algorytmu; przebieg parametru ataku – ``signature_summary`` wariantów przebiegu z kolumną ``value``;
    fałszywa weryfikacja – ``signature_summary`` wierszy nieznakowanych z kolumną ``p_fa`` = ``P(Bin(L, 1/2) ≤ τ_L)``.

    Raises:
        ValueError: Rodzaj scenariusza spoza profilu podpisu.
    """
    is_marked = signature_results["marked"].map(storage_mgr.as_bool) if not signature_results.empty else pd.Series(dtype=bool)
    if scenario.kind in (SCENARIO_SIGNATURE_MATRIX, SCENARIO_SIGNATURE_GAIN):
        return signature_summary(signature_results[is_marked], workspace)
    if scenario.kind == SCENARIO_SIGNATURE_HAMMING:
        return _signature_hamming_table(signature_results, is_marked, workspace)
    if scenario.kind == SCENARIO_SIGNATURE_PARAM:
        marked = signature_results[is_marked]
        step_params = marked["attack_params"].map(_single_step_params)
        sweep = marked[(marked["attack"] == scenario.attack) & step_params.map(lambda params: _in_sweep(params, scenario))]
        table = signature_summary(sweep, workspace)
        table.insert(table.columns.get_loc(SUMMARY_COUNT_COLUMN), VALUE_COLUMN, [_single_step_params(value)[scenario.param] for value in table["attack_params"]] if not table.empty else [])
        return _sorted(table, ("plugin", "params", VALUE_COLUMN), workspace) if not table.empty else table
    if scenario.kind == SCENARIO_SIGNATURE_FALSE:
        table = signature_summary(signature_results[~is_marked], workspace)
        table[P_FA_COLUMN] = [
            float(stats.binom.cdf(int(tau), int(length), 0.5)) for tau, length in zip(table["tau_bits"], table["signature_bits"])
        ]
        return table
    raise ValueError(f"Rodzaj scenariusza {scenario.kind!r} nie należy do profilu podpisu: {list(SIGNATURE_SCENARIO_KINDS)}.")


def repetition_curve(copies: int, points: int = SIGNATURE_CURVE_POINTS) -> pd.DataFrame:
    """Teoretyczna krzywa ``P_rep(p, r)`` (``metrics.repetition_error_probability``) na siatce ``p ∈ [0, 0,5]``."""
    grid = np.linspace(0.0, metrics.RANDOM_GUESS_BER, points)
    return pd.DataFrame(
        {
            SIGNATURE_CHANNEL_COLUMN: grid,
            SIGNATURE_THEORY_COLUMN: [metrics.repetition_error_probability(float(p), int(copies)) for p in grid],
        }
    )


def hamming_reference(signature_bits: int) -> pd.DataFrame:
    """Rozkład ``Bin(L, 1/2)`` odległości Hamminga odczytu losowego od podpisu (referencja obrazów nieznakowanych)."""
    distances = np.arange(int(signature_bits) + 1)
    return pd.DataFrame({"hamming": distances, SIGNATURE_PROBABILITY_COLUMN: stats.binom.pmf(distances, int(signature_bits), 0.5)})


def signature_readout(
    extracted_path: Path, manifest: Mapping[str, Any], capacity_bits: int | None = None
) -> SignatureReadout | None:
    """Panel podpisu z odzyskanego nośnika ``3_extracted/``: głosowanie pełnych kopii w ``capacity_bits`` i weryfikacja.

    ``capacity_bits`` – pojemność wiersza ``signature_results.csv`` (bez niej długość profilu). Brak pliku → ``None``.

    Raises:
        ValueError: Sesja nie jest sesją podpisu albo plik ma kształt różny od profilu.
    """
    if not Path(extracted_path).is_file():
        return None
    payload = engine.PayloadSpec(**manifest["payload"])
    profile = payload_mgr.get_profile(str(manifest["profile"]))
    logo = payload_mgr.load_logo(extracted_path)
    if logo.shape != (profile.side, profile.side):
        raise ValueError(f"Odzyskany nośnik {Path(extracted_path).name} ma kształt {logo.shape}, oczekiwano {(profile.side, profile.side)}.")
    bits = (logo >= engine.LOGO_BIT_THRESHOLD).astype(np.uint8).ravel()
    capacity = profile.n_bits if capacity_bits is None or pd.isna(capacity_bits) else min(profile.n_bits, int(capacity_bits))
    length = int(payload.signature_bits or 0)
    decoded = payload_mgr.decode_signature(bits, length, capacity)
    tau_bits = metrics.signature_threshold(length)
    verification = metrics.verify_signature(payload.signature_reference(), decoded.bits, tau_bits)
    carrier = payload.bits("", profile)
    return SignatureReadout(
        expected_digest=payload.digest or "",
        decoded_digest=payload_mgr.signature_hex(decoded.bits),
        signature_bits=length,
        copies=decoded.copies,
        ties=decoded.ties,
        hamming=verification.hamming,
        tau_bits=tau_bits,
        verified=verification.verified,
        exact=verification.exact,
        raw_ber=metrics.ber(carrier[:capacity], bits[:capacity]),
    )


def format_signature_share(successes: Any, count: Any, share: Any, low: Any, high: Any, line_separator: str = CELL_LINE_SEPARATOR) -> str:
    """Komórka udziału: „k/n · udział” i w drugiej linii 95% CI Wilsona „[dolna; górna]”."""
    first = f"{int(successes)}/{int(count)} · {format_number(share, RATE_DECIMALS)}"
    return _with_second_line(first, f"[{format_number(low, RATE_DECIMALS)}; {format_number(high, RATE_DECIMALS)}]", line_separator)


def format_signature_summary(summary: pd.DataFrame, line_separator: str = CELL_LINE_SEPARATOR) -> pd.DataFrame:
    """``signature_summary`` jako tekst (CLI, PDF i GUI): kolumny ``SIGNATURE_TEXT_COLUMNS``.

    Udziały „k/n · udział” z 95% CI Wilsona w drugiej linii; ``raw_ber`` i ``signature_ber`` jak komórki
    ``format_summary`` (średnia ± odchylenie, 95% CI); ``hamming`` i ``ties`` – średnia ± odchylenie.
    """
    text = summary[["plugin", "params", "attack", "attack_params"]].astype(str)
    text["marked"] = [SIGNATURE_MARKED_LABELS[storage_mgr.as_bool(value)] for value in summary["marked"]]
    text[SUMMARY_COUNT_COLUMN] = summary[SUMMARY_COUNT_COLUMN].astype(int).astype(str)
    for column, header in SIGNATURE_TEXT_RENAMES.items():
        text[header] = summary[column].astype(int).astype(str)
    for flag in SIGNATURE_FLAGS:
        share = f"{flag}{SIGNATURE_SHARE_SUFFIX}"
        text[flag] = [
            format_signature_share(*cells, line_separator=line_separator)
            for cells in zip(
                summary[f"{flag}{SIGNATURE_COUNT_SUFFIX}"],
                summary[SUMMARY_COUNT_COLUMN],
                summary[share],
                summary[f"{share}{CI_LOW_SUFFIX}"],
                summary[f"{share}{CI_HIGH_SUFFIX}"],
            )
        ]
    for metric in SIGNATURE_BER_METRICS:
        cells = zip(
            summary[f"{metric}{MEAN_SUFFIX}"],
            summary[f"{metric}{STD_SUFFIX}"],
            summary[f"{metric}{CI_LOW_SUFFIX}"],
            summary[f"{metric}{CI_HIGH_SUFFIX}"],
        )
        text[metric] = [
            _with_second_line(format_mean_std("ber", mean, std), format_confidence_interval("ber", low, high), line_separator)
            for mean, std, low, high in cells
        ]
    for metric in SIGNATURE_COUNT_METRICS:
        text[metric] = [
            f"{format_number(mean, SIGNATURE_COUNT_DECIMALS)} ± {format_number(std, SIGNATURE_COUNT_DECIMALS)}"
            for mean, std in zip(summary[f"{metric}{MEAN_SUFFIX}"], summary[f"{metric}{STD_SUFFIX}"])
        ]
    return text[list(SIGNATURE_TEXT_COLUMNS)].reset_index(drop=True)


def _signature_hamming_table(signature_results: pd.DataFrame, is_marked: pd.Series, workspace: Path) -> pd.DataFrame:
    columns = [*SIGNATURE_GROUP_COLUMNS, PLUGIN_LABEL_COLUMN, ATTACK_LABEL_COLUMN, IMAGE_COLUMN, SIGNATURE_HAMMING_GROUP_COLUMN, "hamming", "signature_bits", "tau_bits"]
    if signature_results.empty:
        return pd.DataFrame(columns=columns)
    groups = np.where(
        ~is_marked,
        SIGNATURE_HAMMING_UNMARKED,
        np.where(signature_results["attack"] == NO_ATTACK, SIGNATURE_HAMMING_BASELINE, SIGNATURE_HAMMING_ATTACKED),
    )
    table = _with_labels(signature_results.assign(**{SIGNATURE_HAMMING_GROUP_COLUMN: groups}), signature_results, workspace)
    return _sorted(table, ("plugin", "params", "attack", "attack_params", IMAGE_COLUMN), workspace)[columns]


def export_pdf(
    session: str | Path,
    workspace: Path = WORKSPACE_DIR,
    heatmap_colorscale: str = DEFAULT_HEATMAP_COLORSCALE,
    compare_session: str | Path | None = None,
) -> bytes:
    """Raport PDF sesji (albo zestawienia dwóch sesji) jako bajty; sesje pozostają bez zmian.

    Strony ``report_pages``; ``workspace`` – katalog roboczy, którego rejestr wtyczek ustala
    kolejność, kolory i nazwy algorytmów (wtyczki użytkownika z ``workspace/plugins/``);
    ``heatmap_colorscale`` – percepcyjna skala barw map ciepła (``HEATMAP_COLORSCALES``);
    ``compare_session`` – opcjonalna druga sesja zestawienia (``compare_sessions``).

    Raises:
        FileNotFoundError: Sesja nie ma ``manifest.json``.
        ValueError: Nieznana skala barw map ciepła albo niepoprawna para sesji do zestawienia.
    """
    resolved_scale = resolve_heatmap_colorscale(heatmap_colorscale)
    session_dir = Path(session)
    compare_dir = Path(compare_session) if compare_session is not None else None
    title = (
        f"Zestawienie sesji {session_dir.name} vs {compare_dir.name}"
        if compare_dir is not None
        else f"Raport sesji {session_dir.name}"
    )
    buffer = io.BytesIO()
    with matplotlib.rc_context(dict(PDF_RC_PARAMS)):
        pages = report_pages(session_dir, workspace, heatmap_colorscale=resolved_scale, compare_session=compare_dir)
        with PdfPages(buffer, metadata={"Title": title, "Creator": "WATERapp"}) as pdf:
            for page in pages:
                pdf.savefig(page)
    return buffer.getvalue()


def report_pages(
    session: str | Path,
    workspace: Path = WORKSPACE_DIR,
    heatmap_colorscale: str = DEFAULT_HEATMAP_COLORSCALE,
    compare_session: str | Path | None = None,
) -> list[Figure]:
    """Strony A4 raportu PDF sesji jako figury ``matplotlib`` ze stopką numeru strony, bez zapisu.

    Kolejno: metadane i środowisko (pełne listy obrazów, algorytmów i ataków, dzielone na strony),
    progi ``passed``, obrazy etapów pierwszego obrazu (gałęzie wtyczek z ``manifest.json``, do
    ``MAX_STAGE_BRANCHES``), raport zbiorczy, wykres każdego scenariusza oraz – gdy sesja zawiera
    ``fpr_results.csv`` – sekcja planu FPR (wykresy, tabela FPR i ``TPR@FPR``). Sesja podpisu (``signature_results.csv``)
    ma na stronie etapów panel podpisu zamiast znaku odzyskanego, nie ma strony znaków odzyskanych, a przed sekcją
    FPR dostaje strony scenariuszy ``detect_signature_scenarios`` i tabelę ``signature_summary``. Przy podaniu
    ``compare_session`` generuje raport zestawienia dwóch sesji (metadane pary, wykresy PSNR/BER
    w kontrastowej parze ``PDF_COMPARISON_COLORS`` oraz tabele różnic).

    Raises:
        FileNotFoundError: Sesja nie ma ``manifest.json``.
        ValueError: Nieznana skala barw map ciepła albo niepoprawna para sesji do zestawienia.
    """
    resolved_scale = resolve_heatmap_colorscale(heatmap_colorscale)
    session_dir = Path(session)
    if compare_session is not None:
        compare_dir = Path(compare_session)
        with matplotlib.rc_context(dict(PDF_RC_PARAMS)):
            pages = _comparison_pages(session_dir, compare_dir, workspace)
            _add_footers(pages, f"{session_dir.name} vs {compare_dir.name}")
        return pages
    manifest = storage_mgr.read_manifest(session_dir)
    results = _read_optional_results(session_dir)
    fpr_results = _read_optional_fpr_results(session_dir)
    signature_results = storage_mgr.read_signature_results(session_dir)
    with matplotlib.rc_context(dict(PDF_RC_PARAMS)):
        pages = [
            *_metadata_pages(session_dir, manifest, workspace),
            *_thresholds_pages(),
            *_stage_pages(session_dir, manifest, workspace),
            *_summary_pages(results, workspace),
            *(
                page
                for scenario in detect_scenarios(results, workspace)
                for page in _scenario_pages(results, scenario, session_dir, manifest, workspace, resolved_scale)
            ),
            *_signature_pages(signature_results, workspace, resolved_scale),
            *_fpr_pages(fpr_results, results, workspace),
        ]
        _add_footers(pages, session_dir.name)
    return pages


def format_summary(summary: pd.DataFrame, line_separator: str = CELL_LINE_SEPARATOR) -> pd.DataFrame:
    """Raport zbiorczy jako tekst (CLI, PDF i GUI): kolumny grupujące, ``n`` i komórka metryki.

    Komórka metryki to „średnia ± odchylenie”, a po ``line_separator`` (nowa linia w CLI i PDF,
    spacja w GUI) 95% CI „[dolna; górna]”; bez przedziału (``n = 1``, metryka pusta) – sama pierwsza linia.
    """
    text = summary[list(SUMMARY_GROUP_COLUMNS)].astype(str)
    text[SUMMARY_COUNT_COLUMN] = summary[SUMMARY_COUNT_COLUMN].astype(str)
    for metric in SUMMARY_VALUE_COLUMNS:
        cells = zip(
            summary[f"{metric}{MEAN_SUFFIX}"],
            summary[f"{metric}{STD_SUFFIX}"],
            summary[f"{metric}{CI_LOW_SUFFIX}"],
            summary[f"{metric}{CI_HIGH_SUFFIX}"],
        )
        text[metric] = [
            _with_second_line(format_mean_std(metric, mean, std), format_confidence_interval(metric, low, high), line_separator)
            for mean, std, low, high in cells
        ]
    return text.reset_index(drop=True)


def with_plugin_names(table: pd.DataFrame, workspace: Path = WORKSPACE_DIR) -> pd.DataFrame:
    """Kopia tabeli do wyświetlenia z nazwą algorytmu (``plugin_name``) w kolumnie ``plugin`` – PDF i GUI.

    CLI pokazuje klucze, bo klucz to składnia opcji ``--plugin``.
    """
    return table.assign(plugin=[plugin_name(str(key), workspace) for key in table["plugin"]])


def format_mean_std(metric: str, mean: Any, std: Any) -> str:
    """Komórka „średnia ± odchylenie” z liczbą miejsc po przecinku z ``METRIC_DECIMALS``."""
    decimals = METRIC_DECIMALS[metric]
    return f"{format_number(mean, decimals)} ± {format_number(std, decimals)}"


def format_confidence_interval(metric: str, low: Any, high: Any) -> str:
    """95% CI „[dolna; górna]” z liczbą miejsc z ``METRIC_DECIMALS``; brak przedziału (``NaN``) – pusty napis."""
    if pd.isna(low) or pd.isna(high):
        return ""
    decimals = METRIC_DECIMALS[metric]
    return f"[{format_number(low, decimals)}; {format_number(high, decimals)}]"


def format_metric(metric: str, value: Any) -> str:
    """Wartość metryki z liczbą miejsc po przecinku z ``METRIC_DECIMALS`` (CLI, PDF i GUI)."""
    return format_number(value, METRIC_DECIMALS[metric])


def format_number(value: Any, decimals: int) -> str:
    """Liczba z ``decimals`` miejscami; ``NaN`` → „—”, nieskończoność → „∞”."""
    number = float(value)
    if np.isnan(number):
        return MISSING_VALUE
    if np.isinf(number):
        return "∞" if number > 0 else "-∞"
    return f"{number:.{decimals}f}"


def attack_label(attack: str, attack_params: str) -> str:
    """Etykieta wariantu ataku: ``none``, ``jpeg(quality=50)``, ``jpeg(quality=50) + median(kernel=3)``."""
    if attack == NO_ATTACK:
        return NO_ATTACK
    return " + ".join(f"{name}({_format_params(params)})" for name, params in _cascade(attack, attack_params))


def plugin_order(plugins: Iterable[str], workspace: Path = WORKSPACE_DIR) -> list[str]:
    """Klucze wtyczek w kolejności rejestru ``workspace`` (bazowe, potem użytkownika); nieznane na końcu, alfabetycznie."""
    registry = engine.plugin_keys(workspace)
    return sorted(set(plugins), key=lambda key: (registry.index(key), "") if key in registry else (len(registry), key))


def plugin_color(plugin: str, workspace: Path = WORKSPACE_DIR, palette: Sequence[str] = PLUGIN_PALETTE) -> str:
    """Stały kolor wtyczki we wszystkich wykresach: paleta według pozycji w rejestrze ``workspace``.

    Wtyczka spoza rejestru (np. usunięta po analizie) dostaje kolor z sumy kodów znaków klucza – ten sam
    przy każdym wywołaniu dla tego samego rejestru.
    """
    registry = engine.plugin_keys(workspace)
    index = registry.index(plugin) if plugin in registry else len(registry) + sum(map(ord, plugin))
    return palette[index % len(palette)]


def _attack_param_scenarios(results: pd.DataFrame, attacked: Sequence[str], workspace: Path) -> list[Scenario]:
    scenarios: list[Scenario] = []
    for attack in attacked:
        if attack not in attack_mgr.ATTACKS:
            continue
        rows = results[results["attack"] == attack]
        step_params = rows["attack_params"].map(_single_step_params)
        ordered_plugins = plugin_order(rows["plugin"], workspace)
        for param in attack_mgr.ATTACKS[attack].defaults:
            by_fixed: dict[str, list[str]] = {}
            for plugin in ordered_plugins:
                for fixed in _sweep_groups(step_params[rows["plugin"] == plugin], param):
                    by_fixed.setdefault(fixed, []).append(plugin)
            for fixed in sorted(by_fixed):
                overview_title = _attack_param_overview_title(attack, param, fixed)
                scenarios.append(Scenario(SCENARIO_ATTACK_PARAM, overview_title, None, attack, param, fixed))
                for plugin in by_fixed[fixed]:
                    title = _attack_param_title(plugin, attack, param, fixed, tuple(ROBUSTNESS_METRIC_NAMES), workspace)
                    scenarios.append(Scenario(SCENARIO_ATTACK_PARAM, title, plugin, attack, param, fixed))
    return scenarios


def _plugin_param_scenarios(results: pd.DataFrame, workspace: Path) -> list[Scenario]:
    scenarios: list[Scenario] = []
    for plugin in plugin_order(results["plugin"], workspace):
        variants = results.loc[results["plugin"] == plugin, "params"].drop_duplicates().map(json.loads)
        param_names = list(dict.fromkeys(name for params in variants for name in params))
        for param in param_names:
            for fixed in _sweep_groups(variants, param):
                title = f"PSNR, SSIM, BER i NCC w funkcji {param} – {plugin_name(plugin, workspace)}{_fixed_suffix(fixed)}"
                scenarios.append(Scenario(SCENARIO_PLUGIN_PARAM, title, plugin, None, param, fixed))
    return scenarios


def _attack_param_overview_title(attack: str, param: str, fixed: str) -> str:
    """Tytuł wspólnego wieloalgorytmicznego kafelka przebiegu parametru ataku."""
    return f"Wpływ parametru {attack}.{param} na BER i NCC wszystkich algorytmów{_fixed_suffix(fixed)}"


def _attack_param_title(
    plugin: str, attack: str, param: str, fixed: str, robustness_metrics: Sequence[str], workspace: Path
) -> str:
    """Tytuł przebiegu parametru ataku: metryki odporności, PSNR po ataku i nazwa algorytmu."""
    names = [ROBUSTNESS_METRIC_NAMES[metric] for metric in robustness_metrics]
    return f"{', '.join(names)} i PSNR po ataku w funkcji {attack}.{param} – {plugin_name(plugin, workspace)}{_fixed_suffix(fixed)}"


def _sweep_groups(param_sets: Iterable[Mapping[str, Any]], param: str) -> list[str]:
    values_by_fixed: dict[str, set[str]] = {}
    for params in param_sets:
        if param in params:
            values_by_fixed.setdefault(_fixed_key(params, param), set()).add(storage_mgr.canonical_json(params[param]))
    return sorted(fixed for fixed, values in values_by_fixed.items() if len(values) >= MIN_SWEEP_VALUES)


def _fixed_key(params: Mapping[str, Any], param: str) -> str:
    return storage_mgr.canonical_json({name: value for name, value in params.items() if name != param})


def _fixed_suffix(fixed: str) -> str:
    fixed_params = json.loads(fixed)
    return f" ({_format_params(fixed_params)})" if fixed_params else ""


def _has_attack_quality(results: pd.DataFrame) -> bool:
    attacked = results[results["attack"] != NO_ATTACK]
    return any(has_values(attacked, column) for column in DEGRADATION_QUALITY_METRICS)


def _cascade(attack: str, attack_params: str) -> list[tuple[str, dict[str, Any]]]:
    if attack == NO_ATTACK:
        return []
    return list(zip(attack.split(storage_mgr.CASCADE_SEPARATOR), json.loads(attack_params), strict=True))


def _baseline_table(results: pd.DataFrame, scenario: Scenario, workspace: Path) -> pd.DataFrame:
    return _summary_table(results, results["attack"] == NO_ATTACK, scenario, workspace)


def _robustness_table(results: pd.DataFrame, scenario: Scenario, workspace: Path) -> pd.DataFrame:
    return _summary_table(results, results["attack"] == scenario.attack, scenario, workspace)


def _degradation_table(results: pd.DataFrame, scenario: Scenario, workspace: Path) -> pd.DataFrame:
    return _summary_table(results, results["attack"] != NO_ATTACK, scenario, workspace)


def _baseline_quality_summary(baseline: pd.DataFrame, quality_metric: str) -> pd.DataFrame:
    """Statystyki jakości osadzenia (``none``) wraz z kwartylami ``q1``, ``median``, ``q3`` na wariant wtyczki."""
    summary = metrics.summarize_results(baseline, SCENARIO_STATISTICS)
    quantiles = _group_quantiles(baseline, SUMMARY_GROUP_COLUMNS, (quality_metric,))
    merged = summary.merge(quantiles, on=list(SUMMARY_GROUP_COLUMNS), how="left")
    return merged[[*SERIES_COLUMNS, *_metric_columns((quality_metric,))]]


def _group_quantiles(rows: pd.DataFrame, group_columns: Sequence[str], metric_names: Sequence[str]) -> pd.DataFrame:
    """Kwartyle ``Q1`` (0.25), mediana (0.50) i ``Q3`` (0.75) dla kolumn ``metric_names`` w grupach."""
    cols = list(group_columns)
    metrics_list = list(metric_names)
    grouped = rows.groupby(cols, sort=True, dropna=False)[metrics_list]
    parts = [grouped.quantile(q).add_suffix(suffix) for suffix, q in QUANTILE_SPECS]
    return pd.concat(parts, axis=1).reset_index()


def _tradeoff_table(results: pd.DataFrame, scenario: Scenario, workspace: Path) -> pd.DataFrame:
    """PSNR osadzenia (wiersze ``none``) i BER po atakach równo ważony po kategoriach ataków w obrębie rodziny.

    Jeden wiersz na wariant wtyczki (``SERIES_COLUMNS``) z wierszami ``none`` i wierszami co najmniej jednej
    rodziny ataków. Kolumny PSNR to statystyki po obrazach wierszy ``none``, kolumny BER –
    ``_family_robustness``: bez przedrostka – ataki klasyczne, ``dl_`` – ataki DL; ``n`` to liczba obrazów,
    ``n_attacks`` – liczba kategorii ataków rodziny (0 – rodzina nieobecna, statystyki ``NaN``).
    """
    quality_metric, robustness_metric = scenario.metrics
    columns = [
        *SERIES_COLUMNS,
        PLUGIN_LABEL_COLUMN,
        *_metric_columns((quality_metric,)),
        *(column for family in FAMILIES for column in _prefixed(_family_columns(robustness_metric), family)),
    ]
    baseline = results[results["attack"] == NO_ATTACK]
    attacked = results[results["attack"] != NO_ATTACK]
    if baseline.empty or attacked.empty:
        return pd.DataFrame(columns=columns)
    quality = _baseline_quality_summary(baseline, quality_metric)
    table = quality.merge(_family_robustness(attacked, robustness_metric), on=list(SERIES_COLUMNS), how="inner")
    if table.empty:
        return pd.DataFrame(columns=columns)
    labels = _plugin_labels(results, workspace)
    table[PLUGIN_LABEL_COLUMN] = [labels[(plugin, params)] for plugin, params in zip(table["plugin"], table["params"])]
    return _sorted(table, ("plugin", "params"), workspace)[columns]


def _family_robustness(attacked: pd.DataFrame, metric: str) -> pd.DataFrame:
    """``_equal_weight_robustness`` osobno w każdej rodzinie ataków (``attack_mgr.attack_family``).

    Wiersz na wariant wtyczki z wierszami co najmniej jednej rodziny. Kolumny ataków klasycznych mają nazwy
    bez przedrostka (definicja sprzed rodziny DL, wynik równy sesji bez wierszy DL), kolumny ataków DL –
    przedrostek ``dl_``. Rodzina bez wierszy wariantu ma statystyki ``NaN`` i liczebności 0. Uzasadnienie
    rozdzielenia: WAVES (An i in., 2024) raportuje rodziny ataków oddzielnie, a jedna średnia z silnymi
    atakami DL zmieniałaby ranking metod zależnie od składu sesji. Nazwa spoza rejestru ataków (sesja
    z innym zestawem ataków) nie należy do żadnej rodziny: zostaje w scenariuszach pojedynczych ataków,
    ale nie wchodzi do agregatów rodzin.
    """
    families = attacked["attack"].map(_attack_family)
    columns = _family_columns(metric)
    keys = list(SERIES_COLUMNS)
    table = pd.DataFrame(columns=keys)
    for family in FAMILIES:
        rows = attacked[families == family]
        if rows.empty:
            continue
        part = _equal_weight_robustness(rows, metric).rename(columns=dict(zip(columns, _prefixed(columns, family), strict=True)))
        table = part if table.empty else table.merge(part, on=keys, how="outer")
    table = table.reindex(columns=[*keys, *(column for family in FAMILIES for column in _prefixed(columns, family))])
    counts = [column for family in FAMILIES for column in _prefixed([SUMMARY_COUNT_COLUMN, ATTACK_COUNT_COLUMN], family)]
    table[counts] = table[counts].fillna(0).astype(int)
    return table


def _attack_family(attack: str) -> str | None:
    try:
        return attack_mgr.attack_family(attack)
    except KeyError:
        return None


def _family_columns(metric: str) -> list[str]:
    """Kolumny agregatu rodziny ataków (``_equal_weight_robustness``) w nazwach rodziny klasycznej."""
    return [*_metric_columns((metric,)), *_attack_spread_columns(metric), SUMMARY_COUNT_COLUMN, ATTACK_COUNT_COLUMN]


def _prefixed(columns: Sequence[str], family: str) -> list[str]:
    return [f"{FAMILY_COLUMN_PREFIXES[family]}{column}" for column in columns]


def _equal_weight_robustness(attacked: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Metryka odporności wariantu wtyczki z równym ważeniem kategorii ataków.

    Kategoria to nazwa ataku (kaskada – jedna nazwa z ``+``), więc 10 wariantów ``jpeg.quality``
    waży tyle co jeden wariant ``median``. ``<metryka>_mean`` – średnia po kategoriach średnich
    kategorii ``m_c`` (po obrazach i wariantach ataku). Dyspersja międzyobrazowa (``_std``, 95% CI,
    ``_min``, ``_max``, ``n``) dotyczy wyniku obrazu ``B_i`` – średniej po kategoriach średnich obrazu
    w obrębie kategorii; przy komplecie wariantów dla każdego obrazu średnia ``B_i`` równa się
    ``<metryka>_mean``. Dyspersja międzyatakowa (``_attack_std``, ``_attack_min``, ``_attack_max``,
    ``n_attacks``) dotyczy średnich kategorii ``m_c``.
    """
    series = list(SERIES_COLUMNS)
    image_categories = attacked.groupby([*series, IMAGE_COLUMN, "attack"], sort=False, dropna=False)[metric].mean()
    image_scores = image_categories.groupby(level=[*series, IMAGE_COLUMN], sort=False, dropna=False).mean()
    category_means = attacked.groupby([*series, "attack"], sort=False, dropna=False)[metric].mean()
    image_grouped = image_scores.groupby(level=series, sort=False, dropna=False)
    over_images = image_grouped.agg(["std", "min", "max", "count"])
    over_images_q = {suffix: image_grouped.quantile(q).reindex(over_images.index) for suffix, q in QUANTILE_SPECS}
    over_attacks = category_means.groupby(level=series, sort=False, dropna=False).agg(["mean", "std", "min", "max", "count"])
    over_images = over_images.reindex(over_attacks.index)
    low, high = metrics.confidence_bounds(
        over_attacks["mean"], over_images["std"], over_images["count"], metrics.METRIC_DOMAINS[metric]
    )
    table = pd.DataFrame(
        {
            f"{metric}{MEAN_SUFFIX}": over_attacks["mean"],
            f"{metric}{STD_SUFFIX}": over_images["std"],
            f"{metric}{CI_LOW_SUFFIX}": low,
            f"{metric}{CI_HIGH_SUFFIX}": high,
            f"{metric}{Q1_SUFFIX}": over_images_q[Q1_SUFFIX].reindex(over_attacks.index),
            f"{metric}{MEDIAN_SUFFIX}": over_images_q[MEDIAN_SUFFIX].reindex(over_attacks.index),
            f"{metric}{Q3_SUFFIX}": over_images_q[Q3_SUFFIX].reindex(over_attacks.index),
            f"{metric}{MIN_SUFFIX}": over_images["min"],
            f"{metric}{MAX_SUFFIX}": over_images["max"],
            f"{metric}{ATTACK_STD_SUFFIX}": over_attacks["std"],
            f"{metric}{ATTACK_MIN_SUFFIX}": over_attacks["min"],
            f"{metric}{ATTACK_MAX_SUFFIX}": over_attacks["max"],
            SUMMARY_COUNT_COLUMN: over_images["count"].astype(int),
            ATTACK_COUNT_COLUMN: over_attacks["count"].astype(int),
        },
        index=over_attacks.index,
    )
    return table.reset_index()


def _attack_spread_columns(metric: str) -> list[str]:
    return [f"{metric}{suffix}" for suffix in ATTACK_SPREAD_SUFFIXES]


def _attack_param_table(results: pd.DataFrame, scenario: Scenario, workspace: Path) -> pd.DataFrame:
    step_params = results["attack_params"].map(_single_step_params)
    mask = (results["attack"] == scenario.attack) & step_params.map(lambda params: _in_sweep(params, scenario))
    if scenario.plugin is not None:
        mask &= results["plugin"] == scenario.plugin
    return _summary_table(
        results,
        mask,
        scenario,
        workspace,
        value_of=lambda row: _single_step_params(row["attack_params"])[scenario.param],
        sort_order=("plugin", "params", VALUE_COLUMN),
    )


def _plugin_param_table(results: pd.DataFrame, scenario: Scenario, workspace: Path) -> pd.DataFrame:
    plugin_params = results["params"].map(json.loads)
    mask = (results["plugin"] == scenario.plugin) & plugin_params.map(lambda params: _in_sweep(params, scenario))
    return _summary_table(
        results,
        mask,
        scenario,
        workspace,
        value_of=lambda row: json.loads(row["params"])[scenario.param],
        sort_order=("plugin", VALUE_COLUMN, "attack", "attack_params"),
    )


def _ber_matrix_table(results: pd.DataFrame, scenario: Scenario, workspace: Path) -> pd.DataFrame:
    """Średni BER każdej pary wariant wtyczki × wariant ataku (z ``none``) i udział ``passed = tak``."""
    table = _summary_table(results, pd.Series(True, index=results.index), scenario, workspace)
    columns = [*table.columns.drop(SUMMARY_COUNT_COLUMN), PASSED_SHARE_COLUMN, SUMMARY_COUNT_COLUMN]
    if table.empty:
        return pd.DataFrame(columns=columns)
    passed = results.assign(passed=results["passed"].map(storage_mgr.as_bool))
    shares = passed.groupby(list(SUMMARY_GROUP_COLUMNS), sort=False, dropna=False)["passed"].mean().rename(PASSED_SHARE_COLUMN)
    return table.merge(shares.reset_index(), on=list(SUMMARY_GROUP_COLUMNS), how="left")[columns]


def _marks_table(results: pd.DataFrame, scenario: Scenario, workspace: Path) -> pd.DataFrame:
    columns = [IMAGE_COLUMN, *SUMMARY_GROUP_COLUMNS, PLUGIN_LABEL_COLUMN, ATTACK_LABEL_COLUMN, *scenario.metrics]
    if results.empty:
        return pd.DataFrame(columns=columns)
    table = _with_labels(results, results, workspace)
    return _sorted(table, (IMAGE_COLUMN, "plugin", "params", "attack", "attack_params"), workspace)[columns]


def _summary_table(
    results: pd.DataFrame,
    mask: pd.Series,
    scenario: Scenario,
    workspace: Path,
    value_of: Callable[[pd.Series], Any] | None = None,
    sort_order: Sequence[str] = ("plugin", "params", "attack", "attack_params"),
) -> pd.DataFrame:
    value_columns = [VALUE_COLUMN] if value_of is not None else []
    columns = [
        *SUMMARY_GROUP_COLUMNS,
        PLUGIN_LABEL_COLUMN,
        ATTACK_LABEL_COLUMN,
        *value_columns,
        *_metric_columns(scenario.metrics),
        SUMMARY_COUNT_COLUMN,
    ]
    rows = results[mask]
    if rows.empty:
        return pd.DataFrame(columns=columns)
    summarized = metrics.summarize_results(rows, SCENARIO_STATISTICS)
    quantiles = _group_quantiles(rows, SUMMARY_GROUP_COLUMNS, scenario.metrics)
    summarized = summarized.merge(quantiles, on=list(SUMMARY_GROUP_COLUMNS), how="left")
    table = _with_labels(summarized, results, workspace)
    if value_of is not None:
        table[VALUE_COLUMN] = table.apply(value_of, axis=1)
    return _sorted(table, sort_order, workspace)[columns]


def _metric_columns(metric_names: Sequence[str]) -> list[str]:
    return [f"{metric}{suffix}" for metric in metric_names for suffix in STATISTIC_SUFFIXES]


def _with_labels(table: pd.DataFrame, results: pd.DataFrame, workspace: Path) -> pd.DataFrame:
    plugin_labels = _plugin_labels(results, workspace)
    labelled = table.copy()
    labelled[PLUGIN_LABEL_COLUMN] = [plugin_labels[(plugin, params)] for plugin, params in zip(table["plugin"], table["params"])]
    labelled[ATTACK_LABEL_COLUMN] = [attack_label(attack, params) for attack, params in zip(table["attack"], table["attack_params"])]
    return labelled


def _plugin_labels(results: pd.DataFrame, workspace: Path) -> dict[tuple[str, str], str]:
    labels: dict[tuple[str, str], str] = {}
    for plugin, params_column in results.groupby("plugin")["params"]:
        name = plugin_name(str(plugin), workspace)
        variants = {params: json.loads(params) for params in params_column.unique()}
        param_names = list(dict.fromkeys(param for parsed in variants.values() for param in parsed))
        varying = [
            param for param in param_names if len({storage_mgr.canonical_json(parsed.get(param)) for parsed in variants.values()}) > 1
        ]
        for params, parsed in variants.items():
            labels[(plugin, params)] = f"{name} ({_format_params({param: parsed.get(param) for param in varying})})" if varying else name
    return labels


@functools.lru_cache(maxsize=REGISTRY_CACHE_SIZE)
def _registry_names(workspace: Path, signature: tuple[tuple[str, int, int], ...]) -> Mapping[str, str]:
    """Nazwy ``PluginInfo.display_name`` rejestru ``workspace`` (z rozwiązanymi kolizjami ``name``);
    ``signature`` (klucze, czasy modyfikacji i rozmiary plików) wymusza ponowny odczyt przy dodaniu,
    aktualizacji lub usunięciu wtyczki bez importu modułów przy każdej etykiecie."""
    return MappingProxyType({key: info.display_name for key, info in engine.discover_plugins(workspace).items()})


def _whisker_lengths(table: pd.DataFrame, metric: str, low_suffix: str, high_suffix: str) -> tuple[pd.Series, pd.Series]:
    mean = table[f"{metric}{MEAN_SUFFIX}"].astype(float)
    lower = (mean - table[f"{metric}{low_suffix}"].astype(float)).fillna(0.0)
    upper = (table[f"{metric}{high_suffix}"].astype(float) - mean).fillna(0.0)
    return lower, upper


def _comparison_overview(results: pd.DataFrame) -> pd.DataFrame:
    """Wiersz zestawienia na wariant wtyczki jednej sesji: pojemność, PSNR osadzenia i BER kompromisu z 95% CI
    osobno dla ataków klasycznych (``ber_…``) i DL (``dl_ber_…``)."""
    keys = list(COMPARISON_KEY_COLUMNS)
    grouped = results.groupby(keys, sort=False)
    overview = grouped[["capacity_bits", "bpp"]].first()
    overview[SUMMARY_COUNT_COLUMN] = grouped[IMAGE_COLUMN].nunique()
    quality_metric, robustness_metric = COMPARISON_INTERVAL_METRICS
    robustness_columns = [column for family in FAMILIES for column in _prefixed(_interval_columns(robustness_metric), family)]
    baseline = results[results["attack"] == NO_ATTACK]
    attacked = results[results["attack"] != NO_ATTACK]
    if not baseline.empty:
        overview = overview.join(metrics.summarize_results(baseline).set_index(keys)[_interval_columns(quality_metric)])
    if not attacked.empty:
        overview = overview.join(_family_robustness(attacked, robustness_metric).set_index(keys)[robustness_columns])
    for column in (*_interval_columns(quality_metric), *robustness_columns):
        if column not in overview.columns:
            overview[column] = math.nan
    return overview.reset_index()


def _interval_columns(metric: str) -> list[str]:
    return [f"{metric}{suffix}" for suffix in (MEAN_SUFFIX, CI_LOW_SUFFIX, CI_HIGH_SUFFIX)]


def _comparison_attacks(results: pd.DataFrame) -> pd.DataFrame:
    """Wiersz zestawienia na wariant wtyczki × wariant ataku jednej sesji: średni BER, NCC i liczba obrazów."""
    keys = [*COMPARISON_KEY_COLUMNS, "attack", "attack_params"]
    grouped = results.groupby(keys, sort=False)
    table = grouped[["ber", "ncc"]].mean().add_suffix(MEAN_SUFFIX)
    table[SUMMARY_COUNT_COLUMN] = grouped.size()
    return table.reset_index()


def _paired(first: pd.DataFrame, second: pd.DataFrame, keys: Sequence[str], measures: Sequence[str]) -> pd.DataFrame:
    """Złączenie zewnętrzne tabel obu sesji po ``keys`` z różnicą ``<miara>_delta`` = sesja 2 − sesja 1."""
    paired = first.merge(second, on=list(keys), how="outer", suffixes=(FIRST_SUFFIX, SECOND_SUFFIX))
    for measure in measures:
        paired[f"{measure}{DELTA_SUFFIX}"] = paired[f"{measure}{SECOND_SUFFIX}"].astype(float) - paired[f"{measure}{FIRST_SUFFIX}"].astype(float)
    return paired


def _with_second_line(first: str, second: str, line_separator: str) -> str:
    return f"{first}{line_separator}{second}" if second else first


def _format_count(value: Any) -> str:
    return MISSING_VALUE if pd.isna(value) else str(int(value))


def _format_signed(value: Any, decimals: int) -> str:
    """Różnica ze znakiem: ``+0.0123``, ``-1.20``."""
    return f"{float(value):+.{decimals}f}"


def _sorted(table: pd.DataFrame, order: Sequence[str], workspace: Path) -> pd.DataFrame:
    rank_builders: Mapping[str, Callable[[pd.Series], pd.Series]] = {
        IMAGE_COLUMN: _value_rank,
        "plugin": lambda column: column.map({key: rank for rank, key in enumerate(plugin_order(column, workspace))}),
        "attack": lambda column: column.map({key: rank for rank, key in enumerate(ordered_attacks(column.unique()))}),
        "params": lambda column: _value_rank(column.map(json.loads)),
        "attack_params": lambda column: _value_rank(column.map(json.loads)),
        VALUE_COLUMN: _value_rank,
    }
    ranks = pd.DataFrame({f"rank_{name}": rank_builders[name](table[name]) for name in order}, index=table.index)
    ordered_index = ranks.sort_values(list(ranks.columns), kind="stable").index
    return table.loc[ordered_index].reset_index(drop=True)


def _value_rank(values: pd.Series) -> pd.Series:
    keys = [_sort_key(value) for value in values]
    distinct = sorted(set(keys))
    return pd.Series([distinct.index(key) for key in keys], index=values.index)


def _sort_key(value: Any) -> tuple[Any, ...]:
    if isinstance(value, Mapping):
        return tuple((name, _sort_key(item)) for name, item in sorted(value.items()))
    if isinstance(value, list | tuple):
        return tuple(_sort_key(item) for item in value)
    if isinstance(value, int | float) and not isinstance(value, bool):
        return (0, float(value), "")
    return (1, 0.0, str(value))


def _single_step_params(attack_params: str) -> dict[str, Any]:
    steps = json.loads(attack_params)
    return dict(steps[0]) if len(steps) == 1 else {}


def _in_sweep(params: Mapping[str, Any], scenario: Scenario) -> bool:
    return scenario.param in params and _fixed_key(params, scenario.param) == scenario.fixed_params


def _format_params(params: Mapping[str, Any]) -> str:
    return ", ".join(f"{name}={value}" for name, value in params.items())


def _read_optional_results(session: Path) -> pd.DataFrame:
    if not storage_mgr.results_path(session).is_file():
        return pd.DataFrame(columns=list(storage_mgr.RESULT_COLUMNS))
    return storage_mgr.read_results(session)


def _read_optional_fpr_results(session: Path) -> pd.DataFrame:
    if not storage_mgr.fpr_results_path(session).is_file():
        return pd.DataFrame(columns=list(storage_mgr.FPR_RESULT_COLUMNS))
    return storage_mgr.read_fpr_results(session)


def _fpr_curve(fpr_results: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Krzywa ``FPR(τ)`` wariantu wtyczki i referencja dwumianowa ``P_fa(τ)`` dla ``K = capacity_bits``."""
    columns = [*SERIES_COLUMNS, PLUGIN_LABEL_COLUMN, FPR_TAU_COLUMN, metrics.FPR_COLUMN, BINOMIAL_FPR_COLUMN]
    groups = {key: group["ber"] for key, group in fpr_results.groupby(list(SERIES_COLUMNS), sort=False, dropna=False)}
    records: list[dict[str, Any]] = []
    for row in summary.to_dict("records"):
        key = tuple(row[column] for column in SERIES_COLUMNS)
        rates = metrics.detection_curve(groups[key])
        capacity = int(row["capacity_bits"])
        for tau, rate in zip(metrics.FPR_THRESHOLDS, rates):
            records.append(
                {
                    **{column: row[column] for column in SERIES_COLUMNS},
                    PLUGIN_LABEL_COLUMN: row[PLUGIN_LABEL_COLUMN],
                    FPR_TAU_COLUMN: tau,
                    metrics.FPR_COLUMN: float(rate),
                    BINOMIAL_FPR_COLUMN: metrics.binomial_fpr(capacity, tau),
                }
            )
    return pd.DataFrame(records, columns=columns)


def _metadata_pages(session: Path, manifest: Mapping[str, Any], workspace: Path) -> list[Figure]:
    """Metadane ``manifest.json`` i środowisko z pełnymi listami obrazów, algorytmów i ataków (``_text_pages``)."""
    profile = payload_mgr.PROFILES.get(str(manifest.get("profile")))
    profile_text = f"{profile.name} ({profile.n_bits} bitów, logo {profile.side}x{profile.side})" if profile else str(manifest.get("profile"))
    plugins = [f"{plugin_name(key, workspace)}: {_format_params(params)}" for key, params in _manifest_plugins(manifest)]
    attacks = [_cascade_text(cascade) for cascade in manifest.get("attacks", [])]
    images = [Path(image).name for image in manifest.get("images", [])]
    sections = [
        (
            "Sesja",
            [
                f"Slot: {session.name}",
                f"Utworzona: {manifest.get('created', MISSING_VALUE)}",
                f"Tryb: {manifest.get('mode', MISSING_VALUE)}",
                f"Profil: {profile_text}",
                f"Ładunek: {payload_text(manifest.get('payload', {}), manifest.get('profile'))}",
                f"Etapy wykonane: {', '.join(manifest.get('stages_done', [])) or MISSING_VALUE}",
            ],
        ),
        (f"Obrazy ({len(images)})", images),
        (f"Algorytmy ({len(plugins)})", plugins),
        (f"Ataki ({len(attacks)}; none oceniany zawsze)", attacks or ["brak (tylko none)"]),
        ("Środowisko", [f"{name}: {value}" for name, value in manifest.get("environment", {}).items()]),
    ]
    return _text_pages("Raport sesji WATERapp", sections)


def _manifest_plugins(manifest: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Pary (klucz wtyczki, ``params``) listy ``plugins`` manifestu, jak ``manifest_plugins`` zakładki Attack.

    Klucz wynika z nazwy pliku wtyczki (``<klucz>_plugin.py``), bez jej wczytywania, więc także dla
    wtyczki użytkownika usuniętej po analizie.
    """
    return [
        (Path(str(plugin["path"])).name.removesuffix(engine.PLUGIN_FILE_SUFFIX), dict(plugin.get("params", {})))
        for plugin in manifest.get("plugins", [])
    ]


def _thresholds_pages() -> list[Figure]:
    sections = [
        (
            "Progi zaliczenia (passed)",
            [
                f"PSNR ≥ {metrics.PSNR_MIN_DB} dB (obraz nośny względem obrazu ze znakiem, RGB)",
                f"SSIM ≥ {metrics.SSIM_MIN}",
                f"BER ≤ {metrics.BER_MAX_ATTACKED} po ataku",
                f"BER ≤ {metrics.BER_MAX_UNATTACKED} bez ataku (none)",
                f"NCC ≥ {metrics.NCC_MIN}",
                "passed = tak, gdy spełnione są wszystkie progi naraz, a dla wiersza z atakiem również "
                "odpowiadający mu wiersz bazowy (none) spełnia progi bazowe.",
            ],
        ),
        (
            "Raport zbiorczy i scenariusze",
            [
                f"Grupowanie po: {', '.join(SUMMARY_GROUP_COLUMNS)}.",
                "W komórkach: średnia ± odchylenie standardowe próbkowe (ddof = 1), w drugiej linii "
                f"{metrics.CONFIDENCE_LEVEL:.0%} przedział ufności średniej po obrazach [dolna; górna] z rozkładu "
                "t-Studenta (n − 1 stopni swobody), przycięty do dziedziny metryki (BER [0, 1], SSIM i NCC ≤ 1); "
                f"n – liczba wierszy grupy; „{MISSING_VALUE}” i brak drugiej linii – odchylenie i przedział "
                "nieokreślone dla n = 1 albo metryka pusta (attack_psnr i attack_ssim dla none).",
                "psnr, ssim – nośnik względem obrazu ze znakiem; attack_psnr, attack_ssim – obraz ze znakiem względem "
                "obrazu po ataku (kaskada: obraz końcowy). Dla ataków geometrycznych (rotation, scaling, cropping) "
                "PSNR po ataku mierzy także przesunięcie treści, a nie tylko degradację widoczną dla oka.",
                "Wykresy scenariuszy: na osiach kategorycznych – wykresy punktowe z przedziałem (bez linii łączących "
                "kategorie), na przekrojach ciągłych – dokładne łamane punkt-do-punktu w kolejności parametru; "
                f"wąsy i półprzezroczyste pasmo – {metrics.CONFIDENCE_LEVEL:.0%} CI po obrazach (ukryte przy n = 1); "
                f"linie przerywane – progi; linia kropkowana – odczyt losowy BER = {metrics.RANDOM_GUESS_BER}.",
                "Kompromis niewidoczność–odporność: PSNR osadzenia (none) i średni BER po atakach z równym ważeniem "
                "kategorii ataków osobno w rodzinach i podrodzinach (najpierw średnia w obrębie nazwy ataku, potem "
                "średnia kategorii – wiele wariantów jednego ataku nie dominuje wyniku); oznaczona empiryczna "
                "frontiera Pareto (wyższy PSNR, niższy BER); rozrzut między kategoriami ataków w tabeli scenariusza. "
                "Pasmo wokół łamanej obejmuje wyłącznie niepewność BER (oś Y), a wąsy na obu osiach (PSNR i BER) "
                "mają tylko serie jednopunktowe.",
                f"Macierz średniego BER: percepcyjnie jednorodna skala barw (domyślnie {DEFAULT_HEATMAP_COLORSCALE}) "
                f"na przedziale [0, {metrics.RANDOM_GUESS_BER}] z adaptacyjnym kontrastem tekstu i osobnym "
                f"oznaczeniem inwersji bitów (BER > 0.5); szara komórka z „{MISSING_VALUE}” – brak wyniku "
                "(np. błąd wtyczki albo ataku), a nie BER = 0.",
                "Koszt czasowy liczony z wierszy none (każde osadzenie mierzone raz); przy rozpiętości dodatnich "
                "czasów ≥ 2 rzędy wielkości stosowana jest skala logarytmiczna log10.",
            ],
        ),
        (
            "Plan analizy FPR (fpr_results.csv, opcjonalny)",
            [
                f"Fałszywy alarm: ekstrakcja z obrazu nieznakowanego daje BER ≤ τ = {metrics.BER_MAX_ATTACKED}; "
                "FPR – udział takich obrazów, krzywa FPR(τ) na siatce progów 0–0,5.",
                f"TPR@FPR: próg τ* z empirycznym FPR ≤ α = {metrics.FPR_TARGET:.1%} (WAVES) i udział obrazów ze znakiem "
                "z BER ≤ τ*; referencja dwumianowa – FPR losowej ekstrakcji K bitów (Macq i in. 2004).",
            ],
        ),
    ]
    return _text_pages("Progi i metodyka", sections)


def _text_pages(title: str, sections: Sequence[tuple[str, Sequence[str]]]) -> list[Figure]:
    """Sekcje tekstu na kolejnych stronach A4, bez linii poniżej ``TEXT_BOTTOM`` (nad stopką).

    Linia, która nie mieści się na stronie, otwiera nową stronę z tytułem i nagłówkiem sekcji z dopiskiem
    ``CONTINUED_SUFFIX``; nagłówek nie zostaje sam u dołu strony, więc długa lista (np. 100 obrazów
    manifestu) przechodzi na kolejne strony bez utraty linii.
    """
    continued_title = f"{title}{CONTINUED_SUFFIX}"
    pages = [_text_page(title)]
    top = TEXT_FIRST_LINE
    for heading, lines in sections:
        if top - TEXT_HEADING_STEP < TEXT_BOTTOM:
            pages.append(_text_page(continued_title))
            top = TEXT_FIRST_LINE
        top = _text_heading(pages[-1], top, heading)
        for line in _wrapped_lines(lines):
            if top < TEXT_BOTTOM:
                pages.append(_text_page(continued_title))
                top = _text_heading(pages[-1], TEXT_FIRST_LINE, f"{heading}{CONTINUED_SUFFIX}")
            pages[-1].text(TEXT_MARGIN + 0.02, top, line, fontsize=TEXT_LINE_SIZE)
            top -= TEXT_LINE_STEP
        top -= TEXT_SECTION_GAP
    return pages


def _text_page(title: str) -> Figure:
    figure = Figure(figsize=A4_PORTRAIT)
    figure.text(TEXT_MARGIN, TEXT_TOP + 0.02, title, fontsize=TEXT_TITLE_SIZE, weight="bold")
    return figure


def _text_heading(figure: Figure, top: float, heading: str) -> float:
    """Nagłówek sekcji na wysokości ``top``; zwraca wysokość pierwszej linii sekcji."""
    figure.text(TEXT_MARGIN, top, heading, fontsize=TEXT_HEADING_SIZE, weight="bold")
    return top - TEXT_HEADING_STEP


def _wrapped_lines(lines: Sequence[str]) -> list[str]:
    return [wrapped for line in lines for wrapped in textwrap.wrap(line, TEXT_WRAP, break_long_words=True) or [""]]


def payload_text(payload: Mapping[str, Any], profile: str | None = None) -> str:
    """Sekcja ``payload`` manifestu do wyświetlenia (PDF i CLI): „random, ziarno 42”, „logo logo.png” albo podpis.

    Podpis: „podpis SHA3-256, L = 64, r = 16, „tekst”” – liczba kopii ``r = N / L`` wymaga profilu ``profile``.
    """
    if payload.get("mode") == engine.PAYLOAD_RANDOM:
        return f"random, ziarno {payload.get('seed')}"
    if payload.get("mode") == engine.PAYLOAD_SIGNATURE:
        length = int(payload.get("signature_bits") or 0)
        known_profile = payload_mgr.PROFILES.get(str(profile).removeprefix("Profile_").upper()) if profile else None
        copies = f", r = {known_profile.n_bits // length}" if known_profile is not None and length else ""
        algorithm = str(payload.get("hash") or payload_mgr.SIGNATURE_HASH_NAME).upper()
        return f"podpis {algorithm}, L = {length}{copies}, „{payload.get('text', '')}”"
    return f"logo {Path(str(payload.get('logo') or '')).name}"


def _cascade_text(cascade: Sequence[Mapping[str, Any]]) -> str:
    return " + ".join(f"{step['name']}({_format_params(step['params'])})" for step in cascade)


class _StageBranch(NamedTuple):
    """Gałąź wtyczki obrazu sesji na stronie etapów: plik ``1_embedded/`` i etykieta wiersza."""

    path: Path
    label: str


def _stage_pages(session: Path, manifest: Mapping[str, Any], workspace: Path) -> list[Figure]:
    image_names = sorted(Path(image).name for image in manifest.get("images", []))
    branches = _embedded_branches(session, manifest, image_names[0], workspace) if image_names else []
    cover_path = session / storage_mgr.COVER_STAGE / f"{storage_mgr.cover_stem(image_names[0])}{storage_mgr.IMAGE_SUFFIX}" if image_names else None
    if not branches or cover_path is None or not cover_path.is_file():
        return _text_pages("Obrazy etapów", [("Brak obrazów", ["Sesja nie zawiera obrazów 0_cover/ i 1_embedded/."])])
    cover = image_mgr.load_image(cover_path)
    shown = branches[:MAX_STAGE_BRANCHES]
    readouts = _signature_stage_readouts(session, manifest, image_names[0]) if is_signature_session(manifest) else None
    column_titles = (*STAGE_COLUMN_TITLES[:-1], STAGE_SIGNATURE_COLUMN_TITLE) if readouts is not None else STAGE_COLUMN_TITLES
    pages: list[Figure] = []
    for start in range(0, len(shown), STAGE_BRANCHES_PER_PAGE):
        chunk = shown[start : start + STAGE_BRANCHES_PER_PAGE]
        figure = _chart_figure(A4_PORTRAIT)
        figure.suptitle(
            f"Obrazy etapów: {image_names[0]} – gałęzie {start + 1}–{start + len(chunk)} z {len(branches)}",
            fontsize=12,
            x=0.02,
            ha="left",
        )
        axes = figure.subplots(STAGE_BRANCHES_PER_PAGE, len(STAGE_COLUMN_TITLES), squeeze=False)
        for row, branch in enumerate(chunk):
            _draw_branch(figure, axes[row], session, cover, branch, readouts)
        for row in range(len(chunk), STAGE_BRANCHES_PER_PAGE):
            for axis in axes[row]:
                axis.set_axis_off()
        for axis, title in zip(axes[0], column_titles):
            axis.set_title(title, fontsize=9)
        pages.append(figure)
    return pages


def _embedded_branches(session: Path, manifest: Mapping[str, Any], image_name: str, workspace: Path) -> list[_StageBranch]:
    """Gałęzie wtyczek obrazu ``image_name`` w ``1_embedded/`` w kolejności manifestu.

    Plik każdej gałęzi wynika z pary (klucz, ``params``) manifestu i ``storage_mgr.embedded_stem``, jak
    w zakładce Attack, więc podkreślenia w nazwie obrazu ani klucze z podkreśleniem (``dwt``, ``dwt_svd``)
    nie mieszają gałęzi różnych obrazów. Manifest bez żadnej istniejącej gałęzi (starsza sesja, np.
    ``params`` bez wartości domyślnych, od których zależy skrót w nazwie pliku) – gałęzie z nazw plików.
    """
    directory = session / storage_mgr.EMBEDDED_STAGE
    branches = [
        _StageBranch(directory / f"{storage_mgr.embedded_stem(image_name, key, params)}{storage_mgr.IMAGE_SUFFIX}", _branch_label(key, params, workspace))
        for key, params in _manifest_plugins(manifest)
    ]
    return [branch for branch in branches if branch.path.is_file()] or _named_branches(directory, image_name)


def _branch_label(key: str, params: Mapping[str, Any], workspace: Path) -> str:
    return f"{plugin_name(key, workspace)}\n{textwrap.fill(_format_params(params), STAGE_LABEL_WRAP)}"


def _named_branches(directory: Path, image_name: str) -> list[_StageBranch]:
    """Gałęzie odczytane z nazw plików ``<obraz>__<wtyczka>-<hp>.png`` (sesja bez gałęzi w manifeście)."""
    if not directory.is_dir():
        return []
    prefix = f"{storage_mgr.cover_stem(image_name)}{storage_mgr.NAME_SEPARATOR}"
    return [
        _StageBranch(path, path.stem[len(prefix) :])
        for path in sorted(directory.iterdir())
        if path.suffix == storage_mgr.IMAGE_SUFFIX and path.name.startswith(prefix) and storage_mgr.NAME_SEPARATOR not in path.stem[len(prefix) :]
    ]


def _draw_branch(
    figure: Figure,
    axes: Sequence[Axes],
    session: Path,
    cover: np.ndarray,
    branch: _StageBranch,
    readouts: Mapping[str, SignatureReadout | None] | None = None,
) -> None:
    """Wiersz gałęzi: nośnik, obraz ze znakiem, mapa osadzenia i znak odzyskany albo – w sesji podpisu – panel podpisu."""
    embedded = image_mgr.load_image(branch.path)
    difference = metrics.difference_map(cover, embedded)
    recovered_path = session / storage_mgr.EXTRACTED_STAGE / f"{storage_mgr.attacked_stem(branch.path.stem, ())}{storage_mgr.IMAGE_SUFFIX}"
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    axes[0].imshow(cover)
    axes[0].set_ylabel(branch.label, fontsize=8)
    axes[1].imshow(embedded)
    difference_image = axes[2].imshow(difference, cmap="inferno", vmin=0, vmax=max(1, int(difference.max())))
    figure.colorbar(difference_image, ax=axes[2], shrink=0.8)
    if readouts is not None:
        _draw_signature_panel(axes[3], readouts.get(branch.path.stem))
    elif recovered_path.is_file():
        axes[3].imshow(image_mgr.load_original_rgb(recovered_path), interpolation="nearest")
    else:
        axes[3].text(0.5, 0.5, "brak 3_extracted/", ha="center", va="center", transform=axes[3].transAxes)


def _summary_pages(results: pd.DataFrame, workspace: Path) -> list[Figure]:
    if results.empty:
        return _text_pages("Raport zbiorczy", [("Brak wyników", ["Sesja nie zawiera results.csv (etap extract nie został wykonany)."])])
    text = with_plugin_names(format_summary(metrics.summarize_results(results)), workspace)
    return _text_table_pages(f"Raport zbiorczy: średnia ± odchylenie standardowe, {metrics.CONFIDENCE_LEVEL:.0%} CI (n)", text)


def _text_table_pages(
    title: str,
    text: pd.DataFrame,
    widths: Mapping[str, float] = SUMMARY_COLUMN_WIDTHS,
    left_columns: Collection[str] = SUMMARY_GROUP_COLUMNS,
    subtitle: str = "",
) -> list[Figure]:
    """Tabela tekstowa dzielona na strony A4 (raport zbiorczy, tabele planu FPR)."""
    header = list(text.columns)
    rows = [[_wrap_cell(column, value, widths) for column, value in zip(header, row)] for row in text.itertuples(index=False)]
    chunks = _paginate(rows)
    return [
        _table_page(f"{title} – część {index + 1}/{len(chunks)}", header, chunk, widths, left_columns, subtitle)
        for index, chunk in enumerate(chunks)
    ]


def _wrap_cell(column: str, value: str, widths: Mapping[str, float] = SUMMARY_COLUMN_WIDTHS) -> list[str]:
    """Linie komórki: jawne linie (``CELL_LINE_SEPARATOR``, np. 95% CI) zawijane osobno do szerokości kolumny."""
    table_width_pt = A4_LANDSCAPE[0] * POINTS_PER_INCH * SUMMARY_TABLE_BOX[2]
    characters = int(widths[column] * table_width_pt / SUMMARY_CHAR_WIDTH_PT)
    lines = [wrapped for line in value.split(CELL_LINE_SEPARATOR) for wrapped in textwrap.wrap(line, characters, break_long_words=True)]
    return lines or [""]


def _paginate(rows: Sequence[list[list[str]]]) -> list[list[list[list[str]]]]:
    chunks: list[list[list[list[str]]]] = [[]]
    used = 0.0
    for row in rows:
        height = _row_lines(row)
        if chunks[-1] and used + height > SUMMARY_LINES_PER_PAGE:
            chunks.append([])
            used = 0.0
        chunks[-1].append(row)
        used += height
    return chunks


def _row_lines(row: Sequence[Sequence[str]]) -> float:
    return max(len(cell) for cell in row) + SUMMARY_ROW_PADDING


def _table_page(
    title: str,
    header: Sequence[str],
    rows: Sequence[Sequence[Sequence[str]]],
    widths: Mapping[str, float] = SUMMARY_COLUMN_WIDTHS,
    left_columns: Collection[str] = SUMMARY_GROUP_COLUMNS,
    subtitle: str = "",
) -> Figure:
    """Strona tabeli: kolumny ``left_columns`` wyrównane do lewej, pozostałe (liczby) do prawej; ``subtitle`` – legenda pod tabelą."""
    figure = Figure(figsize=A4_LANDSCAPE)
    figure.text(0.03, 0.95, title, fontsize=12, weight="bold")
    if subtitle:
        figure.text(0.03, TABLE_LEGEND_BOTTOM, textwrap.fill(subtitle, TABLE_LEGEND_WIDTH_CHARACTERS), fontsize=6.5, va="bottom")
    axis = figure.add_axes(TABLE_WITH_LEGEND_BOX if subtitle else SUMMARY_TABLE_BOX)
    axis.set_axis_off()
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    line_height = 1.0 / (SUMMARY_LINES_PER_PAGE + 2 + SUMMARY_ROW_PADDING)
    lefts = np.cumsum([0.0, *(widths[column] for column in header)])
    top = 1.0
    _draw_table_row(axis, header, [[column] for column in header], lefts, top, line_height, left_columns, weight="bold")
    top -= (1 + SUMMARY_ROW_PADDING) * line_height
    axis.plot([0, 1], [top, top], color="black", linewidth=0.6)
    for index, row in enumerate(rows):
        height = _row_lines(row) * line_height
        if index % 2:
            axis.fill_between([0, 1], top - height, top, color="#eeeeee", linewidth=0)
        _draw_table_row(axis, header, row, lefts, top, line_height, left_columns)
        top -= height
    return figure


def _draw_table_row(
    axis: Axes,
    header: Sequence[str],
    cells: Sequence[Sequence[str]],
    lefts: np.ndarray,
    top: float,
    line_height: float,
    left_columns: Collection[str],
    weight: str = "normal",
) -> None:
    for index, (column, lines) in enumerate(zip(header, cells)):
        numeric = column not in left_columns
        x = lefts[index + 1] - 0.004 if numeric else lefts[index] + 0.002
        axis.text(
            x,
            top - 0.2 * line_height,
            "\n".join(lines),
            ha="right" if numeric else "left",
            va="top",
            fontsize=SUMMARY_FONT_SIZE,
            weight=weight,
            linespacing=1.15,
        )


def _pdf_plugin_color(plugin: str, workspace: Path) -> str:
    """Kolor wtyczki w druku PDF z ciemnej palety Okabe-Ito/Tol (WCAG ≥ 3:1 na ``#FFFFFF``)."""
    return plugin_color(plugin, workspace, palette=PDF_PLUGIN_PALETTE)


def _all_single_image(table: pd.DataFrame) -> bool:
    if table.empty or SUMMARY_COUNT_COLUMN not in table.columns:
        return False
    counts = pd.to_numeric(table[SUMMARY_COUNT_COLUMN], errors="coerce").dropna()
    return not counts.empty and bool((counts < 2).all())


def _pdf_uncertainty_bounds(table: pd.DataFrame, metric: str, *, log_y: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Granice 95% CI w PDF (``NaN`` dla ``n < 2``); dla osi logarytmicznej dolna granica przycięta do dodatnich."""
    low_s, high_s = uncertainty_bounds(table, metric, UNCERTAINTY_CI)
    low = low_s.to_numpy(dtype=float)
    high = high_s.to_numpy(dtype=float)
    if log_y:
        valid = np.isfinite(low) & np.isfinite(high) & (high > 0.0)
        low = np.where(valid, np.maximum(low, np.maximum(high * 1e-4, 1e-9)), np.nan)
        high = np.where(valid, np.maximum(high, low), np.nan)
    return low, high


def _pdf_uncertainty_err(table: pd.DataFrame, metric: str, *, log_y: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Długości wąsów 95% CI i maska wierszy z określonym przedziałem (``n >= 2``)."""
    mean = pd.to_numeric(table[f"{metric}{MEAN_SUFFIX}"], errors="coerce").to_numpy(dtype=float)
    low, high = _pdf_uncertainty_bounds(table, metric, log_y=log_y)
    valid = np.isfinite(mean) & np.isfinite(low) & np.isfinite(high) & ((high - low) > 1e-12)
    lower = np.where(valid, np.maximum(mean - low, 0.0), 0.0)
    upper = np.where(valid, np.maximum(high - mean, 0.0), 0.0)
    return np.vstack([lower, upper]), valid


def _scenario_pages(
    results: pd.DataFrame,
    scenario: Scenario,
    session: Path,
    manifest: Mapping[str, Any],
    workspace: Path,
    heatmap_colorscale: str = DEFAULT_HEATMAP_COLORSCALE,
) -> list[Figure]:
    table = scenario_table(results, scenario, workspace)
    if scenario.kind == SCENARIO_BER_MATRIX:
        return _ber_matrix_pages(table, scenario, workspace, heatmap_colorscale)
    note = _scenario_page_note(scenario, table, workspace, results)
    extra_bottom = 0.08 if scenario.kind == SCENARIO_PLUGIN_PARAM else 0.0
    figure = _chart_figure(A4_LANDSCAPE, note, extra_bottom=extra_bottom)
    chips = textwrap.fill(_scenario_chips(scenario, table, workspace), 124)
    figure.suptitle(f"{scenario.title}\n{chips}", fontsize=10.5, x=0.02, ha="left")
    if scenario.kind == SCENARIO_MARKS:
        _draw_marks(figure, table, session, manifest, workspace)
        return [figure]
    if scenario.kind == SCENARIO_TRADEOFF:
        _draw_tradeoff(figure, table, scenario, workspace, results)
        return [figure]
    if scenario.kind == SCENARIO_PLUGIN_PARAM:
        _draw_plugin_param(figure, table, scenario, workspace, results)
        return [figure]
    drawers: Mapping[str, Callable[[Figure, pd.DataFrame, Scenario, Path], None]] = {
        SCENARIO_QUALITY: _draw_quality,
        SCENARIO_ROBUSTNESS: _draw_robustness,
        SCENARIO_DEGRADATION: _draw_degradation,
        SCENARIO_ATTACK_PARAM: _draw_attack_param,
        SCENARIO_TIMING: _draw_timing,
    }
    drawers[scenario.kind](figure, table, scenario, workspace)
    return [figure]


def _scenario_page_note(
    scenario: Scenario, table: pd.DataFrame, workspace: Path, results: pd.DataFrame | None = None
) -> str:
    notes: list[str] = []
    if scenario.kind == SCENARIO_DEGRADATION:
        geo = geometric_note(table["attack"])
        if geo:
            notes.append(geo)
    elif scenario.kind == SCENARIO_TRADEOFF:
        families = tradeoff_families(table)
        if any(len(sub_df) >= 2 for _, sub_df in families.groupby(FAMILY_COLUMN, sort=False)):
            notes.append("Obrys turkusowy i linia schodkowa: empiryczna frontiera Pareto (wyższy PSNR, niższy BER).")
        if results is not None and len([sf for sf in available_attack_subfamilies(results) if sf != SUBFAMILY_CLASSICAL_ALL]) >= 2:
            notes.append("Panel prawy: równo ważony średni BER w podziale na podrodziny ataków.")
    elif scenario.kind == SCENARIO_TIMING and should_use_log_timing(table, scenario.metrics):
        notes.append("Rozpiętość dodatnich czasów ≥ 2 rzędy wielkości – oś Y w skali logarytmicznej log10.")
    if scenario.kind in (SCENARIO_ATTACK_PARAM, SCENARIO_PLUGIN_PARAM):
        notes.append("Dokładne łamane punkt-do-punktu w kolejności parametru; niepewność: 95% CI po obrazach.")
    elif scenario.kind in (SCENARIO_QUALITY, SCENARIO_ROBUSTNESS, SCENARIO_TIMING):
        if plugin_numeric_sweeps(table, workspace):
            notes.append("Dokładne łamane punkt-do-punktu w kolejności parametru; pasmo niepewności: 95% CI po obrazach.")
        else:
            notes.append("Wykres punktowy z przedziałem 95% CI po obrazach (bez sztucznego łączenia kategorii).")
    if scenario.kind != SCENARIO_MARKS and _all_single_image(table):
        notes.append(SINGLE_IMAGE_NOTE)
    return " ".join(notes)


def _chart_figure(size: tuple[float, float], note: str = "", *, extra_bottom: float = 0.0) -> Figure:
    """Strona wykresu z miejscem na stopkę, ``note`` (np. ``geometric_note``) i opcjonalną legendę dolną."""
    figure = Figure(figsize=size, layout="constrained")
    wrapped = textwrap.fill(note, NOTE_WRAP) if note else ""
    note_height = max(NOTE_HEIGHT, 0.022 * (wrapped.count("\n") + 1) + 0.012) if wrapped else 0.0
    note_top = FOOTER_HEIGHT + note_height
    bottom = note_top + extra_bottom
    figure.get_layout_engine().set(rect=(0, bottom, 1, 1 - bottom))
    if wrapped:
        figure.text(0.02, note_top - 0.005, wrapped, fontsize=7.5, va="top", style="italic")
    return figure


def _scenario_chips(scenario: Scenario, table: pd.DataFrame, workspace: Path) -> str:
    shown_metrics = (
        ("ber", "ncc") if (scenario.kind == SCENARIO_ATTACK_PARAM and scenario.plugin is None) else scenario.metrics
    )
    metric_names = ", ".join(METRIC_AXIS_TITLES.get(metric, metric) for metric in shown_metrics)
    chips = [f"Metryki: {metric_names}"]
    if scenario.kind == SCENARIO_ATTACK_PARAM:
        chips.append("Przegląd wieloalgorytmiczny" if scenario.plugin is None else "Szczegóły algorytmu")
    chips.append(f"Algorytmy: {_plugin_list(table['plugin'], workspace)}")
    if scenario.kind == SCENARIO_MARKS and not table.empty:
        layout = _marks_layout(table, workspace)
        chips.append(f"Obraz: {layout.image}")
        if layout.hidden:
            chips.append(layout.hidden)
    elif scenario.kind == SCENARIO_TRADEOFF and not table.empty:
        families = tradeoff_families(table)
        chips.extend([f"n = {format_count_range(families[SUMMARY_COUNT_COLUMN])}", *family_category_chips(families)])
    elif SUMMARY_COUNT_COLUMN in table.columns and not table.empty:
        chips.append(f"n = {format_count_range(table[SUMMARY_COUNT_COLUMN])}")
    return " · ".join(chips)


def _series_styles(table: pd.DataFrame, workspace: Path) -> dict[str, dict[str, Any]]:
    colors = series_variant_colors(table, workspace=workspace, palette=PDF_PLUGIN_PALETTE, dark_theme=False)
    styles: dict[str, dict[str, Any]] = {}
    for index, (_plugin, label) in enumerate(dict.fromkeys(zip(table["plugin"], table[PLUGIN_LABEL_COLUMN]))):
        marker, linestyle = series_encoding(index, backend="pdf")
        styles[str(label)] = {
            "color": colors[str(label)],
            "hatch": "",
            "marker": marker,
            "linestyle": linestyle,
        }
    return styles


def _attack_markers(table: pd.DataFrame) -> dict[str, str]:
    attacks = ordered_attacks(table["attack"].unique())
    return {attack: ATTACK_MARKERS[index % len(ATTACK_MARKERS)] for index, attack in enumerate(attacks)}


def _yerr(table: pd.DataFrame, metric: str) -> np.ndarray:
    lower, upper = whiskers(table, metric)
    return np.vstack([lower.to_numpy(dtype=float), upper.to_numpy(dtype=float)])


def _confidence_err(table: pd.DataFrame, metric: str) -> np.ndarray:
    lower, upper = confidence_whiskers(table, metric)
    return np.vstack([lower.to_numpy(dtype=float), upper.to_numpy(dtype=float)])


def _plugin_list(plugins: Iterable[str], workspace: Path) -> str:
    return ", ".join(plugin_name(plugin, workspace) for plugin in plugin_order(plugins, workspace))


def _apply_zero_floor(axis: Axes, metric: str) -> None:
    """Niewielki dolny margines dla metryk nieujemnych na wykresach punktowo-liniowych, by 0.000 nie było ucięte."""
    if metric != RANDOM_GUESS_METRIC:
        return
    low, high = axis.get_ylim()
    if low > ZERO_FLOOR_MARGIN:
        axis.set_ylim(ZERO_FLOOR_MARGIN, high)


def _shared_numeric_sweep_param(sweeps: Mapping[str, DegradationNumericSweep]) -> str | None:
    """Nazwa parametru, gdy wszystkie wtyczki z przebiegiem zmieniają ten sam parametr liczbowy; inaczej ``None``."""
    if not sweeps:
        return None
    names = {sweep.param_name for sweep in sweeps.values()}
    return next(iter(names)) if len(names) == 1 else None


def _draw_pdf_reference_line(
    axis: Axes,
    x_min: float,
    x_max: float,
    mean_val: float,
    low_val: float,
    high_val: float,
    color: str,
    marker: str,
    label: str,
    direct_label: str = "",
) -> None:
    """Pozioma linia odniesienia stałej wtyczki w PDF z opcjonalnym pasmem 95% CI i bezpośrednią etykietą."""
    if not math.isfinite(mean_val):
        return
    if math.isfinite(low_val) and math.isfinite(high_val) and high_val > low_val:
        axis.axhspan(low_val, high_val, color=color, alpha=0.10, zorder=1)
    axis.axhline(mean_val, color=color, linestyle="-.", linewidth=1.5, label=label, zorder=2.5)
    axis.scatter([x_min, x_max], [mean_val, mean_val], color=color, marker=marker, s=38, edgecolors="#0F172A", linewidths=0.6, zorder=3.5)
    if direct_label:
        ann = axis.annotate(
            direct_label,
            xy=(1.0, mean_val),
            xycoords=axis.get_yaxis_transform(),
            xytext=(-4, 3),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=6.0,
            color=color,
            annotation_clip=True,
        )
        ann.set_in_layout(False)


def _draw_point_comparison_axis(
    axis: Axes,
    table: pd.DataFrame,
    metric: str,
    styles: Mapping[str, Mapping[str, Any]],
    workspace: Path,
    thresholds: Sequence[Threshold] | None = None,
    title: str = "",
    log_y: bool = False,
) -> bool:
    """Porównanie 1-D na osi Matplotlib (bez LOESS): dokładna łamana dla przebiegu albo dot-and-interval dla kategorii.

    Zwraca ``True``, gdy dodano wpisy legendy (przebieg + wtyczki odniesienia).
    """
    sweeps = plugin_numeric_sweeps(table, workspace)
    shared_param = _shared_numeric_sweep_param(sweeps)
    has_legend = False
    if shared_param is not None:
        all_x: list[float] = []
        plugin_list = plugin_order(table["plugin"], workspace)
        for plugin_index, (plugin, sweep) in enumerate(sweeps.items()):
            sub = table[table["plugin"] == plugin].assign(_param_value=lambda df: df["params"].map(sweep.values_by_params))
            ordered = sub.sort_values("_param_value", kind="stable")
            x_values = ordered["_param_value"].to_numpy(dtype=float)
            y_values = ordered[f"{metric}{MEAN_SUFFIX}"].to_numpy(dtype=float)
            y_low, y_high = _pdf_uncertainty_bounds(ordered, metric, log_y=log_y)
            all_x.extend(x_values.tolist())
            color = _pdf_plugin_color(plugin, workspace)
            marker, linestyle = series_encoding(plugin_index, backend="pdf")
            valid_band = np.isfinite(y_low) & np.isfinite(y_high)
            if np.count_nonzero(valid_band) >= 2 and float(np.nanmax(y_high[valid_band] - y_low[valid_band])) > 1e-12:
                axis.fill_between(x_values[valid_band], y_low[valid_band], y_high[valid_band], color=color, alpha=0.14, linewidth=0, zorder=1)
            axis.plot(
                x_values,
                y_values,
                color=color,
                linestyle=linestyle,
                linewidth=1.7,
                marker=marker,
                markersize=5.5 if len(x_values) <= BAR_LABEL_MAX_ITEMS else 4.2,
                markeredgecolor="#0F172A",
                markeredgewidth=0.5,
                label=sweep.plugin_name,
                zorder=3,
            )
            has_legend = len(plugin_list) > 1
        x_min, x_max = (min(all_x), max(all_x)) if all_x else (0.0, 1.0)
        ref_count = 0
        for plugin in plugin_list:
            if plugin in sweeps:
                continue
            ref_rows = table[table["plugin"] == plugin]
            color = _pdf_plugin_color(plugin, workspace)
            ref_low, ref_high = _pdf_uncertainty_bounds(ref_rows, metric, log_y=log_y)
            for idx_pos, (_, row) in enumerate(ref_rows.iterrows()):
                mean_val = float(row[f"{metric}{MEAN_SUFFIX}"])
                marker_ref, _ = series_encoding(len(sweeps) + ref_count, backend="pdf")
                label = f"{row[PLUGIN_LABEL_COLUMN]} ({format_metric(metric, mean_val)})"
                _draw_pdf_reference_line(
                    axis,
                    x_min,
                    x_max,
                    mean_val,
                    float(ref_low[idx_pos]),
                    float(ref_high[idx_pos]),
                    color,
                    marker_ref,
                    label,
                    direct_label=f"{row[PLUGIN_LABEL_COLUMN]}: {format_metric(metric, mean_val)}",
                )
                ref_count += 1
                has_legend = True
        x_title = f"{next(iter(sweeps.values())).plugin_name}: {shared_param}" if len(sweeps) == 1 else shared_param
    else:
        labels = list(table[PLUGIN_LABEL_COLUMN])
        positions = np.arange(len(labels), dtype=float)
        values = table[f"{metric}{MEAN_SUFFIX}"].to_numpy(dtype=float)
        err, valid_err = _pdf_uncertainty_err(table, metric, log_y=log_y)
        if len(positions) <= DENSE_WHISKER_MAX and valid_err.any():
            axis.errorbar(
                positions[valid_err],
                values[valid_err],
                yerr=err[:, valid_err],
                fmt="none",
                ecolor="#475569",
                elinewidth=1.1,
                capsize=3,
                zorder=2.5,
            )
        point_size = 64 if len(positions) <= BAR_LABEL_MAX_ITEMS else 30
        plugin_ranks = {plugin: idx for idx, plugin in enumerate(plugin_order(table["plugin"], workspace))}
        for pos, value, label, plugin in zip(positions, values, labels, table["plugin"]):
            marker = series_encoding(plugin_ranks.get(str(plugin), 0), backend="pdf")[0]
            axis.scatter(
                [pos],
                [value],
                color=styles[label]["color"],
                marker=marker,
                s=point_size,
                edgecolors="#0F172A",
                linewidths=0.65,
                zorder=3.5,
            )
        if len(labels) <= BAR_LABEL_MAX_ITEMS:
            decimals = METRIC_DECIMALS[metric]
            upper_err = err[1]
            for pos, value, up in zip(positions, values, upper_err):
                if math.isfinite(value) and (not log_y or value > 0.0):
                    anchor = value + (up if math.isfinite(up) else 0.0)
                    axis.annotate(
                        format_number(value, decimals),
                        (pos, anchor),
                        textcoords="offset points",
                        xytext=(0, 5),
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                    )
            if not log_y:
                low_y, high_y = axis.get_ylim()
                if math.isfinite(high_y) and high_y > low_y:
                    axis.set_ylim(low_y, high_y + (high_y - low_y) * 0.14)
        step = max(1, math.ceil(len(labels) / BAR_LABEL_MAX_ITEMS))
        axis.set_xticks(positions[::step], labels[::step], rotation=30, ha="right")
        axis.set_xlim(-0.5, max(0.5, len(labels) - 0.5))
        x_title = SERIES_AXIS_TITLE
    if log_y:
        axis.set_yscale("log")
        low_y, high_y = axis.get_ylim()
        if math.isfinite(low_y) and math.isfinite(high_y) and low_y > 0.0 and high_y > low_y:
            axis.set_ylim(low_y * 0.7, high_y * 2.2)
    if title:
        axis.set_title(title, loc="left", fontsize=8.5)
    _finish_axis(axis, metric, x_title, thresholds=thresholds, log_y=log_y)
    if not log_y:
        _apply_zero_floor(axis, metric)
    return has_legend


def _draw_quality(figure: Figure, table: pd.DataFrame, scenario: Scenario, workspace: Path) -> None:
    styles = _series_styles(table, workspace)
    axes = figure.subplots(1, 2)
    legend_added = False
    for axis, metric in zip(axes, scenario.metrics):
        legend_added = _draw_point_comparison_axis(axis, table, metric, styles, workspace) or legend_added
    if legend_added:
        axes[0].legend(fontsize=6.5)


def _draw_robustness(figure: Figure, table: pd.DataFrame, scenario: Scenario, workspace: Path) -> None:
    styles = _series_styles(table, workspace)
    attacks = list(dict.fromkeys(table[ATTACK_LABEL_COLUMN]))
    axes = figure.subplots(1, 2)
    if len(attacks) == 1:
        legend_added = False
        for axis_index, (axis, metric) in enumerate(zip(axes, scenario.metrics)):
            attacked_only = ATTACKED_BER_THRESHOLDS if metric == RANDOM_GUESS_METRIC else None
            legend_added = (
                _draw_point_comparison_axis(
                    axis,
                    table,
                    metric,
                    styles,
                    workspace,
                    thresholds=attacked_only,
                    title=str(attacks[0]) if axis_index == 0 else "",
                )
                or legend_added
            )
        if legend_added:
            axes[0].legend(fontsize=6.5)
        return
    for axis, metric in zip(axes, scenario.metrics):
        _grouped_points(axis, table, metric, ATTACK_LABEL_COLUMN, styles, workspace)
        attacked_only = ATTACKED_BER_THRESHOLDS if metric == RANDOM_GUESS_METRIC else None
        _finish_axis(axis, metric, "Wariant ataku", thresholds=attacked_only)
        _apply_zero_floor(axis, metric)
    if len(styles) <= BAR_LABEL_MAX_ITEMS:
        axes[0].legend(fontsize=6.5)
    else:
        plugin_handles = [
            Line2D(
                [],
                [],
                color=_pdf_plugin_color(plugin, workspace),
                marker=series_encoding(index, backend="pdf")[0],
                linestyle="none",
                label=plugin_name(plugin, workspace),
            )
            for index, plugin in enumerate(plugin_order(table["plugin"], workspace))
        ]
        axes[0].legend(handles=plugin_handles, fontsize=6.5)


def _grouped_points(
    axis: Axes,
    table: pd.DataFrame,
    metric: str,
    category_column: str,
    styles: Mapping[str, Mapping[str, Any]],
    workspace: Path,
) -> None:
    """Wielowariantowa odporność kategoryczna: punkty z przedziałem 95% CI bez linii łączących i bez LOESS."""
    categories = list(dict.fromkeys(table[category_column]))
    series_list = list(styles)
    dense = len(series_list) > ROBUSTNESS_DENSE_GROUP_MAX
    n_series = max(1, len(series_list))
    offsets = np.linspace(-0.24, 0.24, n_series) if (1 < n_series <= ROBUSTNESS_DENSE_GROUP_MAX) else np.zeros(n_series)
    plugin_ranks = {plugin: idx for idx, plugin in enumerate(plugin_order(table["plugin"], workspace))}
    for series_index, label in enumerate(series_list):
        series = table[table[PLUGIN_LABEL_COLUMN] == label]
        if series.empty:
            continue
        plugin = str(series["plugin"].iloc[0])
        positions = np.array([categories.index(category) + offsets[series_index] for category in series[category_column]], dtype=float)
        values = series[f"{metric}{MEAN_SUFFIX}"].to_numpy(dtype=float)
        color = _pdf_plugin_color(plugin, workspace) if dense else styles[label]["color"]
        marker = series_encoding(plugin_ranks.get(plugin, 0) if dense else series_index, backend="pdf")[0]
        if not dense:
            err, valid_err = _pdf_uncertainty_err(series, metric)
            if valid_err.any():
                axis.errorbar(
                    positions[valid_err],
                    values[valid_err],
                    yerr=err[:, valid_err],
                    fmt="none",
                    ecolor=color,
                    alpha=0.65,
                    elinewidth=1.0,
                    capsize=2.2,
                    zorder=2.2,
                )
        axis.scatter(
            positions,
            values,
            color=color,
            marker=marker,
            s=46 if not dense else 24,
            edgecolors="#0F172A",
            linewidths=0.5,
            label=label if not dense else None,
            zorder=3,
        )
    axis.set_xticks(range(len(categories)), categories, rotation=30, ha="right")
    axis.set_xlim(-0.5, max(0.5, len(categories) - 0.5))


def series_variant_colors(
    table: pd.DataFrame,
    label_column: str = PLUGIN_LABEL_COLUMN,
    workspace: Path = WORKSPACE_DIR,
    palette: Sequence[str] = PLUGIN_PALETTE,
    dark_theme: bool = False,
) -> dict[str, str]:
    """Jednolita paleta wariantów na wykresach: stały kolor wtyczki (1 wariant), odcienie jasności (wiele wariantów)
    albo ciągła skala ``DEGRADATION_COLOR_SCALE`` (przebieg jednego parametru liczbowego jednej wtyczki)."""
    sweep = degradation_numeric_sweep(table, workspace)
    if sweep is not None:
        cmap = matplotlib.colormaps[DEGRADATION_COLOR_SCALE]
        span = sweep.max_value - sweep.min_value
        return {
            str(label): to_hex(cmap((sweep.values_by_params[str(params)] - sweep.min_value) / span))
            for params, label in dict.fromkeys(zip(table["params"], table[label_column]))
        }
    colors: dict[str, str] = {}
    for plugin, labels in table.groupby("plugin", sort=False)[label_column]:
        unique_labels = list(dict.fromkeys(labels))
        base = plugin_color(str(plugin), workspace, palette=palette)
        for index, label in enumerate(unique_labels):
            colors[str(label)] = variant_color(base, index, len(unique_labels), dark_theme=dark_theme)
    return colors


def degradation_series_colors(
    table: pd.DataFrame, label_column: str = PLUGIN_LABEL_COLUMN, workspace: Path = WORKSPACE_DIR
) -> dict[str, str]:
    """Alias zgodności dla ``series_variant_colors`` na wykresie degradacji."""
    return series_variant_colors(table, label_column=label_column, workspace=workspace)


def _draw_degradation(figure: Figure, table: pd.DataFrame, scenario: Scenario, workspace: Path) -> None:
    """Metryka odporności w funkcji PSNR po ataku (WAVES): osobne wiersze dla ataków sygnałowych i geometrycznych.

    Dokładne łamane punkt-do-punktu wyłącznie w kolejności parametru siły ataku (bez sortowania po zaszumionym
    ``attack_psnr`` i bez LOESS); bez zakresu siły – punkty z przedziałem 95% CI bez sztucznego łączenia.
    """
    quality_metric = DEGRADATION_QUALITY_METRICS[0]
    robustness_metrics = list(DEGRADATION_ROBUSTNESS_METRICS)
    groups = degradation_groups(table)
    if not groups:
        return
    series_colors = series_variant_colors(table, workspace=workspace, palette=PDF_PLUGIN_PALETTE, dark_theme=False)
    all_markers = _attack_markers(table)
    axes_grid = np.atleast_2d(figure.subplots(len(groups), len(robustness_metrics)))
    for row_index, (group_title, group_table) in enumerate(groups):
        row_axes = axes_grid[row_index]
        panel_title = group_title if len(groups) > 1 else ""
        _draw_degradation_series_row(
            row_axes, group_table, quality_metric, robustness_metrics, series_colors, all_markers, panel_title, workspace
        )


def _draw_degradation_series_row(
    axes: Sequence[Axes],
    table: pd.DataFrame,
    quality_metric: str,
    robustness_metrics: Sequence[str],
    series_colors: Mapping[str, str],
    all_markers: Mapping[str, str],
    panel_title: str,
    workspace: Path,
) -> None:
    present_labels = list(dict.fromkeys(table[PLUGIN_LABEL_COLUMN]))
    present_attacks = ordered_attacks(table["attack"].unique())
    show_whiskers = len(table) <= DEGRADATION_WHISKER_MAX_POINTS
    compact_legend = len(present_labels) > BAR_LABEL_MAX_ITEMS
    series_order = plugin_order(table["plugin"], workspace) if compact_legend else present_labels
    series_rank = {item: idx for idx, item in enumerate(series_order)}
    x_col = f"{quality_metric}{MEAN_SUFFIX}"
    for axis_index, (axis, metric) in enumerate(zip(axes, robustness_metrics)):
        y_col = f"{metric}{MEAN_SUFFIX}"
        group_cols = ["plugin", "attack"] if compact_legend else [PLUGIN_LABEL_COLUMN, "attack"]
        for (group_key, attack), points in table.groupby(group_cols, sort=False):
            valid_points = points.dropna(subset=[x_col, y_col])
            if valid_points.empty:
                continue
            sweep = attack_strength_param(valid_points)
            if sweep is not None:
                _, param_vals = sweep
                ordered = valid_points.assign(_attack_param=param_vals).sort_values("_attack_param", kind="stable")
            else:
                ordered = valid_points
            x_vals = ordered[x_col].to_numpy(dtype=float)
            y_vals = ordered[y_col].to_numpy(dtype=float)
            color = _pdf_plugin_color(str(group_key), workspace) if compact_legend else series_colors[str(group_key)]
            _, linestyle = series_encoding(series_rank.get(str(group_key), 0), backend="pdf")
            if sweep is not None and len(ordered) >= 2:
                axis.plot(x_vals, y_vals, color=color, linestyle=linestyle, linewidth=1.4, alpha=0.88, zorder=2)
            if show_whiskers:
                err, valid_err = _pdf_uncertainty_err(ordered, metric)
                if valid_err.any():
                    axis.errorbar(
                        x_vals[valid_err],
                        y_vals[valid_err],
                        yerr=err[:, valid_err],
                        fmt="none",
                        ecolor=color,
                        alpha=0.6,
                        capsize=2,
                        zorder=2.2,
                    )
            axis.scatter(
                x_vals,
                y_vals,
                color=color,
                marker=all_markers[str(attack)],
                s=44 if show_whiskers else 28,
                edgecolors="#0F172A",
                linewidths=0.45,
                zorder=3,
            )
        axis.ticklabel_format(useOffset=False)
        if panel_title and axis_index == 0:
            axis.set_title(panel_title, loc="left", fontsize=9, weight="bold")
        attacked_only = ATTACKED_BER_THRESHOLDS if metric == RANDOM_GUESS_METRIC else None
        _finish_axis(axis, metric, METRIC_AXIS_TITLES[quality_metric], thresholds=attacked_only)
        _apply_zero_floor(axis, metric)
    if compact_legend:
        series_handles = [
            Line2D(
                [],
                [],
                color=_pdf_plugin_color(plugin, workspace),
                linestyle=series_encoding(series_rank.get(plugin, 0), backend="pdf")[1],
                linewidth=1.8,
                label=plugin_name(plugin, workspace),
            )
            for plugin in series_order
        ]
    else:
        series_handles = [
            Line2D(
                [],
                [],
                color=series_colors[label],
                linestyle=series_encoding(series_rank.get(label, 0), backend="pdf")[1],
                linewidth=1.8,
                label=label,
            )
            for label in present_labels
        ]
    attack_handles = [
        Line2D([], [], color="#475569", marker=all_markers[attack], linestyle="none", label=attack) for attack in present_attacks
    ]
    axes[0].legend(handles=[*series_handles, *attack_handles], fontsize=6.2)


def _draw_tradeoff(
    figure: Figure, table: pd.DataFrame, scenario: Scenario, workspace: Path, results: pd.DataFrame | None = None
) -> None:
    """BER po atakach (równe ważenie kategorii) w funkcji PSNR osadzenia: dokładne łamane, frontiera Pareto i podrodziny.

    Lewy panel (``axes[0]``): rodziny główne (``ataki klasyczne``, ``ataki DL``) z dokładnymi łamanymi w kolejności
    parametru, 95% CI oraz empiryczną frontierą Pareto. Gdy sesja obejmuje ≥ 2 podrodziny (np. ``Sygnałowe`` i
    ``Geometryczne`` lub ``Ataki DL``), prawy panel (``axes[1]``) prezentuje równo ważony BER w podziale na podrodziny.
    """
    quality_metric, robustness_metric = scenario.metrics
    granular_subfamilies = (
        [sf for sf in available_attack_subfamilies(results) if sf != SUBFAMILY_CLASSICAL_ALL]
        if results is not None and not results.empty
        else []
    )
    show_subfamilies = len(granular_subfamilies) >= 2
    if show_subfamilies:
        axis, subfamily_axis = figure.subplots(1, 2)
    else:
        axis = figure.subplots()
        subfamily_axis = None

    families = tradeoff_families(table)
    sweeps = plugin_numeric_sweeps(families, workspace)
    x_col = f"{quality_metric}{MEAN_SUFFIX}"
    y_col = f"{robustness_metric}{MEAN_SUFFIX}"
    point_labels: list[_PointLabel] = []
    marker_points: list[tuple[float, float]] = []

    for (family, plugin), points in families.groupby([FAMILY_COLUMN, "plugin"], sort=False):
        plugin_key = str(plugin)
        sweep = sweeps.get(plugin_key)
        if sweep is not None:
            ordered = points.assign(_param=points["params"].map(sweep.values_by_params)).sort_values("_param", kind="stable")
        else:
            ordered = points.sort_values(x_col, kind="stable")
        x_values = ordered[x_col].to_numpy(dtype=float)
        y_values = ordered[y_col].to_numpy(dtype=float)
        marker_points.extend(zip(x_values, y_values, strict=True))
        style = FAMILY_PLOT_STYLES[str(family)]
        color = _pdf_plugin_color(plugin_key, workspace)
        dense = len(ordered) > TRADEOFF_ANNOTATE_MAX
        series_label = family_series_label(plugin_name(plugin_key, workspace), str(family))
        if len(ordered) >= 2:
            y_low, y_high = _pdf_uncertainty_bounds(ordered, robustness_metric)
            valid_band = np.isfinite(y_low) & np.isfinite(y_high)
            if np.count_nonzero(valid_band) >= 2 and float(np.nanmax(y_high[valid_band] - y_low[valid_band])) > 1e-12:
                axis.fill_between(x_values[valid_band], y_low[valid_band], y_high[valid_band], color=color, alpha=0.14, linewidth=0, zorder=1)
            axis.errorbar(
                x_values,
                y_values,
                color=color,
                marker=style["marker"],
                markersize=5.2 if dense else 6.0,
                markeredgecolor="#0F172A",
                markeredgewidth=0.5,
                linestyle=style["linestyle"],
                linewidth=1.7,
                label=series_label,
                zorder=3,
            )
            key_indices = sorted({0, len(ordered) // 2, len(ordered) - 1}) if dense else list(range(len(ordered)))
            for index in key_indices:
                params = str(ordered["params"].iloc[index])
                text = (
                    _format_params({sweep.param_name: json.loads(params)[sweep.param_name]})
                    if sweep is not None
                    else str(ordered[PLUGIN_LABEL_COLUMN].iloc[index])
                )
                point = (float(x_values[index]), float(y_values[index]))
                point_labels.append(_point_label(axis, text, point, (plugin_key, params), fontsize=6.0))
        else:
            xerr_arr, x_valid = _pdf_uncertainty_err(ordered, quality_metric)
            yerr_arr, y_valid = _pdf_uncertainty_err(ordered, robustness_metric)
            axis.errorbar(
                x_values,
                y_values,
                xerr=xerr_arr if x_valid.any() else None,
                yerr=yerr_arr if y_valid.any() else None,
                color=color,
                marker=style["marker"],
                markersize=7.2,
                markeredgecolor="#0F172A",
                markeredgewidth=0.6,
                linestyle="none",
                capsize=3,
                label=series_label,
                zorder=3,
            )
            point_labels.append(
                _point_label(
                    axis,
                    str(ordered[PLUGIN_LABEL_COLUMN].iloc[0]),
                    (float(x_values[0]), float(y_values[0])),
                    (plugin_key, str(ordered["params"].iloc[0])),
                    fontsize=6.5,
                )
            )

    for family_key, sub_df in families.groupby(FAMILY_COLUMN, sort=False):
        if len(sub_df) < 2:
            continue
        frontier = pareto_frontier(sub_df, x_col, y_col)
        if frontier.empty:
            continue
        fx = frontier[x_col].to_numpy(dtype=float)
        fy = frontier[y_col].to_numpy(dtype=float)
        if len(frontier) >= 2:
            axis.plot(
                fx,
                fy,
                color=PDF_PARETO_COLOR,
                linestyle=":",
                linewidth=1.6,
                drawstyle="steps-pre",
                label=f"Frontiera Pareto ({FAMILY_LABELS[str(family_key)]})",
                zorder=3.6,
            )
        axis.scatter(
            fx,
            fy,
            facecolors="none",
            edgecolors=PDF_PARETO_COLOR,
            s=115,
            linewidths=1.5,
            label=None if len(frontier) >= 2 else f"Frontiera Pareto ({FAMILY_LABELS[str(family_key)]})",
            zorder=3.8,
        )

    _labelled_vline(axis, METRIC_THRESHOLDS[quality_metric][0])
    axis.ticklabel_format(useOffset=False)
    if show_subfamilies:
        axis.set_title("Kompromis PSNR vs BER i frontiera Pareto", loc="left", fontsize=8.5, weight="bold")
    _finish_axis(axis, robustness_metric, METRIC_AXIS_TITLES[quality_metric], thresholds=ATTACKED_BER_THRESHOLDS)
    _apply_zero_floor(axis, robustness_metric)
    axis.legend(fontsize=6.5)

    if subfamily_axis is not None and results is not None:
        _draw_tradeoff_subfamilies(subfamily_axis, results, granular_subfamilies, workspace)
    _place_point_labels(figure, axis, point_labels, marker_points)


class _PointLabel(NamedTuple):
    annotation: Annotation
    variant: tuple[str, str]


def _point_label(
    axis: Axes, text: str, point: tuple[float, float], variant: tuple[str, str], *, fontsize: float
) -> _PointLabel:
    """Etykieta punktu wariantu ``(plugin, params)`` z ukrytą linią odniesienia; położenie ustala ``_place_point_labels``."""
    first = POINT_LABEL_OFFSETS[0]
    annotation = axis.annotate(
        text,
        point,
        textcoords="offset points",
        xytext=(first.dx, first.dy),
        ha=first.ha,
        va=first.va,
        fontsize=fontsize,
        arrowprops={"arrowstyle": "-", "color": POINT_LABEL_LEADER_COLOR, "linewidth": 0.5, "shrinkA": 1.0, "shrinkB": 4.0},
    )
    annotation.set_in_layout(False)
    if annotation.arrow_patch is not None:
        annotation.arrow_patch.set_visible(False)
    return _PointLabel(annotation, variant)


def _place_point_labels(
    figure: Figure, axis: Axes, labels: Sequence[_PointLabel], points: Sequence[tuple[float, float]]
) -> None:
    """Etykiety punktów bez wzajemnego nakładania: zachłannie, w kolejności rysowania serii.

    Etykieta zajmuje pierwsze położenie z ``POINT_LABEL_OFFSETS``, które nie nachodzi na etykiety już postawione,
    napisy osi (progi) ani znaczniki punktów i nie wychodzi poza oś, a bez takiego położenia – położenie o
    najmniejszej kolizji.
    Wariant ``(plugin, params)`` ma ten sam PSNR osadzenia w obu rodzinach ataków, więc jego druga etykieta jest
    ukrywana, gdy punkty leżą bliżej niż ``POINT_LABEL_DUPLICATE_DISTANCE`` albo gdy nie ma dla niej wolnego
    miejsca. Kolizje liczone są po wykonaniu układu ``constrained``, czyli przy wymiarach osi ze strony PDF.
    """
    if not labels:
        return
    renderer = FigureCanvasAgg(figure).get_renderer()
    layout = figure.get_layout_engine()
    if layout is not None:
        layout.execute(figure)
    axes_box = axis.get_window_extent(renderer)
    points_to_pixels = figure.dpi / 72.0
    half = POINT_LABEL_MARKER_HALF_SIZE * points_to_pixels
    pixels = axis.transData.transform(np.asarray(points, dtype=float).reshape(-1, 2))
    markers = [
        Bbox.from_extents(x - half, y - half, x + half, y + half) for x, y in pixels if math.isfinite(x) and math.isfinite(y)
    ]
    own_annotations = {label.annotation for label in labels}
    placed = [text.get_window_extent(renderer) for text in axis.texts if text.get_visible() and text not in own_annotations]
    labelled: dict[tuple[str, str], list[np.ndarray]] = {}
    for label in labels:
        anchor = axis.transData.transform(label.annotation.xy)
        if any(
            float(np.hypot(*(anchor - other))) < POINT_LABEL_DUPLICATE_DISTANCE * points_to_pixels
            for other in labelled.get(label.variant, [])
        ):
            label.annotation.set_visible(False)
            continue
        best_collision, best_offset, best_box = math.inf, POINT_LABEL_OFFSETS[0], None
        for offset in POINT_LABEL_OFFSETS:
            box = _label_box(label.annotation, offset, renderer)
            collision = _label_collision(box, placed, markers, axes_box)
            if collision < best_collision:
                best_collision, best_offset, best_box = collision, offset, box
            if collision == 0.0:
                break
        if best_box is None or (best_collision > 0.0 and label.variant in labelled):
            label.annotation.set_visible(False)
            continue
        _label_box(label.annotation, best_offset, renderer)
        if label.annotation.arrow_patch is not None:
            label.annotation.arrow_patch.set_visible(math.hypot(best_offset.dx, best_offset.dy) >= POINT_LABEL_LEADER_MIN_OFFSET)
        placed.append(best_box)
        labelled.setdefault(label.variant, []).append(anchor)


def _label_box(annotation: Annotation, offset: PointLabelOffset, renderer: RendererBase) -> Bbox:
    """Ramka samego tekstu etykiety (bez linii odniesienia) po przestawieniu jej w położenie ``offset``."""
    annotation.xyann = (offset.dx, offset.dy)
    annotation.set_horizontalalignment(offset.ha)
    annotation.set_verticalalignment(offset.va)
    annotation.update_positions(renderer)
    return Text.get_window_extent(annotation, renderer)


def _label_collision(box: Bbox, placed: Sequence[Bbox], markers: Sequence[Bbox], axes_box: Bbox) -> float:
    labels_overlap = sum(_overlap_area(box, other) for other in placed)
    outside = max(box.width * box.height - _overlap_area(box, axes_box), 0.0)
    markers_overlap = sum(_overlap_area(box, marker) for marker in markers)
    return POINT_LABEL_OVERLAP_WEIGHT * (labels_overlap + outside) + markers_overlap


def _overlap_area(first: Bbox, second: Bbox) -> float:
    width = min(first.x1, second.x1) - max(first.x0, second.x0)
    height = min(first.y1, second.y1) - max(first.y0, second.y0)
    return max(width, 0.0) * max(height, 0.0)


def _draw_tradeoff_subfamilies(
    axis: Axes, results: pd.DataFrame, subfamilies: Sequence[str], workspace: Path
) -> None:
    """Prawy panel kompromisu: równo ważony BER w podziale na podrodziny ataków (dot-and-interval, 95% CI)."""
    sub_table = tradeoff_subfamily_table(results, subfamilies, workspace=workspace)
    if sub_table.empty:
        axis.set_axis_off()
        return
    sf_labels = [ATTACK_SUBFAMILIES[sf] for sf in subfamilies if sf in set(sub_table[SUBFAMILY_COLUMN])]
    plugins = list(dict.fromkeys(sub_table[PLUGIN_LABEL_COLUMN]))
    dense = len(plugins) > ROBUSTNESS_DENSE_GROUP_MAX
    series_keys_list = plugin_order(sub_table["plugin"], workspace) if dense else plugins
    n_series = max(1, len(series_keys_list))
    offsets = np.linspace(-0.24, 0.24, n_series) if (1 < n_series <= ROBUSTNESS_DENSE_GROUP_MAX) else np.zeros(n_series)
    colors = series_variant_colors(sub_table, workspace=workspace, palette=PDF_PLUGIN_PALETTE, dark_theme=False)

    for index, series_id in enumerate(series_keys_list):
        if dense:
            sub = sub_table[sub_table["plugin"] == series_id]
            agg = sub.groupby(SUBFAMILY_COLUMN, sort=False)["ber_mean"].mean().reset_index()
            color = _pdf_plugin_color(str(series_id), workspace)
            display_name = plugin_name(str(series_id), workspace)
            x_pos = np.array([sf_labels.index(ATTACK_SUBFAMILIES[str(sf)]) + offsets[index] for sf in agg[SUBFAMILY_COLUMN]], dtype=float)
            y_vals = agg["ber_mean"].to_numpy(dtype=float)
            marker = series_encoding(index, backend="pdf")[0]
            axis.scatter(x_pos, y_vals, color=color, marker=marker, s=36, edgecolors="#0F172A", linewidths=0.5, label=display_name, zorder=3)
            continue
        sub = sub_table[sub_table[PLUGIN_LABEL_COLUMN] == series_id]
        color = colors[str(series_id)]
        marker = series_encoding(index, backend="pdf")[0]
        x_pos = np.array([sf_labels.index(str(lbl)) + offsets[index] for lbl in sub[SUBFAMILY_LABEL_COLUMN]], dtype=float)
        y_vals = sub["ber_mean"].to_numpy(dtype=float)
        err, valid_err = _pdf_uncertainty_err(sub, "ber")
        if valid_err.any():
            axis.errorbar(
                x_pos[valid_err],
                y_vals[valid_err],
                yerr=err[:, valid_err],
                fmt="none",
                ecolor=color,
                alpha=0.65,
                elinewidth=1.0,
                capsize=2.2,
                zorder=2.2,
            )
        axis.scatter(x_pos, y_vals, color=color, marker=marker, s=46, edgecolors="#0F172A", linewidths=0.5, label=str(series_id), zorder=3)

    axis.set_title("Odporność według podrodzin ataków", loc="left", fontsize=8.5, weight="bold")
    axis.set_xticks(range(len(sf_labels)), sf_labels, rotation=20, ha="right")
    axis.set_xlim(-0.5, max(0.5, len(sf_labels) - 0.5))
    _finish_axis(axis, "ber", "Podrodzina ataków", thresholds=ATTACKED_BER_THRESHOLDS)
    _apply_zero_floor(axis, "ber")
    axis.legend(fontsize=6.2)


def _draw_attack_param(figure: Figure, table: pd.DataFrame, scenario: Scenario, workspace: Path) -> None:
    styles = _series_styles(table, workspace)
    shown_metrics = ("ber", "ncc") if scenario.plugin is None else scenario.metrics
    dense_multi = len(styles) > 2 and table[VALUE_COLUMN].nunique() > DENSE_WHISKER_MAX
    axes = np.atleast_1d(figure.subplots(1, len(shown_metrics)))
    for axis, metric in zip(axes, shown_metrics):
        if not has_values(table, f"{metric}{MEAN_SUFFIX}"):
            _no_values(axis, metric)
            continue
        for label, style in styles.items():
            series = table[table[PLUGIN_LABEL_COLUMN] == label]
            _line(
                axis,
                series,
                metric,
                label,
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                suppress_whiskers=dense_multi,
            )
        attacked_only = ATTACKED_BER_THRESHOLDS if metric == RANDOM_GUESS_METRIC else None
        _finish_axis(axis, metric, f"{scenario.attack}.{scenario.param}", thresholds=attacked_only)
        _apply_zero_floor(axis, metric)
    if len(styles) <= BAR_LABEL_MAX_ITEMS:
        axes[0].legend(fontsize=6.5)


def _draw_plugin_param(
    figure: Figure, table: pd.DataFrame, scenario: Scenario, workspace: Path, results: pd.DataFrame | None = None
) -> None:
    """PSNR i SSIM (``none``) oraz BER i NCC (seria na każdy wariant ataku) w funkcji parametru + linie referencyjne."""
    x_title = f"{plugin_name(str(scenario.plugin), workspace)}: {scenario.param}"
    quality_axes, robustness_axes = figure.subplots(2, 2)
    baseline = table[table["attack"] == NO_ATTACK]
    attack_labels = list(dict.fromkeys(table[ATTACK_LABEL_COLUMN]))
    dense_multi = len(attack_labels) > 2 and table[VALUE_COLUMN].nunique() > DENSE_WHISKER_MAX
    ref_table = (
        plugin_param_references(results, scenario, workspace)
        if results is not None and not results.empty
        else pd.DataFrame()
    )
    numeric_values = all(isinstance(value, int | float) and not isinstance(value, bool) for value in table[VALUE_COLUMN].unique())
    x_bounds: tuple[float, float] | None = None
    if numeric_values and not table.empty:
        num_x = pd.to_numeric(table[VALUE_COLUMN], errors="coerce").dropna()
        if not num_x.empty:
            x_bounds = (float(num_x.min()), float(num_x.max()))

    for axis, metric in zip(quality_axes, PLUGIN_SWEEP_QUALITY_METRICS):
        _line(
            axis,
            baseline,
            metric,
            plugin_name(str(scenario.plugin), workspace),
            color=_pdf_plugin_color(str(scenario.plugin), workspace),
            marker="o",
            linestyle="-",
        )
        if x_bounds is not None and not ref_table.empty:
            ref_none = ref_table[ref_table["attack"] == NO_ATTACK]
            ref_low, ref_high = _pdf_uncertainty_bounds(ref_none, metric)
            for ref_idx, (_, row) in enumerate(ref_none.iterrows(), start=1):
                r_color = _pdf_plugin_color(str(row["plugin"]), workspace)
                r_marker = series_encoding(ref_idx, backend="pdf")[0]
                mean_val = float(row[f"{metric}{MEAN_SUFFIX}"])
                _draw_pdf_reference_line(
                    axis,
                    x_bounds[0],
                    x_bounds[1],
                    mean_val,
                    float(ref_low[ref_idx - 1]),
                    float(ref_high[ref_idx - 1]),
                    r_color,
                    r_marker,
                    f"{row[PLUGIN_LABEL_COLUMN]} (odniesienie)",
                    direct_label=f"{row[PLUGIN_LABEL_COLUMN]}: {format_metric(metric, mean_val)}",
                )
        _finish_axis(axis, metric, x_title)
    if x_bounds is not None and not ref_table.empty:
        quality_axes[0].legend(fontsize=6.2)

    for axis, metric in zip(robustness_axes, PLUGIN_SWEEP_ROBUSTNESS_METRICS):
        for index, label in enumerate(attack_labels):
            sub = table[table[ATTACK_LABEL_COLUMN] == label]
            marker, linestyle = series_encoding(index, backend="pdf")
            _line(
                axis,
                sub,
                metric,
                label,
                color=PDF_PLUGIN_PALETTE[index % len(PDF_PLUGIN_PALETTE)],
                marker=marker,
                linestyle=linestyle,
                suppress_whiskers=dense_multi,
            )
        if x_bounds is not None and not ref_table.empty:
            _draw_plugin_param_robustness_refs_pdf(axis, ref_table, metric, attack_labels, x_bounds, workspace)
        _finish_axis(axis, metric, x_title)
        _apply_zero_floor(axis, metric)
    handles, labels = robustness_axes[0].get_legend_handles_labels()
    legend = figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, FOOTER_HEIGHT + NOTE_HEIGHT + 0.005),
        bbox_transform=figure.transFigure,
        ncol=min(4, max(1, len(labels))),
        fontsize=5.8,
        frameon=True,
    )
    legend.set_in_layout(False)


def _draw_plugin_param_robustness_refs_pdf(
    axis: Axes,
    ref_table: pd.DataFrame,
    metric: str,
    attack_labels: Sequence[str],
    x_bounds: tuple[float, float],
    workspace: Path,
) -> None:
    """Poziome linie referencyjne stałych wtyczek na wykresach BER/NCC w PDF ``plugin_param``."""
    y_col = f"{metric}{MEAN_SUFFIX}"
    matching = ref_table[ref_table[ATTACK_LABEL_COLUMN].isin(attack_labels)]
    if matching.empty:
        return
    if len(attack_labels) <= 3:
        ref_low, ref_high = _pdf_uncertainty_bounds(matching, metric)
        for idx, (_, row) in enumerate(matching.iterrows()):
            r_color = _pdf_plugin_color(str(row["plugin"]), workspace)
            r_marker = series_encoding(idx, backend="pdf")[0]
            mean_val = float(row[y_col])
            short = f"{row[PLUGIN_LABEL_COLUMN]} ({row[ATTACK_LABEL_COLUMN]}): {format_metric(metric, mean_val)}"
            _draw_pdf_reference_line(
                axis,
                x_bounds[0],
                x_bounds[1],
                mean_val,
                float(ref_low[idx]),
                float(ref_high[idx]),
                r_color,
                r_marker,
                short,
                direct_label=short,
            )
        return
    attacked_refs = matching[matching["attack"] != NO_ATTACK]
    source = attacked_refs if not attacked_refs.empty else matching
    for idx, (series_label, group) in enumerate(source.groupby(PLUGIN_LABEL_COLUMN, sort=False)):
        r_color = _pdf_plugin_color(str(group["plugin"].iloc[0]), workspace)
        r_marker = series_encoding(idx, backend="pdf")[0]
        mean_val = float(group[y_col].mean())
        short = f"{series_label} (śr. po atakach): {format_metric(metric, mean_val)}"
        _draw_pdf_reference_line(
            axis,
            x_bounds[0],
            x_bounds[1],
            mean_val,
            math.nan,
            math.nan,
            r_color,
            r_marker,
            short,
            direct_label=f"{series_label}: {format_metric(metric, mean_val)}",
        )


def _line(axis: Axes, series: pd.DataFrame, metric: str, label: str, suppress_whiskers: bool = False, **style: Any) -> None:
    """Dokładna łamana punkt-do-punktu w kolejności parametru z pasmem albo wąsami 95% CI (bez LOESS)."""
    values = list(series[VALUE_COLUMN])
    numeric = all(isinstance(value, int | float) and not isinstance(value, bool) for value in values)
    color = style.get("color")
    marker = style.get("marker", "o")
    linestyle = style.get("linestyle", "-")
    if numeric:
        ordered = series.assign(_x_num=pd.to_numeric(series[VALUE_COLUMN], errors="coerce")).sort_values("_x_num", kind="stable")
        x_values = ordered["_x_num"].to_numpy(dtype=float)
        y_values = ordered[f"{metric}{MEAN_SUFFIX}"].to_numpy(dtype=float)
        if not suppress_whiskers:
            if len(x_values) > DENSE_WHISKER_MAX:
                y_low, y_high = _pdf_uncertainty_bounds(ordered, metric)
                valid_band = np.isfinite(y_low) & np.isfinite(y_high)
                if np.count_nonzero(valid_band) >= 2 and float(np.nanmax(y_high[valid_band] - y_low[valid_band])) > 1e-12:
                    axis.fill_between(x_values[valid_band], y_low[valid_band], y_high[valid_band], color=color, alpha=0.14, linewidth=0, zorder=1)
            else:
                err, valid_err = _pdf_uncertainty_err(ordered, metric)
                if valid_err.any():
                    axis.errorbar(
                        x_values[valid_err],
                        y_values[valid_err],
                        yerr=err[:, valid_err],
                        fmt="none",
                        ecolor=color,
                        alpha=0.6,
                        capsize=2.5,
                        zorder=2.2,
                    )
        axis.plot(
            x_values,
            y_values,
            color=color,
            linestyle=linestyle,
            linewidth=1.6,
            marker=marker,
            markersize=4.5 if len(x_values) > DENSE_WHISKER_MAX else 5.5,
            markeredgecolor="#0F172A",
            markeredgewidth=0.45,
            label=label,
            zorder=3,
        )
        return
    positions = [str(value) for value in values]
    y_values = series[f"{metric}{MEAN_SUFFIX}"].to_numpy(dtype=float)
    err, valid_err = _pdf_uncertainty_err(series, metric)
    axis.errorbar(
        positions,
        y_values,
        yerr=err if (not suppress_whiskers and valid_err.any()) else None,
        capsize=3,
        label=label,
        color=color,
        marker=marker,
        linestyle=linestyle,
    )


def _no_values(axis: Axes, metric: str) -> None:
    axis.set_axis_off()
    axis.text(
        0.5,
        0.5,
        f"Brak wartości {metric} w results.csv\n(sesja sprzed dodania kolumny)",
        ha="center",
        va="center",
        transform=axis.transAxes,
    )


def _ber_matrix_pages(
    table: pd.DataFrame,
    scenario: Scenario,
    workspace: Path,
    heatmap_colorscale: str = DEFAULT_HEATMAP_COLORSCALE,
) -> list[Figure]:
    """Mapa ciepła średniego BER dzielona na strony A4 przy > ``BER_MATRIX_PDF_MAX_ROWS`` wariantach."""
    resolved_scale = resolve_heatmap_colorscale(heatmap_colorscale)
    rows = list(dict.fromkeys(table[PLUGIN_LABEL_COLUMN]))
    chunks = [rows[start : start + BER_MATRIX_PDF_MAX_ROWS] for start in range(0, len(rows), BER_MATRIX_PDF_MAX_ROWS)] or [[]]
    pages: list[Figure] = []
    for index, chunk in enumerate(chunks):
        part = table[table[PLUGIN_LABEL_COLUMN].isin(chunk)] if chunk else table
        has_inversion = bool(
            (pd.to_numeric(part[f"{scenario.metrics[0]}{MEAN_SUFFIX}"], errors="coerce") > metrics.RANDOM_GUESS_BER + BER_INVERSION_TOLERANCE).any()
        )
        note = f"Skala barw: {resolved_scale} (zakres 0 – {metrics.RANDOM_GUESS_BER})."
        if has_inversion:
            note += " Komórki z gwiazdką (*) i obramowaniem oznaczają inwersję bitów (BER > 0.5, kolor over poza skalą 0–0.5)."
        figure = _chart_figure(A4_LANDSCAPE, note)
        suffix = f" – część {index + 1}/{len(chunks)}" if len(chunks) > 1 else ""
        figure.suptitle(f"{scenario.title}{suffix}\n{_scenario_chips(scenario, part, workspace)}", fontsize=12, x=0.02, ha="left")
        _draw_ber_matrix(figure, part, scenario, workspace, resolved_scale)
        pages.append(figure)
    return pages


def _draw_ber_matrix(
    figure: Figure,
    table: pd.DataFrame,
    scenario: Scenario,
    _workspace: Path,
    heatmap_colorscale: str = DEFAULT_HEATMAP_COLORSCALE,
) -> None:
    """Mapa ciepła średniego BER w percepcyjnej skali (``inferno`` domyślnie) z adaptacyjnym kontrastem i ``BER > 0.5``."""
    resolved_scale = resolve_heatmap_colorscale(heatmap_colorscale)
    metric = scenario.metrics[0]
    axis = figure.subplots()
    rows = list(dict.fromkeys(table[PLUGIN_LABEL_COLUMN]))
    columns = list(dict.fromkeys(table.sort_values(["attack"], key=attack_rank, kind="stable")[ATTACK_LABEL_COLUMN]))
    matrix = table.pivot_table(index=PLUGIN_LABEL_COLUMN, columns=ATTACK_LABEL_COLUMN, values=f"{metric}{MEAN_SUFFIX}").reindex(
        index=rows, columns=columns
    )
    cmap = matplotlib.colormaps[resolved_scale].with_extremes(over=BER_INVERSION_OVER_COLOR, bad=MISSING_CELL_COLOR)
    values_arr = matrix.to_numpy(dtype=float)
    image = axis.imshow(values_arr, cmap=cmap, vmin=0.0, vmax=metrics.RANDOM_GUESS_BER, aspect="auto")
    for row_index, column_index in np.ndindex(matrix.shape):
        value = float(values_arr[row_index, column_index])
        inverted = math.isfinite(value) and value > metrics.RANDOM_GUESS_BER + BER_INVERSION_TOLERANCE
        if inverted:
            cell_text = f"{format_number(value, METRIC_DECIMALS[metric])}*"
            text_color = LIGHT_TEXT_HEX
            axis.add_patch(
                Rectangle(
                    (column_index - 0.48, row_index - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor=BER_INVERSION_BORDER_PDF,
                    linewidth=1.6,
                    zorder=4,
                )
            )
        else:
            cell_text = format_number(value, METRIC_DECIMALS[metric])
            text_color = heatmap_cell_text_color(value, 0.0, metrics.RANDOM_GUESS_BER, resolved_scale)
        axis.text(
            column_index,
            row_index,
            cell_text,
            ha="center",
            va="center",
            fontsize=6.2,
            color=text_color,
            weight="bold" if inverted else "normal",
            zorder=5,
        )
    axis.set_xticks(range(len(columns)), columns, rotation=30, ha="right")
    axis.set_yticks(range(len(rows)), rows)
    axis.set_xlabel("Wariant ataku")
    axis.set_ylabel(SERIES_AXIS_TITLE)
    figure.colorbar(
        image,
        ax=axis,
        extend="max",
        label=f"Średni BER (skala {resolved_scale} 0 – {metrics.RANDOM_GUESS_BER}; > 0.5: inwersja)",
    )


@dataclass(frozen=True)
class _MarksLayout:
    image: str
    rows: pd.DataFrame
    series: list[str]
    attacks: list[str]
    hidden: str


def _marks_layout(table: pd.DataFrame, workspace: Path = WORKSPACE_DIR) -> _MarksLayout:
    """Pierwszy obraz tabeli znaków: próbka przekrojowa ``representative_series()`` i do ``MAX_MARK_COLUMNS`` ataków."""
    image = str(table[IMAGE_COLUMN].iloc[0])
    rows = table[table[IMAGE_COLUMN] == image]
    all_series = list(dict.fromkeys(rows[PLUGIN_LABEL_COLUMN]))
    selected_series = representative_series(rows, label_column=PLUGIN_LABEL_COLUMN, max_items=MAX_MARK_ROWS, workspace=workspace)
    attacks = list(dict.fromkeys(rows.sort_values(["attack"], key=attack_rank, kind="stable")[ATTACK_LABEL_COLUMN]))
    hidden = ""
    if len(all_series) > len(selected_series) or len(attacks) > MAX_MARK_COLUMNS:
        hidden = (
            f"próbka przekrojowa: {len(selected_series)} z {len(all_series)} wariantów wtyczek "
            f"i {min(len(attacks), MAX_MARK_COLUMNS)} z {len(attacks)} wariantów ataku"
        )
    return _MarksLayout(image, rows, selected_series, attacks[:MAX_MARK_COLUMNS], hidden)


def _draw_marks(
    figure: Figure, table: pd.DataFrame, session: Path, manifest: Mapping[str, Any], workspace: Path = WORKSPACE_DIR
) -> None:
    """Siatka znaków odzyskanych pierwszego obrazu: próbka przekrojowa wtyczek × znak wzorcowy i warianty ataku."""
    if table.empty:
        return
    layout = _marks_layout(table, workspace)
    axes = figure.subplots(len(layout.series), len(layout.attacks) + 1, squeeze=False)
    for axis in axes.ravel():
        axis.set_xticks([])
        axis.set_yticks([])
    try:
        reference: np.ndarray | None = reference_logo(manifest, layout.image)
    except (OSError, ValueError):
        reference = None
    _draw_mark(axes[0][0], reference, "Znak wzorcowy")
    for axis in axes[1:, 0]:
        axis.set_axis_off()
    for row_index, label in enumerate(layout.series):
        axes[row_index][1].set_ylabel(
            textwrap.fill(label, 18),
            fontsize=6.2,
            rotation=0,
            ha="right",
            va="center",
            labelpad=4,
        )
        for column_index, attack in enumerate(layout.attacks, start=1):
            axis = axes[row_index][column_index]
            match = layout.rows[(layout.rows[PLUGIN_LABEL_COLUMN] == label) & (layout.rows[ATTACK_LABEL_COLUMN] == attack)]
            if match.empty:
                axis.set_axis_off()
                continue
            row = match.iloc[0]
            path = recovered_mark_path(session, row)
            _draw_mark(axis, payload_mgr.load_logo(path) if path.is_file() else None, f"BER {format_number(row['ber'], METRIC_DECIMALS['ber'])}")
            if row_index == 0:
                axis.set_title(textwrap.fill(attack, 18), fontsize=6)


def _draw_mark(axis: Axes, logo: np.ndarray | None, caption: str) -> None:
    if logo is None:
        axis.text(0.5, 0.5, "brak pliku", ha="center", va="center", transform=axis.transAxes, fontsize=6)
    else:
        axis.imshow(logo, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axis.set_xlabel(caption, fontsize=6)


def _draw_timing(figure: Figure, table: pd.DataFrame, scenario: Scenario, workspace: Path) -> None:
    styles = _series_styles(table, workspace)
    use_log = should_use_log_timing(table, scenario.metrics)
    axes = figure.subplots(1, 2)
    legend_added = False
    for axis, metric in zip(axes, scenario.metrics):
        legend_added = _draw_point_comparison_axis(axis, table, metric, styles, workspace, log_y=use_log) or legend_added
    if legend_added:
        axes[0].legend(fontsize=6.5)


def _comparison_pages(first_dir: Path, second_dir: Path, workspace: Path) -> list[Figure]:
    """Strony PDF zestawienia dwóch sesji: metadane pary, wykresy PSNR/BER (``PDF_COMPARISON_COLORS``) i tabele różnic."""
    if first_dir.resolve() == second_dir.resolve():
        raise ValueError(f"Zestawienie wymaga dwóch różnych sesji, podano dwa razy {first_dir.name!r}.")
    first_manifest = storage_mgr.read_manifest(first_dir)
    second_manifest = storage_mgr.read_manifest(second_dir)
    first_results = storage_mgr.read_results(first_dir)
    second_results = storage_mgr.read_results(second_dir)
    comparison = compare_sessions(first_results, second_results, workspace)
    labels = (first_dir.name, second_dir.name)
    common_algos = int((comparison.overview["capacity_bits_1"].notna() & comparison.overview["capacity_bits_2"].notna()).sum())
    common_attacks = int((comparison.attacks["ber_mean_1"].notna() & comparison.attacks["ber_mean_2"].notna()).sum())
    meta_sections = [
        (
            "Sesja 1",
            [
                f"Slot: {first_dir.name}",
                f"Utworzona: {first_manifest.get('created', MISSING_VALUE)}",
                f"Profil: {first_manifest.get('profile', MISSING_VALUE)}",
                f"Ładunek: {payload_text(first_manifest.get('payload', {}))}",
                f"Obrazy: {len(first_manifest.get('images', []))}",
            ],
        ),
        (
            "Sesja 2",
            [
                f"Slot: {second_dir.name}",
                f"Utworzona: {second_manifest.get('created', MISSING_VALUE)}",
                f"Profil: {second_manifest.get('profile', MISSING_VALUE)}",
                f"Ładunek: {payload_text(second_manifest.get('payload', {}))}",
                f"Obrazy: {len(second_manifest.get('images', []))}",
            ],
        ),
        (
            "Zakres porównania",
            [
                f"Wspólne warianty algorytmów: {common_algos}/{len(comparison.overview)}",
                f"Wspólne warianty ataku: {common_attacks}/{len(comparison.attacks)}",
                COMPARISON_LEGEND,
            ],
        ),
    ]
    overview_text = with_plugin_names(format_comparison(comparison.overview, COMPARISON_OVERVIEW_METRICS), workspace)
    attacks_text = with_plugin_names(format_comparison(comparison.attacks, COMPARISON_ATTACK_METRICS), workspace)
    return [
        *_text_pages(f"{TITLE_COMPARISON}: {labels[0]} vs {labels[1]}", meta_sections),
        _comparison_chart_page(comparison, labels, workspace),
        *_text_table_pages(
            f"{TITLE_COMPARISON}: algorytmy ({labels[0]} → {labels[1]})",
            overview_text,
            _proportional_widths(overview_text.columns),
            FPR_TEXT_LEFT_COLUMNS,
            COMPARISON_LEGEND,
        ),
        *_text_table_pages(
            f"{TITLE_COMPARISON}: warianty ataku ({labels[0]} → {labels[1]})",
            attacks_text,
            _proportional_widths(attacks_text.columns),
            FPR_TEXT_LEFT_COLUMNS,
            COMPARISON_LEGEND,
        ),
    ]


def _proportional_widths(columns: Sequence[str]) -> dict[str, float]:
    """Proporcjonalne szerokości kolumn tabeli tekstowej A4 (suma 1.0)."""
    weights = {
        "plugin": 1.1,
        "params": 2.0,
        "attack": 1.3,
        "attack_params": 2.0,
        SUMMARY_COUNT_COLUMN: 0.7,
    }
    raw = [weights.get(col, 1.4) for col in columns]
    total = sum(raw) or 1.0
    return {col: weight / total for col, weight in zip(columns, raw, strict=True)}


def _comparison_chart_page(comparison: SessionComparison, labels: tuple[str, str], workspace: Path) -> Figure:
    """Strona wykresów zestawienia dwóch sesji (PSNR i BER, para ``PDF_COMPARISON_COLORS``, bez LOESS)."""
    ov = comparison.overview
    all_single = bool(
        (pd.to_numeric(ov["n_1"], errors="coerce").dropna() < 2).all()
        and (pd.to_numeric(ov["n_2"], errors="coerce").dropna() < 2).all()
    )
    note = (
        f"Kontrastowa para sesji: {labels[0]} vs {labels[1]} (95% CI po obrazach). "
        + (SINGLE_IMAGE_NOTE if all_single else "")
    ).strip()
    figure = _chart_figure(A4_LANDSCAPE, note)
    figure.suptitle(
        f"{TITLE_COMPARISON}: {labels[0]} vs {labels[1]}\nMetryki: PSNR [dB], BER (ataki klasyczne, równe ważenie kategorii)",
        fontsize=12,
        x=0.02,
        ha="left",
    )
    psnr_axis, ber_axis = figure.subplots(1, 2)
    _draw_comparison_axis(psnr_axis, ov, "psnr", labels, workspace)
    _draw_comparison_axis(ber_axis, ov, "ber", labels, workspace, thresholds=ATTACKED_BER_THRESHOLDS)
    psnr_axis.legend(fontsize=6.5)
    return figure


def _draw_comparison_axis(
    axis: Axes,
    overview: pd.DataFrame,
    metric: str,
    labels: tuple[str, str],
    workspace: Path,
    thresholds: Sequence[Threshold] | None = None,
) -> None:
    """Wykres porównania dwóch sesji (dot-and-interval / dumbbell albo dokładna łamana dla przebiegu) bez LOESS."""
    sweeps = plugin_numeric_sweeps(overview, workspace)
    shared_param = _shared_numeric_sweep_param(sweeps)
    suffixes = (FIRST_SUFFIX, SECOND_SUFFIX)

    if shared_param is not None:
        all_x: list[float] = []
        for s_idx, (suffix, s_label) in enumerate(zip(suffixes, labels, strict=True)):
            color = PDF_COMPARISON_COLORS[s_idx]
            marker = PDF_COMPARISON_MARKERS[s_idx]
            linestyle = PDF_COMPARISON_LINESTYLES[s_idx]
            y_col = f"{metric}{MEAN_SUFFIX}{suffix}"
            lo_col = f"{metric}{CI_LOW_SUFFIX}{suffix}"
            hi_col = f"{metric}{CI_HIGH_SUFFIX}{suffix}"
            n_col = f"{SUMMARY_COUNT_COLUMN}{suffix}"
            for plugin, sweep in sweeps.items():
                sub = overview[overview["plugin"] == plugin].dropna(subset=[y_col])
                if sub.empty:
                    continue
                ordered = sub.assign(_p=sub["params"].map(sweep.values_by_params)).sort_values("_p", kind="stable")
                x_vals = ordered["_p"].to_numpy(dtype=float)
                y_vals = ordered[y_col].to_numpy(dtype=float)
                all_x.extend(x_vals.tolist())
                counts = pd.to_numeric(ordered[n_col], errors="coerce").fillna(0).to_numpy(dtype=float)
                lo_arr = pd.to_numeric(ordered[lo_col], errors="coerce").to_numpy(dtype=float)
                hi_arr = pd.to_numeric(ordered[hi_col], errors="coerce").to_numpy(dtype=float)
                valid_band = (counts >= 2) & np.isfinite(lo_arr) & np.isfinite(hi_arr)
                if np.count_nonzero(valid_band) >= 2 and float(np.nanmax(hi_arr[valid_band] - lo_arr[valid_band])) > 1e-12:
                    axis.fill_between(x_vals[valid_band], lo_arr[valid_band], hi_arr[valid_band], color=color, alpha=0.14, linewidth=0, zorder=1)
                axis.plot(
                    x_vals,
                    y_vals,
                    color=color,
                    linestyle=linestyle,
                    linewidth=1.7,
                    marker=marker,
                    markersize=5.2,
                    markeredgecolor="#0F172A",
                    markeredgewidth=0.5,
                    label=f"{s_label} · {sweep.plugin_name}",
                    zorder=3,
                )
        x_min, x_max = (min(all_x), max(all_x)) if all_x else (0.0, 1.0)
        for s_idx, (suffix, s_label) in enumerate(zip(suffixes, labels, strict=True)):
            color = PDF_COMPARISON_COLORS[s_idx]
            marker = PDF_COMPARISON_MARKERS[s_idx]
            y_col = f"{metric}{MEAN_SUFFIX}{suffix}"
            lo_col = f"{metric}{CI_LOW_SUFFIX}{suffix}"
            hi_col = f"{metric}{CI_HIGH_SUFFIX}{suffix}"
            n_col = f"{SUMMARY_COUNT_COLUMN}{suffix}"
            ref_rows = overview[~overview["plugin"].isin(sweeps)].dropna(subset=[y_col])
            for _, row in ref_rows.iterrows():
                mean_val = float(row[y_col])
                has_ci = pd.notna(row[n_col]) and float(row[n_col]) >= 2
                lo_v = float(row[lo_col]) if (has_ci and pd.notna(row[lo_col])) else math.nan
                hi_v = float(row[hi_col]) if (has_ci and pd.notna(row[hi_col])) else math.nan
                _draw_pdf_reference_line(
                    axis,
                    x_min,
                    x_max,
                    mean_val,
                    lo_v,
                    hi_v,
                    color,
                    marker,
                    f"{s_label} · {row[PLUGIN_LABEL_COLUMN]}",
                )
        x_title = f"{next(iter(sweeps.values())).plugin_name}: {shared_param}" if len(sweeps) == 1 else shared_param
    else:
        categories = list(dict.fromkeys(overview[PLUGIN_LABEL_COLUMN]))
        positions = np.arange(len(categories), dtype=float)
        dense = len(categories) > BAR_LABEL_MAX_ITEMS
        offset_val = 0.0 if dense else PDF_COMPARISON_DODGE
        for idx, row in overview.reset_index(drop=True).iterrows():
            v1 = row[f"{metric}{MEAN_SUFFIX}{FIRST_SUFFIX}"]
            v2 = row[f"{metric}{MEAN_SUFFIX}{SECOND_SUFFIX}"]
            if pd.notna(v1) and pd.notna(v2):
                axis.plot(
                    [idx - offset_val, idx + offset_val],
                    [float(v1), float(v2)],
                    color="#64748B",
                    linestyle=":",
                    linewidth=1.3,
                    zorder=2,
                )
        for s_idx, (suffix, s_label) in enumerate(zip(suffixes, labels, strict=True)):
            color = PDF_COMPARISON_COLORS[s_idx]
            marker = PDF_COMPARISON_MARKERS[s_idx]
            shift = -offset_val if s_idx == 0 else offset_val
            y_col = f"{metric}{MEAN_SUFFIX}{suffix}"
            lo_col = f"{metric}{CI_LOW_SUFFIX}{suffix}"
            hi_col = f"{metric}{CI_HIGH_SUFFIX}{suffix}"
            n_col = f"{SUMMARY_COUNT_COLUMN}{suffix}"
            valid_mask = overview[y_col].notna().to_numpy()
            xs = positions[valid_mask] + shift
            ys = pd.to_numeric(overview.loc[valid_mask, y_col], errors="coerce").to_numpy(dtype=float)
            counts = pd.to_numeric(overview.loc[valid_mask, n_col], errors="coerce").fillna(0).to_numpy(dtype=float)
            lo_arr = pd.to_numeric(overview.loc[valid_mask, lo_col], errors="coerce").to_numpy(dtype=float)
            hi_arr = pd.to_numeric(overview.loc[valid_mask, hi_col], errors="coerce").to_numpy(dtype=float)
            valid_err = (counts >= 2) & np.isfinite(lo_arr) & np.isfinite(hi_arr) & ((hi_arr - lo_arr) > 1e-12)
            if not dense and valid_err.any():
                yerr = np.vstack([np.maximum(ys[valid_err] - lo_arr[valid_err], 0.0), np.maximum(hi_arr[valid_err] - ys[valid_err], 0.0)])
                axis.errorbar(xs[valid_err], ys[valid_err], yerr=yerr, fmt="none", ecolor=color, alpha=0.75, elinewidth=1.1, capsize=2.5, zorder=2.5)
            axis.scatter(xs, ys, color=color, marker=marker, s=54 if not dense else 28, edgecolors="#0F172A", linewidths=0.6, label=s_label, zorder=3.5)
            if not dense:
                decimals = METRIC_DECIMALS[metric]
                for x_v, y_v, hi_v, has_e in zip(xs, ys, hi_arr, valid_err):
                    anchor = max(float(y_v), float(hi_v)) if has_e else float(y_v)
                    axis.annotate(format_number(y_v, decimals), (x_v, anchor), textcoords="offset points", xytext=(0, 5), ha="center", va="bottom", fontsize=6.0)
        if not dense:
            low_y, high_y = axis.get_ylim()
            if math.isfinite(high_y) and high_y > low_y:
                axis.set_ylim(low_y, high_y + (high_y - low_y) * 0.14)
        step = max(1, math.ceil(len(categories) / BAR_LABEL_MAX_ITEMS))
        axis.set_xticks(positions[::step], categories[::step], rotation=30, ha="right")
        axis.set_xlim(-0.5, max(0.5, len(categories) - 0.5))
        x_title = SERIES_AXIS_TITLE

    _finish_axis(axis, metric, x_title, thresholds=thresholds)
    _apply_zero_floor(axis, metric)


def _fpr_pages(fpr_results: pd.DataFrame, results: pd.DataFrame, workspace: Path) -> list[Figure]:
    """Sekcja planu FPR: wykresy, tabela FPR z referencją dwumianową i ``TPR@FPR``."""
    if fpr_results.empty:
        return []
    tables = fpr_tables(fpr_results, results, workspace)
    pages = [
        _fpr_chart_page(tables, workspace),
        *_text_table_pages(
            TITLE_FPR_TABLE,
            with_plugin_names(format_fpr_summary(tables.summary), workspace),
            FPR_COLUMN_WIDTHS,
            FPR_TEXT_LEFT_COLUMNS,
            FPR_LEGEND,
        ),
    ]
    if not tables.tpr.empty:
        pages.extend(
            _text_table_pages(
                TITLE_TPR_AT_FPR,
                with_plugin_names(format_tpr_summary(tables.tpr), workspace),
                TPR_COLUMN_WIDTHS,
                FPR_TEXT_LEFT_COLUMNS,
                TPR_LEGEND,
            )
        )
    return pages


def _fpr_chart_page(tables: FprTables, workspace: Path) -> Figure:
    figure = _chart_figure(A4_LANDSCAPE)
    counts = tables.summary[SUMMARY_COUNT_COLUMN].astype(int)
    chips = [
        "Metryki: BER, FPR",
        f"Algorytmy: {_plugin_list(tables.summary['plugin'], workspace)}",
        f"n = {counts.min()}" if counts.min() == counts.max() else f"n = {counts.min()}–{counts.max()}",
        f"τ = {metrics.BER_MAX_ATTACKED}",
        f"α = {metrics.FPR_TARGET:.1%}",
    ]
    figure.suptitle(f"{TITLE_FPR}\n{' · '.join(chips)}", fontsize=12, x=0.02, ha="left")
    distribution_axis, curve_axis = figure.subplots(1, 2)
    styles = _series_styles(tables.summary, workspace)
    _draw_fpr_distribution(distribution_axis, tables, styles)
    _draw_fpr_curve(curve_axis, tables, styles)
    return figure


def _draw_fpr_distribution(axis: Axes, tables: FprTables, styles: Mapping[str, Mapping[str, Any]]) -> None:
    """Rozkład BER bez osadzenia: pudełko i punkty obrazów na wariant wtyczki, linie progu τ i odczytu losowego."""
    labels = list(styles)
    values = [tables.rows.loc[tables.rows[PLUGIN_LABEL_COLUMN] == label, "ber"].to_numpy(dtype=float) for label in labels]
    axis.boxplot(values, positions=range(len(labels)), widths=0.5, showfliers=False, medianprops={"color": "black"})
    for position, (label, points) in enumerate(zip(labels, values)):
        offsets = np.linspace(-FPR_JITTER_WIDTH / 2, FPR_JITTER_WIDTH / 2, len(points)) if len(points) > 1 else np.zeros(1)
        axis.scatter(position + offsets, points, s=16, color=styles[label]["color"], marker=styles[label]["marker"], zorder=3)
    axis.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    axis.set_xlim(-0.5, max(0.5, len(labels) - 0.5))
    _finish_axis(axis, "ber", SERIES_AXIS_TITLE, thresholds=ATTACKED_BER_THRESHOLDS)
    axis.set_ylabel("BER (obrazy nieznakowane)")
    highest = max(float(tables.rows["ber"].max()), metrics.RANDOM_GUESS_BER)
    axis.set_ylim(0.0, highest + FPR_AXIS_MARGIN)


def _draw_fpr_curve(axis: Axes, tables: FprTables, styles: Mapping[str, Mapping[str, Any]]) -> None:
    """Empiryczna krzywa ``FPR(τ)`` wariantów i referencja dwumianowa dla każdej pojemności ``K``."""
    for label, style in styles.items():
        series = tables.curve[tables.curve[PLUGIN_LABEL_COLUMN] == label]
        axis.plot(
            series[FPR_TAU_COLUMN],
            series[metrics.FPR_COLUMN],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            markersize=3.5,
            linewidth=1.5,
            label=label,
        )
    for capacity in sorted(tables.summary["capacity_bits"].astype(int).unique()):
        reference = [metrics.binomial_fpr(int(capacity), tau) for tau in metrics.FPR_THRESHOLDS]
        axis.plot(metrics.FPR_THRESHOLDS, reference, **RANDOM_GUESS_LINE_STYLE, label=f"referencja dwumianowa (K = {capacity})")
    axis.axvline(metrics.BER_MAX_ATTACKED, **THRESHOLD_LINE_STYLE)
    axis.set_xlabel("Próg τ (BER)")
    axis.set_ylabel("FPR")
    axis.set_ylim(-0.02, 1.02)
    axis.legend(fontsize=7)


def _signature_pages(signature_results: pd.DataFrame, workspace: Path, heatmap_colorscale: str) -> list[Figure]:
    """Sekcja profilu analizy podpisu: strona na scenariusz ``detect_signature_scenarios`` i tabela ``signature_summary``."""
    if signature_results.empty:
        return []
    pages: list[Figure] = []
    for scenario in detect_signature_scenarios(signature_results, workspace):
        table = signature_scenario_table(signature_results, scenario, workspace)
        if scenario.kind == SCENARIO_SIGNATURE_MATRIX:
            pages.extend(_signature_matrix_pages(table, scenario, workspace, heatmap_colorscale))
            continue
        figure = _chart_figure(A4_LANDSCAPE, _signature_note(scenario))
        figure.suptitle(f"{scenario.title}\n{_signature_chips(table, workspace)}", fontsize=10.5, x=0.02, ha="left")
        drawers: Mapping[str, Callable[[Figure, pd.DataFrame, Scenario, Path], None]] = {
            SCENARIO_SIGNATURE_GAIN: _draw_signature_gain,
            SCENARIO_SIGNATURE_HAMMING: _draw_signature_hamming,
            SCENARIO_SIGNATURE_PARAM: _draw_signature_param,
            SCENARIO_SIGNATURE_FALSE: _draw_signature_false,
        }
        drawers[scenario.kind](figure, table, scenario, workspace)
        pages.append(figure)
    summary = with_plugin_names(format_signature_summary(signature_summary(signature_results, workspace)), workspace)
    pages.extend(_text_table_pages(TITLE_SIGNATURE_SUMMARY, summary, SIGNATURE_COLUMN_WIDTHS, FPR_TEXT_LEFT_COLUMNS, SIGNATURE_LEGEND))
    return pages


def _signature_note(scenario: Scenario) -> str:
    notes = {
        SCENARIO_SIGNATURE_MATRIX: "Komórka: udział k/n obrazów; skala barw 0–1 (wyżej – lepiej).",
        SCENARIO_SIGNATURE_GAIN: (
            "Punkty: średnie grup z 95% CI po obrazach; krzywa: teoria Darbon i in. (2001) dla kanału z błędami "
            "niezależnymi. Odchylenie od krzywej (ataki geometryczne, cropping) wynika z błędów skorelowanych przestrzennie."
        ),
        SCENARIO_SIGNATURE_HAMMING: "Histogram udziału obrazów; obrazy nieznakowane powinny układać się wokół L/2 zgodnie z Bin(L, 1/2).",
        SCENARIO_SIGNATURE_PARAM: "Dokładne łamane punkt-do-punktu w kolejności parametru; wąsy: 95% CI Wilsona udziału.",
        SCENARIO_SIGNATURE_FALSE: "Wąsy: 95% CI Wilsona udziału fałszywych potwierdzeń; linia: teoretyczne P_fa(τ_L) odczytu losowego.",
    }
    return notes.get(scenario.kind, "")


def _signature_chips(table: pd.DataFrame, workspace: Path) -> str:
    if table.empty:
        return "Brak wierszy"
    chips = [f"Algorytmy: {_plugin_list(table['plugin'], workspace)}"]
    lengths = sorted(table["signature_bits"].astype(int).unique())
    chips.append(f"L = {', '.join(map(str, lengths))}")
    if "copies" in table.columns:
        chips.append(f"r = {format_count_range(table['copies'])}")
    chips.append(f"τ_L = {', '.join(str(int(value)) for value in sorted(table['tau_bits'].astype(int).unique()))}")
    if SUMMARY_COUNT_COLUMN in table.columns:
        chips.append(f"n = {format_count_range(table[SUMMARY_COUNT_COLUMN])}")
    else:
        chips.append(f"obrazy: {table[IMAGE_COLUMN].nunique()}")
    return " · ".join(chips)


def _signature_matrix_pages(
    table: pd.DataFrame, scenario: Scenario, workspace: Path, heatmap_colorscale: str
) -> list[Figure]:
    rows = list(dict.fromkeys(table[PLUGIN_LABEL_COLUMN]))
    chunks = [rows[start : start + BER_MATRIX_PDF_MAX_ROWS] for start in range(0, len(rows), BER_MATRIX_PDF_MAX_ROWS)] or [[]]
    pages: list[Figure] = []
    for index, chunk in enumerate(chunks):
        part = table[table[PLUGIN_LABEL_COLUMN].isin(chunk)] if chunk else table
        figure = _chart_figure(A4_LANDSCAPE, f"{_signature_note(scenario)} Skala barw: {heatmap_colorscale}.")
        suffix = f" – część {index + 1}/{len(chunks)}" if len(chunks) > 1 else ""
        figure.suptitle(f"{scenario.title}{suffix}\n{_signature_chips(part, workspace)}", fontsize=10.5, x=0.02, ha="left")
        _draw_signature_matrix(figure, part, heatmap_colorscale)
        pages.append(figure)
    return pages


def _draw_signature_matrix(figure: Figure, table: pd.DataFrame, heatmap_colorscale: str) -> None:
    """Dwie mapy ciepła algorytm × atak: udział podpisów potwierdzonych i odczytów dokładnych z adnotacją ``k/n``."""
    rows = list(dict.fromkeys(table[PLUGIN_LABEL_COLUMN]))
    columns = list(dict.fromkeys(table.sort_values(["attack"], key=attack_rank, kind="stable")[ATTACK_LABEL_COLUMN]))
    cmap = matplotlib.colormaps[heatmap_colorscale].with_extremes(bad=MISSING_CELL_COLOR)
    axes = figure.subplots(1, len(SIGNATURE_FLAGS), sharey=True, squeeze=False)[0]
    image = None
    for axis, flag in zip(axes, SIGNATURE_FLAGS, strict=True):
        share = _signature_pivot(table, f"{flag}{SIGNATURE_SHARE_SUFFIX}", rows, columns)
        successes = _signature_pivot(table, f"{flag}{SIGNATURE_COUNT_SUFFIX}", rows, columns)
        counts = _signature_pivot(table, SUMMARY_COUNT_COLUMN, rows, columns)
        image = axis.imshow(share, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        for row_index, column_index in np.ndindex(share.shape):
            value = float(share[row_index, column_index])
            if not math.isfinite(value):
                continue
            axis.text(
                column_index,
                row_index,
                f"{int(successes[row_index, column_index])}/{int(counts[row_index, column_index])}",
                ha="center",
                va="center",
                fontsize=6.2,
                color=heatmap_cell_text_color(value, 0.0, 1.0, heatmap_colorscale),
            )
        axis.set_xticks(range(len(columns)), columns, rotation=30, ha="right", fontsize=7)
        axis.set_title(SIGNATURE_SHARE_TITLES[flag], fontsize=9)
        axis.set_xlabel("Wariant ataku")
    axes[0].set_yticks(range(len(rows)), rows)
    axes[0].set_ylabel(SERIES_AXIS_TITLE)
    if image is not None:
        figure.colorbar(image, ax=list(axes), label="Udział obrazów")


def _signature_pivot(table: pd.DataFrame, column: str, rows: Sequence[str], columns: Sequence[str]) -> np.ndarray:
    pivot = table.pivot_table(index=PLUGIN_LABEL_COLUMN, columns=ATTACK_LABEL_COLUMN, values=column, aggfunc="first")
    return pivot.reindex(index=list(rows), columns=list(columns)).to_numpy(dtype=float)


def _draw_signature_gain(figure: Figure, table: pd.DataFrame, _scenario: Scenario, workspace: Path) -> None:
    """BER podpisu po głosowaniu względem BER kanału: punkty grup z 95% CI, ``P_rep(p, r)``, ``y = x``, ``τ_L / L`` i odczyt losowy."""
    axis = figure.subplots()
    for index, copies in enumerate(sorted(table["copies"].astype(int).unique())):
        curve = repetition_curve(int(copies))
        axis.plot(
            curve[SIGNATURE_CHANNEL_COLUMN],
            curve[SIGNATURE_THEORY_COLUMN],
            color=DARK_TEXT_HEX,
            linewidth=1.3,
            linestyle=PDF_LINE_STYLES[index % len(PDF_LINE_STYLES)],
            label=f"teoria P_rep(p, r = {copies})",
        )
    axis.plot((0.0, metrics.RANDOM_GUESS_BER), (0.0, metrics.RANDOM_GUESS_BER), color="gray", linewidth=1.0, linestyle="-.", label="bez głosowania (y = x)")
    length = int(table["signature_bits"].iloc[0])
    tau_bits = int(table["tau_bits"].iloc[0])
    _labelled_hline(axis, tau_bits / length, f"τ_L / L = {tau_bits}/{length} (próg weryfikacji)", THRESHOLD_LINE_STYLE)
    _labelled_hline(axis, metrics.RANDOM_GUESS_BER, RANDOM_GUESS_LABEL, RANDOM_GUESS_LINE_STYLE)
    styles = _series_styles(table, workspace)
    for label, style in styles.items():
        part = table[table[PLUGIN_LABEL_COLUMN] == label]
        axis.errorbar(
            part["raw_ber_mean"].astype(float),
            part["signature_ber_mean"].astype(float),
            xerr=_signature_ci_err(part, "raw_ber"),
            yerr=_signature_ci_err(part, "signature_ber"),
            fmt=style["marker"],
            color=style["color"],
            markersize=5,
            capsize=2,
            linestyle="none",
            label=label,
        )
    if len(table) <= SIGNATURE_GAIN_LABEL_MAX:
        for row in table[table["attack"] != NO_ATTACK].itertuples(index=False):
            label = str(getattr(row, ATTACK_LABEL_COLUMN))
            axis.annotate(
                label if len(label) <= SIGNATURE_GAIN_LABEL_CHARS else str(row.attack),
                (float(row.raw_ber_mean), float(row.signature_ber_mean)),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=5.5,
                color=POINT_LABEL_LEADER_COLOR,
            )
    axis.set_xlim(-0.01, metrics.RANDOM_GUESS_BER + 0.03)
    axis.set_ylim(-0.01, metrics.RANDOM_GUESS_BER + 0.05)
    axis.set_xlabel("BER kanału przed głosowaniem")
    axis.set_ylabel("BER podpisu po głosowaniu (HD / L)")
    axis.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.92))


def _signature_ci_err(table: pd.DataFrame, metric: str) -> np.ndarray:
    mean = table[f"{metric}{MEAN_SUFFIX}"].astype(float)
    lower = (mean - table[f"{metric}{CI_LOW_SUFFIX}"].astype(float)).fillna(0.0).clip(lower=0.0)
    upper = (table[f"{metric}{CI_HIGH_SUFFIX}"].astype(float) - mean).fillna(0.0).clip(lower=0.0)
    return np.vstack([lower.to_numpy(dtype=float), upper.to_numpy(dtype=float)])


def _draw_signature_hamming(figure: Figure, table: pd.DataFrame, _scenario: Scenario, _workspace: Path) -> None:
    """Histogram ``HD`` obrazów podpisanych (bez ataku i po ataku) i nieznakowanych z ``Bin(L, 1/2)`` i progiem ``τ_L``."""
    axis = figure.subplots()
    length = int(table["signature_bits"].max())
    tau_bits = int(table["tau_bits"].iloc[0])
    bins = np.arange(-0.5, length + 1.5, 1.0)
    for index, group in enumerate(SIGNATURE_HAMMING_GROUPS):
        values = table.loc[table[SIGNATURE_HAMMING_GROUP_COLUMN] == group, "hamming"].astype(int)
        if values.empty:
            continue
        axis.hist(
            values,
            bins=bins,
            weights=np.full(len(values), 1.0 / len(values)),
            histtype="stepfilled",
            alpha=0.45,
            color=PDF_PLUGIN_PALETTE[index],
            edgecolor=PDF_PLUGIN_PALETTE[index],
            label=f"{group} (n = {len(values)})",
        )
    reference = hamming_reference(length)
    axis.plot(reference["hamming"], reference[SIGNATURE_PROBABILITY_COLUMN], **RANDOM_GUESS_LINE_STYLE, label=f"Bin(L = {length}, 1/2) – odczyt losowy")
    axis.axvline(tau_bits, **THRESHOLD_LINE_STYLE)
    axis.annotate(
        f"τ_L = {tau_bits}",
        xy=(tau_bits, 1.0),
        xycoords=axis.get_xaxis_transform(),
        xytext=(3, -3),
        textcoords="offset points",
        fontsize=THRESHOLD_LABEL_SIZE + 1,
        color=THRESHOLD_LINE_STYLE["color"],
        va="top",
    )
    axis.set_xlim(-1.0, length + 1.0)
    axis.set_xlabel(f"Odległość Hamminga HD podpisu odczytanego od wzorcowego [bity, L = {length}]")
    axis.set_ylabel("Udział obrazów")
    axis.legend(fontsize=7, loc="upper right")


def _draw_signature_param(figure: Figure, table: pd.DataFrame, scenario: Scenario, workspace: Path) -> None:
    """Udział podpisów potwierdzonych i odczytów dokładnych w funkcji parametru ataku (łamane z 95% CI Wilsona)."""
    axes = figure.subplots(1, len(SIGNATURE_FLAGS), sharey=True, squeeze=False)[0]
    styles = _series_styles(table, workspace)
    for axis, flag in zip(axes, SIGNATURE_FLAGS, strict=True):
        share = f"{flag}{SIGNATURE_SHARE_SUFFIX}"
        for label, style in styles.items():
            part = table[table[PLUGIN_LABEL_COLUMN] == label]
            values = part[share].astype(float)
            axis.errorbar(
                pd.to_numeric(part[VALUE_COLUMN]),
                values,
                yerr=np.vstack(
                    [
                        (values - part[f"{share}{CI_LOW_SUFFIX}"].astype(float)).clip(lower=0.0),
                        (part[f"{share}{CI_HIGH_SUFFIX}"].astype(float) - values).clip(lower=0.0),
                    ]
                ),
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                markersize=4,
                capsize=2,
                linewidth=1.4,
                label=label,
            )
        axis.set_title(SIGNATURE_SHARE_TITLES[flag], fontsize=9)
        axis.set_xlabel(f"{scenario.attack}.{scenario.param}")
        axis.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("Udział obrazów")
    axes[-1].legend(fontsize=7, loc="lower left")


def _draw_signature_false(figure: Figure, table: pd.DataFrame, _scenario: Scenario, workspace: Path) -> None:
    """Fałszywe potwierdzenia podpisu na obrazach nieznakowanych z 95% CI Wilsona względem ``P_fa(τ_L)``."""
    axis = figure.subplots()
    styles = _series_styles(table, workspace)
    share = f"verified{SIGNATURE_SHARE_SUFFIX}"
    labels = list(styles)
    for position, label in enumerate(labels):
        row = table[table[PLUGIN_LABEL_COLUMN] == label].iloc[0]
        value = float(row[share])
        axis.errorbar(
            [position],
            [value],
            yerr=[[max(0.0, value - float(row[f"{share}{CI_LOW_SUFFIX}"]))], [max(0.0, float(row[f"{share}{CI_HIGH_SUFFIX}"]) - value)]],
            fmt=styles[label]["marker"],
            color=styles[label]["color"],
            markersize=6,
            capsize=3,
        )
        axis.annotate(
            f"{int(row[f'verified{SIGNATURE_COUNT_SUFFIX}'])}/{int(row[SUMMARY_COUNT_COLUMN])}",
            (position, value),
            xytext=(6, 2),
            textcoords="offset points",
            fontsize=7,
        )
    for probability in sorted(table[P_FA_COLUMN].astype(float).unique()):
        _labelled_hline(axis, probability, f"P_fa(τ_L) = {probability:.1e} (α = {metrics.FPR_TARGET:.1%})", THRESHOLD_LINE_STYLE)
    axis.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    axis.set_xlim(-0.5, max(0.5, len(labels) - 0.5))
    highest = float(table[f"{share}{CI_HIGH_SUFFIX}"].astype(float).max())
    axis.set_ylim(0.0, max(highest, float(table[P_FA_COLUMN].max())) * 1.15 + 1e-6)
    axis.set_xlabel(SERIES_AXIS_TITLE)
    axis.set_ylabel("Udział fałszywych potwierdzeń (HD ≤ τ_L)")


def _signature_stage_readouts(session: Path, manifest: Mapping[str, Any], image_name: str) -> dict[str, SignatureReadout | None]:
    """Panel podpisu każdej gałęzi obrazu ``image_name`` (wariant ``none``) według rdzenia pliku ``1_embedded/``."""
    signature_results = storage_mgr.read_signature_results(session)
    marked = signature_results[
        signature_results["marked"].map(storage_mgr.as_bool)
        & (signature_results["image"] == image_name)
        & (signature_results["attack"] == NO_ATTACK)
    ]
    capacities = {
        storage_mgr.embedded_stem(row["image"], row["plugin"], json.loads(row["params"])): row["capacity_bits"]
        for row in marked.to_dict("records")
    }
    readouts: dict[str, SignatureReadout | None] = {}
    directory = session / storage_mgr.EXTRACTED_STAGE
    for path in sorted((session / storage_mgr.EMBEDDED_STAGE).glob(f"*{storage_mgr.IMAGE_SUFFIX}")):
        extracted = directory / f"{storage_mgr.attacked_stem(path.stem, ())}{storage_mgr.IMAGE_SUFFIX}"
        readouts[path.stem] = signature_readout(extracted, manifest, capacities.get(path.stem))
    return readouts


def _draw_signature_panel(axis: Axes, readout: SignatureReadout | None) -> None:
    """Panel tekstowy podpisu zamiast znaku odzyskanego: skróty (różne cyfry oznaczone ``^``), ``HD/L``, werdykty."""
    if readout is None:
        axis.text(0.5, 0.5, "brak 3_extracted/", ha="center", va="center", transform=axis.transAxes)
        return
    lines = ["oczekiwany:", *_digest_lines(readout.expected_digest), "odczytany:"]
    lines.extend(_digest_lines(readout.decoded_digest, readout.differing_digits))
    lines.extend(
        [
            f"HD/L = {readout.hamming}/{readout.signature_bits}  (τ_L = {readout.tau_bits})",
            f"podpis potwierdzony: {_yes_no_text(readout.verified)}",
            f"odczyt dokładny: {_yes_no_text(readout.exact)}",
            f"BER kanału: {format_metric('ber', readout.raw_ber)} · remisy: {readout.ties}",
        ]
    )
    axis.text(
        0.04,
        0.96,
        "\n".join(lines),
        ha="left",
        va="top",
        fontsize=6.6,
        family=SIGNATURE_MONOSPACE_FONT,
        transform=axis.transAxes,
    )


def _digest_lines(digest: str, differing: Sequence[bool] = ()) -> list[str]:
    lines: list[str] = []
    for start in range(0, len(digest), SIGNATURE_DIGEST_LINE_DIGITS):
        lines.append(f"  {digest[start : start + SIGNATURE_DIGEST_LINE_DIGITS]}")
        marks = differing[start : start + SIGNATURE_DIGEST_LINE_DIGITS]
        if any(marks):
            lines.append("  " + "".join(SIGNATURE_DIFF_MARK if mark else " " for mark in marks).rstrip())
    return lines


def _yes_no_text(value: bool) -> str:
    return "tak" if value else "nie"


def _finish_axis(
    axis: Axes,
    metric: str,
    x_title: str,
    thresholds: Sequence[Threshold] | None = None,
    *,
    log_y: bool = False,
) -> None:
    """Progi ``passed`` z opisami (domyślnie ``METRIC_THRESHOLDS``), linia odczytu losowego dla BER i tytuły osi."""
    active_thresholds = METRIC_THRESHOLDS.get(metric, ()) if thresholds is None else thresholds
    if not log_y:
        ref_values = [threshold.value for threshold in active_thresholds]
        if metric == RANDOM_GUESS_METRIC:
            ref_values.append(metrics.RANDOM_GUESS_BER)
        if ref_values:
            low_y, high_y = axis.get_ylim()
            new_low = min(low_y, *ref_values)
            span = max(max(high_y, *ref_values) - new_low, 0.05)
            label_top = max(ref_values) + span * REFERENCE_LABEL_HEADROOM
            if new_low < low_y or label_top > high_y:
                axis.set_ylim(new_low - span * 0.06 if new_low < low_y else low_y, max(high_y, label_top))
    for threshold in active_thresholds:
        _labelled_hline(axis, threshold.value, threshold.label, THRESHOLD_LINE_STYLE)
    if metric == RANDOM_GUESS_METRIC:
        _labelled_hline(axis, metrics.RANDOM_GUESS_BER, RANDOM_GUESS_LABEL, RANDOM_GUESS_LINE_STYLE)
    y_title = METRIC_AXIS_TITLES[metric]
    axis.set_ylabel(f"{y_title} (skala log10)" if log_y else y_title)
    axis.set_xlabel(x_title)


def _labelled_hline(axis: Axes, value: float, label: str, style: Mapping[str, Any]) -> None:
    """Pozioma linia z opisem przy lewej krawędzi osi (jak adnotacja ``top left`` linii w Analysis)."""
    axis.axhline(value, **style)
    ann = axis.annotate(
        label,
        xy=(0.0, value),
        xycoords=axis.get_yaxis_transform(),
        xytext=(2, 1),
        textcoords="offset points",
        fontsize=THRESHOLD_LABEL_SIZE,
        color=style["color"],
        va="bottom",
        annotation_clip=True,
    )
    ann.set_in_layout(False)


def _labelled_vline(axis: Axes, threshold: Threshold) -> None:
    """Pionowa linia progu z opisem przy górnej krawędzi osi (próg PSNR wykresu kompromisu)."""
    axis.axvline(threshold.value, **THRESHOLD_LINE_STYLE)
    ann = axis.annotate(
        threshold.label,
        xy=(threshold.value, 1.0),
        xycoords=axis.get_xaxis_transform(),
        xytext=(2, -2),
        textcoords="offset points",
        fontsize=THRESHOLD_LABEL_SIZE,
        color=THRESHOLD_LINE_STYLE["color"],
        va="top",
        annotation_clip=True,
    )
    ann.set_in_layout(False)


def _add_footers(pages: Sequence[Figure], session_name: str) -> None:
    for number, page in enumerate(pages, start=1):
        page.text(0.98, 0.01, f"WATERapp · sesja {session_name} · strona {number}/{len(pages)}", ha="right", fontsize=7, color="gray")
