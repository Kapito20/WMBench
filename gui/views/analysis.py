"""Zakładka Analiza: podgląd wyników sesji – konfiguracja, kafelki scenariuszy i raport zbiorczy z ``results.csv``.

Odpowiedniki CLI: ``report``, ``report --pdf`` i ``report --compare``,
funkcje ``report_mgr.detect_scenarios()``, ``report_mgr.scenario_table()``, ``report_mgr.fpr_tables()``,
``report_mgr.compare_sessions()``, ``report_mgr.export_pdf()`` i ``metrics.summarize_results()``. Źródłem
wyników jest slot ``current``, ``previous`` albo sesja zapisana; widok nie wywołuje silnika – badania
planuje i uruchamia zakładka Lab. „Źródło wyników” pokazuje konfigurację sesji z ``manifest.json`` i opcjonalne zestawienie z drugą
sesją (``report_mgr.compare_sessions``). „Konfiguracja wykresów” wybiera widok (porównanie
algorytmów, wpływ parametru albo – w sesji podpisu – weryfikację podpisu z ``signature_results.csv``,
``report_mgr.detect_signature_scenarios``), metrykę odporności, miarę niepewności (``95% CI``, ``IQR [Q1–Q3]``,
``min–max``), warianty algorytmów i ataki (``report_mgr.select_results``). Wykresy prezentują wyłącznie
wartości ``report_mgr`` (bez LOESS na osiach kategorycznych i z dokładnymi łamanymi na przekrojach);
GUI nie liczy statystyk.
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
import math
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import plotly.colors
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from core import metrics, report_mgr, storage_mgr
from gui import views as ui

SOURCE_KEY: str = "analysis-source"
METRIC_KEY: str = "analysis-metric"
UNCERTAINTY_KEY: str = "analysis-uncertainty"

SESSION_QUERY: str = "session"
LAB_PAGE: str = "views/lab.py"
LAB_PLAN_QUERY: Mapping[str, str] = {"plan": "1"}

COMPARE_TOGGLE_KEY: str = "analysis-compare"
COMPARE_SESSION_KEY: str = "analysis-compare-session"
SESSION_COLUMN: str = "session"
COMPARISON_ROBUSTNESS_TITLE: str = "Średni BER po atakach klasycznych (równe ważenie kategorii)"

ROBUSTNESS_METRICS: Mapping[str, str] = report_mgr.ROBUSTNESS_METRIC_NAMES
QUALITY_METRICS: tuple[str, ...] = ("psnr", "ssim")
TIMING_METRICS: tuple[str, ...] = ("embed_time_s", "extract_time_s")
ATTACK_QUALITY_METRIC: str = "attack_psnr"
BER_METRIC: str = "ber"
SERIES_COLUMN: str = "series"
PLUGIN_NAME_COLUMN: str = "plugin_name"
ATTACK_COLUMN: str = "attack_display"
WHISKER_MINUS_SUFFIX: str = "_whisker_minus"
WHISKER_PLUS_SUFFIX: str = "_whisker_plus"
CI_MINUS_SUFFIX: str = "_ci_minus"
CI_PLUS_SUFFIX: str = "_ci_plus"
SERIES_AXIS_TITLE: str = report_mgr.SERIES_AXIS_TITLE
ATTACK_AXIS_TITLE: str = "Wariant ataku"
ATTACK_LEGEND_TITLE: str = "Atak (znacznik)"
ATTACK_MARKER_LEGEND: str = "legend2"
PASSED_SHARE_TITLE: str = f"Udział {ui.PASSED_COLUMN} = {ui.YES}"
PASSED_SHARE_DECIMALS: int = 2
COUNT_HELP: str = (
    "Liczba obrazów na punkt wykresu – grupowanie jak w raporcie zbiorczym."
)
POOLED_COUNT_HELP: str = (
    "Liczba obrazów na punkt wykresu: BER obrazu to średnia po kategoriach ataków (nazwach) średnich BER w obrębie "
    "kategorii, więc każda kategoria waży tyle samo niezależnie od liczby wariantów. Podrodziny ataków są raportowane osobno."
)
ATTACK_COUNT_HELP: str = (
    "Liczba kategorii ataków (nazw; kaskada to jedna nazwa) uśrednionych z równą wagą w obrębie podrodziny."
)
SUBFAMILY_ENCODINGS: Mapping[str, tuple[str, str]] = {
    report_mgr.SUBFAMILY_CLASSICAL_ALL: ("circle", "solid"),
    report_mgr.SUBFAMILY_SIGNAL: ("diamond", "dash"),
    report_mgr.SUBFAMILY_GEOMETRIC: ("triangle-up", "dot"),
    report_mgr.SUBFAMILY_CASCADES: ("cross", "dashdot"),
    report_mgr.SUBFAMILY_DL: ("square", "dash"),
}
SUBFAMILY_LEGEND_TITLE: str = f"{report_mgr.SERIES_AXIS_TITLE} · podrodzina"
SCENARIO_CACHE_ENTRIES: int = 16

CHART_VIEW_KEY: str = "analysis-chart-view"
CHART_SERIES_KEY: str = "analysis-chart-series"
CHART_ATTACKS_KEY: str = "analysis-chart-attacks"
CHART_IMAGE_KEY: str = "analysis-chart-image"
ROBUSTNESS_SECTION_KEY: str = "analysis-robustness"
ROBUSTNESS_ATTACK_KEY: str = "analysis-robustness-attack"
ROBUSTNESS_ALL_TITLE: str = f"{report_mgr.TITLE_ROBUSTNESS_PREFIX} ataki"
VIEW_COMPARE: str = "Porównanie algorytmów"
VIEW_PARAMETER: str = "Wpływ parametru"
VIEW_SIGNATURE: str = "Weryfikacja podpisu"
CHART_VIEWS: tuple[str, ...] = (VIEW_COMPARE, VIEW_PARAMETER)
SIGNATURE_CHART_VIEWS: tuple[str, ...] = (*CHART_VIEWS, VIEW_SIGNATURE)
VIEW_DESCRIPTIONS: Mapping[str, str] = {
    VIEW_SIGNATURE: (
        "Podpis tekstowy SHA3 po głosowaniu większościowym kopii: macierz podpisów potwierdzonych i odczytów dokładnych, "
        "zysk z głosowania względem teorii, rozkład odległości Hamminga, weryfikacja w funkcji parametru ataku "
        "i fałszywa weryfikacja na obrazach nieznakowanych."
    ),
    VIEW_COMPARE: (
        "Algorytmy obok siebie: niewidoczność, odporność znakowania na wybrany atak (BER i NCC), odporność a degradacja obrazu po ataku, "
        "kompromis niewidoczność–odporność, macierz średniego BER, znaki odzyskane i koszt obliczeniowy."
    ),
    VIEW_PARAMETER: (
        "Przebiegi parametru ataku (wspólny wykres wieloalgorytmiczny i szczegóły) oraz parametru algorytmu "
        "(z liniami referencyjnymi), degradacja obrazu po ataku (WAVES) i kompromis z frontierą Pareto."
    ),
}
VIEW_HELP: str = (
    "Porównanie algorytmów – kafelki porównujące algorytmy; Wpływ parametru – przebiegi parametru ataku i algorytmu; "
    "Weryfikacja podpisu (wyłącznie sesja z ładunkiem podpisu tekstowego) – kafelki weryfikacji podpisu."
)
UNCERTAINTY_HELP: str = (
    "Miara niepewności dla wąsów i pasm na wykresach: 95% przedział ufności (t-Studenta), "
    "rozstęp międzykwartylowy IQR [Q1–Q3] albo pełny zakres min–max; dla n = 1 wąsy są ukryte."
)
VIEW_SCENARIOS: Mapping[str, tuple[str, ...]] = {
    VIEW_COMPARE: (
        report_mgr.SCENARIO_QUALITY,
        report_mgr.SCENARIO_ROBUSTNESS,
        report_mgr.SCENARIO_DEGRADATION,
        report_mgr.SCENARIO_TRADEOFF,
        report_mgr.SCENARIO_BER_MATRIX,
        report_mgr.SCENARIO_MARKS,
        report_mgr.SCENARIO_TIMING,
    ),
    VIEW_PARAMETER: (
        report_mgr.SCENARIO_DEGRADATION,
        report_mgr.SCENARIO_TRADEOFF,
        report_mgr.SCENARIO_ATTACK_PARAM,
        report_mgr.SCENARIO_PLUGIN_PARAM,
    ),
    VIEW_SIGNATURE: (),
}
SIGNATURE_KPI_LABEL: str = "Podpisy potwierdzone"
SIGNATURE_KPI_HELP: str = (
    "Odczyty obrazów podpisanych z HD ≤ τ_L (podpis potwierdzony) / wszystkie odczyty obrazów podpisanych."
)
SIGNATURE_TILE_PREFIX: str = "analysis-signature"
SIGNATURE_AXIS_SHARE: str = "Udział obrazów"
SIGNATURE_AXIS_RAW_BER: str = "BER kanału przed głosowaniem"
SIGNATURE_AXIS_SIGNATURE_BER: str = "BER podpisu po głosowaniu (HD / L)"
SIGNATURE_AXIS_FALSE: str = "Udział fałszywych potwierdzeń (HD ≤ τ_L)"
SIGNATURE_DIAGONAL_LABEL: str = "bez głosowania (y = x)"
SIGNATURE_THEORY_DASHES: tuple[str, ...] = ("solid", "dash", "dot", "dashdot")
SIGNATURE_HISTOGRAM_OPACITY: float = 0.55
SIGNATURE_SHARE_RANGE: tuple[float, float] = (-0.03, 1.05)
SIGNATURE_GAIN_RANGE: tuple[float, float] = (-0.01, metrics.RANDOM_GUESS_BER + 0.05)
SIGNATURE_NOTES: Mapping[str, str] = {
    report_mgr.SCENARIO_SIGNATURE_MATRIX: "Komórka: udział k/n obrazów; skala barw 0–1 z okna „Styl” (wyżej – lepiej).",
    report_mgr.SCENARIO_SIGNATURE_GAIN: (
        "Punkty: średnie grup z 95% CI po obrazach na obu osiach; krzywa: teoria P_rep(p, r) Darbona i in. (2001) dla "
        "kanału z błędami niezależnymi. Odchylenie od krzywej (ataki geometryczne, cropping) wynika z błędów skorelowanych."
    ),
    report_mgr.SCENARIO_SIGNATURE_HAMMING: (
        "Histogram udziału obrazów w grupie; obrazy nieznakowane powinny układać się wokół L/2 zgodnie z Bin(L, 1/2)."
    ),
    report_mgr.SCENARIO_SIGNATURE_PARAM: "Dokładne łamane punkt-do-punktu w kolejności parametru; wąsy: 95% CI Wilsona udziału.",
    report_mgr.SCENARIO_SIGNATURE_FALSE: (
        "Wąsy: 95% CI Wilsona udziału fałszywych potwierdzeń; linia przerywana: teoretyczne P_fa(τ_L) odczytu losowego."
    ),
}
SWEEP_SCENARIOS: frozenset[str] = frozenset({report_mgr.SCENARIO_ATTACK_PARAM, report_mgr.SCENARIO_PLUGIN_PARAM})
MARK_GRID_MAX_COLUMNS: int = 24
"""Limit liczby kolumn ``st.grid``; większa liczba wariantów ataku daje kolejne siatki."""
MARK_COLUMN_WIDTH: int = 148
MARK_COLUMN_GAP: int = 8
MARK_GRID_SIZE: int = 128
MARK_DIALOG_SIZE: int = 384
ZERO_WIDTH_SPACE: str = "​"

VARIANT_SYMBOLS: tuple[str, ...] = report_mgr.PLOTLY_SERIES_MARKERS
ATTACK_SYMBOLS: tuple[str, ...] = (
    "circle",
    "square",
    "diamond",
    "triangle-up",
    "triangle-down",
    "cross",
    "x",
    "star",
    "hexagon",
    "pentagon",
)
CHART_HEIGHT: int = 390
LEGEND_ROW_HEIGHT: int = 30
LEGEND_ENTRIES_PER_ROW: int = 3
DEGRADATION_SWEEP_HEIGHT: int = 430
HOVER_FONT_SIZE: int = 14
CHART_FONT_SIZE: int = 12
AXIS_TITLE_FONT_SIZE: int = 14
CHART_HEIGHT_FONT_GROWTH: float = 0.5
LARGE_POINT_SIZE: int = 13
SWEEP_POINT_SIZE: int = 9
DENSE_POINT_SIZE: int = 8
REFERENCE_POINT_SIZE: int = 12
LINE_WIDTH: float = 2.4
GUIDE_LINE_COLOR: str = "rgba(148, 163, 184, 0.55)"
WHISKER_COLOR: str = "rgba(226, 232, 240, 0.78)"
LIGHT_GUIDE_LINE_COLOR: str = "rgba(71, 85, 105, 0.55)"
LIGHT_WHISKER_COLOR: str = "rgba(30, 41, 59, 0.78)"
LIGHT_MARKER_COLOR: str = "#475569"
RIBBON_ALPHA: float = 0.16
REFERENCE_BAND_ALPHA: float = 0.11
POINT_BORDER_COLOR: str = "#0F172A"
REFERENCE_BORDER_COLOR: str = "#F8FAFC"
PARETO_COLOR: str = "#22D3EE"
BER_INVERSION_BORDER_COLOR: str = "#22D3EE"
BER_MATRIX_ROW_HEIGHT: int = 42
BER_MATRIX_PADDING: int = 120
BER_MATRIX_MIN_PLOT_HEIGHT: int = 168
BER_MATRIX_TICK_ANGLE: int = -35
BER_MATRIX_TICK_CHAR_PX: float = 7.0
BER_MATRIX_TICK_LINE_PX: int = 16
BER_MATRIX_X_TITLE_PX: int = 40
BER_MATRIX_SCROLL_ROWS: int = 18
BER_MATRIX_VIEWPORT_HEIGHT: int = 580
BER_MATRIX_FULL_PRECISION_COLUMNS: int = 11
BER_MATRIX_DENSE_DECIMALS: int = 2
BER_COLORBAR_TITLE: str = "Średni BER"
BER_COLORBAR_TICKS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
TPR_COLORBAR_TICKS: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
COLORBAR_THICKNESS: int = 14
MARKS_PAGE_KEY_PREFIX: str = "analysis-marks-page"
MARKS_GRID_KEY_PREFIX: str = "marks-grid-"
MARKS_NAME_KEY_PREFIX: str = "marks-name-"
COMPARISON_DODGE_OFFSET: float = 0.14
COMPARISON_SYMBOLS: tuple[str, str] = ("circle", "diamond")
COMPARISON_DASHES: tuple[str, str] = ("solid", "dash")
CHART_MARGIN: Mapping[str, int] = {"l": 8, "r": 8, "t": 36, "b": 12}
CHART_CONFIG: Mapping[str, Any] = {"scrollZoom": False}
DEGRADATION_LEGEND_MARKER_COLOR: str = "#CBD5E1"
TIMING_SCALE_LINEAR: str = "Liniowa"
TIMING_SCALE_LOG: str = "Logarytmiczna (log10)"
TIMING_SCALES: tuple[str, ...] = (TIMING_SCALE_LINEAR, TIMING_SCALE_LOG)
SINGLE_IMAGE_NOTE: str = "n = 1 – dla pojedynczego obrazu przedział niepewności nie jest określony (wąsy ukryte)."
TRADEOFF_RIBBON_NOTE: str = (
    "Pasmo wokół łamanej obejmuje wyłącznie niepewność BER (oś Y); niepewność PSNR (oś X) punktów łamanej "
    "jest w dymku i w „Tabeli scenariusza”, a wąsy na obu osiach mają tylko serie jednopunktowe."
)
MISSING_CELL_NOTE: str = (
    f"Szara komórka z „{report_mgr.MISSING_VALUE}” – brak wyniku dla pary wariantów (np. błąd wtyczki albo ataku "
    "lub para spoza planu), a nie wartość 0."
)
MISSING_CELL_TRACE: str = "brak wyniku"
DIRECT_LABEL_POSITIONS: tuple[str, ...] = ("top center", "bottom center", "middle right", "middle left")
REFERENCE_LABEL_POSITIONS: tuple[str, ...] = ("top left", "top right", "bottom left", "bottom right")
DIRECT_LABEL_FONT_SIZE: int = 12
DIRECT_LABEL_CHAR_PX: float = 7.0
DIRECT_LABEL_HEIGHT_PX: float = 16.0
DIRECT_LABEL_GAP_PX: float = 8.0
DIRECT_LABEL_PLOT_PX: tuple[float, float] = (560.0, 300.0)
DIRECT_LABEL_AXIS_PADDING: float = 0.05
THRESHOLD_LINE_DASH: str = "dash"
THRESHOLD_LINE_COLOR: str = "gray"
RANDOM_GUESS_LINE_DASH: str = "dot"
FPR_TAU_TEXT: str = f"τ = {metrics.BER_MAX_ATTACKED}"
FPR_TARGET_TEXT: str = f"α = {metrics.FPR_TARGET:.1%}"
FPR_TAU_AXIS_TITLE: str = "Próg τ (BER)"
FPR_AXIS_TITLE: str = "FPR"
FPR_COUNT_HELP: str = "Liczba obrazów nieznakowanych na wariant algorytmu."
FPR_TAU_HELP: str = "Fałszywy alarm: ekstrakcja z obrazu nieznakowanego daje BER ≤ τ (ten sam próg co BER po ataku)."
FPR_TARGET_HELP: str = "Docelowy FPR dla TPR@FPR i progu dwumianowego (WAVES: TPR@0.1%FPR)."
FPR_NO_TPR_TEXT: str = (
    "TPR@FPR wymaga wyników benchmarku z atakami w tej samej sesji: przełącznik „Dołącz benchmark z listą ataków” "
    "planu „Analiza FPR” w zakładce Lab albo CLI benchmark --fpr."
)
FPR_AXIS_MARGIN: float = 0.05
FPR_TAU_AXIS_PADDING: float = 0.01
BINOMIAL_LINE_COLOR: str = "gray"

SeriesStyles = tuple[dict[str, str], dict[str, int]]


@dataclass(frozen=True)
class ChartTheme:
    """Barwy wykresów zależne od tła: ``theme`` to argument ``st.plotly_chart``, reszta – kolory śladów."""

    theme: str | None
    plugin_palette: Sequence[str]
    comparison_colors: tuple[str, str]
    point_border: str
    reference_border: str
    guide: str
    whisker: str
    pareto: str
    legend_marker: str


DARK_CHART_THEME: ChartTheme = ChartTheme(
    theme="streamlit",
    plugin_palette=report_mgr.GUI_PLUGIN_PALETTE,
    comparison_colors=report_mgr.GUI_COMPARISON_COLORS,
    point_border=POINT_BORDER_COLOR,
    reference_border=REFERENCE_BORDER_COLOR,
    guide=GUIDE_LINE_COLOR,
    whisker=WHISKER_COLOR,
    pareto=PARETO_COLOR,
    legend_marker=DEGRADATION_LEGEND_MARKER_COLOR,
)
# Motyw Streamlit nadpisałby jasne tło kolorami aplikacji, dlatego jasny wariant wyłącza go (theme=None).
LIGHT_CHART_THEME: ChartTheme = ChartTheme(
    theme=None,
    plugin_palette=report_mgr.PDF_PLUGIN_PALETTE,
    comparison_colors=report_mgr.PDF_COMPARISON_COLORS,
    point_border=report_mgr.PDF_BACKGROUND_HEX,
    reference_border=report_mgr.DARK_TEXT_HEX,
    guide=LIGHT_GUIDE_LINE_COLOR,
    whisker=LIGHT_WHISKER_COLOR,
    pareto=report_mgr.PDF_PARETO_COLOR,
    legend_marker=LIGHT_MARKER_COLOR,
)


@dataclass(frozen=True)
class ChartContext:
    """Ustawienia kafelka scenariusza z „Konfiguracji wykresów”."""

    session: Path
    metric: str
    image: str | None
    key: str
    uncertainty: str = report_mgr.DEFAULT_UNCERTAINTY_MODE
    filtered_results: pd.DataFrame | None = None
    fpr_tables: report_mgr.FprTables | None = None
    heatmap_colorscale: str = report_mgr.DEFAULT_HEATMAP_COLORSCALE


@dataclass(frozen=True)
class ChartSelection:
    """Wybór „Konfiguracji wykresów”: widok, warianty wtyczek, nazwy ataków, metryka, niepewność i obraz."""

    view: str
    series: tuple[report_mgr.SeriesKey, ...]
    attacks: tuple[str, ...]
    metric: str
    image: str | None
    uncertainty: str = report_mgr.DEFAULT_UNCERTAINTY_MODE


def render() -> None:
    """Źródło wyników z konfiguracją sesji i zestawieniem z drugą sesją, pasek KPI, kafelki scenariuszy i raport zbiorczy."""
    actions = ui.page_header(
        "Analiza statystyczna",
        "Podgląd wyników wybranej sesji: konfiguracja analizy, kafelki scenariuszy i raport zbiorczy "
        "(średnia ± odchylenie, 95% CI, n); badania planuje i uruchamia zakładka Lab.",
    )
    _apply_queries()
    notices = st.container()
    session, second = _render_source()
    if second is not None:
        _render_session_comparison(session, second)

    results = ui.session_results(session)
    has_fpr = storage_mgr.fpr_results_path(session).is_file()
    signature_results = ui.session_signature_results(session)
    if results is None and has_fpr:
        _render_fpr(session, None)
        if not signature_results.empty:
            _render_signature_view(session, None, None)
    elif results is None:
        with ui.tile(ui.TILE_NEUTRAL, "analysis-empty"):
            st.info(
                "Wybrana sesja nie ma wyników benchmarku ani analizy FPR – zaplanuj i uruchom analizę w zakładce Lab."
            )
            ui.stage_links([ui.StageLink(LAB_PAGE, "Przejdź do zakładki Lab", LAB_PLAN_QUERY, "Otwiera konfigurację analizy.")])
    else:
        _render_kpis(results, signature_results)
        selection = _render_scenarios(session, results, has_fpr, not signature_results.empty)
        if has_fpr and selection.view == VIEW_COMPARE and selection.series:
            _render_fpr(session, selection.series)
        _render_summary(session, results, signature_results)

    with actions:
        export_clicked = st.button(
            "Eksport PDF",
            type="secondary",
            disabled=not storage_mgr.manifest_path(session).is_file(),
            help=(
                "Raport PDF wybranej sesji, jak CLI report --pdf; przy włączonym zestawieniu "
                "z drugą sesją – raport zestawienia, jak CLI report --pdf --compare."
            ),
        )
    if export_clicked:
        with notices:
            if second is None:
                ui.export_pdf_report(session, f"raport_{session.name}.pdf")
            else:
                ui.export_pdf_report(session, f"raport_{session.name}_vs_{second.name}.pdf", compare_session=second)


def _apply_queries() -> None:
    """Parametr ``session`` przejścia z ``Ekstrakcja`` albo ``Lab`` wybiera slot sesji; stosowany jednorazowo."""
    slot = st.query_params.get(SESSION_QUERY)
    if slot is not None:
        del st.query_params[SESSION_QUERY]
        st.session_state[SOURCE_KEY] = ui.session_slot_label(slot)


def _render_source() -> tuple[Path, Path | None]:
    """Kafelek „Źródło wyników”: slot sesji, jej konfiguracja z ``manifest.json`` i wybór sesji do zestawienia."""
    with ui.tile(ui.TILE_NEUTRAL, "analysis-source"):
        st.subheader("Źródło wyników")
        session = ui.choice_control(
            "Sesja",
            ui.session_choices(),
            SOURCE_KEY,
            help_text="Slot sesji: current (bieżąca), previous (poprzednia) albo saved/<nazwa> (zapisana w zakładce Sesja).",
        )
        ui.session_configuration(session)
        compare = st.toggle(
            "Zestawienie z drugą sesją (np. Profil A vs B)",
            key=COMPARE_TOGGLE_KEY,
            help=(
                "Pojemność, PSNR osadzenia i BER po atakach dwóch sesji o tym samym zbiorze obrazów obok siebie, "
                "bez uruchamiania silnika (CLI report --compare)."
            ),
        )
        second = _comparison_session(session) if compare else None
    return session, second


def _comparison_session(first: Path) -> Path | None:
    """Wybór sesji 2 zestawienia: sesje z wynikami benchmarku i tym samym zbiorem obrazów co sesja 1."""
    first_images = _session_image_names(first)
    choices = {
        label: path
        for label, path in ui.session_choices().items()
        if path != first
        and storage_mgr.results_path(path).is_file()
        and (first_images is None or _session_image_names(path) in (None, first_images))
    }
    second = ui.choice_control(
        "Sesja porównywana",
        choices,
        COMPARE_SESSION_KEY,
        help_text=(
            "Sesja z wynikami benchmarku (current, previous albo zapisana) o tym samym zbiorze obrazów co sesja 1; "
            "sesje z innymi obrazami nie są wymieniane."
        ),
    )
    missing = [] if storage_mgr.results_path(first).is_file() else ["sesji 1 z wynikami benchmarku („Sesja”)"]
    if second is None:
        missing.append("sesji 2 z wynikami benchmarku na tych samych obrazach (zapisz sesję w zakładce Sesja)")
    if not ui.action_ready(missing):
        return None
    return second


def _session_image_names(session: Path) -> frozenset[str] | None:
    """Nazwy plików obrazów z ``manifest.json`` sesji (``None`` bez czytelnego manifestu – sesja nie jest odrzucana)."""
    try:
        images = storage_mgr.read_manifest(session).get("images", [])
    except (OSError, ValueError):
        return None
    return frozenset(Path(str(image)).name for image in images)


def _render_session_comparison(first: Path, second: Path) -> None:
    """Zestawienie dwóch sesji pod „Źródłem wyników”: odpowiednik CLI i kafelek zestawienia."""
    st.caption(f"Odpowiednik CLI: `{ui.CLI_PREFIX} report --session {first.name} --compare {second.name}`")
    with ui.input_errors():
        comparison = _session_comparison(
            str(first),
            storage_mgr.results_path(first).stat().st_mtime_ns,
            str(second),
            storage_mgr.results_path(second).stat().st_mtime_ns,
        )
        _render_comparison(first, second, comparison)


def _slot_label(session: Path) -> str:
    """Etykieta slotu sesji jak na liście „Źródło wyników” (``current``, ``previous``, ``saved/<nazwa>``)."""
    return ui.session_slot_label(session.name)


@st.cache_data(show_spinner=False, max_entries=SCENARIO_CACHE_ENTRIES)
def _session_comparison(first: str, first_mtime_ns: int, second: str, second_mtime_ns: int) -> report_mgr.SessionComparison:
    """``report_mgr.compare_sessions`` dwóch sesji, buforowane po czasach modyfikacji obu ``results.csv``."""
    return report_mgr.compare_sessions(storage_mgr.read_results(Path(first)), storage_mgr.read_results(Path(second)))


def _comparison_overlap_caption(first: Path, second: Path, comparison: report_mgr.SessionComparison) -> str:
    """Krótki opis części wspólnej algorytmów/ataków oraz różnic profilu lub ładunku między sesjami."""
    m1, m2 = storage_mgr.read_manifest(first), storage_mgr.read_manifest(second)
    ov = comparison.overview
    common_algos = int((ov["capacity_bits_1"].notna() & ov["capacity_bits_2"].notna()).sum())
    total_algos = len(ov)
    atk = comparison.attacks
    common_attacks = int((atk["ber_mean_1"].notna() & atk["ber_mean_2"].notna()).sum())
    total_attacks = len(atk)
    diffs: list[str] = []
    if m1.get("profile") != m2.get("profile"):
        diffs.append(f"profil {m1.get('profile')} vs {m2.get('profile')}")
    if ui.format_payload(m1.get("payload", {})) != ui.format_payload(m2.get("payload", {})):
        diffs.append(f"ładunek {ui.format_payload(m1.get('payload', {}))} vs {ui.format_payload(m2.get('payload', {}))}")
    diff_text = f"Różnice sesji: {'; '.join(diffs)}." if diffs else "Ten sam profil i tryb ładunku."
    return (
        f"Część wspólna: {common_algos}/{total_algos} wariantów algorytmów oraz "
        f"{common_attacks}/{total_attacks} wariantów ataku. {diff_text}"
    )


def _render_comparison(first: Path, second: Path, comparison: report_mgr.SessionComparison) -> None:
    """Kafelek zestawienia: PSNR osadzenia i BER po atakach obu sesji (dot-and-interval / dumbbell, bez LOESS)."""
    labels = (_slot_label(first), _slot_label(second))
    with ui.tile(ui.TILE_NEUTRAL, "analysis-comparison"):
        st.markdown(f"**{report_mgr.TITLE_COMPARISON}: {labels[0]} vs {labels[1]}**")
        ui.badge_row([_session_badge(number, session) for number, session in enumerate((first, second), start=1)])
        st.caption(_comparison_overlap_caption(first, second, comparison))
        frame = _comparison_frame(comparison.overview, labels)
        quality_column, robustness_column = st.columns(2)
        with quality_column:
            _comparison_chart(frame, "psnr", "analysis-comparison-psnr")
        with robustness_column:
            _comparison_chart(frame, BER_METRIC, "analysis-comparison-ber", COMPARISON_ROBUSTNESS_TITLE)
        if _all_single_image(frame):
            st.caption(SINGLE_IMAGE_NOTE)
        st.markdown("**Algorytmy**")
        _comparison_dataframe(comparison.overview, report_mgr.COMPARISON_OVERVIEW_METRICS, "Zestawienie algorytmów dwóch sesji")
        st.markdown("**Warianty ataku**")
        _comparison_dataframe(comparison.attacks, report_mgr.COMPARISON_ATTACK_METRICS, "Zestawienie wariantów ataku dwóch sesji")
        st.caption(report_mgr.COMPARISON_LEGEND)


def _session_badge(number: int, session: Path) -> ui.Badge:
    manifest = storage_mgr.read_manifest(session)
    return (
        f"Sesja {number}: {_slot_label(session)} · profil {manifest['profile']}",
        "gray",
        f"ładunek: {ui.format_payload(manifest['payload'])}; obrazy: {len(manifest['images'])}; utworzona: {manifest['created']}",
    )


def _comparison_frame(overview: pd.DataFrame, labels: Sequence[str]) -> pd.DataFrame:
    """Postać długa ``overview``: wiersz na wariant algorytmu × sesję ze średnią i wąsami 95% CI PSNR i BER."""
    parts = []
    for suffix, label in zip((report_mgr.FIRST_SUFFIX, report_mgr.SECOND_SUFFIX), labels, strict=True):
        part = pd.DataFrame(
            {
                ui.PLUGIN_COLUMN: overview["plugin"],
                "params": overview["params"],
                SERIES_COLUMN: overview[report_mgr.PLUGIN_LABEL_COLUMN],
                SESSION_COLUMN: label,
                "capacity_bits": overview[f"capacity_bits{suffix}"],
                metrics.SUMMARY_COUNT_COLUMN: overview[f"{metrics.SUMMARY_COUNT_COLUMN}{suffix}"],
            }
        )
        for metric in report_mgr.COMPARISON_INTERVAL_METRICS:
            for column_suffix in (report_mgr.MEAN_SUFFIX, report_mgr.CI_LOW_SUFFIX, report_mgr.CI_HIGH_SUFFIX):
                part[f"{metric}{column_suffix}"] = overview[f"{metric}{column_suffix}{suffix}"].astype(float)
            lower, upper = report_mgr.confidence_whiskers(part, metric)
            part[f"{metric}{CI_MINUS_SUFFIX}"] = lower
            part[f"{metric}{CI_PLUS_SUFFIX}"] = upper
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _comparison_chart(frame: pd.DataFrame, metric: str, key: str, y_title: str | None = None) -> None:
    """Zestawienie sesji bez LOESS: dokładne łamane (przebieg parametru) albo wykres punktowy / dumbbell."""
    y_column = f"{metric}{report_mgr.MEAN_SUFFIX}"
    sessions = list(dict.fromkeys(frame[SESSION_COLUMN]))
    sweeps = report_mgr.plugin_numeric_sweeps(frame)
    shared_param = _shared_sweep_param(sweeps)
    figure = go.Figure()
    thresholds = report_mgr.ATTACKED_BER_THRESHOLDS if metric == BER_METRIC else None

    if shared_param is not None:
        all_x: list[float] = []
        for session_index, session_label in enumerate(sessions):
            session_rows = frame[frame[SESSION_COLUMN] == session_label]
            color = _chart_theme().comparison_colors[session_index % len(COMPARISON_SYMBOLS)]
            symbol = COMPARISON_SYMBOLS[session_index % len(COMPARISON_SYMBOLS)]
            dash = COMPARISON_DASHES[session_index % len(COMPARISON_DASHES)]
            for plugin, sweep in sweeps.items():
                sub = session_rows[session_rows[ui.PLUGIN_COLUMN] == plugin].dropna(subset=[y_column])
                if sub.empty:
                    continue
                ordered = sub.assign(_param_value=sub["params"].map(sweep.values_by_params)).sort_values("_param_value", kind="stable")
                x_vals = ordered["_param_value"].to_numpy(dtype=float)
                y_vals = ordered[y_column].to_numpy(dtype=float)
                ci_low, ci_high = report_mgr.uncertainty_bounds(ordered, metric, report_mgr.UNCERTAINTY_CI)
                all_x.extend(x_vals.tolist())
                _add_uncertainty_ribbon(figure, x_vals, ci_low.to_numpy(dtype=float), ci_high.to_numpy(dtype=float), color, RIBBON_ALPHA)
                hover_texts = [_comparison_hover_text(row, metric) for row in ordered.to_dict("records")]
                figure.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=y_vals,
                        mode="lines+markers",
                        line={"color": color, "width": LINE_WIDTH, "dash": dash},
                        marker={
                            "size": LARGE_POINT_SIZE if len(x_vals) <= report_mgr.BAR_LABEL_MAX_ITEMS else SWEEP_POINT_SIZE,
                            "symbol": symbol,
                            "color": color,
                            "line": {"color": _chart_theme().point_border, "width": 1.1},
                        },
                        name=f"{session_label} · {sweep.plugin_name}",
                        legendgroup=f"{session_label}-{plugin}",
                        customdata=hover_texts,
                        hovertemplate="%{customdata}<extra></extra>",
                    )
                )
        x_min, x_max = (min(all_x), max(all_x)) if all_x else (0.0, 1.0)
        for session_index, session_label in enumerate(sessions):
            session_rows = frame[(frame[SESSION_COLUMN] == session_label) & (~frame[ui.PLUGIN_COLUMN].isin(sweeps))].dropna(subset=[y_column])
            color = _chart_theme().comparison_colors[session_index % len(COMPARISON_SYMBOLS)]
            symbol = COMPARISON_SYMBOLS[session_index % len(COMPARISON_SYMBOLS)]
            for row in session_rows.to_dict("records"):
                mean_val = float(row[y_column])
                count = _row_count(row)
                low_val = row.get(f"{metric}{report_mgr.CI_LOW_SUFFIX}") if count >= 2 else np.nan
                high_val = row.get(f"{metric}{report_mgr.CI_HIGH_SUFFIX}") if count >= 2 else np.nan
                _add_reference_line(
                    figure,
                    x_min,
                    x_max,
                    mean_val,
                    low_val,
                    high_val,
                    color,
                    symbol,
                    f"{session_label} · {row[SERIES_COLUMN]} ({ui.format_metric(metric, mean_val)})",
                    _comparison_hover_text(row, metric),
                )
        x_title = f"{next(iter(sweeps.values())).plugin_name}: {shared_param}" if len(sweeps) == 1 else shared_param
    else:
        categories = list(dict.fromkeys(frame[SERIES_COLUMN]))
        index_of = {label: index for index, label in enumerate(categories)}
        dense = len(categories) > report_mgr.BAR_LABEL_MAX_ITEMS
        if len(sessions) == 2:
            first_map = frame[frame[SESSION_COLUMN] == sessions[0]].set_index(SERIES_COLUMN)[y_column].to_dict()
            second_map = frame[frame[SESSION_COLUMN] == sessions[1]].set_index(SERIES_COLUMN)[y_column].to_dict()
            for label, pos in index_of.items():
                v1, v2 = first_map.get(label), second_map.get(label)
                if pd.notna(v1) and pd.notna(v2):
                    offset = 0.0 if dense else COMPARISON_DODGE_OFFSET
                    figure.add_trace(
                        go.Scatter(
                            x=[pos - offset, pos + offset],
                            y=[float(v1), float(v2)],
                            mode="lines",
                            line={"color": _chart_theme().guide, "width": 2.0, "dash": "dot"},
                            hoverinfo="skip",
                            showlegend=False,
                        )
                    )
        label_positions_x: list[float] = []
        label_positions_y: list[float] = []
        label_texts: list[str] = []
        label_anchors: list[str] = []
        for session_index, session_label in enumerate(sessions):
            sub = frame[frame[SESSION_COLUMN] == session_label].dropna(subset=[y_column])
            if sub.empty:
                continue
            color = _chart_theme().comparison_colors[session_index % len(COMPARISON_SYMBOLS)]
            symbol = COMPARISON_SYMBOLS[session_index % len(COMPARISON_SYMBOLS)]
            offset = 0.0 if dense or len(sessions) == 1 else (-COMPARISON_DODGE_OFFSET if session_index == 0 else COMPARISON_DODGE_OFFSET)
            x_vals = np.array([index_of[str(item)] + offset for item in sub[SERIES_COLUMN]], dtype=float)
            y_vals = sub[y_column].to_numpy(dtype=float)
            low_b, high_b = report_mgr.uncertainty_bounds(sub, metric, report_mgr.UNCERTAINTY_CI)
            low_arr = low_b.to_numpy(dtype=float)
            high_arr = high_b.to_numpy(dtype=float)
            hover_texts = [_comparison_hover_text(row, metric) for row in sub.to_dict("records")]
            if not dense:
                _add_interval_bars(figure, x_vals, low_arr, high_arr, report_mgr.rgba_color(color, 0.8))
            figure.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="markers",
                    marker={
                        "size": LARGE_POINT_SIZE if not dense else DENSE_POINT_SIZE,
                        "symbol": symbol,
                        "color": color,
                        "line": {"color": _chart_theme().point_border, "width": 1.2},
                    },
                    name=session_label,
                    legendgroup=session_label,
                    customdata=hover_texts,
                    hovertemplate="%{customdata}<extra></extra>",
                )
            )
            if not dense:
                text_anchor = _dodged_label_position(session_index, len(sessions))
                for x_val, y_val, hi_val in zip(x_vals, y_vals, high_arr):
                    anchor = max(float(y_val), float(hi_val)) if np.isfinite(hi_val) else float(y_val)
                    label_positions_x.append(float(x_val))
                    label_positions_y.append(anchor)
                    label_texts.append(ui.format_metric(metric, y_val))
                    label_anchors.append(text_anchor)
        if label_texts:
            figure.add_trace(
                go.Scatter(
                    x=label_positions_x,
                    y=label_positions_y,
                    mode="text",
                    text=label_texts,
                    textposition=label_anchors,
                    textfont={"size": 11},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        step = max(1, int(np.ceil(len(categories) / report_mgr.BAR_LABEL_MAX_ITEMS)))
        figure.update_xaxes(
            tickmode="array",
            tickvals=list(range(0, len(categories), step)),
            ticktext=categories[::step],
            range=[-0.5, max(0.5, len(categories) - 0.5)],
        )
        x_title = SERIES_AXIS_TITLE

    figure.update_layout(
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0, "title": {"text": "Sesja: "}},
    )
    _show_chart(
        figure,
        x_title,
        metric,
        key,
        y_title=y_title,
        thresholds=thresholds,
        zero_floor=metric == BER_METRIC,
        top_padding=True,
        alt=f"Zestawienie sesji dla metryki {y_title or report_mgr.METRIC_AXIS_TITLES.get(metric, metric)}",
    )


def _comparison_hover_text(row: Mapping[str, Any], metric: str) -> str:
    capacity = row.get("capacity_bits")
    capacity_text = f"Pojemność: {int(capacity)} bitów" if pd.notna(capacity) else ""
    parts = [
        f"<b>{row[SERIES_COLUMN]}</b>",
        f"Sesja: {row[SESSION_COLUMN]}",
        _metric_hover_lines(row, metric, include_minmax=False),
        capacity_text,
    ]
    return "<br>".join(part for part in parts if part)


def _comparison_dataframe(table: pd.DataFrame, measures: Sequence[str], alt: str) -> None:
    """Tabela zestawienia (te same komórki co CLI ``report --compare``) z nazwami algorytmów, w jednej linii."""
    text = report_mgr.format_comparison(table, measures, line_separator=" · ")
    st.dataframe(report_mgr.with_plugin_names(text), hide_index=True, alt=alt)


def _render_kpis(results: pd.DataFrame, signature_results: pd.DataFrame) -> None:
    """Rząd 4 kart: wiersze, obrazy, wtyczki oraz ``passed = tak`` albo – w sesji podpisu – podpisy potwierdzone."""
    marked = signature_results[signature_results["marked"].map(storage_mgr.as_bool)] if not signature_results.empty else signature_results
    if marked.empty:
        passed_rows = int(results[ui.PASSED_COLUMN].map(ui.yes_no).eq(ui.YES).sum())
        last: tuple[str, int | str, str | None] = (f"Wiersze {ui.PASSED_COLUMN} = {ui.YES}", passed_rows, None)
    else:
        verified = int(marked["verified"].map(storage_mgr.as_bool).sum())
        last = (SIGNATURE_KPI_LABEL, f"{verified} / {len(marked)}", SIGNATURE_KPI_HELP)
    counts: tuple[tuple[str, int | str, str | None], ...] = (
        ("Wiersze wyników", len(results), None),
        ("Obrazy", results["image"].nunique(), None),
        ("Wtyczki", results[ui.PLUGIN_COLUMN].nunique(), None),
        last,
    )
    for column, (label, value, help_text) in zip(st.columns(len(counts)), counts, strict=True):
        column.metric(label, value, border=True, help=help_text)


def _render_chart_configuration(
    results: pd.DataFrame, labels: Mapping[report_mgr.SeriesKey, str], signature: bool = False
) -> ChartSelection:
    """Kafelek „Konfiguracja wykresów”: widok, metryka, niepewność, filtry i obraz znaków.

    ``signature`` – sesja z ``signature_results.csv``: trzecia opcja „Weryfikacja podpisu” (domyślna), bez listy
    „Obraz macierzy znaków” (sesja podpisu nie ma kafelka znaków odzyskanych).
    """
    series_options = report_mgr.series_keys(results)
    attack_options = report_mgr.attack_names(results)
    images = sorted(results["image"].unique())
    views = SIGNATURE_CHART_VIEWS if signature else CHART_VIEWS
    default_view = VIEW_SIGNATURE if signature else VIEW_COMPARE
    with ui.tile(ui.TILE_NEUTRAL, "analysis-chart-configuration"):
        st.subheader("Konfiguracja wykresów")
        view_column, metric_column, uncertainty_column = st.columns(3)
        with view_column:
            view = (
                st.segmented_control(
                    "Widok",
                    views,
                    default=default_view,
                    required=True,
                    key=ui.options_key(CHART_VIEW_KEY, views),
                    help=VIEW_HELP,
                    wrap=True,
                )
                or default_view
            )
            st.caption(VIEW_DESCRIPTIONS[view])
        with metric_column:
            metric = (
                st.segmented_control(
                    "Metryka odporności",
                    tuple(ROBUSTNESS_METRICS),
                    format_func=ROBUSTNESS_METRICS.get,
                    default=next(iter(ROBUSTNESS_METRICS)),
                    required=True,
                    key=METRIC_KEY,
                    help=(
                        "Oś Y kafelków degradacji obrazu po ataku i przebiegu parametru ataku; sekcja odporności "
                        "znakowania pokazuje BER i NCC obok siebie."
                    ),
                )
                or BER_METRIC
            )
        with uncertainty_column:
            uncertainty = (
                st.segmented_control(
                    "Niepewność",
                    tuple(report_mgr.UNCERTAINTY_MODES),
                    format_func=report_mgr.UNCERTAINTY_MODES.get,
                    default=report_mgr.DEFAULT_UNCERTAINTY_MODE,
                    required=True,
                    key=UNCERTAINTY_KEY,
                    help=UNCERTAINTY_HELP,
                )
                or report_mgr.DEFAULT_UNCERTAINTY_MODE
            )
        multi_image = len(images) > 1 and not signature
        series_column, attack_column, *image_column = st.columns(3 if multi_image else 2)
        with series_column:
            series = st.multiselect(
                "Algorytmy",
                series_options,
                default=series_options,
                format_func=labels.get,
                key=ui.options_key(CHART_SERIES_KEY, series_options),
                help="Warianty algorytmów na wykresach (ten sam algorytm z innymi params to osobny wariant).",
            )
        with attack_column:
            attacks = st.multiselect(
                "Ataki",
                attack_options,
                default=attack_options,
                key=ui.options_key(CHART_ATTACKS_KEY, attack_options),
                help=f"Nazwy ataków (kaskada – nazwa z +) na wykresach; wariant {metrics.NO_ATTACK} pozostaje zawsze.",
            )
        image = images[0] if images else None
        if multi_image:
            with image_column[0]:
                image = _mark_image_control(images)
    return ChartSelection(view, tuple(series), tuple(attacks), metric, image, uncertainty)


def _mark_image_control(images: Sequence[str]) -> str:
    """Obraz macierzy znaków odzyskanych – lista wyboru sesji wieloobrazowej (trzecia kolumna filtrów)."""
    if st.session_state.get(CHART_IMAGE_KEY) not in images:
        st.session_state.pop(CHART_IMAGE_KEY, None)
    return st.selectbox(
        "Obraz macierzy znaków",
        images,
        key=CHART_IMAGE_KEY,
        help="Obraz źródłowy, którego znaki odzyskane pokazuje kafelek „Znaki odzyskane: algorytm × atak”.",
    )


def _render_scenarios(session: Path, results: pd.DataFrame, has_fpr: bool, signature: bool = False) -> ChartSelection:
    """„Konfiguracja wykresów” i kafelek każdego scenariusza wybranego widoku w kolejności ``report_mgr.detect_scenarios``.

    Widok „Weryfikacja podpisu” pokazuje kafelki ``report_mgr.detect_signature_scenarios`` z ``signature_results.csv``.
    """
    labels = report_mgr.series_labels(results)
    selection = _render_chart_configuration(results, labels, signature)
    if not selection.series:
        with ui.tile(ui.TILE_NEUTRAL, "analysis-no-series"):
            st.info("Brak wybranych algorytmów – zaznacz co najmniej jeden w „Konfiguracji wykresów” (pole „Algorytmy”).")
        return selection
    if selection.view == VIEW_SIGNATURE:
        _render_signature_view(session, selection.series, selection.attacks)
        return selection
    filtered_results = report_mgr.select_results(results, selection.series, selection.attacks)
    fpr_tables = _session_fpr_tables(session, selection.series) if has_fpr else None
    colorscale = ui.heatmap_colorscale()
    scenarios = [
        (scenario, table)
        for scenario, table in _session_scenarios(session, selection)
        if scenario.kind in VIEW_SCENARIOS[selection.view]
    ]
    if selection.view == VIEW_PARAMETER and not any(scenario.kind in SWEEP_SCENARIOS for scenario, _ in scenarios):
        with ui.tile(ui.TILE_NEUTRAL, "analysis-no-sweep"):
            st.info(
                f"Wybrane wyniki nie zawierają przebiegu parametru (co najmniej {report_mgr.MIN_SWEEP_VALUES} wartości "
                "parametru ataku albo algorytmu) – uruchom plan „Odporność w funkcji parametru ataku” albo „Kompromis "
                "parametr wtyczki – jakość” w zakładce Lab."
            )
    entries = [
        (
            scenario,
            table,
            ChartContext(
                session=session,
                metric=selection.metric,
                image=selection.image,
                key=f"analysis-scenario-{index}",
                uncertainty=selection.uncertainty,
                filtered_results=filtered_results,
                fpr_tables=fpr_tables,
                heatmap_colorscale=colorscale,
            ),
        )
        for index, (scenario, table) in enumerate(scenarios)
    ]
    robustness = [entry for entry in entries if entry[0].kind == report_mgr.SCENARIO_ROBUSTNESS]
    for scenario, table, context in entries:
        if scenario.kind != report_mgr.SCENARIO_ROBUSTNESS:
            _render_scenario(scenario, table, labels, context)
        elif scenario is robustness[0][0]:
            _render_robustness_section(robustness, labels)
    return selection


ScenarioEntry = tuple[report_mgr.Scenario, pd.DataFrame, ChartContext]


@st.fragment
def _render_robustness_section(entries: Sequence[ScenarioEntry], labels: Mapping[report_mgr.SeriesKey, str]) -> None:
    """Sekcja „Odporność znakowania”: lista ataków z ``ui.ALL_OPTION`` (jak macierz etapów ``Lab``) i wykresy BER i NCC.

    Jeden scenariusz odporności na nazwę ataku (kaskada – nazwa z ``+``); ``ui.ALL_OPTION`` pokazuje wszystkie.
    """
    attacks = [str(scenario.attack) for scenario, _, _ in entries]
    with ui.tile(ui.TILE_NEUTRAL, ROBUSTNESS_SECTION_KEY):
        heading = st.empty()
        selected = ui.all_or_one_choice("Atak", ROBUSTNESS_ATTACK_KEY, attacks, ui.attack_option_label)
        shown = [entry for entry, attack in zip(entries, attacks, strict=True) if selected in (ui.ALL_OPTION, attack)]
        single = len(shown) == 1
        heading.markdown(f"**{shown[0][0].title if single else ROBUSTNESS_ALL_TITLE}**")
        for position, (scenario, table, context) in enumerate(shown):
            if position:
                st.divider()
            if not single:
                st.markdown(f"**{scenario.title}**")
            _render_robustness_attack(scenario, table, labels, context)


def _render_robustness_attack(
    scenario: report_mgr.Scenario, table: pd.DataFrame, labels: Mapping[report_mgr.SeriesKey, str], context: ChartContext
) -> None:
    """Zawartość sekcji odporności dla jednego ataku: chipy, wykresy BER i NCC oraz zwinięta tabela scenariusza."""
    frame = _chart_frame(table, labels)
    ui.badge_row(_scenario_badges(scenario, table, context))
    if frame.empty:
        st.caption("Brak wierszy scenariusza.")
    else:
        _robustness_chart(frame, scenario, context)
    ui.lazy_expander(
        "Tabela scenariusza", f"{ROBUSTNESS_SECTION_KEY}-table-{scenario.attack}", partial(_scenario_dataframe, frame, table)
    )


def _session_scenarios(session: Path, selection: ChartSelection) -> list[tuple[report_mgr.Scenario, pd.DataFrame]]:
    path = storage_mgr.results_path(session)
    return _scenario_tables(str(session), path.stat().st_mtime_ns, selection.series, selection.attacks)


@st.cache_data(show_spinner=False, max_entries=SCENARIO_CACHE_ENTRIES)
def _scenario_tables(
    session: str, mtime_ns: int, series: tuple[report_mgr.SeriesKey, ...], attacks: tuple[str, ...]
) -> list[tuple[report_mgr.Scenario, pd.DataFrame]]:
    """Scenariusze ``detect_scenarios`` wyników ``select_results`` z tabelami ``scenario_table``."""
    results = report_mgr.select_results(storage_mgr.read_results(Path(session)), series, attacks)
    return [(scenario, report_mgr.scenario_table(results, scenario)) for scenario in report_mgr.detect_scenarios(results)]


@st.fragment
def _render_scenario(
    scenario: report_mgr.Scenario, table: pd.DataFrame, labels: Mapping[report_mgr.SeriesKey, str], context: ChartContext
) -> None:
    """Kafelek scenariusza: tytuł-zdanie, chipy, wykres Plotly i zwinięta tabela scenariusza."""
    frame = _chart_frame(table, labels)
    axis_metrics: tuple[str, ...] | None = None
    if scenario.kind == report_mgr.SCENARIO_DEGRADATION and not frame.empty:
        axes = _degradation_axes(frame, context)
        axis_metrics = _active_degradation_axes(axes) if axes is not None else None
    with ui.tile(ui.TILE_NEUTRAL, context.key):
        st.markdown(f"**{report_mgr.scenario_title(scenario, context.metric)}**")
        ui.badge_row(_scenario_badges(scenario, table, context, axis_metrics))
        if frame.empty:
            st.caption("Brak wierszy scenariusza.")
        else:
            SCENARIO_CHARTS[scenario.kind](frame, scenario, context)
        ui.lazy_expander(
            "Tabela scenariusza", f"{context.key}-{scenario.kind}-table", partial(_scenario_dataframe, frame, table)
        )


def _chart_frame(table: pd.DataFrame, labels: Mapping[report_mgr.SeriesKey, str]) -> pd.DataFrame:
    """Tabela scenariusza z etykietami do wyświetlenia i długościami wąsów min–max oraz 95% CI (``report_mgr``)."""
    frame = table.assign(
        **{
            SERIES_COLUMN: [
                labels.get((plugin, params), ui.plugin_label(plugin)) for plugin, params in zip(table["plugin"], table["params"])
            ],
            PLUGIN_NAME_COLUMN: ui.plugin_labels(table[ui.PLUGIN_COLUMN]),
        }
    )
    if "attack" in table.columns:
        frame[ATTACK_COLUMN] = [ui.attack_label(row) for row in table[["attack", "attack_params"]].to_dict("records")]
    for metric in metrics.SUMMARY_VALUE_COLUMNS:
        if f"{metric}{report_mgr.MIN_SUFFIX}" in table.columns:
            lower, upper = report_mgr.whiskers(table, metric)
            frame[f"{metric}{WHISKER_MINUS_SUFFIX}"] = lower
            frame[f"{metric}{WHISKER_PLUS_SUFFIX}"] = upper
        if f"{metric}{report_mgr.CI_LOW_SUFFIX}" in table.columns:
            lower, upper = report_mgr.confidence_whiskers(table, metric)
            frame[f"{metric}{CI_MINUS_SUFFIX}"] = lower
            frame[f"{metric}{CI_PLUS_SUFFIX}"] = upper
    return frame


def _scenario_badges(
    scenario: report_mgr.Scenario,
    table: pd.DataFrame,
    context: ChartContext,
    axis_metrics: Sequence[str] | None = None,
) -> list[ui.Badge]:
    """Chipy kafelka: metryki, algorytmy (z dymkiem opisu), liczebność ``n`` albo obraz macierzy znaków.

    ``axis_metrics`` – metryki osi wybrane przełącznikami kafelka (degradacja: oś X i oś Y).
    """
    if axis_metrics is not None:
        shown_metrics: Sequence[str] = axis_metrics
    elif scenario.kind == report_mgr.SCENARIO_ATTACK_PARAM and scenario.plugin is None:
        shown_metrics = (BER_METRIC, "ncc")
    else:
        shown_metrics = {
            report_mgr.SCENARIO_DEGRADATION: (ATTACK_QUALITY_METRIC, context.metric),
            report_mgr.SCENARIO_ATTACK_PARAM: (context.metric, ATTACK_QUALITY_METRIC),
            report_mgr.SCENARIO_MARKS: (BER_METRIC,),
        }.get(scenario.kind, scenario.metrics)
    badges: list[ui.Badge] = [(report_mgr.METRIC_AXIS_TITLES[name], "gray") for name in shown_metrics]
    if scenario.kind == report_mgr.SCENARIO_ATTACK_PARAM:
        badges.append(("Przegląd wieloalgorytmiczny" if scenario.plugin is None else "Szczegóły algorytmu", "gray"))
    badges.extend(ui.plugin_chip(plugin) for plugin in dict.fromkeys(table[ui.PLUGIN_COLUMN]))
    if scenario.kind == report_mgr.SCENARIO_MARKS:
        if context.image is not None:
            badges.append((f"Obraz: {context.image}", "gray"))
        return badges
    if scenario.kind == report_mgr.SCENARIO_TRADEOFF:
        if not table.empty:
            families = report_mgr.tradeoff_families(table)
            pooled = report_mgr.format_count_range(families[metrics.SUMMARY_COUNT_COLUMN])
            badges.append((f"{metrics.SUMMARY_COUNT_COLUMN} = {pooled}", "gray", POOLED_COUNT_HELP))
            badges.extend((chip, "gray", ATTACK_COUNT_HELP) for chip in report_mgr.family_category_chips(families))
        return badges
    counts = table[metrics.SUMMARY_COUNT_COLUMN]
    if not counts.empty:
        badges.append((f"{metrics.SUMMARY_COUNT_COLUMN} = {report_mgr.format_count_range(counts)}", "gray", COUNT_HELP))
    return badges


def _chart_theme() -> ChartTheme:
    """Barwy wykresów dla tła wybranego w oknie „Styl”."""
    return LIGHT_CHART_THEME if ui.light_chart_background() else DARK_CHART_THEME


def _gui_plugin_color(plugin: str) -> str:
    """Kolor wtyczki z palety WCAG 3:1 dla wybranego tła wykresów."""
    return report_mgr.plugin_color(plugin, palette=_chart_theme().plugin_palette)


def _gui_variant_colors(frame: pd.DataFrame) -> dict[str, str]:
    """Paleta wariantów wtyczek dla wybranego tła z zachowaniem kontrastu WCAG 3:1."""
    return report_mgr.series_variant_colors(
        frame,
        label_column=SERIES_COLUMN,
        palette=_chart_theme().plugin_palette,
        dark_theme=_chart_theme() is DARK_CHART_THEME,
    )


def _row_count(row: Mapping[str, Any]) -> int:
    value = row.get(metrics.SUMMARY_COUNT_COLUMN)
    return int(value) if pd.notna(value) else 0


def _all_single_image(frame: pd.DataFrame) -> bool:
    if frame.empty or metrics.SUMMARY_COUNT_COLUMN not in frame.columns:
        return False
    counts = pd.to_numeric(frame[metrics.SUMMARY_COUNT_COLUMN], errors="coerce").dropna()
    return not counts.empty and bool((counts < 2).all())


def _max_count(frame: pd.DataFrame) -> int:
    if frame.empty or metrics.SUMMARY_COUNT_COLUMN not in frame.columns:
        return 0
    counts = pd.to_numeric(frame[metrics.SUMMARY_COUNT_COLUMN], errors="coerce").dropna()
    return int(counts.max()) if not counts.empty else 0


def _add_interval_bars(
    figure: go.Figure,
    x_values: np.ndarray,
    low_values: np.ndarray,
    high_values: np.ndarray,
    color: str | None = None,
    *,
    cap_half_width: float = 0.08,
    log_y: bool = False,
    row: int | None = None,
    col: int | None = None,
) -> None:
    """Pionowe odcinki przedziału ``[low, high]`` z poziomymi czapeczkami (dokładne dla 95% CI, IQR i min–max)."""
    xs: list[float | None] = []
    ys: list[float | None] = []
    for x_val, low_val, high_val in zip(x_values, low_values, high_values):
        if not (np.isfinite(x_val) and np.isfinite(low_val) and np.isfinite(high_val)):
            continue
        lo, hi = float(low_val), float(high_val)
        if log_y:
            if hi <= 0.0:
                continue
            lo = max(lo, hi * 1e-4, 1e-9)
        if hi - lo <= 1e-12:
            continue
        x_f = float(x_val)
        xs.extend([x_f, x_f, None, x_f - cap_half_width, x_f + cap_half_width, None, x_f - cap_half_width, x_f + cap_half_width, None])
        ys.extend([lo, hi, None, lo, lo, None, hi, hi, None])
    if not xs:
        return
    trace = go.Scatter(
        x=xs,
        y=ys,
        mode="lines",
        line={"color": color or _chart_theme().whisker, "width": 1.8},
        hoverinfo="skip",
        showlegend=False,
    )
    if row is not None and col is not None:
        figure.add_trace(trace, row=row, col=col)
    else:
        figure.add_trace(trace)


def _add_horizontal_interval_bars(
    figure: go.Figure,
    y_values: np.ndarray,
    low_values: np.ndarray,
    high_values: np.ndarray,
    color: str,
) -> None:
    """Poziome odcinki przedziału ``[low, high]`` na osi X (np. PSNR w kompromisie)."""
    xs: list[float | None] = []
    ys: list[float | None] = []
    for y_val, low_val, high_val in zip(y_values, low_values, high_values):
        if not (np.isfinite(y_val) and np.isfinite(low_val) and np.isfinite(high_val)):
            continue
        lo, hi = float(low_val), float(high_val)
        if hi - lo <= 1e-12:
            continue
        y_f = float(y_val)
        xs.extend([lo, hi, None])
        ys.extend([y_f, y_f, None])
    if not xs:
        return
    figure.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            line={"color": color, "width": 1.8},
            hoverinfo="skip",
            showlegend=False,
        )
    )


def _quality_chart(frame: pd.DataFrame, scenario: report_mgr.Scenario, context: ChartContext) -> None:
    raw = (
        context.filtered_results[context.filtered_results["attack"] == metrics.NO_ATTACK]
        if context.filtered_results is not None
        else None
    )
    _series_comparison_pair(frame, QUALITY_METRICS, context, raw_rows=raw)


def _timing_chart(frame: pd.DataFrame, scenario: report_mgr.Scenario, context: ChartContext) -> None:
    default_scale = TIMING_SCALE_LOG if report_mgr.should_use_log_timing(frame, TIMING_METRICS) else TIMING_SCALE_LINEAR
    scale = (
        st.segmented_control(
            "Skala osi Y",
            TIMING_SCALES,
            default=default_scale,
            required=True,
            key=f"{context.key}-timing-scale",
            help="Skala logarytmiczna log10 ułatwia porównanie algorytmów różniących się czasem o rzędy wielkości.",
        )
        or default_scale
    )
    raw = (
        context.filtered_results[context.filtered_results["attack"] == metrics.NO_ATTACK]
        if context.filtered_results is not None
        else None
    )
    _series_comparison_pair(frame, TIMING_METRICS, context, log_y=scale == TIMING_SCALE_LOG, raw_rows=raw)


def _shared_sweep_param(sweeps: Mapping[str, report_mgr.DegradationNumericSweep]) -> str | None:
    """Nazwa parametru liczbowego, gdy wszystkie wtyczki z przebiegiem zmieniają ten sam parametr; inaczej ``None``."""
    if not sweeps:
        return None
    names = {sweep.param_name for sweep in sweeps.values()}
    return next(iter(names)) if len(names) == 1 else None


def _add_uncertainty_ribbon(
    figure: go.Figure,
    x_values: np.ndarray,
    low_values: np.ndarray,
    high_values: np.ndarray,
    color: str,
    alpha: float,
    row: int | None = None,
    col: int | None = None,
    log_y: bool = False,
) -> None:
    """Półprzezroczyste pasmo przedziału niepewności dla przekrojów ciągłych (ukryte przy ``n < 2``)."""
    valid = np.isfinite(x_values) & np.isfinite(low_values) & np.isfinite(high_values)
    if np.count_nonzero(valid) < 2:
        return
    xv, lv, hv = x_values[valid], low_values[valid], high_values[valid]
    if log_y:
        lv = np.maximum(lv, np.maximum(hv * 1e-4, 1e-9))
        hv = np.maximum(hv, lv)
    if float(np.max(hv - lv)) <= 1e-12:
        return
    trace = go.Scatter(
        x=np.concatenate([xv, xv[::-1]]),
        y=np.concatenate([hv, lv[::-1]]),
        fill="toself",
        fillcolor=report_mgr.rgba_color(color, alpha),
        line={"width": 0},
        hoverinfo="skip",
        showlegend=False,
    )
    if row is not None and col is not None:
        figure.add_trace(trace, row=row, col=col)
    else:
        figure.add_trace(trace)


def _dodged_label_position(session_index: int, session_count: int) -> str:
    """Etykieta wartości sesji rozsuniętej o ``COMPARISON_DODGE_OFFSET``: para dwóch sesji – etykiety na zewnątrz pary."""
    if session_count != 2:
        return "top center"
    return "top left" if session_index == 0 else "top right"


def _add_reference_line(
    figure: go.Figure,
    x_min: float,
    x_max: float,
    mean_val: float,
    low_val: Any,
    high_val: Any,
    color: str,
    symbol: str,
    label: str,
    hover_text: str,
    showlegend: bool = True,
    direct_label: str | None = None,
    row: int | None = None,
    col: int | None = None,
) -> None:
    """Pozioma linia odniesienia stałej wtyczki referencyjnej (np. DCT-RDH obok przebiegu DCT-STDM).

    Etykieta ``direct_label`` stoi nad linią i kończy się w ``x_max``, więc nie wychodzi za prawą krawędź osi.
    """
    if not np.isfinite(mean_val):
        return
    xs = np.array([x_min, 0.5 * (x_min + x_max), x_max], dtype=float)
    ys = np.full(3, mean_val, dtype=float)
    if pd.notna(low_val) and pd.notna(high_val) and np.isfinite(float(low_val)) and np.isfinite(float(high_val)):
        _add_uncertainty_ribbon(
            figure,
            np.array([x_min, x_max], dtype=float),
            np.array([float(low_val), float(low_val)], dtype=float),
            np.array([float(high_val), float(high_val)], dtype=float),
            color,
            REFERENCE_BAND_ALPHA,
            row=row,
            col=col,
        )
    trace = go.Scatter(
        x=xs,
        y=ys,
        mode="lines+markers",
        line={"color": color, "width": 2.2, "dash": "dashdot"},
        marker={
            "size": [REFERENCE_POINT_SIZE, 0, REFERENCE_POINT_SIZE],
            "symbol": symbol,
            "color": color,
            "line": {"color": _chart_theme().reference_border, "width": 1.4},
        },
        name=label,
        legendgroup=label,
        showlegend=showlegend,
        customdata=[hover_text, hover_text, hover_text],
        hovertemplate="%{customdata}<extra></extra>",
    )
    if row is not None and col is not None:
        figure.add_trace(trace, row=row, col=col)
    else:
        figure.add_trace(trace)
    if direct_label:
        label_trace = go.Scatter(
            x=[x_max],
            y=[mean_val],
            mode="text",
            text=[direct_label],
            textposition="top left",
            textfont={"color": color, "size": 11},
            cliponaxis=False,
            hoverinfo="skip",
            showlegend=False,
        )
        if row is not None and col is not None:
            figure.add_trace(label_trace, row=row, col=col)
        else:
            figure.add_trace(label_trace)


def _series_comparison_pair(
    frame: pd.DataFrame,
    value_metrics: Sequence[str],
    context: ChartContext,
    *,
    log_y: bool = False,
    raw_rows: pd.DataFrame | None = None,
) -> None:
    """Dwa wykresy porównawcze obok siebie: dot-and-interval (dyskretne) albo dokładna łamana (przebieg parametru)."""
    sweeps = report_mgr.plugin_numeric_sweeps(frame)
    show_distribution = False
    if not sweeps and raw_rows is not None and not raw_rows.empty and _max_count(frame) >= report_mgr.DISTRIBUTION_MIN_N:
        show_distribution = st.toggle(
            "Pokaż rozkład obserwacji (box/strip)",
            value=False,
            key=f"{context.key}-distribution",
            help=f"Dla n ≥ {report_mgr.DISTRIBUTION_MIN_N} obrazów nakłada rozkład pudełkowy i indywidualne obserwacje.",
        )
    for column, value_metric in zip(st.columns(len(value_metrics)), value_metrics, strict=True):
        figure, x_title, _ = _single_metric_comparison_figure(
            frame,
            value_metric,
            include_attack=False,
            uncertainty=context.uncertainty,
            log_y=log_y,
            raw_rows=raw_rows if show_distribution else None,
        )
        y_title = report_mgr.METRIC_AXIS_TITLES.get(value_metric, value_metric)
        if log_y:
            y_title = f"{y_title} (skala log10)"
        with column:
            _show_chart(
                figure,
                x_title,
                value_metric,
                f"{context.key}-{value_metric}",
                y_title=y_title,
                zero_floor=value_metric == BER_METRIC,
                top_padding=not log_y,
                log_y=log_y,
                alt=f"Porównanie algorytmów dla metryki {y_title}",
            )
    if _all_single_image(frame):
        st.caption(SINGLE_IMAGE_NOTE)
    elif sweeps:
        st.caption(
            f"Dokładne łamane punkt-do-punktu w kolejności parametru; pasmo niepewności: {report_mgr.UNCERTAINTY_MODES[context.uncertainty]}."
        )
    else:
        st.caption(
            f"Wykres punktowy z przedziałem ({report_mgr.UNCERTAINTY_MODES[context.uncertainty]}, bez sztucznego łączenia kategorii)."
        )


def _single_metric_comparison_figure(
    frame: pd.DataFrame,
    metric: str,
    include_attack: bool = False,
    uncertainty: str = report_mgr.DEFAULT_UNCERTAINTY_MODE,
    log_y: bool = False,
    raw_rows: pd.DataFrame | None = None,
) -> tuple[go.Figure, str, bool]:
    """Jednolity wykres porównawczy 1-D bez LOESS: dokładna łamana dla przebiegu albo dot-and-interval dla kategorii.

    Returns:
        ``(figure, x_title, is_sweep)`` – gotowa figura Plotly, tytuł osi X i flaga przebiegu parametru.
    """
    y_column = f"{metric}{report_mgr.MEAN_SUFFIX}"
    sweeps = report_mgr.plugin_numeric_sweeps(frame)
    shared_param = _shared_sweep_param(sweeps)

    if shared_param is not None:
        figure = go.Figure()
        all_x: list[float] = []
        plugin_list = report_mgr.plugin_order(frame[ui.PLUGIN_COLUMN])
        for plugin_index, (plugin, sweep) in enumerate(sweeps.items()):
            sub = frame[frame[ui.PLUGIN_COLUMN] == plugin]
            ordered = sub.assign(_param_value=sub["params"].map(sweep.values_by_params)).sort_values("_param_value", kind="stable")
            x_vals = ordered["_param_value"].to_numpy(dtype=float)
            y_vals = ordered[y_column].to_numpy(dtype=float)
            low_b, high_b = report_mgr.uncertainty_bounds(ordered, metric, uncertainty)
            all_x.extend(x_vals.tolist())
            color = _gui_plugin_color(plugin)
            symbol, dash = report_mgr.series_encoding(plugin_index, backend="plotly")
            _add_uncertainty_ribbon(
                figure,
                x_vals,
                low_b.to_numpy(dtype=float),
                high_b.to_numpy(dtype=float),
                color,
                RIBBON_ALPHA,
                log_y=log_y,
            )
            hover_texts = [_series_hover_text(row, metric, include_attack=include_attack, uncertainty=uncertainty) for row in ordered.to_dict("records")]
            figure.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="lines+markers",
                    line={"color": color, "width": LINE_WIDTH, "dash": dash},
                    marker={
                        "size": LARGE_POINT_SIZE if len(x_vals) <= report_mgr.BAR_LABEL_MAX_ITEMS else SWEEP_POINT_SIZE,
                        "symbol": symbol,
                        "color": color,
                        "line": {"color": _chart_theme().point_border, "width": 1.1},
                    },
                    name=sweep.plugin_name,
                    legendgroup=plugin,
                    showlegend=len(plugin_list) > 1,
                    customdata=hover_texts,
                    hovertemplate="%{customdata}<extra></extra>",
                )
            )
        x_min, x_max = (min(all_x), max(all_x)) if all_x else (0.0, 1.0)
        ref_count = 0
        for plugin in plugin_list:
            if plugin in sweeps:
                continue
            ref_rows = frame[frame[ui.PLUGIN_COLUMN] == plugin]
            color = _gui_plugin_color(plugin)
            ref_low, ref_high = report_mgr.uncertainty_bounds(ref_rows, metric, uncertainty)
            for row_idx, row in zip(ref_rows.index, ref_rows.to_dict("records")):
                mean_val = float(row[y_column])
                symbol, _ = report_mgr.series_encoding(len(sweeps) + ref_count, backend="plotly")
                ref_label = f"{row[SERIES_COLUMN]} (odniesienie: {ui.format_metric(metric, mean_val)})"
                _add_reference_line(
                    figure,
                    x_min,
                    x_max,
                    mean_val,
                    ref_low.loc[row_idx],
                    ref_high.loc[row_idx],
                    color,
                    symbol,
                    ref_label,
                    _series_hover_text(row, metric, include_attack=include_attack, uncertainty=uncertainty),
                    direct_label=f"{row[SERIES_COLUMN]}: {ui.format_metric(metric, mean_val)}",
                )
                ref_count += 1
        if len(plugin_list) > 1:
            figure.update_layout(legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0})
        else:
            figure.update_layout(showlegend=False)
        x_title = f"{next(iter(sweeps.values())).plugin_name}: {shared_param}" if len(sweeps) == 1 else shared_param
        return figure, x_title, True

    if len(sweeps) > 1:
        swept_items = list(sweeps.items())
        figure = make_subplots(
            rows=1,
            cols=len(swept_items),
            shared_yaxes=True,
            horizontal_spacing=0.05,
            subplot_titles=[f"{sweep.plugin_name}: {sweep.param_name}" for _, sweep in swept_items],
        )
        ref_plugins = [plugin for plugin in report_mgr.plugin_order(frame[ui.PLUGIN_COLUMN]) if plugin not in sweeps]
        for col_index, (plugin, sweep) in enumerate(swept_items, start=1):
            sub = frame[frame[ui.PLUGIN_COLUMN] == plugin]
            ordered = sub.assign(_param_value=sub["params"].map(sweep.values_by_params)).sort_values("_param_value", kind="stable")
            x_vals = ordered["_param_value"].to_numpy(dtype=float)
            y_vals = ordered[y_column].to_numpy(dtype=float)
            low_b, high_b = report_mgr.uncertainty_bounds(ordered, metric, uncertainty)
            color = _gui_plugin_color(plugin)
            symbol, dash = report_mgr.series_encoding(col_index - 1, backend="plotly")
            _add_uncertainty_ribbon(
                figure,
                x_vals,
                low_b.to_numpy(dtype=float),
                high_b.to_numpy(dtype=float),
                color,
                RIBBON_ALPHA,
                row=1,
                col=col_index,
                log_y=log_y,
            )
            hover_texts = [_series_hover_text(row, metric, include_attack=include_attack, uncertainty=uncertainty) for row in ordered.to_dict("records")]
            figure.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="lines+markers",
                    line={"color": color, "width": LINE_WIDTH, "dash": dash},
                    marker={
                        "size": LARGE_POINT_SIZE if len(x_vals) <= report_mgr.BAR_LABEL_MAX_ITEMS else SWEEP_POINT_SIZE,
                        "symbol": symbol,
                        "color": color,
                        "line": {"color": _chart_theme().point_border, "width": 1.1},
                    },
                    name=sweep.plugin_name,
                    legendgroup=plugin,
                    customdata=hover_texts,
                    hovertemplate="%{customdata}<extra></extra>",
                ),
                row=1,
                col=col_index,
            )
            x_min, x_max = float(np.min(x_vals)), float(np.max(x_vals))
            for ref_index, ref_plugin in enumerate(ref_plugins):
                ref_color = _gui_plugin_color(ref_plugin)
                ref_sub = frame[frame[ui.PLUGIN_COLUMN] == ref_plugin]
                ref_low, ref_high = report_mgr.uncertainty_bounds(ref_sub, metric, uncertainty)
                symbol_ref, _ = report_mgr.series_encoding(len(swept_items) + ref_index, backend="plotly")
                for row_idx, row in zip(ref_sub.index, ref_sub.to_dict("records")):
                    mean_val = float(row[y_column])
                    _add_reference_line(
                        figure,
                        x_min,
                        x_max,
                        mean_val,
                        ref_low.loc[row_idx],
                        ref_high.loc[row_idx],
                        ref_color,
                        symbol_ref,
                        f"{row[SERIES_COLUMN]} (odniesienie: {ui.format_metric(metric, mean_val)})",
                        _series_hover_text(row, metric, include_attack=include_attack, uncertainty=uncertainty),
                        showlegend=col_index == 1,
                        row=1,
                        col=col_index,
                    )
        figure.update_layout(legend={"orientation": "h", "yanchor": "bottom", "y": 1.08, "xanchor": "left", "x": 0.0})
        return figure, "", True

    return (
        _discrete_points_figure(
            frame,
            metric,
            include_attack=include_attack,
            uncertainty=uncertainty,
            log_y=log_y,
            raw_rows=raw_rows,
        ),
        SERIES_AXIS_TITLE,
        False,
    )


def _discrete_points_figure(
    frame: pd.DataFrame,
    metric: str,
    include_attack: bool = False,
    uncertainty: str = report_mgr.DEFAULT_UNCERTAINTY_MODE,
    log_y: bool = False,
    raw_rows: pd.DataFrame | None = None,
) -> go.Figure:
    """Porównanie dyskretnych algorytmów (dot-and-interval, zero linii łączących i zero LOESS)."""
    y_column = f"{metric}{report_mgr.MEAN_SUFFIX}"
    colors = _gui_variant_colors(frame)
    labels = list(frame[SERIES_COLUMN])
    positions = np.arange(len(labels), dtype=float)
    y_vals = frame[y_column].to_numpy(dtype=float)
    low_b, high_b = report_mgr.uncertainty_bounds(frame, metric, uncertainty)
    low_arr = low_b.to_numpy(dtype=float)
    high_arr = high_b.to_numpy(dtype=float)
    dense = len(labels) > report_mgr.BAR_LABEL_MAX_ITEMS
    hover_texts = [_series_hover_text(row, metric, include_attack=include_attack, uncertainty=uncertainty) for row in frame.to_dict("records")]

    figure = go.Figure()
    if raw_rows is not None and not raw_rows.empty and metric in raw_rows.columns:
        series_map = dict(zip(zip(frame[ui.PLUGIN_COLUMN], frame["params"]), positions))
        for (plugin, params), pos in series_map.items():
            sub_raw = raw_rows[(raw_rows[ui.PLUGIN_COLUMN] == plugin) & (raw_rows["params"] == params)][metric].dropna()
            if sub_raw.empty:
                continue
            label = labels[int(pos)]
            clr = colors[label]
            figure.add_trace(
                go.Box(
                    x=np.full(len(sub_raw), pos, dtype=float),
                    y=sub_raw.to_numpy(dtype=float),
                    boxpoints="all",
                    jitter=0.28,
                    pointpos=0.0,
                    width=0.38,
                    fillcolor=report_mgr.rgba_color(clr, 0.16),
                    line={"color": report_mgr.rgba_color(clr, 0.65), "width": 1.2},
                    marker={"size": 5, "color": report_mgr.rgba_color(clr, 0.65)},
                    name=label,
                    showlegend=False,
                    hoverinfo="y",
                )
            )

    _add_interval_bars(figure, positions, low_arr, high_arr, cap_half_width=0.10, log_y=log_y)

    plugin_ranks = {plugin: idx for idx, plugin in enumerate(report_mgr.plugin_order(frame[ui.PLUGIN_COLUMN]))}
    symbols = [report_mgr.series_encoding(plugin_ranks.get(str(plugin), 0), backend="plotly")[0] for plugin in frame[ui.PLUGIN_COLUMN]]
    point_colors = [colors[label] for label in labels]
    figure.add_trace(
        go.Scatter(
            x=positions,
            y=y_vals,
            mode="markers",
            marker={
                "size": LARGE_POINT_SIZE if not dense else SWEEP_POINT_SIZE,
                "symbol": symbols,
                "color": point_colors,
                "line": {"color": _chart_theme().point_border, "width": 1.4},
            },
            customdata=hover_texts,
            hovertemplate="%{customdata}<extra></extra>",
            showlegend=False,
        )
    )
    if not dense:
        anchor_y = np.where(np.isfinite(high_arr), np.maximum(y_vals, high_arr), y_vals)
        figure.add_trace(
            go.Scatter(
                x=positions,
                y=anchor_y,
                mode="text",
                text=_bar_value_labels(frame[y_column], metric),
                textposition="top center",
                textfont={"size": 12},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    step = max(1, int(np.ceil(len(labels) / report_mgr.BAR_LABEL_MAX_ITEMS)))
    shown_labels = labels[::step]
    figure.update_xaxes(
        tickmode="array",
        tickvals=list(range(0, len(labels), step)),
        ticktext=shown_labels,
        range=[-0.5, max(0.5, len(labels) - 0.5)],
        **_category_tick_angle(shown_labels),
    )
    figure.update_layout(showlegend=False)
    return figure


def _category_tick_angle(labels: Sequence[str]) -> dict[str, int]:
    """Stały kąt etykiet osi kategorii, gdy nie mieszczą się poziomo.

    Plotly obraca je wtedy samoczynnie w prawo, a etykieta ostatniej kategorii wychodzi poza prawy margines
    wykresu i jest ucinana; obrót w lewo kończy każdą etykietę przy jej znaczniku.
    """
    width = sum(len(str(label)) + 2 for label in labels) * DIRECT_LABEL_CHAR_PX * ui.font_scale().chart_scale
    return {"tickangle": BER_MATRIX_TICK_ANGLE} if width > DIRECT_LABEL_PLOT_PX[0] else {}


def _robustness_chart(frame: pd.DataFrame, scenario: report_mgr.Scenario, context: ChartContext) -> None:
    """Odporność znakowania na atak: BER i NCC obok siebie (dot-and-interval na osi kategorycznej, zero LOESS)."""
    attack_variants = list(dict.fromkeys(frame[ATTACK_COLUMN]))
    single_variant = len(attack_variants) == 1
    raw_rows = _robustness_raw_rows(frame, scenario, context) if single_variant else None
    colors = None if single_variant else _gui_variant_colors(frame)
    is_sweep = dense_hidden = False
    for column, metric in zip(st.columns(len(scenario.metrics)), scenario.metrics, strict=True):
        if colors is None:
            figure, x_title, is_sweep = _single_metric_comparison_figure(
                frame, metric, include_attack=True, uncertainty=context.uncertainty, raw_rows=raw_rows
            )
        else:
            figure, dense_hidden = _robustness_multi_attack_figure(frame, metric, colors, uncertainty=context.uncertainty)
            x_title = ATTACK_AXIS_TITLE
        with column:
            _show_chart(
                figure,
                x_title,
                metric,
                f"{context.key}-{metric}",
                thresholds=report_mgr.ATTACKED_BER_THRESHOLDS if metric == BER_METRIC else None,
                zero_floor=metric == BER_METRIC,
                top_padding=True,
                alt=f"{scenario.title} – {report_mgr.METRIC_AXIS_TITLES.get(metric, metric)}",
            )
    if single_variant:
        st.caption(f"Wariant ataku: `{attack_variants[0]}`")
    if _all_single_image(frame):
        st.caption(SINGLE_IMAGE_NOTE)
    elif is_sweep:
        st.caption(
            f"Dokładne łamane punkt-do-punktu w kolejności parametru; pasmo niepewności: {report_mgr.UNCERTAINTY_MODES[context.uncertainty]}."
        )
    elif not (single_variant or dense_hidden):
        st.caption(
            f"Wykres punktowy z przedziałem ({report_mgr.UNCERTAINTY_MODES[context.uncertainty]}, bez linii łączących kategorie); "
            "przebieg ciągły w funkcji parametru dostępny w widoku „Wpływ parametru”."
        )


def _robustness_raw_rows(frame: pd.DataFrame, scenario: report_mgr.Scenario, context: ChartContext) -> pd.DataFrame | None:
    """Obserwacje po obrazach jednego wariantu ataku dla widoku rozkładu (box/strip), gdy użytkownik go włączy."""
    if context.filtered_results is None or scenario.attack is None:
        return None
    raw = context.filtered_results[context.filtered_results["attack"] == scenario.attack]
    if report_mgr.plugin_numeric_sweeps(frame) or raw.empty or _max_count(frame) < report_mgr.DISTRIBUTION_MIN_N:
        return None
    show_distribution = st.toggle(
        "Pokaż rozkład obserwacji (box/strip)",
        value=False,
        key=f"{context.key}-distribution",
        help=f"Dla n ≥ {report_mgr.DISTRIBUTION_MIN_N} obrazów nakłada rozkład pudełkowy i indywidualne obserwacje.",
    )
    return raw if show_distribution else None


def _robustness_sweep_line(
    frame: pd.DataFrame,
    metric: str,
    sweep: report_mgr.DegradationNumericSweep,
    uncertainty: str = report_mgr.DEFAULT_UNCERTAINTY_MODE,
) -> go.Figure:
    """Przebieg jednego parametru liczbowego jednej wtyczki dla 1 wariantu ataku: dokładna łamana punkt-do-punktu."""
    figure, _, _ = _single_metric_comparison_figure(frame, metric, include_attack=True, uncertainty=uncertainty)
    return figure


def _robustness_multi_attack_figure(
    frame: pd.DataFrame,
    metric: str,
    colors: Mapping[str, str],
    uncertainty: str = report_mgr.DEFAULT_UNCERTAINTY_MODE,
) -> tuple[go.Figure, bool]:
    """Wielowariantowa odporność kategoryczna: punkty z przedziałem niepewności per seria (bez LOESS i bez linii)."""
    y_column = f"{metric}{report_mgr.MEAN_SUFFIX}"
    categories = list(dict.fromkeys(frame[ATTACK_COLUMN]))
    index_of = {label: index for index, label in enumerate(categories)}
    series_list = list(colors)
    dense_series = len(series_list) > report_mgr.ROBUSTNESS_DENSE_GROUP_MAX
    show_whiskers = len(frame) <= report_mgr.DEGRADATION_WHISKER_MAX_POINTS and not dense_series
    figure = go.Figure()
    legend_plugins: set[str] = set()
    plugin_ranks = {plugin: idx for idx, plugin in enumerate(report_mgr.plugin_order(frame[ui.PLUGIN_COLUMN]))}
    n_series = max(1, len(series_list))
    offsets = np.linspace(-0.24, 0.24, n_series) if (1 < n_series <= report_mgr.ROBUSTNESS_DENSE_GROUP_MAX) else np.zeros(n_series)

    for series_index, label in enumerate(series_list):
        sub = frame[frame[SERIES_COLUMN] == label]
        if sub.empty:
            continue
        plugin = str(sub[ui.PLUGIN_COLUMN].iloc[0])
        positions = np.array([index_of[str(attack)] + offsets[series_index] for attack in sub[ATTACK_COLUMN]], dtype=float)
        order = np.argsort(positions, kind="stable")
        ordered = sub.iloc[order]
        x_vals = positions[order]
        y_vals = ordered[y_column].to_numpy(dtype=float)
        color = _gui_plugin_color(plugin) if dense_series else colors[label]
        symbol, _ = report_mgr.series_encoding(plugin_ranks.get(plugin, 0) if dense_series else series_index, backend="plotly")
        hover_texts = [_series_hover_text(row, metric, include_attack=True, uncertainty=uncertainty) for row in ordered.to_dict("records")]
        legend_name = ui.plugin_label(plugin) if dense_series else label
        show_legend = (plugin not in legend_plugins) if dense_series else True
        legend_group = plugin if dense_series else label
        legend_plugins.add(plugin)

        if show_whiskers:
            low_b, high_b = report_mgr.uncertainty_bounds(ordered, metric, uncertainty)
            _add_interval_bars(
                figure,
                x_vals,
                low_b.to_numpy(dtype=float),
                high_b.to_numpy(dtype=float),
                report_mgr.rgba_color(color, 0.78),
                cap_half_width=0.05,
            )
        figure.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="markers",
                marker={
                    "size": DENSE_POINT_SIZE if dense_series else 11,
                    "symbol": symbol,
                    "color": color,
                    "line": {"color": _chart_theme().point_border, "width": 1.0},
                },
                name=legend_name,
                legendgroup=legend_group,
                showlegend=show_legend,
                customdata=hover_texts,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )
    figure.update_xaxes(
        tickmode="array",
        tickvals=list(range(len(categories))),
        ticktext=categories,
        range=[-0.45, max(0.45, len(categories) - 0.55)],
    )
    figure.update_layout(
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0, "title": {"text": f"{SERIES_AXIS_TITLE}: "}},
    )
    return figure, not show_whiskers


@dataclass(frozen=True)
class DegradationAxes:
    """Tabela wykresu degradacji (z ``TPR@0.1%FPR``, gdy jest plan FPR) i opcje przełączników osi X i Y."""

    frame: pd.DataFrame
    x_options: tuple[str, ...]
    y_options: tuple[str, ...]
    default_y: str
    x_key: str
    y_key: str


def _degradation_axes(frame: pd.DataFrame, context: ChartContext) -> DegradationAxes | None:
    """Opcje osi wykresu degradacji; ``None``, gdy brak ``attack_psnr`` i ``attack_ssim``."""
    work_frame = frame
    has_tpr = False
    if context.fpr_tables is not None and not context.fpr_tables.tpr.empty:
        work_frame = report_mgr.degradation_with_tpr(frame, context.fpr_tables.tpr)
        has_tpr = report_mgr.has_values(work_frame, f"{report_mgr.TPR_AT_FPR_METRIC}{report_mgr.MEAN_SUFFIX}")
    x_options = tuple(
        metric
        for metric in report_mgr.DEGRADATION_QUALITY_METRICS
        if report_mgr.has_values(work_frame, f"{metric}{report_mgr.MEAN_SUFFIX}")
    )
    if not x_options:
        return None
    y_options = (*ROBUSTNESS_METRICS, report_mgr.TPR_AT_FPR_METRIC) if has_tpr else tuple(ROBUSTNESS_METRICS)
    return DegradationAxes(
        frame=work_frame,
        x_options=x_options,
        y_options=y_options,
        default_y=context.metric if context.metric in y_options else y_options[0],
        x_key=f"{context.key}-deg-x",
        y_key=ui.options_key(f"{context.key}-deg-y", y_options),
    )


def _active_degradation_axes(axes: DegradationAxes) -> tuple[str, str]:
    """Osie X i Y wybrane przełącznikami kafelka (stan z poprzedniego przebiegu), domyślnie pierwsza jakość i metryka okna."""
    x_metric = st.session_state.get(axes.x_key)
    y_metric = st.session_state.get(axes.y_key)
    return (
        x_metric if x_metric in axes.x_options else axes.x_options[0],
        y_metric if y_metric in axes.y_options else axes.default_y,
    )


def _degradation_chart(frame: pd.DataFrame, scenario: report_mgr.Scenario, context: ChartContext) -> None:
    """WAVES Odporność a degradacja: przełączniki osi X (PSNR/SSIM) i Y (BER/NCC/TPR@0.1%FPR), dokładne łamane i tabela siły ataku."""
    axes = _degradation_axes(frame, context)
    if axes is None:
        st.caption("Brak danych jakości obrazu po ataku (attack_psnr / attack_ssim).")
        return
    work_frame = axes.frame
    x_options, y_options, default_y = list(axes.x_options), list(axes.y_options), axes.default_y

    x_col, y_col = st.columns(2)
    with x_col:
        if len(x_options) > 1:
            x_metric = (
                st.segmented_control(
                    "Oś X (degradacja obrazu)",
                    x_options,
                    format_func=lambda m: report_mgr.METRIC_AXIS_TITLES.get(m, m),
                    default=x_options[0],
                    required=True,
                    key=axes.x_key,
                )
                or x_options[0]
            )
        else:
            x_metric = x_options[0]
    with y_col:
        y_metric = (
            st.segmented_control(
                "Oś Y (odporność WAVES)",
                y_options,
                format_func=lambda m: report_mgr.METRIC_AXIS_TITLES.get(m, m),
                default=default_y,
                required=True,
                key=axes.y_key,
            )
            or default_y
        )

    groups = report_mgr.degradation_groups(work_frame)
    if not groups:
        return
    series_colors = _gui_variant_colors(work_frame)
    symbols = {
        attack: ATTACK_SYMBOLS[index % len(ATTACK_SYMBOLS)] for index, attack in enumerate(report_mgr.attack_names(work_frame))
    }
    columns = st.columns(len(groups)) if len(groups) > 1 else [st.container()]
    for index, (column, (group_title, group_frame)) in enumerate(zip(columns, groups, strict=True)):
        with column:
            if len(groups) > 1:
                st.caption(f"**{group_title}**")
            figure = _degradation_series_figure(
                group_frame,
                x_metric,
                y_metric,
                series_colors,
                symbols,
                uncertainty=context.uncertainty,
            )
            attacked_only = report_mgr.ATTACKED_BER_THRESHOLDS if y_metric == BER_METRIC else ()
            _show_chart(
                figure,
                report_mgr.METRIC_AXIS_TITLES[x_metric],
                y_metric if y_metric != report_mgr.TPR_AT_FPR_METRIC else None,
                f"{context.key}-{index}",
                y_title=report_mgr.METRIC_AXIS_TITLES[y_metric],
                thresholds=attacked_only if y_metric == BER_METRIC else (),
                height=DEGRADATION_SWEEP_HEIGHT,
                zero_floor=y_metric == BER_METRIC,
                alt=f"Odporność ({report_mgr.METRIC_AXIS_TITLES[y_metric]}) względem {report_mgr.METRIC_AXIS_TITLES[x_metric]} – {group_title}",
            )

    strength_table = report_mgr.attack_strength_table(work_frame, x_metric=x_metric)
    if not strength_table.empty:
        metric_short = "PSNR" if x_metric == "attack_psnr" else "SSIM"
        st.markdown(f"**Tabela siły ataku ({metric_short}@BER={metrics.BER_MAX_ATTACKED:.2f})**")
        st.dataframe(strength_table, hide_index=True, alt="Siła ataku potrzebna do osiągnięcia progu BER")

    if _all_single_image(work_frame):
        st.caption(SINGLE_IMAGE_NOTE)
    note = report_mgr.geometric_note(work_frame["attack"])
    if note:
        st.caption(note)


def _degradation_series_figure(
    frame: pd.DataFrame,
    x_metric: str,
    y_metric: str,
    colors: Mapping[str, str],
    symbols: Mapping[str, str],
    uncertainty: str = report_mgr.DEFAULT_UNCERTAINTY_MODE,
) -> go.Figure:
    """Panel degradacji WAVES: łamane punkt-do-punktu wyłącznie w kolejności parametru siły ataku (bez LOESS).

    Legenda algorytmów stoi poziomo nad obszarem danych, a klucz znaczników ataków (``ATTACK_MARKER_LEGEND``)
    pionowo po prawej stronie, więc żadna z nich nie dzieli miejsca z tytułem osi X; klucz nie przełącza śladów.
    """
    x_column = f"{x_metric}{report_mgr.MEAN_SUFFIX}"
    y_column = f"{y_metric}{report_mgr.MEAN_SUFFIX}"
    figure = go.Figure()
    compact_legend = len(colors) > report_mgr.BAR_LABEL_MAX_ITEMS
    show_whiskers = len(frame) <= report_mgr.DEGRADATION_WHISKER_MAX_POINTS and y_metric != report_mgr.TPR_AT_FPR_METRIC
    legend_shown: set[str] = set()
    series_order = list(dict.fromkeys(frame[ui.PLUGIN_COLUMN] if compact_legend else frame[SERIES_COLUMN]))
    series_rank = {item: idx for idx, item in enumerate(series_order)}
    group_cols = [ui.PLUGIN_COLUMN, "attack"] if compact_legend else [SERIES_COLUMN, "attack"]

    for (group_key, attack), points in frame.groupby(group_cols, sort=False):
        valid_points = points.dropna(subset=[x_column, y_column])
        if valid_points.empty:
            continue
        sweep = report_mgr.attack_strength_param(valid_points)
        if sweep is not None:
            param_name, param_vals = sweep
            ordered = valid_points.assign(_attack_param=param_vals).sort_values("_attack_param", kind="stable")
            mode = "lines+markers"
        else:
            ordered = valid_points
            mode = "markers"
        x_vals = ordered[x_column].to_numpy(dtype=float)
        y_vals = ordered[y_column].to_numpy(dtype=float)
        color = _gui_plugin_color(str(group_key)) if compact_legend else colors[str(group_key)]
        display_name = ui.plugin_label(str(group_key)) if compact_legend else str(group_key)
        _, dash = report_mgr.series_encoding(series_rank.get(group_key, 0), backend="plotly")
        hover_texts = [
            _degradation_hover_text(row, x_metric, y_metric, uncertainty=uncertainty) for row in ordered.to_dict("records")
        ]
        if show_whiskers:
            low_b, high_b = report_mgr.uncertainty_bounds(ordered, y_metric, uncertainty)
            _add_interval_bars(
                figure,
                x_vals,
                low_b.to_numpy(dtype=float),
                high_b.to_numpy(dtype=float),
                report_mgr.rgba_color(color, 0.72),
                cap_half_width=0.0,
            )
        figure.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode=mode,
                line={"color": color, "width": 2.0, "dash": dash},
                marker={
                    "symbol": symbols[str(attack)],
                    "color": color,
                    "size": 11 if show_whiskers else 9,
                    "line": {"color": _chart_theme().point_border, "width": 1.0},
                },
                name=display_name,
                legendgroup=display_name,
                showlegend=display_name not in legend_shown,
                customdata=hover_texts,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )
        legend_shown.add(display_name)
    for attack in report_mgr.attack_names(frame):
        figure.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"symbol": symbols[attack], "color": _chart_theme().legend_marker, "size": 10},
                name=attack,
                legend=ATTACK_MARKER_LEGEND,
            )
        )
    figure.update_layout(
        {
            "legend": {
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "left",
                "x": 0.0,
                "title": {"text": f"{SERIES_AXIS_TITLE}: "},
            },
            ATTACK_MARKER_LEGEND: {
                "orientation": "v",
                "yanchor": "top",
                "y": 1.0,
                "xanchor": "left",
                "x": 1.02,
                "title": {"text": ATTACK_LEGEND_TITLE},
                "itemclick": False,
                "itemdoubleclick": False,
            },
        }
    )
    return figure


def _tradeoff_chart(frame: pd.DataFrame, scenario: report_mgr.Scenario, context: ChartContext) -> None:
    """Kompromis PSNR vs BER z filtrem podrodzin, dokładnymi łamanymi (bez LOESS) i empiryczną frontierą Pareto."""
    quality_metric, robustness_metric = scenario.metrics
    x_column = f"{quality_metric}{report_mgr.MEAN_SUFFIX}"
    y_column = f"{robustness_metric}{report_mgr.MEAN_SUFFIX}"

    if context.filtered_results is not None:
        available_subfamilies = report_mgr.available_attack_subfamilies(context.filtered_results)
    else:
        available_subfamilies = []

    if available_subfamilies:
        default_subfamilies = [
            sf for sf in (report_mgr.SUBFAMILY_CLASSICAL_ALL, report_mgr.SUBFAMILY_DL) if sf in available_subfamilies
        ] or [available_subfamilies[0]]
        selected_subfamilies = st.pills(
            "Podrodziny ataków",
            available_subfamilies,
            default=default_subfamilies,
            format_func=report_mgr.ATTACK_SUBFAMILIES.get,
            selection_mode="multi",
            key=ui.options_key(f"{context.key}-subfamilies", tuple(available_subfamilies)),
            help="Równo ważony średni BER w obrębie wybranych podrodzin ataków (każda podrodzina to osobna seria).",
        )
        if not selected_subfamilies:
            st.info("Zaznacz co najmniej jedną podrodzinę ataków, aby wyświetlić wykres kompromisu.")
            return
        subfamily_table = report_mgr.tradeoff_subfamily_table(context.filtered_results, selected_subfamilies)
        subfamily_table = subfamily_table.assign(
            **{
                SERIES_COLUMN: subfamily_table[report_mgr.PLUGIN_LABEL_COLUMN],
                PLUGIN_NAME_COLUMN: ui.plugin_labels(subfamily_table[ui.PLUGIN_COLUMN]),
            }
        )
    else:
        families = report_mgr.tradeoff_families(frame)
        subfamily_table = families.assign(
            **{
                report_mgr.SUBFAMILY_COLUMN: families[report_mgr.FAMILY_COLUMN].map(
                    {
                        "classical": report_mgr.SUBFAMILY_CLASSICAL_ALL,
                        "dl": report_mgr.SUBFAMILY_DL,
                    }
                ),
                report_mgr.SUBFAMILY_LABEL_COLUMN: families[report_mgr.FAMILY_LABEL_COLUMN],
            }
        )

    if subfamily_table.empty:
        st.caption("Brak danych dla wybranych podrodzin ataków.")
        return

    sweeps = report_mgr.plugin_numeric_sweeps(subfamily_table)
    figure = go.Figure()
    direct_labels: list[DirectLabel] = []
    pareto_shown = False
    ribbon_shown = False

    for (plugin, subfamily), points in subfamily_table.groupby([ui.PLUGIN_COLUMN, report_mgr.SUBFAMILY_COLUMN], sort=False):
        plugin_key = str(plugin)
        subfamily_key = str(subfamily)
        subfamily_label = str(points[report_mgr.SUBFAMILY_LABEL_COLUMN].iloc[0])
        series_name = f"{ui.plugin_label(plugin_key)} · {subfamily_label}"
        color = _gui_plugin_color(plugin_key)
        symbol, dash = SUBFAMILY_ENCODINGS.get(subfamily_key, ("circle", "solid"))
        if plugin_key in sweeps:
            ordered = points.assign(_param=points["params"].map(sweeps[plugin_key].values_by_params)).sort_values("_param", kind="stable")
        else:
            ordered = points.sort_values(x_column, kind="stable")
        x_vals = ordered[x_column].to_numpy(dtype=float)
        y_vals = ordered[y_column].to_numpy(dtype=float)
        hover_texts = [
            _tradeoff_hover_text(row, quality_metric, robustness_metric, uncertainty=context.uncertainty)
            for row in ordered.to_dict("records")
        ]
        dense = len(ordered) > report_mgr.TRADEOFF_ANNOTATE_MAX
        y_low, y_high = report_mgr.uncertainty_bounds(ordered, robustness_metric, context.uncertainty)
        x_low, x_high = report_mgr.uncertainty_bounds(ordered, quality_metric, context.uncertainty)

        if len(ordered) >= 2:
            _add_uncertainty_ribbon(figure, x_vals, y_low.to_numpy(dtype=float), y_high.to_numpy(dtype=float), color, RIBBON_ALPHA)
            ribbon_shown = True
            mode = "lines+markers"
        else:
            mode = "markers"
            _add_interval_bars(
                figure,
                x_vals,
                y_low.to_numpy(dtype=float),
                y_high.to_numpy(dtype=float),
                report_mgr.rgba_color(color, 0.75),
                cap_half_width=0.0,
            )
            _add_horizontal_interval_bars(
                figure,
                y_vals,
                x_low.to_numpy(dtype=float),
                x_high.to_numpy(dtype=float),
                report_mgr.rgba_color(color, 0.75),
            )

        figure.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode=mode,
                line={"color": color, "width": LINE_WIDTH, "dash": dash},
                marker={
                    "size": SWEEP_POINT_SIZE if dense else LARGE_POINT_SIZE,
                    "symbol": symbol,
                    "color": color,
                    "line": {"color": _chart_theme().reference_border if len(ordered) == 1 else _chart_theme().point_border, "width": 1.5 if len(ordered) == 1 else 1.1},
                },
                name=series_name,
                legendgroup=series_name,
                customdata=hover_texts,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )
        if len(ordered) == 1:
            y_val = float(y_vals[0])
            direct_labels.append(
                DirectLabel(
                    text=str(ordered[SERIES_COLUMN].iloc[0]),
                    x=float(x_vals[0]),
                    y=y_val,
                    low=min(y_val, float(y_low.iloc[0])) if np.isfinite(y_low.iloc[0]) else y_val,
                    high=max(y_val, float(y_high.iloc[0])) if np.isfinite(y_high.iloc[0]) else y_val,
                )
            )

    # Empiryczna frontiera Pareto (wyższy PSNR, niższy BER) osobno dla każdej wybranej podrodziny.
    for subfamily_key, sub_df in subfamily_table.groupby(report_mgr.SUBFAMILY_COLUMN, sort=False):
        if len(sub_df) < 2:
            continue
        frontier = report_mgr.pareto_frontier(sub_df, x_column, y_column)
        if frontier.empty:
            continue
        pareto_shown = True
        sf_label = str(sub_df[report_mgr.SUBFAMILY_LABEL_COLUMN].iloc[0])
        fx = frontier[x_column].to_numpy(dtype=float)
        fy = frontier[y_column].to_numpy(dtype=float)
        pareto_hover = [
            f"<b>Frontiera Pareto ({sf_label})</b><br>{row[SERIES_COLUMN]}<br>"
            f"PSNR: {ui.format_metric(quality_metric, row[x_column])} dB · BER: {ui.format_metric(robustness_metric, row[y_column])}"
            for row in frontier.to_dict("records")
        ]
        figure.add_trace(
            go.Scatter(
                x=fx,
                y=fy,
                mode="lines+markers" if len(frontier) >= 2 else "markers",
                line={"color": _chart_theme().pareto, "width": 1.8, "dash": "dot", "shape": "vh"},
                marker={"size": 17, "symbol": "circle-open", "color": _chart_theme().pareto, "line": {"color": _chart_theme().pareto, "width": 2.2}},
                name=f"Frontiera Pareto ({sf_label})",
                customdata=pareto_hover,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

    if direct_labels:
        _add_direct_labels(
            figure,
            direct_labels,
            subfamily_table[x_column].to_numpy(dtype=float),
            subfamily_table[y_column].to_numpy(dtype=float),
            y_references=(0.0, metrics.RANDOM_GUESS_BER) if robustness_metric == BER_METRIC else (),
            reference_labels=_tradeoff_reference_labels(robustness_metric),
            x_references=(report_mgr.METRIC_THRESHOLDS[quality_metric][0].value,),
        )

    figure.update_layout(
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0, "title": {"text": f"{SUBFAMILY_LEGEND_TITLE}: "}},
    )
    psnr_threshold = report_mgr.METRIC_THRESHOLDS[quality_metric][0]
    figure.add_vline(
        x=psnr_threshold.value,
        line_dash=THRESHOLD_LINE_DASH,
        line_color=THRESHOLD_LINE_COLOR,
        annotation_text=psnr_threshold.label,
        # Górny narożnik zajmuje etykieta linii odczytu losowego BER = 0.5.
        annotation_position="bottom right",
    )
    _show_chart(
        figure,
        report_mgr.METRIC_AXIS_TITLES[quality_metric],
        robustness_metric,
        context.key,
        thresholds=report_mgr.ATTACKED_BER_THRESHOLDS,
        height=CHART_HEIGHT + LEGEND_ROW_HEIGHT * math.ceil(_legend_entry_count(figure) / LEGEND_ENTRIES_PER_ROW),
        zero_floor=True,
        top_padding=True,
        alt="Kompromis niewidoczność (PSNR) a odporność (średni BER) z empiryczną frontierą Pareto",
    )
    notes: list[str] = []
    if _all_single_image(subfamily_table):
        notes.append(SINGLE_IMAGE_NOTE)
    else:
        notes.append(f"Niepewność po obrazach: {report_mgr.UNCERTAINTY_MODES[context.uncertainty]}.")
        if ribbon_shown:
            notes.append(TRADEOFF_RIBBON_NOTE)
    if pareto_shown:
        notes.append("Turkusowy obrys i linia schodkowa: empiryczna frontiera Pareto (wyższy PSNR, niższy BER).")
    st.caption(" ".join(notes))


def _tradeoff_reference_labels(robustness_metric: str) -> list[tuple[float, str]]:
    """Etykiety linii progów wykresu kompromisu ``(wartość, tekst)``, jak rysuje je ``_show_chart``."""
    labels = [(threshold.value, threshold.label) for threshold in report_mgr.ATTACKED_BER_THRESHOLDS]
    if robustness_metric == BER_METRIC:
        labels.append((metrics.RANDOM_GUESS_BER, report_mgr.RANDOM_GUESS_LABEL))
    return labels


class DirectLabel(NamedTuple):
    """Etykieta bezpośrednia serii jednopunktowej: tekst, punkt i granice wąsa osi Y."""

    text: str
    x: float
    y: float
    low: float
    high: float


LabelBox = tuple[float, float, float, float]


def _add_direct_labels(
    figure: go.Figure,
    labels: Sequence[DirectLabel],
    x_values: np.ndarray,
    y_values: np.ndarray,
    y_references: Sequence[float] = (),
    reference_labels: Sequence[tuple[float, str]] = (),
    x_references: Sequence[float] = (),
) -> None:
    """Etykiety serii jednopunktowych: jedna na wariant i zachłanny wybór położenia bez nakładania (jak PDF).

    Wariant ma ten sam PSNR osadzenia w każdej podrodzinie ataków, więc jego etykieta stoi raz – nad najwyższym
    punktem. ``y_references`` – wartości rozszerzające oś Y (progi, odczyt losowy BER); ``reference_labels`` –
    etykiety linii progów ``(wartość, tekst)`` w lewym górnym narożniku linii, które etykiety wariantów omijają;
    ``x_references`` – wartości rozszerzające oś X (pionowa linia progu PSNR).
    """
    unique = _unique_direct_labels(labels)
    axis_x = np.append(x_values, np.asarray(x_references, dtype=float))
    x_scale = DIRECT_LABEL_PLOT_PX[0] / _axis_span(axis_x)
    y_scale = DIRECT_LABEL_PLOT_PX[1] / _axis_span(np.append(y_values, np.asarray(y_references, dtype=float)))
    half_marker = LARGE_POINT_SIZE / 2.0
    placed: list[LabelBox] = [
        (x * x_scale - half_marker, y * y_scale - half_marker, x * x_scale + half_marker, y * y_scale + half_marker)
        for x, y in zip(x_values, y_values)
        if np.isfinite(x) and np.isfinite(y)
    ]
    finite_x = axis_x[np.isfinite(axis_x)]
    if finite_x.size:
        axis_left = (float(finite_x.min()) - float(np.ptp(finite_x)) * DIRECT_LABEL_AXIS_PADDING) * x_scale
        scale = ui.font_scale().chart_scale
        for value, text in reference_labels:
            bottom = value * y_scale + DIRECT_LABEL_GAP_PX / 2.0
            placed.append(
                (axis_left, bottom, axis_left + len(text) * DIRECT_LABEL_CHAR_PX * scale, bottom + DIRECT_LABEL_HEIGHT_PX * scale)
            )
    anchors_y: list[float] = []
    positions: list[str] = []
    for label in unique:
        position, box = _free_label_position(label, x_scale, y_scale, placed)
        placed.append(box)
        positions.append(position)
        anchors_y.append({"top center": label.high, "bottom center": label.low}.get(position, label.y))
    figure.add_trace(
        go.Scatter(
            x=[label.x for label in unique],
            y=anchors_y,
            mode="text",
            text=[label.text for label in unique],
            textposition=positions,
            textfont={"size": DIRECT_LABEL_FONT_SIZE},
            hoverinfo="skip",
            showlegend=False,
        )
    )


def _unique_direct_labels(labels: Sequence[DirectLabel]) -> list[DirectLabel]:
    """Jedna etykieta na tekst wariantu – przy punkcie o najwyższym górnym końcu wąsa."""
    kept: dict[str, DirectLabel] = {}
    for label in labels:
        current = kept.get(label.text)
        if current is None or label.high > current.high:
            kept[label.text] = label
    return list(kept.values())


def _axis_span(values: np.ndarray) -> float:
    """Rozpiętość osi z marginesem ``DIRECT_LABEL_AXIS_PADDING`` po obu stronach (1.0 bez wartości skończonych)."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    return max(float(np.ptp(finite)) * (1.0 + 2.0 * DIRECT_LABEL_AXIS_PADDING), 1e-9)


def _free_label_position(
    label: DirectLabel, x_scale: float, y_scale: float, placed: Sequence[LabelBox]
) -> tuple[str, LabelBox]:
    """Pierwsze położenie z ``DIRECT_LABEL_POSITIONS`` bez kolizji, a bez takiego – położenie o najmniejszej kolizji."""
    candidates = [(position, _label_box(label, position, x_scale, y_scale)) for position in DIRECT_LABEL_POSITIONS]
    for position, box in candidates:
        if all(_overlap_area(box, other) == 0.0 for other in placed):
            return position, box
    return min(candidates, key=lambda candidate: sum(_overlap_area(candidate[1], other) for other in placed))


def _label_box(label: DirectLabel, position: str, x_scale: float, y_scale: float) -> LabelBox:
    """Szacunkowy prostokąt etykiety w pikselach obszaru wykresu dla położenia ``textposition`` Plotly."""
    # Plotly nie udostępnia wymiarów tekstu po stronie serwera, a szerokość wykresu zależy od kolumny Streamlit,
    # więc prostokąt wynika ze średniej szerokości znaku i szacunkowego obszaru ``DIRECT_LABEL_PLOT_PX``.
    factor = ui.font_scale().chart_scale
    width = len(label.text) * DIRECT_LABEL_CHAR_PX * factor
    height = DIRECT_LABEL_HEIGHT_PX * factor
    gap = DIRECT_LABEL_GAP_PX
    center_x = label.x * x_scale
    if position == "top center":
        base = label.high * y_scale
        return (center_x - width / 2.0, base + gap, center_x + width / 2.0, base + gap + height)
    if position == "bottom center":
        base = label.low * y_scale
        return (center_x - width / 2.0, base - gap - height, center_x + width / 2.0, base - gap)
    center_y = label.y * y_scale
    if position == "middle right":
        return (center_x + gap, center_y - height / 2.0, center_x + gap + width, center_y + height / 2.0)
    return (center_x - gap - width, center_y - height / 2.0, center_x - gap, center_y + height / 2.0)


def _overlap_area(first: LabelBox, second: LabelBox) -> float:
    """Pole części wspólnej dwóch prostokątów ``(x0, y0, x1, y1)``."""
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    return max(0.0, width) * max(0.0, height)


def _attack_param_chart(frame: pd.DataFrame, scenario: report_mgr.Scenario, context: ChartContext) -> None:
    """Przebieg parametru ataku: wspólny wykres wieloalgorytmiczny (BER i NCC) albo szczegóły per wtyczka (metryka + PSNR po ataku)."""
    axis_title = ui.attack_param_texts(str(scenario.attack), str(scenario.param))[0]
    if scenario.plugin is None:
        ber_column, ncc_column = st.columns(2)
        dense_hidden = False
        with ber_column:
            fig_ber, hidden_ber = _series_line(frame, BER_METRIC, axis_title, uncertainty=context.uncertainty)
            dense_hidden = dense_hidden or hidden_ber
            _show_chart(
                fig_ber,
                axis_title,
                BER_METRIC,
                f"{context.key}-overview-ber",
                thresholds=report_mgr.ATTACKED_BER_THRESHOLDS,
                zero_floor=True,
                alt=f"BER wszystkich algorytmów w funkcji {axis_title}",
            )
        with ncc_column:
            fig_ncc, hidden_ncc = _series_line(frame, "ncc", axis_title, uncertainty=context.uncertainty)
            dense_hidden = dense_hidden or hidden_ncc
            _show_chart(
                fig_ncc,
                axis_title,
                "ncc",
                f"{context.key}-overview-ncc",
                alt=f"NCC wszystkich algorytmów w funkcji {axis_title}",
            )
        _sweep_caption(frame, context.uncertainty, dense_hidden)
        return

    robustness_column, quality_column = st.columns(2)
    thresholds = report_mgr.ATTACKED_BER_THRESHOLDS if context.metric == BER_METRIC else None
    dense_hidden = False
    with robustness_column:
        fig_rob, hidden_rob = _series_line(frame, context.metric, axis_title, uncertainty=context.uncertainty)
        dense_hidden = dense_hidden or hidden_rob
        _show_chart(
            fig_rob,
            axis_title,
            context.metric,
            f"{context.key}-robustness",
            thresholds=thresholds,
            zero_floor=context.metric == BER_METRIC,
            alt=f"{report_mgr.METRIC_AXIS_TITLES.get(context.metric, context.metric)} w funkcji {axis_title}",
        )
    with quality_column:
        if report_mgr.has_values(frame, f"{ATTACK_QUALITY_METRIC}{report_mgr.MEAN_SUFFIX}"):
            fig_qual, hidden_qual = _series_line(frame, ATTACK_QUALITY_METRIC, axis_title, uncertainty=context.uncertainty)
            dense_hidden = dense_hidden or hidden_qual
            _show_chart(
                fig_qual,
                axis_title,
                ATTACK_QUALITY_METRIC,
                f"{context.key}-attack-quality",
                alt=f"PSNR po ataku w funkcji {axis_title}",
            )
        else:
            st.caption(
                "Sesja nie zawiera jakości obrazu po ataku (PSNR po ataku)."
            )
    _sweep_caption(frame, context.uncertainty, dense_hidden)


def _sweep_caption(frame: pd.DataFrame, uncertainty: str, dense_hidden: bool) -> None:
    if _all_single_image(frame):
        st.caption(f"Dokładne łamane punkt-do-punktu w kolejności parametru. {SINGLE_IMAGE_NOTE}")
    elif dense_hidden:
        st.caption("Dokładne łamane punkt-do-punktu w kolejności parametru.")
    else:
        st.caption(
            f"Dokładne łamane punkt-do-punktu w kolejności parametru; niepewność: {report_mgr.UNCERTAINTY_MODES[uncertainty]}."
        )


def _plugin_param_chart(frame: pd.DataFrame, scenario: report_mgr.Scenario, context: ChartContext) -> None:
    """PSNR i SSIM (``none``) oraz BER i NCC (warianty ataku) w funkcji parametru: dokładne łamane + linie referencyjne."""
    axis_title = ui.plugin_param_title(str(scenario.plugin), str(scenario.param))
    unattacked = frame[frame["attack"] == metrics.NO_ATTACK]
    plugin_key = str(scenario.plugin)
    plugin_clr = _gui_plugin_color(plugin_key)
    numeric_values = all(
        isinstance(value, int | float) and not isinstance(value, bool) for value in frame[report_mgr.VALUE_COLUMN].unique()
    )
    n_values = frame[report_mgr.VALUE_COLUMN].nunique()
    dense_points = n_values > report_mgr.DENSE_WHISKER_MAX

    ref_table = (
        report_mgr.plugin_param_references(context.filtered_results, scenario)
        if context.filtered_results is not None
        else pd.DataFrame()
    )
    ref_frame = (
        _chart_frame(ref_table, report_mgr.series_labels(context.filtered_results))
        if not ref_table.empty and context.filtered_results is not None
        else pd.DataFrame()
    )

    x_bounds: tuple[float, float] | None = None
    if numeric_values and not frame.empty:
        num_x = pd.to_numeric(frame[report_mgr.VALUE_COLUMN], errors="coerce").dropna()
        if not num_x.empty:
            x_bounds = (float(num_x.min()), float(num_x.max()))

    for column, metric in zip(st.columns(2), report_mgr.PLUGIN_SWEEP_QUALITY_METRICS, strict=True):
        ordered = unattacked.sort_values(report_mgr.VALUE_COLUMN, kind="stable")
        y_col = f"{metric}{report_mgr.MEAN_SUFFIX}"
        hover_texts = [_series_hover_text(row, metric, uncertainty=context.uncertainty) for row in ordered.to_dict("records")]
        figure = go.Figure()
        if numeric_values and not ordered.empty:
            x_vals = ordered[report_mgr.VALUE_COLUMN].to_numpy(dtype=float)
            y_vals = ordered[y_col].to_numpy(dtype=float)
            low_b, high_b = report_mgr.uncertainty_bounds(ordered, metric, context.uncertainty)
            _add_uncertainty_ribbon(figure, x_vals, low_b.to_numpy(dtype=float), high_b.to_numpy(dtype=float), plugin_clr, RIBBON_ALPHA)
            figure.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="lines+markers",
                    line={"color": plugin_clr, "width": LINE_WIDTH, "dash": "solid"},
                    marker={
                        "size": SWEEP_POINT_SIZE if dense_points else LARGE_POINT_SIZE,
                        "symbol": "circle",
                        "color": plugin_clr,
                        "line": {"color": _chart_theme().point_border, "width": 1.0},
                    },
                    name=ui.plugin_label(plugin_key),
                    showlegend=not ref_frame.empty,
                    customdata=hover_texts,
                    hovertemplate="%{customdata}<extra></extra>",
                )
            )
            if x_bounds is not None and not ref_frame.empty:
                ref_none = ref_frame[ref_frame["attack"] == metrics.NO_ATTACK]
                r_low, r_high = report_mgr.uncertainty_bounds(ref_none, metric, context.uncertainty)
                for ref_idx, (row_idx, row) in enumerate(zip(ref_none.index, ref_none.to_dict("records")), start=1):
                    r_plugin = str(row[ui.PLUGIN_COLUMN])
                    r_color = _gui_plugin_color(r_plugin)
                    r_symbol, _ = report_mgr.series_encoding(ref_idx, backend="plotly")
                    mean_val = float(row[y_col])
                    _add_reference_line(
                        figure,
                        x_bounds[0],
                        x_bounds[1],
                        mean_val,
                        r_low.loc[row_idx],
                        r_high.loc[row_idx],
                        r_color,
                        r_symbol,
                        f"{row[SERIES_COLUMN]} (odniesienie: {ui.format_metric(metric, mean_val)})",
                        _series_hover_text(row, metric, uncertainty=context.uncertainty),
                        direct_label=f"{row[SERIES_COLUMN]}: {ui.format_metric(metric, mean_val)}",
                    )
        else:
            x_cat = ordered[report_mgr.VALUE_COLUMN].astype(str)
            figure.add_trace(
                go.Scatter(
                    x=x_cat,
                    y=ordered[y_col],
                    mode="lines+markers",
                    line={"color": plugin_clr, "width": LINE_WIDTH},
                    marker={"size": LARGE_POINT_SIZE, "color": plugin_clr, "line": {"color": _chart_theme().point_border, "width": 1.1}},
                    name=ui.plugin_label(plugin_key),
                    customdata=hover_texts,
                    hovertemplate="%{customdata}<extra></extra>",
                )
            )
        figure.update_layout(
            showlegend=not ref_frame.empty,
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        )
        with column:
            _show_chart(
                figure,
                axis_title,
                metric,
                f"{context.key}-{metric}",
                alt=f"{report_mgr.METRIC_AXIS_TITLES.get(metric, metric)} w funkcji {axis_title}",
            )

    attack_variants = list(dict.fromkeys(frame[ATTACK_COLUMN]))
    show_multi_whiskers = not (dense_points and len(attack_variants) > 2)

    for column, metric in zip(st.columns(2), report_mgr.PLUGIN_SWEEP_ROBUSTNESS_METRICS, strict=True):
        y_col = f"{metric}{report_mgr.MEAN_SUFFIX}"
        figure = go.Figure()
        for index, attack_variant in enumerate(attack_variants):
            sub = frame[frame[ATTACK_COLUMN] == attack_variant].sort_values(report_mgr.VALUE_COLUMN, kind="stable")
            if sub.empty:
                continue
            color = _chart_theme().plugin_palette[index % len(_chart_theme().plugin_palette)]
            symbol, dash = report_mgr.series_encoding(index, backend="plotly")
            hover_texts = [_series_hover_text(row, metric, include_attack=True, uncertainty=context.uncertainty) for row in sub.to_dict("records")]
            if numeric_values:
                x_vals = sub[report_mgr.VALUE_COLUMN].to_numpy(dtype=float)
                y_vals = sub[y_col].to_numpy(dtype=float)
                low_b, high_b = report_mgr.uncertainty_bounds(sub, metric, context.uncertainty)
                if len(attack_variants) <= 2 and dense_points:
                    _add_uncertainty_ribbon(figure, x_vals, low_b.to_numpy(dtype=float), high_b.to_numpy(dtype=float), color, RIBBON_ALPHA)
                elif show_multi_whiskers and not dense_points:
                    _add_interval_bars(
                        figure,
                        x_vals,
                        low_b.to_numpy(dtype=float),
                        high_b.to_numpy(dtype=float),
                        report_mgr.rgba_color(color, 0.7),
                        cap_half_width=0.0,
                    )
                figure.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=y_vals,
                        mode="lines+markers",
                        line={"color": color, "width": LINE_WIDTH, "dash": dash},
                        marker={
                            "size": DENSE_POINT_SIZE if dense_points else 10,
                            "symbol": symbol,
                            "color": color,
                            "line": {"color": _chart_theme().point_border, "width": 0.9},
                        },
                        name=attack_variant,
                        legendgroup=attack_variant,
                        customdata=hover_texts,
                        hovertemplate="%{customdata}<extra></extra>",
                    )
                )
            else:
                figure.add_trace(
                    go.Scatter(
                        x=sub[report_mgr.VALUE_COLUMN].astype(str),
                        y=sub[y_col],
                        mode="lines+markers",
                        line={"color": color, "width": LINE_WIDTH, "dash": dash},
                        marker={"size": 10, "symbol": symbol, "color": color, "line": {"color": _chart_theme().point_border, "width": 1.0}},
                        name=attack_variant,
                        customdata=hover_texts,
                        hovertemplate="%{customdata}<extra></extra>",
                    )
                )
        # Stałe wtyczki referencyjne jako poziome linie referencyjne (dla ≤ 3 ataków per atak, inaczej średnia po atakach).
        if x_bounds is not None and not ref_frame.empty:
            _add_plugin_param_robustness_refs(figure, ref_frame, metric, attack_variants, x_bounds, context.uncertainty)
        figure.update_layout(legend_title_text=ATTACK_AXIS_TITLE)
        with column:
            _show_chart(
                figure,
                axis_title,
                metric,
                f"{context.key}-{metric}",
                zero_floor=metric == BER_METRIC,
                alt=f"{report_mgr.METRIC_AXIS_TITLES.get(metric, metric)} w funkcji {axis_title} dla wariantów ataku",
            )
    _sweep_caption(frame, context.uncertainty, not show_multi_whiskers)


def _add_plugin_param_robustness_refs(
    figure: go.Figure,
    ref_frame: pd.DataFrame,
    metric: str,
    attack_variants: Sequence[str],
    x_bounds: tuple[float, float],
    uncertainty: str,
) -> None:
    """Poziome linie referencyjne stałych wtyczek na wykresach BER/NCC w ``plugin_param``."""
    y_col = f"{metric}{report_mgr.MEAN_SUFFIX}"
    matching = ref_frame[ref_frame[ATTACK_COLUMN].isin(attack_variants)]
    if matching.empty:
        return
    if len(attack_variants) <= 3:
        r_low, r_high = report_mgr.uncertainty_bounds(matching, metric, uncertainty)
        for idx, (row_idx, row) in enumerate(zip(matching.index, matching.to_dict("records"))):
            r_color = _gui_plugin_color(str(row[ui.PLUGIN_COLUMN]))
            r_symbol, _ = report_mgr.series_encoding(idx, backend="plotly")
            mean_val = float(row[y_col])
            short = f"{row[SERIES_COLUMN]} ({row[ATTACK_COLUMN]}): {ui.format_metric(metric, mean_val)}"
            _add_reference_line(
                figure,
                x_bounds[0],
                x_bounds[1],
                mean_val,
                r_low.loc[row_idx],
                r_high.loc[row_idx],
                r_color,
                r_symbol,
                short,
                _series_hover_text(row, metric, include_attack=True, uncertainty=uncertainty),
                direct_label=short,
            )
        return
    attacked_refs = matching[matching["attack"] != metrics.NO_ATTACK]
    source = attacked_refs if not attacked_refs.empty else matching
    for idx, (series_label, group) in enumerate(source.groupby(SERIES_COLUMN, sort=False)):
        r_color = _gui_plugin_color(str(group[ui.PLUGIN_COLUMN].iloc[0]))
        r_symbol, _ = report_mgr.series_encoding(idx, backend="plotly")
        mean_val = float(group[y_col].mean())
        short = f"{series_label} (śr. po atakach): {ui.format_metric(metric, mean_val)}"
        hover = f"<b>{series_label}</b><br>Odniesienie (średnia po {len(group)} wariantach ataku): {ui.format_metric(metric, mean_val)}"
        _add_reference_line(
            figure,
            x_bounds[0],
            x_bounds[1],
            mean_val,
            np.nan,
            np.nan,
            r_color,
            r_symbol,
            short,
            hover,
            direct_label=f"{series_label}: {ui.format_metric(metric, mean_val)}",
        )


class MatrixFigure(NamedTuple):
    """Mapa ciepła algorytm × atak z wysokością liczoną z liczby wierszy i długości etykiet osi X."""

    figure: go.Figure
    height: int
    n_series: int
    n_attacks: int
    has_inversion: bool
    has_missing: bool


def _short_attack_label(attack: str, attack_params: str) -> str:
    """Krótka etykieta prezentacyjna wariantu ataku (oś map ciepła, siatka znaków odzyskanych).

    Pomija ``seed``, ``oracle_resync=False`` (``True`` zostaje) i nieaktywne pola ``cropping``: ``x``, ``y``,
    ``width``, ``height`` w wariancie ``fraction`` albo ``fraction`` w wariancie obszaru. Krok bez pozostałych
    parametrów to sama nazwa ataku, a kroki kaskady łączy `` + ``.
    """
    cascade = report_mgr.row_cascade({"attack": attack, "attack_params": attack_params})
    if not cascade:
        return metrics.NO_ATTACK
    return ui.CASCADE_DISPLAY_SEPARATOR.join(_short_step_label(name, params) for name, params in cascade)


def _short_step_label(name: str, params: Mapping[str, Any]) -> str:
    shown = {param: value for param, value in params.items() if _is_presented_attack_param(name, params, param, value)}
    return f"{name}({ui.format_params(shown)})" if shown else name


def _is_presented_attack_param(name: str, params: Mapping[str, Any], param: str, value: Any) -> bool:
    if param == ui.SEED_PARAM or (param == ui.CROP_RESYNC_PARAM and not value):
        return False
    if name != ui.CROP_ATTACK:
        return True
    region = int(params.get("width", 0)) > 0 and int(params.get("height", 0)) > 0
    return param != ui.CROP_FRACTION_PARAM if region else param not in ui.REGION_FIELDS


def _attack_axis_labels(frame: pd.DataFrame, label_column: str = ATTACK_COLUMN) -> dict[str, str]:
    """Pełna etykieta wariantu ataku (``label_column``) → etykieta skrócona ``_short_attack_label``.

    Warianty różniące się wyłącznie pominiętym parametrem (np. ``seed``) zachowują pełne etykiety,
    bo wspólny skrót scaliłby ich kolumny mapy ciepła.
    """
    variants = frame.drop_duplicates(label_column)
    short = {
        str(full): _short_attack_label(str(attack), str(params))
        for full, attack, params in zip(variants[label_column], variants["attack"], variants["attack_params"])
    }
    shared = {label for label, count in Counter(short.values()).items() if count > 1}
    return {full: full if label in shared else label for full, label in short.items()}


def _matrix_height(n_rows: int, tick_labels: Sequence[str]) -> int:
    """Wysokość mapy ciepła [px]: wiersze ``BER_MATRIX_ROW_HEIGHT`` + górny margines + rezerwa na etykiety osi X.

    Obszar wierszy ma co najmniej ``BER_MATRIX_MIN_PLOT_HEIGHT``, aby podziałki paska skali się nie nakładały.
    """
    rows_height = max(BER_MATRIX_ROW_HEIGHT * n_rows, BER_MATRIX_MIN_PLOT_HEIGHT)
    return rows_height + CHART_MARGIN["t"] + _tick_label_reserve(tick_labels)


def _tick_label_reserve(tick_labels: Sequence[str]) -> int:
    """Pionowy zasięg etykiet osi X obróconych o ``BER_MATRIX_TICK_ANGLE`` razem z tytułem osi [px]."""
    longest = max((len(label) for label in tick_labels), default=0)
    angle = math.radians(abs(BER_MATRIX_TICK_ANGLE))
    rotated = longest * BER_MATRIX_TICK_CHAR_PX * math.sin(angle) + BER_MATRIX_TICK_LINE_PX * math.cos(angle)
    return math.ceil(rotated) + BER_MATRIX_X_TITLE_PX


def _matrix_colorbar(title: str, ticks: Sequence[float]) -> dict[str, Any]:
    """Pasek skali mapy ciepła: krótki tytuł z boku paska i stałe podziałki, które się nie nakładają."""
    return {
        "title": {"text": title, "side": "right"},
        "tickmode": "array",
        "tickvals": list(ticks),
        "ticktext": [f"{tick:.1f}" for tick in ticks],
        "thickness": COLORBAR_THICKNESS,
        "outlinewidth": 0,
    }


def _matrix_axes(figure: go.Figure, series: Sequence[str], tick_labels: Sequence[str]) -> None:
    """Osie mapy ciepła: skrócone warianty ataku pod stałym kątem ``BER_MATRIX_TICK_ANGLE`` i warianty wtyczek."""
    figure.update_xaxes(
        tickmode="array",
        tickvals=list(range(len(tick_labels))),
        ticktext=list(tick_labels),
        tickangle=BER_MATRIX_TICK_ANGLE,
        automargin=True,
    )
    figure.update_yaxes(
        tickmode="array",
        tickvals=list(range(len(series))),
        ticktext=list(series),
        autorange="reversed",
        dtick=1,
        automargin=True,
    )


def _ber_matrix_figure(
    frame: pd.DataFrame,
    colorscale: str = report_mgr.DEFAULT_HEATMAP_COLORSCALE,
) -> MatrixFigure:
    """Mapa ciepła średniego BER w wybranej percepcyjnej skali z automatycznym kontrastem tekstu i wyróżnieniem ``BER > 0.5``."""
    resolved_scale = report_mgr.resolve_heatmap_colorscale(colorscale)
    series = list(dict.fromkeys(frame[SERIES_COLUMN]))
    attacks = list(dict.fromkeys(frame.sort_values("attack", key=report_mgr.attack_rank, kind="stable")[ATTACK_COLUMN]))
    means = _matrix(frame, f"{BER_METRIC}{report_mgr.MEAN_SUFFIX}", series, attacks)
    shares = _matrix(frame, report_mgr.PASSED_SHARE_COLUMN, series, attacks)
    counts = _matrix(frame, metrics.SUMMARY_COUNT_COLUMN, series, attacks)
    decimals = metrics.METRIC_DECIMALS[BER_METRIC]
    cell_decimals = decimals if len(attacks) <= BER_MATRIX_FULL_PRECISION_COLUMNS else BER_MATRIX_DENSE_DECIMALS

    z_values = means.to_numpy(dtype=float)
    shares_arr = shares.to_numpy(dtype=float)
    counts_arr = counts.to_numpy(dtype=float)
    hover_notes = np.empty(z_values.shape, dtype=object)
    annotations: list[dict[str, Any]] = []
    shapes: list[dict[str, Any]] = []
    has_inversion = False

    for row_idx in range(len(series)):
        for col_idx in range(len(attacks)):
            val = float(z_values[row_idx, col_idx])
            inverted = np.isfinite(val) and val > metrics.RANDOM_GUESS_BER + report_mgr.BER_INVERSION_TOLERANCE
            if inverted:
                has_inversion = True
                hover_notes[row_idx, col_idx] = "<br><b>Inwersja bitów (BER > 0.5)</b>"
                cell_text = f"<b>{report_mgr.format_number(val, cell_decimals)}*</b>"
                shapes.append(
                    {
                        "type": "rect",
                        "xref": "x",
                        "yref": "y",
                        "x0": col_idx - 0.48,
                        "x1": col_idx + 0.48,
                        "y0": row_idx - 0.48,
                        "y1": row_idx + 0.48,
                        "line": {"color": BER_INVERSION_BORDER_COLOR, "width": 2.4},
                        "fillcolor": "rgba(0,0,0,0)",
                    }
                )
            else:
                hover_notes[row_idx, col_idx] = ""
                cell_text = report_mgr.format_number(val, cell_decimals)
            text_color = report_mgr.heatmap_cell_text_color(val, 0.0, metrics.RANDOM_GUESS_BER, resolved_scale)
            annotations.append(
                {
                    "x": col_idx,
                    "y": row_idx,
                    "text": cell_text,
                    "showarrow": False,
                    "font": {"color": text_color, "size": 11},
                }
            )

    figure = go.Figure(
        go.Heatmap(
            z=z_values,
            x=list(range(len(attacks))),
            y=list(range(len(series))),
            zmin=0.0,
            zmax=metrics.RANDOM_GUESS_BER,
            colorscale=_plotly_colorscale(resolved_scale),
            customdata=np.dstack(
                [
                    np.broadcast_to(np.array(attacks, dtype=object)[None, :], z_values.shape),
                    np.broadcast_to(np.array(series, dtype=object)[:, None], z_values.shape),
                    shares_arr,
                    counts_arr,
                    hover_notes,
                ]
            ),
            hovertemplate=(
                f"<b>%{{customdata[1]}}</b><br>%{{customdata[0]}}<br><b>Średni BER:</b> %{{z:.{decimals}f}}%{{customdata[4]}}"
                f"<br>{PASSED_SHARE_TITLE}: %{{customdata[2]:.{PASSED_SHARE_DECIMALS}f}}"
                f"<br>{metrics.SUMMARY_COUNT_COLUMN}: %{{customdata[3]:.0f}}<extra></extra>"
            ),
            colorbar=_matrix_colorbar(BER_COLORBAR_TITLE, BER_COLORBAR_TICKS),
            hoverongaps=False,
        )
    )
    has_missing = _add_missing_cells(figure, z_values, series, attacks)
    short_labels = _attack_axis_labels(frame)
    tick_labels = [short_labels[attack] for attack in attacks]
    _matrix_axes(figure, series, tick_labels)
    figure.update_layout(annotations=annotations, shapes=shapes)
    return MatrixFigure(
        figure, _matrix_height(len(series), tick_labels), len(series), len(attacks), has_inversion, has_missing
    )


def _ber_matrix_chart(frame: pd.DataFrame, scenario: report_mgr.Scenario, context: ChartContext) -> None:
    """Mapa ciepła średniego BER w percepcyjnej skali z okna „Styl” (przewijana dla > 18 wariantów)."""
    matrix = _ber_matrix_figure(frame, context.heatmap_colorscale)
    alt = (
        f"Mapa ciepła średniego BER ({context.heatmap_colorscale}) dla {matrix.n_series} wariantów "
        f"i {matrix.n_attacks} ataków"
    )
    if matrix.n_series > BER_MATRIX_SCROLL_ROWS:
        st.caption(
            f"Macierz obejmuje {matrix.n_series} wariantów algorytmów × {matrix.n_attacks} wariantów ataku – "
            "przewiń okno poniżej, aby obejrzeć wszystkie wiersze."
        )
        with st.container(height=BER_MATRIX_VIEWPORT_HEIGHT, border=False):
            _show_matrix(matrix, context.key, alt)
    else:
        _show_matrix(matrix, context.key, alt)
    st.caption(" ".join(_ber_matrix_notes(matrix, context.heatmap_colorscale)))


def _show_matrix(matrix: MatrixFigure, key: str, alt: str) -> None:
    _show_chart(
        matrix.figure, ATTACK_AXIS_TITLE, None, key, y_title=SERIES_AXIS_TITLE, height=matrix.height, alt=alt
    )


def _ber_matrix_notes(matrix: MatrixFigure, colorscale: str) -> list[str]:
    """Podpis macierzy BER: skala barw z zakresem i inwersją ``BER > 0.5`` oraz komórki „—”."""
    notes = [
        f"Skala barw `{colorscale}` (zmiana w oknie „Styl” obok „Pomocy”) obejmuje średni BER od 0 do "
        f"{metrics.RANDOM_GUESS_BER} (odczyt losowy); wartość powyżej {metrics.RANDOM_GUESS_BER} to inwersja bitów, "
        "oznaczana gwiazdką `*` i cyjanowym obramowaniem komórki, bez zrównywania z `0.50`."
    ]
    if matrix.n_attacks > BER_MATRIX_FULL_PRECISION_COLUMNS:
        notes.append(
            f"Przy ponad {BER_MATRIX_FULL_PRECISION_COLUMNS} wariantach ataku komórki pokazują "
            f"{BER_MATRIX_DENSE_DECIMALS} miejsca po przecinku; pełna wartość jest w dymku."
        )
    if matrix.has_inversion:
        notes.append("Macierz zawiera komórki z **inwersją bitów (`BER > 0.5`)**.")
    if matrix.has_missing:
        notes.append(MISSING_CELL_NOTE)
    return notes


def _plotly_colorscale(name: str) -> list[list[float | str]]:
    """Skala barw map ciepła jako lista ``[pozycja, "rgb(…)"]`` zamiast nazwy.

    Frontend Streamlit zamienia w JSON wykresu napisy ``#000001`` … ``#000010`` (kolory zastępcze motywu) na barwy
    kategorii, a pierwszy kolor skali ``inferno`` to ``#000004``: komórka o wartości 0 stawała się czerwona (tło
    ciemne) albo fioletowa (jasne). Zapis ``rgb(…)`` nie jest podmieniany.
    """
    return [
        [float(position), f"rgb{plotly.colors.hex_to_rgb(color)}" if color.startswith("#") else color]
        for position, color in plotly.colors.get_colorscale(name)
    ]


def _matrix(frame: pd.DataFrame, values: str, rows: Sequence[str], columns: Sequence[str]) -> pd.DataFrame:
    pivot = frame.pivot_table(index=SERIES_COLUMN, columns=ATTACK_COLUMN, values=values, aggfunc="first")
    return pivot.reindex(index=list(rows), columns=list(columns))


def _add_missing_cells(figure: go.Figure, z_values: np.ndarray, series: Sequence[str], attacks: Sequence[str]) -> bool:
    """Komórki mapy ciepła bez wyniku (``NaN``) na tle ``MISSING_CELL_COLOR`` jak w PDF; ``True``, gdy macierz ma luki."""
    missing = ~np.isfinite(z_values)
    if not missing.any():
        return False
    figure.add_trace(
        go.Heatmap(
            z=np.where(missing, 1.0, np.nan),
            x=list(range(len(attacks))),
            y=list(range(len(series))),
            zmin=0.0,
            zmax=1.0,
            colorscale=[[0.0, report_mgr.MISSING_CELL_COLOR], [1.0, report_mgr.MISSING_CELL_COLOR]],
            showscale=False,
            name=MISSING_CELL_TRACE,
            customdata=np.dstack(
                [
                    np.broadcast_to(np.array(attacks, dtype=object)[None, :], z_values.shape),
                    np.broadcast_to(np.array(series, dtype=object)[:, None], z_values.shape),
                ]
            ),
            hovertemplate=f"<b>%{{customdata[1]}}</b><br>%{{customdata[0]}}<br>{MISSING_CELL_TRACE}<extra></extra>",
            hoverongaps=False,
        )
    )
    return True


def _marks_chart(frame: pd.DataFrame, scenario: report_mgr.Scenario, context: ChartContext) -> None:
    """Siatka znaków odzyskanych: rozmiar rzeczywisty w siatce i powiększony podgląd w oknie dialogowym."""
    images = list(dict.fromkeys(frame[report_mgr.IMAGE_COLUMN]))
    image = context.image if context.image in images else images[0]
    rows = frame[frame[report_mgr.IMAGE_COLUMN] == image]
    all_series = list(dict.fromkeys(rows[SERIES_COLUMN]))
    selected_series = _select_marks_series(rows, all_series, context.key)
    visible = rows[rows[SERIES_COLUMN].isin(selected_series)]
    short_labels = _attack_axis_labels(rows)
    manifest = storage_mgr.read_manifest(context.session)
    _reference_mark_tile(manifest, image, context.key)
    attacks = _mark_attacks(visible)
    pages = _mark_attack_pages(attacks)
    for page_index, page in enumerate(pages):
        if len(pages) > 1:
            start = page_index * MARK_GRID_MAX_COLUMNS
            st.caption(f"Warianty ataku {start + 1}–{start + len(page)} z {len(attacks)}")
        _marks_grid(visible, page, short_labels, manifest, image, context, f"{context.key}-page-{page_index}")


def _marks_grid(
    rows: pd.DataFrame,
    attacks: Sequence[str],
    short_labels: Mapping[str, str],
    manifest: Mapping[str, Any],
    image: str,
    context: ChartContext,
    key_prefix: str,
) -> None:
    """Siatka znaków bez zawijania: wiersz na wariant wtyczki, kolumna na wariant ataku, jeden wspólny suwak poziomy."""
    grid = st.grid(
        len(attacks),
        wrap=False,
        min_column_width=MARK_COLUMN_WIDTH,
        gap=MARK_COLUMN_GAP,
        width=_mark_grid_width(len(attacks)),
        key=f"{MARKS_GRID_KEY_PREFIX}{key_prefix}",
    )
    for attack in attacks:
        with grid.cell():
            st.caption(_breakable_attack_label(short_labels[attack]), text_alignment="center")
    for series_index, (series, points) in enumerate(rows.groupby(SERIES_COLUMN, sort=False)):
        series_label = str(series)
        with grid.cell(column_span="all"):
            with st.container(key=f"{MARKS_NAME_KEY_PREFIX}{key_prefix}-{series_index}"):
                st.badge(series_label, color="blue")
        row_of_attack = {str(row[ATTACK_COLUMN]): row for row in points.to_dict("records")}
        for attack_index, attack in enumerate(attacks):
            with grid.cell():
                _recovered_mark_cell(
                    context.session,
                    manifest,
                    image,
                    series_label,
                    row_of_attack.get(attack),
                    f"{key_prefix}-mark-{series_index}-{attack_index}",
                )


def _mark_attacks(rows: pd.DataFrame) -> list[str]:
    """Kolumny siatki znaków: warianty ataku wszystkich pokazanych algorytmów w kolejności ``report_mgr.attack_rank``."""
    ordered = rows.sort_values("attack", key=report_mgr.attack_rank, kind="stable")
    return [str(attack) for attack in dict.fromkeys(ordered[ATTACK_COLUMN])]


def _mark_attack_pages(attacks: Sequence[str]) -> list[list[str]]:
    """Podział wariantów ataku na siatki po najwyżej ``MARK_GRID_MAX_COLUMNS`` kolumn."""
    return [
        list(attacks[start : start + MARK_GRID_MAX_COLUMNS]) for start in range(0, len(attacks), MARK_GRID_MAX_COLUMNS)
    ]


def _mark_grid_width(columns: int) -> int:
    """Szerokość siatki [px]: kolumny ``MARK_COLUMN_WIDTH`` nie rozciągają się na szerokim ekranie."""
    return columns * MARK_COLUMN_WIDTH + (columns - 1) * MARK_COLUMN_GAP


def _select_marks_series(rows: pd.DataFrame, all_series: Sequence[str], key_prefix: str) -> list[str]:
    """Dla dużych sesji (> 10 wariantów) daje wybór próbki przekrojowej albo kolejnych stron bez przeciążania widoku."""
    page_size = report_mgr.MAX_MARK_SERIES_PAGE
    if len(all_series) <= page_size:
        return list(all_series)
    sample = report_mgr.representative_series(rows, label_column=SERIES_COLUMN, max_items=page_size)
    options: dict[str, list[str]] = {
        f"Próbka przekrojowa ({len(sample)} z {len(all_series)} wariantów)": sample,
    }
    total_pages = int(np.ceil(len(all_series) / page_size))
    for page in range(total_pages):
        start = page * page_size
        chunk = list(all_series[start : start + page_size])
        options[f"Strona {page + 1}/{total_pages} (warianty {start + 1}–{start + len(chunk)})"] = chunk
    option_labels = list(options)
    choice = st.selectbox(
        "Zakres wariantów siatki znaków",
        option_labels,
        key=ui.options_key(f"{MARKS_PAGE_KEY_PREFIX}-{key_prefix}", tuple(all_series)),
        help="Próbka przekrojowa pokazuje wtyczki odniesienia oraz równomiernie wybrane punkty przebiegu; strony dają pełną listę.",
    )
    return options[choice]


def _reference_mark_tile(manifest: Mapping[str, Any], image: str, key_prefix: str) -> None:
    """Kafelek nagłówkowy siatki: znak wzorcowy ``MARK_GRID_SIZE`` px z metadanymi obok i podglądem w oknie dialogowym."""
    with ui.tile(ui.TILE_REFERENCE, f"{key_prefix}-reference-mark"):
        try:
            actual, source = ui.reference_mark(manifest, image, size=None)
            mark, _ = ui.reference_mark(manifest, image, size=MARK_GRID_SIZE)
        except (OSError, ValueError, KeyError):
            st.caption(f"{ui.ROLE_REFERENCE_MARK}: brak pliku logo")
            return
        height, width = actual.shape[:2]
        with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
            st.image(mark, width="content", alt=f"Znak wzorcowy ({height}×{width} px)")
            with st.container():
                if st.button(
                    ui.ROLE_REFERENCE_MARK,
                    key=f"{key_prefix}-ref-mark",
                    type="tertiary",
                    help=f"Powiększ w oknie dialogowym ({height}×{width} px) · {source}",
                ):
                    _open_reference_mark_dialog(manifest, image, source, (height, width))
                st.caption(f"Obraz `{image}` · profil {manifest['profile']} · źródło `{source}`")
                st.caption(
                    f"Rozmiar rzeczywisty `{height}×{width} px`; w siatce powiększenie ×{mark.shape[0] // height} "
                    f"do `{mark.shape[0]}×{mark.shape[1]} px` bez interpolacji."
                )


def _recovered_mark_cell(
    session: Path,
    manifest: Mapping[str, Any],
    image: str,
    series_label: str,
    row: Mapping[str, Any] | None,
    button_key: str,
) -> None:
    """Komórka znaku odzyskanego: miniatura ``MARK_GRID_SIZE`` px i przycisk „BER <wartość>” otwierający okno podglądu."""
    with st.container(horizontal_alignment="center", gap=None):
        if row is None:
            st.caption(report_mgr.MISSING_VALUE, text_alignment="center")
            return
        path = report_mgr.recovered_mark_path(session, row)
        attack = str(row[ATTACK_COLUMN])
        ber_label = f"BER {ui.format_metric(BER_METRIC, row[BER_METRIC])}"
        if not path.is_file():
            st.caption("Brak obrazu", text_alignment="center")
            st.caption(
                ber_label,
                help=f"Wariant ataku: `{attack}`\n\n{ui.ROLE_RECOVERED_MARK}: {ui.display_path(path)}",
                text_alignment="center",
            )
            return
        height, width = ui.session_logo(path, size=None).shape[:2]
        st.image(
            ui.session_logo(path, size=MARK_GRID_SIZE),
            width="content",
            alt=f"Znak odzyskany po ataku {attack} ({height}×{width} px)",
        )
        if st.button(
            ber_label,
            key=button_key,
            type="tertiary",
            help=(
                f"{series_label} · wariant ataku: `{attack}`\n\nPowiększ w oknie dialogowym (rozmiar rzeczywisty "
                f"{height}×{width} px) · {ui.ROLE_RECOVERED_MARK}: {ui.display_path(path)}"
            ),
        ):
            _open_recovered_mark_dialog(manifest, image, path, series_label, row, (height, width))


def _breakable_attack_label(label: str) -> str:
    """Etykieta z miejscem łamania przed ``(`` (spacja zerowej szerokości): wąska kolumna łamie ``nazwa`` | ``(parametry)``.

    Bez tego przeglądarka łamie etykietę bez spacji w środku słowa, np. ``gaussian_noise(s`` | ``igma=5.0)``.
    """
    return label.replace("(", f"{ZERO_WIDTH_SPACE}(")


@st.dialog("Podgląd znaku wzorcowego", width="medium")
def _open_reference_mark_dialog(
    manifest: Mapping[str, Any], image: str, source: str, shape: tuple[int, int]
) -> None:
    enlarged, _ = ui.reference_mark(manifest, image, size=MARK_DIALOG_SIZE)
    height, width = shape
    st.image(enlarged, width="content", alt=f"Powiększony znak wzorcowy ({height}×{width} px)")
    st.caption(f"{ui.ROLE_REFERENCE_MARK} · rozmiar rzeczywisty `{height}×{width} px` · źródło `{source}`")


@st.dialog("Podgląd znaku odzyskanego", width="large")
def _open_recovered_mark_dialog(
    manifest: Mapping[str, Any],
    image: str,
    path: Path,
    series_label: str,
    row: Mapping[str, Any],
    shape: tuple[int, int],
) -> None:
    height, width = shape
    attack = str(row[ATTACK_COLUMN])
    badges: list[ui.Badge] = [
        (series_label, "blue"),
        (attack, "gray"),
        (f"BER {ui.format_metric(BER_METRIC, row[BER_METRIC])}", "gray"),
    ]
    if "ncc" in row and pd.notna(row["ncc"]):
        badges.append((f"NCC {ui.format_metric('ncc', row['ncc'])}", "gray"))
    ui.badge_row(badges)
    left, right = st.columns(2)
    with left:
        st.markdown(f"**{ui.ROLE_RECOVERED_MARK}**")
        st.image(
            ui.session_logo(path, MARK_DIALOG_SIZE),
            width="content",
            alt=f"Powiększony znak odzyskany po ataku {attack} ({height}×{width} px)",
        )
        st.caption(f"Rozmiar rzeczywisty `{height}×{width} px` · `{ui.display_path(path)}`")
    with right:
        st.markdown(f"**{ui.ROLE_REFERENCE_MARK}**")
        try:
            ref_enlarged, ref_source = ui.reference_mark(manifest, image, size=MARK_DIALOG_SIZE)
        except (OSError, ValueError, KeyError):
            st.caption(f"{ui.ROLE_REFERENCE_MARK}: brak pliku logo")
            return
        st.image(ref_enlarged, width="content", alt=f"Powiększony znak wzorcowy ({height}×{width} px)")
        st.caption(f"Rozmiar rzeczywisty `{height}×{width} px` · `{ref_source}`")


def _series_line(
    frame: pd.DataFrame,
    value_metric: str,
    param_label: str,
    uncertainty: str = report_mgr.DEFAULT_UNCERTAINTY_MODE,
) -> tuple[go.Figure, bool]:
    """Przebieg parametru ataku: dokładne łamane punkt-do-punktu (bez LOESS) z redundantnymi ``(marker, styl linii)``."""
    colors, _ = _series_styles(frame)
    y_col = f"{value_metric}{report_mgr.MEAN_SUFFIX}"
    numeric_values = all(
        isinstance(value, int | float) and not isinstance(value, bool) for value in frame[report_mgr.VALUE_COLUMN].unique()
    )
    n_values = frame[report_mgr.VALUE_COLUMN].nunique()
    dense_series = len(colors) > report_mgr.BAR_LABEL_MAX_ITEMS
    dense_points = n_values > report_mgr.DENSE_WHISKER_MAX
    show_whiskers = not dense_series and not (dense_points and len(colors) > 2)
    figure = go.Figure()
    legend_plugins: set[str] = set()
    plugin_ranks = {plugin: idx for idx, plugin in enumerate(report_mgr.plugin_order(frame[ui.PLUGIN_COLUMN]))}

    for series_index, label in enumerate(colors):
        sub = frame[frame[SERIES_COLUMN] == label].sort_values(report_mgr.VALUE_COLUMN, kind="stable")
        if sub.empty:
            continue
        plugin = str(sub[ui.PLUGIN_COLUMN].iloc[0])
        color = _gui_plugin_color(plugin) if dense_series else colors[label]
        symbol, dash = report_mgr.series_encoding(
            plugin_ranks.get(plugin, 0) if dense_series else series_index,
            backend="plotly",
        )
        legend_name = ui.plugin_label(plugin) if dense_series else label
        show_legend = (plugin not in legend_plugins) if dense_series else True
        legend_group = plugin if dense_series else label
        legend_plugins.add(plugin)
        hover_texts = [
            _series_hover_text(
                row,
                value_metric,
                extra_line=f"{param_label}: {row[report_mgr.VALUE_COLUMN]}",
                uncertainty=uncertainty,
            )
            for row in sub.to_dict("records")
        ]
        if numeric_values:
            x_vals = sub[report_mgr.VALUE_COLUMN].to_numpy(dtype=float)
            y_vals = sub[y_col].to_numpy(dtype=float)
            low_b, high_b = report_mgr.uncertainty_bounds(sub, value_metric, uncertainty)
            if dense_points and len(colors) <= 2:
                _add_uncertainty_ribbon(figure, x_vals, low_b.to_numpy(dtype=float), high_b.to_numpy(dtype=float), color, RIBBON_ALPHA)
            elif show_whiskers and not dense_points:
                _add_interval_bars(
                    figure,
                    x_vals,
                    low_b.to_numpy(dtype=float),
                    high_b.to_numpy(dtype=float),
                    report_mgr.rgba_color(color, 0.72),
                    cap_half_width=0.0,
                )
            figure.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="lines+markers",
                    line={"color": color, "width": 1.8 if dense_series else LINE_WIDTH, "dash": dash},
                    opacity=0.72 if dense_series else 0.98,
                    marker={
                        "size": DENSE_POINT_SIZE if (dense_points or dense_series) else 10,
                        "symbol": symbol,
                        "color": color,
                        "line": {"color": _chart_theme().point_border, "width": 0.9},
                    },
                    name=legend_name,
                    legendgroup=legend_group,
                    showlegend=show_legend,
                    customdata=hover_texts,
                    hovertemplate="%{customdata}<extra></extra>",
                )
            )
        else:
            figure.add_trace(
                go.Scatter(
                    x=sub[report_mgr.VALUE_COLUMN].astype(str),
                    y=sub[y_col],
                    mode="lines+markers",
                    line={"color": color, "width": LINE_WIDTH, "dash": dash},
                    marker={"size": 10, "symbol": symbol, "color": color, "line": {"color": _chart_theme().point_border, "width": 1.0}},
                    name=legend_name,
                    legendgroup=legend_group,
                    showlegend=show_legend,
                    customdata=hover_texts,
                    hovertemplate="%{customdata}<extra></extra>",
                )
            )
    figure.update_layout(legend_title_text=SERIES_AXIS_TITLE)
    return figure, not show_whiskers


def _bar_value_labels(values: pd.Series, metric: str) -> list[str]:
    """Podpisy wartości liczbowych nad punktami; ``NaN`` (brak wtyczki w jednej z sesji) daje pusty napis."""
    return ["" if pd.isna(value) else ui.format_metric(metric, value) for value in values]


def _metric_hover_lines(
    row: Mapping[str, Any],
    metric: str,
    include_minmax: bool = True,
    include_count: bool = True,
    uncertainty: str = report_mgr.DEFAULT_UNCERTAINTY_MODE,
) -> str:
    """Czytelne wiersze dymku metryki bez surowego ``NaN`` (dla ``n = 1`` nie wyświetla nieistniejącego przedziału)."""
    title = report_mgr.METRIC_AXIS_TITLES.get(metric, metric)
    mean_value = row.get(f"{metric}{report_mgr.MEAN_SUFFIX}")
    if metric == report_mgr.TPR_AT_FPR_METRIC:
        formatted = report_mgr.format_number(mean_value, report_mgr.RATE_DECIMALS)
        return f"<b>{title}:</b> {formatted}"
    lines = [f"<b>{title}:</b> {ui.format_metric(metric, mean_value)}"]
    count = _row_count(row)
    if count >= 2:
        ci_low = row.get(f"{metric}{report_mgr.CI_LOW_SUFFIX}")
        ci_high = row.get(f"{metric}{report_mgr.CI_HIGH_SUFFIX}")
        if pd.notna(ci_low) and pd.notna(ci_high):
            lines.append(f"95% CI: [{ui.format_metric(metric, ci_low)}; {ui.format_metric(metric, ci_high)}]")
        q1 = row.get(f"{metric}{report_mgr.Q1_SUFFIX}")
        q3 = row.get(f"{metric}{report_mgr.Q3_SUFFIX}")
        med = row.get(f"{metric}{report_mgr.MEDIAN_SUFFIX}")
        if pd.notna(q1) and pd.notna(q3) and (uncertainty == report_mgr.UNCERTAINTY_IQR or pd.notna(med)):
            med_text = f", med. {ui.format_metric(metric, med)}" if pd.notna(med) else ""
            lines.append(f"IQR [Q1–Q3]: [{ui.format_metric(metric, q1)}; {ui.format_metric(metric, q3)}]{med_text}")
        val_min = row.get(f"{metric}{report_mgr.MIN_SUFFIX}")
        val_max = row.get(f"{metric}{report_mgr.MAX_SUFFIX}")
        if include_minmax and pd.notna(val_min) and pd.notna(val_max):
            lines.append(f"Zakres min–max: [{ui.format_metric(metric, val_min)}; {ui.format_metric(metric, val_max)}]")
        if include_count:
            lines.append(f"n = {count} obrazów")
    elif include_count:
        lines.append("n = 1 (brak przedziału niepewności dla 1 obrazu)")
    return "<br>".join(lines)


def _series_hover_text(
    row: Mapping[str, Any],
    metric: str,
    include_attack: bool = False,
    extra_line: str = "",
    uncertainty: str = report_mgr.DEFAULT_UNCERTAINTY_MODE,
) -> str:
    parts = [f"<b>{row[SERIES_COLUMN]}</b>"]
    if include_attack and ATTACK_COLUMN in row:
        parts.append(str(row[ATTACK_COLUMN]))
    if extra_line:
        parts.append(extra_line)
    parts.append(_metric_hover_lines(row, metric, uncertainty=uncertainty))
    return "<br>".join(parts)


def _degradation_hover_text(
    row: Mapping[str, Any],
    x_metric: str,
    y_metric: str,
    uncertainty: str = report_mgr.DEFAULT_UNCERTAINTY_MODE,
) -> str:
    x_val = ui.format_metric(x_metric, row.get(f"{x_metric}{report_mgr.MEAN_SUFFIX}"))
    parts = [
        f"<b>{row[SERIES_COLUMN]}</b>",
        str(row[ATTACK_COLUMN]),
        f"<b>{report_mgr.METRIC_AXIS_TITLES[x_metric]}:</b> {x_val}",
        _metric_hover_lines(row, y_metric, uncertainty=uncertainty),
    ]
    return "<br>".join(parts)


def _tradeoff_hover_text(
    row: Mapping[str, Any],
    quality_metric: str,
    robustness_metric: str,
    uncertainty: str = report_mgr.DEFAULT_UNCERTAINTY_MODE,
) -> str:
    subfamily_label = row.get(report_mgr.SUBFAMILY_LABEL_COLUMN) or row.get(report_mgr.FAMILY_LABEL_COLUMN) or ""
    parts = [
        f"<b>{row[SERIES_COLUMN]}</b>",
        str(subfamily_label),
        _metric_hover_lines(row, quality_metric, include_minmax=True, include_count=False, uncertainty=uncertainty),
        _metric_hover_lines(row, robustness_metric, include_minmax=True, include_count=True, uncertainty=uncertainty),
    ]
    n_attacks = row.get(report_mgr.ATTACK_COUNT_COLUMN)
    atk_min = row.get(f"{robustness_metric}{report_mgr.ATTACK_MIN_SUFFIX}")
    atk_max = row.get(f"{robustness_metric}{report_mgr.ATTACK_MAX_SUFFIX}")
    if pd.notna(n_attacks):
        line = f"Kategorie ataków: {int(n_attacks)}"
        if pd.notna(atk_min) and pd.notna(atk_max):
            line += f" (zakres [{ui.format_metric(robustness_metric, atk_min)}; {ui.format_metric(robustness_metric, atk_max)}])"
        parts.append(line)
    return "<br>".join(parts)


def _series_styles(frame: pd.DataFrame) -> SeriesStyles:
    """Kolory z palety WCAG 3:1 wybranego tła oraz numer wariantu ``params``."""
    colors = _gui_variant_colors(frame)
    variants: dict[str, int] = {}
    for _, labels in frame.groupby(ui.PLUGIN_COLUMN, sort=False)[SERIES_COLUMN]:
        for position, label in enumerate(dict.fromkeys(labels)):
            variants[str(label)] = position
    return colors, variants


def _apply_y_padding(
    figure: go.Figure,
    metric: str | None,
    zero_floor: bool,
    top_padding: bool,
    threshold_values: Sequence[float] = (),
) -> None:
    """Margines dolny dla BER (0.000 nie ucięte ramką) i górny luz osi Y z zachowaniem widoczności progów."""
    y_values: list[float] = []
    lower_values: list[float] = []
    upper_values: list[float] = []
    for trace in figure.data:
        raw_y = getattr(trace, "y", None)
        if raw_y is None:
            continue
        for item in raw_y:
            if item is None:
                continue
            try:
                value = float(item)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(value):
                continue
            y_values.append(value)
            lower_values.append(value)
            upper_values.append(value)
    if not y_values:
        return
    if zero_floor and metric == BER_METRIC and min(y_values) >= -1e-6:
        highest = max(max(upper_values), metrics.RANDOM_GUESS_BER, *(float(v) for v in threshold_values))
        figure.update_yaxes(range=[report_mgr.ZERO_FLOOR_MARGIN, highest * 1.12])
        return
    if not top_padding:
        return
    finite_thresholds = [float(v) for v in threshold_values if np.isfinite(float(v))]
    low = min([*lower_values, *finite_thresholds])
    high = max([*upper_values, *finite_thresholds])
    span = high - low
    pad = span * 0.16 if span > 1e-9 else max(abs(high) * 0.12, 0.05)
    bottom = low - pad * 0.55
    top = high + pad
    if metric in (BER_METRIC, "embed_time_s", "extract_time_s") and low >= 0.0:
        bottom = max(bottom, -pad * 0.18)
    figure.update_yaxes(range=[bottom, top])


def _apply_zero_floor(figure: go.Figure, metric: str | None) -> None:
    """Niewielki dolny margines osi Y dla BER na wykresach punktowo-liniowych, by 0.000 nie było ucięte ramką."""
    _apply_y_padding(figure, metric, zero_floor=True, top_padding=False)


def _show_chart(
    figure: go.Figure,
    x_title: str,
    metric: str | None,
    key: str,
    y_title: str | None = None,
    thresholds: Sequence[report_mgr.Threshold] | None = None,
    height: int = CHART_HEIGHT,
    zero_floor: bool = False,
    top_padding: bool = False,
    log_y: bool = False,
    alt: str | None = None,
) -> None:
    """Tytuły osi z metryką i jednostką, linie progów z ``core.metrics``, wielkość czcionki i tło z okna „Styl”."""
    active_thresholds = report_mgr.METRIC_THRESHOLDS.get(metric or "", ()) if thresholds is None else thresholds
    reference_lines = [(value, text, THRESHOLD_LINE_DASH) for value, text in active_thresholds]
    if metric == BER_METRIC:
        reference_lines.append((metrics.RANDOM_GUESS_BER, report_mgr.RANDOM_GUESS_LABEL, RANDOM_GUESS_LINE_DASH))
    positions = _reference_label_positions(figure, [(value, text) for value, text, _ in reference_lines], log_y=log_y)
    for (value, text, dash), position in zip(reference_lines, positions, strict=True):
        figure.add_hline(
            y=value,
            line_dash=dash,
            line_color=THRESHOLD_LINE_COLOR,
            annotation_text=text,
            annotation_position=position,
        )
    if log_y:
        figure.update_yaxes(type="log")
    elif zero_floor or top_padding:
        _apply_y_padding(
            figure,
            metric,
            zero_floor=zero_floor,
            top_padding=top_padding,
            threshold_values=[threshold.value for threshold in active_thresholds],
        )
    resolved_y_title = y_title or report_mgr.METRIC_AXIS_TITLES.get(metric or "", "")
    if x_title:
        figure.update_xaxes(title_text=x_title)
    if resolved_y_title:
        # Samodzielne wyrażenie warunkowe zostałoby wypisane przez „magic” Streamlit jako drugi wykres.
        first_column = {"col": 1} if getattr(figure, "_grid_ref", None) else {}
        figure.update_yaxes(title_text=resolved_y_title, **first_column)
    _apply_font_scale(figure, ui.font_scale(), height)
    alt_text = (alt or f"{resolved_y_title or 'Wykres'} względem {x_title or SERIES_AXIS_TITLE}").strip()
    theme = _chart_theme()
    if theme is LIGHT_CHART_THEME:
        figure.update_layout(
            template="plotly_white",
            paper_bgcolor=report_mgr.PDF_BACKGROUND_HEX,
            plot_bgcolor=report_mgr.PDF_BACKGROUND_HEX,
            font={"color": report_mgr.DARK_TEXT_HEX},
        )
    st.plotly_chart(figure, theme=theme.theme, key=key, config=dict(CHART_CONFIG), alt=alt_text)


def _legend_entry_count(figure: go.Figure) -> int:
    """Liczba pozycji legendy figury: nazwane ślady, które nie mają ``showlegend=False``."""
    return sum(1 for trace in figure.data if trace.name and trace.showlegend is not False)


def _reference_label_positions(figure: go.Figure, references: Sequence[tuple[float, str]], log_y: bool = False) -> list[str]:
    """Narożnik etykiety każdej linii progu z ``REFERENCE_LABEL_POSITIONS`` o najmniejszej kolizji z danymi.

    Przeszkodami są punkty śladów, etykiety wartości i etykiety bezpośrednie oraz etykiety progów już
    rozmieszczone; przy braku kolizji zostaje pierwsze położenie (lewy górny narożnik linii).
    """
    default = [REFERENCE_LABEL_POSITIONS[0]] * len(references)
    if not references or getattr(figure, "_grid_ref", None):
        return default
    points, texts = _figure_marks(figure, log_y)
    if not points and not texts:
        return default
    reference_values = [_axis_value(value, log_y) for value, _ in references]
    x_values = [x for x, _ in points] + [x for x, _, _, _ in texts]
    y_values = [y for _, y in points] + [y for _, y, _, _ in texts] + [value for value in reference_values if value is not None]
    x_low, x_high = _x_bounds(figure, x_values)
    y_low, y_high = _padded_bounds(y_values)
    scale = ui.font_scale().chart_scale
    plot_width, plot_height = DIRECT_LABEL_PLOT_PX[0], DIRECT_LABEL_PLOT_PX[1] * (1.0 + (scale - 1.0) * CHART_HEIGHT_FONT_GROWTH)
    char_px, text_height = DIRECT_LABEL_CHAR_PX * scale, DIRECT_LABEL_HEIGHT_PX * scale

    def to_px(x: float, y: float) -> tuple[float, float]:
        return (x - x_low) / (x_high - x_low) * plot_width, (y - y_low) / (y_high - y_low) * plot_height

    half_marker = LARGE_POINT_SIZE * scale / 2.0
    obstacles: list[LabelBox] = []
    for x, y in points:
        px_x, px_y = to_px(x, y)
        obstacles.append((px_x - half_marker, px_y - half_marker, px_x + half_marker, px_y + half_marker))
    for x, y, text, position in texts:
        obstacles.append(_text_box(*to_px(x, y), len(text) * char_px, text_height, position))
    positions: list[str] = []
    for value, (_, text) in zip(reference_values, references, strict=True):
        if value is None:
            positions.append(REFERENCE_LABEL_POSITIONS[0])
            continue
        line_y = to_px(x_low, value)[1]
        width = len(text) * char_px
        candidates = []
        for position in REFERENCE_LABEL_POSITIONS:
            x0 = 0.0 if position.endswith("left") else plot_width - width
            y0 = line_y + DIRECT_LABEL_GAP_PX / 2.0 if position.startswith("top") else line_y - DIRECT_LABEL_GAP_PX / 2.0 - text_height
            box = (x0, y0, x0 + width, y0 + text_height)
            candidates.append((sum(_overlap_area(box, other) for other in obstacles), position, box))
        _, best_position, best_box = min(candidates, key=lambda candidate: candidate[0])
        obstacles.append(best_box)
        positions.append(best_position)
    return positions


def _figure_marks(figure: go.Figure, log_y: bool) -> tuple[list[tuple[float, float]], list[tuple[float, float, str, str]]]:
    """Punkty liczbowych śladów ``(x, y)`` i etykiety tekstowe ``(x, y, tekst, textposition)`` figury."""
    points: list[tuple[float, float]] = []
    texts: list[tuple[float, float, str, str]] = []
    for trace in figure.data:
        xs, ys = getattr(trace, "x", None), getattr(trace, "y", None)
        if xs is None or ys is None:
            continue
        mode = str(getattr(trace, "mode", "") or "")
        labels = getattr(trace, "text", None) if "text" in mode else None
        raw_positions = getattr(trace, "textposition", None)
        for index, (x_raw, y_raw) in enumerate(zip(xs, ys)):
            x, y = _finite_float(x_raw), _axis_value(_finite_float(y_raw), log_y)
            if x is None or y is None:
                continue
            if labels is not None and not isinstance(labels, str) and index < len(labels) and labels[index]:
                position = raw_positions[index] if isinstance(raw_positions, list | tuple) else (raw_positions or "middle center")
                texts.append((x, y, str(labels[index]), str(position)))
            elif "markers" in mode or "lines" in mode or isinstance(trace, go.Box):
                points.append((x, y))
    return points, texts


def _text_box(x: float, y: float, width: float, height: float, position: str) -> LabelBox:
    """Prostokąt tekstu Plotly w pikselach dla ``textposition`` względem punktu zakotwiczenia ``(x, y)``."""
    vertical, _, horizontal = position.partition(" ")
    y0 = y + DIRECT_LABEL_GAP_PX / 2.0 if vertical == "top" else y - height - DIRECT_LABEL_GAP_PX / 2.0 if vertical == "bottom" else y - height / 2.0
    x0 = x if horizontal == "right" else x - width if horizontal == "left" else x - width / 2.0
    return (x0, y0, x0 + width, y0 + height)


def _finite_float(value: Any) -> float | None:
    """Liczba skończona albo ``None`` (tekst kategorii, ``NaN``, brak wartości)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _axis_value(value: float | None, log_y: bool) -> float | None:
    """Współrzędna na osi Y: ``log10`` dla osi logarytmicznej (wartości dodatnie), bez zmian dla liniowej."""
    if value is None or not log_y:
        return value
    return math.log10(value) if value > 0.0 else None


def _x_bounds(figure: go.Figure, x_values: Sequence[float]) -> tuple[float, float]:
    """Zakres osi X: jawny ``range`` figury albo rozpiętość danych z marginesem."""
    explicit = figure.layout.xaxis.range
    if explicit is not None and len(explicit) == 2 and all(_finite_float(bound) is not None for bound in explicit):
        low, high = float(explicit[0]), float(explicit[1])
        if high > low:
            return low, high
    return _padded_bounds(x_values)


def _padded_bounds(values: Sequence[float]) -> tuple[float, float]:
    """Najmniejsza i największa wartość z marginesem ``DIRECT_LABEL_AXIS_PADDING`` (rozpiętość co najmniej 1e-9)."""
    low, high = (min(values), max(values)) if values else (0.0, 1.0)
    padding = max(high - low, 1e-9) * DIRECT_LABEL_AXIS_PADDING
    return low - padding, high + padding + (1e-9 if high == low else 0.0)


def _apply_font_scale(figure: go.Figure, scale: ui.FontScale, height: int) -> None:
    """Czcionki, marginesy i wysokość wykresu w skali z okna „Styl”.

    Jawne rozmiary tekstu śladów i adnotacji (np. komórki map ciepła) rosną tym samym mnożnikiem co czcionka
    bazowa, a wysokość – o ``CHART_HEIGHT_FONT_GROWTH`` przyrostu, by większe opisy osi nie ściskały obszaru danych.
    Dymek rośnie jak czcionka aplikacji, bo zasłanianie sąsiednich punktów ogranicza jego rozmiar.
    """
    factor = scale.chart_scale
    base_size = CHART_FONT_SIZE * factor
    legend_fonts = {"font": {"size": base_size}, "title": {"font": {"size": base_size}}}
    figure.update_layout(
        {legend_name: legend_fonts for legend_name in _legend_names(figure)},
        height=round(height * (1.0 + (factor - 1.0) * CHART_HEIGHT_FONT_GROWTH)),
        margin={side: round(value * factor) for side, value in CHART_MARGIN.items()},
        font={"size": base_size},
        hoverlabel={"font": {"size": round(HOVER_FONT_SIZE * scale.app_scale)}},
    )
    axis_fonts = {"tickfont": {"size": base_size}, "title": {"font": {"size": AXIS_TITLE_FONT_SIZE * factor}}}
    figure.update_xaxes(automargin=True, **axis_fonts)
    figure.update_yaxes(automargin=True, **axis_fonts)
    for trace in figure.data:
        if "textfont" in trace and isinstance(trace.textfont.size, int | float):
            trace.textfont.size = trace.textfont.size * factor
    for annotation in figure.layout.annotations:
        if isinstance(annotation.font.size, int | float):
            annotation.font.size = annotation.font.size * factor


def _legend_names(figure: go.Figure) -> list[str]:
    """Legenda główna ``legend`` i dodatkowe legendy (``legend2``…) wskazane przez ślady figury."""
    extra = {str(name) for name in (getattr(trace, "legend", None) for trace in figure.data) if name}
    return ["legend", *sorted(extra - {"legend"})]


SCENARIO_CHARTS: Mapping[str, Callable[[pd.DataFrame, report_mgr.Scenario, ChartContext], None]] = {
    report_mgr.SCENARIO_QUALITY: _quality_chart,
    report_mgr.SCENARIO_ROBUSTNESS: _robustness_chart,
    report_mgr.SCENARIO_DEGRADATION: _degradation_chart,
    report_mgr.SCENARIO_TRADEOFF: _tradeoff_chart,
    report_mgr.SCENARIO_ATTACK_PARAM: _attack_param_chart,
    report_mgr.SCENARIO_PLUGIN_PARAM: _plugin_param_chart,
    report_mgr.SCENARIO_BER_MATRIX: _ber_matrix_chart,
    report_mgr.SCENARIO_MARKS: _marks_chart,
    report_mgr.SCENARIO_TIMING: _timing_chart,
}


def _scenario_dataframe(frame: pd.DataFrame, table: pd.DataFrame) -> None:
    """Tabela ``scenario_table`` z nazwami algorytmów i etykietami wyświetlanymi zamiast kluczy."""
    labels = {
        ui.PLUGIN_COLUMN: ui.plugin_labels(table[ui.PLUGIN_COLUMN]),
        report_mgr.PLUGIN_LABEL_COLUMN: frame[SERIES_COLUMN],
    }
    if report_mgr.ATTACK_LABEL_COLUMN in table.columns:
        labels[report_mgr.ATTACK_LABEL_COLUMN] = frame[ATTACK_COLUMN]
    display = table.assign(**labels)
    column_config: dict[str, Any] = {
        column: st.column_config.NumberColumn(column, format=f"%.{metrics.METRIC_DECIMALS[report_mgr.metric_of_column(column)]}f")
        for column in table.columns
        if report_mgr.metric_of_column(column) in metrics.METRIC_DECIMALS
    }
    if report_mgr.PASSED_SHARE_COLUMN in table.columns:
        column_config[report_mgr.PASSED_SHARE_COLUMN] = st.column_config.NumberColumn(
            report_mgr.PASSED_SHARE_COLUMN, format=f"%.{PASSED_SHARE_DECIMALS}f"
        )
    st.dataframe(display, hide_index=True, column_config=column_config, alt="Tabela wartości scenariusza")


def _render_fpr(session: Path, series: tuple[report_mgr.SeriesKey, ...] | None) -> None:
    """Kafelek planu analizy FPR: rozkład BER bez osadzenia, krzywa FPR(τ), macierz i wykres TPR@0.1%FPR."""
    tables = _session_fpr_tables(session, series)
    colorscale = ui.heatmap_colorscale()
    with ui.tile(ui.TILE_NEUTRAL, "analysis-fpr"):
        st.markdown(f"**{report_mgr.TITLE_FPR}**")
        ui.badge_row(_fpr_badges(tables))
        if tables.rows.empty:
            st.caption("Brak wyników analizy FPR dla wybranych algorytmów.")
            return
        rows = _with_display_series(tables.rows)
        curve = _with_display_series(tables.curve)
        distribution_column, curve_column = st.columns(2)
        with distribution_column:
            _fpr_distribution_chart(rows)
        with curve_column:
            _fpr_curve_chart(curve, tables.summary)
        if not tables.tpr.empty:
            st.markdown(f"**{report_mgr.TITLE_TPR_AT_FPR} ({report_mgr.TPR_AT_FPR_AXIS_TITLE})**")
            tpr_matrix_col, tpr_chart_col = st.columns(2)
            with tpr_matrix_col:
                _tpr_matrix_chart(tables.tpr, colorscale)
            with tpr_chart_col:
                _tpr_attack_chart(tables.tpr)
        ui.lazy_expander("Tabela scenariusza", "analysis-fpr-table", partial(_fpr_summary_tables, tables))
        ui.lazy_expander(
            f"Surowe dane pomiarowe ({storage_mgr.FPR_RESULTS_NAME})", "analysis-fpr-raw", partial(_fpr_raw_table, rows)
        )


def _fpr_summary_tables(tables: report_mgr.FprTables) -> None:
    _fpr_dataframe(report_mgr.format_fpr_summary(tables.summary), "Fałszywe alarmy według algorytmów")
    st.caption(report_mgr.FPR_LEGEND)
    if tables.tpr.empty:
        st.caption(FPR_NO_TPR_TEXT)
    else:
        st.markdown("**TPR@FPR**")
        _fpr_dataframe(report_mgr.format_tpr_summary(tables.tpr), "TPR przy zadanym FPR po atakach")
        st.caption(report_mgr.TPR_LEGEND)


def _fpr_raw_table(rows: pd.DataFrame) -> None:
    st.dataframe(
        rows.drop(columns=[report_mgr.PLUGIN_LABEL_COLUMN, SERIES_COLUMN]).assign(
            **{ui.PLUGIN_COLUMN: ui.plugin_labels(rows[ui.PLUGIN_COLUMN])}
        ),
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(column, format=f"%.{decimals}f")
            for column, decimals in metrics.METRIC_DECIMALS.items()
        },
        alt=f"Surowe wiersze {storage_mgr.FPR_RESULTS_NAME}",
    )


def _tpr_matrix_chart(tpr: pd.DataFrame, colorscale: str) -> None:
    """Mapa ciepła ``TPR@0.1%FPR`` w wybranej percepcyjnej skali barw z podpisem komórek bez wyniku."""
    matrix = _tpr_matrix_figure(tpr, colorscale)
    _show_matrix(
        matrix,
        "analysis-fpr-tpr-matrix",
        f"Macierz {report_mgr.TPR_AT_FPR_AXIS_TITLE} ({report_mgr.resolve_heatmap_colorscale(colorscale)})",
    )
    if matrix.has_missing:
        st.caption(MISSING_CELL_NOTE)


def _tpr_matrix_figure(tpr: pd.DataFrame, colorscale: str) -> MatrixFigure:
    """Mapa ciepła ``TPR@0.1%FPR`` z automatycznym kontrastem tekstu, komórkami „—” i skróconymi etykietami ataku."""
    resolved = report_mgr.resolve_heatmap_colorscale(colorscale)
    frame = tpr.assign(
        **{
            SERIES_COLUMN: tpr[report_mgr.PLUGIN_LABEL_COLUMN],
            ATTACK_COLUMN: tpr[report_mgr.ATTACK_LABEL_COLUMN],
        }
    )
    series = list(dict.fromkeys(frame[SERIES_COLUMN]))
    attacks = list(dict.fromkeys(frame.sort_values("attack", key=report_mgr.attack_rank, kind="stable")[ATTACK_COLUMN]))
    pivot = frame.pivot_table(index=SERIES_COLUMN, columns=ATTACK_COLUMN, values=report_mgr.TPR_AT_FPR_METRIC, aggfunc="first").reindex(
        index=series, columns=attacks
    )
    z_values = pivot.to_numpy(dtype=float)
    annotations: list[dict[str, Any]] = []
    for r_idx in range(len(series)):
        for c_idx in range(len(attacks)):
            val = float(z_values[r_idx, c_idx])
            annotations.append(
                {
                    "x": c_idx,
                    "y": r_idx,
                    "text": report_mgr.format_number(val, report_mgr.RATE_DECIMALS),
                    "showarrow": False,
                    "font": {"color": report_mgr.heatmap_cell_text_color(val, 0.0, 1.0, resolved), "size": 11},
                }
            )
    figure = go.Figure(
        go.Heatmap(
            z=z_values,
            x=list(range(len(attacks))),
            y=list(range(len(series))),
            zmin=0.0,
            zmax=1.0,
            colorscale=_plotly_colorscale(resolved),
            customdata=np.dstack(
                [
                    np.broadcast_to(np.array(attacks, dtype=object)[None, :], z_values.shape),
                    np.broadcast_to(np.array(series, dtype=object)[:, None], z_values.shape),
                ]
            ),
            hovertemplate=(
                f"<b>%{{customdata[1]}}</b><br>%{{customdata[0]}}<br>"
                f"<b>{report_mgr.TPR_AT_FPR_AXIS_TITLE}:</b> %{{z:.{report_mgr.RATE_DECIMALS}f}}<extra></extra>"
            ),
            colorbar=_matrix_colorbar(report_mgr.TPR_AT_FPR_AXIS_TITLE, TPR_COLORBAR_TICKS),
            hoverongaps=False,
        )
    )
    has_missing = _add_missing_cells(figure, z_values, series, attacks)
    short_labels = _attack_axis_labels(frame)
    tick_labels = [short_labels[attack] for attack in attacks]
    _matrix_axes(figure, series, tick_labels)
    figure.update_layout(annotations=annotations)
    return MatrixFigure(figure, _matrix_height(len(series), tick_labels), len(series), len(attacks), False, has_missing)


def _tpr_attack_chart(tpr: pd.DataFrame) -> None:
    """Wykres punktowy ``TPR@0.1%FPR`` po wariantach ataku z redundantnym kodowaniem ``(kolor, marker)``."""
    frame = tpr.assign(
        **{
            SERIES_COLUMN: tpr[report_mgr.PLUGIN_LABEL_COLUMN],
            ATTACK_COLUMN: tpr[report_mgr.ATTACK_LABEL_COLUMN],
        }
    )
    colors, _ = _series_styles(frame)
    attacks = list(dict.fromkeys(frame.sort_values("attack", key=report_mgr.attack_rank, kind="stable")[ATTACK_COLUMN]))
    index_of = {label: idx for idx, label in enumerate(attacks)}
    n_series = max(1, len(colors))
    offsets = np.linspace(-0.2, 0.2, n_series) if 1 < n_series <= 8 else np.zeros(n_series)
    figure = go.Figure()
    for series_idx, label in enumerate(colors):
        sub = frame[frame[SERIES_COLUMN] == label]
        if sub.empty:
            continue
        symbol, _ = report_mgr.series_encoding(series_idx, backend="plotly")
        x_vals = [index_of[str(attack)] + offsets[series_idx] for attack in sub[ATTACK_COLUMN]]
        y_vals = sub[report_mgr.TPR_AT_FPR_METRIC].to_numpy(dtype=float)
        hover = [
            f"<b>{label}</b><br>{row[ATTACK_COLUMN]}<br><b>{report_mgr.TPR_AT_FPR_AXIS_TITLE}:</b> "
            f"{report_mgr.format_number(row[report_mgr.TPR_AT_FPR_METRIC], report_mgr.RATE_DECIMALS)}<br>"
            f"Próg τ*: {report_mgr.format_number(row[metrics.TAU_AT_TARGET_COLUMN], report_mgr.TAU_DECIMALS)}"
            for row in sub.to_dict("records")
        ]
        figure.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="markers",
                marker={
                    "size": 11,
                    "symbol": symbol,
                    "color": colors[label],
                    "line": {"color": _chart_theme().point_border, "width": 1.0},
                },
                name=label,
                customdata=hover,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )
    figure.update_xaxes(tickmode="array", tickvals=list(range(len(attacks))), ticktext=attacks, range=[-0.45, max(0.45, len(attacks) - 0.55)])
    figure.update_yaxes(range=[-0.04, 1.06])
    figure.update_layout(legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0})
    _show_chart(
        figure,
        ATTACK_AXIS_TITLE,
        None,
        "analysis-fpr-tpr-chart",
        y_title=report_mgr.TPR_AT_FPR_AXIS_TITLE,
        alt=f"Wykres {report_mgr.TPR_AT_FPR_AXIS_TITLE} po wariantach ataku",
    )


def _session_fpr_tables(session: Path, series: tuple[report_mgr.SeriesKey, ...] | None) -> report_mgr.FprTables:
    results_path = storage_mgr.results_path(session)
    results_mtime_ns = results_path.stat().st_mtime_ns if results_path.is_file() else 0
    fpr_mtime_ns = storage_mgr.fpr_results_path(session).stat().st_mtime_ns
    return _fpr_tables(str(session), fpr_mtime_ns, results_mtime_ns, series)


@st.cache_data(show_spinner=False, max_entries=SCENARIO_CACHE_ENTRIES)
def _fpr_tables(
    session: str, fpr_mtime_ns: int, results_mtime_ns: int, series: tuple[report_mgr.SeriesKey, ...] | None
) -> report_mgr.FprTables:
    """``report_mgr.fpr_tables`` wybranych wariantów, buforowane po czasach modyfikacji obu plików wyników."""
    fpr_results = storage_mgr.read_fpr_results(Path(session))
    results = storage_mgr.read_results(Path(session)) if results_mtime_ns else None
    if series is not None:
        fpr_results = report_mgr.select_results(fpr_results, series)
        results = report_mgr.select_results(results, series) if results is not None else None
    return report_mgr.fpr_tables(fpr_results, results)


def _fpr_badges(tables: report_mgr.FprTables) -> list[ui.Badge]:
    badges: list[ui.Badge] = [(report_mgr.METRIC_AXIS_TITLES[BER_METRIC], "gray"), (FPR_AXIS_TITLE, "gray")]
    badges.extend(ui.plugin_chip(plugin) for plugin in dict.fromkeys(tables.summary[ui.PLUGIN_COLUMN]))
    counts = tables.summary[metrics.SUMMARY_COUNT_COLUMN]
    if not counts.empty:
        low, high = int(counts.min()), int(counts.max())
        badges.append((f"{metrics.SUMMARY_COUNT_COLUMN} = {low if low == high else f'{low}–{high}'}", "gray", FPR_COUNT_HELP))
    badges.append((FPR_TAU_TEXT, "gray", FPR_TAU_HELP))
    badges.append((FPR_TARGET_TEXT, "gray", FPR_TARGET_HELP))
    return badges


def _with_display_series(table: pd.DataFrame) -> pd.DataFrame:
    """Etykieta wariantu do wyświetlenia: ``report_mgr`` podaje nazwę algorytmu i parametry różniące warianty."""
    return table.assign(**{SERIES_COLUMN: table[report_mgr.PLUGIN_LABEL_COLUMN]})


def _fpr_distribution_chart(rows: pd.DataFrame) -> None:
    """Rozkład BER bez osadzenia: pudełko i punkty obrazów (paleta WCAG 3:1 wybranego tła)."""
    colors, _ = _series_styles(rows)
    dense = len(colors) > report_mgr.BAR_LABEL_MAX_ITEMS
    figure = px.box(
        rows,
        x=SERIES_COLUMN,
        y=BER_METRIC,
        color=SERIES_COLUMN,
        color_discrete_map=colors,
        points=False if dense else "all",
        category_orders={SERIES_COLUMN: list(colors)},
        hover_data={report_mgr.IMAGE_COLUMN: True, "reference_image": True, "ncc": ":.4f"},
    )
    figure.update_layout(showlegend=False)
    figure.update_yaxes(range=[0.0, max(float(rows[BER_METRIC].max()), metrics.RANDOM_GUESS_BER) + FPR_AXIS_MARGIN])
    _show_chart(
        figure,
        SERIES_AXIS_TITLE,
        BER_METRIC,
        "analysis-fpr-distribution",
        thresholds=report_mgr.ATTACKED_BER_THRESHOLDS,
        alt="Rozkład BER na obrazach nieznakowanych (plan FPR)",
    )


def _fpr_curve_chart(curve: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Empiryczna krzywa FPR(τ) wariantów (redundantny kolor, marker, styl linii) i referencja dwumianowa."""
    colors, _ = _series_styles(curve)
    dense = len(colors) > report_mgr.BAR_LABEL_MAX_ITEMS
    figure = go.Figure()
    for series_idx, label in enumerate(colors):
        sub = curve[curve[SERIES_COLUMN] == label]
        if sub.empty:
            continue
        symbol, dash = report_mgr.series_encoding(series_idx, backend="plotly")
        figure.add_trace(
            go.Scatter(
                x=sub[report_mgr.FPR_TAU_COLUMN],
                y=sub[metrics.FPR_COLUMN],
                mode="lines" if dense else "lines+markers",
                line={"color": colors[label], "width": LINE_WIDTH, "dash": dash},
                marker={"size": 7, "symbol": symbol, "color": colors[label]},
                name=label,
                hovertemplate=f"<b>{label}</b><br>Próg τ: %{{x:.2f}}<br><b>FPR:</b> %{{y:.3f}}<extra></extra>",
            )
        )
    if dense:
        figure.update_layout(showlegend=False)
    for capacity in sorted(summary["capacity_bits"].astype(int).unique()):
        figure.add_trace(
            go.Scatter(
                x=metrics.FPR_THRESHOLDS,
                y=[metrics.binomial_fpr(int(capacity), tau) for tau in metrics.FPR_THRESHOLDS],
                mode="lines",
                line={"dash": RANDOM_GUESS_LINE_DASH, "color": BINOMIAL_LINE_COLOR},
                name=f"referencja dwumianowa (K = {capacity})",
                hovertemplate=f"<b>referencja dwumianowa (K = {capacity})</b><br>Próg τ: %{{x:.2f}}<br>FPR: %{{y:.3e}}<extra></extra>",
            )
        )
    figure.add_vline(
        x=metrics.BER_MAX_ATTACKED,
        line_dash=THRESHOLD_LINE_DASH,
        line_color=THRESHOLD_LINE_COLOR,
        annotation_text=FPR_TAU_TEXT,
        annotation_position="top right",
    )
    figure.update_xaxes(range=[-FPR_TAU_AXIS_PADDING, metrics.RANDOM_GUESS_BER + FPR_TAU_AXIS_PADDING])
    figure.update_yaxes(range=[-0.02, 1.02])
    figure.update_layout(legend_title_text=SERIES_AXIS_TITLE)
    _show_chart(
        figure,
        FPR_TAU_AXIS_TITLE,
        None,
        "analysis-fpr-curve",
        y_title=FPR_AXIS_TITLE,
        alt="Empiryczna krzywa FPR w funkcji progu BER oraz referencja dwumianowa",
    )


def _fpr_dataframe(text: pd.DataFrame, alt: str) -> None:
    """Tabela tekstowa planu FPR (te same liczby co CLI i PDF) z nazwami algorytmów zamiast kluczy."""
    st.dataframe(report_mgr.with_plugin_names(text), hide_index=True, alt=alt)


def _render_signature_view(
    session: Path, series: tuple[report_mgr.SeriesKey, ...] | None, attacks: tuple[str, ...] | None
) -> None:
    """Widok „Weryfikacja podpisu”: kafelek każdego scenariusza ``detect_signature_scenarios`` wybranych wariantów.

    ``series`` i ``attacks`` – filtry „Konfiguracji wykresów” (``None`` – sesja wyłącznie z planem FPR, bez filtrów).
    """
    path = storage_mgr.signature_results_path(session)
    entries = _signature_scenario_tables(str(session), path.stat().st_mtime_ns, series, attacks) if path.is_file() else []
    if not entries:
        with ui.tile(ui.TILE_NEUTRAL, f"{SIGNATURE_TILE_PREFIX}-empty"):
            st.info("Brak wyników weryfikacji podpisu dla wybranych algorytmów i ataków.")
        return
    colorscale = ui.heatmap_colorscale()
    for index, (scenario, table) in enumerate(entries):
        _render_signature_scenario(scenario, table, f"{SIGNATURE_TILE_PREFIX}-{index}", colorscale)


@st.cache_data(show_spinner=False, max_entries=SCENARIO_CACHE_ENTRIES)
def _signature_scenario_tables(
    session: str,
    mtime_ns: int,
    series: tuple[report_mgr.SeriesKey, ...] | None,
    attacks: tuple[str, ...] | None,
) -> list[tuple[report_mgr.Scenario, pd.DataFrame]]:
    """Scenariusze ``detect_signature_scenarios`` wierszy ``select_results`` z tabelami ``signature_scenario_table``."""
    rows = report_mgr.select_results(storage_mgr.read_signature_results(Path(session)), series, attacks)
    return [
        (scenario, report_mgr.signature_scenario_table(rows, scenario)) for scenario in report_mgr.detect_signature_scenarios(rows)
    ]


@st.fragment
def _render_signature_scenario(scenario: report_mgr.Scenario, table: pd.DataFrame, key: str, colorscale: str) -> None:
    """Kafelek scenariusza podpisu: tytuł-zdanie, chipy (algorytmy, ``L``, ``r``, ``τ_L``, ``n``), wykres i tabela."""
    frame = _signature_frame(table)
    with ui.tile(ui.TILE_NEUTRAL, key):
        st.markdown(f"**{scenario.title}**")
        ui.badge_row(_signature_badges(table))
        if frame.empty:
            st.caption("Brak wierszy scenariusza.")
        else:
            SIGNATURE_CHARTS[scenario.kind](frame, scenario, key, colorscale)
            st.caption(SIGNATURE_NOTES[scenario.kind])
        ui.lazy_expander("Tabela scenariusza", f"{key}-table", partial(_signature_dataframe, table))


def _signature_frame(table: pd.DataFrame) -> pd.DataFrame:
    """Tabela scenariusza podpisu z etykietą wariantu (``SERIES_COLUMN``) i wariantu ataku z ``report_mgr``."""
    if table.empty:
        return table
    labels = {SERIES_COLUMN: table[report_mgr.PLUGIN_LABEL_COLUMN]}
    if report_mgr.ATTACK_LABEL_COLUMN in table.columns:
        labels[ATTACK_COLUMN] = table[report_mgr.ATTACK_LABEL_COLUMN]
    return table.assign(**labels)


def _signature_badges(table: pd.DataFrame) -> list[ui.Badge]:
    """Chipy kafelka podpisu jak w PDF: algorytmy, ``L``, ``r`` (pełne kopie w pojemności), ``τ_L`` i liczebność."""
    if table.empty:
        return []
    badges: list[ui.Badge] = [ui.plugin_chip(plugin) for plugin in dict.fromkeys(table[ui.PLUGIN_COLUMN])]
    lengths = ", ".join(str(value) for value in sorted(table["signature_bits"].astype(int).unique()))
    badges.append((f"L = {lengths}", "gray", ui.SIGNATURE_BITS_HELP))
    if "copies" in table.columns:
        badges.append((f"r = {report_mgr.format_count_range(table['copies'])}", "gray", ui.SIGNATURE_COPIES_HELP))
    taus = ", ".join(str(value) for value in sorted(table["tau_bits"].astype(int).unique()))
    badges.append((f"τ_L = {taus}", "gray", ui.SIGNATURE_TAU_HELP))
    if metrics.SUMMARY_COUNT_COLUMN in table.columns:
        badges.append((f"{metrics.SUMMARY_COUNT_COLUMN} = {report_mgr.format_count_range(table[metrics.SUMMARY_COUNT_COLUMN])}", "gray", COUNT_HELP))
    else:
        badges.append((f"obrazy: {table[report_mgr.IMAGE_COLUMN].nunique()}", "gray"))
    return badges


def _share_columns(flag: str) -> tuple[str, str, str, str]:
    """Kolumny udziału ``flag`` (``verified``/``exact``) w ``signature_summary``: liczba, udział, granice 95% CI Wilsona."""
    share = f"{flag}{report_mgr.SIGNATURE_SHARE_SUFFIX}"
    return (
        f"{flag}{report_mgr.SIGNATURE_COUNT_SUFFIX}",
        share,
        f"{share}{report_mgr.CI_LOW_SUFFIX}",
        f"{share}{report_mgr.CI_HIGH_SUFFIX}",
    )


def _signature_matrix_chart(frame: pd.DataFrame, _scenario: report_mgr.Scenario, key: str, colorscale: str) -> None:
    """Dwie mapy ciepła algorytm × atak (udział potwierdzonych i dokładnych, zakres 0–1) z adnotacją ``k/n``.

    Mapy leżą jedna pod drugą na pełną szerokość jak macierz średniego BER: obok siebie (układ PDF) etykiety
    wariantów ataku i adnotacje ``k/n`` przestają się mieścić przy powiększonej czcionce z okna „Styl”.
    """
    series = list(dict.fromkeys(frame[SERIES_COLUMN]))
    attacks = list(dict.fromkeys(frame.sort_values("attack", key=report_mgr.attack_rank, kind="stable")[ATTACK_COLUMN]))
    height = max(CHART_HEIGHT, BER_MATRIX_ROW_HEIGHT * len(series) + BER_MATRIX_PADDING)
    for flag in report_mgr.SIGNATURE_FLAGS:
        st.markdown(f"**{report_mgr.SIGNATURE_SHARE_TITLES[flag]}**")
        figure = _signature_share_heatmap(frame, flag, series, attacks, colorscale)
        _show_chart(
            figure,
            ATTACK_AXIS_TITLE,
            None,
            f"{key}-{flag}",
            y_title=SERIES_AXIS_TITLE,
            height=height,
            alt=f"Mapa ciepła: {report_mgr.SIGNATURE_SHARE_TITLES[flag]} dla {len(series)} wariantów i {len(attacks)} ataków",
        )


def _signature_share_heatmap(
    frame: pd.DataFrame, flag: str, series: Sequence[str], attacks: Sequence[str], colorscale: str
) -> go.Figure:
    """Mapa ciepła udziału ``flag`` w skali barw z okna „Styl” z kontrastowym tekstem ``k/n`` w komórkach."""
    resolved = report_mgr.resolve_heatmap_colorscale(colorscale)
    count_column, share_column, _, _ = _share_columns(flag)
    shares = _matrix(frame, share_column, series, attacks).to_numpy(dtype=float)
    successes = _matrix(frame, count_column, series, attacks).to_numpy(dtype=float)
    counts = _matrix(frame, metrics.SUMMARY_COUNT_COLUMN, series, attacks).to_numpy(dtype=float)
    annotations = [
        {
            "x": col,
            "y": row,
            "text": f"{int(successes[row, col])}/{int(counts[row, col])}",
            "showarrow": False,
            "font": {"color": report_mgr.heatmap_cell_text_color(float(shares[row, col]), 0.0, 1.0, resolved), "size": 11},
        }
        for row, col in np.ndindex(shares.shape)
        if np.isfinite(shares[row, col])
    ]
    figure = go.Figure(
        go.Heatmap(
            z=shares,
            x=list(range(len(attacks))),
            y=list(range(len(series))),
            zmin=0.0,
            zmax=1.0,
            colorscale=_plotly_colorscale(resolved),
            customdata=np.dstack(
                [
                    np.broadcast_to(np.array(attacks, dtype=object)[None, :], shares.shape),
                    np.broadcast_to(np.array(series, dtype=object)[:, None], shares.shape),
                    successes,
                    counts,
                ]
            ),
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>%{customdata[0]}<br><b>Udział:</b> %{z:.2f}"
                "<br>k/n: %{customdata[2]:.0f}/%{customdata[3]:.0f}<extra></extra>"
            ),
            colorbar={"title": {"text": SIGNATURE_AXIS_SHARE}},
            hoverongaps=False,
        )
    )
    _add_missing_cells(figure, shares, series, attacks)
    figure.update_xaxes(tickmode="array", tickvals=list(range(len(attacks))), ticktext=list(attacks), automargin=True)
    figure.update_yaxes(tickmode="array", tickvals=list(range(len(series))), ticktext=list(series), autorange="reversed", automargin=True)
    figure.update_layout(annotations=annotations)
    return figure


def _signature_gain_chart(frame: pd.DataFrame, _scenario: report_mgr.Scenario, key: str, _colorscale: str) -> None:
    """BER podpisu po głosowaniu względem BER kanału: punkty grup z 95% CI, ``P_rep(p, r)``, ``y = x`` i ``τ_L / L``."""
    theme = _chart_theme()
    figure = go.Figure()
    for index, copies in enumerate(sorted(frame["copies"].astype(int).unique())):
        curve = report_mgr.repetition_curve(int(copies))
        figure.add_trace(
            go.Scatter(
                x=curve[report_mgr.SIGNATURE_CHANNEL_COLUMN],
                y=curve[report_mgr.SIGNATURE_THEORY_COLUMN],
                mode="lines",
                line={"color": theme.reference_border, "width": 1.6, "dash": SIGNATURE_THEORY_DASHES[index % len(SIGNATURE_THEORY_DASHES)]},
                name=f"teoria P_rep(p, r = {copies})",
                hovertemplate=f"<b>P_rep(p, r = {copies})</b><br>p: %{{x:.3f}}<br>P_rep: %{{y:.4f}}<extra></extra>",
            )
        )
    figure.add_trace(
        go.Scatter(
            x=[0.0, metrics.RANDOM_GUESS_BER],
            y=[0.0, metrics.RANDOM_GUESS_BER],
            mode="lines",
            line={"color": THRESHOLD_LINE_COLOR, "width": 1.2, "dash": "dashdot"},
            name=SIGNATURE_DIAGONAL_LABEL,
            hoverinfo="skip",
        )
    )
    colors, _ = _series_styles(frame)
    for series_index, label in enumerate(colors):
        part = frame[frame[SERIES_COLUMN] == label]
        symbol, _ = report_mgr.series_encoding(series_index, backend="plotly")
        x_low, x_high = _ci_offsets(part, "raw_ber")
        y_low, y_high = _ci_offsets(part, "signature_ber")
        figure.add_trace(
            go.Scatter(
                x=part[f"raw_ber{report_mgr.MEAN_SUFFIX}"],
                y=part[f"signature_ber{report_mgr.MEAN_SUFFIX}"],
                mode="markers",
                marker={"size": SWEEP_POINT_SIZE, "symbol": symbol, "color": colors[label], "line": {"color": theme.point_border, "width": 1}},
                error_x={"type": "data", "array": x_high, "arrayminus": x_low, "color": colors[label], "thickness": 1.2},
                error_y={"type": "data", "array": y_high, "arrayminus": y_low, "color": colors[label], "thickness": 1.2},
                name=label,
                customdata=np.column_stack([part[ATTACK_COLUMN], part["copies"], part[metrics.SUMMARY_COUNT_COLUMN]]),
                hovertemplate=(
                    f"<b>{label}</b><br>%{{customdata[0]}}<br>BER kanału: %{{x:.4f}}<br>BER podpisu: %{{y:.4f}}"
                    f"<br>r: %{{customdata[1]}}<br>{metrics.SUMMARY_COUNT_COLUMN}: %{{customdata[2]}}<extra></extra>"
                ),
            )
        )
    length = int(frame["signature_bits"].iloc[0])
    tau_bits = int(frame["tau_bits"].iloc[0])
    figure.update_xaxes(range=[-0.01, metrics.RANDOM_GUESS_BER + 0.03])
    figure.update_yaxes(range=list(SIGNATURE_GAIN_RANGE))
    figure.update_layout(legend_title_text=SERIES_AXIS_TITLE)
    _show_chart(
        figure,
        SIGNATURE_AXIS_RAW_BER,
        BER_METRIC,
        key,
        y_title=SIGNATURE_AXIS_SIGNATURE_BER,
        thresholds=[report_mgr.Threshold(tau_bits / length, f"τ_L / L = {tau_bits}/{length} (próg weryfikacji)")],
        alt="BER podpisu po głosowaniu względem BER kanału z krzywą teorii P_rep i przekątną bez głosowania",
    )


def _ci_offsets(part: pd.DataFrame, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Długości wąsów 95% CI (w dół, w górę) średniej ``metric`` grup; brak przedziału (``n = 1``) – zero."""
    mean = part[f"{metric}{report_mgr.MEAN_SUFFIX}"].astype(float)
    low = (mean - part[f"{metric}{report_mgr.CI_LOW_SUFFIX}"].astype(float)).fillna(0.0).clip(lower=0.0)
    high = (part[f"{metric}{report_mgr.CI_HIGH_SUFFIX}"].astype(float) - mean).fillna(0.0).clip(lower=0.0)
    return low.to_numpy(dtype=float), high.to_numpy(dtype=float)


def _signature_hamming_chart(frame: pd.DataFrame, _scenario: report_mgr.Scenario, key: str, _colorscale: str) -> None:
    """Histogram udziału obrazów według ``HD`` dla grup podpisanych i nieznakowanych z ``Bin(L, 1/2)`` i progiem ``τ_L``."""
    palette = _chart_theme().plugin_palette
    length = int(frame["signature_bits"].max())
    tau_bits = int(frame["tau_bits"].iloc[0])
    figure = go.Figure()
    for index, group in enumerate(report_mgr.SIGNATURE_HAMMING_GROUPS):
        values = frame.loc[frame[report_mgr.SIGNATURE_HAMMING_GROUP_COLUMN] == group, "hamming"].astype(int)
        if values.empty:
            continue
        shares = values.value_counts(normalize=True).sort_index()
        figure.add_trace(
            go.Bar(
                x=shares.index.to_numpy(),
                y=shares.to_numpy(),
                name=f"{group} (n = {len(values)})",
                marker={"color": palette[index % len(palette)]},
                opacity=SIGNATURE_HISTOGRAM_OPACITY,
                hovertemplate=f"<b>{group}</b><br>HD: %{{x}}<br>{SIGNATURE_AXIS_SHARE}: %{{y:.3f}}<extra></extra>",
            )
        )
    reference = report_mgr.hamming_reference(length)
    figure.add_trace(
        go.Scatter(
            x=reference["hamming"],
            y=reference[report_mgr.SIGNATURE_PROBABILITY_COLUMN],
            mode="lines",
            line={"color": BINOMIAL_LINE_COLOR, "dash": RANDOM_GUESS_LINE_DASH},
            name=f"Bin(L = {length}, 1/2) – odczyt losowy",
            hovertemplate="HD: %{x}<br>P: %{y:.4f}<extra></extra>",
        )
    )
    figure.add_vline(
        x=tau_bits,
        line_dash=THRESHOLD_LINE_DASH,
        line_color=THRESHOLD_LINE_COLOR,
        annotation_text=f"τ_L = {tau_bits}",
        annotation_position="top right",
    )
    figure.update_layout(barmode="overlay", bargap=0.0)
    figure.update_xaxes(range=[-1.0, length + 1.0])
    _show_chart(
        figure,
        f"Odległość Hamminga HD od podpisu wzorcowego [bity, L = {length}]",
        None,
        key,
        y_title=SIGNATURE_AXIS_SHARE,
        alt="Histogram odległości Hamminga podpisu dla obrazów podpisanych i nieznakowanych z rozkładem Bin(L, 1/2)",
    )


def _signature_param_chart(frame: pd.DataFrame, scenario: report_mgr.Scenario, key: str, _colorscale: str) -> None:
    """Udział podpisów potwierdzonych i odczytów dokładnych w funkcji parametru ataku: łamane z 95% CI Wilsona."""
    colors, _ = _series_styles(frame)
    flags = report_mgr.SIGNATURE_FLAGS
    figure = make_subplots(
        rows=1,
        cols=len(flags),
        shared_yaxes=True,
        subplot_titles=[report_mgr.SIGNATURE_SHARE_TITLES[flag] for flag in flags],
    )
    for column, flag in enumerate(flags, start=1):
        count_column, share_column, low_column, high_column = _share_columns(flag)
        for series_index, label in enumerate(colors):
            part = frame[frame[SERIES_COLUMN] == label].sort_values(report_mgr.VALUE_COLUMN, key=pd.to_numeric)
            symbol, dash = report_mgr.series_encoding(series_index, backend="plotly")
            values = part[share_column].astype(float)
            figure.add_trace(
                go.Scatter(
                    x=pd.to_numeric(part[report_mgr.VALUE_COLUMN]),
                    y=values,
                    mode="lines+markers",
                    line={"color": colors[label], "width": LINE_WIDTH, "dash": dash},
                    marker={"size": SWEEP_POINT_SIZE, "symbol": symbol, "color": colors[label]},
                    error_y={
                        "type": "data",
                        "array": (part[high_column].astype(float) - values).clip(lower=0.0),
                        "arrayminus": (values - part[low_column].astype(float)).clip(lower=0.0),
                        "color": colors[label],
                        "thickness": 1.2,
                    },
                    name=label,
                    legendgroup=label,
                    showlegend=column == 1,
                    customdata=np.column_stack([part[count_column], part[metrics.SUMMARY_COUNT_COLUMN]]),
                    hovertemplate=(
                        f"<b>{label}</b><br>{scenario.attack}.{scenario.param}: %{{x}}<br>Udział: %{{y:.3f}}"
                        "<br>k/n: %{customdata[0]}/%{customdata[1]}<extra></extra>"
                    ),
                ),
                row=1,
                col=column,
            )
        figure.update_xaxes(title_text=f"{scenario.attack}.{scenario.param}", row=1, col=column)
    figure.update_yaxes(range=list(SIGNATURE_SHARE_RANGE))
    _show_chart(
        figure,
        "",
        None,
        key,
        y_title=SIGNATURE_AXIS_SHARE,
        alt=f"Udział podpisów potwierdzonych i odczytów dokładnych w funkcji {scenario.attack}.{scenario.param}",
    )


def _signature_false_chart(frame: pd.DataFrame, _scenario: report_mgr.Scenario, key: str, _colorscale: str) -> None:
    """Udział fałszywych potwierdzeń na obrazach nieznakowanych z 95% CI Wilsona względem ``P_fa(τ_L)``."""
    colors, _ = _series_styles(frame)
    count_column, share_column, low_column, high_column = _share_columns("verified")
    figure = go.Figure()
    for series_index, label in enumerate(colors):
        part = frame[frame[SERIES_COLUMN] == label]
        symbol, _ = report_mgr.series_encoding(series_index, backend="plotly")
        values = part[share_column].astype(float)
        figure.add_trace(
            go.Scatter(
                x=[label] * len(part),
                y=values,
                mode="markers+text",
                marker={"size": LARGE_POINT_SIZE, "symbol": symbol, "color": colors[label]},
                error_y={
                    "type": "data",
                    "array": (part[high_column].astype(float) - values).clip(lower=0.0),
                    "arrayminus": (values - part[low_column].astype(float)).clip(lower=0.0),
                    "color": colors[label],
                    "thickness": 1.4,
                },
                text=[f"{int(k)}/{int(n)}" for k, n in zip(part[count_column], part[metrics.SUMMARY_COUNT_COLUMN])],
                textposition="middle right",
                textfont={"size": DIRECT_LABEL_FONT_SIZE},
                name=label,
                showlegend=False,
                hovertemplate=f"<b>{label}</b><br>Udział: %{{y:.4f}}<extra></extra>",
            )
        )
    probabilities = sorted(frame[report_mgr.P_FA_COLUMN].astype(float).unique())
    highest = max(float(frame[high_column].astype(float).max()), *probabilities)
    figure.update_yaxes(range=[0.0, highest * 1.15 + 1e-6])
    _show_chart(
        figure,
        SERIES_AXIS_TITLE,
        None,
        key,
        y_title=SIGNATURE_AXIS_FALSE,
        thresholds=[
            report_mgr.Threshold(value, f"P_fa(τ_L) = {value:.1e} (α = {metrics.FPR_TARGET:.1%})") for value in probabilities
        ],
        alt="Udział fałszywych potwierdzeń podpisu na obrazach nieznakowanych z teoretycznym P_fa",
    )


SIGNATURE_CHARTS: Mapping[str, Callable[[pd.DataFrame, report_mgr.Scenario, str, str], None]] = {
    report_mgr.SCENARIO_SIGNATURE_MATRIX: _signature_matrix_chart,
    report_mgr.SCENARIO_SIGNATURE_GAIN: _signature_gain_chart,
    report_mgr.SCENARIO_SIGNATURE_HAMMING: _signature_hamming_chart,
    report_mgr.SCENARIO_SIGNATURE_PARAM: _signature_param_chart,
    report_mgr.SCENARIO_SIGNATURE_FALSE: _signature_false_chart,
}


def _signature_dataframe(table: pd.DataFrame) -> None:
    """Tabela scenariusza podpisu: udziały i średnie w formacie CLI (``format_signature_summary``) albo wiersze ``HD``."""
    if f"verified{report_mgr.SIGNATURE_SHARE_SUFFIX}" in table.columns:
        text = report_mgr.with_plugin_names(report_mgr.format_signature_summary(table, line_separator=" "))
        if report_mgr.P_FA_COLUMN in table.columns:
            text[report_mgr.P_FA_COLUMN] = [f"{value:.2e}" for value in table[report_mgr.P_FA_COLUMN].astype(float)]
        st.dataframe(text, hide_index=True, alt="Tabela scenariusza weryfikacji podpisu")
        st.caption(report_mgr.SIGNATURE_LEGEND)
        return
    st.dataframe(
        report_mgr.with_plugin_names(table) if not table.empty else table,
        hide_index=True,
        alt="Wiersze signature_results.csv scenariusza rozkładu odległości Hamminga",
    )


def _render_summary(session: Path, results: pd.DataFrame, signature_results: pd.DataFrame | None = None) -> None:
    """Raport zbiorczy na samym dole widoku z podziałem na podrodziny ataków i surowymi danymi ``results.csv``.

    Sesja podpisu dostaje pod raportem tabelę ``report_mgr.signature_summary`` (jak CLI ``report``).
    """
    summary = ui.session_summary(session)
    subfamily_table = report_mgr.subfamily_summary_table(results)
    with ui.tile(ui.TILE_NEUTRAL, "analysis-summary"):
        st.subheader("Raport zbiorczy")
        if not subfamily_table.empty:
            st.markdown("**Odporność według podrodzin ataków (równe ważenie kategorii, `k` = liczba kategorii)**")
            st.dataframe(subfamily_table, hide_index=True, alt="Odporność algorytmów według podrodzin ataków")
        st.caption(
            f"Grupowanie po {', '.join(metrics.SUMMARY_GROUP_COLUMNS)}; w komórkach metryk średnia ± odchylenie "
            f"standardowe próbkowe i {metrics.CONFIDENCE_LEVEL:.0%} przedział ufności średniej po obrazach [dolna; górna] "
            "(t-Studenta, przycięty do dziedziny metryki; brak przy n = 1), "
            f"{metrics.SUMMARY_COUNT_COLUMN} – liczba wierszy grupy (obrazów)."
        )
        if summary is not None:
            table = report_mgr.with_plugin_names(report_mgr.format_summary(summary, line_separator=" "))
            column_config = {
                metric: st.column_config.TextColumn(
                    metric, help=f"średnia ± odchylenie standardowe [{metrics.CONFIDENCE_LEVEL:.0%} CI]"
                )
                for metric in metrics.SUMMARY_VALUE_COLUMNS
            }
            st.dataframe(table, hide_index=True, column_config=column_config, alt="Raport zbiorczy: średnie metryk i przedziały ufności")
        if signature_results is not None and not signature_results.empty:
            st.markdown(f"**{report_mgr.TITLE_SIGNATURE_SUMMARY}**")
            signature_text = report_mgr.format_signature_summary(report_mgr.signature_summary(signature_results), line_separator=" ")
            st.dataframe(
                report_mgr.with_plugin_names(signature_text),
                hide_index=True,
                alt="Weryfikacja podpisu: udziały podpisów potwierdzonych i odczytów dokładnych z 95% CI Wilsona",
            )
            st.caption(report_mgr.SIGNATURE_LEGEND)
        ui.lazy_expander(
            f"Surowe dane pomiarowe ({storage_mgr.RESULTS_NAME})", "analysis-summary-raw", partial(ui.results_table, results)
        )


render()
