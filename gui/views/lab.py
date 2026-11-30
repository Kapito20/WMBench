"""Zakładka Lab: planowanie i uruchamianie analiz – analiza pojedyncza albo badanie statystyczne folderu.

Odpowiedniki CLI: ``run``, ``benchmark``, ``benchmark --fpr`` i ``fpr``,
funkcje silnika ``engine.run()``, ``engine.benchmark()`` i ``engine.evaluate_fpr()``.
„Plan analizy” wyznacza funkcję silnika, nośnik (obraz albo folder)
i wymagania gotowości wobec konfiguracji wspólnej z Osadzanie i Atak: obrazu lub
folderu, ładunku, listy algorytmów i listy ataków z zakresami parametrów. Wyniki badania
statystycznego prezentuje zakładka Analiza; pod panelem Lab pokazuje macierz wizualną etapów
bieżącej sesji.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from core import engine, metrics, payload_mgr, report_mgr, storage_mgr
from gui import views as ui

VIEW_KEY: str = "lab"
PANEL_KEY: str = "lab-panel"
PREVIEW_IMAGE_KEY: str = "lab-preview-image"
PREVIEW_PLUGIN_KEY: str = "lab-preview-plugin"
PREVIEW_ATTACK_KEY: str = "lab-preview-attack"
PREVIEW_PAGE_KEY: str = "lab-preview-page"
FPR_BENCHMARK_KEY: str = ui.CONFIG_FPR_BENCHMARK_KEY
FPR_RANDOM_SWITCH_KEY: str = "lab-fpr-switch-random"
PRESET_LOAD_SELECT_KEY: str = "lab-preset-load-select"
PRESET_NOTICE_KEY: str = "lab-preset-notice"
PRESET_WARNINGS_KEY: str = "lab-preset-warnings"
PRESET_ERROR_KEY: str = "lab-preset-error"
NO_ATTACK_PLACEHOLDER: str = f"Bez ataku (wariant {metrics.NO_ATTACK})"
ANALYSIS_PAGE: str = "views/analysis.py"
SESSION_QUERY: str = "session"
PLAN_QUERY: str = "plan"
PLAN_OPEN: str = "1"
CONFIGURATION_COLUMNS: int = 3
FPR_NON_BLIND_MIN_IMAGES: int = 2

PLAN_SINGLE: str = ui.PLAN_SINGLE
PLAN_COMPARE: str = ui.PLAN_COMPARE
PLAN_ATTACK_SWEEP: str = ui.PLAN_ATTACK_SWEEP
PLAN_PLUGIN_SWEEP: str = ui.PLAN_PLUGIN_SWEEP
PLAN_FPR: str = ui.PLAN_FPR
PLAN_PRESET: str = ui.PLAN_PRESET
PLANS: tuple[str, ...] = (PLAN_SINGLE, PLAN_COMPARE, PLAN_ATTACK_SWEEP, PLAN_PLUGIN_SWEEP, PLAN_FPR)
PLAN_OPTIONS: tuple[str, ...] = (*PLANS, PLAN_PRESET)
PRESET_PLAN_TO_LABEL: Mapping[str, str] = ui.PRESET_PLAN_TO_LABEL
LABEL_TO_PRESET_PLAN: Mapping[str, str] = ui.LABEL_TO_PRESET_PLAN
PLAN_DESCRIPTIONS: Mapping[str, str] = {
    PLAN_SINGLE: (
        "Jeden obraz nośny, algorytmy z listy i lista ataków w jednym przebiegu embed → attack → extract z oceną: "
        "macierz wizualna etapów poniżej i tabela metryk bieżącej sesji."
    ),
    PLAN_COMPARE: (
        "Każdy algorytm z listy (także ten sam algorytm z innymi parametrami) przetwarza ten sam folder i tę samą "
        "listę ataków; lista startuje od 8 ataków z parametrami domyślnymi."
    ),
    PLAN_ATTACK_SWEEP: (
        f"Algorytmy z listy i lista ataków, w której co najmniej jeden atak jednoetapowy (nie kaskada) ma włączony "
        f"zakres parametru siły („Zakres parametru” w kafelku ataku, co najmniej {report_mgr.MIN_SWEEP_VALUES} "
        "wartości start..stop..step): zakresy można ustawiać niezależnie na wielu atakach."
    ),
    PLAN_PLUGIN_SWEEP: (
        f"Co najmniej jeden algorytm z listy z włączonym zakresem parametru („Zakres parametru” w kafelku algorytmu, "
        f"co najmniej {report_mgr.MIN_SWEEP_VALUES} wartości): PSNR i SSIM (wariant none) oraz BER na liście ataków "
        "w funkcji wartości parametru. Zakresy można ustawiać niezależnie na wielu kafelkach (także dla drugiego "
        "parametru tego samego algorytmu)."
    ),
    PLAN_FPR: (
        "Odczyt ładunku każdym algorytmem z listy z nieznakowanych obrazów folderu (bez osadzania i ataków): "
        "fałszywe alarmy BER ≤ τ, krzywa FPR(τ) i referencja dwumianowa. Przełącznik dołącza "
        "benchmark z listą ataków na tych samych obrazach – zestawienie TPR@FPR."
    ),
    PLAN_PRESET: (
        "Wybierz zapisany preset analizy i wczytaj go jednym kliknięciem – po załadowaniu "
        "widok automatycznie przełączy się do panelu odpowiedniego planu. Zapis i usuwanie presetów znajdziesz "
        "w zakładce Sesja."
    ),
}
PLAN_HELP: str = (
    "Analiza pojedyncza – jeden obraz (CLI run); pozostałe plany – badanie statystyczne folderu obrazów "
    "(CLI benchmark albo fpr) z wykresami w zakładce Analiza."
)
ACTION_SINGLE: str = "Uruchom analizę"
ACTION_STUDY: str = "Uruchom badanie"
FPR_ONLY_ATTACKS_NOTE: str = (
    "Plan FPR odczytuje znak z obrazów nieznakowanych bez ataków: lista ataków nie jest używana, "
    "dopóki przełącznik „Dołącz benchmark z listą ataków (TPR@FPR)” jest wyłączony."
)
COMPARE_MIN_PLUGINS: int = 2


@dataclass(frozen=True)
class PlanContract:
    """Zamknięty kontrakt planu analizy w Lab."""

    uses_folder: bool
    min_plugins: int
    allow_plugin_ranges: bool
    allow_attack_ranges: bool
    requires_plugin_sweep: bool = False
    requires_attack_sweep: bool = False
    is_fpr: bool = False


PLAN_CONTRACTS: Mapping[str, PlanContract] = {
    PLAN_SINGLE: PlanContract(
        uses_folder=False,
        min_plugins=1,
        allow_plugin_ranges=False,
        allow_attack_ranges=False,
    ),
    PLAN_COMPARE: PlanContract(
        uses_folder=True,
        min_plugins=COMPARE_MIN_PLUGINS,
        allow_plugin_ranges=False,
        allow_attack_ranges=False,
    ),
    PLAN_ATTACK_SWEEP: PlanContract(
        uses_folder=True,
        min_plugins=1,
        allow_plugin_ranges=False,
        allow_attack_ranges=True,
        requires_attack_sweep=True,
    ),
    PLAN_PLUGIN_SWEEP: PlanContract(
        uses_folder=True,
        min_plugins=1,
        allow_plugin_ranges=True,
        allow_attack_ranges=False,
        requires_plugin_sweep=True,
    ),
    PLAN_FPR: PlanContract(
        uses_folder=True,
        min_plugins=1,
        allow_plugin_ranges=False,
        allow_attack_ranges=False,
        is_fpr=True,
    ),
}


@dataclass(frozen=True)
class StudySize:
    """Szacowany rozmiar badania dla podglądu przed uruchomieniem."""

    images: int
    plugin_variants: int
    attack_variants: int

    @property
    def rows(self) -> int:
        """Łączna liczba wierszy ``results.csv`` (``attack_variants`` obejmuje wariant ``none``)."""
        return self.images * self.plugin_variants * self.attack_variants


@dataclass(frozen=True)
class AnalysisRequest:
    """Plan i argumenty silnika z konfiguracji wspólnej po kliknięciu przycisku akcji.

    Analiza pojedyncza – ``engine.run()`` na obrazie ``source``; pozostałe plany –
    ``engine.benchmark()`` na folderze ``source`` (plan FPR z ``with_attacks`` – z ``fpr=True``),
    a plan FPR bez ``with_attacks`` – wyłącznie ``engine.evaluate_fpr()``.
    """

    plan: str
    source: Path
    config: ui.SharedConfiguration
    with_attacks: bool


def render() -> None:
    """Konfiguracja analizy z planem (panel zwijany) | macierz wizualna etapów | tabela metryk | przejście do Analiza."""
    ui.page_header(
        "Lab – Planer analiz",
        "Lab planuje i uruchamia analizę: pojedynczą (jeden obraz) albo badanie statystyczne folderu (porównanie "
        "algorytmów, przebieg parametru ataku lub algorytmu, FPR); nowa analiza zachowuje bieżącą sesję jako "
        "sesję poprzednią.",
    )
    _apply_queries()
    plugins = engine.discover_plugins()
    with ui.panel("Konfiguracja analizy", PANEL_KEY, expanded=not _has_session_results(storage_mgr.current_dir())):
        request = _render_configuration(plugins)
    if request is not None:
        _run(request)
    manifest = ui.current_manifest()
    results = ui.current_results()
    _render_stage_grid(manifest, results)
    if results is not None:
        with ui.tile(ui.TILE_NEUTRAL, "lab-results"):
            st.subheader("Tabela metryk")
            ui.results_table(results)
    if _has_session_results(storage_mgr.current_dir()):
        ui.stage_links(
            [
                ui.StageLink(
                    ANALYSIS_PAGE,
                    "Przejdź do zakładki Analiza",
                    {SESSION_QUERY: ui.CURRENT_SESSION_LABEL},
                    "Kafelki scenariuszy, kafelek FPR i raport zbiorczy bieżącej sesji.",
                )
            ]
        )


def _apply_queries() -> None:
    """Parametr ``plan=1`` (przycisk „Zaplanuj badanie” w ``Menu``) otwiera panel; stosowany jednorazowo."""
    plan = st.query_params.get(PLAN_QUERY)
    if plan is None:
        return
    del st.query_params[PLAN_QUERY]
    if plan == PLAN_OPEN:
        st.session_state[PANEL_KEY] = True


def _has_session_results(session: Path) -> bool:
    return storage_mgr.results_path(session).is_file() or storage_mgr.fpr_results_path(session).is_file()


def _render_configuration(plugins: Mapping[str, engine.PluginInfo]) -> AnalysisRequest | None:
    """Kreator 3-kolumnowy (Wariant 2B) z szóstą opcją „Wczytaj preset” w pasku planów i kontraktami planów.

    Wybranie opcji „Wczytaj preset” pokazuje kompaktowy wybór presetu z ``workspace/presets/``; po kliknięciu
    „Wczytaj preset” konfiguracja trafia do stanu, a pasek planów automatycznie przełącza się do docelowego
    planu analizy. Zapis i usuwanie presetów realizuje zakładka Sesja.

    Returns:
        Żądanie analizy po kliknięciu przycisku akcji (przycisk zwija panel), inaczej ``None``.
    """
    _show_preset_feedback()
    plan = ui.plan_control(PLAN_OPTIONS, PLAN_DESCRIPTIONS, PLAN_HELP)
    if plan == PLAN_PRESET:
        _render_preset_loader(plugins)
        return None
    contract = PLAN_CONTRACTS[plan]
    if contract.is_fpr:
        ui._seed(FPR_BENCHMARK_KEY, False)
        with_attacks = st.toggle(
            "Dołącz benchmark z listą ataków (TPR@FPR)",
            key=FPR_BENCHMARK_KEY,
            help=(
                "Wyłączony: wyłącznie odczyt z nieznakowanych obrazów (lista ataków nieużywana). "
                "Włączony: osadzenie, lista ataków i ekstrakcja, a potem plan FPR na tych samych nośnikach."
            ),
        )
    else:
        with_attacks = True
    source_column, payload_column, methods_column = st.columns(CONFIGURATION_COLUMNS)
    with source_column, ui.tile(ui.TILE_INPUT, "lab-step-source", fill_row=True):
        source = _render_source_step(plan)
    with payload_column, ui.tile(ui.TILE_INPUT, "lab-step-payload", fill_row=True):
        st.markdown("**Profil i ładunek**")
        payload = ui.payload_step(VIEW_KEY)
        if contract.is_fpr and payload.mode == engine.PAYLOAD_LOGO:
            st.button(
                f"Przełącz na random (seed={payload_mgr.DEFAULT_RANDOM_SEED})",
                key=FPR_RANDOM_SWITCH_KEY,
                type="secondary",
                width="stretch",
                help=(
                    "Ustawia tryb ładunku random z ziarnem 42 – rekomendowany w planie FPR dla zgodności "
                    "z teoretyczną referencją dwumianową Bin(K, 1/2)."
                ),
                on_click=_switch_to_fpr_random,
            )
    preview = _preview_source(plan, source)
    with methods_column, ui.tile(ui.TILE_INPUT, "lab-step-methods", fill_row=True):
        st.markdown("**Algorytmy**")
        plugin_entries = ui.plugin_steps(plugins, allow_ranges=contract.allow_plugin_ranges)
        st.divider()
        st.markdown("**Ataki i kaskady**")
        if with_attacks:
            attack_entries = ui.attack_list_control(ui.CONFIG_PREFIX, preview, default=ui.default_attacks())
            st.caption(ui.NONE_VARIANT_NOTE)
        else:
            attack_entries = []
            st.caption(FPR_ONLY_ATTACKS_NOTE)

    st.markdown(f"**Algorytmy ({len(plugin_entries)})**")
    if plugin_entries:
        plugin_choice = ui.plugin_queue_tiles(
            plugin_entries,
            plugins,
            ui.CONFIG_PREFIX,
            allow_ranges=contract.allow_plugin_ranges,
            min_range_values=report_mgr.MIN_SWEEP_VALUES if contract.requires_plugin_sweep else ui.RANGE_MIN_VALID_VALUES,
            warn_dense=False,
        )
    else:
        plugin_choice = ui.PluginChoice([])
        st.caption("Dodaj algorytm w kolumnie „Algorytmy”, aby skonfigurować jego parametry.")

    if with_attacks:
        st.markdown(f"**Ataki i kaskady ({len(attack_entries)})**")
        attack_choice = ui.cascade_grid(
            ui.CONFIG_PREFIX,
            attack_entries,
            st.container(),
            editable=preview is not None,
            allow_ranges=contract.allow_attack_ranges,
            min_range_values=report_mgr.MIN_SWEEP_VALUES if contract.requires_attack_sweep else ui.RANGE_MIN_VALID_VALUES,
            warn_dense=False,
        )
    else:
        attack_choice = ui.AttackChoice([])

    config = ui.shared_configuration(
        plugins,
        allow_plugin_ranges=contract.allow_plugin_ranges,
        allow_attack_ranges=contract.allow_attack_ranges,
    )
    engine_source = _plan_source(plan, config)
    if contract.allow_plugin_ranges or contract.allow_attack_ranges:
        size = _study_size(plan, engine_source, plugin_choice, attack_choice, config, plugins, with_attacks)
        if size is not None and size.images > 0 and size.plugin_variants > 0:
            st.caption(_format_study_size(size))
    distinct = ui.queue_distinct(config.plugins)
    ready = ui.action_ready(_missing_choices(plan, engine_source, plugin_choice, attack_choice, config, plugins))
    for warning in _plan_warnings(plan, plugin_choice, attack_choice, config, plugins):
        st.warning(warning)
    clicked = st.button(
        ACTION_SINGLE if plan == PLAN_SINGLE else ACTION_STUDY,
        type="primary",
        width="stretch",
        disabled=not (ready and distinct),
        on_click=ui.collapse_panel,
        args=(PANEL_KEY,),
    )
    if engine_source is not None and config.plugins:
        st.caption(f"Odpowiednik CLI: {_inline_code(_cli_command(plan, engine_source, config, with_attacks))}")
    if not clicked or engine_source is None:
        return None
    return AnalysisRequest(plan, engine_source, config, with_attacks)


def _show_preset_feedback() -> None:
    notice = st.session_state.pop(PRESET_NOTICE_KEY, None)
    if notice:
        st.success(notice)
    error = st.session_state.pop(PRESET_ERROR_KEY, None)
    if error:
        st.error(error)
    for warning in st.session_state.pop(PRESET_WARNINGS_KEY, []):
        st.warning(warning)


def _render_preset_loader(plugins: Mapping[str, engine.PluginInfo]) -> None:
    """Szósta opcja paska planów: wybór presetu z ``workspace/presets/`` i załadowanie do panelu jego planu."""
    presets = storage_mgr.list_presets()
    with ui.tile(ui.TILE_INPUT, "lab-preset-load"):
        st.markdown("**Zapisane presety analizy**")
        if not presets:
            st.info("Brak zapisanych presetów. Zapisz konfigurację jako preset w zakładce Sesja.")
            return
        if st.session_state.get(PRESET_LOAD_SELECT_KEY) not in presets:
            st.session_state[PRESET_LOAD_SELECT_KEY] = presets[0]
        selected = st.selectbox(
            "Preset analizy",
            presets,
            key=PRESET_LOAD_SELECT_KEY,
            help="Po kliknięciu „Wczytaj preset” konfiguracja zostanie załadowana i otworzy się panel docelowego planu.",
        )
        try:
            preview = storage_mgr.load_preset(selected)
        except ValueError as error:
            st.error(f"Uszkodzony preset `{selected}`: {ui.plain_text(str(error))}")
            return
        if preview["description"]:
            st.caption(preview["description"])
        plan_label = PRESET_PLAN_TO_LABEL.get(preview["plan"], preview["plan"])
        attacks_text = f"ataki: {len(preview['attacks'])}" if preview["with_attacks"] else "bez ataków"
        ui.badge_row(
            [
                (plan_label, "blue"),
                (f"profil {preview['profile']}", "gray"),
                (ui.format_payload(preview["payload"]), "gray"),
                (preview["source"], "gray"),
                (f"algorytmy: {len(preview['plugins'])}", "gray"),
                (attacks_text, "gray"),
            ]
        )
        st.button(
            "Wczytaj preset",
            key="lab-preset-load-button",
            type="primary",
            width="stretch",
            on_click=_apply_selected_preset,
            args=(plugins,),
        )


def _apply_selected_preset(plugins: Mapping[str, engine.PluginInfo]) -> None:
    """Funkcja zwrotna przycisku „Wczytaj preset”: wpisuje konfigurację i przełącza na docelowy plan analizy."""
    name = st.session_state.get(PRESET_LOAD_SELECT_KEY)
    if not name:
        return
    try:
        preset = storage_mgr.load_preset(str(name))
    except (FileNotFoundError, ValueError) as error:
        st.session_state[PRESET_ERROR_KEY] = f"{type(error).__name__}: {ui.plain_text(str(error))}"
        return
    plan_label = PRESET_PLAN_TO_LABEL[preset["plan"]]
    contract = PLAN_CONTRACTS[plan_label]
    if contract.is_fpr:
        ui._set_config_key(FPR_BENCHMARK_KEY, bool(preset["with_attacks"]))
    warnings = ui.apply_preset_to_state(
        preset,
        plugins,
        plan_label=plan_label,
        uses_folder=contract.uses_folder,
        allow_plugin_ranges=contract.allow_plugin_ranges,
        allow_attack_ranges=contract.allow_attack_ranges,
    )
    st.session_state[PRESET_NOTICE_KEY] = f"Wczytano preset `{name}` – przełączono na plan „{plan_label}”."
    st.session_state[PRESET_WARNINGS_KEY] = warnings


def _switch_to_fpr_random() -> None:
    """Funkcja zwrotna przycisku FPR: ustawia tryb ładunku ``random (seed=42)`` w konfiguracji wspólnej."""
    st.session_state[ui.CONFIG_PAYLOAD_KEY] = engine.PAYLOAD_RANDOM
    st.session_state[ui.CONFIG_SEED_KEY] = payload_mgr.DEFAULT_RANDOM_SEED
    registry: set[str] = st.session_state.setdefault(ui.CONFIG_REGISTRY_KEY, set())
    registry.add(ui.CONFIG_PAYLOAD_KEY)
    registry.add(ui.CONFIG_SEED_KEY)


def _render_source_step(plan: str) -> Path | None:
    """Kolumna 1: obraz nośny z podglądem (analiza pojedyncza) albo folder obrazów (plany badania)."""
    if not PLAN_CONTRACTS[plan].uses_folder:
        st.markdown("**Obraz nośny**")
        image = ui.image_source_step(VIEW_KEY, (ui.SOURCE_KIND_IMAGE,))
        if image is not None:
            ui.cover_preview(image)
        return image
    st.markdown("**Zbiór obrazów**")
    folder = ui.image_source_step(VIEW_KEY, (ui.SOURCE_KIND_FOLDER,))
    _render_folder_summary(folder)
    return folder


def _render_folder_summary(folder: Path | None) -> None:
    if folder is None:
        st.caption("Brak folderu obrazów.")
        return
    images = ui.image_files(folder)
    st.caption(f"{ui.display_path(folder)}: {_polish_count(len(images), 'obraz', 'obrazy', 'obrazów')} (bez podkatalogów).")
    if images:
        ui.cover_preview(images[0])


def _preview_source(plan: str, source: Path | None) -> ui.PreviewSource | None:
    """Obraz podglądu edytora kroku ataku: obraz nośny albo pierwszy obraz folderu; bez obrazu edytor jest niedostępny."""
    if source is None:
        return None
    if not PLAN_CONTRACTS[plan].uses_folder:
        return ui.PreviewSource(source, ui.ROLE_ORIGINAL)
    images = ui.image_files(source)
    return ui.PreviewSource(images[0], ui.ROLE_ORIGINAL) if images else None


def _plan_source(plan: str, config: ui.SharedConfiguration) -> Path | None:
    """Nośnik planu z konfiguracji wspólnej: obraz analizy pojedynczej albo folder badania statystycznego."""
    return config.folder if PLAN_CONTRACTS[plan].uses_folder else config.image


def _source_image_count(plan: str, source: Path) -> int:
    if PLAN_CONTRACTS[plan].uses_folder:
        return len(ui.image_files(source)) if source.is_dir() else 0
    return 1 if source.is_file() else 0


def _missing_choices(
    plan: str,
    source: Path | None,
    plugin_choice: ui.PluginChoice,
    attack_choice: ui.AttackChoice,
    config: ui.SharedConfiguration,
    registry: Mapping[str, engine.PluginInfo],
    *,
    image_count: int | None = None,
) -> list[str]:
    """Brakujące wybory i twarde blokady planu."""
    contract = PLAN_CONTRACTS[plan]
    missing: list[str] = []
    if source is None:
        missing.append("folderu obrazów" if contract.uses_folder else "obrazu nośnego")
    else:
        count = _source_image_count(plan, source) if image_count is None else image_count
        if count == 0:
            missing.append("folderu z co najmniej 1 obrazem" if contract.uses_folder else "istniejącego obrazu nośnego")
        elif contract.is_fpr:
            missing.extend(_fpr_non_blind_missing(plugin_choice.entries, count, registry))

    missing.extend(ui.payload_missing(config.payload, "kolumna „Profil i ładunek”"))
    entries = len(plugin_choice.entries)
    if entries < contract.min_plugins:
        if contract.min_plugins > 1:
            missing.append(f"co najmniej {contract.min_plugins} algorytmów („Dodaj do analizy”)")
        else:
            missing.append("algorytmu („Dodaj do analizy”)")

    missing.extend(_profile_compatibility_missing(plugin_choice.entries, config.payload.profile, registry))

    if contract.requires_attack_sweep:
        missing.extend(_attack_sweep_missing(attack_choice))
    if contract.requires_plugin_sweep and entries:
        missing.extend(_plugin_sweep_missing(plugin_choice, config.plugins, registry))
    if contract.allow_plugin_ranges:
        missing.extend(ui.plugin_range_missing(plugin_choice))
    if contract.allow_attack_ranges:
        missing.extend(ui.range_missing(attack_choice))
    return list(dict.fromkeys(missing))


def _profile_compatibility_missing(
    entries: Sequence[ui.QueueEntry],
    profile_name: str,
    registry: Mapping[str, engine.PluginInfo],
) -> list[str]:
    """Blokuje wtyczki, których ``supported_profiles`` nie obejmuje aktywnego profilu (np. HiDDeN w Profilu B)."""
    profile = payload_mgr.get_profile(profile_name)
    missing: list[str] = []
    for number, entry in enumerate(entries, start=1):
        info = registry.get(entry.plugin)
        if info is None or info.supports(profile):
            continue
        supported = ", ".join(ui.supported_profile_names(info)) or ui.MISSING_VALUE
        missing.append(
            f"zgodnego profilu dla #{number} {info.display_name} "
            f"(wybrano profil {profile.name}; wtyczka obsługuje: {supported})"
        )
    return missing


def _fpr_non_blind_missing(
    entries: Sequence[ui.QueueEntry],
    image_count: int,
    registry: Mapping[str, engine.PluginInfo],
) -> list[str]:
    """W planie FPR wtyczka nieślepa wymaga co najmniej 2 obrazów (sąsiedni nośnik jako referencja)."""
    if image_count >= FPR_NON_BLIND_MIN_IMAGES:
        return []
    non_blind = list(
        dict.fromkeys(
            registry[entry.plugin].display_name
            for entry in entries
            if entry.plugin in registry and not registry[entry.plugin].is_blind
        )
    )
    if not non_blind:
        return []
    noun = "wtyczki nieślepej" if len(non_blind) == 1 else "wtyczek nieślepych"
    listed = ", ".join(non_blind)
    return [
        f"folderu z co najmniej {FPR_NON_BLIND_MIN_IMAGES} obrazami dla {noun} {listed} "
        f"w planie FPR (obecnie: {_polish_count(image_count, 'obraz', 'obrazy', 'obrazów')})"
    ]


def _plan_warnings(
    plan: str,
    plugin_choice: ui.PluginChoice,
    attack_choice: ui.AttackChoice,
    config: ui.SharedConfiguration,
    registry: Mapping[str, engine.PluginInfo],
) -> list[str]:
    """Nieblokujące ostrzeżenia kontraktu planu: logo w FPR, liczba kopii podpisu, gęstość zakresu, wtyczka widoczna/stanowa.

    Podpis (``signature``) jest w planie FPR ładunkiem zrównoważonym jak ``random``, więc nie dostaje ostrzeżenia
    o referencji ``Bin(K, 1/2)``.
    """
    contract = PLAN_CONTRACTS[plan]
    warnings: list[str] = list(ui.payload_warnings(config.payload))
    if contract.is_fpr and config.payload.mode == engine.PAYLOAD_LOGO:
        warnings.append(
            f"Wybrano ładunek `logo` w planie FPR: niezbalansowane logo zaburza porównanie krzywej FPR(τ) "
            f"z teoretyczną referencją dwumianową Bin(K, 1/2). Zalecany tryb: `random` "
            f"(seed={payload_mgr.DEFAULT_RANDOM_SEED})."
        )
    if contract.allow_attack_ranges:
        dense_attacks = [
            f"{item.target.label} ({item.validation.count} wartości)"
            for item in attack_choice.ranges
            if item.validation.valid and item.validation.count > ui.RANGE_READABILITY_WARNING_MAX
        ]
        if dense_attacks:
            warnings.append(
                f"Nadmierna gęstość zakresu ataku (> {ui.RANGE_READABILITY_WARNING_MAX} wartości): "
                f"{', '.join(dense_attacks)} – wykresy i czas wykonania mogą stracić czytelność."
            )
    if contract.allow_plugin_ranges:
        dense_plugins = [
            f"{item.target.label} ({item.validation.count} wartości)"
            for item in plugin_choice.ranges
            if item.validation.valid and item.validation.count > ui.RANGE_READABILITY_WARNING_MAX
        ]
        if dense_plugins:
            warnings.append(
                f"Nadmierna gęstość zakresu algorytmu (> {ui.RANGE_READABILITY_WARNING_MAX} wartości): "
                f"{', '.join(dense_plugins)} – wykresy i czas wykonania mogą stracić czytelność."
            )
    unique_keys = list(dict.fromkeys(entry.plugin for entry in plugin_choice.entries if entry.plugin in registry))
    selected_infos = [registry[key] for key in unique_keys]
    visible = [info.display_name for info in selected_infos if ui.is_visible_watermark_plugin(info)]
    invisible = [info.display_name for info in selected_infos if not ui.is_visible_watermark_plugin(info)]
    if visible:
        listed = ", ".join(visible)
        if invisible:
            warnings.append(
                f"Mieszanie znakowania widocznego ({listed}, ~30 dB, poza zakresem kalibracji) "
                "z niewidocznym (~40 dB): metryki PSNR i SSIM obu klas nie są bezpośrednio porównywalne."
            )
        else:
            warnings.append(
                f"Wybrano algorytm spoza klasy znakowania niewidocznego ({listed}): metoda znakowania widocznego "
                "działa poza zakresem kalibracji 40 ± 1 dB i progami PSNR/SSIM dla znaków niewidocznych."
            )
    stateful = [info.display_name for info in selected_infos if ui.is_stateful_plugin(info)]
    if stateful:
        listed = ", ".join(stateful)
        warnings.append(
            f"Wybrano algorytm niezgodny z bezstanową ekstrakcją ({listed}): wymaga danych pomocniczych "
            "z osadzania (np. kluczy U_W, V_W), więc w potoku silnika etap ekstrakcji zgłosi błąd dla tej gałęzi."
        )
    return warnings


def _study_size(
    plan: str,
    source: Path | None,
    plugin_choice: ui.PluginChoice,
    attack_choice: ui.AttackChoice,
    config: ui.SharedConfiguration,
    registry: Mapping[str, engine.PluginInfo],
    with_attacks: bool,
    *,
    image_count: int | None = None,
) -> StudySize | None:
    """Łączny rozmiar badania ``obrazy × warianty algorytmów × warianty ataków`` (z uwzględnieniem ``none``)."""
    if source is None:
        return None
    images = _source_image_count(plan, source) if image_count is None else image_count
    contract = PLAN_CONTRACTS[plan]
    plugin_variants = _count_plugin_variants(config.plugins, registry, plugin_choice, contract.allow_plugin_ranges)
    if plugin_variants is None:
        return None
    if not with_attacks:
        return StudySize(images, plugin_variants, 1)
    attack_variants = _count_attack_variants(config.attacks, attack_choice, contract.allow_attack_ranges)
    if attack_variants is None:
        return None
    return StudySize(images, plugin_variants, attack_variants)


def _count_plugin_variants(
    requests: Sequence[ui.PluginRequest],
    registry: Mapping[str, engine.PluginInfo],
    plugin_choice: ui.PluginChoice,
    allow_ranges: bool,
) -> int | None:
    if allow_ranges and any(not item.validation.valid for item in plugin_choice.ranges):
        return None
    by_number = {item.target.number: item for item in plugin_choice.ranges} if allow_ranges else {}
    seen: set[tuple[str, str]] = set()
    for number, (plugin_key, params) in enumerate(requests, start=1):
        active = by_number.get(number)
        if active is not None:
            for value in active.validation.values:
                seen.add((plugin_key, storage_mgr.canonical_json({**params, active.target.param: value})))
            continue
        info = registry.get(plugin_key)
        if allow_ranges and info is not None:
            ranged_param = next((name for name, val in params.items() if engine.is_range(val)), None)
            if ranged_param is not None:
                validation = ui.validate_plugin_range(info, ranged_param, str(params[ranged_param]))
                if not validation.valid:
                    return None
                for value in validation.values:
                    seen.add((plugin_key, storage_mgr.canonical_json({**params, ranged_param: value})))
                continue
        seen.add((plugin_key, storage_mgr.canonical_json(dict(params))))
    return len(seen)


def _count_attack_variants(
    cascades: Sequence[ui.AttackCascade],
    attack_choice: ui.AttackChoice,
    allow_ranges: bool,
) -> int | None:
    if allow_ranges and any(not item.validation.valid for item in attack_choice.ranges):
        return None
    try:
        expanded = engine.resolve_cascades(cascades)
    except (KeyError, ValueError):
        return None
    return len(expanded) + 1


def _format_study_size(size: StudySize) -> str:
    images_text = _polish_count(size.images, "obraz", "obrazy", "obrazów")
    plugins_text = _polish_count(size.plugin_variants, "wariant algorytmu", "warianty algorytmów", "wariantów algorytmów")
    attacks_text = _polish_count(size.attack_variants, "wariant ataku", "warianty ataków", "wariantów ataków")
    rows_text = _polish_count(size.rows, "wiersz", "wiersze", "wierszy")
    return (
        f"Rozmiar badania: {images_text} × {plugins_text} × {attacks_text} "
        f"({size.attack_variants - 1} + {metrics.NO_ATTACK}) = {rows_text} {storage_mgr.RESULTS_NAME}."
    )


def _polish_count(count: int, singular: str, paucal: str, plural: str) -> str:
    if count == 1:
        noun = singular
    elif 10 <= count % 100 <= 20:
        noun = plural
    elif count % 10 in (2, 3, 4):
        noun = paucal
    else:
        noun = plural
    return f"{ui.format_value(count)} {noun}"


def _attack_sweep_missing(attack_choice: ui.AttackChoice) -> list[str]:
    """Wymagania planu przebiegu parametru ataku: co najmniej jeden zakres ataku jednoetapowego ≥ ``MIN_SWEEP_VALUES``.

    Kafelek przebiegu (``report_mgr.detect_scenarios``) powstaje dla ataku pojedynczego, którego
    parametr ma co najmniej ``report_mgr.MIN_SWEEP_VALUES`` wartości przy stałych pozostałych
    parametrach; kaskady wielokrokowe nie udostępniają przełącznika zakresu w GUI.
    """
    if not ui.attack_range_targets(attack_choice.entries):
        return ["ataku jednoetapowego z parametrem siły („Dodaj atak”)"]
    if not attack_choice.range_enabled:
        return ["zakresu parametru ataku („Zakres parametru” w kafelku ataku jednoetapowego)"]
    missing: list[str] = []
    for active in attack_choice.ranges:
        if not active.validation.valid:
            continue
        if active.validation.count < report_mgr.MIN_SWEEP_VALUES:
            missing.append(
                f"zakresu {active.target.label} z co najmniej {report_mgr.MIN_SWEEP_VALUES} wartościami "
                f"(start..stop..step; obecnie {active.validation.count}, limit {engine.MAX_RANGE_VALUES})"
            )
    return missing


def _plugin_sweep_missing(
    plugin_choice: ui.PluginChoice,
    plugins: Sequence[ui.PluginRequest],
    registry: Mapping[str, engine.PluginInfo],
) -> list[str]:
    """Wymagania planu przebiegu parametru algorytmu: co najmniej jeden włączony zakres, każdy ≥ ``MIN_SWEEP_VALUES``."""
    if not any(
        entry.plugin in registry and ui.plugin_range_params(registry[entry.plugin])
        for entry in plugin_choice.entries
    ):
        return ["parametru zakresu algorytmu (lista algorytmów nie ma parametru liczbowego z granicami)"]
    if not plugin_choice.range_enabled:
        return ["zakresu parametru algorytmu („Zakres parametru” w kafelku algorytmu)"]
    invalid_keys = {item.target.key for item in plugin_choice.ranges if not item.validation.valid}
    by_key = {item.target.key: item for item in plugin_choice.ranges}
    missing: list[str] = []
    for target in plugin_choice.range_targets:
        if target.key in invalid_keys:
            continue
        if target.key in by_key:
            count = by_key[target.key].validation.count
        else:
            params = plugins[target.number - 1][1] if target.number <= len(plugins) else {}
            count = ui.range_value_count(params.get(target.param))
        if count < report_mgr.MIN_SWEEP_VALUES:
            missing.append(
                f"zakresu {target.label} z co najmniej {report_mgr.MIN_SWEEP_VALUES} wartościami "
                f"(start..stop..step; obecnie {count}, limit {engine.MAX_RANGE_VALUES})"
            )
    return missing


def _cli_command(plan: str, source: Path, config: ui.SharedConfiguration, with_attacks: bool) -> str:
    """Komenda CLI uruchamiająca ten sam plan: ``run``, ``benchmark`` (z ``--fpr``) albo ``fpr``.

    Zakresy ``start..stop..step`` trafiają do opcji ``--plugin`` i ``--attack`` w tej samej składni,
    a profil i ładunek są podane jawnie, bo domyślny ładunek CLI ``benchmark`` i ``fpr`` (``random``)
    różni się od GUI (``logo``).
    """
    payload = config.payload
    if payload.mode == engine.PAYLOAD_LOGO:
        payload_source = ["--logo", _cli_argument(ui.display_path(config.logo))]
    elif payload.is_signature:
        payload_source = ["--text", _cli_text(payload.text), "--signature-bits", str(payload.signature_bits)]
    else:
        payload_source = ["--seed", str(payload.seed)]
    command = "run" if plan == PLAN_SINGLE else "benchmark" if with_attacks else "fpr"
    parts = [
        ui.CLI_PREFIX,
        command,
        _cli_argument(ui.display_path(source)),
        *(f"-p {_cli_argument(engine.format_plugin_spec(*request))}" for request in config.plugins),
        *(f"-a {_cli_argument(engine.format_attack_spec(cascade))}" for cascade in (config.attacks if with_attacks else [])),
        f"--profile {payload.profile} --payload {payload.mode}",
        *payload_source,
        "--fpr" if plan == PLAN_FPR and with_attacks else "",
    ]
    return " ".join(part for part in parts if part)


def _cli_argument(text: str) -> str:
    return f'"{text}"' if " " in text else text


def _cli_text(text: str) -> str:
    """Treść podpisu jako argument powłoki: zawsze w cudzysłowie, z ukośnikiem przed cudzysłowem wewnętrznym."""
    escaped = text.replace('"', '\\"')
    return f'"{escaped}"'


def _inline_code(text: str) -> str:
    """Kod w wierszu Markdown; tekst z grawisem dostaje podwójne ograniczniki, aby nie przerwać kodu."""
    return f"`` {text} ``" if "`" in text else f"`{text}`"


def _run(request: AnalysisRequest) -> None:
    """Funkcja silnika planu: ``engine.run`` (``st.spinner``), ``engine.evaluate_fpr`` albo ``engine.benchmark`` (pasek postępu)."""
    if request.plan == PLAN_SINGLE:
        _run_single(request.source, request.config)
    elif request.with_attacks:
        _run_benchmark(request.source, request.config, fpr=request.plan == PLAN_FPR)
    else:
        _run_fpr(request.source, request.config)


def _run_single(image: Path, config: ui.SharedConfiguration) -> None:
    with ui.input_errors(), st.spinner("Potok embed → attack → extract → obliczanie metryk…"):
        report = engine.run(
            image,
            config.plugins,
            config.attacks,
            profile=config.payload.profile,
            payload_mode=config.payload.mode,
            logo=config.logo,
            seed=config.payload.seed,
            **config.payload.signature_options,
        )
        st.success(f"Analiza zakończona: {len(report.results)} wierszy w {storage_mgr.RESULTS_NAME}.")
        ui.stage_errors(report.errors)


def _run_benchmark(folder: Path, config: ui.SharedConfiguration, fpr: bool) -> None:
    with ui.input_errors(), ui.pipeline_progress() as (on_progress, on_evaluate_progress):
        report = engine.benchmark(
            folder,
            config.plugins,
            config.attacks,
            profile=config.payload.profile,
            payload_mode=config.payload.mode,
            logo=config.logo,
            seed=config.payload.seed,
            on_progress=on_progress,
            fpr=fpr,
            on_evaluate_progress=on_evaluate_progress,
            **config.payload.signature_options,
        )
        fpr_text = f" i {_row_count(report.fpr_results)} wierszy w {storage_mgr.FPR_RESULTS_NAME}" if fpr else ""
        st.success(
            f"Badanie zakończone: {len(report.results)} wierszy w {storage_mgr.RESULTS_NAME}{fpr_text} bieżącej sesji "
            "– wykresy w zakładce Analiza."
        )
        ui.stage_errors(report.errors)


def _run_fpr(folder: Path, config: ui.SharedConfiguration) -> None:
    with ui.input_errors(), ui.progress_bar() as on_progress:
        report = engine.evaluate_fpr(
            folder,
            config.plugins,
            profile=config.payload.profile,
            payload_mode=config.payload.mode,
            logo=config.logo,
            seed=config.payload.seed,
            on_progress=on_progress,
            **config.payload.signature_options,
        )
        st.success(
            f"Plan FPR zakończony: {_row_count(report.fpr_results)} wierszy w {storage_mgr.FPR_RESULTS_NAME} "
            "bieżącej sesji – kafelek FPR w zakładce Analiza."
        )
        ui.stage_errors(report.errors)


def _row_count(frame: pd.DataFrame | None) -> int:
    return 0 if frame is None else len(frame)


def _render_stage_grid(manifest: Mapping[str, Any] | None, results: pd.DataFrame | None) -> None:
    """Macierz etapów: filtry obrazu, algorytmu i ataku, strony po ``ui.TILE_PAGE_SIZE`` kombinacji.

    Wspólna skala map osadzenia każdego obrazu pochodzi ze wszystkich jego wierszy, więc nie zmienia się przy
    filtrach i stronach; skala jest liczona tylko dla obrazów bieżącej strony.
    """
    with ui.tile(ui.TILE_NEUTRAL, "lab-grid"):
        st.subheader("Macierz wizualna etapów")
        if manifest is None or results is None:
            st.info(_empty_grid_text())
            return
        ui.session_caption(manifest)
        with st.container(horizontal=True):
            image_name = ui.image_choice(manifest, PREVIEW_IMAGE_KEY)
            image_rows = results[ui.all_or_one_mask(results["image"], image_name)]
            plugin_key = ui.all_or_one_choice(
                "Algorytm do podglądu", PREVIEW_PLUGIN_KEY, list(dict.fromkeys(image_rows["plugin"])), ui.plugin_label
            )
            attack_key = ui.all_or_one_choice(
                "Atak do podglądu",
                PREVIEW_ATTACK_KEY,
                report_mgr.ordered_attacks(image_rows["attack"]),
                ui.attack_option_label,
            )
        shown_rows = image_rows[
            ui.all_or_one_mask(image_rows["plugin"], plugin_key) & ui.all_or_one_mask(image_rows["attack"], attack_key)
        ]
        if shown_rows.empty:
            st.info("Brak kombinacji wybranego obrazu, algorytmu i ataku.")
        scales: dict[str, int | None] = {}
        signature = report_mgr.is_signature_session(manifest)
        capacities = ui.signature_capacities(storage_mgr.current_dir()) if signature else {}
        with ui.input_errors(), ui.paginated(shown_rows.to_dict(orient="records"), PREVIEW_PAGE_KEY, "Kombinacje") as page:
            for row in page:
                if row["image"] not in scales:
                    scales[row["image"]] = _image_scale_max(results, row["image"])
                image_badges = ui.image_chips(manifest, image_name, row["image"])
                readout_cell = _signature_cell(manifest, row, capacities) if signature else None
                _render_combination(row, ui.cover_file(row["image"]), scales[row["image"]], image_badges, readout_cell)


def _empty_grid_text() -> str:
    """Stan pusty macierzy: sesja z samym planem FPR (bez obrazów etapów) albo brak wyników."""
    if storage_mgr.fpr_results_path(storage_mgr.current_dir()).is_file():
        return (
            f"Bieżąca sesja zawiera wyłącznie wyniki planu FPR ({storage_mgr.FPR_RESULTS_NAME}, obrazy nieznakowane bez "
            "osadzania): macierz etapów nie powstaje, a kafelek FPR pokazuje zakładka Analiza."
        )
    return (
        f"Brak {storage_mgr.RESULTS_NAME} w bieżącej sesji. Wybierz plan analizy, obraz albo folder, algorytmy i ataki "
        "w „Konfiguracji analizy”, a następnie uruchom analizę."
    )


def _image_scale_max(results: pd.DataFrame, image_name: str) -> int | None:
    """Wspólny kraniec skali map osadzenia obrazu ze wszystkich jego wierszy, niezależnie od filtrów i stron."""
    cover = ui.cover_file(image_name)
    image_rows = results[results["image"] == image_name].to_dict(orient="records")
    embedded_files = dict.fromkeys(ui.row_embedded_file(row) for row in image_rows)
    return _shared_scale_max(ui.cached_difference_map(cover, embedded) for embedded in embedded_files)


def _shared_scale_max(maps: Iterable[np.ndarray | None]) -> int | None:
    """Wspólny górny kraniec skali map osadzenia w siatce; ``None`` bez zmian w obrazie."""
    peaks = [int(difference.max()) for difference in maps if difference is not None]
    return max(peaks, default=0) or None


def _signature_cell(
    manifest: Mapping[str, Any], row: Mapping[str, Any], capacities: Mapping[tuple[str, ...], int]
) -> ui.ImageCell:
    """Piąta komórka siatki sesji podpisu: panel „Podpis odczytany” z nośnika ``3_extracted/`` zamiast obrazu znaku."""
    readout = ui.session_signature_readout(manifest, row, capacities)
    return ui.ImageCell(
        ui.TILE_RESULT,
        ui.ROLE_DECODED_SIGNATURE,
        None,
        ui.display_path(ui.extracted_file(row)),
        panel=partial(ui.signature_panel, readout, compact=True),
    )


def _render_combination(
    row: Mapping[str, Any],
    cover: Path,
    shared_zmax: int | None,
    image_badges: Sequence[ui.Badge],
    readout_cell: ui.ImageCell | None = None,
) -> None:
    """Kafelek kombinacji wtyczka × atak: Obraz oryginalny | Obraz ze znakiem | mapa | Obraz po ataku | Znak odzyskany.

    ``readout_cell`` – panel „Podpis odczytany” sesji ``signature`` w miejscu znaku odzyskanego.
    """
    embedded = ui.row_embedded_file(row)
    attacked = ui.row_attacked_file(row)
    extracted = ui.extracted_file(row)
    no_attack = row["attack"] == metrics.NO_ATTACK
    plugin_params = json.loads(row["params"])
    params = ui.format_plugin_params(row["plugin"], plugin_params)
    attack = ui.attack_label(row)
    passed = ui.yes_no(row[ui.PASSED_COLUMN])
    if readout_cell is None:
        recovered = ui.session_logo(extracted) if extracted.is_file() else None
        result_cell = ui.ImageCell(ui.TILE_RESULT, ui.ROLE_RECOVERED_MARK, recovered, ui.display_path(extracted))
        result_line = f"{ui.ROLE_RECOVERED_MARK} → `{ui.display_path(extracted)}`"
    else:
        result_cell = readout_cell
        result_line = f"{ui.ROLE_DECODED_SIGNATURE}: głosowanie kopii nośnika `{ui.display_path(extracted)}`"
    identifier = f"lab-{extracted.stem}"
    with ui.tile(ui.TILE_NEUTRAL, identifier):
        ui.badge_row(
            [
                *image_badges,
                *ui.plugin_badges(row["plugin"], plugin_params),
                ui.attack_chip(ui.row_cascade(row)),
                (f"BER {ui.format_metric('ber', row['ber'])}", "gray"),
                (f"passed: {passed}", "green" if passed == ui.YES else "red"),
            ]
        )
        ui.image_row(
            [
                ui.ImageCell(ui.TILE_INPUT, ui.ROLE_ORIGINAL, cover),
                ui.ImageCell(ui.TILE_NEUTRAL, ui.ROLE_EMBEDDED, embedded),
                ui.difference_cell(cover, embedded, ui.ROLE_EMBEDDING_MAP, zmax=shared_zmax),
                _attacked_cell(attacked, no_attack),
                result_cell,
            ],
            key=identifier,
        )
        attacked_line = [] if no_attack else [f"{ui.ROLE_ATTACKED} → `{ui.display_path(attacked)}`"]
        ui.details(
            [
                f"{ui.ROLE_ORIGINAL} → `{ui.display_path(cover)}`",
                f"{ui.ROLE_EMBEDDED} → `{ui.display_path(embedded)}`",
                *attacked_line,
                result_line,
                f"Algorytm {ui.plugin_label(row['plugin'])} · params `{params}` · atak `{attack}` · "
                f"profil `{row['profile']}`",
            ]
        )


def _attacked_cell(attacked: Path, no_attack: bool) -> ui.ImageCell:
    """Czwarta komórka siatki: obraz po ataku albo komórka zastępcza wariantu ``none``.

    Wariant ``none`` nie ma osobnego obrazu po ataku (ekstrakcja z obrazu ze znakiem), więc
    komórka nie powtarza obrazu ze znakiem z kolumny 2, a wiersz zachowuje 5 kolumn.
    """
    if no_attack:
        return ui.ImageCell(ui.TILE_NEUTRAL, ui.ROLE_ATTACKED, None, ui.NO_ATTACK_HELP, placeholder=NO_ATTACK_PLACEHOLDER)
    return ui.ImageCell(ui.TILE_NEUTRAL, ui.ROLE_ATTACKED, attacked)


render()
