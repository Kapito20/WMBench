"""Zakładka Ekstrakcja: etap extract z oceną – znak odzyskany i results.csv bieżącej sesji.

Odpowiedniki CLI: ``extract``, ``extract --file`` i ``report --pdf``, funkcje
``engine.extract()``, ``engine.extract_file()`` i ``report_mgr.export_pdf()``.
Plik własny jest przetwarzany jako funkcja bez zmiany sesji; ostatni wynik funkcji pozostaje w stanie widoku.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from core import engine, metrics, payload_mgr, report_mgr, storage_mgr
from gui import views as ui

PANEL_KEY: str = "extraction-panel"
RESULTS_TABLE_KEY: str = "extraction-results-table"
SOURCE_KEY: str = "extraction-source"
OWN_IMAGE_IMPORT_KEY: str = "extraction-own-import"
OWN_IMAGE_KEY: str = "extraction-own-image"
OWN_PLUGIN_KEY: str = "extraction-own-plugin"
OWN_PROFILE_KEY: str = "extraction-own-profile"
OWN_COVER_IMPORT_KEY: str = "extraction-own-cover-import"
OWN_COVER_KEY: str = "extraction-own-cover"
OWN_LOGO_IMPORT_KEY: str = "extraction-own-logo-import"
OWN_LOGO_KEY: str = "extraction-own-logo"
OWN_OUTPUT_KEY: str = "extraction-own-output"
OWN_RESULT_KEY: str = "extraction-own-result"
OWN_REFERENCE_KIND_KEY: str = "extraction-own-reference-kind"
OWN_TEXT_KEY: str = "extraction-own-signature-text"
OWN_SIGNATURE_BITS_KEY: str = "extraction-own-signature-bits"
REFERENCE_LOGO: str = "Logo wzorcowe"
REFERENCE_SIGNATURE: str = "Podpis tekstowy"
REFERENCE_KINDS: tuple[str, ...] = (REFERENCE_LOGO, REFERENCE_SIGNATURE)
REFERENCE_KIND_HELP: str = (
    "Logo wzorcowe – odczyt znaku z opcjonalnym BER i NCC; Podpis tekstowy – weryfikacja podpisu SHA3 tekstu "
    "deklarowanego głosowaniem większościowym kopii (HD ≤ τ_L)."
)
ACTION_READ: str = "Odczytaj znak"
ACTION_VERIFY: str = "Zweryfikuj podpis"
CHANNEL_METRICS_HELP: str = (
    "Metryki results.csv sesji podpisu dotyczą kanału: nośnika powtórzonego podpisu przed głosowaniem większościowym."
)
FILTER_PLUGIN_KEY: str = "extraction-filter-plugin"
FILTER_ATTACK_KEY: str = "extraction-filter-attack"
FILTER_IMAGE_KEY: str = "extraction-filter-image"
RESULT_PAGE_KEY: str = "extraction-result-page"
NO_LOGO_LABEL: str = "(brak – bez BER i NCC)"
ANALYSIS_PAGE: str = "views/analysis.py"
SESSION_QUERY: str = "session"
PDF_NAME: str = f"raport_{storage_mgr.CURRENT_DIR_NAME}.pdf"
ROW_COLUMNS: int = 3


@dataclass(frozen=True)
class OwnFileRequest:
    """Argumenty ``engine.extract_file()`` z kroków panelu i formularza.

    ``text`` – tekst deklarowany weryfikacji podpisu (wyklucza ``logo``), ``signature_bits`` – jego długość ``L``.
    """

    source: Path
    plugin: ui.PluginRequest
    profile: str
    cover: Path | None
    logo: Path | None
    output: Path
    text: str | None = None
    signature_bits: int = payload_mgr.DEFAULT_SIGNATURE_BITS


@dataclass(frozen=True)
class OwnReference:
    """Krok 3 pliku własnego: logo wzorcowe albo tekst podpisu (``None`` – tryb logo) z długością ``L`` i folder zapisu."""

    logo: Path | None
    output: Path | None
    text: str | None
    signature_bits: int


@dataclass(frozen=True)
class OwnFileResult:
    """Wynik ``engine.extract_file()`` z plikami wejściowymi (stan widoku między przebiegami skryptu)."""

    extraction: engine.FileExtraction
    source: Path
    logo: Path | None
    text: str | None = None


def render() -> None:
    """Nagłówek z „Eksport PDF”, panel sterowania (źródło, akcja) i wyniki sesji albo wynik funkcji na pliku własnym."""
    actions = ui.page_header(
        "Studio ekstrakcji i weryfikacji",
        "Etap extract odczytuje znak z obrazów ze znakiem i po ataku, a ocena porównuje go ze znakiem wzorcowym "
        "(BER, NCC, passed).",
    )
    _apply_image_query()
    notices = st.container()
    has_results = storage_mgr.results_path(storage_mgr.current_dir()).is_file()
    with ui.panel("Sterowanie ekstrakcją", PANEL_KEY, expanded=not has_results):
        own_file = ui.source_control(SOURCE_KEY) == ui.SOURCE_OWN_FILE
        own_request = _render_own_file_controls() if own_file else None
        extract_session = False if own_file else _render_session_controls()

    if own_file:
        if own_request is not None:
            _run_own_file_extraction(own_request)
        _render_own_file_result()
    else:
        if extract_session:
            _run_session_extraction()
        _render_session_results()

    # Przycisk nagłówka powstaje po akcji, więc jego stan odpowiada results.csv po ekstrakcji.
    results_ready = storage_mgr.results_path(storage_mgr.current_dir()).is_file()
    with actions:
        export_clicked = st.button("Eksport PDF", type="secondary", disabled=not results_ready)
    if export_clicked:
        with notices:
            ui.export_pdf_report(storage_mgr.current_dir(), PDF_NAME)


def _apply_image_query() -> None:
    """Obraz z przejścia ``Osadzanie`` z pominięciem ataków ustawia filtr wyników jednorazowo.

    Parametr jest usuwany z adresu, więc późniejsza zmiana filtru nie jest nadpisywana przy kolejnym przebiegu.
    """
    image_name = st.query_params.get(ui.IMAGE_QUERY)
    if image_name is None:
        return
    del st.query_params[ui.IMAGE_QUERY]
    st.session_state[FILTER_IMAGE_KEY] = image_name


def _render_session_controls() -> bool:
    """Kafelek bieżącej sesji z przyciskiem „Wyodrębnij i oceń”; bez sesji komunikat stanu pustego stoi wyłącznie w wynikach."""
    manifest = ui.current_manifest()
    if manifest is None:
        return False
    embedded = len(storage_mgr.list_stage_images(storage_mgr.EMBEDDED_STAGE))
    attacked = len(storage_mgr.list_stage_images(storage_mgr.ATTACKED_STAGE))
    with ui.tile(ui.TILE_INPUT, "extraction-session-input"):
        st.markdown("**Bieżąca sesja**")
        ui.badge_row(
            [
                (f"profil {manifest['profile']}", "gray"),
                (ui.format_payload(manifest["payload"]), "gray"),
                (f"{embedded} obrazów ze znakiem", "gray"),
                (f"{attacked} obrazów po ataku", "gray"),
            ]
        )
        st.caption("Algorytmy, ich parametry i profil pochodzą z konfiguracji sesji; algorytmy nieślepe otrzymują obraz oryginalny.")
    ready = ui.action_ready([] if embedded else ["obrazów ze znakiem w bieżącej sesji (zakładka Osadzanie)"])
    return st.button(
        "Wyodrębnij i oceń",
        type="primary",
        width="stretch",
        disabled=not ready,
        on_click=ui.collapse_panel,
        args=(PANEL_KEY,),
    )


def _run_session_extraction() -> None:
    with ui.input_errors(), ui.pipeline_progress() as (on_progress, on_evaluate_progress):
        report = engine.extract(on_progress=on_progress, on_evaluate_progress=on_evaluate_progress)
        rows = 0 if report.results is None else len(report.results)
        st.success(f"Etap extract zakończony: {len(report.outputs)} znaków odzyskanych, {rows} wierszy wyników.")
        ui.stage_errors(report.errors)


def _render_session_results() -> None:
    """Kafelki kombinacji obrazu do podglądu: filtry algorytmu i ataku, strony po ``ui.TILE_PAGE_SIZE`` (jak ``Lab``)."""
    st.subheader("Wyniki ekstrakcji")
    manifest = ui.current_manifest()
    results = ui.session_results(storage_mgr.current_dir())
    if manifest is None:
        st.info("Brak aktywnej sesji – zacznij od zakładki Osadzanie.")
        return
    if results is None or results.empty:
        st.info(
            "Brak wyników oceny – kliknij „Wyodrębnij i oceń” w panelu sterowania; obrazy ze znakiem tworzy "
            "zakładka Osadzanie, a obrazy po ataku – zakładka Atak."
        )
        return
    ui.session_caption(manifest)
    image_name, rows = _filtered_rows(manifest, results)
    if not rows:
        st.info("Brak kombinacji wybranego obrazu, algorytmu i ataku.")
    signature = report_mgr.is_signature_session(manifest)
    capacities = ui.signature_capacities(storage_mgr.current_dir()) if signature else {}
    with ui.input_errors(), ui.paginated(rows, RESULT_PAGE_KEY, "Kombinacje") as shown:
        for row in shown:
            image_badges = ui.image_chips(manifest, image_name, row["image"])
            if signature:
                _render_signature_tile(manifest, row, image_badges, capacities)
            else:
                _render_result_tile(manifest, row, image_badges)
    ui.lazy_expander("Tabela wyników (results.csv)", RESULTS_TABLE_KEY, partial(ui.results_table, results))
    ui.stage_links(
        [
            ui.StageLink(
                ANALYSIS_PAGE,
                "Przejdź do zakładki Analiza",
                {SESSION_QUERY: storage_mgr.CURRENT_DIR_NAME},
            )
        ]
    )


def _filtered_rows(manifest: Mapping[str, Any], results: pd.DataFrame) -> tuple[str, list[dict[str, Any]]]:
    """Wybór „Obraz do podglądu” i wiersze ``results.csv`` po filtrach obrazu, algorytmu i ataku."""
    with st.container(horizontal=True):
        image_name = ui.image_choice(manifest, FILTER_IMAGE_KEY)
        image_rows = results[ui.all_or_one_mask(results["image"], image_name)]
        plugin_key = ui.all_or_one_choice(
            "Algorytm do podglądu", FILTER_PLUGIN_KEY, list(dict.fromkeys(image_rows["plugin"])), ui.plugin_label
        )
        attack_key = ui.all_or_one_choice(
            "Atak do podglądu",
            FILTER_ATTACK_KEY,
            report_mgr.ordered_attacks(image_rows["attack"]),
            ui.attack_option_label,
        )
    mask = ui.all_or_one_mask(image_rows["plugin"], plugin_key) & ui.all_or_one_mask(image_rows["attack"], attack_key)
    return image_name, image_rows[mask].to_dict(orient="records")


def _render_result_tile(manifest: Mapping[str, Any], row: Mapping[str, Any], image_badges: Sequence[ui.Badge]) -> None:
    verified = ui.row_attacked_file(row)
    extracted = ui.extracted_file(row)
    verified_role = ui.ROLE_EMBEDDED if row["attack"] == metrics.NO_ATTACK else ui.ROLE_ATTACKED
    mark, mark_source = ui.reference_mark(manifest, row["image"])
    recovered = ui.session_logo(extracted) if extracted.is_file() else None
    plugin_params = json.loads(row["params"])
    params = ui.format_plugin_params(row["plugin"], plugin_params)
    attack = ui.attack_label(row)
    passed = ui.yes_no(row[ui.PASSED_COLUMN])
    identifier = f"extraction-{extracted.stem}"
    with ui.tile(ui.TILE_NEUTRAL, identifier):
        ui.badge_row(
            [*image_badges, *ui.plugin_badges(row["plugin"], plugin_params), ui.attack_chip(ui.row_cascade(row))]
        )
        ui.image_row(
            [
                ui.ImageCell(ui.TILE_INPUT, verified_role, verified),
                ui.ImageCell(ui.TILE_RESULT, ui.ROLE_RECOVERED_MARK, recovered, ui.display_path(extracted)),
                ui.ImageCell(ui.TILE_REFERENCE, ui.ROLE_REFERENCE_MARK, mark, mark_source),
            ],
            key=identifier,
        )
        ui.badge_row(
            [
                (f"BER {ui.format_metric('ber', row['ber'])}", "gray"),
                (f"NCC {ui.format_metric('ncc', row['ncc'])}", "gray"),
                (f"passed: {passed}", "green" if passed == ui.YES else "red"),
            ]
        )
        ui.details(
            [
                f"{verified_role} → `{ui.display_path(verified)}`",
                f"{ui.ROLE_RECOVERED_MARK} → `{ui.display_path(extracted)}`",
                f"{ui.ROLE_REFERENCE_MARK} → `{mark_source}`",
                f"Algorytm {ui.plugin_label(row['plugin'])} · params `{params}` · profil `{row['profile']}`",
                f"Atak `{attack}` · obraz źródłowy `{row['image']}`",
            ]
        )


def _render_signature_tile(
    manifest: Mapping[str, Any],
    row: Mapping[str, Any],
    image_badges: Sequence[ui.Badge],
    capacities: Mapping[tuple[str, ...], int],
) -> None:
    """Kafelek wiersza sesji podpisu: obraz weryfikowany | panel podpisu (bez obrazu znaku odzyskanego i wzorcowego)."""
    verified = ui.row_attacked_file(row)
    extracted = ui.extracted_file(row)
    verified_role = ui.ROLE_EMBEDDED if row["attack"] == metrics.NO_ATTACK else ui.ROLE_ATTACKED
    readout = ui.session_signature_readout(manifest, row, capacities)
    plugin_params = json.loads(row["params"])
    params = ui.format_plugin_params(row["plugin"], plugin_params)
    passed = ui.yes_no(row[ui.PASSED_COLUMN])
    identifier = f"extraction-{extracted.stem}"
    with ui.tile(ui.TILE_NEUTRAL, identifier):
        ui.badge_row(
            [*image_badges, *ui.plugin_badges(row["plugin"], plugin_params), ui.attack_chip(ui.row_cascade(row))]
        )
        ui.image_row(
            [
                ui.ImageCell(ui.TILE_INPUT, verified_role, verified),
                ui.ImageCell(
                    ui.TILE_RESULT,
                    ui.ROLE_DECODED_SIGNATURE,
                    None,
                    ui.display_path(extracted),
                    panel=partial(ui.signature_panel, readout),
                ),
            ],
            key=identifier,
            columns=ROW_COLUMNS,
        )
        ui.badge_row(
            [
                (f"NCC kanału {ui.format_metric('ncc', row['ncc'])}", "gray", CHANNEL_METRICS_HELP),
                (f"passed (kanał): {passed}", "green" if passed == ui.YES else "red", CHANNEL_METRICS_HELP),
            ]
        )
        ui.details(
            [
                f"{verified_role} → `{ui.display_path(verified)}`",
                f"{ui.ROLE_DECODED_SIGNATURE}: głosowanie kopii nośnika `{ui.display_path(extracted)}`",
                f"{ui.ROLE_REFERENCE_SIGNATURE} → `{ui.format_payload(manifest['payload'])}`",
                f"Algorytm {ui.plugin_label(row['plugin'])} · params `{params}` · profil `{row['profile']}`",
                f"Atak `{ui.attack_label(row)}` · obraz źródłowy `{row['image']}`",
            ]
        )


def _render_own_file_controls() -> OwnFileRequest | None:
    plugins = engine.discover_plugins()
    if not plugins:
        st.info("Nie wykryto żadnej wtyczki; szczegóły w workspace/logs/app_errors.jsonl.")
        return None
    image_column, plugin_column, output_column = st.columns(3)
    with image_column, ui.tile(ui.TILE_INPUT, "extraction-own-image", fill_row=True):
        source = ui.own_image_step(
            "1. Obraz ze znakiem",
            OWN_IMAGE_IMPORT_KEY,
            OWN_IMAGE_KEY,
            "Wczytaj obraz ze znakiem przyciskiem „Wczytaj z dysku…”.",
        )
    with plugin_column, ui.tile(ui.TILE_INPUT, "extraction-own-plugin", fill_row=True):
        info, profile, cover = _render_own_plugin_step(plugins)
    with output_column, ui.tile(ui.TILE_INPUT, "extraction-own-output", fill_row=True):
        reference = _render_own_output_step(profile)

    with st.form("extraction-own-form", border=False):
        with ui.tile(ui.TILE_INPUT, "extraction-own-params"):
            st.markdown(f"**{ui.plugin_title(info)}**")
            if not info.config["params"]:
                st.caption("Wtyczka nie ma hiperparametrów.")
            params = ui.plugin_params_controls(info, f"extraction-own-{info.key}")
        ready = ui.action_ready(_own_file_missing(source, info, cover, reference))
        submitted = st.form_submit_button(
            ACTION_READ if reference.text is None else ACTION_VERIFY,
            type="primary",
            width="stretch",
            disabled=not ready,
            on_click=ui.collapse_panel,
            args=(PANEL_KEY,),
        )
    if not submitted or source is None or reference.output is None:
        return None
    return OwnFileRequest(
        source,
        (info.key, params),
        profile,
        cover,
        reference.logo,
        reference.output,
        reference.text,
        reference.signature_bits,
    )


def _own_file_missing(
    source: Path | None, info: engine.PluginInfo, cover: Path | None, reference: OwnReference
) -> list[str]:
    missing = [] if source is not None else ["obrazu ze znakiem (krok 1)"]
    if not info.is_blind and cover is None:
        missing.append("obrazu oryginalnego dla wtyczki nieślepej (krok 2)")
    if reference.text is not None and not reference.text:
        missing.append(f"{ui.SIGNATURE_TEXT_MISSING} (krok 3)")
    if reference.output is None:
        missing.append("folderu zapisu znaku odzyskanego (krok 3)")
    return missing


def _render_own_plugin_step(plugins: Mapping[str, engine.PluginInfo]) -> tuple[engine.PluginInfo, str, Path | None]:
    st.markdown("**2. Algorytm i profil**")
    info = plugins[st.selectbox("Algorytm", list(plugins), format_func=ui.plugin_label, key=OWN_PLUGIN_KEY)]
    profile = ui.profile_control(OWN_PROFILE_KEY)
    ui.badge_row([ui.plugin_chip(info.key), (f"ekstrakcja {ui.extraction_kind(info)}", "gray")])
    if info.is_blind:
        return info, profile, None
    st.caption("Wtyczka nieślepa: odczyt wymaga obrazu oryginalnego.")
    imported = ui.image_import_control(OWN_COVER_IMPORT_KEY, label="Wczytaj obraz oryginalny…")
    if imported:
        st.session_state[OWN_COVER_KEY] = ui.display_path(imported[0])
    cover = ui.choice_control("Obraz oryginalny", ui.cover_source_choices(include_folders=False), OWN_COVER_KEY)
    if cover is not None:
        with ui.input_errors():
            st.image(ui.source_image(cover), width="stretch", alt=f"{ui.ROLE_ORIGINAL}: {cover.name}")
            st.caption(ui.ROLE_ORIGINAL, help=ui.display_path(cover))
            ui.details([f"{ui.ROLE_ORIGINAL} → `{ui.display_path(cover)}`"])
    return info, profile, cover


def _render_own_output_step(profile: str) -> OwnReference:
    """Krok 3: wzorzec weryfikacji (opcjonalne logo albo tekst podpisu z ``L``) i folder zapisu odczytu."""
    st.markdown("**3. Wzorzec i zapis**")
    ui._seed(OWN_REFERENCE_KIND_KEY, REFERENCE_LOGO)
    kind = st.segmented_control(
        "Wzorzec weryfikacji", REFERENCE_KINDS, required=True, key=OWN_REFERENCE_KIND_KEY, help=REFERENCE_KIND_HELP
    )
    logo: Path | None = None
    text: str | None = None
    length = payload_mgr.DEFAULT_SIGNATURE_BITS
    if kind == REFERENCE_SIGNATURE:
        text, length = _render_own_signature(profile)
        reference_line = f"{ui.ROLE_REFERENCE_SIGNATURE} → L = `{length}`, tekst `{text or 'brak'}`"
    else:
        logo = _render_own_logo(profile)
        reference_line = f"{ui.ROLE_REFERENCE_MARK} → `{ui.display_path(logo) if logo else 'brak'}`"
    output = ui.folder_choice_control(OWN_OUTPUT_KEY, "Folder zapisu znaku odzyskanego")
    st.text_input("Folder zapisu znaku odzyskanego", value=str(output) if output else "", disabled=True)
    ui.details([reference_line, f"Folder zapisu → `{output if output else 'nie wskazano'}`"])
    return OwnReference(logo, output, text, length)


def _render_own_logo(profile: str) -> Path | None:
    imported = ui.image_import_control(OWN_LOGO_IMPORT_KEY, logo=True, label="Wczytaj logo…")
    if imported:
        st.session_state[OWN_LOGO_KEY] = ui.display_path(imported[0])
    logos: dict[str, Path | None] = {NO_LOGO_LABEL: None}
    logos.update({ui.display_path(path): path for path in ui.logo_files()})
    logo = ui.choice_control(
        "Logo wzorcowe (opcjonalne)", logos, OWN_LOGO_KEY, help_text="Bez logo wzorcowego BER i NCC pozostają puste."
    )
    if logo is not None:
        with ui.input_errors():
            st.image(ui.payload_logo(logo, profile), width="stretch", alt=f"{ui.ROLE_REFERENCE_MARK}: {logo.name}")
            st.caption(ui.ROLE_REFERENCE_MARK, help=ui.display_path(logo))
    return logo


def _render_own_signature(profile: str) -> tuple[str, int]:
    """Tekst deklarowany i długość ``L`` weryfikacji podpisu z kafelkiem podpisu wzorcowego (bez obrazu znaku)."""
    text = ui.signature_text_control(OWN_TEXT_KEY)
    length = ui.signature_bits_control(OWN_SIGNATURE_BITS_KEY)
    preview: ui.SignaturePreview | None = None
    with ui.input_errors():
        preview = ui.signature_preview_values(text, length, profile)
    ui.signature_preview(preview, "extraction-own-signature-preview")
    return text, length


def _run_own_file_extraction(request: OwnFileRequest) -> None:
    verify = request.text is not None
    with ui.input_errors(), st.spinner("Weryfikacja podpisu" if verify else "Odczyt znaku"):
        extraction = engine.extract_file(
            request.source,
            request.plugin,
            request.profile,
            request.logo,
            request.cover,
            request.output,
            text=request.text,
            signature_bits=request.signature_bits,
        )
        st.session_state[OWN_RESULT_KEY] = OwnFileResult(extraction, request.source, request.logo, request.text)
        if extraction.signature is None:
            st.success(f"Odczytano znak z pliku własnego: `{extraction.output}`")
        elif extraction.signature.verified:
            st.success(f"Weryfikacja zakończona: podpis potwierdzony; odczytany nośnik w `{extraction.output}`")
        else:
            st.warning(f"Weryfikacja zakończona: podpis niepotwierdzony (HD > τ_L); odczytany nośnik w `{extraction.output}`")


def _render_own_file_result() -> None:
    st.subheader("Wynik odczytu z pliku własnego")
    result = st.session_state.get(OWN_RESULT_KEY)
    if result is None:
        st.info(
            "Brak wyniku – wybierz obraz, algorytm i folder zapisu w panelu sterowania zakładki Ekstrakcja "
            f"i kliknij „{ACTION_READ}” albo – przy wzorcu „{REFERENCE_SIGNATURE}” – „{ACTION_VERIFY}”."
        )
        return
    extraction = result.extraction
    if extraction.signature is not None:
        _render_own_signature_result(result)
        return
    saved = ui.display_path(extraction.output) if extraction.output else ui.ROLE_RECOVERED_MARK
    cells = [
        ui.ImageCell(ui.TILE_INPUT, ui.ROLE_OWN_IMAGE, result.source),
        ui.ImageCell(ui.TILE_RESULT, ui.ROLE_RECOVERED_MARK, ui.enlarge_logo(extraction.logo), saved),
    ]
    with ui.input_errors():
        if result.logo is not None:
            reference = ui.payload_logo(result.logo, extraction.profile)
            cells.append(ui.ImageCell(ui.TILE_REFERENCE, ui.ROLE_REFERENCE_MARK, reference, ui.display_path(result.logo)))
        params = ui.format_plugin_params(extraction.plugin, extraction.params)
        with ui.tile(ui.TILE_NEUTRAL, "extraction-own-result"):
            ui.badge_row(
                [*ui.plugin_badges(extraction.plugin, extraction.params), (f"profil {extraction.profile}", "gray")]
            )
            ui.image_row(cells, key="extraction-own-result", columns=ROW_COLUMNS)
            if extraction.ber is None:
                st.caption("BER i NCC wymagają logo wzorcowego.")
            else:
                ui.badge_row(
                    [
                        (f"BER {ui.format_metric('ber', extraction.ber)}", "gray"),
                        (f"NCC {ui.format_metric('ncc', extraction.ncc)}", "gray"),
                    ]
                )
            ui.details(
                [
                    f"{ui.ROLE_OWN_IMAGE} → `{ui.display_path(result.source)}`",
                    f"{ui.ROLE_RECOVERED_MARK} → `{saved}`",
                    f"{ui.ROLE_REFERENCE_MARK} → `{ui.display_path(result.logo) if result.logo else 'brak'}`",
                    f"Algorytm {ui.plugin_label(extraction.plugin)} · params `{params}` · "
                    f"profil `{extraction.profile}` · pojemność [bit] `{ui.format_value(extraction.capacity_bits)}`",
                ]
            )
    if extraction.output is not None:
        st.caption(f"Zapisany znak odzyskany: `{ui.display_path(extraction.output)}`")


def _render_own_signature_result(result: OwnFileResult) -> None:
    """Wynik weryfikacji podpisu pliku własnego: obraz weryfikowany | panel podpisu, bez obrazu znaku."""
    extraction = result.extraction
    check = extraction.signature
    if check is None:
        return
    saved = ui.display_path(extraction.output) if extraction.output else ui.ROLE_DECODED_SIGNATURE
    readout = ui.signature_readout_from_check(check, extraction.ber)
    params = ui.format_plugin_params(extraction.plugin, extraction.params)
    with ui.tile(ui.TILE_NEUTRAL, "extraction-own-result"):
        ui.badge_row(
            [
                *ui.plugin_badges(extraction.plugin, extraction.params),
                (f"profil {extraction.profile}", "gray"),
                (f"r = {check.copies}", "gray", ui.SIGNATURE_COPIES_HELP),
            ]
        )
        ui.image_row(
            [
                ui.ImageCell(ui.TILE_INPUT, ui.ROLE_OWN_IMAGE, result.source),
                ui.ImageCell(
                    ui.TILE_RESULT, ui.ROLE_DECODED_SIGNATURE, None, saved, panel=partial(ui.signature_panel, readout)
                ),
            ],
            key="extraction-own-result",
            columns=ROW_COLUMNS,
        )
        ui.details(
            [
                f"{ui.ROLE_OWN_IMAGE} → `{ui.display_path(result.source)}`",
                f"{ui.ROLE_DECODED_SIGNATURE}: głosowanie kopii nośnika zapisanego w `{saved}`",
                f"{ui.ROLE_REFERENCE_SIGNATURE} → L = `{check.signature_bits}`, tekst `{result.text or ''}`",
                f"Algorytm {ui.plugin_label(extraction.plugin)} · params `{params}` · "
                f"profil `{extraction.profile}` · pojemność [bit] `{ui.format_value(extraction.capacity_bits)}`",
            ]
        )


render()
