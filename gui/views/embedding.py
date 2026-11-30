"""Zakładka Osadzanie: etap embed – nowa analiza, nośniki w 0_cover/ i obrazy ze znakiem w 1_embedded/.

Odpowiedniki CLI: ``embed`` i ``import``, funkcja silnika ``engine.embed()``.
Kilka algorytmów to niezależne gałęzie tego samego nośnika, więc porównanie ma jeden
kafelek na gałąź (filtr algorytmu i strony jak macierz etapów ``Lab``). Obraz, ładunek
i lista algorytmów należą do konfiguracji wspólnej z Atak, Lab i Analiza.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st

from core import engine, storage_mgr
from gui import views as ui

VIEW_KEY: str = "embedding"
PANEL_KEY: str = "embedding-panel"
COMPARISON_IMAGE_KEY: str = "embedding-comparison-image"
COMPARISON_PLUGIN_KEY: str = "embedding-comparison-plugin"
COMPARISON_PAGE_KEY: str = "embedding-comparison-page"
ATTACK_PAGE: str = "views/attack.py"
EXTRACTION_PAGE: str = "views/extraction.py"


@dataclass(frozen=True)
class EmbeddingRequest:
    """Argumenty ``engine.embed()`` z konfiguracji wspólnej (ładunek z treścią i długością podpisu trybu ``signature``)."""

    source: Path
    plugins: list[ui.PluginRequest]
    payload: ui.PayloadSettings
    logo: Path


def render() -> None:
    """Nagłówek, panel konfiguracji (wiersz trzech kroków i kafelki wpisów), wynik etapu i porównanie gałęzi."""
    ui.page_header(
        "Studio osadzania znaku wodnego",
        "Osadzanie rozpoczyna nową analizę: bieżąca sesja staje się sesją poprzednią, a każdy wybrany algorytm "
        "osadza znak w tym samym nośniku 512x512 jako osobna gałąź.",
    )
    with ui.panel("Konfiguracja osadzania", PANEL_KEY, expanded=not _has_branches()):
        request = _render_configuration()
    if request is not None:
        _run_embedding(request)
    _render_comparison()


def _has_branches() -> bool:
    return ui.current_manifest() is not None and bool(storage_mgr.list_stage_images(storage_mgr.EMBEDDED_STAGE))


def _render_configuration() -> EmbeddingRequest | None:
    plugins = engine.discover_plugins()
    cover_column, payload_column, plugins_column = st.columns(3)
    with cover_column, ui.tile(ui.TILE_INPUT, "embedding-step-cover", fill_row=True):
        source = _render_cover_step()
    with payload_column, ui.tile(ui.TILE_INPUT, "embedding-step-payload", fill_row=True):
        st.markdown("**2. Ładunek**")
        ui.payload_step(VIEW_KEY)
    with plugins_column, ui.tile(ui.TILE_INPUT, "embedding-step-plugins", fill_row=True):
        entries = _render_plugins_step(plugins)

    choice = ui.plugin_queue_tiles(entries, plugins, ui.CONFIG_PREFIX)
    config = ui.shared_configuration(plugins)
    distinct = ui.queue_distinct(config.plugins)
    ready = ui.action_ready(_missing_choices(source, choice, config.payload))
    for warning in ui.payload_warnings(config.payload):
        st.warning(warning)
    clicked = st.button(
        "Uruchom osadzanie",
        type="primary",
        width="stretch",
        disabled=not (ready and distinct),
        on_click=ui.collapse_panel,
        args=(PANEL_KEY,),
    )
    if not clicked or config.embedding_source is None:
        return None
    return EmbeddingRequest(config.embedding_source, config.plugins, config.payload, config.logo)


def _missing_choices(source: Path | None, choice: ui.PluginChoice, payload: ui.PayloadSettings) -> list[str]:
    missing = [] if source is not None else ["folderu obrazów (krok 1. Obraz nośny)"]
    missing.extend(ui.payload_missing(payload, "krok 2. Ładunek"))
    if not choice.entries:
        missing.append("algorytmu (krok 3. Algorytmy)")
    missing.extend(ui.plugin_range_missing(choice))
    return missing


def _render_cover_step() -> Path | None:
    st.markdown("**1. Obraz nośny**")
    source = ui.image_source_step(VIEW_KEY, ui.SOURCE_KINDS)
    if source is not None:
        _render_cover_preview(source)
    return source


def _render_cover_preview(source: Path) -> None:
    images = ui.image_files(source) if source.is_dir() else [source]
    if source.is_dir():
        st.caption(f"Folder: `{len(images)}` obrazów; analiza wieloobrazowa, podgląd pierwszego.")
    if images:
        ui.cover_preview(images[0])


def _render_plugins_step(plugins: Mapping[str, engine.PluginInfo]) -> list[ui.QueueEntry]:
    st.markdown("**3. Algorytmy**")
    if not plugins:
        st.info("Nie wykryto żadnej wtyczki; szczegóły w workspace/logs/app_errors.jsonl.")
        return []
    st.caption(
        "Każdy algorytm dodany do analizy to osobna gałąź tego samego nośnika (nigdy wynik poprzedniego algorytmu); "
        "ten sam algorytm można dodać kilka razy z innymi parametrami."
    )
    return ui.plugin_steps(plugins)


def _run_embedding(request: EmbeddingRequest) -> None:
    with ui.input_errors(), ui.progress_bar() as on_progress:
        report = engine.embed(
            request.source,
            request.plugins,
            profile=request.payload.profile,
            payload_mode=request.payload.mode,
            logo=request.logo,
            seed=request.payload.seed,
            on_progress=on_progress,
            **request.payload.signature_options,
        )
        st.success(f"Etap embed zakończony: {len(report.outputs)} obrazów ze znakiem.")
        ui.stage_errors(report.errors)


def _render_comparison() -> None:
    """Kafelki gałęzi z filtrami „Obraz do porównania” i „Algorytm do podglądu”, strony po ``ui.TILE_PAGE_SIZE``."""
    st.subheader("Porównanie gałęzi")
    manifest = ui.current_manifest()
    if manifest is None or not storage_mgr.list_stage_images(storage_mgr.EMBEDDED_STAGE):
        st.info(
            "Brak obrazów ze znakiem w bieżącej sesji – ustaw kroki konfiguracji w zakładce Osadzanie "
            "i kliknij „Uruchom osadzanie”."
        )
        return
    ui.session_caption(manifest)
    branches = ui.manifest_plugins(manifest)
    with st.container(horizontal=True):
        image_name = ui.image_choice(manifest, COMPARISON_IMAGE_KEY, label="Obraz do porównania")
        plugin_filter = ui.all_or_one_choice(
            "Algorytm do podglądu",
            COMPARISON_PLUGIN_KEY,
            list(dict.fromkeys(plugin_key for plugin_key, _ in branches)),
            ui.plugin_label,
        )
    shown = [
        (name, plugin_key, params)
        for name in ui.manifest_image_names(manifest)
        if image_name in (ui.ALL_OPTION, name)
        for plugin_key, params in branches
        if plugin_filter in (ui.ALL_OPTION, plugin_key)
    ]
    with ui.input_errors(), ui.paginated(shown, COMPARISON_PAGE_KEY, "Gałęzie") as page:
        for name, plugin_key, params in page:
            _render_branch(manifest, name, plugin_key, params, ui.image_chips(manifest, image_name, name))
    extraction_scope = "wszystkich obrazów" if image_name == ui.ALL_OPTION else f"obrazu `{image_name}`"
    ui.stage_links(
        [
            ui.StageLink(ATTACK_PAGE, "Przejdź do zakładki Atak"),
            ui.StageLink(
                EXTRACTION_PAGE,
                "Pomiń ataki – przejdź do zakładki Ekstrakcja",
                {ui.IMAGE_QUERY: image_name},
                f"Ekstrakcja bez ataków (wariant none) z obrazów ze znakiem; wyniki {extraction_scope}.",
            ),
        ]
    )


def _render_branch(
    manifest: Mapping[str, Any],
    image_name: str,
    plugin_key: str,
    params: Mapping[str, Any],
    image_badges: Sequence[ui.Badge],
) -> None:
    cover = ui.cover_file(image_name)
    embedded = ui.embedded_file(image_name, plugin_key, params)
    identifier = f"embedding-branch-{embedded.stem}"
    with ui.tile(ui.TILE_NEUTRAL, identifier):
        st.markdown(f"**{ui.plugin_label(plugin_key)}**")
        ui.image_row(
            [
                ui.ImageCell(ui.TILE_INPUT, ui.ROLE_ORIGINAL, cover),
                ui.ImageCell(ui.TILE_RESULT, ui.ROLE_EMBEDDED, embedded),
                ui.difference_cell(cover, embedded, ui.ROLE_EMBEDDING_MAP),
            ],
            key=identifier,
        )
        ui.badge_row([*image_badges, *ui.plugin_badges(plugin_key, params), *_quality_badges(cover, embedded)])
        ui.details(
            [
                f"Obraz źródłowy analizy → `{_source_path(manifest, image_name)}`",
                f"{ui.ROLE_ORIGINAL} → `{ui.display_path(cover)}`",
                f"{ui.ROLE_EMBEDDED} → `{ui.display_path(embedded)}`",
                f"{ui.ROLE_EMBEDDING_MAP}: bezwzględna różnica jasności pary powyżej",
                f"Algorytm {ui.plugin_label(plugin_key)} · params `{ui.format_plugin_params(plugin_key, params)}` · "
                f"profil `{manifest['profile']}` · ładunek `{ui.format_payload(manifest['payload'])}`",
            ]
        )


def _quality_badges(cover: Path, embedded: Path) -> list[ui.Badge]:
    quality = ui.embedding_quality(cover, embedded)
    if quality is None:
        return []
    psnr, ssim = quality
    return [(f"PSNR {ui.format_metric('psnr', psnr)} dB", "gray"), (f"SSIM {ui.format_metric('ssim', ssim)}", "gray")]


def _source_path(manifest: Mapping[str, Any], image_name: str) -> str:
    return next((str(image) for image in manifest["images"] if Path(image).name == image_name), image_name)


render()
