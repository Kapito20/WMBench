"""Zakładka Atak: etap attack – obrazy ze znakiem × lista ataków i kaskad → 2_attacked/.

Odpowiedniki CLI: ``attack`` i ``attack --file … --output``, funkcje silnika
``engine.attack()`` i ``engine.attack_file()``. Zamknięta lista ataków – 8 klasycznych i rodzina DL
(``attack_mgr.dl_attack_names()``, dostępna przez „Dodaj atak”).
Kreator to dwie kolumny 1:2: po lewej sekcja wyboru ataków na górze i pod nią źródło (oraz zapis pliku
własnego), po prawej siatka kafelków listy kaskad – bez pustej przestrzeni rozciągniętego kafelka wyboru.
Lista kaskad z zakresem parametru i edytor kroku ataku to wspólny komponent widoków,
a lista należy do konfiguracji wspólnej z Osadzanie, Lab i Analiza, więc kontrolki
leżą poza ``st.form``, a silnik uruchamia wyłącznie przycisk akcji ``st.button``.
Plik własny jest przetwarzany jako funkcja bez zmiany sesji; ostatni wynik funkcji pozostaje w stanie widoku.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st

from core import engine, report_mgr, storage_mgr
from gui import views as ui

PANEL_KEY: str = "attack-panel"
SOURCE_KEY: str = "attack-source"
PREVIEW_SOURCE_KEY: str = "attack-preview-source"
RESULT_IMAGE_KEY: str = "attack-result-image"
RESULT_PLUGIN_KEY: str = "attack-result-plugin"
RESULT_ATTACK_KEY: str = "attack-result-attack"
RESULT_PAGE_KEY: str = "attack-result-page"
OWN_RESULT_PAGE_KEY: str = "attack-own-result-page"
OWN_IMPORT_KEY: str = "attack-own-import"
OWN_IMAGE_KEY: str = "attack-own-image"
OWN_OUTPUT_KEY: str = "attack-own-output"
OWN_RESULT_KEY: str = "attack-own-result"
EXTRACTION_PAGE: str = "views/extraction.py"
MIN_ROW_COLUMNS: int = 3


@dataclass(frozen=True)
class EmbeddedBranch:
    """Obraz ze znakiem bieżącej sesji z gałęzią wtyczki (klucz i ``params``)."""

    path: Path
    image_name: str
    plugin: str
    params: Mapping[str, Any]

    @property
    def badges(self) -> list[ui.Badge]:
        """Chipy algorytmu i jego parametrów z opisami w dymku."""
        return ui.plugin_badges(self.plugin, self.params)


@dataclass(frozen=True)
class OwnFileRequest:
    """Argumenty ``engine.attack_file()`` z kroków kreatora."""

    source: Path
    cascades: list[ui.AttackCascade]
    output: Path


@dataclass(frozen=True)
class OwnFileResult:
    """Wynik ``engine.attack_file()``: plik źródłowy, folder zapisu i kaskady z kompletem parametrów."""

    source: Path
    output: Path
    cascades: list[ui.AttackCascade]


def render() -> None:
    """Nagłówek, kreator ataków (panel zwijany: źródło, lista kaskad, akcja) i kafelki łańcuchów ataku."""
    ui.page_header(
        "Studio ataków",
        "Atak poddaje każdy obraz ze znakiem każdemu atakowi lub kaskadzie z listy i zapisuje obrazy po ataku "
        "w bieżącej sesji.",
    )
    has_results = bool(storage_mgr.list_stage_images(storage_mgr.ATTACKED_STAGE))
    with ui.panel("Kreator ataków", PANEL_KEY, expanded=not has_results):
        own_file = ui.source_control(SOURCE_KEY) == ui.SOURCE_OWN_FILE
        own_request = _render_own_file_builder() if own_file else None
        session_cascades = None if own_file else _render_session_builder()

    if own_file:
        if own_request is not None:
            _run_own_file_attack(own_request)
        _render_own_file_result()
        return
    if session_cascades is not None:
        _run_session_attack(session_cascades)
    if _render_session_results():
        ui.stage_links([ui.StageLink(EXTRACTION_PAGE, "Przejdź do zakładki Ekstrakcja")])


def _render_session_builder() -> list[ui.AttackCascade] | None:
    """Lewa kolumna: krok 1 lista ataków, krok 2 obraz do podglądu w edytorze; prawa: kafelki kaskad; „Wykonaj ataki”.

    Kafelek kroku 1 powstaje przed kafelkiem kroku 2, a wypełnia się po nim, bo edytor kroku potrzebuje obrazu
    do podglądu.

    Returns:
        Lista kaskad po kliknięciu przycisku akcji, inaczej ``None``.
    """
    manifest = ui.current_manifest()
    branches = _embedded_branches(manifest) if manifest is not None else {}
    steps_column, attack_grid = st.columns([1, 2])
    with steps_column:
        attacks_tile = ui.tile(ui.TILE_INPUT, "attack-session-attacks")
        with ui.tile(ui.TILE_INPUT, "attack-session-source"):
            st.markdown("**2. Obraz do podglądu**")
            branch = _preview_branch_control(branches)
    with attacks_tile:
        st.markdown("**1. Lista ataków i kaskad**")
        preview = ui.PreviewSource(branch.path, ui.ROLE_EMBEDDED) if branch is not None else None
        choice = ui.attack_steps(preview, grid=attack_grid, columns=ui.ATTACK_PANEL_GRID_COLUMNS)

    cascades = ui.shared_configuration(engine.discover_plugins()).attacks
    missing = [] if cascades else ["ataku ani kaskady (krok 1)"]
    missing.extend(ui.range_missing(choice))
    # Brak obrazów ze znakiem zgłasza jeden komunikat stanu pustego w sekcji wyników.
    clicked = st.button(
        "Wykonaj ataki",
        type="primary",
        width="stretch",
        disabled=not (ui.action_ready(missing) and branches),
        on_click=ui.collapse_panel,
        args=(PANEL_KEY,),
    )
    return cascades if clicked else None


def _preview_branch_control(branches: Mapping[Path, EmbeddedBranch]) -> EmbeddedBranch | None:
    if not branches:
        st.caption("Bieżąca sesja nie ma obrazów ze znakiem.")
        return None
    branch = _branch_control(branches, PREVIEW_SOURCE_KEY)
    st.image(str(branch.path), width="stretch", alt=f"Obraz do podglądu ataku: {branch.path.name}")
    ui.role_caption(ui.ROLE_EMBEDDED, branch.path)
    ui.badge_row(branch.badges)
    st.caption(
        "Podgląd w edytorze kroku dotyczy tego obrazu; „Wykonaj ataki” obejmuje wszystkie obrazy ze znakiem."
    )
    return branch


def _run_session_attack(cascades: list[ui.AttackCascade]) -> None:
    with ui.input_errors(), ui.progress_bar() as on_progress:
        report = engine.attack(cascades, on_progress=on_progress)
        st.success(f"Etap attack zakończony: {len(report.outputs)} obrazów po ataku w {storage_mgr.ATTACKED_STAGE}/.")
        ui.stage_errors(report.errors)


def _render_session_results() -> bool:
    """Kafelki łańcuchów ataku obrazu do podglądu: filtry algorytmu i ataku, strony po ``ui.TILE_PAGE_SIZE`` (jak ``Lab``).

    Kafelek to gałąź wtyczki × kaskada. Filtr „Atak do podglądu” (kolumna ``attack``: wszystkie warianty parametrów,
    kaskady osobno) i strony ograniczają liczbę budowanych łańcuchów przy setkach wariantów ataku.
    """
    st.subheader("Łańcuchy ataków")
    manifest = ui.current_manifest()
    branches = _embedded_branches(manifest) if manifest is not None else {}
    if not branches:
        st.info("Brak obrazów ze znakiem – zacznij od zakładki Osadzanie.")
        return False
    cascades = ui.manifest_cascades(manifest)
    if not cascades or not storage_mgr.list_stage_images(storage_mgr.ATTACKED_STAGE):
        st.info("Brak obrazów po ataku – dodaj ataki w kreatorze zakładki Atak i kliknij „Wykonaj ataki”.")
        return False
    ui.session_caption(manifest)
    with st.container(horizontal=True):
        image_name = ui.image_choice(manifest, RESULT_IMAGE_KEY)
        image_branches = [branch for branch in branches.values() if image_name in (ui.ALL_OPTION, branch.image_name)]
        plugin = ui.all_or_one_choice(
            "Algorytm do podglądu",
            RESULT_PLUGIN_KEY,
            list(dict.fromkeys(branch.plugin for branch in image_branches)),
            ui.plugin_label,
        )
        attack = ui.all_or_one_choice(
            "Atak do podglądu",
            RESULT_ATTACK_KEY,
            report_mgr.ordered_attacks(storage_mgr.cascade_label(cascade) for cascade in cascades),
            ui.attack_option_label,
        )
    shown = [
        (branch, cascade)
        for branch in image_branches
        if plugin in (ui.ALL_OPTION, branch.plugin)
        for cascade in cascades
        if attack in (ui.ALL_OPTION, storage_mgr.cascade_label(cascade))
    ]
    if not shown:
        st.info("Brak obrazów ze znakiem wybranego obrazu i algorytmu.")
    columns = _row_columns(cascades)
    with ui.input_errors(), ui.paginated(shown, RESULT_PAGE_KEY, "Łańcuchy") as page:
        for branch, cascade in page:
            attacked = ui.attacked_file(branch.path, cascade)
            badges = [*ui.image_chips(manifest, image_name, branch.image_name), *branch.badges]
            _render_chain_tile(branch.path, ui.ROLE_EMBEDDED, badges, cascade, attacked, columns)
    return True


def _render_own_file_builder() -> OwnFileRequest | None:
    """Lewa kolumna: krok 1 lista ataków, krok 2 obraz własny, krok 3 folder zapisu; prawa: kafelki kaskad; „Wykonaj i zapisz”."""
    steps_column, attack_grid = st.columns([1, 2])
    with steps_column:
        attacks_tile = ui.tile(ui.TILE_INPUT, "attack-own-attacks")
        with ui.tile(ui.TILE_INPUT, "attack-own-image"):
            source = ui.own_image_step(
                "2. Obraz własny", OWN_IMPORT_KEY, OWN_IMAGE_KEY, "Wczytaj obraz przyciskiem „Wczytaj z dysku…”."
            )
        with ui.tile(ui.TILE_INPUT, "attack-own-output"):
            output = _render_own_output_step()
    with attacks_tile:
        st.markdown("**1. Lista ataków i kaskad**")
        preview = ui.PreviewSource(source, ui.ROLE_OWN_IMAGE) if source is not None else None
        choice = ui.attack_steps(preview, grid=attack_grid, columns=ui.ATTACK_PANEL_GRID_COLUMNS)

    cascades = ui.shared_configuration(engine.discover_plugins()).attacks
    clicked = st.button(
        "Wykonaj i zapisz",
        type="primary",
        width="stretch",
        disabled=not ui.action_ready(_own_file_missing(source, cascades, output) + ui.range_missing(choice)),
        on_click=ui.collapse_panel,
        args=(PANEL_KEY,),
    )
    if not clicked or source is None or output is None:
        return None
    return OwnFileRequest(source, cascades, output)


def _own_file_missing(source: Path | None, cascades: Sequence[ui.AttackCascade], output: Path | None) -> list[str]:
    missing = [] if source is not None else ["obrazu własnego (krok 2)"]
    if not cascades:
        missing.append("ataku ani kaskady (krok 1)")
    if output is None:
        missing.append("folderu zapisu obrazów po ataku (krok 3)")
    return missing


def _render_own_output_step() -> Path | None:
    st.markdown("**3. Zapis**")
    output = ui.folder_choice_control(OWN_OUTPUT_KEY, "Folder zapisu obrazów po ataku")
    st.text_input("Folder zapisu obrazów po ataku", value=str(output) if output else "", disabled=True)
    st.caption("Bez PSNR, SSIM i results.csv; bieżąca sesja pozostaje bez zmian.")
    return output


def _run_own_file_attack(request: OwnFileRequest) -> None:
    with ui.input_errors(), st.spinner("Atak na pliku własnym"):
        report = engine.attack_file(request.source, request.cascades, request.output)
        cascades = [list(cascade) for cascade in engine.resolve_cascades(request.cascades)]
        st.session_state[OWN_RESULT_KEY] = OwnFileResult(request.source, request.output, cascades)
        st.success(f"Zapisano {len(report.outputs)} obrazów po ataku w `{request.output}`.")
        ui.stage_errors(report.errors)


def _render_own_file_result() -> None:
    st.subheader("Wynik ataku na pliku własnym")
    result = st.session_state.get(OWN_RESULT_KEY)
    if result is None:
        st.info(
            "Brak wyniku – wybierz obraz, ataki i folder zapisu w kreatorze zakładki Atak "
            "i kliknij „Wykonaj i zapisz”."
        )
        return
    columns = _row_columns(result.cascades)
    with ui.input_errors(), ui.paginated(result.cascades, OWN_RESULT_PAGE_KEY, "Łańcuchy") as page:
        for cascade in page:
            saved = result.output / f"{storage_mgr.attacked_stem(result.source.stem, cascade)}{storage_mgr.IMAGE_SUFFIX}"
            _render_chain_tile(result.source, ui.ROLE_OWN_IMAGE, [], cascade, saved, columns)
    st.caption(f"Folder zapisu: `{result.output}`")


def _render_chain_tile(
    source: Path,
    source_role: str,
    badges: Sequence[ui.Badge],
    cascade: ui.AttackCascade,
    attacked: Path,
    columns: int,
) -> None:
    """Kafelek łańcucha: opis ról → wiersz obraz źródłowy | obrazy kroków pośrednich | obraz po ataku | mapa ataku.

    Obrazy kroków pośrednich pochodzą z ``attack_mgr.cascade_steps`` (podgląd w RAM);
    ostatni krok jest równy plikowi wyniku, więc wiersz pokazuje w jego miejscu zapisany obraz po ataku.
    """
    identifier = f"attack-{attacked.stem}"
    chain = ui.cascade_chain(source, cascade)
    cells = [ui.ImageCell(ui.TILE_INPUT, source_role, source)]
    for position, (name, _) in enumerate(cascade[:-1], start=1):
        cells.append(ui.ImageCell(ui.TILE_NEUTRAL, ui.step_role(position, name), chain[position], _chain_help(source, position)))
    cells.append(ui.ImageCell(ui.TILE_RESULT, ui.ROLE_ATTACKED, attacked))
    cells.append(ui.difference_cell(source, attacked, ui.ROLE_ATTACK_MAP))
    with ui.tile(ui.TILE_NEUTRAL, identifier):
        if badges:
            ui.badge_row(badges)
        st.markdown(_chain_description(source_role, cascade))
        ui.image_row(cells, key=identifier, columns=columns)
        ui.details(
            [
                f"{source_role} → `{ui.display_path(source)}`",
                *(
                    f"{ui.step_role(position, name)} · `{ui.format_params(params)}`"
                    for position, (name, params) in enumerate(cascade, start=1)
                ),
                f"{ui.ROLE_ATTACKED} → `{ui.display_path(attacked)}`",
                f"Atak w składni CLI → `{engine.format_attack_spec(cascade)}`",
            ]
        )


def _chain_description(source_role: str, cascade: ui.AttackCascade) -> str:
    steps = [
        f"{ui.step_role(position, name)} `{ui.format_params(params)}`"
        for position, (name, params) in enumerate(cascade, start=1)
    ]
    return " → ".join([source_role, *steps, ui.ROLE_ATTACKED])


def _chain_help(source: Path, position: int) -> str:
    return f"Podgląd w RAM: {ui.display_path(source)} po krokach 1–{position}"


def _row_columns(cascades: Sequence[ui.AttackCascade]) -> int:
    """Wspólna liczba kolumn wierszy obrazów widoku: obrazy wszystkich kafelków mają tę samą wielkość."""
    longest = max((len(cascade) for cascade in cascades), default=1)
    return min(max(longest + 2, MIN_ROW_COLUMNS), ui.IMAGE_ROW_MAX)


def _embedded_branches(manifest: Mapping[str, Any]) -> dict[Path, EmbeddedBranch]:
    """Istniejące obrazy ``1_embedded/`` sesji: obraz źródłowy × gałąź wtyczki z manifestu."""
    branches: dict[Path, EmbeddedBranch] = {}
    plugins = ui.manifest_plugins(manifest)
    for image_name in ui.manifest_image_names(manifest):
        for plugin, params in plugins:
            path = ui.embedded_file(image_name, plugin, params)
            if path.is_file():
                branches[path] = EmbeddedBranch(path, image_name, plugin, params)
    return branches


def _branch_control(branches: Mapping[Path, EmbeddedBranch], key: str) -> EmbeddedBranch:
    """Wybór obrazu ze znakiem do podglądu w edytorze kroku kreatora."""
    choices = {_branch_label(branch): path for path, branch in branches.items()}
    return branches[ui.choice_control("Obraz ze znakiem", choices, key)]


def _branch_label(branch: EmbeddedBranch) -> str:
    return f"{branch.image_name} · {ui.plugin_label(branch.plugin)} · {ui.format_plugin_params(branch.plugin, branch.params)}"


render()
