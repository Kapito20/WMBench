"""Zakładka Sesja: bieżąca sesja, sloty current/previous/saved, akcje na sesjach oraz zapis i usuwanie presetów.

Odpowiedniki CLI: ``session status``, ``session save``, ``session restore``,
``session export``, ``session delete``, ``session clear``, ``session list``, ``preset save`` i ``preset delete``.
Każda akcja ma osobny formularz, a pliki zmienia wyłącznie kliknięcie jego przycisku głównego.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from core import engine, storage_mgr
from gui import views as ui

EXPORT_FOLDER_KEY: str = "session-export-folder"
EXPORT_SLOT_KEY: str = "session-export-slot"
EXPORT_FORMAT_KEY: str = "session-export-format"
DELETE_CONFIRM_KEY: str = "session-delete-confirm"
CLEAR_CONFIRM_KEY: str = "session-clear-confirm"
CLEAR_NOTICE_KEY: str = "session-clear-notice"
DELETE_NOTICE_KEY: str = "session-delete-notice"
PRESET_SOURCE_KEY: str = "session-preset-source"
PRESET_SAVE_NOTICE_KEY: str = "session-preset-save-notice"
PRESET_DELETE_SELECT_KEY: str = "session-preset-delete-select"
PRESET_DELETE_CONFIRM_KEY: str = "session-preset-delete-confirm"
PRESET_DELETE_NOTICE_KEY: str = "session-preset-delete-notice"
PRESET_SOURCE_LAB: str = "Konfiguracja z Lab"
PRESET_SOURCE_CURRENT: str = "Bieżąca sesja (current)"
PRESET_SOURCES: tuple[str, ...] = (PRESET_SOURCE_LAB, PRESET_SOURCE_CURRENT)
EXPORT_FORMATS: tuple[str, ...] = ("Folder", "ZIP")
EMPTY_SLOT: str = "(pusty)"
STAGE_ARROW: str = " → "


def render() -> None:
    """Kafelki stanu (wypełniane po akcjach, więc pokazują stan po kliknięciu), akcje sesji i presety."""
    ui.page_header(
        "Sesja robocza",
        "Stan bieżącej sesji, sloty current, previous i saved, akcje na sesjach oraz zapis i usuwanie presetów analizy.",
    )
    current_column, slots_column = st.columns(2)
    with current_column:
        current_tile = ui.tile(ui.TILE_NEUTRAL, "session-current", fill_row=True)
    with slots_column:
        slots_tile = ui.tile(ui.TILE_NEUTRAL, "session-slots", fill_row=True)
    st.subheader("Akcje")
    _render_actions()
    st.subheader("Presety analizy")
    _render_presets()
    slots = storage_mgr.session_slots()
    with current_tile:
        _render_current_session(slots[0])
    with slots_tile:
        _render_slots(slots)


def _render_actions() -> None:
    save_column, restore_column, export_column = st.columns(3)
    with save_column, ui.tile(ui.TILE_INPUT, "session-save", fill_row=True):
        _render_save()
    with restore_column, ui.tile(ui.TILE_INPUT, "session-restore", fill_row=True):
        _render_restore(_slots_with_session(include_current=False))
    with export_column, ui.tile(ui.TILE_INPUT, "session-export", fill_row=True):
        _render_export(_slots_with_session(include_current=True))
    delete_column, clear_column = st.columns(2)
    with delete_column, ui.tile(ui.TILE_INPUT, "session-delete", fill_row=True):
        _render_delete(storage_mgr.list_saved_sessions())
    with clear_column, ui.tile(ui.TILE_INPUT, "session-clear", fill_row=True):
        _render_clear()


def _render_presets() -> None:
    save_column, delete_column = st.columns(2)
    with save_column, ui.tile(ui.TILE_INPUT, "session-preset-save", fill_row=True):
        _render_preset_save()
    with delete_column, ui.tile(ui.TILE_INPUT, "session-preset-delete", fill_row=True):
        _render_preset_delete(storage_mgr.list_presets())


def _render_preset_save() -> None:
    st.markdown("**Zapis presetu analizy**")
    _show_notice(PRESET_SAVE_NOTICE_KEY)
    source_kind = st.segmented_control(
        "Źródło konfiguracji presetu",
        PRESET_SOURCES,
        default=PRESET_SOURCE_LAB,
        required=True,
        key=PRESET_SOURCE_KEY,
        help=(
            "„Konfiguracja z Lab” zapisuje bieżący układ zakładek (z zakresami start..stop..step); "
            "„Bieżąca sesja (current)” tworzy preset na podstawie konfiguracji aktywnej sesji."
        ),
    )
    plugins = engine.discover_plugins()
    manifest = ui.current_manifest()
    plan_key, lab_source, lab_config, with_attacks = ui.shared_lab_preset_context(plugins)
    if source_kind == PRESET_SOURCE_LAB:
        plan_label = ui.PRESET_PLAN_TO_LABEL[plan_key]
        attacks_text = f"ataki: {len(lab_config.attacks)}" if with_attacks else "bez ataków"
        source_text = ui.display_path(lab_source) if lab_source is not None else ui.MISSING_VALUE
        st.caption(
            f"Plan `{plan_label}` · profil `{lab_config.payload.profile}` · nośnik `{source_text}` · "
            f"algorytmy: `{len(lab_config.plugins)}` · {attacks_text}"
        )
    elif manifest is not None:
        st.caption(
            f"Bieżąca sesja: tryb `{manifest.get('mode')}` · profil `{manifest.get('profile')}` · "
            f"obrazy: `{len(manifest.get('images', []))}` · algorytmy: `{len(manifest.get('plugins', []))}`"
        )
    else:
        st.caption("Bieżąca sesja jest pusta (brak manifest.json).")
    with st.form("session-preset-save-form", border=False, height="stretch"):
        name = st.text_input(
            "Nazwa presetu",
            help="Litery, cyfry, '_', '.', '-'; pierwszy znak to litera lub cyfra.",
        )
        description = st.text_input(
            "Opis (opcjonalnie)",
            help="Krótki opis założeń analizy widoczny w Lab przy wczytywaniu presetu.",
        )
        overwrite = st.checkbox("Nadpisz istniejący preset o tej nazwie")
        st.space("stretch")
        submitted = st.form_submit_button("Zapisz preset", type="primary", width="stretch")
    if submitted:
        missing: list[str] = []
        if not name.strip():
            missing.append("nazwy presetu")
        if source_kind == PRESET_SOURCE_LAB and lab_source is None:
            missing.append("nośnika w konfiguracji Lab")
        if source_kind == PRESET_SOURCE_CURRENT and manifest is None:
            missing.append("aktywnej sesji (manifest.json)")
        if ui.action_ready(missing):
            with ui.input_errors():
                if source_kind == PRESET_SOURCE_LAB and lab_source is not None:
                    payload = ui.build_preset_payload(
                        name.strip(), description, plan_key, lab_source, lab_config, with_attacks
                    )
                else:
                    assert manifest is not None
                    payload = ui.build_preset_from_manifest(name.strip(), description, manifest)
                target = storage_mgr.save_preset(name.strip(), payload, overwrite=overwrite)
                _rerun_with_notice(PRESET_SAVE_NOTICE_KEY, f"Zapisano preset: `{ui.display_path(target)}`")


def _render_preset_delete(presets: Sequence[str]) -> None:
    st.markdown("**Usunięcie presetu**")
    _show_notice(PRESET_DELETE_NOTICE_KEY)
    if not presets:
        st.caption("Brak zapisanych presetów.")
        return
    if st.session_state.get(PRESET_DELETE_SELECT_KEY) not in presets:
        st.session_state[PRESET_DELETE_SELECT_KEY] = presets[0]
    target = st.selectbox("Preset analizy", presets, key=PRESET_DELETE_SELECT_KEY)
    try:
        preview = storage_mgr.load_preset(target)
        plan_label = ui.PRESET_PLAN_TO_LABEL.get(preview["plan"], preview["plan"])
        st.caption(f"Plan `{plan_label}` · profil `{preview['profile']}` · {preview['description'] or preview['source']}")
    except ValueError:
        st.caption("Nie udało się odczytać podglądu pliku presetu.")
    confirmed = st.checkbox("Potwierdzam trwałe usunięcie tego presetu", key=PRESET_DELETE_CONFIRM_KEY)
    with st.form("session-preset-delete-form", border=False, height="stretch"):
        st.space("stretch")
        ready = ui.action_ready([] if confirmed else ["potwierdzenia usunięcia presetu"])
        submitted = st.form_submit_button(
            "Usuń preset",
            key=ui.danger_key("session-preset-delete"),
            type="primary",
            width="stretch",
            disabled=not ready,
        )
    if submitted:
        with ui.input_errors():
            storage_mgr.delete_preset(target)
            st.session_state.pop(PRESET_DELETE_CONFIRM_KEY, None)
            _rerun_with_notice(PRESET_DELETE_NOTICE_KEY, f"Usunięto preset `{target}`.")


def _slots_with_session(include_current: bool) -> list[str]:
    return [
        slot["slot"]
        for slot in storage_mgr.session_slots()
        if slot["manifest"] is not None and (include_current or slot["slot"] != storage_mgr.CURRENT_DIR_NAME)
    ]


def _render_save() -> None:
    st.markdown("**Zapis bieżącej sesji**")
    with st.form("session-save-form", border=False, height="stretch"):
        name = st.text_input("Nazwa sesji", help="Litery, cyfry, '_', '.', '-'.")
        overwrite = st.checkbox("Nadpisz istniejącą sesję o tej nazwie")
        st.space("stretch")
        submitted = st.form_submit_button("Zapisz sesję", type="primary", width="stretch")
    if submitted and ui.action_ready([] if name.strip() else ["nazwy sesji"]):
        with ui.input_errors():
            target = storage_mgr.save_session(name.strip(), overwrite=overwrite)
            st.success(f"Zapisano sesję: `{ui.display_path(target)}`")


def _render_restore(restorable: Sequence[str]) -> None:
    st.markdown("**Przywrócenie sesji do current**")
    if not restorable:
        st.caption("Brak sesji do przywrócenia: slot previous jest pusty i nie ma sesji zapisanych.")
        return
    with st.form("session-restore-form", border=False, height="stretch"):
        slot = st.selectbox("Slot", restorable)
        st.caption("Bieżąca sesja trafi do slotu previous; przywrócenie previous zamienia sloty miejscami.")
        st.space("stretch")
        submitted = st.form_submit_button("Przywróć sesję", type="primary", width="stretch")
    if submitted:
        with ui.input_errors():
            storage_mgr.restore_session(slot)
            st.success(f"Przywrócono `{slot}` do `{ui.display_path(storage_mgr.current_dir())}`.")


def _render_export(exportable: Sequence[str]) -> None:
    st.markdown("**Eksport sesji**")
    if not exportable:
        st.caption("Brak sesji do eksportu.")
        return
    slot = st.selectbox("Slot", exportable, key=EXPORT_SLOT_KEY)
    export_format = st.segmented_control(
        "Postać", EXPORT_FORMATS, default=EXPORT_FORMATS[0], required=True, key=EXPORT_FORMAT_KEY
    )
    folder = ui.folder_choice_control(EXPORT_FOLDER_KEY, "Folder docelowy eksportu sesji")
    st.text_input("Folder docelowy", value=str(folder) if folder else "", disabled=True)
    ready = ui.action_ready([] if folder is not None else ["folderu docelowego („Wybierz folder…”)"])
    st.space("stretch")
    if st.button("Eksportuj sesję", type="primary", width="stretch", disabled=not ready) and folder is not None:
        with ui.input_errors():
            target = storage_mgr.export_session(slot, folder, archive=export_format == EXPORT_FORMATS[1])
            st.success(f"Wyeksportowano `{slot}` do `{target}`.")


def _render_delete(saved: Sequence[str]) -> None:
    st.markdown("**Usunięcie sesji zapisanej**")
    _show_notice(DELETE_NOTICE_KEY)
    if not saved:
        st.caption("Brak sesji zapisanych.")
        return
    name = st.selectbox("Sesja zapisana", saved)
    confirmed = st.checkbox("Potwierdzam trwałe usunięcie tej sesji", key=DELETE_CONFIRM_KEY)
    with st.form("session-delete-form", border=False, height="stretch"):
        st.space("stretch")
        ready = ui.action_ready([] if confirmed else ["potwierdzenia usunięcia"])
        submitted = st.form_submit_button(
            "Usuń sesję", key=ui.danger_key("session-delete"), type="primary", width="stretch", disabled=not ready
        )
    if submitted:
        with ui.input_errors():
            storage_mgr.delete_saved_session(name)
            st.session_state.pop(DELETE_CONFIRM_KEY, None)
            _rerun_with_notice(DELETE_NOTICE_KEY, f"Usunięto sesję zapisaną `{name}`.")


def _render_clear() -> None:
    st.markdown("**Wyczyszczenie bieżącej sesji**")
    st.caption(
        "Przenosi bieżącą sesję do slotu previous (wcześniejsza sesja poprzednia jest usuwana) i przywraca ustawienia "
        "domyślne wszystkich zakładek: przykładowy nośnik i logo, otwarte panele konfiguracji."
    )
    _show_notice(CLEAR_NOTICE_KEY)
    confirmed = st.checkbox("Potwierdzam wyczyszczenie bieżącej sesji", key=CLEAR_CONFIRM_KEY)
    with st.form("session-clear-form", border=False, height="stretch"):
        st.space("stretch")
        ready = ui.action_ready([] if confirmed else ["potwierdzenia wyczyszczenia"])
        submitted = st.form_submit_button("Wyczyść bieżącą sesję", type="primary", width="stretch", disabled=not ready)
    if submitted:
        with ui.input_errors():
            moved = storage_mgr.clear_session()
            st.session_state.clear()
            st.query_params.clear()
            _rerun_with_notice(CLEAR_NOTICE_KEY, _clear_notice(moved))


def _clear_notice(moved: bool) -> str:
    cleared = f"Wyczyszczono `{ui.display_path(storage_mgr.current_dir())}` i przywrócono ustawienia domyślne zakładek"
    if not moved:
        return f"{cleared}; bieżąca sesja nie miała manifestu, więc previous/ bez zmian."
    return f"{cleared}; sesja jest w `{ui.display_path(storage_mgr.previous_dir())}` (przywrócenie previous cofa czyszczenie)."


def _rerun_with_notice(notice_key: str, notice: str) -> None:
    """Koniec akcji nieodwracalnej: przeładowanie pokazuje odznaczone potwierdzenie, a komunikat przechodzi do niego.

    Potwierdzenia nie odznacza funkcja zwrotna przycisku: przycisk nieaktywny w przebiegu
    z kliknięciem traci kliknięcie (Streamlit odrzuca wartość widżetu ``disabled``).
    """
    st.session_state[notice_key] = notice
    st.rerun()


def _show_notice(notice_key: str) -> None:
    notice = st.session_state.pop(notice_key, None)
    if notice:
        st.success(notice)


def _render_current_session(current: Mapping[str, Any]) -> None:
    st.markdown("**Bieżąca sesja**")
    manifest = current["manifest"]
    if manifest is None:
        st.info("Brak aktywnej sesji – zacznij od zakładki Osadzanie, Lab albo Analiza.")
        return
    ui.badge_row(
        [
            (str(manifest.get("mode")), "gray"),
            (f"profil {manifest.get('profile')}", "gray"),
            (ui.format_payload(manifest.get("payload", {})), "gray"),
        ]
    )
    st.markdown(f"Utworzona: `{manifest.get('created')}` · etapy: `{STAGE_ARROW.join(manifest.get('stages_done', []))}`")
    images = [Path(image).name for image in manifest.get("images", [])]
    with st.expander(f"Obrazy ({len(images)})"):
        st.markdown("\n".join(f"- `{name}`" for name in images))
    requests = [(ui.manifest_plugin_key(plugin), dict(plugin["params"])) for plugin in manifest.get("plugins", [])]
    plugins_compacted = ui.session_plugins_summary(requests)
    is_fpr_only = manifest.get("mode") == engine.MODE_FPR and not storage_mgr.results_path(storage_mgr.current_dir()).is_file()
    cascades = ui.manifest_cascades(manifest)
    if is_fpr_only:
        st.caption(ui.FPR_NO_ATTACKS_NOTE)
        attacks_compacted = False
    else:
        attacks_compacted = ui.session_attacks_summary(cascades)
    if plugins_compacted or attacks_compacted:
        ui.session_details_expander(
            (),
            requests if plugins_compacted else (),
            cascades if attacks_compacted else (),
        )
    stages = pd.DataFrame(
        {
            "katalog": [*current["stages"], storage_mgr.RESULTS_NAME],
            "liczba": [*current["stages"].values(), current["result_rows"]],
        }
    )
    st.dataframe(stages, hide_index=True, alt="Liczba plików w katalogach etapów bieżącej sesji")
    environment = manifest.get("environment", {})
    st.caption("Środowisko: " + " · ".join(f"{name} `{version}`" for name, version in environment.items()))


def _render_slots(slots: Sequence[Mapping[str, Any]]) -> None:
    st.markdown("**Sloty sesji**")
    rows = [_slot_row(slot) for slot in slots]
    st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Sloty sesji i ich konfiguracja")


def _slot_row(slot: Mapping[str, Any]) -> dict[str, Any]:
    manifest = slot["manifest"]
    label = ui.session_slot_label(slot["slot"])
    if manifest is None:
        return {"slot": label, "created": EMPTY_SLOT, "mode": "", "profile": "", "obrazy": 0, "wiersze results.csv": 0}
    return {
        "slot": label,
        "created": str(manifest.get("created", "")),
        "mode": str(manifest.get("mode", "")),
        "profile": str(manifest.get("profile", "")),
        "obrazy": len(manifest.get("images", [])),
        "wiersze results.csv": slot["result_rows"],
    }


render()
