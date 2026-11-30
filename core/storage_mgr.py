"""Sesja robocza na dysku: sloty ``current/``, ``previous/``, ``saved/``, presety ``presets/``, import plików, ``app_errors.jsonl``.

Stan aplikacji to wyłącznie pliki w katalogu
``workspace/``; każda funkcja przyjmuje jego ścieżkę jako argument ``workspace``
(domyślnie ``workspace/`` w korzeniu repozytorium), co pozwala uruchamiać testy
w katalogu tymczasowym. Sloty sesji: ``current`` (bieżąca), ``previous`` (jedna
poprzednia, przenoszona przy nowej analizie) i nazwy sesji zapisanych w ``saved/``;
presety konfiguracji analizy są plikami ``<nazwa>.json`` w ``presets/``.
"""

import csv
import hashlib
import json
import platform
import re
import shutil
import tempfile
import traceback
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.attack_mgr import CASCADE_SEPARATOR, Cascade, dl_attack_names
from core.image_mgr import (
    IMAGE_EXTENSIONS,
    OPERATION_CROP,
    OPERATION_UNCHANGED,
    OPERATION_UPSCALE,
    CoverOperation,
    CropRegion,
    cover_operation,
    file_name_order,
    image_files,
    load_original_rgb,
    require_distinct_stems,
    save_png,
    to_cover,
)
from core.metrics import NO_ATTACK
from core.payload_mgr import (
    PROFILES,
    SIGNATURE_LENGTHS,
    BinaryLogo,
    PayloadProfile,
    binarize_logo,
    clean_signature_text,
    load_logo_rgb,
    signature_bits,
)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
WORKSPACE_DIR: Path = PROJECT_ROOT / "workspace"

CURRENT_DIR_NAME: str = "current"
PREVIOUS_DIR_NAME: str = "previous"
SAVED_DIR_NAME: str = "saved"
PRESETS_DIR_NAME: str = "presets"
UPLOADS_DIR_NAME: str = "uploads"
PAYLOADS_DIR_NAME: str = "payloads"
PLUGINS_DIR_NAME: str = "plugins"
LOGS_DIR_NAME: str = "logs"
PLACEHOLDER_NAME: str = ".gitkeep"
PRESET_SUFFIX: str = ".json"
RESERVED_SESSION_NAMES: frozenset[str] = frozenset({CURRENT_DIR_NAME, PREVIOUS_DIR_NAME})
PRESET_PLANS: tuple[str, ...] = ("single", "compare", "attack_sweep", "plugin_sweep", "fpr")
"""Dozwolone identyfikatory planów analizy w plikach presetów ``workspace/presets/<nazwa>.json``."""
PRESET_PAYLOAD_MODES: tuple[str, ...] = ("logo", "random", "signature")
PRESET_SIGNATURE_MODE: str = "signature"
"""Tryb ładunku presetu z treścią podpisu ``text`` i długością ``signature_bits`` (podpis tekstowy SHA3)."""
PRESET_REQUIRED_KEYS: tuple[str, ...] = (
    "name",
    "description",
    "plan",
    "source",
    "profile",
    "payload",
    "plugins",
    "attacks",
    "with_attacks",
)
ARCHIVE_SUFFIX: str = ".zip"
SWAP_DIR_PREFIX: str = ".swap-"
IMPORT_STAGING_PREFIX: str = ".import-"
IMPORT_REPLACED_PREFIX: str = ".replaced-"
OPERATION_LABELS: Mapping[str, str] = {
    OPERATION_UNCHANGED: "bez zmian",
    OPERATION_CROP: "kadrowanie",
    OPERATION_UPSCALE: "powiększenie",
}

COVER_STAGE: str = "0_cover"
EMBEDDED_STAGE: str = "1_embedded"
ATTACKED_STAGE: str = "2_attacked"
EXTRACTED_STAGE: str = "3_extracted"
STAGE_DIRS: tuple[str, ...] = (COVER_STAGE, EMBEDDED_STAGE, ATTACKED_STAGE, EXTRACTED_STAGE)

MANIFEST_NAME: str = "manifest.json"
RESULTS_NAME: str = "results.csv"
FPR_RESULTS_NAME: str = "fpr_results.csv"
SIGNATURE_RESULTS_NAME: str = "signature_results.csv"
ERRORS_LOG_NAME: str = "app_errors.jsonl"

RESULT_COLUMNS: tuple[str, ...] = (
    "image",
    "plugin",
    "params",
    "profile",
    "payload",
    "attack",
    "attack_params",
    "capacity_bits",
    "bpp",
    "psnr",
    "ssim",
    "attack_psnr",
    "attack_ssim",
    "ber",
    "ncc",
    "embed_time_s",
    "extract_time_s",
    "passed",
)

FPR_RESULT_COLUMNS: tuple[str, ...] = (
    "image",
    "plugin",
    "params",
    "profile",
    "payload",
    "reference_image",
    "capacity_bits",
    "ber",
    "ncc",
    "false_positive",
    "extract_time_s",
)
"""Kolumny ``fpr_results.csv`` (plan analizy FPR); ``reference_image`` – nośnik
referencyjny wtyczki nieślepej (pusty dla ślepej)."""

SIGNATURE_RESULT_COLUMNS: tuple[str, ...] = (
    "image",
    "plugin",
    "params",
    "profile",
    "payload",
    "attack",
    "attack_params",
    "marked",
    "capacity_bits",
    "signature_bits",
    "copies",
    "ties",
    "raw_ber",
    "signature_ber",
    "hamming",
    "tau_bits",
    "verified",
    "exact",
)
"""Kolumny ``signature_results.csv`` (tryb ładunku ``signature``): ``marked = True`` – wiersz ``results.csv``
po głosowaniu większościowym, ``marked = False`` – obraz nieznakowany z planu FPR; ``raw_ber`` – BER kanału
przed głosowaniem, ``copies`` – pełne kopie podpisu w ``capacity_bits``."""
SIGNATURE_BOOL_COLUMNS: tuple[str, ...] = ("marked", "verified", "exact")

ANALYSIS_MODES: tuple[str, ...] = ("single", "benchmark", "fpr")

PARAMS_HASH_LENGTH: int = 6
NAME_SEPARATOR: str = "__"
IMAGE_SUFFIX: str = ".png"

DL_ATTACK_DEVICE_KEY: str = "dl_attack_device"
"""Klucz sekcji ``environment`` manifestu: urządzenie ataków DL (``cpu`` albo ``cuda (<nazwa GPU>)``)."""

ENVIRONMENT_PACKAGES: Mapping[str, str] = {
    "numpy": "numpy",
    "opencv": "opencv-python",
    "pywavelets": "PyWavelets",
    "scikit-image": "scikit-image",
}

_SESSION_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class ImportedFile:
    """Plik wczytany z dysku: obraz w ``uploads/`` po regule 512x512 albo logo w ``payloads/``."""

    source: Path
    target: Path
    height: int
    width: int
    operation: CoverOperation | None

    def describe(self) -> str:
        """Rozmiar pierwotny i wykonana operacja (logo: bez zmiany rozmiaru)."""
        if self.operation is None:
            return f"{self.width}x{self.height} px: logo bez zmiany rozmiaru"
        return self.operation.describe()


@dataclass(frozen=True)
class FolderContents:
    """Folder z dysku przed wczytaniem: obrazy leżące wprost w folderze i pozycje pominięte."""

    source: Path
    target: Path
    images: tuple[Path, ...]
    skipped_folders: tuple[str, ...]
    skipped_files: tuple[str, ...]

    def describe_skipped(self) -> str:
        """Pominięte podfoldery i pliki innego typu (pusty napis, gdy nic nie pominięto)."""
        parts = []
        if self.skipped_folders:
            parts.append(f"podfoldery ({len(self.skipped_folders)}): {', '.join(self.skipped_folders)}")
        if self.skipped_files:
            parts.append(f"pliki innego typu ({len(self.skipped_files)}): {', '.join(self.skipped_files)}")
        return "; ".join(parts)


@dataclass(frozen=True)
class ImportedFolder:
    """Folder wczytany z dysku jako ``uploads/<nazwa>/``."""

    contents: FolderContents
    files: tuple[ImportedFile, ...]

    @property
    def target(self) -> Path:
        """Folder docelowy ``uploads/<nazwa>/``."""
        return self.contents.target

    def describe(self) -> str:
        """Liczba obrazów i liczność operacji reguły 512x512 (bez zmian, kadrowanie, powiększenie)."""
        kinds = Counter(file.operation.kind for file in self.files if file.operation is not None)
        operations = ", ".join(f"{label}: {kinds[kind]}" for kind, label in OPERATION_LABELS.items() if kinds[kind])
        return f"{len(self.files)} obrazów ({operations})"


@dataclass(frozen=True)
class PreparedLogo:
    """Logo czarno-białe w rozmiarze profilu zapisane w ``payloads/``."""

    source: Path
    target: Path
    height: int
    width: int
    logo: BinaryLogo

    def describe(self) -> str:
        """Rozmiar pierwotny, rozmiar wyniku, próg i udział bieli."""
        side = self.logo.image.shape[0]
        return (
            f"{self.width}x{self.height} px → {side}x{side} px, próg {self.logo.describe_threshold()}, "
            f"biel {self.logo.white_fraction:.0%}"
        )


def display_path(path: str | Path) -> str:
    """Ścieżka względna wobec korzenia repozytorium w zapisie ``/`` (postać zapisywana w ``manifest.json``).

    Ścieżka spoza repozytorium pozostaje bezwzględna. Odwrotność: ``project_path``.
    """
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def project_path(stored: str | Path) -> Path:
    """Ścieżka zapisana w ``manifest.json`` (względna wobec korzenia repozytorium) jako ścieżka bezwzględna."""
    path = Path(stored)
    return path if path.is_absolute() else PROJECT_ROOT / path


def as_bool(value: Any) -> bool:
    """Wartość logiczna komórki CSV (``passed``, ``false_positive``): tekst ``true`` bez względu na wielkość liter.

    Wartość nietekstowa (``bool``, ``numpy.bool_``) zachowuje swoją wartość; pusta komórka (``NaN``) to ``False``.
    """
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return False if pd.isna(value) else bool(value)


def current_dir(workspace: Path = WORKSPACE_DIR) -> Path:
    """Katalog bieżącej sesji ``workspace/current/``."""
    return Path(workspace) / CURRENT_DIR_NAME


def previous_dir(workspace: Path = WORKSPACE_DIR) -> Path:
    """Katalog poprzedniej sesji ``workspace/previous/``."""
    return Path(workspace) / PREVIOUS_DIR_NAME


def uploads_dir(workspace: Path = WORKSPACE_DIR) -> Path:
    """Katalog obrazów wczytanych z dysku ``workspace/uploads/``."""
    return Path(workspace) / UPLOADS_DIR_NAME


def payloads_dir(workspace: Path = WORKSPACE_DIR) -> Path:
    """Katalog plików logo ``workspace/payloads/``."""
    return Path(workspace) / PAYLOADS_DIR_NAME


def plugins_dir(workspace: Path = WORKSPACE_DIR) -> Path:
    """Katalog wtyczek użytkownika ``workspace/plugins/``."""
    return Path(workspace) / PLUGINS_DIR_NAME


def presets_dir(workspace: Path = WORKSPACE_DIR) -> Path:
    """Katalog presetów analizy ``workspace/presets/``."""
    return Path(workspace) / PRESETS_DIR_NAME


def session_slot_dir(slot: str, workspace: Path = WORKSPACE_DIR) -> Path:
    """Katalog slotu sesji: ``current``, ``previous`` albo nazwa sesji zapisanej.

    Raises:
        ValueError: Niedozwolona nazwa sesji zapisanej.
    """
    if slot == CURRENT_DIR_NAME:
        return current_dir(workspace)
    if slot == PREVIOUS_DIR_NAME:
        return previous_dir(workspace)
    return saved_session_dir(slot, workspace)


def stage_dir(stage: str, workspace: Path = WORKSPACE_DIR) -> Path:
    """Katalog etapu ``stage`` (jeden z ``STAGE_DIRS``) w bieżącej sesji.

    Raises:
        ValueError: Nieznana nazwa etapu.
    """
    _require_stage(stage)
    return current_dir(workspace) / stage


def clear_current(workspace: Path = WORKSPACE_DIR) -> None:
    """Usuwa całą zawartość ``current/`` poza plikiem ``.gitkeep``; ``previous/`` i ``saved/`` bez zmian."""
    _clear_directory(current_dir(workspace))


def clear_session(workspace: Path = WORKSPACE_DIR) -> bool:
    """Czyści bieżącą sesję: przenosi ``current/`` do ``previous/`` (jak nowa analiza) i zostawia pusty ``current/``.

    Przywrócenie ``previous`` cofa czyszczenie; ``saved/`` pozostaje bez zmian.

    Returns:
        ``True``, gdy sesja trafiła do ``previous/``; ``False``, gdy ``current/`` nie miał ``manifest.json``.
    """
    moved = move_current_to_previous(workspace)
    clear_current(workspace)
    return moved


def move_current_to_previous(workspace: Path = WORKSPACE_DIR) -> bool:
    """Przenosi bieżącą sesję do ``previous/`` przed nową analizą (wcześniejsza ``previous/`` jest usuwana).

    Przeniesienie następuje tylko wtedy, gdy ``current/`` zawiera ``manifest.json``; pusty
    ``current/`` nie nadpisuje ``previous/``.

    Returns:
        ``True``, gdy sesja została przeniesiona.
    """
    source = current_dir(workspace)
    if not manifest_path(source).is_file():
        return False
    target = previous_dir(workspace)
    _clear_directory(target)
    _move_contents(source, target)
    return True


def restore_session(slot: str, workspace: Path = WORKSPACE_DIR) -> Path:
    """Przywraca ``previous`` albo sesję zapisaną do ``current/``.

    ``previous`` zamienia się miejscami z ``current`` (przywrócenie jest odwracalne). Sesja
    zapisana jest kopiowana do ``current/`` po przeniesieniu bieżącej sesji do ``previous/``
    i pozostaje bez zmian.

    Returns:
        Katalog ``current/``.

    Raises:
        ValueError: Slot ``current`` lub niedozwolona nazwa sesji.
        FileNotFoundError: Slot nie zawiera sesji (brak ``manifest.json``).
    """
    if slot == CURRENT_DIR_NAME:
        raise ValueError("Sesja current jest już bieżąca; przywrócić można previous albo sesję zapisaną.")
    source = session_slot_dir(slot, workspace)
    if not manifest_path(source).is_file():
        raise FileNotFoundError(f"Slot {slot!r} nie zawiera sesji (brak {MANIFEST_NAME}).")
    if slot == PREVIOUS_DIR_NAME:
        _swap_current_and_previous(workspace)
    else:
        move_current_to_previous(workspace)
        clear_current(workspace)
        shutil.copytree(source, current_dir(workspace), dirs_exist_ok=True, ignore=shutil.ignore_patterns(PLACEHOLDER_NAME))
    return current_dir(workspace)


def export_session(slot: str, destination: str | Path, archive: bool = False, workspace: Path = WORKSPACE_DIR) -> Path:
    """Kopiuje slot sesji do folderu ``destination`` jako katalog ``<slot>/`` albo archiwum ``<slot>.zip``.

    Folder docelowy jest tworzony, jeśli nie istnieje.

    Returns:
        Ścieżka utworzonego katalogu lub archiwum.

    Raises:
        FileNotFoundError: Slot nie zawiera sesji (brak ``manifest.json``).
        FileExistsError: Cel eksportu już istnieje (bez nadpisywania).
        ValueError: Niedozwolona nazwa slotu albo cel wewnątrz eksportowanej sesji.
    """
    source = session_slot_dir(slot, workspace)
    if not manifest_path(source).is_file():
        raise FileNotFoundError(f"Slot {slot!r} nie zawiera sesji (brak {MANIFEST_NAME}); nie ma czego eksportować.")
    folder = Path(destination)
    target = folder / (f"{slot}{ARCHIVE_SUFFIX}" if archive else slot)
    if target.resolve().is_relative_to(source.resolve()):
        raise ValueError(f"Cel eksportu {target} leży wewnątrz eksportowanej sesji {source}.")
    if target.exists():
        raise FileExistsError(f"Cel eksportu już istnieje: {target}")
    folder.mkdir(parents=True, exist_ok=True)
    if archive:
        _write_zip(source, target, root_name=slot)
    else:
        shutil.copytree(source, target, ignore=shutil.ignore_patterns(PLACEHOLDER_NAME))
    return target


def import_files(
    paths: Sequence[str | Path],
    logo: bool = False,
    workspace: Path = WORKSPACE_DIR,
    regions: Sequence[CropRegion | None] | None = None,
) -> list[ImportedFile]:
    """Wczytuje pliki z dysku do katalogu roboczego.

    Obraz jest sprowadzany do 512x512 (``image_mgr.to_cover``) i zapisywany jako
    ``uploads/<nazwa>.png``; ``regions`` (jeden element na plik, ``None`` – cały obraz)
    wskazuje obszar obrazu pierwotnego, do którego stosowana jest reguła 512x512. Logo
    (``logo=True``) trafia do ``payloads/<nazwa>.png`` bez zmiany rozmiaru i bez obszaru,
    z kanałem przezroczystości kompozytowanym na białym tle (``payload_mgr.load_logo_rgb``).
    Wszystkie pliki są weryfikowane przed zapisem, więc błąd jednego pliku przerywa import
    bez zapisu. Plik o tej samej nazwie w katalogu docelowym jest nadpisywany.

    Raises:
        ValueError: Brak plików, nieobsługiwane rozszerzenie, plik nie jest obrazem, dwa pliki
            o tej samej nazwie bez rozszerzenia, liczba obszarów różna od liczby plików, obszar
            dla logo albo obszar poza obrazem.
        FileNotFoundError: Plik nie istnieje.
    """
    sources = [Path(path) for path in paths]
    if not sources:
        raise ValueError("Brak plików do wczytania.")
    require_distinct_stems(sources, f"{display_path(import_target(sources[0], logo, workspace).parent)}/")
    file_regions = list(regions) if regions is not None else [None] * len(sources)
    if len(file_regions) != len(sources):
        raise ValueError(f"Liczba obszarów ({len(file_regions)}) musi być równa liczbie plików ({len(sources)}).")
    if logo and any(region is not None for region in file_regions):
        raise ValueError("Obszar dotyczy wyłącznie obrazów nośnych; logo jest wczytywane bez zmiany rozmiaru.")
    prepared = [_prepare_import(source, logo, region) for source, region in zip(sources, file_regions)]
    imported: list[ImportedFile] = []
    for source, (image, height, width, operation) in zip(sources, prepared):
        target = save_png(image, import_target(source, logo, workspace))
        imported.append(ImportedFile(source.resolve(), target, height, width, operation))
    return imported


def import_target(source: str | Path, logo: bool = False, workspace: Path = WORKSPACE_DIR) -> Path:
    """Plik docelowy importu: ``uploads/<nazwa>.png`` dla obrazu, ``payloads/<nazwa>.png`` dla logo."""
    target_dir = payloads_dir(workspace) if logo else uploads_dir(workspace)
    return target_dir / f"{Path(source).stem}{IMAGE_SUFFIX}"


def scan_import_folder(folder: str | Path, workspace: Path = WORKSPACE_DIR) -> FolderContents:
    """Obrazy leżące wprost w folderze (``image_mgr.image_files``) i pozycje pominięte, bez odczytu obrazów.

    Folderem docelowym jest ``uploads/<nazwa_folderu>/``. Obrazy i pozycje pominięte mają kolejność
    ``image_mgr.file_name_order`` (tę samą co lista obrazów w silniku i w GUI).

    Raises:
        FileNotFoundError: Folder nie istnieje.
        ValueError: Ścieżka nie jest folderem albo nie ma nazwy (katalog główny dysku), folder nie
            zawiera obrazów lub dwa obrazy mają tę samą nazwę bez rozszerzenia.
    """
    source = Path(folder).resolve()
    if not source.exists():
        raise FileNotFoundError(f"Folder nie istnieje: {source}")
    if not source.is_dir():
        raise ValueError(f"Ścieżka nie jest folderem: {source}")
    if not source.name:
        raise ValueError(f"Wskaż folder z obrazami, a nie katalog główny dysku: {source}")
    images = tuple(image_files(source))
    if not images:
        raise ValueError(f"Folder {source} nie zawiera obrazów ({', '.join(sorted(IMAGE_EXTENSIONS))}).")
    target = uploads_dir(workspace) / source.name
    require_distinct_stems(images, f"{display_path(target)}/")
    entries = sorted(source.iterdir(), key=lambda entry: file_name_order(entry.name))
    return FolderContents(
        source=source,
        target=target,
        images=images,
        skipped_folders=tuple(entry.name for entry in entries if entry.is_dir()),
        skipped_files=tuple(entry.name for entry in entries if entry.is_file() and entry not in images),
    )


def import_folder(
    folder: str | Path,
    workspace: Path = WORKSPACE_DIR,
    on_progress: Callable[[int, int], None] | None = None,
) -> ImportedFolder:
    """Wczytuje folder obrazów z dysku jako zbiór ``uploads/<nazwa_folderu>/``.

    Każdy obraz leżący wprost w folderze jest sprowadzany do 512x512 (``image_mgr.to_cover``,
    cały obraz) i zapisywany jako ``<nazwa>.png`` w katalogu tymczasowym w ``uploads/``;
    po zapisaniu wszystkich obrazów katalog tymczasowy zastępuje w całości folder docelowy.
    Błąd dowolnego obrazu przerywa import bez zmiany ``uploads/<nazwa_folderu>/``.

    Args:
        on_progress: Funkcja ``(done, total)`` wywoływana po każdym obrazie (pasek postępu GUI).

    Raises:
        FileNotFoundError: Folder albo obraz nie istnieje.
        ValueError: Jak ``scan_import_folder`` oraz obraz, którego nie da się odczytać.
    """
    contents = scan_import_folder(folder, workspace)
    uploads = uploads_dir(workspace)
    uploads.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=IMPORT_STAGING_PREFIX, dir=uploads))
    try:
        files = []
        for done, source in enumerate(contents.images, start=1):
            image, height, width, operation = _prepare_import(source, logo=False, region=None)
            staged = save_png(image, staging / f"{source.stem}{IMAGE_SUFFIX}")
            files.append(ImportedFile(source, contents.target / staged.name, height, width, operation))
            if on_progress is not None:
                on_progress(done, len(contents.images))
        _replace_directory(staging, contents.target)
    finally:
        _remove_path(staging)
    return ImportedFolder(contents, tuple(files))


def prepare_logo(
    source: str | Path,
    profile: PayloadProfile,
    threshold: int | None = None,
    invert: bool = False,
    workspace: Path = WORKSPACE_DIR,
) -> PreparedLogo:
    """Zapisuje logo czarno-białe w rozmiarze profilu jako ``payloads/<nazwa>_<profil>.png``.

    Obraz jest binaryzowany przez ``payload_mgr.binarize_logo``, więc ``logo_to_bits`` odczytuje
    z zapisanego pliku dokładnie te same bity. Logo z kanałem przezroczystości jest najpierw
    kompozytowane na białym tle (``payload_mgr.load_logo_rgb``). Plik o tej samej nazwie jest nadpisywany.

    Raises:
        ValueError: Nieobsługiwane rozszerzenie, plik uszkodzony lub niebędący obrazem albo próg spoza ``0..254``.
        FileNotFoundError: Plik nie istnieje.
    """
    path = Path(source)
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(f"Plik {path.name} ma nieobsługiwane rozszerzenie; dozwolone: {sorted(IMAGE_EXTENSIONS)}.")
    original = load_logo_rgb(path)
    height, width = original.shape[:2]
    logo = binarize_logo(original, profile, threshold=threshold, invert=invert)
    target = save_png(logo.image, payloads_dir(workspace) / f"{path.stem}_{profile.name}{IMAGE_SUFFIX}")
    return PreparedLogo(path.resolve(), target, height, width, logo)


def reset_stage(stage: str, workspace: Path = WORKSPACE_DIR) -> Path:
    """Przygotowuje pusty katalog etapu i usuwa wyniki etapów następnych.

    Ponowne wykonanie etapu nadpisuje jego katalog, a katalogi kolejnych etapów
    i ``results.csv`` (wynik oceny ostatniego etapu) przestają być aktualne. ``fpr_results.csv``
    zależy wyłącznie od ``0_cover/`` i listy algorytmów manifestu, więc znika tylko z nowym ``0_cover/``.
    Tak samo wiersze ``marked = False`` pliku ``signature_results.csv``; wiersze ``marked = True``
    (ocena po ekstrakcji) znikają razem z ``results.csv``.

    Returns:
        Ścieżka pustego katalogu etapu.
    """
    _require_stage(stage)
    for later_stage in STAGE_DIRS[STAGE_DIRS.index(stage) :]:
        _remove_path(stage_dir(later_stage, workspace))
    _remove_path(results_path(current_dir(workspace)))
    if stage == COVER_STAGE:
        _remove_path(fpr_results_path(current_dir(workspace)))
        _remove_path(signature_results_path(current_dir(workspace)))
    else:
        write_signature_results([], marked=True, workspace=workspace)
    target = stage_dir(stage, workspace)
    target.mkdir(parents=True)
    return target


def canonical_json(value: Any) -> str:
    """JSON z posortowanymi kluczami: postać parametrów w nazwach plików i w ``results.csv``."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def params_hash(value: Any) -> str:
    """Pierwsze 6 znaków SHA-1 z ``canonical_json(value)``."""
    return hashlib.sha1(canonical_json(value).encode("utf-8")).hexdigest()[:PARAMS_HASH_LENGTH]


def cascade_label(cascade: Cascade) -> str:
    """Wartość kolumny ``attack``: nazwy ataków połączone ``+`` albo ``none`` dla pustej kaskady."""
    if not cascade:
        return NO_ATTACK
    return CASCADE_SEPARATOR.join(name for name, _ in cascade)


def cascade_params(cascade: Cascade) -> list[dict[str, Any]]:
    """Lista parametrów kolejnych kroków kaskady (``[]`` dla braku ataku)."""
    return [dict(params) for _, params in cascade]


def cascade_params_json(cascade: Cascade) -> str:
    """Wartość kolumny ``attack_params``: ``canonical_json`` listy parametrów kroków kaskady."""
    return canonical_json(cascade_params(cascade))


def embedded_stem(image_name: str, plugin_name: str, params: Mapping[str, Any]) -> str:
    """Nazwa obrazu ze znakiem bez rozszerzenia: ``<obraz>__<wtyczka>-<hp>``."""
    return f"{_image_stem(image_name)}{NAME_SEPARATOR}{plugin_name}-{params_hash(dict(params))}"


def attacked_stem(embedded: str, cascade: Cascade) -> str:
    """Nazwa obrazu zaatakowanego lub odzyskanego logo: ``<obraz>__<wtyczka>-<hp>__<atak>-<ha>``.

    Dla pustej kaskady (wariant ``none``) ``<atak>`` to ``none``.
    """
    return f"{embedded}{NAME_SEPARATOR}{cascade_label(cascade)}-{params_hash(cascade_params(cascade))}"


def cover_stem(image_name: str) -> str:
    """Nazwa obrazu nośnego w ``0_cover/`` bez rozszerzenia: nazwa pliku źródłowego bez rozszerzenia."""
    return _image_stem(image_name)


def write_stage_image(image: np.ndarray, stage: str, stem: str, workspace: Path = WORKSPACE_DIR) -> Path:
    """Zapisuje obraz etapu jako ``<stage>/<stem>.png`` (bezstratnie).

    Returns:
        Ścieżka zapisanego pliku.
    """
    return save_png(image, stage_dir(stage, workspace) / f"{stem}{IMAGE_SUFFIX}")


def list_stage_images(stage: str, workspace: Path = WORKSPACE_DIR) -> list[Path]:
    """Posortowane pliki PNG etapu; pusta lista, gdy katalog etapu nie istnieje."""
    directory = stage_dir(stage, workspace)
    if not directory.is_dir():
        return []
    return sorted(directory.glob(f"*{IMAGE_SUFFIX}"))


def collect_environment() -> dict[str, str]:
    """Wersje interpretera, systemu i bibliotek obliczeniowych (sekcja ``environment`` manifestu)."""
    environment = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
    }
    for key, distribution in ENVIRONMENT_PACKAGES.items():
        environment[key] = _package_version(distribution)
    return environment


def record_dl_attack_device(manifest: dict[str, Any], cascades: Sequence[Cascade]) -> None:
    """Wpisuje do ``environment`` manifestu urządzenie ataków DL, gdy któraś kaskada ma krok DL.

    Wywoływana przy wykonaniu etapu ``attack``; bez kroku DL usuwa klucz ``dl_attack_device``
    i nie importuje ``torch``. Wynik ``uint8`` ataku DL na CPU i GPU może się różnić o pojedyncze
    poziomy jasności, dlatego urządzenie jest częścią opisu środowiska sesji.
    """
    environment = manifest.setdefault("environment", {})
    environment.pop(DL_ATTACK_DEVICE_KEY, None)
    dl_names = set(dl_attack_names())
    if any(name in dl_names for cascade in cascades for name, _ in cascade):
        from core import dl_attacks

        environment[DL_ATTACK_DEVICE_KEY] = dl_attacks.device_label()


def new_manifest(
    mode: str,
    images: Sequence[str],
    profile: str,
    payload: Mapping[str, Any],
    plugins: Sequence[Mapping[str, Any]],
    attacks: Sequence[Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Tworzy manifest nowej analizy (``manifest.json`` slotu ``current/``).

    Args:
        mode: ``"single"``, ``"benchmark"`` albo ``"fpr"`` (plan analizy FPR na obrazach nieznakowanych).
        images: Ścieżki obrazów źródłowych.
        profile: Nazwa profilu ładunku.
        payload: ``{"mode": ..., "seed": ..., "logo": ...}``.
        plugins: ``[{"path": ..., "params": {...}}, ...]``.
        attacks: Lista kaskad, każda jako lista ``{"name": ..., "params": {...}}``.

    Raises:
        ValueError: Nieznany tryb analizy.
    """
    if mode not in ANALYSIS_MODES:
        raise ValueError(f"Tryb analizy musi należeć do {list(ANALYSIS_MODES)}, otrzymano: {mode!r}.")
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "images": [str(image) for image in images],
        "profile": profile,
        "payload": dict(payload),
        "plugins": [dict(plugin) for plugin in plugins],
        "attacks": [[dict(step) for step in cascade] for cascade in attacks],
        "environment": collect_environment(),
        "stages_done": [],
    }


def write_manifest(manifest: Mapping[str, Any], workspace: Path = WORKSPACE_DIR) -> Path:
    """Zapisuje ``manifest.json`` bieżącej sesji (UTF-8, wcięcia 2).

    Returns:
        Ścieżka zapisanego pliku.
    """
    path = manifest_path(current_dir(workspace))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def read_manifest(session: Path | None = None) -> dict[str, Any]:
    """Wczytuje ``manifest.json`` sesji ``session`` (domyślnie bieżącej).

    Raises:
        FileNotFoundError: Sesja nie ma manifestu (brak wykonanego etapu ``embed``).
    """
    path = manifest_path(current_dir() if session is None else Path(session))
    if not path.is_file():
        raise FileNotFoundError(f"Brak pliku {path}; najpierw wykonaj etap embed.")
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_path(session: Path) -> Path:
    """Ścieżka ``manifest.json`` w katalogu sesji (bieżącej lub zapisanej)."""
    return Path(session) / MANIFEST_NAME


def results_path(session: Path) -> Path:
    """Ścieżka ``results.csv`` w katalogu sesji (bieżącej lub zapisanej)."""
    return Path(session) / RESULTS_NAME


def fpr_results_path(session: Path) -> Path:
    """Ścieżka ``fpr_results.csv`` (plan analizy FPR) w katalogu sesji (bieżącej lub zapisanej)."""
    return Path(session) / FPR_RESULTS_NAME


def signature_results_path(session: Path) -> Path:
    """Ścieżka ``signature_results.csv`` (tryb ładunku ``signature``) w katalogu sesji (bieżącej lub zapisanej)."""
    return Path(session) / SIGNATURE_RESULTS_NAME


def append_result_row(row: Mapping[str, Any], workspace: Path = WORKSPACE_DIR) -> Path:
    """Dopisuje wiersz do ``results.csv`` bieżącej sesji; nagłówek przy pierwszym wierszu.

    Raises:
        ValueError: Klucze wiersza różnią się od ``RESULT_COLUMNS``.

    Returns:
        Ścieżka pliku ``results.csv``.
    """
    missing = [column for column in RESULT_COLUMNS if column not in row]
    unexpected = sorted(set(row) - set(RESULT_COLUMNS))
    if missing or unexpected:
        raise ValueError(f"Wiersz results.csv: brak kolumn {missing}, nadmiarowe kolumny {unexpected}.")
    path = results_path(current_dir(workspace))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.is_file()
    with path.open("a", encoding="utf-8", newline="") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=RESULT_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({column: row[column] for column in RESULT_COLUMNS})
    return path


def read_results(session: Path | None = None) -> pd.DataFrame:
    """Wczytuje ``results.csv`` sesji ``session`` (domyślnie bieżącej) w kolejności ``RESULT_COLUMNS``.

    Sesja zapisana przed dodaniem kolumny (np. ``attack_psnr`` i ``attack_ssim``) dostaje
    tę kolumnę z wartością ``NaN``; plik sesji pozostaje bez zmian.

    Raises:
        FileNotFoundError: Sesja nie ma pliku wyników.
    """
    path = results_path(current_dir() if session is None else Path(session))
    if not path.is_file():
        raise FileNotFoundError(f"Brak pliku {path}; najpierw wykonaj etap extract.")
    results = pd.read_csv(path, dtype={"params": str, "attack_params": str, "profile": str})
    extra = [column for column in results.columns if column not in RESULT_COLUMNS]
    return results.reindex(columns=[*RESULT_COLUMNS, *extra])


def write_fpr_results(rows: Sequence[Mapping[str, Any]], workspace: Path = WORKSPACE_DIR) -> Path:
    """Zapisuje ``fpr_results.csv`` bieżącej sesji w całości (nadpisuje poprzedni plik planu FPR).

    Raises:
        ValueError: Brak wierszy albo klucze wiersza różne od ``FPR_RESULT_COLUMNS``.

    Returns:
        Ścieżka pliku ``fpr_results.csv``.
    """
    if not rows:
        raise ValueError("Brak wierszy fpr_results.csv do zapisu.")
    for row in rows:
        missing = [column for column in FPR_RESULT_COLUMNS if column not in row]
        unexpected = sorted(set(row) - set(FPR_RESULT_COLUMNS))
        if missing or unexpected:
            raise ValueError(f"Wiersz fpr_results.csv: brak kolumn {missing}, nadmiarowe kolumny {unexpected}.")
    path = fpr_results_path(current_dir(workspace))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fpr_file:
        writer = csv.DictWriter(fpr_file, fieldnames=FPR_RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows({column: row[column] for column in FPR_RESULT_COLUMNS} for row in rows)
    return path


def read_fpr_results(session: Path | None = None) -> pd.DataFrame:
    """Wczytuje ``fpr_results.csv`` sesji ``session`` (domyślnie bieżącej) w kolejności ``FPR_RESULT_COLUMNS``.

    Pusta komórka ``reference_image`` (wtyczka ślepa) jest pustym tekstem, nie ``NaN``.

    Raises:
        FileNotFoundError: Sesja nie ma pliku planu FPR (sesje bez planu FPR, także w starszym formacie).
    """
    path = fpr_results_path(current_dir() if session is None else Path(session))
    if not path.is_file():
        raise FileNotFoundError(f"Brak pliku {path}; uruchom plan analizy FPR (CLI fpr albo benchmark --fpr).")
    results = pd.read_csv(path, dtype={"params": str, "profile": str, "reference_image": str})
    results["reference_image"] = results["reference_image"].fillna("")
    extra = [column for column in results.columns if column not in FPR_RESULT_COLUMNS]
    return results.reindex(columns=[*FPR_RESULT_COLUMNS, *extra])


def write_signature_results(
    rows: Sequence[Mapping[str, Any]], marked: bool, workspace: Path = WORKSPACE_DIR
) -> Path | None:
    """Zastępuje w ``signature_results.csv`` bieżącej sesji wiersze o wartości ``marked`` wierszami ``rows``.

    Wiersze o drugiej wartości ``marked`` pozostają bez zmian (ocena po ekstrakcji i plan FPR zapisują
    swoje części niezależnie); w pliku wiersze ``marked = True`` poprzedzają wiersze ``marked = False``.
    Pusta lista usuwa wiersze ``marked``, a plik bez wierszy jest usuwany.

    Raises:
        ValueError: Klucze wiersza różne od ``SIGNATURE_RESULT_COLUMNS`` albo ``marked`` wiersza różne od argumentu.

    Returns:
        Ścieżka pliku ``signature_results.csv`` albo ``None``, gdy po zmianie plik nie istnieje.
    """
    for row in rows:
        missing = [column for column in SIGNATURE_RESULT_COLUMNS if column not in row]
        unexpected = sorted(set(row) - set(SIGNATURE_RESULT_COLUMNS))
        if missing or unexpected:
            raise ValueError(f"Wiersz signature_results.csv: brak kolumn {missing}, nadmiarowe kolumny {unexpected}.")
        if as_bool(row["marked"]) != bool(marked):
            raise ValueError(f"Wiersz signature_results.csv ma marked={row['marked']!r}, oczekiwano {bool(marked)}.")
    path = signature_results_path(current_dir(workspace))
    kept = _signature_rows_with_marked(path, not marked)
    new_rows = [{column: row[column] for column in SIGNATURE_RESULT_COLUMNS} for row in rows]
    ordered = [*new_rows, *kept] if marked else [*kept, *new_rows]
    if not ordered:
        _remove_path(path)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as signature_file:
        writer = csv.DictWriter(signature_file, fieldnames=SIGNATURE_RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(ordered)
    return path


def read_signature_results(session: Path | None = None) -> pd.DataFrame:
    """Wczytuje ``signature_results.csv`` sesji ``session`` (domyślnie bieżącej) w kolejności ``SIGNATURE_RESULT_COLUMNS``.

    Sesja bez pliku (tryby ``logo`` i ``random``, starsze sesje) daje pustą ramkę z tymi kolumnami, bez błędu.
    Kolumny ``marked``, ``verified`` i ``exact`` są typu ``bool``.
    """
    path = signature_results_path(current_dir() if session is None else Path(session))
    if not path.is_file():
        return pd.DataFrame(columns=list(SIGNATURE_RESULT_COLUMNS))
    results = pd.read_csv(path, dtype={"params": str, "attack_params": str, "profile": str, "payload": str})
    for column in SIGNATURE_BOOL_COLUMNS:
        results[column] = results[column].map(as_bool).astype(bool)
    extra = [column for column in results.columns if column not in SIGNATURE_RESULT_COLUMNS]
    return results.reindex(columns=[*SIGNATURE_RESULT_COLUMNS, *extra])


def _signature_rows_with_marked(path: Path, marked: bool) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as signature_file:
        return [row for row in csv.DictReader(signature_file) if as_bool(row.get("marked")) == marked]


def session_status(session: Path) -> dict[str, Any]:
    """Stan sesji w katalogu ``session``: manifest (lub ``None``), liczba obrazów w etapach, liczba wierszy wyników."""
    session = Path(session)
    manifest = read_manifest(session) if manifest_path(session).is_file() else None
    results_file = results_path(session)
    result_rows = 0
    if results_file.is_file():
        with results_file.open(encoding="utf-8", newline="") as handle:
            result_rows = max(sum(1 for _ in csv.reader(handle)) - 1, 0)
    return {
        "manifest": manifest,
        "stages": {stage: _count_stage_images(session / stage) for stage in STAGE_DIRS},
        "result_rows": result_rows,
    }


def current_status(workspace: Path = WORKSPACE_DIR) -> dict[str, Any]:
    """Stan bieżącej sesji (``session_status`` katalogu ``current/``)."""
    return session_status(current_dir(workspace))


def session_slots(workspace: Path = WORKSPACE_DIR) -> list[dict[str, Any]]:
    """Stan slotów ``current``, ``previous`` i każdej sesji zapisanej.

    Returns:
        Lista słowników z kluczami ``slot`` (nazwa do ``restore_session``/``export_session``),
        ``path`` oraz polami ``session_status``.
    """
    saved_root = Path(workspace) / SAVED_DIR_NAME
    slots = {CURRENT_DIR_NAME: current_dir(workspace), PREVIOUS_DIR_NAME: previous_dir(workspace)}
    slots.update({name: saved_root / name for name in list_saved_sessions(workspace)})
    return [{"slot": slot, "path": path, **session_status(path)} for slot, path in slots.items()]


def saved_session_dir(name: str, workspace: Path = WORKSPACE_DIR) -> Path:
    """Katalog zapisanej sesji ``saved/<name>/``.

    Raises:
        ValueError: Nazwa jest pusta, zaczyna się od kropki, zawiera znaki spoza ``[A-Za-z0-9_.-]``
            albo jest zastrzeżoną nazwą slotu (``current``, ``previous``).
    """
    if not _SESSION_NAME_PATTERN.fullmatch(name):
        raise ValueError(
            f"Nazwa sesji {name!r} jest niedozwolona: litery, cyfry, '_', '.', '-'; pierwszy znak to litera lub cyfra."
        )
    if name in RESERVED_SESSION_NAMES:
        raise ValueError(f"Nazwa sesji {name!r} jest zastrzeżona dla slotu sesji ({sorted(RESERVED_SESSION_NAMES)}).")
    return Path(workspace) / SAVED_DIR_NAME / name


def save_session(name: str, workspace: Path = WORKSPACE_DIR, overwrite: bool = False) -> Path:
    """Kopiuje ``current/`` do ``saved/<name>/`` (sesja samodzielna dzięki ``0_cover/``).

    Raises:
        FileNotFoundError: Bieżąca sesja nie ma manifestu.
        FileExistsError: Sesja o tej nazwie istnieje, a ``overwrite`` jest fałszywe.

    Returns:
        Katalog zapisanej sesji.
    """
    source = current_dir(workspace)
    if not manifest_path(source).is_file():
        raise FileNotFoundError("Bieżąca sesja jest pusta (brak manifest.json); nie ma czego zapisać.")
    target = saved_session_dir(name, workspace)
    if target.exists():
        if not overwrite:
            raise FileExistsError(f"Zapisana sesja {name!r} już istnieje.")
        shutil.rmtree(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(PLACEHOLDER_NAME))
    return target


def list_saved_sessions(workspace: Path = WORKSPACE_DIR) -> list[str]:
    """Posortowane nazwy zapisanych sesji."""
    saved_root = Path(workspace) / SAVED_DIR_NAME
    if not saved_root.is_dir():
        return []
    return sorted(entry.name for entry in saved_root.iterdir() if entry.is_dir())


def delete_saved_session(name: str, workspace: Path = WORKSPACE_DIR) -> None:
    """Usuwa zapisaną sesję ``saved/<name>/``.

    Raises:
        FileNotFoundError: Sesja o tej nazwie nie istnieje.
    """
    target = saved_session_dir(name, workspace)
    if not target.is_dir():
        raise FileNotFoundError(f"Zapisana sesja {name!r} nie istnieje.")
    shutil.rmtree(target)


def preset_path(name: str, workspace: Path = WORKSPACE_DIR) -> Path:
    """Ścieżka pliku presetu ``presets/<name>.json``.

    Raises:
        ValueError: Nazwa jest pusta, zaczyna się od kropki, zawiera znaki spoza ``[A-Za-z0-9_.-]``
            albo jest zastrzeżoną nazwą slotu (``current``, ``previous``).
    """
    if not _SESSION_NAME_PATTERN.fullmatch(name):
        raise ValueError(
            f"Nazwa presetu {name!r} jest niedozwolona: litery, cyfry, '_', '.', '-'; pierwszy znak to litera lub cyfra."
        )
    if name in RESERVED_SESSION_NAMES:
        raise ValueError(f"Nazwa presetu {name!r} jest zastrzeżona dla slotu sesji ({sorted(RESERVED_SESSION_NAMES)}).")
    return presets_dir(workspace) / f"{name}{PRESET_SUFFIX}"


def validate_preset(payload: Mapping[str, Any], *, expected_name: str | None = None) -> dict[str, Any]:
    """Waliduje i normalizuje słownik presetu analizy ``workspace/presets/<nazwa>.json``.

    Wymagane pola: ``name``, ``description``, ``plan``, ``source``, ``profile``, ``payload``
    (``mode``, ``seed``, ``logo``; w trybie ``signature`` także ``text`` i ``signature_bits``),
    ``plugins`` (lista ``{"plugin": ..., "params": {...}}``),
    ``attacks`` (lista kaskad ``[{"name": ..., "params": {...}}, ...]``) oraz ``with_attacks``.

    Raises:
        ValueError: Brak wymaganego pola, niepoprawna nazwa, plan, profil lub struktura wpisu.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("Preset musi być obiektem JSON.")
    missing = [key for key in PRESET_REQUIRED_KEYS if key not in payload]
    if missing:
        raise ValueError(f"Preset nie zawiera wymaganych pól: {missing}.")
    name = payload["name"]
    if not isinstance(name, str) or not _SESSION_NAME_PATTERN.fullmatch(name) or name in RESERVED_SESSION_NAMES:
        raise ValueError(f"Niepoprawna nazwa presetu w polu 'name': {name!r}.")
    if expected_name is not None and name != expected_name:
        raise ValueError(f"Pole 'name' presetu ({name!r}) różni się od nazwy pliku ({expected_name!r}).")
    description = payload["description"]
    if not isinstance(description, str):
        raise ValueError("Pole 'description' presetu musi być tekstem.")
    plan = payload["plan"]
    if plan not in PRESET_PLANS:
        raise ValueError(f"Plan presetu musi należeć do {list(PRESET_PLANS)}, otrzymano: {plan!r}.")
    source = payload["source"]
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Pole 'source' presetu musi być niepustą ścieżką.")
    profile = payload["profile"]
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError(f"Profil presetu musi należeć do {sorted(PROFILES)}, otrzymano: {profile!r}.")
    normalized_payload = _validate_preset_payload(payload["payload"])
    normalized_plugins = _validate_preset_plugins(payload["plugins"])
    normalized_attacks = _validate_preset_attacks(payload["attacks"])
    with_attacks = payload["with_attacks"]
    if not isinstance(with_attacks, bool):
        raise ValueError("Pole 'with_attacks' presetu musi być wartością logiczną (true/false).")
    return {
        "name": name,
        "description": description,
        "plan": plan,
        "source": source.strip(),
        "profile": profile,
        "payload": normalized_payload,
        "plugins": normalized_plugins,
        "attacks": normalized_attacks,
        "with_attacks": with_attacks,
    }


def list_presets(workspace: Path = WORKSPACE_DIR) -> list[str]:
    """Posortowane nazwy zapisanych presetów (bez rozszerzenia ``.json``) w ``workspace/presets/``."""
    root = presets_dir(workspace)
    if not root.is_dir():
        return []
    return sorted(
        entry.stem
        for entry in root.iterdir()
        if entry.is_file()
        and entry.suffix == PRESET_SUFFIX
        and _SESSION_NAME_PATTERN.fullmatch(entry.stem) is not None
        and entry.stem not in RESERVED_SESSION_NAMES
    )


def load_preset(name: str, workspace: Path = WORKSPACE_DIR) -> dict[str, Any]:
    """Wczytuje i waliduje preset ``presets/<name>.json``.

    Raises:
        ValueError: Niedozwolona nazwa, uszkodzony JSON albo niezgodny schemat presetu.
        FileNotFoundError: Preset o tej nazwie nie istnieje.
    """
    path = preset_path(name, workspace)
    if not path.is_file():
        raise FileNotFoundError(f"Preset {name!r} nie istnieje w {display_path(path.parent)}/.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Uszkodzony plik JSON presetu {name!r}: {error}.") from error
    return validate_preset(raw, expected_name=name)


def save_preset(
    name: str,
    payload: Mapping[str, Any],
    overwrite: bool = False,
    workspace: Path = WORKSPACE_DIR,
) -> Path:
    """Zapisuje preset konfiguracji analizy jako ``presets/<name>.json`` (UTF-8, wcięcia 2).

    Pole ``name`` w zapisywanym pliku jest zawsze równe argumentowi ``name``.

    Raises:
        ValueError: Niedozwolona nazwa albo niepoprawny schemat presetu.
        FileExistsError: Preset już istnieje, a ``overwrite`` jest fałszywe.

    Returns:
        Ścieżka zapisanego pliku ``<name>.json``.
    """
    target = preset_path(name, workspace)
    normalized = validate_preset({**payload, "name": name}, expected_name=name)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Preset {name!r} już istnieje.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(normalized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def delete_preset(name: str, workspace: Path = WORKSPACE_DIR) -> None:
    """Usuwa preset ``presets/<name>.json``.

    Raises:
        ValueError: Niedozwolona nazwa presetu.
        FileNotFoundError: Preset o tej nazwie nie istnieje.
    """
    target = preset_path(name, workspace)
    if not target.is_file():
        raise FileNotFoundError(f"Preset {name!r} nie istnieje.")
    target.unlink()


def preset_plugin_requests(preset: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Wpisy wtyczek presetu jako pary ``(klucz_wtyczki, params)`` dla silnika i GUI (z zachowaniem zakresów)."""
    return [(str(entry["plugin"]), dict(entry["params"])) for entry in preset.get("plugins", [])]


def preset_attack_cascades(preset: Mapping[str, Any]) -> list[list[tuple[str, dict[str, Any]]]]:
    """Kaskady ataków presetu jako listy kroków ``(nazwa, params)`` dla silnika i GUI (z zachowaniem zakresów)."""
    return [
        [(str(step["name"]), dict(step["params"])) for step in cascade]
        for cascade in preset.get("attacks", [])
    ]


def _validate_preset_payload(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("Sekcja 'payload' presetu musi być słownikiem.")
    mode = raw.get("mode")
    if mode not in PRESET_PAYLOAD_MODES:
        raise ValueError(f"Tryb ładunku presetu musi należeć do {list(PRESET_PAYLOAD_MODES)}, otrzymano: {mode!r}.")
    seed = raw.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise ValueError(f"Ziarno 'seed' w presecie musi być nieujemną liczbą całkowitą albo null, otrzymano: {seed!r}.")
    logo = raw.get("logo")
    if logo is not None and (not isinstance(logo, str) or not logo.strip()):
        raise ValueError(f"Pole 'logo' w presecie musi być niepustą ścieżką albo null, otrzymano: {logo!r}.")
    normalized: dict[str, Any] = {"mode": mode, "seed": seed, "logo": logo.strip() if isinstance(logo, str) else None}
    if mode == PRESET_SIGNATURE_MODE:
        normalized.update(_validate_preset_signature(raw.get("text"), raw.get("signature_bits")))
    elif raw.get("text") is not None:
        raise ValueError(f"Pole 'text' presetu dotyczy wyłącznie trybu ładunku {PRESET_SIGNATURE_MODE!r}.")
    return normalized


def _validate_preset_signature(text: Any, length: Any) -> dict[str, Any]:
    """Treść podpisu presetu po obcięciu białych znaków i długość ``L`` z walidacją ``payload_mgr.signature_bits``."""
    if not isinstance(text, str):
        raise ValueError(f"Tryb ładunku {PRESET_SIGNATURE_MODE!r} presetu wymaga tekstu w polu 'text', otrzymano: {text!r}.")
    if isinstance(length, bool) or not isinstance(length, int) or length not in SIGNATURE_LENGTHS:
        raise ValueError(
            f"Pole 'signature_bits' presetu musi należeć do {list(SIGNATURE_LENGTHS)}, otrzymano: {length!r}."
        )
    signature_bits(text, length)
    return {"text": clean_signature_text(text), "signature_bits": length}


def _validate_preset_plugins(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        raise ValueError("Sekcja 'plugins' presetu musi być listą.")
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, Mapping):
            raise ValueError(f"Wpis wtyczki #{index} presetu musi być słownikiem.")
        plugin = item.get("plugin")
        params = item.get("params")
        if not isinstance(plugin, str) or not plugin.strip():
            raise ValueError(f"Wpis wtyczki #{index} presetu wymaga niepustego pola 'plugin'.")
        if not isinstance(params, Mapping):
            raise ValueError(f"Wpis wtyczki #{index} presetu wymaga słownika 'params'.")
        normalized.append({"plugin": plugin.strip(), "params": dict(params)})
    return normalized


def _validate_preset_attacks(raw: Any) -> list[list[dict[str, Any]]]:
    if not isinstance(raw, list):
        raise ValueError("Sekcja 'attacks' presetu musi być listą kaskad.")
    normalized: list[list[dict[str, Any]]] = []
    for cascade_index, cascade in enumerate(raw, start=1):
        if not isinstance(cascade, list) or not cascade:
            raise ValueError(f"Kaskada #{cascade_index} presetu musi być niepustą listą kroków.")
        steps: list[dict[str, Any]] = []
        for step_index, step in enumerate(cascade, start=1):
            if not isinstance(step, Mapping):
                raise ValueError(f"Krok #{step_index} kaskady #{cascade_index} presetu musi być słownikiem.")
            name = step.get("name")
            params = step.get("params")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Krok #{step_index} kaskady #{cascade_index} presetu wymaga pola 'name'.")
            if not isinstance(params, Mapping):
                raise ValueError(f"Krok #{step_index} kaskady #{cascade_index} presetu wymaga słownika 'params'.")
            steps.append({"name": name.strip(), "params": dict(params)})
        normalized.append(steps)
    return normalized


def errors_log_path(workspace: Path = WORKSPACE_DIR) -> Path:
    """Ścieżka ``workspace/logs/app_errors.jsonl``."""
    return Path(workspace) / LOGS_DIR_NAME / ERRORS_LOG_NAME


def log_error(error: BaseException, context: Mapping[str, Any], workspace: Path = WORKSPACE_DIR) -> Path:
    """Dopisuje błąd jako jeden obiekt JSON w linii ``app_errors.jsonl``.

    Args:
        error: Przechwycony wyjątek.
        context: Opis kombinacji, w której wystąpił (np. etap, obraz, wtyczka, atak).

    Returns:
        Ścieżka pliku dziennika błędów.
    """
    entry = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "error_type": type(error).__name__,
        "message": str(error),
        "context": dict(context),
        "traceback": "".join(traceback.format_exception(error)),
    }
    path = errors_log_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    return path


def _image_stem(image_name: str) -> str:
    return Path(image_name).stem


def _package_version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "unknown"


def _require_stage(stage: str) -> None:
    if stage not in STAGE_DIRS:
        raise ValueError(f"Nieznany etap {stage!r}; dozwolone: {list(STAGE_DIRS)}.")


def _remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _clear_directory(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for entry in directory.iterdir():
        if entry.name != PLACEHOLDER_NAME:
            _remove_path(entry)


def _move_contents(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if not source.is_dir():
        return
    for entry in source.iterdir():
        if entry.name != PLACEHOLDER_NAME:
            shutil.move(str(entry), str(target / entry.name))


def _swap_current_and_previous(workspace: Path) -> None:
    current = current_dir(workspace)
    previous = previous_dir(workspace)
    if not manifest_path(current).is_file():
        clear_current(workspace)
    # Katalog przejściowy usuwany jest tylko pusty (rmdir): przy błędzie przenoszenia
    # zawiera bieżącą sesję i pozostaje na dysku do ręcznego odzyskania.
    holding = Path(tempfile.mkdtemp(prefix=SWAP_DIR_PREFIX, dir=workspace))
    _move_contents(current, holding)
    _move_contents(previous, current)
    _move_contents(holding, previous)
    holding.rmdir()


def _replace_directory(source: Path, target: Path) -> None:
    if not target.exists():
        source.rename(target)
        return
    # Poprzednia zawartość celu jest usuwana dopiero po udanym przeniesieniu nowej: przy
    # błędzie zmiany nazwy (np. plik celu otwarty w innym programie) cel wraca na miejsce.
    replaced = Path(tempfile.mkdtemp(prefix=IMPORT_REPLACED_PREFIX, dir=target.parent))
    replaced.rmdir()
    target.rename(replaced)
    try:
        source.rename(target)
    except OSError:
        replaced.rename(target)
        raise
    shutil.rmtree(replaced)


def _write_zip(source: Path, target: Path, root_name: str) -> None:
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source.rglob("*")):
            if path.is_file() and path.name != PLACEHOLDER_NAME:
                archive.write(path, (Path(root_name) / path.relative_to(source)).as_posix())


def _prepare_import(
    source: Path, logo: bool, region: CropRegion | None
) -> tuple[np.ndarray, int, int, CoverOperation | None]:
    if source.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(f"Plik {source.name} ma nieobsługiwane rozszerzenie; dozwolone: {sorted(IMAGE_EXTENSIONS)}.")
    original = load_logo_rgb(source) if logo else load_original_rgb(source)
    height, width = original.shape[:2]
    if logo:
        return original, height, width, None
    return to_cover(original, region), height, width, cover_operation(original.shape, region)


def _count_stage_images(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for _ in directory.glob(f"*{IMAGE_SUFFIX}"))
