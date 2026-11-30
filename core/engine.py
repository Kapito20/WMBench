"""Silnik potoku: wykrywanie wtyczek, etapy ``embed``, ``attack``, ``extract``, ``evaluate`` i funkcje na pliku własnym.

Każdy etap czyta cały katalog etapu poprzedniego w ``workspace/current/`` i zapisuje
wynik do własnego katalogu; ``run()`` i ``benchmark()`` są wyłącznie złożeniem tych
etapów, a nowa analiza zaczyna się od przeniesienia ``current/`` do ``previous/``.
``attack_file()`` i ``extract_file()`` przetwarzają plik własny bez zmiany sesji.
``evaluate_fpr()`` (opcjonalny plan analizy FPR) odczytuje znak z nieznakowanych obrazów
``0_cover/`` i zapisuje ``fpr_results.csv`` obok niezmienionego ``results.csv``; ``benchmark(fpr=True)``
wykonuje ten plan na nośnikach benchmarku, co daje zestawienie ``TPR@FPR``.
Tryb ładunku ``signature`` osadza skrót SHA3 tekstu powtórzony na nośniku profilu; ``evaluate()``
i plan FPR dopisują wtedy wynik głosowania większościowego i weryfikacji do ``signature_results.csv``.
Wtyczki użytkownika z ``workspace/plugins/`` są wykrywane obok wtyczek bazowych z ``plugins/``;
``install_plugin()`` przyjmuje plik dopiero po zaliczeniu ``test_plugin.py``.
Błąd pojedynczej kombinacji obraz × wtyczka × atak trafia do
``workspace/logs/app_errors.jsonl``, a etap przechodzi do następnej kombinacji.
Błędne dane wejściowe (nieznana wtyczka, parametr, atak, profil) zgłaszają wyjątek
przed rozpoczęciem pracy.

Poza układem sesji manifest przechowuje klucz ``timings`` z czasami ``embed()``
i ``extract()`` każdej kombinacji, bo etapy są osobnymi wywołaniami (osobnymi
komendami CLI), a kolumny czasów wypełnia dopiero ``evaluate()``.
"""

import hashlib
import importlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import time
from decimal import Decimal, InvalidOperation
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from core import attack_mgr, metrics, payload_mgr, storage_mgr
from core.image_mgr import (
    COVER_SIZE,
    IMAGE_EXTENSIONS,
    image_files,
    load_image,
    replace_luminance,
    require_distinct_stems,
    save_png,
    split_luminance,
)
from core.payload_mgr import DEFAULT_RANDOM_SEED, DEFAULT_SIGNATURE_BITS, SIGNATURE_HASH_NAME, PayloadProfile
from core.storage_mgr import (
    ATTACKED_STAGE,
    COVER_STAGE,
    EMBEDDED_STAGE,
    EXTRACTED_STAGE,
    PROJECT_ROOT,
    RESULT_COLUMNS,
    WORKSPACE_DIR,
    display_path,
    project_path,
)
from plugins.base_plugin import BasePlugin

PLUGINS_DIR: Path = PROJECT_ROOT / "plugins"
PLUGIN_FILE_SUFFIX: str = "_plugin.py"
PLUGIN_CLASS_NAME: str = "WatermarkPlugin"
PLUGIN_CONFIG_NAME: str = "PLUGIN_CONFIG"
USER_PLUGIN_MODULE_PREFIX: str = "waterapp_user_plugin_"
PLUGIN_TEST_SCRIPT: Path = PROJECT_ROOT / "test_plugin.py"
PLUGIN_TEST_TIMEOUT_S: int = 600
PLUGIN_TEST_STDERR_LINES: int = 5
REQUIRED_CONFIG_KEYS: tuple[str, ...] = (
    "name",
    "summary",
    "source",
    "domain",
    "supported_colorspaces",
    "supported_profiles",
    "max_capacity_bits",
    "is_blind",
    "requires_gpu",
    "params",
)
LUMINANCE_COLORSPACE: str = "Grayscale"

DEFAULT_PROFILE: str = "A"
DEFAULT_LOGO: Path = PROJECT_ROOT / "src" / "logo.png"
PAYLOAD_LOGO: str = "logo"
PAYLOAD_RANDOM: str = "random"
PAYLOAD_SIGNATURE: str = "signature"
PAYLOAD_MODES: tuple[str, ...] = (PAYLOAD_LOGO, PAYLOAD_RANDOM, PAYLOAD_SIGNATURE)
SIGNATURE_LABEL_DIGITS: int = 8
SIGNATURE_ROW_KEYS: tuple[str, ...] = ("image", "plugin", "params", "profile", "payload", "attack", "attack_params")
LOGO_BIT_THRESHOLD: int = 128

MODE_SINGLE: str = "single"
MODE_BENCHMARK: str = "benchmark"
MODE_FPR: str = "fpr"

STAGE_EMBED: str = "embed"
STAGE_ATTACK: str = "attack"
STAGE_EXTRACT: str = "extract"
STAGE_EVALUATE: str = "evaluate"
STAGE_ORDER: tuple[str, ...] = (STAGE_EMBED, STAGE_ATTACK, STAGE_EXTRACT, STAGE_EVALUATE)
STAGE_FPR: str = "fpr"
"""Plan analizy FPR: etap niezależny od łańcucha ``STAGE_ORDER`` (czyta wyłącznie ``0_cover/`` i manifest)."""

TIMINGS_KEY: str = "timings"
EMBED_TIMES_KEY: str = "embed_time_s"
EXTRACT_TIMES_KEY: str = "extract_time_s"

ATTACK_STEP_SEPARATOR: str = "+"
ATTACK_NAME_SEPARATOR: str = ":"
ATTACK_PARAM_SEPARATOR: str = ","
ATTACK_VALUE_SEPARATOR: str = "="

RANGE_SEPARATOR: str = ".."
RANGE_PARTS: int = 3
MAX_RANGE_VALUES: int = 50

ProgressCallback = Callable[[int, int], None]
PluginRequest = str | tuple[str, Mapping[str, Any]] | Mapping[str, Any]
AttackRequest = str | attack_mgr.Cascade
PathLike = str | Path


@dataclass(frozen=True)
class PluginInfo:
    """Wykryta wtyczka: klucz (nazwa pliku bez ``_plugin.py``), ścieżka, ``PLUGIN_CONFIG`` i klasa.

    ``user`` – wtyczka użytkownika z ``workspace/plugins/``, a nie bazowa z ``plugins/``.
    ``display_name`` – etykieta do wyświetlenia w GUI, CLI i raportach: ``PLUGIN_CONFIG["name"]``,
    a przy kolizji nazwy u wtyczki użytkownika rozróżniona kluczem ``<name> (<klucz>)``.
    """

    key: str
    path: str
    config: Mapping[str, Any]
    plugin_class: type[BasePlugin]
    user: bool = False
    display_name: str = ""

    def __post_init__(self) -> None:
        if not self.display_name:
            object.__setattr__(self, "display_name", str(self.config["name"]))

    @property
    def description(self) -> str:
        """Fraza opisu działania ``PLUGIN_CONFIG["summary"]``."""
        return str(self.config["summary"])

    @property
    def is_blind(self) -> bool:
        """``False``, gdy ekstrakcja wymaga obrazu referencyjnego z ``0_cover/``."""
        return bool(self.config["is_blind"])

    @property
    def uses_luminance(self) -> bool:
        """``True`` dla wtyczek ``"Grayscale"``: silnik przekazuje kanał Y (pomost YCbCr)."""
        return self.config["supported_colorspaces"][0] == LUMINANCE_COLORSPACE

    @property
    def max_capacity_bits(self) -> int:
        """Pojemność zadeklarowana w ``PLUGIN_CONFIG``."""
        return int(self.config["max_capacity_bits"])

    @property
    def tunable_params(self) -> tuple[str, ...]:
        """Nazwy parametrów sterowalnych w GUI (``"tunable": True``) w kolejności deklaracji.

        Flaga dotyczy wyłącznie kontrolek GUI: ``resolve_plugin_params`` przyjmuje nadpisanie każdego parametru.
        """
        return tuple(name for name, spec in self.config["params"].items() if spec.get("tunable") is True)

    def default_params(self) -> dict[str, Any]:
        """Wartości domyślne wszystkich hiperparametrów z ``PLUGIN_CONFIG["params"]``."""
        return {name: spec["default"] for name, spec in self.config["params"].items()}

    def supports(self, profile: PayloadProfile) -> bool:
        """Czy profil ładunku jest zadeklarowany w ``supported_profiles``."""
        return profile.config_key in self.config["supported_profiles"]


@dataclass(frozen=True)
class PluginEntry:
    """Pozycja listy algorytmów: wtyczka z kompletem rozwiązanych hiperparametrów."""

    info: PluginInfo
    params: Mapping[str, Any]

    @property
    def params_json(self) -> str:
        """Wartość kolumny ``params`` w ``results.csv``."""
        return storage_mgr.canonical_json(dict(self.params))

    def manifest_entry(self) -> dict[str, Any]:
        """Wpis listy ``plugins`` w ``manifest.json``."""
        return {"path": self.info.path, "params": dict(self.params)}

    def create(self) -> BasePlugin:
        """Nowa instancja ``WatermarkPlugin(**params)``."""
        return self.info.plugin_class(**self.params)


@dataclass(frozen=True)
class PluginCheck:
    """Jedna kontrola ``test_plugin.py``: grupa, nazwa, wynik i szczegóły niezaliczenia."""

    group: str
    name: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class PluginInstallReport:
    """Wynik wczytania wtyczki użytkownika: kontrole ``test_plugin.py`` i ścieżka kopii po przyjęciu.

    ``metrics`` i ``warnings`` są informacyjne (np. PSNR poza zakresem kalibracji); o przyjęciu
    decydują wyłącznie ``checks``.
    """

    source: Path
    key: str
    passed: bool
    checks: tuple[PluginCheck, ...]
    metrics: tuple[tuple[str, str], ...] = ()
    warnings: tuple[str, ...] = ()
    installed: Path | None = None

    @property
    def failed_checks(self) -> tuple[PluginCheck, ...]:
        """Kontrole niezaliczone w kolejności wykonania."""
        return tuple(check for check in self.checks if not check.passed)


@dataclass(frozen=True)
class PayloadSpec:
    """Źródło bitów ładunku.

    Pola ``text``, ``hash``, ``signature_bits`` i ``digest`` opisują tryb ``signature`` (skrót
    szesnastkowy podpisu o długości ``signature_bits``); w trybach ``logo`` i ``random`` są puste,
    więc manifesty starszych sesji tworzą obiekt bez zmian.
    """

    mode: str
    seed: int | None = None
    logo: str | None = None
    text: str | None = None
    hash: str | None = None
    signature_bits: int | None = None
    digest: str | None = None

    @property
    def is_signature(self) -> bool:
        """Czy ładunek jest podpisem tekstowym (tryb ``signature``)."""
        return self.mode == PAYLOAD_SIGNATURE

    @property
    def label(self) -> str:
        """Wartość kolumny ``payload``: ``random:seed=<seed>``, ``logo:<plik>`` albo ``signature:sha3-256:L=<L>:<skrót>``."""
        if self.mode == PAYLOAD_RANDOM:
            return f"{PAYLOAD_RANDOM}:seed={self.seed}"
        if self.is_signature:
            prefix = (self.digest or "")[:SIGNATURE_LABEL_DIGITS]
            return f"{PAYLOAD_SIGNATURE}:{self.hash}:L={self.signature_bits}:{prefix}"
        return f"{PAYLOAD_LOGO}:{Path(self.logo or '').name}"

    def manifest_entry(self) -> dict[str, Any]:
        """Sekcja ``payload`` w ``manifest.json``."""
        if self.is_signature:
            return {
                "mode": self.mode,
                "text": self.text,
                "hash": self.hash,
                "signature_bits": self.signature_bits,
                "digest": self.digest,
                "seed": None,
                "logo": None,
            }
        return {"mode": self.mode, "seed": self.seed, "logo": self.logo}

    def signature_reference(self) -> np.ndarray:
        """Bity podpisu wzorcowego (tryb ``signature``).

        Raises:
            ValueError: Ładunek nie jest podpisem.
        """
        if not self.is_signature:
            raise ValueError(f"Ładunek w trybie {self.mode!r} nie jest podpisem tekstowym.")
        return payload_mgr.signature_from_hex(self.digest or "")

    def bits(self, image_name: str, profile: PayloadProfile) -> np.ndarray:
        """Ładunek dla obrazu ``image_name`` (tryb ``random``) albo wspólny ładunek logo lub nośnik podpisu."""
        if self.mode == PAYLOAD_RANDOM:
            return payload_mgr.random_bits(image_name, profile, int(self.seed or 0))
        if self.is_signature:
            return payload_mgr.repeat_signature(self.signature_reference(), profile.n_bits)
        return payload_mgr.logo_to_bits(payload_mgr.load_logo(project_path(self.logo or "")), profile)


@dataclass
class StageReport:
    """Wynik etapu: zapisane pliki, opisy błędów kombinacji i (po ocenie) wiersze ``results.csv``.

    ``fpr_results`` – wiersze ``fpr_results.csv`` po planie analizy FPR (``evaluate_fpr``);
    ``signature_results`` – wiersze ``signature_results.csv`` sesji ``signature`` po ocenie lub planie FPR.
    """

    stage: str
    outputs: list[Path] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    results: pd.DataFrame | None = None
    fpr_results: pd.DataFrame | None = None
    signature_results: pd.DataFrame | None = None


@dataclass
class PipelineReport:
    """Wynik ``run()`` lub ``benchmark()``: raporty kolejnych etapów."""

    stages: list[StageReport]

    @property
    def results(self) -> pd.DataFrame:
        """Wiersze ``results.csv`` z ostatniej oceny."""
        for report in reversed(self.stages):
            if report.results is not None:
                return report.results
        return _empty_results()

    @property
    def errors(self) -> list[str]:
        """Błędy wszystkich etapów w kolejności wystąpienia."""
        return [error for report in self.stages for error in report.errors]

    @property
    def fpr_results(self) -> pd.DataFrame | None:
        """Wiersze ``fpr_results.csv`` planu FPR (``benchmark(fpr=True)``); bez planu FPR – ``None``."""
        for report in reversed(self.stages):
            if report.fpr_results is not None:
                return report.fpr_results
        return None

    @property
    def signature_results(self) -> pd.DataFrame | None:
        """Wiersze ``signature_results.csv`` z ostatniego etapu, który je zapisał; poza trybem ``signature`` – ``None``."""
        for report in reversed(self.stages):
            if report.signature_results is not None:
                return report.signature_results
        return None


@dataclass(frozen=True)
class SignatureCheck:
    """Weryfikacja podpisu odczytanego głosowaniem większościowym (plik własny, ``extract_file(text=…)``)."""

    signature_bits: int
    expected_digest: str
    decoded_digest: str
    copies: int
    ties: int
    hamming: int
    signature_ber: float
    tau_bits: int
    verified: bool
    exact: bool


@dataclass(frozen=True)
class FileExtraction:
    """Odczyt znaku z pliku własnego (``extract_file()``).

    ``ber`` i ``ncc`` (kanał, przed głosowaniem) są puste bez logo wzorcowego i bez tekstu podpisu;
    ``signature`` – wynik weryfikacji podpisu, gdy podano tekst.
    """

    plugin: str
    params: Mapping[str, Any]
    profile: str
    bits: np.ndarray
    logo: np.ndarray
    capacity_bits: int
    ber: float | None
    ncc: float | None
    extract_time_s: float
    output: Path | None
    signature: SignatureCheck | None = None


@dataclass(frozen=True)
class _Combination:
    image_name: str
    plugin: PluginEntry
    cascade: attack_mgr.Cascade

    @property
    def image_stem(self) -> str:
        return storage_mgr.cover_stem(self.image_name)

    @property
    def embedded_stem(self) -> str:
        return storage_mgr.embedded_stem(self.image_name, self.plugin.info.key, self.plugin.params)

    @property
    def source_stem(self) -> str:
        """Nazwa pliku wejściowego ekstrakcji: obraz ze znakiem (``none``) albo zaatakowany."""
        if not self.cascade:
            return self.embedded_stem
        return storage_mgr.attacked_stem(self.embedded_stem, self.cascade)

    @property
    def extracted_stem(self) -> str:
        return storage_mgr.attacked_stem(self.embedded_stem, self.cascade)

    @property
    def attack_label(self) -> str:
        return storage_mgr.cascade_label(self.cascade)

    def context(self, stage: str) -> dict[str, Any]:
        return {
            "stage": stage,
            "image": self.image_name,
            "plugin": self.plugin.info.key,
            "params": self.plugin.params_json,
            "attack": self.attack_label,
            "attack_params": storage_mgr.cascade_params_json(self.cascade),
        }


class _Progress:
    def __init__(self, total: int, callback: ProgressCallback | None) -> None:
        self.total = total
        self.done = 0
        self.callback = callback

    def step(self, count: int = 1) -> None:
        self.done += count
        if self.callback is not None:
            self.callback(self.done, self.total)


class _PluginPool:
    """Jedna instancja wtyczki na pozycję listy algorytmów w obrębie etapu (wagi DL ładowane raz)."""

    def __init__(self) -> None:
        self._instances: dict[tuple[str, str], BasePlugin] = {}

    def get(self, entry: PluginEntry) -> BasePlugin:
        key = (entry.info.path, entry.params_json)
        if key not in self._instances:
            self._instances[key] = entry.create()
        return self._instances[key]


def discover_plugins(workspace: Path = WORKSPACE_DIR) -> dict[str, PluginInfo]:
    """Wykrywa wtyczki bazowe ``plugins/<podkatalog>/*_plugin.py`` i wtyczki użytkownika ``workspace/plugins/*_plugin.py``.

    Wtyczka, której nie da się zaimportować lub której ``PLUGIN_CONFIG`` jest niekompletny,
    jest pomijana, a błąd trafia do ``app_errors.jsonl``. Powtórzony klucz
    też: zostaje pierwszy plik w kolejności rejestru (wtyczki bazowe przed wtyczkami użytkownika).

    Returns:
        Słownik klucz → ``PluginInfo`` w kolejności rejestru.
    """
    discovered: dict[str, PluginInfo] = {}
    first_paths: dict[str, Path] = {}
    for path in _plugin_files(workspace):
        key = _plugin_key(path)
        if key in first_paths:
            _log_duplicate_key(first_paths[key], path, workspace)
            continue
        first_paths[key] = path
        try:
            info = _load_plugin_file(path)
        except Exception as error:
            storage_mgr.log_error(error, {"stage": "discover", "plugin": display_path(path)}, workspace)
            continue
        discovered[info.key] = info
    return _resolve_display_names(discovered)


def plugin_keys(workspace: Path = WORKSPACE_DIR) -> list[str]:
    """Klucze wtyczek w kolejności rejestru (bazowe, potem użytkownika), bez importu modułów."""
    return list(dict.fromkeys(_plugin_key(path) for path in _plugin_files(workspace)))


def plugin_registry_signature(workspace: Path = WORKSPACE_DIR) -> tuple[tuple[str, int, int], ...]:
    """Sygnatura plików rejestru ``(klucz, mtime_ns, rozmiar)`` bez importu modułów (pamięć nazw)."""
    signature: list[tuple[str, int, int]] = []
    seen: set[str] = set()
    for path in _plugin_files(workspace):
        key = _plugin_key(path)
        if key in seen:
            continue
        seen.add(key)
        status = path.stat()
        signature.append((key, status.st_mtime_ns, status.st_size))
    return tuple(signature)


def builtin_plugin_keys() -> list[str]:
    """Klucze wtyczek bazowych z ``plugins/<podkatalog>/`` (zastrzeżone dla wtyczek użytkownika)."""
    return [_plugin_key(path) for path in _builtin_plugin_files()]


def format_disambiguated_name(name: str, key: str) -> str:
    """Etykieta wtyczki o powtórzonej nazwie ``PLUGIN_CONFIG["name"]``."""
    return f"{name} ({key})"


def resolve_install_key(key: str, workspace: Path = WORKSPACE_DIR) -> str:
    """Docelowy klucz wtyczki użytkownika w ``workspace/plugins/``.

    Klucz wolny lub należący już do wtyczki użytkownika pozostaje bez zmian (nowa wtyczka albo
    aktualizacja). Konflikt z kluczem wtyczki bazowej jest rozwiązywany pierwszym wolnym sufiksem
    ``<klucz>_2``, ``<klucz>_3``, … spoza zajętych kluczy rejestru.
    """
    if key not in builtin_plugin_keys():
        return key
    occupied = set(plugin_keys(workspace))
    suffix = 2
    while f"{key}_{suffix}" in occupied:
        suffix += 1
    return f"{key}_{suffix}"


def _resolve_display_names(discovered: Mapping[str, PluginInfo]) -> dict[str, PluginInfo]:
    """Rozwiązuje kolizje ``PLUGIN_CONFIG["name"]`` (bez rozróżniania wielkości liter).

    Wtyczki bazowe zachowują czystą nazwę z konfiguracji; wtyczki użytkownika dzielące nazwę
    z inną wtyczką rejestru dostają rozróżnik `` (<klucz>)``, gwarantujący unikalność etykiet
    w GUI, CLI i raportach.
    """
    counts: dict[str, int] = {}
    for info in discovered.values():
        folded = str(info.config["name"]).casefold()
        counts[folded] = counts.get(folded, 0) + 1
    used: set[str] = set()
    resolved: dict[str, PluginInfo] = {}
    for key, info in discovered.items():
        raw_name = str(info.config["name"])
        needs_key = (info.user and counts[raw_name.casefold()] > 1) or raw_name.casefold() in used
        label = format_disambiguated_name(raw_name, key) if needs_key else raw_name
        while label.casefold() in used:
            label = f"{label} [{key}]"
        used.add(label.casefold())
        resolved[key] = replace(info, display_name=label)
    return resolved


def is_builtin_plugin(path: PathLike) -> bool:
    """Czy plik leży bezpośrednio w ``plugins/<podkatalog>/`` (wtyczka bazowa)."""
    return Path(path).resolve().parent.parent == PLUGINS_DIR.resolve()


def get_plugin(identifier: str, workspace: Path = WORKSPACE_DIR) -> PluginInfo:
    """Zwraca wtyczkę po kluczu (``dct``) lub ścieżce (``plugins/classic/dct_plugin.py``, ``workspace/plugins/…``).

    Przy powtórzonym kluczu wybiera, jak ``discover_plugins()``, pierwszy plik w kolejności rejestru
    (wtyczka bazowa przed wtyczką użytkownika), a duplikat trafia do ``app_errors.jsonl``.

    Raises:
        KeyError: Brak wtyczki o tym kluczu.
        ValueError: Ścieżka spoza ``plugins/<podkatalog>/`` i ``workspace/plugins/`` lub niezgodna
            ze wzorcem ``*_plugin.py``.
        FileNotFoundError: Plik wtyczki nie istnieje.
    """
    if identifier.endswith(".py") or "/" in identifier or "\\" in identifier:
        return _load_plugin_file(_plugin_path_from_identifier(identifier, workspace))
    matches = [path for path in _plugin_files(workspace) if _plugin_key(path) == identifier]
    if not matches:
        available = sorted({_plugin_key(path) for path in _plugin_files(workspace)})
        raise KeyError(f"Nieznana wtyczka {identifier!r}; dostępne: {available}.")
    for duplicate in matches[1:]:
        _log_duplicate_key(matches[0], duplicate, workspace)
    return _load_plugin_file(matches[0])


def install_plugin(source: PathLike, workspace: Path = WORKSPACE_DIR) -> PluginInstallReport:
    """Wczytuje wtyczkę użytkownika: testy ``test_plugin.py``, a po ich zaliczeniu kopia do ``workspace/plugins/``.

    Testy biegną w osobnym procesie z limitem ``PLUGIN_TEST_TIMEOUT_S``, więc zawieszona lub
    przerwana wtyczka nie blokuje GUI ani CLI. Plik o kluczu wtyczki użytkownika już wczytanej
    zastępuje ją (aktualizacja); konflikt z kluczem wtyczki bazowej jest rozwiązywany przy imporcie
    sufiksem ``_2``, ``_3``, … bez zmiany pliku źródłowego; wtyczka niezaliczona nie jest zapisywana.

    Raises:
        FileNotFoundError: Plik nie istnieje.
    """
    path = Path(source).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku wtyczki: {source}")
    report = _run_plugin_tests(path, workspace)
    if not report.passed:
        return report
    target_key = resolve_install_key(report.key, workspace)
    target = storage_mgr.plugins_dir(workspace) / f"{target_key}{PLUGIN_FILE_SUFFIX}"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.resolve() != path:
        shutil.copyfile(path, target)
    return replace(report, key=target_key, installed=target)


def remove_plugin(key: str, workspace: Path = WORKSPACE_DIR) -> Path:
    """Usuwa wtyczkę użytkownika ``workspace/plugins/<klucz>_plugin.py``; plik źródłowy użytkownika zostaje.

    Sesje, które jej używały, zachowują wyniki, ale ich etapów nie da się już wykonać ponownie.

    Raises:
        ValueError: Klucz wtyczki bazowej z ``plugins/``.
        KeyError: Brak wtyczki użytkownika o tym kluczu.
    """
    if key in builtin_plugin_keys():
        raise ValueError(f"Wtyczka {key!r} jest wtyczką bazową z plugins/ i nie może zostać usunięta.")
    target = storage_mgr.plugins_dir(workspace) / f"{key}{PLUGIN_FILE_SUFFIX}"
    if not target.is_file():
        raise KeyError(f"Brak wtyczki użytkownika {key!r} w {display_path(target.parent)}/.")
    target.unlink()
    _USER_MODULES.pop(target.resolve(), None)
    return target


def resolve_plugin_params(info: PluginInfo, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Komplet hiperparametrów: wartości domyślne nadpisane i zwalidowane według ``PLUGIN_CONFIG["params"]``.

    Wartości tekstowe (np. z CLI) są rzutowane na zadeklarowany typ.

    Raises:
        KeyError: Parametr nieobecny w ``PLUGIN_CONFIG["params"]``.
        ValueError: Wartość niezgodna z typem, zakresem ``min``/``max`` lub ``choices``.
    """
    schema: Mapping[str, Mapping[str, Any]] = info.config["params"]
    unknown = sorted(set(overrides or {}) - set(schema))
    if unknown:
        raise KeyError(f"Wtyczka {info.key!r} nie ma parametrów {unknown}; dozwolone: {sorted(schema)}.")
    resolved = info.default_params()
    for name, value in (overrides or {}).items():
        resolved[name] = _coerce_plugin_param(info.key, name, value, schema[name])
    return resolved


def resolve_plugins(
    requests: Sequence[PluginRequest], profile: PayloadProfile, workspace: Path = WORKSPACE_DIR
) -> list[PluginEntry]:
    """Zamienia listę algorytmów na wtyczki z rozwiązanymi parametrami (bez powtórzeń).

    Parametr liczbowy zapisany jako zakres ``start..stop..step`` daje jedną gałąź na wartość.

    Raises:
        ValueError: Pusta lista algorytmów, wtyczka nie obsługuje profilu albo błędny zakres
            (dwa zakresy w jednym żądaniu, parametr nieliczbowy, ponad ``MAX_RANGE_VALUES`` wartości).
    """
    entries: list[PluginEntry] = []
    seen: set[tuple[str, str]] = set()
    for request in requests:
        identifier, overrides = _split_plugin_request(request)
        info = get_plugin(identifier, workspace)
        if not info.supports(profile):
            raise ValueError(
                f"Wtyczka {info.key!r} nie obsługuje profilu {profile.name}; "
                f"zadeklarowane: {list(info.config['supported_profiles'])}."
            )
        for variant in _expand_plugin_overrides(info, overrides):
            entry = PluginEntry(info, resolve_plugin_params(info, variant))
            if (info.path, entry.params_json) not in seen:
                seen.add((info.path, entry.params_json))
                entries.append(entry)
    if not entries:
        raise ValueError("Lista algorytmów jest pusta.")
    return entries


def parse_attack_spec(text: str) -> list[attack_mgr.AttackStep]:
    """Parsuje składnię ``jpeg:quality=50+gaussian_noise:sigma=5``.

    Kolejne parametry kroku oddziela przecinek (``rotation:angle=10,oracle_resync=true``).
    ``none`` oznacza brak ataku i daje pustą kaskadę.

    Raises:
        ValueError: Pusty krok lub parametr bez znaku ``=``.
    """
    if text.strip() == metrics.NO_ATTACK:
        return []
    return [_parse_attack_step(step) for step in text.split(ATTACK_STEP_SEPARATOR)]


def parse_plugin_spec(text: str) -> tuple[str, dict[str, str]]:
    """Parsuje składnię ``--plugin``: ``dct`` albo ``dct:quant_scale=1.0,seed=7``.

    Separatorem jest ostatni dwukropek, po którym występuje ``=``, więc ścieżka z literą dysku
    (``D:/…/dct_plugin.py``) nie jest mylona z listą parametrów. Wartości pozostają tekstem
    (także zakres ``start..stop..step``); rzutowanie na typy z ``PLUGIN_CONFIG`` wykonuje ``resolve_plugins``.

    Raises:
        ValueError: Parametr bez znaku ``=`` albo bez nazwy.
    """
    identifier, separator, raw_params = text.rpartition(ATTACK_NAME_SEPARATOR)
    if not separator or ATTACK_VALUE_SEPARATOR not in raw_params:
        return text.strip(), {}
    return identifier.strip(), _parse_assignments(raw_params, "wtyczki")


def format_spec_params(params: Mapping[str, Any]) -> str:
    """Parametry w składni CLI ``nazwa=wartość,nazwa=wartość`` (odwrotność parsowania parametrów ``--plugin`` i ``--attack``)."""
    return ATTACK_PARAM_SEPARATOR.join(f"{name}{ATTACK_VALUE_SEPARATOR}{value}" for name, value in params.items())


def format_plugin_spec(key: str, params: Mapping[str, Any]) -> str:
    """Wpis listy algorytmów w składni ``--plugin``: ``dct:quant_scale=0.5..1.5..0.25,seed=42``; bez parametrów – klucz."""
    return f"{key}{ATTACK_NAME_SEPARATOR}{format_spec_params(params)}" if params else key


def format_attack_spec(cascade: Sequence[tuple[str, Mapping[str, Any]]]) -> str:
    """Kaskada w składni ``--attack`` (odwrotność ``parse_attack_spec``): ``jpeg:quality=50+median:kernel=3``.

    Pusta kaskada to ``none``; krok bez parametrów to sama nazwa ataku.
    """
    if not cascade:
        return metrics.NO_ATTACK
    return ATTACK_STEP_SEPARATOR.join(format_plugin_spec(name, params) for name, params in cascade)


def manifest_cascades(manifest: Mapping[str, Any]) -> list[list[attack_mgr.AttackStep]]:
    """Kaskady sekcji ``attacks`` manifestu jako listy kroków ``(nazwa, parametry)`` (kopie słowników parametrów)."""
    return [[(step["name"], dict(step["params"])) for step in cascade] for cascade in manifest.get("attacks", [])]


def resolve_cascades(attacks: Sequence[AttackRequest]) -> list[attack_mgr.Cascade]:
    """Lista kaskad z kompletem parametrów; bez ``none`` (oceniany zawsze) i bez powtórzeń.

    Każdy element to tekst w składni ``parse_attack_spec`` albo lista kroków ``(nazwa, parametry)``.
    Parametr liczbowy zapisany jako zakres ``start..stop..step`` daje jedną kaskadę na wartość.

    Raises:
        KeyError: Nieznany atak lub parametr ataku.
        ValueError: Wartości parametru nie da się rzutować na jego typ, wartość spoza zakresu
            albo błędny zakres (dwa zakresy w jednej kaskadzie, parametr nieliczbowy, limit).
    """
    cascades: list[attack_mgr.Cascade] = []
    seen: set[str] = set()
    for request in attacks:
        steps = parse_attack_spec(request) if isinstance(request, str) else request
        for variant in _expand_cascade_steps(steps):
            cascade = tuple((name, attack_mgr.resolve_params(name, params)) for name, params in variant)
            identity = storage_mgr.attacked_stem("", cascade)
            if cascade and identity not in seen:
                seen.add(identity)
                cascades.append(cascade)
    return cascades


def range_values(text: str, value_type: type[int] | type[float]) -> list[int] | list[float]:
    """Rozwija zakres ``start..stop..step`` do listy wartości.

    Wartości ``start + k·step`` nie przekraczają ``stop`` (``stop`` włącznie, gdy osiągalny).
    Dla ``int`` wszystkie trzy liczby muszą być całkowite; dla ``float`` wartości mają
    najwyżej tyle miejsc po przecinku, ile najdłuższy z trzech literałów.

    Raises:
        ValueError: Błędna składnia, ``step ≤ 0``, ``start > stop``, liczby niecałkowite
            dla ``int`` albo ponad ``MAX_RANGE_VALUES`` wartości.
    """
    start, stop, step = _range_literals(text)
    if value_type is int and any(number != number.to_integral_value() for number in (start, stop, step)):
        raise ValueError(f"Zakres {text!r} parametru całkowitego wymaga liczb całkowitych.")
    if step <= 0 or start > stop:
        raise ValueError(f"Zakres {text!r} wymaga step > 0 i start ≤ stop.")
    count = int((stop - start) // step) + 1
    if count > MAX_RANGE_VALUES:
        raise ValueError(f"Zakres {text!r} daje {count} wartości; limit to {MAX_RANGE_VALUES}.")
    return [value_type(start + index * step) for index in range(count)]


def is_range(value: Any) -> bool:
    """Czy wartość parametru jest tekstem zakresu ``start..stop..step``."""
    return isinstance(value, str) and RANGE_SEPARATOR in value


def resolve_images(source: PathLike | Sequence[PathLike]) -> list[Path]:
    """Lista obrazów wejściowych: plik, folder (bez podkatalogów) albo lista plików.

    Obrazy folderu podaje ``image_mgr.image_files`` (rozszerzenia ``IMAGE_EXTENSIONS``, kolejność
    nazw bez rozróżniania wielkości liter, bez podkatalogów – także o nazwie typu ``zbior.png/``).

    Raises:
        FileNotFoundError: Ścieżka nie istnieje.
        ValueError: Brak obrazów lub dwa obrazy o tej samej nazwie bez rozszerzenia (kolizja w ``0_cover/``).
    """
    sources = [source] if isinstance(source, (str, Path)) else list(source)
    images: list[Path] = []
    for item in sources:
        path = Path(item).resolve()
        if path.is_dir():
            images.extend(image_files(path))
        elif path.is_file():
            images.append(path)
        else:
            raise FileNotFoundError(f"Nie znaleziono obrazu ani folderu: {item}")
    if not images:
        raise ValueError(f"Brak obrazów ({', '.join(sorted(IMAGE_EXTENSIONS))}) w: {source}")
    require_distinct_stems(images, f"{COVER_STAGE}/")
    return images


def make_payload(
    mode: str,
    logo: PathLike | None = None,
    seed: int = DEFAULT_RANDOM_SEED,
    text: str | None = None,
    signature_bits: int = DEFAULT_SIGNATURE_BITS,
) -> PayloadSpec:
    """Specyfikacja ładunku: ``logo`` (domyślnie ``src/logo.png``), ``random`` z ziarnem albo ``signature`` z tekstem.

    W trybie ``signature`` skrót SHA3-256 tekstu (po obcięciu białych znaków na brzegach i NFC) obcięty
    do ``signature_bits`` bitów trafia do pola ``digest`` jako zapis szesnastkowy, a pole ``text`` – tekst
    po obcięciu białych znaków (``payload_mgr.clean_signature_text``).

    Raises:
        ValueError: Nieznany tryb, ujemne ziarno, brak tekstu podpisu albo niepoprawny tekst lub ``signature_bits``.
        FileNotFoundError: Plik logo nie istnieje.
    """
    if mode == PAYLOAD_RANDOM:
        if seed < 0:
            raise ValueError(f"Ziarno ładunku musi być nieujemne, otrzymano: {seed}.")
        return PayloadSpec(mode=PAYLOAD_RANDOM, seed=int(seed))
    if mode == PAYLOAD_LOGO:
        logo_path = Path(logo).resolve() if logo is not None else DEFAULT_LOGO
        if not logo_path.is_file():
            raise FileNotFoundError(f"Nie znaleziono pliku logo: {logo_path}")
        return PayloadSpec(mode=PAYLOAD_LOGO, logo=display_path(logo_path))
    if mode == PAYLOAD_SIGNATURE:
        if text is None:
            raise ValueError("Tryb ładunku signature wymaga treści podpisu (text).")
        digest = payload_mgr.signature_hex(payload_mgr.signature_bits(text, signature_bits))
        return PayloadSpec(
            mode=PAYLOAD_SIGNATURE,
            text=payload_mgr.clean_signature_text(text),
            hash=SIGNATURE_HASH_NAME,
            signature_bits=int(signature_bits),
            digest=digest,
        )
    raise ValueError(f"Tryb ładunku musi należeć do {', '.join(map(repr, PAYLOAD_MODES))}, otrzymano: {mode!r}.")


def embed(
    source: PathLike | Sequence[PathLike],
    plugins: Sequence[PluginRequest],
    profile: str = DEFAULT_PROFILE,
    payload_mode: str = PAYLOAD_LOGO,
    logo: PathLike | None = None,
    seed: int = DEFAULT_RANDOM_SEED,
    mode: str | None = None,
    workspace: Path = WORKSPACE_DIR,
    on_progress: ProgressCallback | None = None,
    text: str | None = None,
    signature_bits: int = DEFAULT_SIGNATURE_BITS,
) -> StageReport:
    """Etap ``embed``: nowa analiza, ``0_cover/``, ``1_embedded/`` i nowy ``manifest.json``.

    Przenosi bieżącą sesję do ``previous/``, sprowadza
    każdy obraz do nośnika RGB 512x512 i osadza ładunek każdą wtyczką z listy algorytmów jako
    niezależną gałąź tego samego nośnika (wtyczki ``"Grayscale"`` dostają kanał Y).

    Args:
        source: Obraz, folder obrazów lub lista obrazów.
        plugins: Lista algorytmów: klucz/ścieżka wtyczki albo ``(klucz, {param: wartość})``.
        profile: Profil ładunku ``"A"`` lub ``"B"``.
        payload_mode: ``"logo"``, ``"random"`` albo ``"signature"``.
        logo: Plik logo dla trybu ``logo`` (domyślnie ``src/logo.png``).
        seed: Ziarno trybu ``random``.
        mode: ``"single"`` lub ``"benchmark"``; domyślnie według liczby obrazów.
        workspace: Katalog ``workspace/``.
        on_progress: Funkcja ``(done, total)`` wywoływana po każdej kombinacji obraz × wtyczka.
        text: Treść podpisu trybu ``signature``.
        signature_bits: Długość podpisu ``L`` trybu ``signature`` (32, 64, 128 lub 256).

    Raises:
        ValueError: Błędne dane wejściowe (profil, tryb, wtyczka, parametry, obrazy, podpis
            niemieszczący się w pojemności wtyczki).
    """
    images = resolve_images(source)
    payload_profile = payload_mgr.get_profile(profile)
    entries = resolve_plugins(plugins, payload_profile, workspace)
    payload = make_payload(payload_mode, logo, seed, text, signature_bits)
    analysis_mode = _analysis_mode(mode, images)
    pool = _PluginPool()
    _require_signature_capacity(payload, entries, payload_profile, pool)

    storage_mgr.move_current_to_previous(workspace)
    storage_mgr.clear_current(workspace)
    storage_mgr.reset_stage(COVER_STAGE, workspace)
    storage_mgr.reset_stage(EMBEDDED_STAGE, workspace)
    manifest = storage_mgr.new_manifest(
        analysis_mode,
        [display_path(image) for image in images],
        payload_profile.name,
        payload.manifest_entry(),
        [entry.manifest_entry() for entry in entries],
        [],
    )
    manifest[TIMINGS_KEY] = {EMBED_TIMES_KEY: {}, EXTRACT_TIMES_KEY: {}}

    report = StageReport(STAGE_EMBED)
    progress = _Progress(len(images) * len(entries), on_progress)
    for image in images:
        try:
            cover = load_image(image)
            storage_mgr.write_stage_image(cover, COVER_STAGE, storage_mgr.cover_stem(image.name), workspace)
            payload_bits = payload.bits(image.name, payload_profile)
        except Exception as error:
            _record_error(report, error, {"stage": STAGE_EMBED, "image": image.name}, workspace)
            progress.step(len(entries))
            continue
        for entry in entries:
            combination = _Combination(image.name, entry, ())
            try:
                embedded, seconds = _embed_one(pool.get(entry), entry.info, cover, payload_bits)
                stem = combination.embedded_stem
                report.outputs.append(storage_mgr.write_stage_image(embedded, EMBEDDED_STAGE, stem, workspace))
                manifest[TIMINGS_KEY][EMBED_TIMES_KEY][stem] = seconds
            except Exception as error:
                _record_error(report, error, combination.context(STAGE_EMBED), workspace)
            progress.step()

    _mark_stage_done(manifest, STAGE_EMBED)
    storage_mgr.write_manifest(manifest, workspace)
    return report


def attack(
    attacks: Sequence[AttackRequest],
    workspace: Path = WORKSPACE_DIR,
    on_progress: ProgressCallback | None = None,
) -> StageReport:
    """Etap ``attack``: każdy obraz z ``1_embedded/`` bieżącej sesji × każda kaskada → ``2_attacked/``.

    Nadpisuje ``2_attacked/`` i usuwa ``3_extracted/`` oraz ``results.csv``. Lista kaskad
    z kompletem parametrów zastępuje sekcję ``attacks`` manifestu, a kaskady z krokiem DL dopisują
    do ``environment`` urządzenie ataków DL. Atak na pliku własnym wykonuje ``attack_file()``.

    Args:
        attacks: Kaskady w składni ``parse_attack_spec`` albo listy kroków ``(nazwa, parametry)``.
        workspace: Katalog ``workspace/``.
        on_progress: Funkcja ``(done, total)`` wywoływana po każdej kombinacji obraz × kaskada.

    Raises:
        ValueError: Lista ataków nie zawiera żadnego ataku.
        FileNotFoundError: Brak manifestu sesji.
    """
    cascades = _require_cascades(attacks)
    manifest = storage_mgr.read_manifest(storage_mgr.current_dir(workspace))
    inputs = storage_mgr.list_stage_images(EMBEDDED_STAGE, workspace)

    storage_mgr.reset_stage(ATTACKED_STAGE, workspace)
    report = StageReport(STAGE_ATTACK)
    if not inputs:
        report.errors.append(f"Katalog {EMBEDDED_STAGE}/ jest pusty; brak obrazów do ataku.")
    progress = _Progress(len(inputs) * len(cascades), on_progress)

    def write_attacked(image: np.ndarray, stem: str) -> Path:
        return storage_mgr.write_stage_image(image, ATTACKED_STAGE, stem, workspace)

    for path in inputs:
        try:
            image = load_image(path)
        except Exception as error:
            _record_error(report, error, {"stage": STAGE_ATTACK, "image": path.name}, workspace)
            progress.step(len(cascades))
            continue
        _attack_cascades(image, path, cascades, write_attacked, report, progress, workspace)

    manifest["attacks"] = [_cascade_manifest_entry(cascade) for cascade in cascades]
    storage_mgr.record_dl_attack_device(manifest, cascades)
    manifest.setdefault(TIMINGS_KEY, {})[EXTRACT_TIMES_KEY] = {}
    _mark_stage_done(manifest, STAGE_ATTACK)
    storage_mgr.write_manifest(manifest, workspace)
    return report


def attack_file(
    source: PathLike,
    attacks: Sequence[AttackRequest],
    output: PathLike,
    workspace: Path = WORKSPACE_DIR,
) -> StageReport:
    """Atak na pliku własnym jako funkcja: bez ``results.csv`` i bez zmiany ``workspace/current/``.

    Plik jest wczytywany regułą 512x512, a wynik każdej kaskady trafia do folderu
    ``output`` jako ``<plik>__<atak>-<ha>.png`` (folder tworzony, jeśli nie istnieje).

    Args:
        source: Obraz do zaatakowania.
        attacks: Kaskady w składni ``parse_attack_spec`` albo listy kroków ``(nazwa, parametry)``.
        output: Folder wyjściowy spoza ``workspace/current/``.
        workspace: Katalog ``workspace/`` (wyłącznie dziennik błędów).

    Raises:
        ValueError: Lista ataków jest pusta, plik nie jest obrazem albo folder wyjściowy leży w ``current/``.
        FileNotFoundError: Brak wskazanego pliku.
    """
    cascades = _require_cascades(attacks)
    output_dir = _require_output_outside_session(output, workspace)
    source_path = Path(source).resolve()
    image = load_image(source_path)

    def write_output(attacked: np.ndarray, stem: str) -> Path:
        return save_png(attacked, output_dir / f"{stem}{storage_mgr.IMAGE_SUFFIX}")

    report = StageReport(STAGE_ATTACK)
    _attack_cascades(image, source_path, cascades, write_output, report, _Progress(len(cascades), None), workspace)
    return report


def extract(
    workspace: Path = WORKSPACE_DIR,
    on_progress: ProgressCallback | None = None,
    on_evaluate_progress: ProgressCallback | None = None,
) -> StageReport:
    """Etap ``extract``: wszystkie pliki ``1_embedded/`` (jako ``none``) i ``2_attacked/`` → ``3_extracted/``.

    Wtyczkę, ``params`` i profil bierze z ``manifest.json``, obraz referencyjny wtyczek
    nieślepych z ``0_cover/``. Odzyskane bity zapisuje jako logo PNG, a na końcu wywołuje
    ``evaluate()``. Ekstrakcję ze wskazanego pliku spoza sesji wykonuje ``extract_file()``.

    Args:
        workspace: Katalog ``workspace/``.
        on_progress: Funkcja ``(done, total)`` wywoływana po każdej ekstrakcji.
        on_evaluate_progress: Opcjonalna funkcja ``(done, total)`` dla etapu ``evaluate()`` (obliczanie metryk).

    Raises:
        FileNotFoundError: Brak manifestu sesji.
    """
    session = storage_mgr.current_dir(workspace)
    manifest = storage_mgr.read_manifest(session)
    payload_profile = payload_mgr.get_profile(manifest["profile"])
    combinations = {combination.source_stem: combination for combination in _session_combinations(manifest, workspace)}
    inputs = storage_mgr.list_stage_images(EMBEDDED_STAGE, workspace) + storage_mgr.list_stage_images(
        ATTACKED_STAGE, workspace
    )

    storage_mgr.reset_stage(EXTRACTED_STAGE, workspace)
    report = StageReport(STAGE_EXTRACT)
    if not inputs:
        report.errors.append(f"Katalogi {EMBEDDED_STAGE}/ i {ATTACKED_STAGE}/ są puste; brak obrazów do ekstrakcji.")
    extract_times: dict[str, float] = {}
    references: dict[tuple[str, bool], np.ndarray] = {}
    progress = _Progress(len(inputs), on_progress)
    pool = _PluginPool()
    for path in inputs:
        combination = combinations.get(path.stem)
        if combination is None:
            error = LookupError(f"Plik {path.name} nie odpowiada żadnej kombinacji z manifest.json.")
            _record_error(report, error, {"stage": STAGE_EXTRACT, "image": path.name}, workspace)
            progress.step()
            continue
        try:
            info = combination.plugin.info
            reference = None if info.is_blind else _session_reference(combination, references, workspace)
            bits, seconds = _extract_one(pool.get(combination.plugin), info, load_image(path), payload_profile, reference)
            logo = payload_mgr.bits_to_logo(bits, payload_profile)
            stem = combination.extracted_stem
            report.outputs.append(storage_mgr.write_stage_image(logo, EXTRACTED_STAGE, stem, workspace))
            extract_times[stem] = seconds
        except Exception as error:
            _record_error(report, error, combination.context(STAGE_EXTRACT), workspace)
        progress.step()

    manifest.setdefault(TIMINGS_KEY, {})[EXTRACT_TIMES_KEY] = extract_times
    _mark_stage_done(manifest, STAGE_EXTRACT)
    storage_mgr.write_manifest(manifest, workspace)

    evaluation = evaluate(workspace, on_progress=on_evaluate_progress)
    report.errors.extend(evaluation.errors)
    report.results = evaluation.results
    report.signature_results = evaluation.signature_results
    return report


def evaluate(workspace: Path = WORKSPACE_DIR, on_progress: ProgressCallback | None = None) -> StageReport:
    """Etap ``evaluate``: wiersze ``results.csv`` dla każdego pliku ``3_extracted/`` z manifestu.

    Nadpisuje ``results.csv``. PSNR i SSIM porównują ``0_cover/`` z ``1_embedded/`` (RGB),
    ``attack_psnr`` i ``attack_ssim`` – ``1_embedded/`` z ``2_attacked/`` (dla kaskady obraz
    końcowy, dla ``none`` ``NaN``), BER i NCC – ładunek odniesienia z bitami odzyskanego logo
    na ``capacity_bits`` bitach (długość profilu ograniczona ``effective_capacity_bits()`` instancji wtyczki).
    ``passed`` wiersza z atakiem wymaga zaliczenia wiersza ``none`` tej samej gałęzi obraz × wtyczka
    × ``params``; gałąź bez wiersza ``none`` nie zalicza żadnego ataku. W sesji ``signature`` każdy
    wiersz wyników dostaje wiersz ``signature_results.csv`` (``marked = True``: głosowanie większościowe
    i weryfikacja podpisu), który zastępuje poprzednie wiersze ``marked = True``; wiersze planu FPR zostają.

    Args:
        workspace: Katalog ``workspace/``.
        on_progress: Opcjonalna funkcja ``(done, total)`` wywoływana na starcie ``(0, total)`` i po każdym wierszu.

    Raises:
        FileNotFoundError: Brak manifestu sesji.
    """
    session = storage_mgr.current_dir(workspace)
    manifest = storage_mgr.read_manifest(session)
    payload_profile = payload_mgr.get_profile(manifest["profile"])
    payload = PayloadSpec(**manifest["payload"])
    timings = manifest.get(TIMINGS_KEY, {})
    storage_mgr.results_path(session).unlink(missing_ok=True)
    if payload.is_signature:
        storage_mgr.write_signature_results([], marked=True, workspace=workspace)

    report = StageReport(STAGE_EVALUATE)
    rows_written = 0
    signature_rows: list[dict[str, Any]] = []
    quality: dict[str, tuple[float, float]] = {}
    reference_bits: dict[str, np.ndarray] = {}
    baseline_passed: dict[str, bool] = {}
    pool = _PluginPool()
    extracted_dir = storage_mgr.stage_dir(EXTRACTED_STAGE, workspace)
    pending = [
        (combination, extracted_dir / f"{combination.extracted_stem}{storage_mgr.IMAGE_SUFFIX}")
        for combination in _session_combinations(manifest, workspace)
        if (extracted_dir / f"{combination.extracted_stem}{storage_mgr.IMAGE_SUFFIX}").is_file()
    ]
    progress = _Progress(len(pending), on_progress)
    if on_progress is not None:
        on_progress(0, len(pending))
    for combination, extracted_path in pending:
        try:
            if combination.embedded_stem not in quality:
                quality[combination.embedded_stem] = _embedding_quality(combination, workspace)
            if combination.image_stem not in reference_bits:
                reference_bits[combination.image_stem] = payload.bits(combination.image_name, payload_profile)
            capacity = _capacity_bits(pool.get(combination.plugin), payload_profile)
            extracted_bits = _read_extracted_bits(extracted_path, payload_profile)
            row = _result_row(
                combination,
                payload_profile,
                payload,
                quality[combination.embedded_stem],
                _attack_quality(combination, workspace),
                capacity,
                reference_bits[combination.image_stem],
                extracted_bits,
                timings,
                baseline_passed.get(combination.embedded_stem, False) if combination.cascade else None,
            )
            if not combination.cascade:
                baseline_passed[combination.embedded_stem] = bool(row["passed"])
            signature_row = (
                _signature_row(row, payload, capacity, extracted_bits, row["ber"], marked=True)
                if payload.is_signature
                else None
            )
            storage_mgr.append_result_row(row, workspace)
            rows_written += 1
            if signature_row is not None:
                signature_rows.append(signature_row)
        except Exception as error:
            _record_error(report, error, combination.context(STAGE_EVALUATE), workspace)
        progress.step()

    _mark_stage_done(manifest, STAGE_EVALUATE)
    storage_mgr.write_manifest(manifest, workspace)
    if rows_written:
        report.outputs.append(storage_mgr.results_path(session))
        report.results = storage_mgr.read_results(session)
    else:
        report.results = _empty_results()
    if payload.is_signature:
        written = storage_mgr.write_signature_results(signature_rows, marked=True, workspace=workspace)
        if written is not None and signature_rows:
            report.outputs.append(written)
        report.signature_results = storage_mgr.read_signature_results(session)
    return report


def run(
    image: PathLike,
    plugins: Sequence[PluginRequest],
    attacks: Sequence[AttackRequest] = (),
    profile: str = DEFAULT_PROFILE,
    payload_mode: str = PAYLOAD_LOGO,
    logo: PathLike | None = None,
    seed: int = DEFAULT_RANDOM_SEED,
    workspace: Path = WORKSPACE_DIR,
    text: str | None = None,
    signature_bits: int = DEFAULT_SIGNATURE_BITS,
) -> PipelineReport:
    """Analiza pojedyncza: ``embed`` → ``attack`` (gdy podano ataki) → ``extract`` (z ``evaluate``).

    Lista ataków jest walidowana przed ``embed``, więc błędny atak nie rozpoczyna nowej analizy.
    ``text`` i ``signature_bits`` dotyczą trybu ładunku ``signature``.
    """
    cascades = resolve_cascades(attacks)
    stages = [
        embed(
            image,
            plugins,
            profile,
            payload_mode,
            logo,
            seed,
            mode=MODE_SINGLE,
            workspace=workspace,
            text=text,
            signature_bits=signature_bits,
        )
    ]
    if cascades:
        stages.append(attack(attacks, workspace=workspace))
    stages.append(extract(workspace=workspace))
    return PipelineReport(stages)


def benchmark(
    folder: PathLike,
    plugins: Sequence[PluginRequest],
    attacks: Sequence[AttackRequest] = (),
    profile: str = DEFAULT_PROFILE,
    payload_mode: str = PAYLOAD_RANDOM,
    logo: PathLike | None = None,
    seed: int = DEFAULT_RANDOM_SEED,
    workspace: Path = WORKSPACE_DIR,
    on_progress: ProgressCallback | None = None,
    fpr: bool = False,
    on_evaluate_progress: ProgressCallback | None = None,
    text: str | None = None,
    signature_bits: int = DEFAULT_SIGNATURE_BITS,
) -> PipelineReport:
    """Analiza statystyczna: folder obrazów × lista algorytmów × lista ataków.

    Składa się z wywołań ``embed``, ``attack`` (gdy podano ataki) i ``extract`` (z ``evaluate``),
    a z ``fpr=True`` także planu analizy FPR na nieznakowanych nośnikach ``0_cover/`` tej samej
    sesji (``fpr_results.csv`` obok ``results.csv`` – zestawienie ``TPR@FPR``, CLI ``benchmark --fpr``).
    Błąd kombinacji jest zapisywany w ``app_errors.jsonl``, a potok przechodzi do następnej.

    Args:
        on_progress: Funkcja ``(done, total)`` dla paska postępu; ``total`` obejmuje
            osadzenia, ataki i ekstrakcje wszystkich kombinacji (gałęzie po rozwinięciu zakresów)
            oraz ekstrakcje planu FPR.
        fpr: Czy po ocenie wykonać plan analizy FPR.
        on_evaluate_progress: Opcjonalna funkcja ``(done, total)`` dla etapu ``evaluate()`` (obliczanie metryk).
        text: Treść podpisu trybu ``signature``.
        signature_bits: Długość podpisu ``L`` trybu ``signature``.
    """
    cascade_count = len(resolve_cascades(attacks))
    branch_count = len(resolve_plugins(plugins, payload_mgr.get_profile(profile), workspace))
    embed_units = len(resolve_images(folder)) * branch_count
    attack_units = embed_units * cascade_count
    extract_units = embed_units * (cascade_count + 1)
    fpr_units = embed_units if fpr else 0
    total = embed_units + attack_units + extract_units + fpr_units

    stages = [
        embed(
            folder,
            plugins,
            profile,
            payload_mode,
            logo,
            seed,
            mode=MODE_BENCHMARK,
            workspace=workspace,
            on_progress=_progress_span(on_progress, 0, embed_units, total),
            text=text,
            signature_bits=signature_bits,
        )
    ]
    if cascade_count:
        stages.append(
            attack(attacks, workspace=workspace, on_progress=_progress_span(on_progress, embed_units, attack_units, total))
        )
    stages.append(
        extract(
            workspace=workspace,
            on_progress=_progress_span(on_progress, embed_units + attack_units, extract_units, total),
            on_evaluate_progress=on_evaluate_progress,
        )
    )
    if fpr:
        fpr_start = embed_units + attack_units + extract_units
        stages.append(_fpr_stage(workspace, _progress_span(on_progress, fpr_start, fpr_units, total)))
    return PipelineReport(stages)


def evaluate_fpr(
    source: PathLike | Sequence[PathLike],
    plugins: Sequence[PluginRequest],
    profile: str = DEFAULT_PROFILE,
    payload_mode: str = PAYLOAD_RANDOM,
    logo: PathLike | None = None,
    seed: int = DEFAULT_RANDOM_SEED,
    workspace: Path = WORKSPACE_DIR,
    on_progress: ProgressCallback | None = None,
    text: str | None = None,
    signature_bits: int = DEFAULT_SIGNATURE_BITS,
) -> StageReport:
    """Plan analizy FPR: nowa analiza na nieznakowanych obrazach.

    Przenosi bieżącą sesję do ``previous/``, zapisuje nośniki
    512x512 w ``0_cover/`` i manifest w trybie ``fpr`` (bez osadzania i ataków), a następnie odczytuje
    ładunek każdą wtyczką z listy algorytmów z każdego czystego nośnika i zapisuje ``fpr_results.csv``
    (``results.csv`` nie powstaje). Wtyczka nieślepa dostaje jako obraz referencyjny sąsiedni nośnik
    (``_fpr_stage``). Plan FPR na nośnikach benchmarku wykonuje ``benchmark(fpr=True)``.

    Args:
        source: Folder obrazów nieznakowanych, obraz lub lista obrazów.
        plugins: Lista algorytmów: klucz/ścieżka wtyczki albo ``(klucz, {param: wartość})``.
        profile: Profil ładunku ``"A"`` lub ``"B"``.
        payload_mode: ``"logo"``, ``"random"`` albo ``"signature"`` – ładunek, którego fałszywe wykrycie
            jest oceniane (w trybie ``signature`` także fałszywa weryfikacja podpisu w ``signature_results.csv``).
        logo: Plik logo dla trybu ``logo`` (domyślnie ``src/logo.png``).
        seed: Ziarno trybu ``random``.
        workspace: Katalog ``workspace/``.
        on_progress: Funkcja ``(done, total)`` wywoływana po każdej ekstrakcji obraz × wtyczka.
        text: Treść podpisu trybu ``signature``.
        signature_bits: Długość podpisu ``L`` trybu ``signature``.

    Raises:
        ValueError: Błędne dane wejściowe (profil, tryb, wtyczka, parametry, obrazy, podpis
            niemieszczący się w pojemności wtyczki).
    """
    images = resolve_images(source)
    payload_profile = payload_mgr.get_profile(profile)
    entries = resolve_plugins(plugins, payload_profile, workspace)
    payload = make_payload(payload_mode, logo, seed, text, signature_bits)
    _require_signature_capacity(payload, entries, payload_profile, _PluginPool())

    storage_mgr.move_current_to_previous(workspace)
    storage_mgr.clear_current(workspace)
    storage_mgr.reset_stage(COVER_STAGE, workspace)
    manifest = storage_mgr.new_manifest(
        MODE_FPR,
        [display_path(image) for image in images],
        payload_profile.name,
        payload.manifest_entry(),
        [entry.manifest_entry() for entry in entries],
        [],
    )
    cover_report = StageReport(STAGE_FPR)
    for image in images:
        try:
            storage_mgr.write_stage_image(load_image(image), COVER_STAGE, storage_mgr.cover_stem(image.name), workspace)
        except Exception as error:
            _record_error(cover_report, error, {"stage": STAGE_FPR, "image": image.name}, workspace)
    storage_mgr.write_manifest(manifest, workspace)

    report = _fpr_stage(workspace, on_progress)
    report.errors[:0] = cover_report.errors
    return report


def extract_file(
    source: PathLike,
    plugin: PluginRequest,
    profile: str,
    logo: PathLike | None = None,
    cover: PathLike | None = None,
    output: PathLike | None = None,
    workspace: Path = WORKSPACE_DIR,
    text: str | None = None,
    signature_bits: int = DEFAULT_SIGNATURE_BITS,
) -> FileExtraction:
    """Odczyt znaku z pliku własnego jako funkcja: bez ``results.csv`` i bez zmiany ``workspace/current/``.

    Użytkownik podaje jawnie wtyczkę (z ``params``) i profil, a dla wtyczki nieślepej także
    oryginalny obraz nośny ``cover``. Logo wzorcowe ``logo`` jest opcjonalne i służy wyłącznie
    do BER i NCC (bez niego oba pola są puste). Z tekstem ``text`` odczyt jest weryfikacją podpisu:
    głosowanie większościowe kopii i ``HD ≤ τ_L`` (``FileExtraction.signature``), a BER i NCC dotyczą
    nośnika podpisu. Odzyskany znak trafia do folderu ``output`` jako ``<plik>__<wtyczka>-<hp>.png``;
    bez ``output`` wynik pozostaje wyłącznie w zwróconym obiekcie.

    Raises:
        ValueError: Wtyczka nieślepa bez ``cover``, wtyczka nie obsługuje profilu, plik nie jest
            obrazem, folder wyjściowy leży w ``current/``, podano jednocześnie ``logo`` i ``text``
            albo podpis nie mieści się w pojemności wtyczki.
        FileNotFoundError: Brak pliku obrazu, logo lub nośnika.
    """
    if logo is not None and text is not None:
        raise ValueError("Logo wzorcowe i tekst podpisu wykluczają się: podaj jedno z nich.")
    payload_profile = payload_mgr.get_profile(profile)
    entry = resolve_plugins([plugin], payload_profile, workspace)[0]
    if not entry.info.is_blind and cover is None:
        raise ValueError(f"Wtyczka nieślepa {entry.info.key!r} wymaga oryginalnego obrazu nośnego (cover).")
    output_dir = None if output is None else _require_output_outside_session(output, workspace)
    signature_payload = None if text is None else make_payload(PAYLOAD_SIGNATURE, text=text, signature_bits=signature_bits)
    if signature_payload is not None:
        expected = signature_payload.bits("", payload_profile)
    else:
        expected = None if logo is None else payload_mgr.logo_to_bits(payload_mgr.load_logo(logo), payload_profile)
    reference = None if entry.info.is_blind else _to_plugin_space(load_image(cover), entry.info)[0]
    source_path = Path(source).resolve()
    plugin_instance = entry.create()
    capacity = _capacity_bits(plugin_instance, payload_profile)
    if signature_payload is not None:
        _require_signature_length(signature_payload, entry, capacity)
    bits, seconds = _extract_one(plugin_instance, entry.info, load_image(source_path), payload_profile, reference)
    recovered_logo = payload_mgr.bits_to_logo(bits, payload_profile)
    written = None
    if output_dir is not None:
        stem = storage_mgr.embedded_stem(source_path.name, entry.info.key, entry.params)
        written = save_png(recovered_logo, output_dir / f"{stem}{storage_mgr.IMAGE_SUFFIX}")
    return FileExtraction(
        plugin=entry.info.key,
        params=dict(entry.params),
        profile=payload_profile.name,
        bits=bits,
        logo=recovered_logo,
        capacity_bits=capacity,
        ber=None if expected is None else metrics.ber(expected[:capacity], bits[:capacity]),
        ncc=None if expected is None else metrics.ncc(expected[:capacity], bits[:capacity]),
        extract_time_s=seconds,
        output=written,
        signature=None if signature_payload is None else _signature_check(signature_payload, bits, capacity),
    )


def _require_cascades(attacks: Sequence[AttackRequest]) -> list[attack_mgr.Cascade]:
    cascades = resolve_cascades(attacks)
    if not cascades:
        raise ValueError("Lista ataków jest pusta; wariant none jest oceniany zawsze bez etapu attack.")
    return cascades


def _attack_cascades(
    image: np.ndarray,
    source: Path,
    cascades: Sequence[attack_mgr.Cascade],
    write: Callable[[np.ndarray, str], Path],
    report: StageReport,
    progress: _Progress,
    workspace: Path,
) -> None:
    """Każda kaskada na obrazie ``image``; wynik zapisuje ``write(obraz, <plik>__<atak>-<ha>)``."""
    for cascade in cascades:
        try:
            attacked = attack_mgr.apply_cascade(image, cascade)
            report.outputs.append(write(attacked, storage_mgr.attacked_stem(source.stem, cascade)))
        except Exception as error:
            context = {
                "stage": STAGE_ATTACK,
                "image": source.name,
                "attack": storage_mgr.cascade_label(cascade),
                "attack_params": storage_mgr.cascade_params_json(cascade),
            }
            _record_error(report, error, context, workspace)
        progress.step()


def _require_output_outside_session(output: PathLike, workspace: Path) -> Path:
    output_dir = Path(output).resolve()
    session = storage_mgr.current_dir(workspace).resolve()
    if output_dir.is_relative_to(session):
        raise ValueError(f"Folder wyjściowy {output_dir} leży w bieżącej sesji; funkcja na pliku własnym nie zmienia current/.")
    return output_dir


def _embed_one(
    plugin: BasePlugin, info: PluginInfo, cover_rgb: np.ndarray, payload_bits: np.ndarray
) -> tuple[np.ndarray, float]:
    plugin_input, chroma = _to_plugin_space(cover_rgb, info)
    start = time.perf_counter()
    marked = plugin.embed(plugin_input, payload_bits)
    seconds = time.perf_counter() - start
    _require_plugin_image(marked, plugin_input.shape, info)
    return (marked if chroma is None else replace_luminance(cover_rgb, marked)), seconds


def _extract_one(
    plugin: BasePlugin,
    info: PluginInfo,
    image_rgb: np.ndarray,
    profile: PayloadProfile,
    reference: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    plugin_input, _ = _to_plugin_space(image_rgb, info)
    start = time.perf_counter()
    bits = plugin.extract(plugin_input, expected_length=profile.n_bits, reference_image=reference)
    seconds = time.perf_counter() - start
    return np.asarray(bits), seconds


def _to_plugin_space(image_rgb: np.ndarray, info: PluginInfo) -> tuple[np.ndarray, np.ndarray | None]:
    if info.uses_luminance:
        return split_luminance(image_rgb)
    return image_rgb, None


def _require_plugin_image(marked: Any, expected_shape: tuple[int, ...], info: PluginInfo) -> None:
    if not isinstance(marked, np.ndarray) or marked.dtype != np.uint8 or marked.shape != expected_shape:
        description = f"{type(marked).__name__} {getattr(marked, 'dtype', '')} {getattr(marked, 'shape', '')}"
        raise TypeError(f"Wtyczka {info.key!r}: embed() musi zwrócić uint8 {expected_shape}, otrzymano: {description}.")


def _session_reference(
    combination: _Combination, cache: dict[tuple[str, bool], np.ndarray], workspace: Path
) -> np.ndarray:
    key = (combination.image_stem, combination.plugin.info.uses_luminance)
    if key not in cache:
        cover = _load_cover(combination, workspace)
        cache[key] = _to_plugin_space(cover, combination.plugin.info)[0]
    return cache[key]


def _load_cover(combination: _Combination, workspace: Path) -> np.ndarray:
    return load_image(storage_mgr.stage_dir(COVER_STAGE, workspace) / f"{combination.image_stem}{storage_mgr.IMAGE_SUFFIX}")


def _embedding_quality(combination: _Combination, workspace: Path) -> tuple[float, float]:
    cover = _load_cover(combination, workspace)
    embedded_path = storage_mgr.stage_dir(EMBEDDED_STAGE, workspace) / f"{combination.embedded_stem}{storage_mgr.IMAGE_SUFFIX}"
    embedded = load_image(embedded_path)
    return metrics.psnr(cover, embedded), metrics.ssim(cover, embedded)


def _attack_quality(combination: _Combination, workspace: Path) -> tuple[float, float]:
    if not combination.cascade:
        return float("nan"), float("nan")
    embedded = _stage_image(EMBEDDED_STAGE, combination.embedded_stem, workspace)
    attacked = _stage_image(ATTACKED_STAGE, combination.source_stem, workspace)
    return metrics.psnr(embedded, attacked), metrics.ssim(embedded, attacked)


def _stage_image(stage: str, stem: str, workspace: Path) -> np.ndarray:
    return load_image(storage_mgr.stage_dir(stage, workspace) / f"{stem}{storage_mgr.IMAGE_SUFFIX}")


def _read_extracted_bits(path: Path, profile: PayloadProfile) -> np.ndarray:
    logo = payload_mgr.load_logo(path)
    if logo.shape != (profile.side, profile.side):
        raise ValueError(f"Odzyskane logo {path.name} ma kształt {logo.shape}, oczekiwano {(profile.side, profile.side)}.")
    return (logo >= LOGO_BIT_THRESHOLD).astype(np.uint8).ravel()


def _result_row(
    combination: _Combination,
    profile: PayloadProfile,
    payload: PayloadSpec,
    quality: tuple[float, float],
    attack_quality: tuple[float, float],
    capacity: int,
    reference_bits: np.ndarray,
    extracted_bits: np.ndarray,
    timings: Mapping[str, Mapping[str, float]],
    baseline_passed: bool | None,
) -> dict[str, Any]:
    psnr_db, ssim_value = quality
    attack_psnr_db, attack_ssim_value = attack_quality
    ber_value = metrics.ber(reference_bits[:capacity], extracted_bits[:capacity])
    ncc_value = metrics.ncc(reference_bits[:capacity], extracted_bits[:capacity])
    thresholds = metrics.evaluate_thresholds(
        psnr_db, ssim_value, ber_value, ncc_value, combination.attack_label, baseline_passed
    )
    return {
        "image": combination.image_name,
        "plugin": combination.plugin.info.key,
        "params": combination.plugin.params_json,
        "profile": profile.name,
        "payload": payload.label,
        "attack": combination.attack_label,
        "attack_params": storage_mgr.cascade_params_json(combination.cascade),
        "capacity_bits": capacity,
        "bpp": capacity / (COVER_SIZE * COVER_SIZE),
        "psnr": psnr_db,
        "ssim": ssim_value,
        "attack_psnr": attack_psnr_db,
        "attack_ssim": attack_ssim_value,
        "ber": ber_value,
        "ncc": ncc_value,
        "embed_time_s": timings.get(EMBED_TIMES_KEY, {}).get(combination.embedded_stem, float("nan")),
        "extract_time_s": timings.get(EXTRACT_TIMES_KEY, {}).get(combination.extracted_stem, float("nan")),
        "passed": thresholds.passed,
    }


def _fpr_stage(workspace: Path, on_progress: ProgressCallback | None) -> StageReport:
    """Ekstrakcja ładunku manifestu z każdego nieznakowanego nośnika ``0_cover/`` każdą wtyczką → ``fpr_results.csv``.

    Nośniki bez pliku w ``0_cover/`` (błąd zapisu zgłoszony wcześniej) są pomijane. Wtyczka nieślepa
    dostaje jako obraz referencyjny sąsiedni nośnik (``_fpr_reference_name``): własny czysty nośnik
    dałby zerową różnicę, czyli sztuczny wektor stały zamiast odczytu z obrazu bez znaku. Oczekiwany
    ładunek to ładunek obrazu, którego oryginał służy detektorowi (dla wtyczki nieślepej – nośnika
    referencyjnego), więc fałszywy alarm oznacza „wykrycie” znaku właściciela w cudzym obrazie.
    W sesji ``signature`` każdy odczyt daje też wiersz ``signature_results.csv`` z ``marked = False``
    i ``attack = none`` (fałszywa weryfikacja podpisu), który zastępuje poprzednie wiersze nieznakowane.
    """
    manifest = storage_mgr.read_manifest(storage_mgr.current_dir(workspace))
    payload_profile = payload_mgr.get_profile(manifest["profile"])
    payload = PayloadSpec(**manifest["payload"])
    entries = [_manifest_plugin_entry(plugin, workspace) for plugin in manifest["plugins"]]
    cover_dir = storage_mgr.stage_dir(COVER_STAGE, workspace)
    image_names = sorted(
        name
        for name in (Path(image).name for image in manifest["images"])
        if (cover_dir / f"{storage_mgr.cover_stem(name)}{storage_mgr.IMAGE_SUFFIX}").is_file()
    )
    storage_mgr.fpr_results_path(storage_mgr.current_dir(workspace)).unlink(missing_ok=True)

    report = StageReport(STAGE_FPR)
    rows: list[dict[str, Any]] = []
    signature_rows: list[dict[str, Any]] = []
    payload_bits: dict[str, np.ndarray] = {}
    pool = _PluginPool()
    progress = _Progress(len(image_names) * len(entries), on_progress)
    for index, image_name in enumerate(image_names):
        try:
            cover = _stage_image(COVER_STAGE, storage_mgr.cover_stem(image_name), workspace)
        except Exception as error:
            _record_error(report, error, {"stage": STAGE_FPR, "image": image_name}, workspace)
            progress.step(len(entries))
            continue
        for entry in entries:
            context = {"stage": STAGE_FPR, "image": image_name, "plugin": entry.info.key, "params": entry.params_json}
            try:
                reference_name = None if entry.info.is_blind else _fpr_reference_name(image_names, index, entry.info)
                reference = None
                if reference_name is not None:
                    reference_rgb = _stage_image(COVER_STAGE, storage_mgr.cover_stem(reference_name), workspace)
                    reference = _to_plugin_space(reference_rgb, entry.info)[0]
                owner = reference_name or image_name
                if owner not in payload_bits:
                    payload_bits[owner] = payload.bits(owner, payload_profile)
                plugin = pool.get(entry)
                bits, seconds = _extract_one(plugin, entry.info, cover, payload_profile, reference)
                capacity = _capacity_bits(plugin, payload_profile)
                fpr_row = _fpr_row(
                    image_name, reference_name, entry, payload_profile, payload, capacity, payload_bits[owner], bits, seconds
                )
                if payload.is_signature:
                    unmarked = {**fpr_row, "attack": metrics.NO_ATTACK, "attack_params": storage_mgr.cascade_params_json(())}
                    signature_rows.append(_signature_row(unmarked, payload, capacity, bits, fpr_row["ber"], marked=False))
                rows.append(fpr_row)
            except Exception as error:
                _record_error(report, error, context, workspace)
            progress.step()

    if rows:
        report.outputs.append(storage_mgr.write_fpr_results(rows, workspace))
        report.fpr_results = storage_mgr.read_fpr_results(storage_mgr.current_dir(workspace))
    else:
        report.fpr_results = pd.DataFrame(columns=list(storage_mgr.FPR_RESULT_COLUMNS))
        if not image_names:
            report.errors.append(f"Katalog {COVER_STAGE}/ jest pusty; brak obrazów nieznakowanych do planu FPR.")
    if payload.is_signature:
        written = storage_mgr.write_signature_results(signature_rows, marked=False, workspace=workspace)
        if written is not None and signature_rows:
            report.outputs.append(written)
        report.signature_results = storage_mgr.read_signature_results(storage_mgr.current_dir(workspace))
    _mark_stage_done(manifest, STAGE_FPR)
    storage_mgr.write_manifest(manifest, workspace)
    return report


def _fpr_reference_name(image_names: Sequence[str], index: int, info: PluginInfo) -> str:
    """Sąsiedni nośnik (następny w kolejności nazw, cyklicznie) jako obraz referencyjny wtyczki nieślepej.

    Raises:
        ValueError: Mniej niż dwa nośniki – brak innego nieznakowanego obrazu referencyjnego.
    """
    if len(image_names) < 2:
        raise ValueError(
            f"Wtyczka nieślepa {info.key!r} w planie FPR wymaga co najmniej 2 obrazów nieznakowanych "
            "(obrazem referencyjnym jest sąsiedni nośnik, a nie własny)."
        )
    return image_names[(index + 1) % len(image_names)]


def _fpr_row(
    image_name: str,
    reference_name: str | None,
    entry: PluginEntry,
    profile: PayloadProfile,
    payload: PayloadSpec,
    capacity: int,
    expected_bits: np.ndarray,
    extracted_bits: np.ndarray,
    seconds: float,
) -> dict[str, Any]:
    ber_value = metrics.ber(expected_bits[:capacity], extracted_bits[:capacity])
    return {
        "image": image_name,
        "plugin": entry.info.key,
        "params": entry.params_json,
        "profile": profile.name,
        "payload": payload.label,
        "reference_image": reference_name or "",
        "capacity_bits": capacity,
        "ber": ber_value,
        "ncc": metrics.ncc(expected_bits[:capacity], extracted_bits[:capacity]),
        "false_positive": metrics.is_false_positive(ber_value),
        "extract_time_s": seconds,
    }


def _require_signature_capacity(
    payload: PayloadSpec, entries: Sequence[PluginEntry], profile: PayloadProfile, pool: _PluginPool
) -> None:
    """Przed nową analizą: ``L`` dzieli długość profilu, a pojemność każdej wtyczki mieści pełną kopię podpisu.

    Raises:
        ValueError: Długość profilu niepodzielna przez ``L`` albo wtyczka z ``capacity_bits // L < 1``.
    """
    if not payload.is_signature:
        return
    length = int(payload.signature_bits or 0)
    if length < 1 or profile.n_bits % length != 0:
        raise ValueError(f"Długość profilu {profile.name} ({profile.n_bits} bitów) nie jest wielokrotnością L={length}.")
    for entry in entries:
        _require_signature_length(payload, entry, _capacity_bits(pool.get(entry), profile))


def _require_signature_length(payload: PayloadSpec, entry: PluginEntry, capacity: int) -> None:
    length = int(payload.signature_bits or 0)
    if capacity // length < 1:
        raise ValueError(
            f"Wtyczka {entry.info.key!r}: pojemność {capacity} bitów nie mieści pełnej kopii podpisu L={length}."
        )


def _decode_and_verify(
    payload: PayloadSpec, extracted_bits: np.ndarray, capacity: int
) -> tuple[payload_mgr.DecodedSignature, int, metrics.SignatureVerification]:
    """Głosowanie pełnych kopii w ``capacity`` bitach i weryfikacja ``HD ≤ τ_L`` względem podpisu wzorcowego."""
    length = int(payload.signature_bits or 0)
    decoded = payload_mgr.decode_signature(extracted_bits, length, capacity)
    tau_bits = metrics.signature_threshold(length)
    return decoded, tau_bits, metrics.verify_signature(payload.signature_reference(), decoded.bits, tau_bits)


def _signature_row(
    base: Mapping[str, Any],
    payload: PayloadSpec,
    capacity: int,
    extracted_bits: np.ndarray,
    raw_ber: float,
    marked: bool,
) -> dict[str, Any]:
    """Wiersz ``signature_results.csv`` z kolumnami identyfikującymi z ``base`` (wiersz wyników lub planu FPR)."""
    decoded, tau_bits, verification = _decode_and_verify(payload, extracted_bits, capacity)
    return {
        **{key: base[key] for key in SIGNATURE_ROW_KEYS},
        "marked": marked,
        "capacity_bits": capacity,
        "signature_bits": int(payload.signature_bits or 0),
        "copies": decoded.copies,
        "ties": decoded.ties,
        "raw_ber": raw_ber,
        "signature_ber": verification.signature_ber,
        "hamming": verification.hamming,
        "tau_bits": tau_bits,
        "verified": verification.verified,
        "exact": verification.exact,
    }


def _signature_check(payload: PayloadSpec, extracted_bits: np.ndarray, capacity: int) -> SignatureCheck:
    decoded, tau_bits, verification = _decode_and_verify(payload, extracted_bits, capacity)
    return SignatureCheck(
        signature_bits=int(payload.signature_bits or 0),
        expected_digest=payload.digest or "",
        decoded_digest=payload_mgr.signature_hex(decoded.bits),
        copies=decoded.copies,
        ties=decoded.ties,
        hamming=verification.hamming,
        signature_ber=verification.signature_ber,
        tau_bits=tau_bits,
        verified=verification.verified,
        exact=verification.exact,
    )


def _capacity_bits(plugin: BasePlugin, profile: PayloadProfile) -> int:
    """Bity oceniane w BER i NCC: długość profilu ograniczona pojemnością instancji przy jej ``params``."""
    return min(profile.n_bits, int(plugin.effective_capacity_bits()))


def _session_combinations(manifest: Mapping[str, Any], workspace: Path) -> list[_Combination]:
    """Kombinacje obraz × wtyczka × kaskada; wariant ``none`` gałęzi poprzedza jej warianty z atakiem.

    Kolejność jest warunkiem spójności bazowej ``passed`` w ``evaluate()``.
    """
    entries = [_manifest_plugin_entry(plugin, workspace) for plugin in manifest["plugins"]]
    cascades: list[attack_mgr.Cascade] = [(), *resolve_cascades(manifest_cascades(manifest))]
    return [
        _Combination(Path(image).name, entry, cascade)
        for image in manifest["images"]
        for entry in entries
        for cascade in cascades
    ]


def _manifest_plugin_entry(plugin: Mapping[str, Any], workspace: Path) -> PluginEntry:
    info = get_plugin(plugin["path"], workspace)
    return PluginEntry(info, resolve_plugin_params(info, plugin["params"]))


def _cascade_manifest_entry(cascade: attack_mgr.Cascade) -> list[dict[str, Any]]:
    return [{"name": name, "params": dict(params)} for name, params in cascade]


def _mark_stage_done(manifest: dict[str, Any], stage: str) -> None:
    """Dopisuje etap do ``stages_done``; etap łańcucha usuwa etapy łańcucha następne, plan FPR pozostaje."""
    done = [item for item in manifest.get("stages_done", []) if item != stage]
    if stage in STAGE_ORDER:
        position = STAGE_ORDER.index(stage)
        done = [item for item in done if item not in STAGE_ORDER or STAGE_ORDER.index(item) < position]
    manifest["stages_done"] = [*done, stage]


def _analysis_mode(mode: str | None, images: Sequence[Path]) -> str:
    if mode is None:
        return MODE_SINGLE if len(images) == 1 else MODE_BENCHMARK
    if mode == MODE_SINGLE and len(images) != 1:
        raise ValueError(f"Analiza pojedyncza wymaga jednego obrazu, otrzymano: {len(images)}.")
    return mode


def _progress_span(callback: ProgressCallback | None, start: int, span: int, total: int) -> ProgressCallback | None:
    """Przelicza postęp etapu ``(done, stage_total)`` na wspólną skalę ``(start + część span, total)``.

    Etap może mieć mniej jednostek niż przewidziano (np. pominięte nieudane osadzenia),
    dlatego postęp jest skalowany proporcjonalnie, a nie dodawany wprost.
    """
    if callback is None:
        return None

    def report(done: int, stage_total: int) -> None:
        share = span if stage_total == 0 else round(span * done / stage_total)
        callback(start + share, total)

    return report


def _record_error(report: StageReport, error: Exception, context: Mapping[str, Any], workspace: Path) -> None:
    storage_mgr.log_error(error, context, workspace)
    where = ", ".join(f"{key}={value}" for key, value in context.items() if key != "stage")
    report.errors.append(f"[{context.get('stage', report.stage)}] {where}: {type(error).__name__}: {error}")


def _plugin_files(workspace: Path) -> list[Path]:
    return [*_builtin_plugin_files(), *_user_plugin_files(workspace)]


def _builtin_plugin_files() -> list[Path]:
    return sorted(PLUGINS_DIR.glob(f"*/*{PLUGIN_FILE_SUFFIX}"))


def _user_plugin_files(workspace: Path) -> list[Path]:
    return sorted(storage_mgr.plugins_dir(workspace).glob(f"*{PLUGIN_FILE_SUFFIX}"))


def _plugin_key(path: Path) -> str:
    return path.name.removesuffix(PLUGIN_FILE_SUFFIX)


def _log_duplicate_key(kept: Path, skipped: Path, workspace: Path) -> None:
    duplicate = ValueError(
        f"Klucz {_plugin_key(kept)!r} powtarza się: {display_path(kept)} i {display_path(skipped)}; "
        "pominięto drugi plik."
    )
    storage_mgr.log_error(duplicate, {"stage": "discover", "plugin": display_path(skipped)}, workspace)


def _plugin_path_from_identifier(identifier: str, workspace: Path) -> Path:
    path = Path(identifier)
    resolved = (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
    in_builtin = is_builtin_plugin(resolved)
    in_user =resolved.parent == storage_mgr.plugins_dir(workspace).resolve()
    if not (in_builtin or in_user) or not resolved.name.endswith(PLUGIN_FILE_SUFFIX):
        raise ValueError(
            f"Wtyczka musi leżeć w plugins/<podkatalog>/ albo {display_path(storage_mgr.plugins_dir(workspace))}/ "
            f"i pasować do *{PLUGIN_FILE_SUFFIX}: {identifier}"
        )
    if not resolved.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku wtyczki: {identifier}")
    return resolved


def _load_plugin_file(path: Path) -> PluginInfo:
    user = not is_builtin_plugin(path)
    module = _import_user_plugin_module(path) if user else _import_plugin_module(path)
    config = getattr(module, PLUGIN_CONFIG_NAME, None)
    plugin_class = getattr(module, PLUGIN_CLASS_NAME, None)
    if not isinstance(config, dict):
        raise TypeError(f"{display_path(path)}: brak słownika {PLUGIN_CONFIG_NAME}.")
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise KeyError(f"{display_path(path)}: {PLUGIN_CONFIG_NAME} nie zawiera kluczy {missing}.")
    if not (isinstance(plugin_class, type) and issubclass(plugin_class, BasePlugin)):
        raise TypeError(f"{display_path(path)}: brak klasy {PLUGIN_CLASS_NAME} dziedziczącej po BasePlugin.")
    return PluginInfo(
        key=_plugin_key(path), path=display_path(path), config=config, plugin_class=plugin_class, user=user
    )


def _import_plugin_module(path: Path) -> ModuleType:
    dotted_name = ".".join(path.resolve().relative_to(PROJECT_ROOT).with_suffix("").parts)
    return importlib.import_module(dotted_name)


_USER_MODULES: dict[Path, tuple[tuple[int, int], ModuleType]] = {}
"""Moduły wtyczek użytkownika: ścieżka → (czas modyfikacji, rozmiar) i moduł; zmiana pliku wymusza ponowny import."""


def _import_user_plugin_module(path: Path) -> ModuleType:
    resolved = path.resolve()
    status = resolved.stat()
    stamp = (status.st_mtime_ns, status.st_size)
    cached = _USER_MODULES.get(resolved)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    path_digest = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:8]
    module_name = f"{USER_PLUGIN_MODULE_PREFIX}{_plugin_key(resolved)}_{path_digest}"
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Nie można załadować wtyczki: {display_path(resolved)}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    _USER_MODULES[resolved] = (stamp, module)
    return module


def _run_plugin_tests(path: Path, workspace: Path) -> PluginInstallReport:
    command = [
        sys.executable,
        str(PLUGIN_TEST_SCRIPT),
        "--plugin",
        str(path),
        "--workspace",
        str(Path(workspace).resolve()),
        "--json",
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=PLUGIN_TEST_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        detail = f"testy przerwane po {PLUGIN_TEST_TIMEOUT_S} s (zawieszona lub zbyt wolna wtyczka)"
        return _single_failure_report(path, "Limit czasu testów", detail)
    lines = completed.stdout.strip().splitlines()
    try:
        return _install_report_from_json(path, json.loads(lines[-1]))
    except (IndexError, json.JSONDecodeError, KeyError, TypeError):
        stderr_tail = " | ".join(completed.stderr.strip().splitlines()[-PLUGIN_TEST_STDERR_LINES:])
        detail = stderr_tail or f"kod wyjścia {completed.returncode} bez raportu"
        return _single_failure_report(path, "Uruchomienie test_plugin.py", detail)


def _install_report_from_json(path: Path, payload: Mapping[str, Any]) -> PluginInstallReport:
    checks = tuple(
        PluginCheck(str(item["group"]), str(item["name"]), bool(item["passed"]), str(item.get("detail", "")))
        for item in payload["checks"]
    )
    return PluginInstallReport(
        source=path,
        key=str(payload["key"]),
        passed=bool(payload["passed"]) and bool(checks) and all(check.passed for check in checks),
        checks=checks,
        metrics=tuple((str(name), str(value)) for name, value in payload.get("metrics", [])),
        warnings=tuple(str(warning) for warning in payload.get("warnings", [])),
    )


def _single_failure_report(path: Path, name: str, detail: str) -> PluginInstallReport:
    check = PluginCheck("Testy", name, False, detail)
    return PluginInstallReport(source=path, key=_plugin_key(path), passed=False, checks=(check,))


def _expand_plugin_overrides(info: PluginInfo, overrides: Mapping[str, Any]) -> list[dict[str, Any]]:
    ranged = _single_range([name for name, value in overrides.items() if is_range(value)], info.key)
    if ranged is None:
        return [dict(overrides)]
    schema: Mapping[str, Mapping[str, Any]] = info.config["params"]
    if ranged not in schema:
        raise KeyError(f"Wtyczka {info.key!r} nie ma parametru {ranged!r}; dozwolone: {sorted(schema)}.")
    value_type = _numeric_type(f"{info.key}.{ranged}", schema[ranged]["type"])
    return [{**overrides, ranged: value} for value in range_values(overrides[ranged], value_type)]


def _expand_cascade_steps(steps: Sequence[attack_mgr.AttackStep]) -> list[list[attack_mgr.AttackStep]]:
    ranged = [
        (index, param_name)
        for index, (_, params) in enumerate(steps)
        for param_name, value in (params or {}).items()
        if is_range(value)
    ]
    position = _single_range(ranged, ATTACK_STEP_SEPARATOR.join(name for name, _ in steps))
    if position is None:
        return [list(steps)]
    index, param_name = position
    name, params = steps[index]
    defaults = attack_mgr.resolve_params(name)
    if param_name not in defaults:
        raise KeyError(f"Atak {name!r} nie ma parametru {param_name!r}; dozwolone: {sorted(defaults)}.")
    default = defaults[param_name]
    declared_type = "bool" if isinstance(default, bool) else type(default).__name__
    value_type = _numeric_type(f"{name}.{param_name}", declared_type)
    return [
        [*steps[:index], (name, {**params, param_name: value}), *steps[index + 1 :]]
        for value in range_values(params[param_name], value_type)
    ]


def _single_range(ranged: Sequence[Any], request_label: str) -> Any:
    if len(ranged) > 1:
        raise ValueError(f"Żądanie {request_label!r} może zawierać jeden zakres start..stop..step, otrzymano {len(ranged)}.")
    return ranged[0] if ranged else None


def _numeric_type(label: str, declared_type: str) -> type[int] | type[float]:
    numeric_types: dict[str, type[int] | type[float]] = {"int": int, "float": float}
    if declared_type not in numeric_types:
        raise ValueError(f"Zakres start..stop..step dotyczy wyłącznie parametrów liczbowych; {label} ma typ {declared_type}.")
    return numeric_types[declared_type]


def _range_literals(text: str) -> tuple[Decimal, Decimal, Decimal]:
    # Decimal zachowuje literały dokładnie, więc start + k·step ma co najwyżej tyle miejsc po przecinku co literały.
    parts = text.split(RANGE_SEPARATOR)
    if len(parts) != RANGE_PARTS:
        raise ValueError(f"Zakres musi mieć postać start..stop..step, otrzymano: {text!r}.")
    try:
        return tuple(Decimal(part.strip()) for part in parts)  # type: ignore[return-value]
    except InvalidOperation as error:
        raise ValueError(f"Zakres musi składać się z trzech liczb, otrzymano: {text!r}.") from error


def _split_plugin_request(request: PluginRequest) -> tuple[str, Mapping[str, Any]]:
    if isinstance(request, str):
        return request, {}
    if isinstance(request, Mapping):
        identifier = request.get("path") or request.get("plugin")
        if not isinstance(identifier, str):
            raise ValueError(f"Pozycja listy algorytmów musi zawierać klucz 'path' lub 'plugin': {request!r}.")
        return identifier, request.get("params") or {}
    identifier, overrides = request
    return identifier, overrides or {}


def _coerce_plugin_param(plugin_key: str, name: str, value: Any, spec: Mapping[str, Any]) -> Any:
    label = f"{plugin_key}.{name}"
    coerced = _coerce_to_declared_type(label, value, spec["type"])
    if spec["type"] == "float" and not math.isfinite(coerced):
        raise ValueError(f"Parametr {label} musi być liczbą skończoną, otrzymano: {value!r}.")
    if "choices" in spec and coerced not in spec["choices"]:
        raise ValueError(f"Parametr {label} musi być jedną z wartości {list(spec['choices'])}, otrzymano: {coerced!r}.")
    if "min" in spec and coerced < spec["min"]:
        raise ValueError(f"Parametr {label} musi być ≥ {spec['min']}, otrzymano: {coerced!r}.")
    if "max" in spec and coerced > spec["max"]:
        raise ValueError(f"Parametr {label} musi być ≤ {spec['max']}, otrzymano: {coerced!r}.")
    return coerced


def _coerce_to_declared_type(label: str, value: Any, declared_type: str) -> Any:
    try:
        if declared_type == "bool":
            return _coerce_bool(value)
        if declared_type == "int":
            return _coerce_int(value)
        if declared_type == "float":
            if isinstance(value, bool):
                raise ValueError
            return float(value)
        if declared_type == "str":
            return str(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Parametr {label} musi być typu {declared_type}, otrzymano: {value!r}.") from error
    raise ValueError(f"Parametr {label} ma nieobsługiwany typ {declared_type!r} w PLUGIN_CONFIG.")


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ValueError


def _coerce_int(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError
    as_float = float(value)
    if not as_float.is_integer():
        raise ValueError
    return int(as_float)


def _parse_attack_step(step: str) -> attack_mgr.AttackStep:
    name, _, raw_params = step.strip().partition(ATTACK_NAME_SEPARATOR)
    if not name:
        raise ValueError(f"Pusty krok w specyfikacji ataku: {step!r}.")
    return name.strip(), _parse_assignments(raw_params, "ataku")


def _parse_assignments(raw_params: str, owner: str) -> dict[str, str]:
    """Lista ``nazwa=wartość,nazwa=wartość`` parametrów ``--plugin`` i kroku ``--attack``; ``owner`` – „wtyczki” albo „ataku”."""
    params: dict[str, str] = {}
    for assignment in filter(None, (part.strip() for part in raw_params.split(ATTACK_PARAM_SEPARATOR))):
        key, separator, value = assignment.partition(ATTACK_VALUE_SEPARATOR)
        if not separator or not key.strip():
            raise ValueError(f"Parametr {owner} musi mieć postać nazwa=wartość, otrzymano: {assignment!r}.")
        params[key.strip()] = value.strip()
    return params


def _empty_results() -> pd.DataFrame:
    return pd.DataFrame(columns=list(RESULT_COLUMNS))
