"""Pełna weryfikacja nowej wtyczki znakowania przed przyjęciem do ``workspace/plugins/``.

Uruchomienie:
    python test_plugin.py --plugin <katalog>/<klucz>_plugin.py [--workspace workspace] [--json]

Kolejne grupy kontroli; grupa niezaliczona zatrzymuje następne:
1. Plik: nazwa ``<klucz>_plugin.py`` (klucz: małe litery ASCII, cyfry i ``_``), składnia Pythona w UTF-8.
2. Skan statyczny (bez wykonania kodu): importy wyłącznie z ``ALLOWED_IMPORTS``, brak wywołań I/O
   (w tym modułów ``FORBIDDEN_IO_MODULES``), konsoli i ``eval``/``exec`` oraz globalnego generatora
   ``numpy.random``, ``PLUGIN_CONFIG`` i klasa ``WatermarkPlugin`` na poziomie
   modułu. Wywołanie jest oceniane według obiektu: metody obiektu wtyczki (``self.save()``) są dozwolone.
3. Import i rejestr: import modułu, klucze ``PLUGIN_CONFIG`` wymagane przez silnik, klasa dziedzicząca
   po ``BasePlugin`` oraz rozwiązanie ewentualnych konfliktów rejestru przy imporcie: klucz pliku
   pokrywający się z wtyczką bazową otrzymuje pierwszy wolny sufiks (``<klucz>_2``, …), a powtórzone
   ``name`` jest rozróżniane etykietą ``<name> (<klucz>)`` w GUI, CLI i raportach (z ostrzeżeniem,
   bez odrzucenia; wtyczka użytkownika o tym samym kluczu jest aktualizowana). Plik wtyczki bazowej
   z ``plugins/<podkatalog>/`` jest weryfikowany ponownie bez zmian rejestru.
4. Kontrakt: profile z ``payload_mgr.PROFILES``, ``test.verify_plugin`` dla każdego zadeklarowanego
   profilu, spójność ``effective_capacity_bits()`` z ``max_capacity_bits`` i z
   ``embed()``/``extract()`` (także dla niestandardowych ``params``, gdy wtyczka nadpisuje tę metodę),
   ekstrakcja z obrazu nieznakowanego jak w planie FPR oraz ``ValueError`` z
   ``__init__()`` dla wartości spoza ``min``/``max``/``choices`` i liczb nieskończonych.
5. Silnik: kopia w tymczasowym ``workspace/plugins/`` (wtyczka bazowa – bez kopii), wykrycie przez ``engine.discover_plugins`` i
   ``engine.run`` na ``src/example.png`` z 8 atakami klasycznymi (``attack_mgr.classical_attack_names()``,
   bez ataków DL i importu ``torch``) dla każdego profilu: bez błędów, wiersz ``none`` i wiersz każdego
   ataku w ``results.csv``.

PSNR i SSIM profilu A poza progami kalibracji (39–41 dB, SSIM ≥ 0.95; poza domeną ``Spatial``),
BER wiersza ``none`` w silniku powyżej ``metrics.BER_MAX_UNATTACKED`` oraz automatyczne rozwiązanie
konfliktu klucza z wtyczką bazową albo powtórzonego ``name`` dają ostrzeżenie, nie odrzucenie. Skan
statyczny wymusza izolację Zero I/O, ale nie jest piaskownicą: import wtyczki wykonuje jej kod
z uprawnieniami użytkownika. Kod wyjścia 0 oznacza przyjęcie wtyczki.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import math
import re
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

import test as contract_test
from core import attack_mgr, engine, image_mgr, metrics, payload_mgr, storage_mgr
from plugins.base_plugin import CAPACITY_CONFIG_KEY, BasePlugin

PROJECT_ROOT = Path(__file__).resolve().parent
EXAMPLE_IMAGE = PROJECT_ROOT / "src" / "example.png"
PLUGIN_SUFFIX = engine.PLUGIN_FILE_SUFFIX
KEY_PATTERN = re.compile(r"[a-z][a-z0-9_]*")

ALLOWED_IMPORTS: tuple[str, ...] = (
    "__future__",
    "abc",
    "collections",
    "dataclasses",
    "enum",
    "functools",
    "itertools",
    "math",
    "numbers",
    "typing",
    "numpy",
    "cv2",
    "pywt",
    "scipy",
    "skimage",
    "torch",
    "torchvision",
    "plugins.base_plugin",
)
"""Moduły dozwolone we wtyczce: biblioteka standardowa bez I/O, biblioteki obliczeniowe z ``requirements.txt``, kontrakt."""
FORBIDDEN_CALLS = frozenset(
    {"open", "print", "input", "exec", "eval", "compile", "__import__", "breakpoint", "exit", "quit"}
)
FORBIDDEN_METHODS = frozenset(
    {
        "imread", "imreadmulti", "imwrite", "imwritemulti", "imshow", "namedWindow", "waitKey",
        "VideoCapture", "VideoWriter", "load", "save", "savez", "savez_compressed", "savetxt",
        "loadtxt", "genfromtxt", "fromfile", "tofile", "memmap",
    }
)
"""Nazwy operacji I/O wywoływanych na modułach (``np.load``, ``cv2.imread``) i na obiektach (``arr.tofile``)."""
FORBIDDEN_IO_MODULES: tuple[str, ...] = ("skimage.io", "scipy.io", "torchvision.io", "torch.hub", "imageio")
"""Moduły, których import lub dowolne wywołanie jest operacją I/O."""
OWN_OBJECT_NAMES = frozenset({"self", "cls"})
"""Obiekt wtyczki: jego metody (``self.load()``, ``self.save()``) nie są wywołaniami bibliotek I/O."""
NUMPY_RANDOM = "numpy.random"
ALLOWED_NUMPY_RANDOM = frozenset(
    {"default_rng", "Generator", "SeedSequence", "BitGenerator", "PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"}
)
INVALID_CHOICE = "__poza_choices__"
NON_FINITE_VALUES: tuple[float, float] = (math.nan, math.inf)
CAPACITY_PROBE_EXTRA_BITS = 64
"""Bity ładunku ponad ``effective_capacity_bits()`` (dopełniane zerami) i liczba ostatnich
bitów przed pojemnością, które muszą być odczytem (64 zera losowego ładunku: prawdopodobieństwo 2^-64)."""
CAPACITY_PROBE_SEED = 0

GROUP_FILE = "Plik"
GROUP_STATIC = "Skan statyczny"
GROUP_REGISTRY = "Import i rejestr"
GROUP_CONTRACT = "Kontrakt"
GROUP_ENGINE = "Silnik"
GROUP_RUN = "Testy"

UNCALIBRATED_DOMAINS = frozenset({"Spatial"})
"""Domeny bez kalibracji siły do PSNR 40 ± 1 dB (LSB)."""
CALIBRATION_PROFILE = "A"
CALIBRATION_PSNR_DB: tuple[float, float] = (39.0, 41.0)
"""Przedział kalibracji PSNR (RGB) profilu A."""
PSNR_METRIC = "PSNR (RGB) [dB]"
SSIM_METRIC = "SSIM (RGB)"
REPORTED_METRIC_PREFIXES = ("PSNR (RGB)", "SSIM (RGB)", "BER (bez ataku)", "NCC (bez ataku)", "BER po RGB")
ERROR_PREVIEW = 3


@dataclass
class PluginTestReport:
    """Kontrole, metryki i ostrzeżenia jednego przebiegu; format ``--json`` odczytuje ``engine.install_plugin``."""

    plugin: Path
    key: str
    checks: list[engine.PluginCheck] = field(default_factory=list)
    metrics: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(check.passed for check in self.checks)

    def check(self, group: str, name: str, passed: bool, detail: str = "") -> bool:
        self.checks.append(engine.PluginCheck(group, name, bool(passed), detail))
        return bool(passed)

    def metric(self, name: str, value: str) -> None:
        self.metrics.append((name, value))

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def to_json(self) -> str:
        """Jedna linia JSON w ASCII (niezależna od kodowania konsoli Windows)."""
        payload = {
            "plugin": str(self.plugin),
            "key": self.key,
            "passed": self.passed,
            "checks": [asdict(check) for check in self.checks],
            "metrics": [list(item) for item in self.metrics],
            "warnings": self.warnings,
        }
        return json.dumps(payload, ensure_ascii=True)

    def render(self) -> str:
        lines = [f"Wtyczka: {self.plugin}", "", "Kontrole:"]
        group = None
        for check in self.checks:
            if check.group != group:
                group = check.group
                lines.append(f"  {group}:")
            status = "OK  " if check.passed else "FAIL"
            suffix = f" ({check.detail})" if check.detail else ""
            lines.append(f"    [{status}] {check.name}{suffix}")
        if self.metrics:
            width = max(len(name) for name, _ in self.metrics)
            lines += ["", "Metryki (informacyjne):", *(f"  {name.ljust(width)} : {value}" for name, value in self.metrics)]
        if self.warnings:
            lines += ["", "Ostrzeżenia:", *(f"  - {warning}" for warning in self.warnings)]
        lines += ["", "WYNIK: " + ("PRZYJĘTO" if self.passed else "ODRZUCONO")]
        return "\n".join(lines)


@dataclass(frozen=True)
class StaticFindings:
    """Naruszenia znalezione w drzewie składni modułu wtyczki (``linia n: …``)."""

    imports: list[str]
    calls: list[str]
    randomness: list[str]
    has_config: bool
    has_class: bool


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pełna weryfikacja nowej wtyczki WATERapp.")
    parser.add_argument("--plugin", required=True, type=Path, help="Plik <klucz>_plugin.py wtyczki.")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=storage_mgr.WORKSPACE_DIR,
        help="Katalog workspace/ z wtyczkami użytkownika (unikalność name); domyślnie workspace/.",
    )
    parser.add_argument("--json", action="store_true", help="Raport jako jedna linia JSON (dla engine.install_plugin).")
    return parser.parse_args(argv)


def run_plugin_tests(plugin: Path, workspace: Path = storage_mgr.WORKSPACE_DIR) -> PluginTestReport:
    """Wykonuje kolejno grupy kontroli; niezaliczona grupa zatrzymuje następne."""
    path = Path(plugin).resolve()
    report = PluginTestReport(path, path.stem.removesuffix(PLUGIN_SUFFIX.removesuffix(".py")))
    try:
        _run_groups(report, path, Path(workspace))
    except Exception as error:
        report.check(GROUP_RUN, "Przebieg testów bez nieobsłużonego wyjątku", False, f"{type(error).__name__}: {error}")
    return report


def _run_groups(report: PluginTestReport, path: Path, workspace: Path) -> None:
    tree = check_file(report, path)
    if tree is None or not check_static(report, tree):
        return
    loaded = check_import(report, path)
    if loaded is None:
        return
    config, plugin_class = loaded
    if not check_registry(report, path, config, workspace):
        return
    profiles = check_contract(report, path, config, plugin_class)
    if report.passed:
        check_engine(report, path, profiles)


def check_file(report: PluginTestReport, path: Path) -> ast.Module | None:
    """Grupa 1: plik istnieje, nazwa ``<klucz>_plugin.py``, składnia Pythona w UTF-8."""
    if not report.check(GROUP_FILE, "Plik istnieje", path.is_file(), _failure_detail(path.is_file(), str(path))):
        return None
    well_named = path.name.endswith(PLUGIN_SUFFIX) and KEY_PATTERN.fullmatch(report.key) is not None
    named = report.check(
        GROUP_FILE,
        f"Nazwa <klucz>{PLUGIN_SUFFIX} (klucz: małe litery ASCII, cyfry i _, na początku litera)",
        well_named,
        _failure_detail(
            well_named,
            f"plik {path.name}; szablon plugins/plugin_template.py skopiuj np. jako moj_algorytm{PLUGIN_SUFFIX}",
        ),
    )
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, UnicodeDecodeError) as error:
        report.check(GROUP_FILE, "Poprawna składnia Pythona (UTF-8)", False, f"{type(error).__name__}: {error}")
        return None
    report.check(GROUP_FILE, "Poprawna składnia Pythona (UTF-8)", True)
    return tree if named else None


def check_static(report: PluginTestReport, tree: ast.Module) -> bool:
    """Grupa 2: skan drzewa składni bez wykonania kodu wtyczki."""
    findings = scan_source(tree)
    allowed = ", ".join(ALLOWED_IMPORTS)
    report.check(GROUP_STATIC, f"Importy wyłącznie z listy: {allowed}", not findings.imports, "; ".join(findings.imports))
    report.check(
        GROUP_STATIC,
        "Brak operacji dyskowych, konsoli i eval/exec (Zero I/O)",
        not findings.calls,
        "; ".join(findings.calls),
    )
    report.check(
        GROUP_STATIC,
        "Losowość wyłącznie z np.random.default_rng(self.seed)",
        not findings.randomness,
        "; ".join(findings.randomness),
    )
    absent = [
        name
        for name, present in (
            (engine.PLUGIN_CONFIG_NAME, findings.has_config),
            (engine.PLUGIN_CLASS_NAME, findings.has_class),
        )
        if not present
    ]
    report.check(
        GROUP_STATIC,
        "PLUGIN_CONFIG i klasa WatermarkPlugin na poziomie modułu",
        not absent,
        _failure_detail(not absent, f"brak: {', '.join(absent)}"),
    )
    return report.passed


def scan_source(tree: ast.Module) -> StaticFindings:
    """Zakazane importy, wywołania I/O i globalny generator ``numpy.random`` w drzewie składni modułu."""
    aliases = _module_aliases(tree)
    imports: list[str] = []
    calls: list[str] = []
    randomness: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _io_module(alias.name):
                    calls.append(f"linia {node.lineno}: import {alias.name}")
                elif not _allowed(alias.name):
                    imports.append(f"linia {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            io_members = [alias.name for alias in node.names if not node.level and _io_module(f"{module}.{alias.name}")]
            if io_members:
                calls.append(f"linia {node.lineno}: from {module} import {', '.join(io_members)}")
            elif node.level or not _allowed(module):
                imports.append(f"linia {node.lineno}: from {module} import …")
            elif module == NUMPY_RANDOM:
                randomness += [
                    f"linia {node.lineno}: from numpy.random import {alias.name}"
                    for alias in node.names
                    if alias.name not in ALLOWED_NUMPY_RANDOM
                ]
        elif isinstance(node, ast.Call):
            forbidden = _forbidden_call(node.func, aliases)
            if forbidden:
                calls.append(f"linia {node.lineno}: {forbidden}()")
        if isinstance(node, ast.Attribute):
            member = _numpy_random_member(node, aliases)
            if member is not None and member not in ALLOWED_NUMPY_RANDOM:
                randomness.append(f"linia {node.lineno}: numpy.random.{member}")
    return StaticFindings(
        imports=imports,
        calls=calls,
        randomness=randomness,
        has_config=any(_assigns_name(statement, engine.PLUGIN_CONFIG_NAME) for statement in tree.body),
        has_class=any(
            isinstance(statement, ast.ClassDef) and statement.name == engine.PLUGIN_CLASS_NAME
            for statement in tree.body
        ),
    )


def check_import(report: PluginTestReport, path: Path) -> tuple[dict[str, Any], type] | None:
    """Grupa 3a: import modułu, klucze ``PLUGIN_CONFIG`` wymagane przez silnik i klasa ``WatermarkPlugin``."""
    try:
        module = contract_test.load_plugin_module(path)
    except Exception as error:
        report.check(GROUP_REGISTRY, "Import modułu wtyczki", False, f"{type(error).__name__}: {error}")
        return None
    report.check(GROUP_REGISTRY, "Import modułu wtyczki", True)
    config = getattr(module, engine.PLUGIN_CONFIG_NAME, None)
    plugin_class = getattr(module, engine.PLUGIN_CLASS_NAME, None)
    missing = [key for key in engine.REQUIRED_CONFIG_KEYS if key not in config] if isinstance(config, dict) else None
    report.check(
        GROUP_REGISTRY,
        f"PLUGIN_CONFIG jest słownikiem z kluczami: {', '.join(engine.REQUIRED_CONFIG_KEYS)}",
        missing == [],
        "PLUGIN_CONFIG nie jest słownikiem" if missing is None else _failure_detail(not missing, f"brak: {missing}"),
    )
    report.check(
        GROUP_REGISTRY,
        "WatermarkPlugin dziedziczy po plugins.base_plugin.BasePlugin",
        isinstance(plugin_class, type) and issubclass(plugin_class, BasePlugin),
    )
    if not report.passed:
        return None
    return config, plugin_class


def check_registry(report: PluginTestReport, path: Path, config: dict[str, Any], workspace: Path) -> bool:
    """Grupa 3b: rozwiązanie konfliktów klucza i ``name`` względem rejestru."""
    if engine.is_builtin_plugin(path):
        return report.check(GROUP_REGISTRY, "Wtyczka bazowa z plugins/<podkatalog>/ (rejestr bez zmian)", True)
    original_key = report.key
    resolved_key = engine.resolve_install_key(original_key, workspace)
    if resolved_key != original_key:
        report.key = resolved_key
        report.warn(
            f"Klucz {original_key!r} należy do wtyczki bazowej – przy imporcie użyto klucza {resolved_key!r}."
        )
    report.check(
        GROUP_REGISTRY,
        "Klucz w rejestrze (konflikt z wtyczką bazową rozwiązywany przy imporcie)",
        True,
        "" if resolved_key == original_key else f"{original_key!r} → {resolved_key!r}",
    )
    name = str(config.get("name", ""))
    clashes = sorted(
        key
        for key, info in engine.discover_plugins(workspace).items()
        if key != report.key and str(info.config.get("name", "")).casefold() == name.casefold()
    )
    resolved_name = engine.format_disambiguated_name(name, report.key) if clashes else name
    if clashes:
        report.warn(
            f"Nazwa {name!r} występuje już w rejestrze ({', '.join(clashes)}) – "
            f"w GUI, CLI i raportach wyświetlana jako {resolved_name!r}."
        )
    report.check(
        GROUP_REGISTRY,
        "Nazwa w rejestrze (konflikt name rozwiązywany etykietą przy imporcie)",
        True,
        "" if not clashes else f"{name!r} → {resolved_name!r} (wspólna z: {', '.join(clashes)})",
    )
    return report.passed


def check_contract(
    report: PluginTestReport, path: Path, config: dict[str, Any], plugin_class: type
) -> list[str]:
    """Grupa 4: profile, ``test.verify_plugin`` dla każdego profilu, pojemność, plan FPR i walidacja ``params``.

    Returns:
        Nazwy zadeklarowanych profili (``"A"``, ``"B"``) dla grupy 5.
    """
    known = {profile.config_key: name for name, profile in payload_mgr.PROFILES.items()}
    declared = config.get("supported_profiles")
    valid = isinstance(declared, list) and bool(declared) and all(item in known for item in declared)
    if not report.check(
        GROUP_CONTRACT,
        f"supported_profiles: niepusta lista z {', '.join(known)}",
        valid,
        _failure_detail(valid, f"zadeklarowano {declared!r}"),
    ):
        return []
    profiles = [known[item] for item in declared]
    for profile in profiles:
        _verify_profile(report, path, profile, str(config.get("domain")))
    covers = unmarked_covers(config)
    check_capacity(report, config, plugin_class, profiles, covers[0])
    check_unmarked_extraction(report, config, plugin_class, profiles, covers)
    _check_param_validation(report, config.get("params", {}), plugin_class)
    return profiles


def check_engine(report: PluginTestReport, path: Path, profiles: list[str]) -> None:
    """Grupa 5: wykrycie i pełny potok silnika z 8 atakami klasycznymi w tymczasowym ``workspace``."""
    builtin = engine.is_builtin_plugin(path)
    with tempfile.TemporaryDirectory(prefix="waterapp-plugin-") as temp:
        workspace = Path(temp) / "workspace"
        if not builtin:
            target = storage_mgr.plugins_dir(workspace) / f"{report.key}{PLUGIN_SUFFIX}"
            target.parent.mkdir(parents=True)
            shutil.copyfile(path, target)
        info = engine.discover_plugins(workspace).get(report.key)
        found = info is not None and info.user != builtin
        if not report.check(
            GROUP_ENGINE,
            "Wykrycie przez engine.discover_plugins() jako wtyczki " + ("bazowej" if builtin else "użytkownika"),
            found,
            _failure_detail(found, _last_logged_error(workspace)),
        ):
            return
        attacks = attack_mgr.classical_attack_names()
        for profile in profiles:
            _run_pipeline(report, profile, attacks, workspace)


def _verify_profile(report: PluginTestReport, path: Path, profile: str, domain: str) -> None:
    group = f"{GROUP_CONTRACT}, profil {profile}"
    try:
        verification = contract_test.verify_plugin(contract_test.parse_args(["--plugin", str(path), "--profile", profile]))
    except Exception as error:
        report.check(group, "test.py: embed() i extract() bez wyjątku", False, f"{type(error).__name__}: {error}")
        return
    for name, passed, detail in verification.checks:
        report.check(group, name, passed, detail)
    values = dict(verification.metrics)
    for name, value in verification.metrics:
        if name.startswith(REPORTED_METRIC_PREFIXES):
            report.metric(f"Profil {profile}: {name}", value)
    if profile == CALIBRATION_PROFILE and domain not in UNCALIBRATED_DOMAINS:
        _warn_uncalibrated(report, values)


def _warn_uncalibrated(report: PluginTestReport, values: dict[str, str]) -> None:
    low, high = CALIBRATION_PSNR_DB
    psnr = _as_float(values.get(PSNR_METRIC))
    ssim = _as_float(values.get(SSIM_METRIC))
    if psnr is not None and not low <= psnr <= high:
        report.warn(
            f"PSNR (RGB) profilu A = {psnr:.2f} dB poza zakresem kalibracji {low:g}–{high:g} dB: "
            "porównanie z wtyczkami bazowymi nie odbywa się przy równej niewidoczności."
        )
    if ssim is not None and ssim < metrics.SSIM_MIN:
        report.warn(f"SSIM (RGB) profilu A = {ssim:.4f} < {metrics.SSIM_MIN}.")


def unmarked_covers(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Dwa różne nieznakowane nośniki w przestrzeni wtyczki: ``src/example.png`` i jego obrót o 180°."""
    first = image_mgr.load_image(EXAMPLE_IMAGE)
    second = np.ascontiguousarray(first[::-1, ::-1])
    if contract_test.uses_luminance_bridge(config):
        return image_mgr.split_luminance(first)[0], image_mgr.split_luminance(second)[0]
    return first, second


def check_capacity(
    report: PluginTestReport, config: dict[str, Any], plugin_class: type, profiles: list[str], cover: np.ndarray
) -> None:
    """``effective_capacity_bits()`` równe ``max_capacity_bits`` przy domyślnych ``params`` i zgodne z ``embed()``/``extract()``.

    Zgodność z osadzaniem sprawdza losowy ładunek dłuższy od pojemności ``K``: ``extract()`` dopełnia
    zerami bity od ``K``, a ostatnie z ``E = min(K, najdłuższy profil z profiles)``
    bitów, na których silnik liczy BER i NCC, są odczytem, nie dopełnieniem. ``K`` ponad ``E`` może
    być górną granicą pojemności zależnej od obrazu (DCT: zbiory bez ciągu zer są pomijane).
    Kryterium jest strukturalne, a nie BER: przy pełnym ładunku na niestandardowych ``params`` BER
    mierzy siłę osadzania (np. DWT ``level=1``: 0,30 przy BER 0 dla profilu A), a nie pojemność.
    Gdy wtyczka nadpisuje metodę, to samo dotyczy każdej pojemności uzyskanej przy pojedynczym
    parametrze na granicy ``min``/``max`` lub w innej wartości ``choices``.
    """
    declared = config.get(CAPACITY_CONFIG_KEY)
    name = "effective_capacity_bits() przy domyślnych params: dodatnia liczba całkowita równa max_capacity_bits"
    try:
        plugin = plugin_class()
        capacity = plugin.effective_capacity_bits()
    except Exception as error:
        report.check(GROUP_CONTRACT, name, False, f"{type(error).__name__}: {error}")
        return
    consistent = _is_capacity(capacity) and capacity == declared
    if not report.check(
        GROUP_CONTRACT,
        name,
        consistent,
        _failure_detail(consistent, f"effective_capacity_bits()={capacity!r}, max_capacity_bits={declared!r}"),
    ):
        return
    probes: dict[int, tuple[str, Any]] = {int(capacity): ("domyślne params", plugin)}
    problems: list[str] = []
    overridden = _overrides_capacity(plugin_class)
    if overridden:
        problems += _add_custom_capacity_probes(probes, config.get("params", {}), plugin_class)
    reference = None if bool(config.get("is_blind", True)) else cover
    profile_bits = max(payload_mgr.PROFILES[profile].n_bits for profile in profiles)
    for probe_capacity, (label, probe) in probes.items():
        problem = _capacity_problem(probe, probe_capacity, profile_bits, cover, reference)
        if problem is not None:
            problems.append(f"{label}: {problem}")
    scope = "domyślnych i niestandardowych params" if overridden else "domyślnych params"
    report.check(
        GROUP_CONTRACT,
        f"embed()/extract() zgodne z effective_capacity_bits() dla {scope}",
        not problems,
        "; ".join(problems),
    )


def _add_custom_capacity_probes(
    probes: dict[int, tuple[str, Any]], schema: dict[str, dict[str, Any]], plugin_class: type
) -> list[str]:
    """Dopisuje do ``probes`` po jednej instancji na każdą nową pojemność; zwraca wykryte problemy."""
    problems: list[str] = []
    for name, spec in schema.items():
        for value in _valid_probe_values(spec):
            label = f"{name}={value!r}"
            try:
                plugin = plugin_class(**{name: value})
                capacity = plugin.effective_capacity_bits()
            except Exception as error:
                problems.append(f"{label}: {type(error).__name__}: {error}")
                continue
            if not _is_capacity(capacity):
                problems.append(f"{label}: effective_capacity_bits()={capacity!r} nie jest dodatnią liczbą całkowitą")
                continue
            probes.setdefault(int(capacity), (label, plugin))
    return problems


def _capacity_problem(
    plugin: Any, capacity: int, profile_bits: int, cover: np.ndarray, reference: np.ndarray | None
) -> str | None:
    """Opis niezgodności ``embed()``/``extract()`` z pojemnością ``capacity`` albo ``None``."""
    length = capacity + CAPACITY_PROBE_EXTRA_BITS
    payload = np.random.default_rng(CAPACITY_PROBE_SEED).integers(0, 2, length, dtype=np.uint8)
    try:
        marked = plugin.embed(cover.copy(), payload)
        extracted = plugin.extract(
            marked, expected_length=length, reference_image=None if reference is None else reference.copy()
        )
    except Exception as error:
        return f"ładunek {length} bitów (K={capacity}): {type(error).__name__}: {error}"
    if not (isinstance(extracted, np.ndarray) and extracted.shape == (length,)):
        return f"extract(expected_length={length}) zwrócił {contract_test.describe_array(extracted)}"
    if extracted[capacity:].any():
        return f"bity ponad K={capacity} nie są dopełnione zerami (extract() odczytuje więcej bitów niż K)"
    evaluated = min(capacity, profile_bits)
    last_read = extracted[max(0, evaluated - CAPACITY_PROBE_EXTRA_BITS) : evaluated]
    if not last_read.any():
        return (
            f"ostatnie {last_read.size} z {evaluated} ocenianych bitów (K={capacity}) to zera dopełnienia "
            "(embed()/extract() przenoszą mniej bitów, niż ocenia silnik)"
        )
    return None


def check_unmarked_extraction(
    report: PluginTestReport,
    config: dict[str, Any],
    plugin_class: type,
    profiles: list[str],
    covers: tuple[np.ndarray, np.ndarray],
) -> None:
    """Plan FPR: ``extract()`` z nieznakowanego obrazu, dla wtyczki nieślepej z innym nośnikiem jako referencją."""
    blind = bool(config.get("is_blind", True))
    cover, other_cover = covers
    problems: list[str] = []
    for profile in profiles:
        length = payload_mgr.PROFILES[profile].n_bits
        try:
            with np.errstate(divide="raise", invalid="raise"):
                extracted = plugin_class().extract(
                    cover.copy(), expected_length=length, reference_image=None if blind else other_cover.copy()
                )
        except Exception as error:
            problems.append(f"profil {profile}: {type(error).__name__}: {error}")
            continue
        valid = (
            isinstance(extracted, np.ndarray)
            and extracted.dtype == np.uint8
            and extracted.shape == (length,)
            and bool(np.isin(extracted, (0, 1)).all())
        )
        if not valid:
            problems.append(f"profil {profile}: otrzymano {contract_test.describe_array(extracted)}")
    pair = "" if blind else " z innym nośnikiem jako reference_image"
    report.check(
        GROUP_CONTRACT,
        f"extract() obrazu nieznakowanego{pair}: wektor {{0, 1}} bez wyjątku, dzielenia przez zero i NaN "
        "(plan FPR)",
        not problems,
        "; ".join(problems),
    )


def _overrides_capacity(plugin_class: type) -> bool:
    return plugin_class.effective_capacity_bits is not BasePlugin.effective_capacity_bits


def _is_capacity(value: Any) -> bool:
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)) and value > 0


def _valid_probe_values(spec: dict[str, Any]) -> list[Any]:
    """Dozwolone wartości różne od ``default``: granice ``min``/``max``, pozostałe ``choices`` albo przeciwny ``bool``."""
    declared_type = spec.get("type")
    if declared_type == "int":
        values: list[Any] = [int(spec["min"]), int(spec["max"])]
    elif declared_type == "float":
        values = [float(spec["min"]), float(spec["max"])]
    elif declared_type == "str":
        values = list(spec.get("choices", ()))
    elif declared_type == "bool":
        values = [True, False]
    else:
        values = []
    return [value for value in values if value != spec.get("default")]


def _check_param_validation(
    report: PluginTestReport, schema: dict[str, dict[str, Any]], plugin_class: type
) -> None:
    for name, spec in schema.items():
        problems = [
            problem
            for value in _invalid_values(spec)
            if (problem := _init_accepts(plugin_class, name, value)) is not None
        ]
        report.check(
            GROUP_CONTRACT,
            f"__init__() odrzuca {name} spoza dozwolonych wartości (ValueError)",
            not problems,
            "; ".join(problems),
        )


def _invalid_values(spec: dict[str, Any]) -> list[Any]:
    declared_type = spec.get("type")
    if declared_type == "int":
        return [spec["min"] - 1, spec["max"] + 1, *NON_FINITE_VALUES]
    if declared_type == "float":
        return [spec["min"] - 1.0, spec["max"] + 1.0, *NON_FINITE_VALUES]
    if declared_type == "str":
        return [INVALID_CHOICE]
    return []


def _init_accepts(plugin_class: type, name: str, value: Any) -> str | None:
    """``None``, gdy ``__init__()`` odrzuca wartość wyjątkiem ``ValueError``; inaczej opis problemu."""
    try:
        plugin_class(**{name: value})
    except ValueError:
        return None
    except Exception as error:
        return f"{name}={value!r}: {type(error).__name__} zamiast ValueError"
    return f"{name}={value!r}: przyjęto bez wyjątku"


def _run_pipeline(report: PluginTestReport, profile: str, attacks: list[str], workspace: Path) -> None:
    try:
        pipeline = engine.run(EXAMPLE_IMAGE, [report.key], attacks, profile=profile, workspace=workspace)
    except Exception as error:
        report.check(GROUP_ENGINE, f"Profil {profile}: engine.run()", False, f"{type(error).__name__}: {error}")
        return
    report.check(
        GROUP_ENGINE,
        f"Profil {profile}: embed → {len(attacks)} ataków → extract bez błędów",
        not pipeline.errors,
        " | ".join(pipeline.errors[:ERROR_PREVIEW]),
    )
    results = pipeline.results
    expected = [metrics.NO_ATTACK, *attacks]
    present = set(results["attack"])
    missing = [attack for attack in expected if attack not in present]
    report.check(
        GROUP_ENGINE,
        f"Profil {profile}: wiersz none i wiersz każdego ataku w results.csv",
        not missing,
        f"brak: {', '.join(missing)}" if missing else "",
    )
    ber_by_attack = {str(row["attack"]): float(row["ber"]) for _, row in results.iterrows()}
    ber_none = ber_by_attack.get(metrics.NO_ATTACK)
    if ber_none is not None:
        report.metric(f"Silnik, profil {profile}: BER bez ataku (ścieżka RGB)", f"{ber_none:.6f}")
        if ber_none > metrics.BER_MAX_UNATTACKED:
            report.warn(
                f"Profil {profile}: BER bez ataku w silniku = {ber_none:.4f} > {metrics.BER_MAX_UNATTACKED} "
                "(scalenie Y' do RGB i ponowne rozdzielenie)."
            )
    attacked = ", ".join(f"{attack}={ber_by_attack[attack]:.3f}" for attack in attacks if attack in ber_by_attack)
    if attacked:
        report.metric(f"Silnik, profil {profile}: BER po ataku", attacked)


def _module_aliases(tree: ast.Module) -> dict[str, str]:
    """Nazwa lokalna → pełna nazwa modułu (``np`` → ``numpy``, ``npr`` → ``numpy.random``)."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    top_level = alias.name.split(".")[0]
                    aliases[top_level] = top_level
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


def _allowed(module: str) -> bool:
    return _within(module, ALLOWED_IMPORTS)


def _io_module(name: str) -> bool:
    return _within(name, FORBIDDEN_IO_MODULES)


def _within(name: str, modules: tuple[str, ...]) -> bool:
    return any(name == module or name.startswith(f"{module}.") for module in modules)


def _forbidden_call(function: ast.expr, aliases: dict[str, str]) -> str | None:
    """Nazwa zakazanego wywołania albo ``None``.

    Wywołanie na zaimportowanym module (``np.load``, ``io.imread`` z ``skimage``) jest oceniane po
    pełnej nazwie, a metoda obiektu wtyczki (``self.save()``) jest zawsze dozwolona. Typu innego
    obiektu (zmiennej lokalnej) skan nie zna, więc ocenia go po nazwie metody (``arr.tofile()``).
    """
    if isinstance(function, ast.Name):
        if function.id in FORBIDDEN_CALLS:
            return function.id
        qualified = aliases.get(function.id)
        return qualified if qualified is not None and _forbidden_library_call(qualified) else None
    if not isinstance(function, ast.Attribute):
        return None
    dotted = _dotted_name(function)
    if dotted is not None and dotted.split(".")[0] in OWN_OBJECT_NAMES:
        return None
    qualified = _qualified_name(function, aliases)
    if qualified is not None:
        return qualified if _forbidden_library_call(qualified) else None
    return (dotted or f"….{function.attr}") if function.attr in FORBIDDEN_METHODS else None


def _forbidden_library_call(qualified: str) -> bool:
    return _io_module(qualified) or qualified.rsplit(".", 1)[-1] in FORBIDDEN_METHODS


def _qualified_name(node: ast.expr, aliases: dict[str, str]) -> str | None:
    """Pełna nazwa odwołania do zaimportowanego modułu (``np.random.rand`` → ``numpy.random.rand``)."""
    dotted = _dotted_name(node)
    if dotted is None:
        return None
    head, _, rest = dotted.partition(".")
    module = aliases.get(head)
    if module is None:
        return None
    return f"{module}.{rest}" if rest else module


def _numpy_random_member(node: ast.Attribute, aliases: dict[str, str]) -> str | None:
    resolved = _qualified_name(node, aliases)
    prefix = f"{NUMPY_RANDOM}."
    if resolved is None or not resolved.startswith(prefix):
        return None
    return resolved[len(prefix) :].split(".")[0]


def _dotted_name(node: ast.expr) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _assigns_name(statement: ast.stmt, name: str) -> bool:
    if isinstance(statement, ast.Assign):
        return any(isinstance(target, ast.Name) and target.id == name for target in statement.targets)
    if isinstance(statement, ast.AnnAssign):
        return isinstance(statement.target, ast.Name) and statement.target.id == name
    return False


def _failure_detail(passed: bool, detail: str) -> str:
    return "" if passed else detail


def _last_logged_error(workspace: Path) -> str:
    log_path = storage_mgr.errors_log_path(workspace)
    if not log_path.is_file():
        return ""
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    if not lines:
        return ""
    entry = json.loads(lines[-1])
    return f"{entry['error_type']}: {entry['message']}"


def _as_float(text: str | None) -> float | None:
    try:
        return float(str(text).split()[0])
    except (TypeError, ValueError, IndexError):
        return None


def main(argv: list[str] | None = None) -> int:
    contract_test.use_utf8_console_streams()
    args = parse_args(argv)
    if args.json:
        with contextlib.redirect_stdout(io.StringIO()):
            report = run_plugin_tests(args.plugin, args.workspace)
        print(report.to_json())
    else:
        report = run_plugin_tests(args.plugin, args.workspace)
        print(report.render())
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
