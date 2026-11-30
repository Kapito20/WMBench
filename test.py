"""Szybka weryfikacja pojedynczej wtyczki znakowania wodnego WMBench-ET.

Uruchomienie:
    python test.py --plugin plugins/classic/lsb_plugin.py [--profile A|B] [--param nazwa=wartosc ...]

Skrypt odtwarza minimalny potok bez ataków: obraz nośny 512x512 (reguła 512x512
z core.image_mgr, pomost YCbCr dla wtyczek "Grayscale"), ładunek z logo według
profilu (core.payload_mgr – ten sam wektor bitów co silnik), embed() i extract().
Wtyczkom nieślepym (is_blind=False) przekazuje reference_image. Sprawdza zgodność
z kontraktem BasePlugin (plugins/base_plugin.py), determinizm i BER oraz raportuje PSNR,
SSIM i NCC (wycentrowane, Pearsona) liczone funkcjami core.metrics na
effective_capacity_bits() bitach. Z --psnr-range (kalibracja siły na profilu A) PSNR
i SSIM >= core.metrics.SSIM_MIN stają się kontrolami. Kod wyjścia 0 oznacza zaliczenie
wszystkich kontroli.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import numpy as np

from core import engine, metrics, payload_mgr
from core.image_mgr import load_image, replace_luminance, split_luminance
from plugins.base_plugin import BasePlugin

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_COVER = PROJECT_ROOT / "src" / "example.png"
DEFAULT_LOGO = PROJECT_ROOT / "src" / "logo.png"
ALLOWED_DOMAINS = ("Spatial", "DCT", "DWT", "DWT-DCT", "DWT-SVD", "DL")
ALLOWED_COLORSPACES = ("Grayscale", "RGB")
SOURCE_TEXT_KEYS = ("title", "venue", "identifier")
PARAM_TYPE_NAMES = ("bool", "float", "int", "str")
PARAM_ASSIGNMENT = "="


@dataclass(frozen=True)
class PayloadProfile:
    """Definicja profilu ładunku: bok logo binarnego."""

    key: str
    side: int

    @property
    def config_name(self) -> str:
        return f"Profile_{self.key}"

    @property
    def length(self) -> int:
        return self.side * self.side


PROFILES: dict[str, PayloadProfile] = {
    key: PayloadProfile(key, profile.side) for key, profile in payload_mgr.PROFILES.items()
}
PROFILES_BY_CONFIG_NAME: dict[str, PayloadProfile] = {p.config_name: p for p in PROFILES.values()}


@dataclass
class VerificationReport:
    """Zbiór wyników kontroli kontraktu oraz metryk."""

    checks: list[tuple[str, bool, str]] = field(default_factory=list)
    metrics: list[tuple[str, str]] = field(default_factory=list)

    def check(self, name: str, passed: bool, detail: str = "") -> bool:
        self.checks.append((name, passed, detail))
        return passed

    def metric(self, name: str, value: str) -> None:
        self.metrics.append((name, value))

    @property
    def passed(self) -> bool:
        return all(passed for _, passed, _ in self.checks)

    def render(self) -> str:
        lines = ["", "Kontrole:"]
        for name, passed, detail in self.checks:
            status = "OK  " if passed else "FAIL"
            suffix = f" ({detail})" if detail else ""
            lines.append(f"  [{status}] {name}{suffix}")
        lines.append("")
        lines.append("Metryki:")
        width = max((len(name) for name, _ in self.metrics), default=0)
        for name, value in self.metrics:
            lines.append(f"  {name.ljust(width)} : {value}")
        lines.append("")
        lines.append("WYNIK: " + ("ZALICZONO" if self.passed else "NIEZALICZONO"))
        return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Weryfikacja wtyczki znakowania wodnego WMBench-ET.")
    parser.add_argument("--plugin", required=True, type=Path, help="Ścieżka do pliku .py wtyczki.")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="A", help="Profil ładunku (domyślnie A).")
    parser.add_argument("--image", type=Path, default=DEFAULT_COVER, help="Obraz nośny (domyślnie src/example.png).")
    parser.add_argument("--logo", type=Path, default=DEFAULT_LOGO, help="Logo znaku wodnego (domyślnie src/logo.png).")
    parser.add_argument("--max-ber", type=float, default=0.01, help="Maksymalny dopuszczalny BER bez ataku.")
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="NAZWA=WARTOSC",
        help="Nadpisanie hiperparametru z PLUGIN_CONFIG['params']; można podać wielokrotnie.",
    )
    parser.add_argument(
        "--psnr-range",
        nargs=2,
        type=float,
        default=None,
        metavar=("MIN", "MAX"),
        help="Tryb kalibracji siły (profil A): kontrole MIN <= PSNR (RGB) <= MAX i SSIM (RGB) >= 0.95, np. 39 41.",
    )
    args = parser.parse_args(argv)
    if args.psnr_range is not None and args.psnr_range[0] > args.psnr_range[1]:
        parser.error("--psnr-range: MIN musi być nie większe niż MAX")
    return args


def load_plugin_module(plugin_path: Path) -> ModuleType:
    """Importuje wtyczkę jako moduł pakietu, jeśli leży w projekcie, w przeciwnym razie z pliku."""
    resolved = plugin_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku wtyczki: {plugin_path}")
    try:
        dotted_name = ".".join(resolved.relative_to(PROJECT_ROOT).with_suffix("").parts)
        return importlib.import_module(dotted_name)
    except ValueError:
        spec = importlib.util.spec_from_file_location(resolved.stem, resolved)
        if spec is None or spec.loader is None:
            raise ImportError(f"Nie można załadować wtyczki: {plugin_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def build_payload_bits(logo_path: Path, profile: PayloadProfile) -> np.ndarray:
    """Ładunek z logo wczytanego przez ``payload_mgr.load_logo`` (ścieżki Unicode, RGBA na białym tle).

    Profile z ``payload_mgr.PROFILES``: ``payload_mgr.logo_to_bits`` – ten sam wektor bitów co silnik.
    """
    logo = payload_mgr.load_logo(logo_path)
    return payload_mgr.logo_to_bits(logo, payload_mgr.PROFILES[profile.key])


def uses_luminance_bridge(config: dict[str, Any]) -> bool:
    return config.get("supported_colorspaces", ["RGB"])[0] == "Grayscale"


def luminance_psnr(y_channel: np.ndarray, marked_y_channel: np.ndarray) -> float:
    """PSNR kanału Y funkcją ``metrics.psnr`` (``inf`` dla ``MSE = 0``).

    Trzy identyczne kanały mają ten sam MSE co kanał Y, więc PSNR obrazu z powielonym Y równa się PSNR(Y).
    """
    return metrics.psnr(np.dstack([y_channel] * 3), np.dstack([marked_y_channel] * 3))


def timed(call: Callable[[], np.ndarray]) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    result = call()
    return result, (time.perf_counter() - start) * 1000.0


def describe_array(array: Any) -> str:
    if not isinstance(array, np.ndarray):
        return f"typ {type(array).__name__}"
    return f"shape={array.shape}, dtype={array.dtype}"


def params_schema_problems(schema: dict[str, Any]) -> list[str]:
    """Zwraca listę naruszeń schematu PLUGIN_CONFIG['params'] według tabeli wpisu parametru."""
    problems: list[str] = []
    for name, spec in schema.items():
        if not isinstance(spec, dict) or "default" not in spec or spec.get("type") not in PARAM_TYPE_NAMES:
            problems.append(f"{name}: wymagane 'default' i 'type' z {list(PARAM_TYPE_NAMES)}")
            continue
        problems.extend(f"{name}: {problem}" for problem in param_entry_problems(spec))
    if schema and not any(isinstance(spec, dict) and spec.get("tunable") is True for spec in schema.values()):
        problems.append("brak parametru sterowalnego (tunable=True)")
    return problems


def param_entry_problems(spec: dict[str, Any]) -> list[str]:
    """Naruszenia jednego wpisu parametru: wymagane klucze dla typu, tunable, symbol, description i default."""
    problems: list[str] = []
    declared_type = spec["type"]
    if not isinstance(spec.get("tunable"), bool):
        problems.append(f"tunable={spec.get('tunable')!r}: wymagana wartość bool")
    description = spec.get("description")
    if not isinstance(description, str) or not description.strip():
        problems.append("wymagany niepusty description")
    if "symbol" in spec and (not isinstance(spec["symbol"], str) or not spec["symbol"].strip()):
        problems.append(f"symbol={spec['symbol']!r}: wymagany niepusty napis")
    if declared_type in ("int", "float") and not ("min" in spec and "max" in spec):
        problems.append(f"typ {declared_type} wymaga 'min' i 'max'")
    if declared_type == "str" and not spec.get("choices"):
        problems.append("typ str wymaga niepustej listy 'choices'")
    default = spec["default"]
    if "min" in spec and default < spec["min"] or "max" in spec and default > spec["max"]:
        problems.append(f"default={default} poza zakresem [{spec.get('min')}, {spec.get('max')}]")
    if "choices" in spec and default not in spec["choices"]:
        problems.append(f"default={default!r} spoza choices")
    return problems


def config_value_problems(config: dict[str, Any]) -> list[str]:
    """Zwraca listę niedozwolonych wartości pól PLUGIN_CONFIG według schematu wpisu konfiguracji."""
    problems: list[str] = []
    domain = config.get("domain")
    if domain not in ALLOWED_DOMAINS:
        problems.append(f"domain={domain!r} spoza {list(ALLOWED_DOMAINS)}")
    colorspaces = config.get("supported_colorspaces")
    if (
        not isinstance(colorspaces, list)
        or not colorspaces
        or any(space not in ALLOWED_COLORSPACES for space in colorspaces)
    ):
        problems.append(f"supported_colorspaces={colorspaces!r}: niepusta lista z {list(ALLOWED_COLORSPACES)}")
    for flag in ("is_blind", "requires_gpu"):
        if not isinstance(config.get(flag), bool):
            problems.append(f"{flag}={config.get(flag)!r}: wymagana wartość bool")
    for text_key in ("name", "summary"):
        if not is_nonempty_text(config.get(text_key)):
            problems.append(f"{text_key}={config.get(text_key)!r}: wymagany niepusty napis")
    problems.extend(f"source: {problem}" for problem in source_problems(config.get("source")))
    return problems


def is_nonempty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def source_problems(source: Any) -> list[str]:
    """Naruszenia słownika źródła naukowego PLUGIN_CONFIG['source']."""
    if not isinstance(source, dict):
        return [f"wymagany słownik z kluczami {list(SOURCE_TEXT_KEYS)}, authors, year"]
    problems = [f"{key}: wymagany niepusty napis" for key in SOURCE_TEXT_KEYS if not is_nonempty_text(source.get(key))]
    authors = source.get("authors")
    if not isinstance(authors, list) or not authors or not all(is_nonempty_text(author) for author in authors):
        problems.append(f"authors={authors!r}: wymagana niepusta lista niepustych napisów")
    year = source.get("year")
    if not isinstance(year, int) or isinstance(year, bool):
        problems.append(f"year={year!r}: wymagana liczba całkowita")
    if "note" in source and not is_nonempty_text(source["note"]):
        problems.append(f"note={source['note']!r}: wymagany niepusty napis")
    return problems


def init_signature_problems(plugin_class: type, schema: dict[str, Any]) -> list[str]:
    """Porównuje argumenty __init__() z zadeklarowanymi params."""
    signature = inspect.signature(plugin_class.__init__)
    arguments = {name: p for name, p in signature.parameters.items() if name != "self"}
    problems: list[str] = []
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in arguments.values()):
        problems.append("__init__() zawiera **kwargs")
    named = {n: p for n, p in arguments.items() if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}
    for name in sorted(set(named) - set(schema)):
        problems.append(f"argument {name} nie jest zadeklarowany w params")
    for name in sorted(set(schema) - set(named)):
        problems.append(f"param {name} nie jest argumentem __init__()")
    for name in sorted(set(schema) & set(named)):
        declared = schema[name].get("default") if isinstance(schema[name], dict) else None
        if named[name].default != declared:
            problems.append(f"{name}: default w __init__()={named[name].default!r}, w params={declared!r}")
    return problems


def accepts_reference_image(plugin_class: type) -> bool:
    parameter = inspect.signature(plugin_class.extract).parameters.get("reference_image")
    return parameter is not None and parameter.default is None


def parse_param_overrides(raw_overrides: list[str], plugin_info: engine.PluginInfo) -> dict[str, Any]:
    """Zamienia argumenty NAZWA=WARTOSC na nadpisania rzutowane i walidowane przez ``engine.resolve_plugin_params``.

    Typy, flagi logiczne (``true``/``false``), skończoność liczb, ``min``/``max`` i ``choices``
    sprawdza ta sama logika co w GUI i CLI.

    Raises:
        KeyError: Parametr nieobecny w ``PLUGIN_CONFIG["params"]``.
        ValueError: Argument bez ``=`` albo wartość niezgodna z deklaracją parametru.
    """
    raw_values: dict[str, str] = {}
    for raw in raw_overrides:
        name, separator, value = raw.partition(PARAM_ASSIGNMENT)
        if not separator:
            raise ValueError(f"Oczekiwano NAZWA=WARTOSC, otrzymano: {raw!r}")
        raw_values[name] = value
    resolved = engine.resolve_plugin_params(plugin_info, raw_values)
    return {name: resolved[name] for name in raw_values}


def plugin_info_for(plugin_path: Path, config: dict[str, Any], plugin_class: type[BasePlugin]) -> engine.PluginInfo:
    """Opis wtyczki w postaci silnika (klucz z nazwy pliku) dla wspólnej walidacji ``params``."""
    key = plugin_path.name.removesuffix(engine.PLUGIN_FILE_SUFFIX)
    return engine.PluginInfo(key=key, path=str(plugin_path), config=config, plugin_class=plugin_class)


def check_declarations(
    report: VerificationReport, config: dict[str, Any], plugin_class: type, profile: PayloadProfile
) -> bool:
    """Kontrole statyczne: metadane, params, sygnatury i spójność profili z pojemnością."""
    schema: dict[str, Any] = config.get("params", {})
    supported_profiles = config.get("supported_profiles", [])
    capacity = int(config.get("max_capacity_bits", 0))

    value_problems = config_value_problems(config)
    report.check(
        "Dozwolone wartości name, summary, source, domain, supported_colorspaces, is_blind, requires_gpu",
        not value_problems,
        "; ".join(value_problems),
    )
    report.check(
        f"Profil {profile.config_name} wspierany",
        profile.config_name in supported_profiles,
        f"deklarowane: {supported_profiles}",
    )
    oversized = [
        name for name in supported_profiles
        if name in PROFILES_BY_CONFIG_NAME and PROFILES_BY_CONFIG_NAME[name].length > capacity
    ]
    report.check(
        "Deklarowane profile mieszczą się w max_capacity_bits",
        not oversized,
        f"max_capacity_bits={capacity}" + (f", za duże: {oversized}" if oversized else ""),
    )
    schema_problems = params_schema_problems(schema)
    report.check("Schemat PLUGIN_CONFIG['params']", not schema_problems, "; ".join(schema_problems))
    init_problems = init_signature_problems(plugin_class, schema)
    report.check("__init__() zgodny z params", not init_problems, "; ".join(init_problems))
    return report.check(
        "extract() przyjmuje reference_image=None",
        accepts_reference_image(plugin_class),
    ) and not schema_problems and not value_problems


def verify_plugin(args: argparse.Namespace) -> VerificationReport:
    report = VerificationReport()
    profile = PROFILES[args.profile]

    module = load_plugin_module(args.plugin)
    config: dict[str, Any] = getattr(module, "PLUGIN_CONFIG", None) or {}
    plugin_class = getattr(module, "WatermarkPlugin", None)
    report.check("PLUGIN_CONFIG zdefiniowany", bool(config))
    if not report.check(
        "Klasa WatermarkPlugin dziedziczy po BasePlugin",
        isinstance(plugin_class, type) and issubclass(plugin_class, BasePlugin),
    ):
        return report
    if not check_declarations(report, config, plugin_class, profile):
        return report

    overrides = parse_param_overrides(args.param, plugin_info_for(args.plugin, config, plugin_class))
    is_blind = bool(config.get("is_blind", True))

    cover_rgb = load_image(args.image)
    payload_bits = build_payload_bits(args.logo, profile)
    bridge = uses_luminance_bridge(config)
    plugin_input = split_luminance(cover_rgb)[0] if bridge else cover_rgb
    pristine_input = plugin_input.copy()
    reference_image = None if is_blind else pristine_input.copy()

    plugin = plugin_class(**overrides)
    watermarked, embed_ms = timed(lambda: plugin.embed(plugin_input, payload_bits))
    report.check("embed() nie modyfikuje wejścia in-place", np.array_equal(plugin_input, pristine_input))
    embed_contract_ok = report.check(
        "embed() zwraca uint8 o kształcie wejścia",
        isinstance(watermarked, np.ndarray)
        and watermarked.dtype == np.uint8
        and watermarked.shape == plugin_input.shape,
        f"otrzymano {describe_array(watermarked)}",
    )
    if not embed_contract_ok:
        return report

    extracted, extract_ms = timed(
        lambda: plugin.extract(watermarked, expected_length=profile.length, reference_image=reference_image)
    )
    extract_contract_ok = report.check(
        f"extract() zwraca uint8 {{0,1}} o kształcie ({profile.length},)",
        isinstance(extracted, np.ndarray)
        and extracted.dtype == np.uint8
        and extracted.shape == (profile.length,)
        and bool(np.isin(extracted, (0, 1)).all()),
        f"otrzymano {describe_array(extracted)}",
    )

    fresh_plugin = plugin_class(**overrides)
    report.check(
        "Determinizm embed()",
        np.array_equal(watermarked, fresh_plugin.embed(plugin_input.copy(), payload_bits)),
    )
    if extract_contract_ok:
        report.check(
            "Ekstrakcja bez stanu z embed() (nowa instancja daje te same bity)",
            np.array_equal(
                extracted,
                fresh_plugin.extract(watermarked.copy(), expected_length=profile.length, reference_image=reference_image),
            ),
        )
        if is_blind:
            report.check(
                "Wtyczka ślepa ignoruje reference_image",
                np.array_equal(
                    extracted,
                    fresh_plugin.extract(watermarked.copy(), expected_length=profile.length, reference_image=pristine_input.copy()),
                ),
            )
        else:
            raised, detail = raises_value_error_without_reference(fresh_plugin, watermarked, profile.length)
            report.check("Wtyczka nieślepa zgłasza ValueError przy reference_image=None", raised, detail)

    watermarked_rgb = replace_luminance(cover_rgb, watermarked) if bridge else watermarked
    psnr_rgb = metrics.psnr(cover_rgb, watermarked_rgb)
    ssim_rgb = metrics.ssim(cover_rgb, watermarked_rgb)
    if args.psnr_range is not None:
        psnr_min, psnr_max = args.psnr_range
        report.check(f"SSIM (RGB) >= {metrics.SSIM_MIN}", ssim_rgb >= metrics.SSIM_MIN, f"SSIM={ssim_rgb:.4f}")
        report.check(
            f"PSNR (RGB) w [{psnr_min:g}, {psnr_max:g}] dB",
            psnr_min <= psnr_rgb <= psnr_max,
            f"PSNR={psnr_rgb:.2f} dB",
        )

    report.metric("Profil", f"{profile.config_name} ({profile.length} bitów)")
    report.metric("Przestrzeń wtyczki", "Y z YCbCr" if bridge else "RGB")
    report.metric("Ekstrakcja", "ślepa" if is_blind else "nieślepa (z reference_image)")
    report.metric("Nadpisane params", ", ".join(f"{k}={v}" for k, v in overrides.items()) or "brak")
    report.metric("PSNR (RGB) [dB]", f"{psnr_rgb:.2f}")
    report.metric("SSIM (RGB)", f"{ssim_rgb:.4f}")
    if bridge:
        report.metric("PSNR (Y) [dB]", f"{luminance_psnr(plugin_input, watermarked):.2f}")
    report.metric("Czas embed() [ms]", f"{embed_ms:.1f}")
    report.metric("Czas extract() [ms]", f"{extract_ms:.1f}")

    if extract_contract_ok:
        evaluated_bits = min(profile.length, int(plugin.effective_capacity_bits()))
        ber = metrics.ber(payload_bits[:evaluated_bits], extracted[:evaluated_bits])
        report.metric("BER (bez ataku)", f"{ber:.6f} na {evaluated_bits} bitach")
        report.check(f"BER <= {args.max_ber}", ber <= args.max_ber, f"BER={ber:.6f}")
        ncc = metrics.ncc(payload_bits[:evaluated_bits], extracted[:evaluated_bits])
        report.metric("NCC (bez ataku)", f"{ncc:.6f}")
        report.metric(
            "BER po RGB (Y' -> RGB -> Y)",
            rgb_path_ber(fresh_plugin, watermarked_rgb, payload_bits, evaluated_bits, profile.length, reference_image)
            if bridge
            else "n/d (wtyczka RGB, brak pomostu YCbCr)",
        )

    return report


def raises_value_error_without_reference(
    plugin: Any, watermarked: np.ndarray, expected_length: int
) -> tuple[bool, str]:
    """Sprawdza, czy wtyczka nieślepa odrzuca brak obrazu referencyjnego wyjątkiem ValueError."""
    try:
        plugin.extract(watermarked.copy(), expected_length=expected_length, reference_image=None)
    except ValueError as error:
        return True, f"komunikat: {error}"
    except Exception as error:
        return False, f"zgłoszono {type(error).__name__} zamiast ValueError"
    return False, "extract() zakończył się bez wyjątku"


def rgb_path_ber(
    plugin: Any,
    watermarked_rgb: np.ndarray,
    payload_bits: np.ndarray,
    evaluated_bits: int,
    expected_length: int,
    reference_image: np.ndarray | None,
) -> str:
    """BER po ścieżce aplikacji: scalenie Y' do RGB uint8, ponowne rozdzielenie Y i ekstrakcja."""
    y_after_rgb, _ = split_luminance(watermarked_rgb)
    extracted = plugin.extract(y_after_rgb, expected_length=expected_length, reference_image=reference_image)
    ber = metrics.ber(payload_bits[:evaluated_bits], np.asarray(extracted)[:evaluated_bits])
    return f"{ber:.6f} na {evaluated_bits} bitach"


def use_utf8_console_streams() -> None:
    """Windows koduje przekierowane wyjście w cp1252, co wywraca polskie znaki raportu."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    use_utf8_console_streams()
    args = parse_args(argv)
    report = verify_plugin(args)
    print(f"Wtyczka: {args.plugin}")
    print(report.render())
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
