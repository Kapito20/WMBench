"""Interfejs wiersza poleceń WATERapp (Typer + Rich).

Komendy obejmują etapy potoku (także na pliku własnym), sloty sesji, import plików i raport PDF;
każda ma odpowiednik w zakładce GUI. Każda komenda to
jedno wywołanie ``core.engine``, ``core.storage_mgr`` lub ``core.report_mgr`` oraz prezentacja wyniku w tabelach Rich;
obliczenia wykonuje wyłącznie ``core``.

Uruchomienie z korzenia repozytorium: ``python -m cli.cli_app <komenda>``.

Składnia opcji:
    ``--plugin dct`` lub ``--plugin dct:quant_scale=1.0,inny=2`` (klucz albo ścieżka
    wtyczki, opcjonalnie nadpisane hiperparametry z ``PLUGIN_CONFIG["params"]``).
    ``--attack jpeg:quality=50`` lub kaskada ``--attack jpeg:quality=50+gaussian_noise:sigma=5``.
    ``attack --file`` i ``extract --file`` przetwarzają plik własny bez zmiany sesji
    i zapisują wynik do folderu ``--output``.
    ``logo <plik> --profile A [--threshold 200] [--invert]`` zapisuje logo czarno-białe
    w rozmiarze profilu do ``workspace/payloads/``.
    ``import --plugin <plik>_plugin.py`` uruchamia ``test_plugin.py`` i po zaliczeniu kopiuje
    wtyczkę do ``workspace/plugins/``; ``plugins --remove <klucz>`` usuwa wtyczkę użytkownika.
    ``fpr <folder> --plugin …`` to plan analizy FPR na obrazach nieznakowanych (nowa analiza,
    ``fpr_results.csv``), a ``benchmark <folder> … --fpr`` wykonuje go na nośnikach benchmarku
    (zestawienie ``TPR@FPR``). ``report --session <sesja 1> --compare <sesja 2>`` zestawia wyniki
    dwóch sesji o tym samym zbiorze obrazów (np. Profil A vs B) bez uruchamiania silnika.
    ``--payload signature --text "<tekst>" [--signature-bits 64]`` w ``embed``, ``run``, ``benchmark``
    i ``fpr`` osadza skrót SHA3 tekstu z głosowaniem większościowym (``signature_results.csv``),
    a ``extract --file … --text "<tekst>"`` weryfikuje podpis w pliku własnym.
"""

import codecs
import io
import sys
from enum import StrEnum
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TaskID, TextColumn, TimeElapsedColumn
from rich.table import Table

from core import attack_mgr, engine, image_mgr, metrics, payload_mgr, report_mgr, storage_mgr
from core.metrics import METRIC_DECIMALS

REGION_SEPARATOR: str = ","
REGION_FIELDS: tuple[str, ...] = ("x", "y", "width", "height")
REGION_HELP: str = (
    "Obszar obrazu pierwotnego x,y,width,height w pikselach (np. 100,50,600,500), sprowadzany do 512x512 "
    "regułą 512 jak fragment w ataku cropping; bez opcji – kadr środkowy całego obrazu. Tylko dla jednego "
    "pliku obrazu."
)

RESULT_DISPLAY_COLUMNS: tuple[str, ...] = (
    "image",
    "plugin",
    "params",
    "attack",
    "attack_params",
    "capacity_bits",
    "psnr",
    "ssim",
    "attack_psnr",
    "attack_ssim",
    "ber",
    "ncc",
    "passed",
)
MISSING_VALUE: str = report_mgr.MISSING_VALUE

USER_INPUT_ERRORS: tuple[type[Exception], ...] = (
    ValueError,
    KeyError,
    FileNotFoundError,
    FileExistsError,
    TypeError,
)

ProfileName = StrEnum("ProfileName", {name: name for name in sorted(payload_mgr.PROFILES)})
PayloadMode = StrEnum("PayloadMode", {mode: mode for mode in engine.PAYLOAD_MODES})
PresetPayloadMode = StrEnum("PresetPayloadMode", {mode: mode for mode in storage_mgr.PRESET_PAYLOAD_MODES})
SignatureLength = StrEnum("SignatureLength", {f"L{length}": str(length) for length in payload_mgr.SIGNATURE_LENGTHS})
DEFAULT_SIGNATURE_LENGTH = SignatureLength(str(payload_mgr.DEFAULT_SIGNATURE_BITS))
PresetPlan = StrEnum("PresetPlan", {plan: plan for plan in storage_mgr.PRESET_PLANS})
DEFAULT_PROFILE = ProfileName(engine.DEFAULT_PROFILE)

PLUGIN_HELP = (
    "Wtyczka: klucz (dct) lub ścieżka, opcjonalnie z parametrami: dct:quant_scale=1.0. "
    "Zakres start..stop..step daje gałąź na wartość: dct:quant_scale=0.5..1.5..0.25. Opcja powtarzalna."
)
ATTACK_HELP = (
    "Atak lub kaskada: jpeg:quality=50, jpeg:quality=50+gaussian_noise:sigma=5. "
    "Zakres start..stop..step daje kaskadę na wartość: jpeg:quality=30..90..20, rotation:angle=-10..10..5. "
    "Opcja powtarzalna. "
    f"Ataki: {', '.join(attack_mgr.attack_names())}."
)
PROFILE_HELP = "Profil ładunku: A = 1024 bity (logo 32x32), B = 4096 bitów (logo 64x64)."
PAYLOAD_HELP = (
    "Źródło ładunku: logo (plik --logo), random (ziarno --seed) albo signature "
    "(skrót SHA3 tekstu --text powtórzony na nośniku profilu i dekodowany głosowaniem większościowym)."
)
PRESET_PAYLOAD_HELP = (
    "Źródło ładunku: logo (plik --logo), random (ziarno --seed) albo signature (tekst --text, długość --signature-bits)."
)
TEXT_HELP = (
    f"Treść podpisu trybu signature (niepusta, do {payload_mgr.SIGNATURE_TEXT_MAX_CHARS} znaków; białe znaki "
    "na brzegach obcinane, normalizacja Unicode NFC przed SHA3-256)."
)
SIGNATURE_BITS_HELP = "Długość podpisu L w bitach (pierwsze L bitów SHA3-256); liczba kopii r = długość profilu / L."
FILE_TEXT_HELP = "Tekst deklarowany dla --file: weryfikacja podpisu głosowaniem większościowym (wyklucza --logo)."
LOGO_HELP = "Plik logo dla trybu logo (domyślnie src/logo.png)."
SEED_HELP = "Ziarno trybu random."
OUTPUT_HELP = "Folder wyjściowy wyniku dla --file (spoza workspace/current/)."
THRESHOLD_HELP = "Stały próg 0..254 (piksel jaśniejszy jest biały); bez opcji – próg Otsu."
PREVIEW_GLYPHS: dict[tuple[bool, bool], str] = {
    (False, False): " ",
    (True, False): "▀",
    (False, True): "▄",
    (True, True): "█",
}
SLOT_HELP = "Slot sesji: current, previous albo nazwa sesji z workspace/saved/."
COMPARE_HELP = (
    "Druga sesja (slot) do zestawienia z --session o tym samym zbiorze obrazów, np. Profil A vs B: pojemność, "
    "PSNR i BER obu sesji obok siebie z różnicą (zamiast raportu zbiorczego)."
)
FPR_OPTION_HELP: str = (
    "Po benchmarku plan analizy FPR na nieznakowanych nośnikach 0_cover/ tej samej sesji: fpr_results.csv "
    "i zestawienie TPR@FPR."
)
IMPORT_FILES_HELP: str = (
    "Pliki obrazów z dysku albo jeden folder obrazów (kopia do workspace/uploads/<nazwa>/ jako zbiór analizy "
    "zbiorczej; podfoldery pomijane). Z --plugin: pliki <klucz>_plugin.py."
)
PLUGIN_GUIDE: str = "szablonu plugins/plugin_template.py i kontraktu plugins/base_plugin.py"
PLUGIN_IMPORT_HELP: str = (
    "Pliki wtyczek <klucz>_plugin.py przygotowane według "
    f"{PLUGIN_GUIDE}: testy test_plugin.py w osobnym procesie, po zaliczeniu kopia do workspace/plugins/."
)
PLUGIN_ORIGIN_BUILTIN: str = "bazowa"
PLUGIN_ORIGIN_USER: str = "użytkownika"

app = typer.Typer(
    name="waterapp",
    help="WMBench-ET: osadzanie, ataki, ekstrakcja i ocena cyfrowych znaków wodnych.",
    no_args_is_help=True,
    add_completion=False,
)
session_app = typer.Typer(help="Sesja robocza workspace/current/ i sesje zapisane w workspace/saved/.", no_args_is_help=True)
app.add_typer(session_app, name="session")
preset_app = typer.Typer(help="Presety analizy zapisane w workspace/presets/.", no_args_is_help=True)
app.add_typer(preset_app, name="preset")

console = Console()


@app.command("plugins")
def list_plugins(
    remove: Annotated[
        str | None,
        typer.Option("--remove", help="Usuń wtyczkę użytkownika o tym kluczu z workspace/plugins/ (plik źródłowy zostaje)."),
    ] = None,
) -> None:
    """Lista wykrytych wtyczek (bazowych i użytkownika) z deklaracjami PLUGIN_CONFIG."""
    if remove is not None:
        with _user_errors():
            removed = engine.remove_plugin(remove)
        console.print(f"Usunięto wtyczkę użytkownika {remove!r}: {removed}")
        return
    with _user_errors():
        discovered = engine.discover_plugins()
    table = Table(title="Wtyczki", show_lines=True)
    columns = ("klucz", "nazwa", "źródło", "ścieżka", "domena", "przestrzeń", "profile", "pojemność [bit]", "ślepa", "params")
    for column in columns:
        table.add_column(column)
    for key, info in discovered.items():
        config = info.config
        table.add_row(
            key,
            info.display_name,
            PLUGIN_ORIGIN_USER if info.user else PLUGIN_ORIGIN_BUILTIN,
            info.path,
            str(config["domain"]),
            ", ".join(config["supported_colorspaces"]),
            ", ".join(config["supported_profiles"]),
            str(info.max_capacity_bits),
            _yes_no(info.is_blind),
            engine.format_spec_params(info.default_params()),
        )
    console.print(table)
    if not discovered:
        console.print("[yellow]Nie wykryto żadnej wtyczki; szczegóły w workspace/logs/app_errors.jsonl.[/yellow]")


@app.command("embed")
def embed_command(
    source: Annotated[Path, typer.Argument(help="Obraz albo folder obrazów.")],
    plugins: Annotated[list[str], typer.Option("--plugin", "-p", help=PLUGIN_HELP)],
    profile: Annotated[ProfileName, typer.Option("--profile", help=PROFILE_HELP)] = DEFAULT_PROFILE,
    payload: Annotated[PayloadMode, typer.Option("--payload", help=PAYLOAD_HELP)] = PayloadMode(engine.PAYLOAD_LOGO),
    logo: Annotated[Path | None, typer.Option("--logo", help=LOGO_HELP)] = None,
    seed: Annotated[int, typer.Option("--seed", help=SEED_HELP)] = payload_mgr.DEFAULT_RANDOM_SEED,
    text: Annotated[str | None, typer.Option("--text", help=TEXT_HELP)] = None,
    signature_bits: Annotated[
        SignatureLength, typer.Option("--signature-bits", help=SIGNATURE_BITS_HELP)
    ] = DEFAULT_SIGNATURE_LENGTH,
) -> None:
    """Etap embed: nowa analiza w workspace/current/ (0_cover/, 1_embedded/, manifest.json)."""
    _require_signature_text(payload, text)
    with _user_errors(), _progress_bar("embed") as on_progress:
        report = engine.embed(
            source,
            [engine.parse_plugin_spec(option) for option in plugins],
            profile=profile.value,
            payload_mode=payload.value,
            logo=logo,
            seed=seed,
            on_progress=on_progress,
            text=text,
            signature_bits=int(signature_bits.value),
        )
    _print_stage_outputs(report)
    _finish(report.errors)


@app.command("attack")
def attack_command(
    attacks: Annotated[list[str], typer.Option("--attack", "-a", help=ATTACK_HELP)],
    file: Annotated[Path | None, typer.Option("--file", help="Plik własny; wymaga --output, nie zmienia sesji.")] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help=OUTPUT_HELP)] = None,
) -> None:
    """Etap attack: każdy obraz z 1_embedded/ bieżącej sesji × każdy atak → 2_attacked/.

    Z opcją --file: atak na pliku własnym jako funkcja – wynik w folderze --output,
    bez results.csv i bez zmiany workspace/current/.
    """
    if file is None:
        if output is not None:
            raise typer.BadParameter("Opcja --output dotyczy wyłącznie ataku na pliku --file.")
        with _user_errors(), _progress_bar("attack") as on_progress:
            report = engine.attack(attacks, on_progress=on_progress)
        _print_stage_outputs(report)
        _finish(report.errors)
        return

    if output is None:
        raise typer.BadParameter("Atak na pliku --file wymaga opcji --output.")
    with _user_errors():
        report = engine.attack_file(file, attacks, output)
    _print_file_outputs(report.outputs)
    _finish(report.errors)


@app.command("extract")
def extract_command(
    file: Annotated[Path | None, typer.Option("--file", help="Plik własny; wymaga --plugin i --output, nie zmienia sesji.")] = None,
    plugin: Annotated[str | None, typer.Option("--plugin", "-p", help="Wtyczka dla --file (składnia jak w embed).")] = None,
    profile: Annotated[ProfileName, typer.Option("--profile", help=PROFILE_HELP)] = DEFAULT_PROFILE,
    logo: Annotated[Path | None, typer.Option("--logo", help="Logo wzorcowe dla --file (opcjonalne; tylko BER i NCC).")] = None,
    cover: Annotated[Path | None, typer.Option("--cover", help="Oryginalny nośnik dla wtyczki nieślepej (--file).")] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help=OUTPUT_HELP)] = None,
    text: Annotated[str | None, typer.Option("--text", help=FILE_TEXT_HELP)] = None,
    signature_bits: Annotated[
        SignatureLength, typer.Option("--signature-bits", help=SIGNATURE_BITS_HELP)
    ] = DEFAULT_SIGNATURE_LENGTH,
) -> None:
    """Etap extract z oceną: 1_embedded/ (none) i 2_attacked/ → 3_extracted/ i results.csv.

    Z opcją --file: odczyt znaku z pliku własnego jako funkcja – odzyskany znak w folderze
    --output, BER i NCC tylko z --logo, bez results.csv i bez zmiany workspace/current/.
    Z --text odczyt pliku jest weryfikacją podpisu (skrót oczekiwany i odczytany, HD/L, τ_L, werdykt).
    """
    if file is None:
        if any(option is not None for option in (plugin, logo, cover, output, text)):
            raise typer.BadParameter(
                "Opcje --plugin, --logo, --cover, --output i --text dotyczą wyłącznie ekstrakcji z --file."
            )
        with _user_errors(), _pipeline_progress("extract") as (on_progress, on_evaluate_progress):
            report = engine.extract(on_progress=on_progress, on_evaluate_progress=on_evaluate_progress)
        _print_results(report.results)
        _print_results_location()
        _print_signature_location(report.signature_results)
        _finish(report.errors)
        return

    if plugin is None or output is None:
        raise typer.BadParameter("Ekstrakcja z --file wymaga opcji --plugin i --output.")
    if logo is not None and text is not None:
        raise typer.BadParameter("Opcje --logo i --text wykluczają się: podaj logo wzorcowe albo tekst podpisu.")
    with _user_errors():
        extraction = engine.extract_file(
            file,
            engine.parse_plugin_spec(plugin),
            profile.value,
            logo,
            cover,
            output,
            text=text,
            signature_bits=int(signature_bits.value),
        )
    _print_file_extraction(file, extraction)


@app.command("run")
def run_command(
    image: Annotated[Path, typer.Argument(help="Pojedynczy obraz.")],
    plugins: Annotated[list[str], typer.Option("--plugin", "-p", help=PLUGIN_HELP)],
    attacks: Annotated[list[str] | None, typer.Option("--attack", "-a", help=ATTACK_HELP)] = None,
    profile: Annotated[ProfileName, typer.Option("--profile", help=PROFILE_HELP)] = DEFAULT_PROFILE,
    payload: Annotated[PayloadMode, typer.Option("--payload", help=PAYLOAD_HELP)] = PayloadMode(engine.PAYLOAD_LOGO),
    logo: Annotated[Path | None, typer.Option("--logo", help=LOGO_HELP)] = None,
    seed: Annotated[int, typer.Option("--seed", help=SEED_HELP)] = payload_mgr.DEFAULT_RANDOM_SEED,
    text: Annotated[str | None, typer.Option("--text", help=TEXT_HELP)] = None,
    signature_bits: Annotated[
        SignatureLength, typer.Option("--signature-bits", help=SIGNATURE_BITS_HELP)
    ] = DEFAULT_SIGNATURE_LENGTH,
) -> None:
    """Analiza pojedyncza: embed → attack → extract (z oceną) dla jednego obrazu."""
    _require_signature_text(payload, text)
    with _user_errors(), console.status("Potok embed → attack → extract → obliczanie metryk…"):
        report = engine.run(
            image,
            [engine.parse_plugin_spec(option) for option in plugins],
            attacks or [],
            profile=profile.value,
            payload_mode=payload.value,
            logo=logo,
            seed=seed,
            text=text,
            signature_bits=int(signature_bits.value),
        )
    _print_results(report.results)
    _print_results_location()
    _print_signature_location(report.signature_results)
    _finish(report.errors)


@app.command("benchmark")
def benchmark_command(
    folder: Annotated[Path, typer.Argument(help="Folder obrazów.")],
    plugins: Annotated[list[str], typer.Option("--plugin", "-p", help=PLUGIN_HELP)],
    attacks: Annotated[list[str] | None, typer.Option("--attack", "-a", help=ATTACK_HELP)] = None,
    profile: Annotated[ProfileName, typer.Option("--profile", help=PROFILE_HELP)] = DEFAULT_PROFILE,
    payload: Annotated[PayloadMode, typer.Option("--payload", help=PAYLOAD_HELP)] = PayloadMode(engine.PAYLOAD_RANDOM),
    logo: Annotated[Path | None, typer.Option("--logo", help=LOGO_HELP)] = None,
    seed: Annotated[int, typer.Option("--seed", help=SEED_HELP)] = payload_mgr.DEFAULT_RANDOM_SEED,
    fpr: Annotated[bool, typer.Option("--fpr", help=FPR_OPTION_HELP)] = False,
    text: Annotated[str | None, typer.Option("--text", help=TEXT_HELP)] = None,
    signature_bits: Annotated[
        SignatureLength, typer.Option("--signature-bits", help=SIGNATURE_BITS_HELP)
    ] = DEFAULT_SIGNATURE_LENGTH,
) -> None:
    """Analiza statystyczna: folder obrazów × wtyczki × ataki, z raportem zbiorczym (z --fpr także plan FPR)."""
    _require_signature_text(payload, text)
    with _user_errors(), _pipeline_progress("benchmark") as (on_progress, on_evaluate_progress):
        report = engine.benchmark(
            folder,
            [engine.parse_plugin_spec(option) for option in plugins],
            attacks or [],
            profile=profile.value,
            payload_mode=payload.value,
            logo=logo,
            seed=seed,
            on_progress=on_progress,
            fpr=fpr,
            on_evaluate_progress=on_evaluate_progress,
            text=text,
            signature_bits=int(signature_bits.value),
        )
    if not report.results.empty:
        _print_summary(metrics.summarize_results(report.results), "Raport zbiorczy (benchmark)")
    _print_results_location()
    if report.fpr_results is not None:
        _print_fpr_tables(report.fpr_results, report.results, "Plan FPR (benchmark --fpr)")
        _print_fpr_location()
    _print_signature_location(report.signature_results)
    _finish(report.errors)


@app.command("fpr")
def fpr_command(
    folder: Annotated[Path, typer.Argument(help="Folder obrazów nieznakowanych.")],
    plugins: Annotated[list[str], typer.Option("--plugin", "-p", help=PLUGIN_HELP)],
    profile: Annotated[ProfileName, typer.Option("--profile", help=PROFILE_HELP)] = DEFAULT_PROFILE,
    payload: Annotated[PayloadMode, typer.Option("--payload", help=PAYLOAD_HELP)] = PayloadMode(engine.PAYLOAD_RANDOM),
    logo: Annotated[Path | None, typer.Option("--logo", help=LOGO_HELP)] = None,
    seed: Annotated[int, typer.Option("--seed", help=SEED_HELP)] = payload_mgr.DEFAULT_RANDOM_SEED,
    text: Annotated[str | None, typer.Option("--text", help=TEXT_HELP)] = None,
    signature_bits: Annotated[
        SignatureLength, typer.Option("--signature-bits", help=SIGNATURE_BITS_HELP)
    ] = DEFAULT_SIGNATURE_LENGTH,
) -> None:
    """Plan analizy FPR: odczyt ładunku z nieznakowanych obrazów folderu (nowa analiza, fpr_results.csv)."""
    _require_signature_text(payload, text)
    with _user_errors(), _progress_bar("fpr") as on_progress:
        report = engine.evaluate_fpr(
            folder,
            [engine.parse_plugin_spec(option) for option in plugins],
            profile=profile.value,
            payload_mode=payload.value,
            logo=logo,
            seed=seed,
            on_progress=on_progress,
            text=text,
            signature_bits=int(signature_bits.value),
        )
    if report.fpr_results is not None:
        _print_fpr_tables(report.fpr_results, None, "Plan FPR")
    _print_fpr_location()
    _print_signature_location(report.signature_results)
    _finish(report.errors)


@app.command("report")
def report_command(
    session: Annotated[
        str | None, typer.Option("--session", "-s", help=f"{SLOT_HELP} Domyślnie current.")
    ] = None,
    pdf: Annotated[Path | None, typer.Option("--pdf", help="Zapisz raport PDF sesji do pliku (np. raport.pdf).")] = None,
    compare: Annotated[str | None, typer.Option("--compare", "-c", help=COMPARE_HELP)] = None,
) -> None:
    """Raport zbiorczy z results.csv (średnia, odchylenie, 95% CI i n w grupach) i tabele planu FPR; opcjonalnie raport PDF.

    Sesja bez results.csv, ale z fpr_results.csv (plan FPR), pokazuje wyłącznie tabele FPR. Z --compare
    komenda pokazuje zestawienie dwóch sesji (report_mgr.compare_sessions) zamiast raportu zbiorczego.
    """
    slot = session or storage_mgr.CURRENT_DIR_NAME
    if compare is not None:
        _print_comparison(slot, compare)
        if pdf is None:
            return
    with _user_errors():
        session_dir = _existing_slot(slot)
        compare_dir = _existing_slot(compare) if compare is not None else None
        has_fpr = storage_mgr.fpr_results_path(session_dir).is_file()
        results = None
        if compare_dir is None and (storage_mgr.results_path(session_dir).is_file() or not has_fpr):
            results = storage_mgr.read_results(session_dir)
        fpr_results = storage_mgr.read_fpr_results(session_dir) if (compare_dir is None and has_fpr) else None
        manifest = storage_mgr.read_manifest(session_dir) if storage_mgr.manifest_path(session_dir).is_file() else None
        signature_results = storage_mgr.read_signature_results(session_dir) if compare_dir is None else None
    if manifest is not None and compare is None:
        console.print(f"Sesja {slot} · ładunek {_payload_label(manifest)}", highlight=False)
    if results is not None and compare is None:
        _print_summary(metrics.summarize_results(results), f"Raport zbiorczy: {slot}")
    if signature_results is not None and not signature_results.empty:
        _print_signature_summary(signature_results, f"Weryfikacja podpisu: {slot}")
    if fpr_results is not None and compare is None:
        _print_fpr_tables(fpr_results, results, f"Plan FPR: {slot}")
    if pdf is None:
        return
    with _user_errors(), console.status("Raport PDF…"):
        document = report_mgr.export_pdf(
            session_dir,
            heatmap_colorscale=report_mgr.DEFAULT_HEATMAP_COLORSCALE,
            compare_session=compare_dir,
        )
        pdf.parent.mkdir(parents=True, exist_ok=True)
        pdf.write_bytes(document)
    console.print(f"Raport PDF: {pdf.resolve()} ({len(document) // 1024} KiB)")


@app.command("import")
def import_command(
    files: Annotated[list[Path], typer.Argument(help=IMPORT_FILES_HELP)],
    logo: Annotated[bool, typer.Option("--logo", help="Pliki logo: do workspace/payloads/ bez zmiany rozmiaru.")] = False,
    region: Annotated[str | None, typer.Option("--region", help=REGION_HELP)] = None,
    plugin: Annotated[bool, typer.Option("--plugin", help=PLUGIN_IMPORT_HELP)] = False,
) -> None:
    """Wczytuje pliki z dysku: obrazy do workspace/uploads/ (reguła 512x512), folder obrazów do workspace/uploads/<nazwa>/, logo do workspace/payloads/, wtyczki do workspace/plugins/."""
    if any(path.is_dir() for path in files):
        if len(files) != 1 or logo or region is not None or plugin:
            raise typer.BadParameter("Folder wczytuje się jako jedyny argument, bez --logo, --region i --plugin.")
        _import_folder(files[0])
        return
    if plugin:
        if logo or region is not None:
            raise typer.BadParameter("Opcja --plugin wyklucza --logo i --region.")
        _import_plugins(files)
        return
    regions = None
    if region is not None:
        if logo or len(files) != 1:
            raise typer.BadParameter("Opcja --region dotyczy wyłącznie jednego pliku obrazu (bez --logo).")
        regions = [_parse_region(region)]
    with _user_errors():
        imported = storage_mgr.import_files(files, logo=logo, regions=regions)
    table = Table(title=f"Wczytane pliki ({len(imported)})")
    for column in ("plik źródłowy", "zapisano", "operacja"):
        table.add_column(column)
    for item in imported:
        table.add_row(str(item.source), str(item.target), item.describe())
    console.print(table)


@app.command("logo")
def logo_command(
    source: Annotated[Path, typer.Argument(help="Plik logo z dysku (dowolny rozmiar, kolor lub skala szarości).")],
    profile: Annotated[ProfileName, typer.Option("--profile", help=PROFILE_HELP)] = DEFAULT_PROFILE,
    threshold: Annotated[int | None, typer.Option("--threshold", "-t", help=THRESHOLD_HELP)] = None,
    invert: Annotated[bool, typer.Option("--invert", help="Zamień czerń i biel.")] = False,
) -> None:
    """Przygotowuje logo czarno-białe 32x32 (A) lub 64x64 (B) w workspace/payloads/ z podglądem."""
    with _user_errors():
        prepared = storage_mgr.prepare_logo(
            source, payload_mgr.get_profile(profile.value), threshold=threshold, invert=invert
        )
    console.print(_logo_preview(prepared.logo.image), highlight=False)
    console.print(f"{prepared.describe()}\nZapisano: {prepared.target}")


@session_app.command("status")
def session_status() -> None:
    """Stan bieżącej sesji (manifest, etapy, wyniki) oraz slotów previous i saved."""
    with _user_errors():
        status = storage_mgr.current_status()
        slots = storage_mgr.session_slots()
    manifest = status["manifest"]
    if manifest is None:
        console.print("Bieżąca sesja jest pusta (brak manifest.json).")
    else:
        _print_manifest(manifest)
    stages = Table(title="Katalogi etapów")
    stages.add_column("etap")
    stages.add_column("pliki", justify="right")
    for stage, count in status["stages"].items():
        stages.add_row(stage, str(count))
    stages.add_row(storage_mgr.RESULTS_NAME, f"{status['result_rows']} wierszy")
    signature_results = storage_mgr.read_signature_results(storage_mgr.current_dir())
    if not signature_results.empty:
        stages.add_row(storage_mgr.SIGNATURE_RESULTS_NAME, f"{len(signature_results)} wierszy")
    console.print(stages)
    _print_slots(slots)


@session_app.command("restore")
def session_restore(
    slot: Annotated[str, typer.Argument(help="previous albo nazwa sesji z workspace/saved/.")],
) -> None:
    """Przywraca previous (zamiana z current) albo sesję zapisaną do workspace/current/."""
    with _user_errors():
        target = storage_mgr.restore_session(slot)
    console.print(f"[green]Przywrócono sesję {slot}:[/green] {target} (poprzednia bieżąca sesja: {storage_mgr.previous_dir()})")


@session_app.command("export")
def session_export(
    slot: Annotated[str, typer.Argument(help=SLOT_HELP)],
    output: Annotated[Path, typer.Option("--output", "-o", help="Folder docelowy eksportu.")],
    archive: Annotated[bool, typer.Option("--zip", help="Eksport jako archiwum <slot>.zip zamiast katalogu.")] = False,
) -> None:
    """Eksportuje slot sesji do wskazanego folderu jako katalog albo archiwum ZIP."""
    with _user_errors():
        target = storage_mgr.export_session(slot, output, archive=archive)
    console.print(f"[green]Wyeksportowano sesję {slot}:[/green] {target}")


@session_app.command("delete")
def session_delete(
    name: Annotated[str, typer.Argument(help="Nazwa sesji w workspace/saved/.")],
) -> None:
    """Usuwa sesję zapisaną workspace/saved/<nazwa>/."""
    with _user_errors():
        storage_mgr.delete_saved_session(name)
    console.print(f"[green]Usunięto zapisaną sesję:[/green] {name}")


@session_app.command("save")
def session_save(
    name: Annotated[str, typer.Argument(help="Nazwa sesji w workspace/saved/.")],
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Nadpisz istniejącą sesję o tej nazwie.")] = False,
) -> None:
    """Zapisuje bieżącą sesję jako workspace/saved/<nazwa>/."""
    with _user_errors():
        target = storage_mgr.save_session(name, overwrite=overwrite)
    console.print(f"[green]Zapisano sesję:[/green] {target}")


@session_app.command("clear")
def session_clear() -> None:
    """Przenosi bieżącą sesję do workspace/previous/ i zostawia pusty workspace/current/."""
    with _user_errors():
        moved = storage_mgr.clear_session()
    console.print(f"[green]Wyczyszczono:[/green] {storage_mgr.current_dir()}")
    if moved:
        console.print(f"Poprzednia sesja: {storage_mgr.previous_dir()} (session restore previous cofa czyszczenie)")


@session_app.command("list")
def session_list() -> None:
    """Lista sesji zapisanych w workspace/saved/."""
    with _user_errors():
        names = storage_mgr.list_saved_sessions()
    if not names:
        console.print("Brak zapisanych sesji.")
        return
    table = Table(title="Zapisane sesje")
    table.add_column("nazwa")
    for name in names:
        table.add_row(name)
    console.print(table)


@preset_app.command("list")
def preset_list() -> None:
    """Lista presetów analizy zapisanych w workspace/presets/."""
    with _user_errors():
        names = storage_mgr.list_presets()
    if not names:
        console.print("Brak presetów w workspace/presets/.")
        return
    table = Table(title="Presety analizy", show_lines=True)
    for column in ("nazwa", "plan", "profil", "nośnik", "algorytmy", "ataki", "opis"):
        table.add_column(
            column,
            justify="right" if column in ("algorytmy", "ataki") else "left",
            no_wrap=column in ("nazwa", "plan", "profil"),
        )
    for name in names:
        try:
            preset = storage_mgr.load_preset(name)
        except ValueError as error:
            table.add_row(name, "[red]błąd[/red]", MISSING_VALUE, MISSING_VALUE, "0", "0", str(error))
            continue
        attacks_text = str(len(preset["attacks"])) if preset["with_attacks"] else "wyłączone"
        table.add_row(
            name,
            preset["plan"],
            preset["profile"],
            preset["source"],
            str(len(preset["plugins"])),
            attacks_text,
            preset["description"] or MISSING_VALUE,
        )
    console.print(table)


@preset_app.command("save")
def preset_save(
    name: Annotated[str, typer.Argument(help="Nazwa presetu w workspace/presets/.")],
    plan: Annotated[PresetPlan, typer.Option("--plan", help="Plan analizy: single, compare, attack_sweep, plugin_sweep, fpr.")],
    source: Annotated[Path, typer.Option("--source", help="Obraz nośny (single) albo folder obrazów (plany zbiorcze).")],
    plugins: Annotated[list[str], typer.Option("--plugin", "-p", help=PLUGIN_HELP)],
    attacks: Annotated[list[str] | None, typer.Option("--attack", "-a", help=ATTACK_HELP)] = None,
    profile: Annotated[ProfileName, typer.Option("--profile", help=PROFILE_HELP)] = DEFAULT_PROFILE,
    payload: Annotated[
        PresetPayloadMode, typer.Option("--payload", help=PRESET_PAYLOAD_HELP)
    ] = PresetPayloadMode(engine.PAYLOAD_RANDOM),
    logo: Annotated[Path | None, typer.Option("--logo", help=LOGO_HELP)] = None,
    seed: Annotated[int, typer.Option("--seed", help=SEED_HELP)] = payload_mgr.DEFAULT_RANDOM_SEED,
    text: Annotated[str | None, typer.Option("--text", help=TEXT_HELP)] = None,
    signature_bits: Annotated[
        SignatureLength, typer.Option("--signature-bits", help=SIGNATURE_BITS_HELP)
    ] = DEFAULT_SIGNATURE_LENGTH,
    description: Annotated[str, typer.Option("--description", "-d", help="Krótki opis założeń presetu.")] = "",
    with_attacks: Annotated[
        bool | None,
        typer.Option("--with-attacks/--no-attacks", help="Dla planu fpr: dołącz benchmark z atakami (TPR@FPR)."),
    ] = None,
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Nadpisz istniejący preset o tej nazwie.")] = False,
) -> None:
    """Zapisuje konfigurację analizy jako plik workspace/presets/<nazwa>.json."""
    _require_signature_text(payload, text)
    with _user_errors():
        active_attacks = bool(attacks) if (plan == PresetPlan("fpr") and with_attacks is None) else (
            True if with_attacks is None else with_attacks
        )
        preset_plugins = _build_preset_plugins(plugins, profile.value)
        preset_attacks = _build_preset_attacks(attacks or []) if active_attacks else []
        payload_section = _preset_payload_section(payload.value, logo, seed, text, int(signature_bits.value))
        preset = {
            "name": name,
            "description": description,
            "plan": plan.value,
            "source": storage_mgr.display_path(source),
            "profile": profile.value,
            "payload": payload_section,
            "plugins": preset_plugins,
            "attacks": preset_attacks,
            "with_attacks": active_attacks,
        }
        target = storage_mgr.save_preset(name, preset, overwrite=overwrite)
    console.print(f"[green]Zapisano preset:[/green] {target}")


@preset_app.command("delete")
def preset_delete(
    name: Annotated[str, typer.Argument(help="Nazwa presetu w workspace/presets/.")],
) -> None:
    """Usuwa preset workspace/presets/<nazwa>.json."""
    with _user_errors():
        storage_mgr.delete_preset(name)
    console.print(f"[green]Usunięto preset:[/green] {name}")


@preset_app.command("run")
def preset_run(
    name: Annotated[str, typer.Argument(help="Nazwa presetu z workspace/presets/.")],
) -> None:
    """Uruchamia analizę według presetu workspace/presets/<nazwa>.json (run, benchmark albo fpr)."""
    with _user_errors():
        preset = storage_mgr.load_preset(name)
        source = storage_mgr.project_path(preset["source"])
        plugins = storage_mgr.preset_plugin_requests(preset)
        attacks = storage_mgr.preset_attack_cascades(preset) if preset["with_attacks"] else []
        payload_section = preset["payload"]
        logo = storage_mgr.project_path(payload_section["logo"]) if payload_section["logo"] else None
        seed = payload_section["seed"] if payload_section["seed"] is not None else payload_mgr.DEFAULT_RANDOM_SEED
        signature_options = {
            "text": payload_section.get("text"),
            "signature_bits": payload_section.get("signature_bits") or payload_mgr.DEFAULT_SIGNATURE_BITS,
        }
    console.print(
        f"Preset [bold]{name}[/bold] ({preset['plan']}): {preset['source']} · profil {preset['profile']} · "
        f"algorytmy: {len(plugins)} · ataki: {len(attacks) if preset['with_attacks'] else 'wyłączone'}",
        highlight=False,
    )
    if preset["plan"] == "single":
        with _user_errors(), console.status("Potok embed → attack → extract → obliczanie metryk…"):
            report = engine.run(
                source,
                plugins,
                attacks,
                profile=preset["profile"],
                payload_mode=payload_section["mode"],
                logo=logo,
                seed=seed,
                **signature_options,
            )
        _print_results(report.results)
        _print_results_location()
        _print_signature_location(report.signature_results)
        _finish(report.errors)
        return
    if preset["plan"] == "fpr" and not preset["with_attacks"]:
        with _user_errors(), _progress_bar("fpr") as on_progress:
            report = engine.evaluate_fpr(
                source,
                plugins,
                profile=preset["profile"],
                payload_mode=payload_section["mode"],
                logo=logo,
                seed=seed,
                on_progress=on_progress,
                **signature_options,
            )
        if report.fpr_results is not None:
            _print_fpr_tables(report.fpr_results, None, f"Plan FPR ({name})")
        _print_fpr_location()
        _print_signature_location(report.signature_results)
        _finish(report.errors)
        return
    with_fpr = preset["plan"] == "fpr"
    with _user_errors(), _pipeline_progress(f"preset:{name}") as (on_progress, on_evaluate_progress):
        report = engine.benchmark(
            source,
            plugins,
            attacks,
            profile=preset["profile"],
            payload_mode=payload_section["mode"],
            logo=logo,
            seed=seed,
            on_progress=on_progress,
            fpr=with_fpr,
            on_evaluate_progress=on_evaluate_progress,
            **signature_options,
        )
    if not report.results.empty:
        _print_summary(metrics.summarize_results(report.results), f"Raport zbiorczy ({name})")
    _print_results_location()
    if report.fpr_results is not None:
        _print_fpr_tables(report.fpr_results, report.results, f"Plan FPR ({name})")
        _print_fpr_location()
    _print_signature_location(report.signature_results)
    _finish(report.errors)


def _parse_region(text: str) -> image_mgr.CropRegion:
    """Obszar ``x,y,width,height`` (cztery liczby całkowite w pikselach obrazu pierwotnego)."""
    parts = [part.strip() for part in text.split(REGION_SEPARATOR)]
    if len(parts) != len(REGION_FIELDS) or not all(part.lstrip("-").isdigit() for part in parts):
        raise typer.BadParameter(f"Obszar musi mieć postać x,y,width,height (liczby całkowite), otrzymano: {text!r}.")
    return image_mgr.CropRegion(*(int(part) for part in parts))


def _logo_preview(image: np.ndarray) -> str:
    """Logo czarno-białe jako tekst: jeden znak półbloku na dwa wiersze pikseli, biel jako blok."""
    white = image > 0
    if white.shape[0] % 2:
        white = np.vstack((white, np.zeros((1, white.shape[1]), dtype=bool)))
    rows = (
        "".join(PREVIEW_GLYPHS[(bool(upper), bool(lower))] for upper, lower in zip(white[row], white[row + 1]))
        for row in range(0, white.shape[0], 2)
    )
    return "\n".join(f"|{line}|" for line in rows)


def _existing_slot(slot: str) -> Path:
    session_dir = storage_mgr.session_slot_dir(slot)
    if not session_dir.is_dir():
        raise FileNotFoundError(f"Slot sesji {slot!r} nie istnieje; sesje zapisane: {storage_mgr.list_saved_sessions()}.")
    return session_dir


@contextmanager
def _user_errors() -> Iterator[None]:
    """Zamienia wyjątek błędnych danych wejściowych na komunikat i kod wyjścia 1."""
    try:
        yield
    except USER_INPUT_ERRORS as error:
        message = error.args[0] if isinstance(error, KeyError) and error.args else error
        console.print(f"[bold red]Błąd ({type(error).__name__}):[/bold red] {message}")
        raise typer.Exit(code=1) from error


@contextmanager
def _progress_bar(description: str) -> Iterator[Callable[[int, int], None]]:
    """Pasek postępu Rich zasilany funkcją zwrotną ``on_progress(done, total)`` silnika."""
    columns = (TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn())
    with Progress(*columns, console=console, transient=True) as progress:
        task = progress.add_task(description, total=None)

        def on_progress(done: int, total: int) -> None:
            progress.update(task, completed=done, total=total)

        yield on_progress


@contextmanager
def _pipeline_progress(description: str) -> Iterator[tuple[Callable[[int, int], None], Callable[[int, int], None]]]:
    """Pasek postępu Rich dla operacji oraz etapu obliczania metryk (``evaluate``)."""
    columns = (TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn())
    with Progress(*columns, console=console, transient=True) as progress:
        main_task = progress.add_task(description, total=None)
        metrics_task: TaskID | None = None

        def on_progress(done: int, total: int) -> None:
            progress.update(main_task, completed=done, total=total)

        def on_evaluate_progress(done: int, total: int) -> None:
            nonlocal metrics_task
            if metrics_task is None:
                metrics_task = progress.add_task("Obliczanie metryk", total=total)
            progress.update(metrics_task, completed=done, total=total)

        yield on_progress, on_evaluate_progress


def _finish(errors: Sequence[str]) -> None:
    """Wypisuje błędy kombinacji zarejestrowane w ``app_errors.jsonl``; kod wyjścia 1, gdy wystąpiły."""
    if not errors:
        return
    console.print(f"[bold yellow]Błędy ({len(errors)}), szczegóły w {storage_mgr.errors_log_path()}:[/bold yellow]")
    for error in errors:
        console.print(f"  [yellow]{error}[/yellow]", markup=False, highlight=False)
    raise typer.Exit(code=1)


def _print_stage_outputs(report: engine.StageReport) -> None:
    directory = report.outputs[0].parent if report.outputs else storage_mgr.current_dir()
    console.print(f"[green]Etap {report.stage}:[/green] {directory} (zapisane pliki: {len(report.outputs)})")


def _print_results_location() -> None:
    console.print(f"Wyniki: {storage_mgr.results_path(storage_mgr.current_dir())}")


def _print_results(results: pd.DataFrame) -> None:
    if results.empty:
        console.print("[yellow]Brak wierszy wyników.[/yellow]")
        return
    table = Table(title=f"Wyniki ({len(results)} wierszy)")
    for column in RESULT_DISPLAY_COLUMNS:
        table.add_column(column, justify="right" if column in METRIC_DECIMALS or column == "capacity_bits" else "left")
    for row in results.itertuples(index=False):
        values = row._asdict()
        table.add_row(*(_format_cell(column, values[column]) for column in RESULT_DISPLAY_COLUMNS))
    console.print(table)


def _print_summary(summary: pd.DataFrame, title: str) -> None:
    if summary.empty:
        console.print("[yellow]Brak wierszy wyników do podsumowania.[/yellow]")
        return
    table = Table(title=f"{title}: średnia ± odchylenie standardowe, w drugiej linii {metrics.CONFIDENCE_LEVEL:.0%} CI (n)")
    text = report_mgr.format_summary(summary)
    for column in text.columns:
        numeric = column == metrics.SUMMARY_COUNT_COLUMN or column in metrics.SUMMARY_VALUE_COLUMNS
        table.add_column(column, justify="right" if numeric else "left")
    for row in text.itertuples(index=False):
        table.add_row(*row)
    console.print(table)


def _print_comparison(first_slot: str, second_slot: str) -> None:
    """Zestawienie dwóch sesji (``report_mgr.compare_sessions``): tabela algorytmów i tabela wariantów ataku."""
    with _user_errors():
        if first_slot == second_slot:
            raise ValueError(f"Zestawienie wymaga dwóch różnych sesji, podano dwa razy {first_slot!r}.")
        first_dir, second_dir = _existing_slot(first_slot), _existing_slot(second_slot)
        comparison = report_mgr.compare_sessions(storage_mgr.read_results(first_dir), storage_mgr.read_results(second_dir))
        manifests = (storage_mgr.read_manifest(first_dir), storage_mgr.read_manifest(second_dir))
    for number, (slot, manifest) in enumerate(zip((first_slot, second_slot), manifests, strict=True), start=1):
        console.print(
            f"Sesja {number}: {slot} · profil {manifest['profile']} · "
            f"ładunek {report_mgr.payload_text(manifest['payload'], manifest['profile'])} · "
            f"obrazy: {len(manifest['images'])}",
            highlight=False,
        )
    title = f"{report_mgr.TITLE_COMPARISON}: {first_slot} → {second_slot}"
    _print_text_table(
        report_mgr.format_comparison(comparison.overview, report_mgr.COMPARISON_OVERVIEW_METRICS), f"{title} (algorytmy)"
    )
    _print_text_table(
        report_mgr.format_comparison(comparison.attacks, report_mgr.COMPARISON_ATTACK_METRICS), f"{title} (warianty ataku)"
    )
    console.print(report_mgr.COMPARISON_LEGEND, highlight=False)


def _print_fpr_location() -> None:
    console.print(f"Wyniki planu FPR: {storage_mgr.fpr_results_path(storage_mgr.current_dir())}")


def _print_fpr_tables(fpr_results: pd.DataFrame, results: pd.DataFrame | None, title: str) -> None:
    """Tabela FPR z referencją dwumianową i – przy wynikach ze znakiem – zestawienie TPR@FPR (``report_mgr``)."""
    if fpr_results.empty:
        console.print("[yellow]Brak wierszy fpr_results.csv do podsumowania.[/yellow]")
        return
    tables = report_mgr.fpr_tables(fpr_results, results)
    _print_text_table(report_mgr.format_fpr_summary(tables.summary), f"{title}: fałszywe alarmy na obrazach nieznakowanych")
    console.print(report_mgr.FPR_LEGEND, highlight=False)
    if not tables.tpr.empty:
        _print_text_table(report_mgr.format_tpr_summary(tables.tpr), f"{title}: TPR@FPR")
        console.print(report_mgr.TPR_LEGEND, highlight=False)


def _print_text_table(text: pd.DataFrame, title: str) -> None:
    table = Table(title=title)
    for column in text.columns:
        table.add_column(column, justify="left" if column in report_mgr.FPR_TEXT_LEFT_COLUMNS else "right")
    for row in text.itertuples(index=False):
        table.add_row(*row)
    console.print(table)


def _print_file_extraction(file: Path, extraction: engine.FileExtraction) -> None:
    table = Table(title=f"Ekstrakcja z pliku: {file}")
    table.add_column("pole")
    table.add_column("wartość", justify="right")
    table.add_row("plugin", extraction.plugin)
    table.add_row("params", engine.format_spec_params(extraction.params))
    table.add_row("profile", extraction.profile)
    table.add_row("capacity_bits", str(extraction.capacity_bits))
    table.add_row("ber", _format_optional_metric("ber", extraction.ber))
    table.add_row("ncc", _format_optional_metric("ncc", extraction.ncc))
    table.add_row("extract_time_s", _format_cell("extract_time_s", extraction.extract_time_s))
    table.add_row("zapisano", str(extraction.output) if extraction.output is not None else MISSING_VALUE)
    console.print(table)
    if extraction.signature is not None:
        _print_signature_check(extraction.signature)
    elif extraction.ber is None:
        console.print("BER i NCC puste: nie podano logo wzorcowego (--logo) ani tekstu podpisu (--text).")


def _print_signature_check(check: engine.SignatureCheck) -> None:
    """Weryfikacja podpisu pliku własnego: skróty, ``HD/L``, ``τ_L``, werdykt i odczyt dokładny."""
    table = Table(title=f"Weryfikacja podpisu SHA3-256 (L = {check.signature_bits}, r = {check.copies})")
    table.add_column("pole")
    table.add_column("wartość", justify="right")
    table.add_row("skrót oczekiwany", check.expected_digest)
    table.add_row("skrót odczytany", check.decoded_digest)
    table.add_row("HD/L", f"{check.hamming}/{check.signature_bits}")
    table.add_row("τ_L", str(check.tau_bits))
    table.add_row("remisy", str(check.ties))
    table.add_row("podpis potwierdzony", _yes_no(check.verified))
    table.add_row("odczyt dokładny", _yes_no(check.exact))
    console.print(table)


def _print_signature_summary(signature_results: pd.DataFrame, title: str) -> None:
    """Tabela ``report_mgr.signature_summary``: udziały podpisów potwierdzonych i dokładnych z 95% CI Wilsona, średnie."""
    text = report_mgr.format_signature_summary(report_mgr.signature_summary(signature_results))
    _print_text_table(text, f"{title} – udziały k/n z {metrics.CONFIDENCE_LEVEL:.0%} CI Wilsona, średnie ± odchylenie")
    console.print(report_mgr.SIGNATURE_LEGEND, highlight=False)


def _preset_payload_section(
    mode: str, logo: Path | None, seed: int, text: str | None, signature_bits: int
) -> dict[str, Any]:
    """Sekcja ``payload`` presetu: logo, ziarno albo tekst i długość podpisu (walidacja – ``storage_mgr.save_preset``)."""
    if mode == engine.PAYLOAD_LOGO:
        return {"mode": engine.PAYLOAD_LOGO, "seed": None, "logo": storage_mgr.display_path(logo or engine.DEFAULT_LOGO)}
    if mode == engine.PAYLOAD_SIGNATURE:
        return {"mode": engine.PAYLOAD_SIGNATURE, "seed": None, "logo": None, "text": text, "signature_bits": signature_bits}
    return {"mode": engine.PAYLOAD_RANDOM, "seed": seed, "logo": None}


def _require_signature_text(payload: StrEnum, text: str | None) -> None:
    if payload.value == engine.PAYLOAD_SIGNATURE and text is None:
        raise typer.BadParameter("Tryb --payload signature wymaga opcji --text z treścią podpisu.")
    if payload.value != engine.PAYLOAD_SIGNATURE and text is not None:
        raise typer.BadParameter("Opcja --text dotyczy wyłącznie trybu --payload signature.")


def _payload_label(manifest: dict[str, Any]) -> str:
    return engine.PayloadSpec(**manifest.get("payload", {"mode": engine.PAYLOAD_LOGO})).label


def _print_signature_location(signature_results: pd.DataFrame | None) -> None:
    if signature_results is None:
        return
    path = storage_mgr.signature_results_path(storage_mgr.current_dir())
    verified = int(signature_results["verified"].sum()) if not signature_results.empty else 0
    console.print(f"Wyniki podpisu: {path} (wiersze: {len(signature_results)}, podpisy potwierdzone: {verified})")


def _print_file_outputs(outputs: Sequence[Path]) -> None:
    table = Table(title=f"Pliki wynikowe ({len(outputs)})")
    table.add_column("plik")
    for path in outputs:
        table.add_row(str(path))
    console.print(table)


def _print_slots(slots: Sequence[dict[str, Any]]) -> None:
    table = Table(title="Sloty sesji")
    for column in ("slot", "created", "mode", "profile", "obrazy", "wiersze wyników"):
        table.add_column(column, justify="right" if column in ("obrazy", "wiersze wyników") else "left")
    for slot in slots:
        manifest = slot["manifest"]
        if manifest is None:
            table.add_row(slot["slot"], "(pusty)", MISSING_VALUE, MISSING_VALUE, "0", "0")
            continue
        table.add_row(
            slot["slot"],
            str(manifest.get("created", "")),
            str(manifest.get("mode", "")),
            str(manifest.get("profile", "")),
            str(len(manifest.get("images", []))),
            str(slot["result_rows"]),
        )
    console.print(table)
    saved_count = sum(1 for slot in slots if slot["slot"] not in storage_mgr.RESERVED_SESSION_NAMES)
    console.print(f"Sesje zapisane: {saved_count}")


def _print_manifest(manifest: dict[str, Any]) -> None:
    table = Table(title=storage_mgr.MANIFEST_NAME, show_header=False)
    table.add_column("pole")
    table.add_column("wartość")
    table.add_row("created", str(manifest.get("created", "")))
    table.add_row("mode", str(manifest.get("mode", "")))
    table.add_row("profile", str(manifest.get("profile", "")))
    table.add_row("payload", engine.format_spec_params(manifest.get("payload", {})))
    table.add_row("payload_label", _payload_label(manifest))
    table.add_row("images", "\n".join(manifest.get("images", [])))
    table.add_row(
        "plugins",
        "\n".join(f"{plugin['path']} {engine.format_spec_params(plugin['params'])}" for plugin in manifest.get("plugins", [])),
    )
    cascades = engine.manifest_cascades(manifest)
    table.add_row("attacks", "\n".join(engine.format_attack_spec(cascade) for cascade in cascades) or metrics.NO_ATTACK)
    table.add_row("stages_done", ", ".join(manifest.get("stages_done", [])))
    console.print(table)


def _format_cell(column: str, value: Any) -> str:
    if column == "passed":
        return _yes_no(storage_mgr.as_bool(value))
    if column in METRIC_DECIMALS:
        return report_mgr.format_number(value, METRIC_DECIMALS[column])
    return str(value)


def _format_optional_metric(column: str, value: float | None) -> str:
    return MISSING_VALUE if value is None else _format_cell(column, value)


def _import_folder(folder: Path) -> None:
    """Folder obrazów jako zbiór ``workspace/uploads/<nazwa>/`` z paskiem postępu i listą pominięć."""
    with _user_errors(), _progress_bar(f"Wczytywanie folderu {folder.name}") as on_progress:
        imported = storage_mgr.import_folder(folder, on_progress=on_progress)
    console.print(f"Wczytano folder {imported.contents.source} → {imported.target}: {imported.describe()}")
    skipped = imported.contents.describe_skipped()
    if skipped:
        console.print(f"[yellow]Pominięto[/yellow] {skipped}")


def _import_plugins(files: Sequence[Path]) -> None:
    """Testy ``test_plugin.py`` i kopia każdej zaliczonej wtyczki; kod wyjścia 1, gdy którakolwiek odpadła."""
    rejected = 0
    for source in files:
        with _user_errors(), console.status(f"Testy wtyczki {source.name} (test_plugin.py)…"):
            report = engine.install_plugin(source)
        console.print(_plugin_report_table(report))
        for warning in report.warnings:
            console.print(f"[yellow]Ostrzeżenie:[/yellow] {warning}")
        if report.passed:
            console.print(f"[green]Przyjęto[/green] wtyczkę {report.key!r}: {report.installed}")
        else:
            rejected += 1
            console.print(
                f"[bold red]Odrzucono[/bold red] {source.name}: {len(report.failed_checks)} niezaliczonych kontroli; "
                f"popraw plik według {PLUGIN_GUIDE}."
            )
    if rejected:
        raise typer.Exit(code=1)


def _plugin_report_table(report: engine.PluginInstallReport) -> Table:
    """Kontrole niezaliczone (wszystkie, gdy wtyczka przeszła – jako zestawienie grup)."""
    table = Table(title=f"test_plugin.py: {report.source.name}", show_lines=False)
    for column in ("grupa", "kontrola", "wynik", "szczegóły"):
        table.add_column(column)
    shown = report.failed_checks or report.checks
    for check in shown:
        status = "[green]OK[/green]" if check.passed else "[red]FAIL[/red]"
        table.add_row(check.group, check.name, status, check.detail)
    return table


def _build_preset_plugins(specs: Sequence[str], profile_name: str) -> list[dict[str, Any]]:
    """Parsuje i waliduje opcje ``--plugin`` do postaci wpisów JSON presetu (z zachowaniem zakresów)."""
    profile = payload_mgr.get_profile(profile_name)
    entries: list[dict[str, Any]] = []
    for option in specs:
        identifier, raw_overrides = engine.parse_plugin_spec(option)
        info = engine.get_plugin(identifier)
        scalar = {key: value for key, value in raw_overrides.items() if not engine.is_range(value)}
        ranged = {key: value for key, value in raw_overrides.items() if engine.is_range(value)}
        resolved = engine.resolve_plugin_params(info, scalar)
        combined = {**resolved, **ranged}
        engine.resolve_plugins([(info.key, combined)], profile)
        entries.append({"plugin": info.key, "params": combined})
    return entries


def _build_preset_attacks(specs: Sequence[str]) -> list[list[dict[str, Any]]]:
    """Parsuje i waliduje opcje ``--attack`` do postaci kaskad JSON presetu (z zachowaniem zakresów)."""
    cascades: list[list[dict[str, Any]]] = []
    for option in specs:
        steps = engine.parse_attack_spec(option)
        if not steps:
            continue
        cascade_dicts: list[dict[str, Any]] = []
        cascade_tuples: list[tuple[str, dict[str, Any]]] = []
        for attack_name, raw_params in steps:
            scalar = {key: value for key, value in raw_params.items() if not engine.is_range(value)}
            ranged = {key: value for key, value in raw_params.items() if engine.is_range(value)}
            resolved = attack_mgr.resolve_params(attack_name, scalar)
            combined = {**resolved, **ranged}
            cascade_dicts.append({"name": attack_name, "params": combined})
            cascade_tuples.append((attack_name, combined))
        engine.resolve_cascades([cascade_tuples])
        cascades.append(cascade_dicts)
    return cascades


def _yes_no(value: bool) -> str:
    return "tak" if value else "nie"


def use_utf8_output() -> None:
    """Przełącza przekierowane ``stdout`` i ``stderr`` o kodowaniu innym niż UTF-8 (np. ``cp1252``) na UTF-8.

    Rich i Typer wypisują znaki spoza takiej strony kodowej (polskie litery, ``→``, ``∞`` przy
    ``attack_psnr = inf``, znaki spinnera), co przerywało komendę błędem ``UnicodeEncodeError``.
    Interaktywna konsola Windows ma już strumień UTF-8, więc zmiana dotyczy wyłącznie przekierowań
    do pliku i potoku.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and codecs.lookup(stream.encoding).name != "utf-8":
            stream.reconfigure(encoding="utf-8")


def main() -> None:
    """Punkt wejścia ``python -m cli.cli_app``."""
    use_utf8_output()
    app()


if __name__ == "__main__":
    main()
