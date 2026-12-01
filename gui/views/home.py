"""Zakładka Menu: idea i założenia protokołu, kafelki wtyczek znakowania, kafelki metryk i opis testu FPR.

Odpowiednik CLI: ``plugins``, ``import --plugin`` i ``plugins --remove``.
Wszystkie wartości pochodzą
ze stałych ``core`` i z ``engine.discover_plugins()``; stan sesji pokazuje wyłącznie zakładka Sesja.
Przycisk „Załaduj swój algorytm” wywołuje ``engine.install_plugin`` (testy ``test_plugin.py``),
a raport testów zostaje w stanie widoku do zamknięcia; w wydaniu bez skryptu testów przycisk oraz „Usuń”
na kafelkach wtyczek użytkownika są ukryte.
"""

from dataclasses import dataclass

import streamlit as st

from core import attack_mgr, engine, image_mgr, metrics, payload_mgr
from gui import views as ui

LAB_PAGE: str = "views/lab.py"
PLANNER_QUERY: dict[str, str] = {"plan": "1"}
PLUGIN_REPORT_KEY: str = "home-plugin-report"
FAILED_CHECK_SEPARATOR: str = "\n"
USER_PLUGIN_BADGE: str = "Użytkownika"
USER_PLUGIN_BADGE_COLOR: str = "violet"
PLUGIN_GUIDE: str = "szablonu plugins/plugin_template.py i kontraktu plugins/base_plugin.py"
LOAD_PLUGIN_HELP: str = (
    f"Plik <klucz>_plugin.py przygotowany według {PLUGIN_GUIDE}. "
    "Przed przyjęciem przechodzi automatyczne testy: skan Zero I/O, kontrakt dla każdego profilu "
    f"i potok z {len(attack_mgr.classical_attack_names())} atakami klasycznymi. Wtyczka niezaliczona nie jest "
    "zapisywana. Komendy CLI wczytania i usunięcia wtyczki – "
    "okno „Pomoc”."
)
REMOVE_PLUGIN_HELP: str = (
    "Usuwa wczytany algorytm z aplikacji; plik źródłowy i wyniki zapisanych sesji pozostają bez zmian, "
    "ale etapów tych sesji nie da się wykonać ponownie."
)
PLUGIN_GRID_COLUMNS: int = 3
PROFILE_PREFIX: str = "Profile_"
CLASSIC_FAMILY: str = "Klasyczny"
DOMAIN_CATEGORIES: dict[str, tuple[str, str]] = {
    "Spatial": (CLASSIC_FAMILY, "Dziedzina przestrzenna"),
    "DCT": (CLASSIC_FAMILY, "Dziedzina częstotliwości"),
    "DWT": (CLASSIC_FAMILY, "Dziedzina częstotliwości"),
    "DWT-DCT": (CLASSIC_FAMILY, "Hybrydowy"),
    "DWT-SVD": (CLASSIC_FAMILY, "Hybrydowy"),
    "DL": ("DL", "Koder-dekoder CNN"),
}

@dataclass(frozen=True)
class Assumption:
    """Pozycja paska założeń: etykieta, wartość (czcionka o stałej szerokości) i jednolinijkowy opis."""

    label: str
    value: str
    description: str


@dataclass(frozen=True)
class MetricCard:
    """Kafelek metryki: nazwa z jednostką, wzór LaTeX, zakres wartości i progi."""

    key: str
    title: str
    latex: str
    value_range: str
    thresholds: tuple[str, ...]


METRIC_CARDS: tuple[MetricCard, ...] = (
    MetricCard(
        "psnr",
        "PSNR [dB]",
        r"\mathrm{PSNR} = 10 \log_{10} \frac{255^2}{\mathrm{MSE}(I, I_w)}",
        "[0, ∞) – ∞ dla identycznych obrazów",
        (f"≥ {metrics.PSNR_MIN_DB}",),
    ),
    MetricCard(
        "ssim",
        "SSIM",
        r"\mathrm{SSIM}_{\mathrm{RGB}} =\frac{1}{3} \sum_{c \in \{R, G, B\}} \mathrm{SSIM}(I_c, I_{w,c})",
        "[−1, 1] – 1 dla identycznych obrazów",
        (f"≥ {metrics.SSIM_MIN}",),
    ),
    MetricCard(
        "ber",
        "BER",
        r"\mathrm{BER} = \frac{1}{K} \sum_{i=1}^{K} \left[ w_i \neq w'_i \right]",
        "[0, 1] – 0 dla bezbłędnej ekstrakcji",
        (f"≤ {metrics.BER_MAX_ATTACKED} po ataku", f"≤ {metrics.BER_MAX_UNATTACKED} bez ataku"),
    ),
    MetricCard(
        "ncc",
        "NCC",
        r"\mathrm{NCC} = \frac{\sum_i (w_i - \bar{w})(w'_i - \bar{w}')}"
        r"{\sqrt{\sum_i (w_i - \bar{w})^2 \cdot \sum_i (w'_i - \bar{w}')^2}}",
        "[−1, 1] – 1 dla bezbłędnej ekstrakcji, ≈ 0 dla odczytu losowego, 0 dla wektora stałego",
        (f"≥ {metrics.NCC_MIN}",),
    ),
)


def render() -> None:
    """Nagłówek, opis z przyciskiem „Zaplanuj badanie” i założeniami, wtyczki znakowania z wczytaniem, metryki."""
    ui.page_header(
        "WATERapp",
        "Stanowisko do powtarzalnego porównywania algorytmów cyfrowego znakowania wodnego obrazów.",
    )
    plugins = engine.discover_plugins()
    _render_overview(len(plugins))
    _render_plugins(plugins)
    _render_metrics()


def _render_overview(plugin_count: int) -> None:
    with ui.tile(ui.TILE_NEUTRAL, "home-overview"):
        st.markdown(
            "Każdy algorytm przechodzi ten sam protokół: :blue[osadzenie] znaku w obrazie nośnym, "
            ":blue[atak] z zamkniętej listy zniekształceń, :blue[ekstrakcja] i :blue[ocena] metrykami "
            "niewidoczności i odporności. Wyniki każdej analizy trafiają do tabeli wyników sesji roboczej."
        )
        if st.button("Zaplanuj badanie", type="secondary"):
            st.switch_page(LAB_PAGE, query_params=PLANNER_QUERY)
        for column, assumption in zip(st.columns(5), _assumptions(plugin_count)):
            with column:
                st.caption(assumption.label)
                st.markdown(f"`{assumption.value}`")
                st.caption(assumption.description)


def _load_user_plugin() -> None:
    """Okno Eksploratora ``*.py``, testy przez ``engine.install_plugin`` i raport w stanie widoku."""
    source = ui.explorer_open_plugin("Wybierz plik wtyczki <klucz>_plugin.py")
    if source is None:
        return
    with ui.input_errors(), st.spinner(f"Testy wtyczki {source.name} (test_plugin.py)…"):
        st.session_state[PLUGIN_REPORT_KEY] = engine.install_plugin(source)
        ui.refresh_plugin_registry()
        st.rerun()


def _render_plugin_report() -> None:
    """Raport ostatniego wczytania wtyczki: przyjęcie albo niezaliczone kontrole z komunikatem."""
    report: engine.PluginInstallReport | None = st.session_state.get(PLUGIN_REPORT_KEY)
    if report is None:
        return
    with ui.tile(ui.TILE_NEUTRAL, "home-plugin-report"):
        st.markdown("**Wczytanie własnego algorytmu**")
        if report.passed:
            st.success(
                f"Przyjęto wtyczkę {ui.plain_text(ui.plugin_label(report.key))} z pliku "
                f"{ui.plain_text(report.source.name)}: zaliczone wszystkie kontrole ({len(report.checks)}). "
                "Algorytm jest dostępny we wszystkich zakładkach i w CLI."
            )
        else:
            st.error(
                f"Odrzucono wtyczkę z pliku {ui.plain_text(report.source.name)}: niezaliczone kontrole "
                f"{len(report.failed_checks)} z {len(report.checks)}. Plik nie został zapisany; popraw go według "
                + ui.plain_text(f"{PLUGIN_GUIDE}.")
            )
            st.markdown(FAILED_CHECK_SEPARATOR.join(_failed_check_line(check) for check in report.failed_checks))
        for warning in report.warnings:
            st.warning(ui.plain_text(warning))
        with st.expander(f"Wszystkie kontrole ({len(report.checks)}) i metryki informacyjne"):
            st.dataframe(
                [
                    {"grupa": check.group, "kontrola": check.name, "wynik": "tak" if check.passed else "nie",
                     "szczegóły": check.detail}
                    for check in report.checks
                ],
                hide_index=True,
                alt="Wyniki kontroli wtyczki",
            )
            if report.metrics:
                st.dataframe(
                    [{"metryka": name, "wartość": value} for name, value in report.metrics],
                    hide_index=True,
                    alt="Metryki informacyjne wtyczki",
                )
        if st.button("Zamknij raport", key="home-plugin-report-close", type="secondary", width="stretch"):
            st.session_state.pop(PLUGIN_REPORT_KEY, None)
            st.rerun()


def _failed_check_line(check: engine.PluginCheck) -> str:
    detail = f": `{check.detail}`" if check.detail else ""
    return f"* {ui.plain_text(check.group)} – {ui.plain_text(check.name)}{detail}"


def _assumptions(plugin_count: int) -> list[Assumption]:
    side = image_mgr.COVER_SIZE
    profiles = [
        Assumption(f"Profil {name}", f"{profile.n_bits} bitów", f"logo {profile.side}x{profile.side} px")
        for name, profile in payload_mgr.PROFILES.items()
    ]
    return [
        Assumption("Rozdzielczość", f"{side}x{side}", "pomost RGB ↔ YCbCr, kanał Y"),
        *profiles,
        Assumption("Ataki", ui.attack_count_label(), "zamknięta lista, także kaskady"),
        Assumption("Wtyczki", str(plugin_count), "wbudowane i wczytane przez użytkownika"),
    ]


def _render_plugins(plugins: dict[str, engine.PluginInfo]) -> None:
    """Nagłówek sekcji, raport ostatniego wczytania i siatka kafelków wtyczek."""
    _render_plugins_header()
    _render_plugin_report()
    if not plugins:
        st.info("Nie wykryto żadnej wtyczki; szczegóły w workspace/logs/app_errors.jsonl.")
        return
    infos = list(plugins.values())
    for start in range(0, len(infos), PLUGIN_GRID_COLUMNS):
        row = infos[start : start + PLUGIN_GRID_COLUMNS]
        for column, info in zip(st.columns(PLUGIN_GRID_COLUMNS), row):
            with column, ui.tile(ui.TILE_NEUTRAL, f"plugin-{info.key}", fill_row=True):
                _plugin_card(info)


def _plugin_management_available() -> bool:
    """Bez skryptu testów wczytanie wtyczki jest niemożliwe, więc „Załaduj swój algorytm” i „Usuń” są ukryte."""
    return engine.PLUGIN_TEST_SCRIPT.is_file()


def _render_plugins_header() -> None:
    """Tytuł sekcji z „Załaduj swój algorytm”; przy niedostępnym zarządzaniu wtyczkami sam tytuł."""
    if not _plugin_management_available():
        st.subheader("Wtyczki znakowania")
        return
    title_column, load_column = st.columns([3, 1], vertical_alignment="bottom")
    with title_column:
        st.subheader("Wtyczki znakowania")
    with load_column:
        if st.button("Załaduj swój algorytm", type="secondary", width="stretch", help=LOAD_PLUGIN_HELP):
            _load_user_plugin()


def _plugin_card(info: engine.PluginInfo) -> None:
    """Kafelek algorytmu: chipy nazwa · rodzina · podkategoria, zdanie o pracy, autorzy, stopka.

    „Usuń” wtyczki użytkownika jest przypięty do dołu kafelka (``st.space("stretch")``), równo z sąsiadami wiersza.
    """
    config = info.config
    source = config["source"]
    domain = str(config["domain"])
    family, subcategory = DOMAIN_CATEGORIES.get(domain, (domain, ui.MISSING_VALUE))
    badges: list[ui.Badge] = [(ui.plugin_label(info.key), "blue"), (family, "gray"), (subcategory, "gray")]
    if info.user:
        badges.append((USER_PLUGIN_BADGE, USER_PLUGIN_BADGE_COLOR, f"Wtyczka wczytana z pliku: {info.path}"))
    ui.badge_row(badges)
    st.markdown(
        f"Algorytm opracowany w pracy „{source['title']}” w roku {source['year']}, "
        f"opublikowanej w {source['venue']}: {info.description}."
    )
    st.markdown(f"Autorzy: {', '.join(source['authors'])}")
    st.markdown(f"`{source['identifier']}`")
    if source.get("note"):
        st.markdown(source["note"])
    profiles = ", ".join(str(profile).removeprefix(PROFILE_PREFIX) for profile in config["supported_profiles"])
    st.markdown(f"{ui.plugin_footer(info)} · Profile `{profiles}`")
    if not info.user or not _plugin_management_available():
        return
    st.space("stretch")
    if st.button(
        "Usuń",
        key=ui.danger_key(f"home-remove-{info.key}"),
        type="secondary",
        width="stretch",
        help=REMOVE_PLUGIN_HELP,
    ):
        with ui.input_errors():
            engine.remove_plugin(info.key)
            ui.refresh_plugin_registry()
            st.session_state.pop(PLUGIN_REPORT_KEY, None)
            st.rerun()


FPR_LATEX: str = (
    r"\mathrm{FPR}(\tau) = \frac{1}{N_{\mathrm{neg}}} \sum_{j=1}^{N_{\mathrm{neg}}} "
    r"\left[ \mathrm{BER}(w, \mathrm{extract}(I_j)) \le \tau \right]"
)


def _render_metrics() -> None:
    st.subheader("Metryki")
    for column, card in zip(st.columns(len(METRIC_CARDS)), METRIC_CARDS):
        with column, ui.tile(ui.TILE_NEUTRAL, f"metric-{card.key}", fill_row=True):
            st.markdown(f"**{card.title}**")
            st.latex(card.latex)
            st.caption(f"Zakres: {card.value_range}")
            st.markdown("Próg: " + ", ".join(f"`{threshold}`" for threshold in card.thresholds))
    _render_fpr_card()


def _render_fpr_card() -> None:
    """Kafelek opisu testu FPR pod siatką metryk: wzór, progi ze stałych ``core.metrics`` i protokół."""
    with ui.tile(ui.TILE_NEUTRAL, "metric-fpr"):
        formula_column, description_column = st.columns([2, 3], vertical_alignment="center")
        with formula_column:
            st.markdown("**Test FPR (False Positive Rate)**")
            st.latex(FPR_LATEX)
            st.caption("Zakres: [0, 1] – 0 przy braku fałszywych wykryć")
            st.markdown(
                f"Próg domyślny: `τ = {metrics.BER_MAX_ATTACKED}` · "
                f"Cel TPR@FPR: `α = {metrics.FPR_TARGET:.1%}` · "
                f"Siatka `FPR(τ)`: `0 … {metrics.RANDOM_GUESS_BER}` co `{metrics.FPR_THRESHOLD_STEP}`"
            )
        with description_column:
            st.markdown(
                "- Analiza FPR uruchamiana w zakładce Lab (wyniki w zakładce Analiza) ocenia ryzyko fałszywego wykrycia "
                "znaku: odczytuje znak wyłącznie z nieznakowanych obrazów nośnych `I_j` (bez osadzania i bez ataków) "
                "i zlicza fałszywe alarmy spełniające `BER ≤ τ`.\n"
                "- Empiryczna krzywa `FPR(τ)` jest zestawiana z teoretyczną referencją rozkładu dwumianowego "
                "`Bin(K, 1/2)` dla losowego odczytu `K` bitów (pojemność algorytmu). Algorytm nieślepy otrzymuje "
                "jako obraz referencyjny sąsiedni nieznakowany nośnik (wymagane co najmniej 2 obrazy).\n"
                "- Po dołączeniu benchmarku z atakami wyznaczany jest wskaźnik "
                ":blue[TPR@FPR]: udział obrazów ze znakiem o `BER ≤ τ*`, gdzie `τ*` to najwyższy próg siatki "
                "z empirycznym `FPR(τ*) ≤ α`."
            )


render()
