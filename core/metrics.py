"""Metryki niewidoczności i odporności, progi robocze, raport zbiorczy, FPR i mapa różnic.

Raport zbiorczy z ``results.csv`` podaje średnią, odchylenie, 95% przedział ufności t-Studenta
przycięty do dziedziny metryki i ``n``. PSNR i SSIM liczone
są na obrazach RGB ``uint8`` – dla pary nośnik → obraz ze znakiem (``psnr``, ``ssim``)
i dla pary obraz ze znakiem → obraz po ataku (``attack_psnr``, ``attack_ssim``); BER i NCC
na wektorach bitów ``{0, 1}``. Plan analizy FPR ocenia BER ekstrakcji z obrazów
nieznakowanych (``fpr_results.csv``): empiryczny ``FPR(τ)``, referencję dwumianową losowej
ekstrakcji (Macq i in. 2004) i ``TPR@FPR`` (WAVES, An i in. 2024). Mapa różnic jest podglądem GUI
i nie trafia do ``results.csv``.
"""

import bisect
import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType

import numpy as np
import pandas as pd
from scipy import stats
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

PIXEL_DATA_RANGE: int = 255

PSNR_MIN_DB: float = 38.0
SSIM_MIN: float = 0.95
BER_MAX_ATTACKED: float = 0.15
BER_MAX_UNATTACKED: float = 0.01
# Dla bitów ±1 korelacja znormalizowana to ρ = 1 − 2·P_E (Kundur i Hatzinakos 1998, równ. 4),
# a wycentrowane NCC na {0, 1} spełnia NCC ≈ 1 − 2·BER, więc próg NCC odpowiada progowi BER po ataku.
NCC_MIN: float = 1.0 - 2.0 * BER_MAX_ATTACKED

RANDOM_GUESS_BER: float = 0.5
"""BER odczytu losowego: ekstrakcja bez informacji o znaku myli średnio połowę bitów."""

NO_ATTACK: str = "none"

SUMMARY_GROUP_COLUMNS: tuple[str, ...] = ("plugin", "params", "profile", "payload", "attack", "attack_params")
SUMMARY_VALUE_COLUMNS: tuple[str, ...] = (
    "psnr",
    "ssim",
    "attack_psnr",
    "attack_ssim",
    "ber",
    "ncc",
    "embed_time_s",
    "extract_time_s",
)
SUMMARY_STATISTICS: tuple[str, ...] = ("mean", "std")
RANGE_STATISTICS: tuple[str, ...] = ("min", "max")
SUMMARY_COUNT_COLUMN: str = "n"

CONFIDENCE_LEVEL: float = 0.95
CI_LOW: str = "ci_low"
CI_HIGH: str = "ci_high"
CONFIDENCE_STATISTICS: tuple[str, ...] = (CI_LOW, CI_HIGH)
"""Granice 95% przedziału ufności średniej (``<metryka>_ci_low``, ``<metryka>_ci_high`` raportu zbiorczego)."""
METRIC_DOMAINS: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "psnr": (0.0, math.inf),
        "ssim": (-1.0, 1.0),
        "attack_psnr": (0.0, math.inf),
        "attack_ssim": (-1.0, 1.0),
        "ber": (0.0, 1.0),
        "ncc": (-1.0, 1.0),
        "embed_time_s": (0.0, math.inf),
        "extract_time_s": (0.0, math.inf),
    }
)
"""Dziedzina metryki, do której przycinane są granice 95% CI."""

METRIC_DECIMALS: Mapping[str, int] = MappingProxyType(
    {
        "psnr": 2,
        "ssim": 4,
        "attack_psnr": 2,
        "attack_ssim": 4,
        "ber": 4,
        "ncc": 4,
        "bpp": 5,
        "embed_time_s": 4,
        "extract_time_s": 4,
    }
)

FPR_TARGET: float = 0.001
"""Docelowy FPR ``α`` dla ``TPR@FPR`` i progu dwumianowego odniesienia (WAVES: TPR@0.1%FPR)."""
FPR_THRESHOLD_STEP: float = 0.01
FPR_THRESHOLDS: tuple[float, ...] = tuple(
    round(step * FPR_THRESHOLD_STEP, 2) for step in range(round(RANDOM_GUESS_BER / FPR_THRESHOLD_STEP) + 1)
)
"""Siatka progów ``τ`` krzywej ``FPR(τ)``: od 0 do odczytu losowego co ``FPR_THRESHOLD_STEP``."""

FPR_GROUP_COLUMNS: tuple[str, ...] = ("plugin", "params", "profile", "payload")
FPR_COLUMN: str = "fpr"
TPR_COLUMN: str = "tpr"
FALSE_POSITIVES_COLUMN: str = "false_positives"
NEGATIVE_COUNT_COLUMN: str = "n_negative"
TAU_AT_TARGET_COLUMN: str = "tau_at_target"
TPR_AT_TARGET_COLUMN: str = "tpr_at_target"
BINOMIAL_FPR_LOG10_COLUMN: str = "binomial_fpr_log10"
BINOMIAL_TAU_COLUMN: str = "binomial_tau"
FPR_SUMMARY_COLUMNS: tuple[str, ...] = (
    *FPR_GROUP_COLUMNS,
    "capacity_bits",
    SUMMARY_COUNT_COLUMN,
    FALSE_POSITIVES_COLUMN,
    FPR_COLUMN,
    "ber_mean",
    "ber_std",
    "ber_min",
    "ber_max",
    "ncc_mean",
    "ncc_std",
    TAU_AT_TARGET_COLUMN,
    BINOMIAL_FPR_LOG10_COLUMN,
    BINOMIAL_TAU_COLUMN,
)
TPR_SUMMARY_COLUMNS: tuple[str, ...] = (
    *SUMMARY_GROUP_COLUMNS,
    SUMMARY_COUNT_COLUMN,
    NEGATIVE_COUNT_COLUMN,
    FPR_COLUMN,
    TPR_COLUMN,
    TAU_AT_TARGET_COLUMN,
    TPR_AT_TARGET_COLUMN,
)


@dataclass(frozen=True)
class ThresholdResult:
    """Wynik oceny progów roboczych dla jednego wiersza ``results.csv``.

    ``baseline_ok`` to warunek spójności bazowej: dla wiersza
    z atakiem – ``passed`` wiersza ``none`` tej samej kombinacji obraz × wtyczka × ``params``,
    dla wiersza ``none`` zawsze ``True``.
    """

    psnr_ok: bool
    ssim_ok: bool
    ber_ok: bool
    ncc_ok: bool
    baseline_ok: bool

    @property
    def passed(self) -> bool:
        """Wartość kolumny ``passed``: spełnienie wszystkich progów naraz i warunku spójności bazowej."""
        return self.psnr_ok and self.ssim_ok and self.ber_ok and self.ncc_ok and self.baseline_ok


@dataclass(frozen=True)
class SignatureVerification:
    """Wynik weryfikacji odkodowanego podpisu wobec podpisu wzorcowego."""

    hamming: int
    signature_ber: float
    verified: bool
    exact: bool


def psnr(cover: np.ndarray, watermarked: np.ndarray) -> float:
    """PSNR w dB między nośnikiem a obrazem ze znakiem, liczony na RGB.

    Ta sama funkcja daje ``attack_psnr`` dla pary obraz ze znakiem → obraz po ataku.
    Dla obrazów identycznych (MSE = 0) zwraca ``inf``.

    Raises:
        TypeError: Obraz nie jest ``np.ndarray`` typu ``uint8``.
        ValueError: Obraz nie jest RGB ``(H, W, 3)`` lub kształty są różne.
    """
    _require_rgb_pair(cover, watermarked)
    if np.array_equal(cover, watermarked):
        return float("inf")
    return float(peak_signal_noise_ratio(cover, watermarked, data_range=PIXEL_DATA_RANGE))


def ssim(cover: np.ndarray, watermarked: np.ndarray) -> float:
    """SSIM między nośnikiem a obrazem ze znakiem, liczony na RGB z uśrednieniem kanałów.

    Ta sama funkcja daje ``attack_ssim`` dla pary obraz ze znakiem → obraz po ataku. Okno
    jednorodne 7×7 ``skimage`` (domyślne) różni się od wariantu Wanga i in. (2004) z oknem
    Gaussa 11×11, σ = 1,5, więc wartości nie są wprost porównywalne z tabelami literatury.

    Raises:
        TypeError: Obraz nie jest ``np.ndarray`` typu ``uint8``.
        ValueError: Obraz nie jest RGB ``(H, W, 3)`` lub kształty są różne.
    """
    _require_rgb_pair(cover, watermarked)
    return float(structural_similarity(cover, watermarked, channel_axis=2, data_range=PIXEL_DATA_RANGE))


def difference_map(reference: np.ndarray, compared: np.ndarray) -> np.ndarray:
    """Mapa różnic ``max_c |B − A|``: największa bezwzględna różnica kanałów RGB w każdym pikselu.

    Args:
        reference: Obraz odniesienia ``A`` (nośnik albo obraz ze znakiem przed atakiem).
        compared: Obraz porównywany ``B`` (obraz ze znakiem albo obraz po ataku).

    Returns:
        Macierz ``uint8`` o kształcie ``(H, W)`` z wartościami ``0–255``.

    Raises:
        TypeError: Obraz nie jest ``np.ndarray`` typu ``uint8``.
        ValueError: Obraz nie jest RGB ``(H, W, 3)`` lub kształty są różne.
    """
    _require_rgb_pair(reference, compared)
    channel_differences = np.abs(compared.astype(np.int16) - reference.astype(np.int16))
    return channel_differences.max(axis=2).astype(np.uint8)


def ber(reference_bits: np.ndarray, extracted_bits: np.ndarray) -> float:
    """Bitowa stopa błędów ``(1/K) · Σ [w_i ≠ w'_i]``.

    Raises:
        ValueError: Wektory puste, o różnej długości lub z wartościami spoza ``{0, 1}``.
    """
    w, w_prime = _require_bit_pair(reference_bits, extracted_bits)
    return float(np.mean(w != w_prime))


def ncc(reference_bits: np.ndarray, extracted_bits: np.ndarray) -> float:
    """Wycentrowana korelacja znormalizowana (Pearsona) na bitach ``{0, 1}``.

    ``Σ (w_i − w̄)(w'_i − w̄') / sqrt(Σ (w_i − w̄)² · Σ (w'_i − w̄')²)`` według Verma i Jha (2015,
    równ. 3) oraz Islam i Laskar (2018, równ. 11). Wynik należy do ``[−1, 1]``: ``1`` dla idealnego
    odtworzenia, ``−1`` dla odwrócenia wszystkich bitów, wartość oczekiwana ``0`` dla odczytu losowego
    niezależnie od udziału jedynek w ładunku. Wektor stały (same zera albo same jedynki) daje zerowy
    mianownik i NCC = 0.

    Raises:
        ValueError: Wektory puste, o różnej długości lub z wartościami spoza ``{0, 1}``.
    """
    w, w_prime = (bits.astype(np.float64) for bits in _require_bit_pair(reference_bits, extracted_bits))
    w_centered = w - w.mean()
    w_prime_centered = w_prime - w_prime.mean()
    denominator = float(np.sqrt(np.sum(w_centered * w_centered) * np.sum(w_prime_centered * w_prime_centered)))
    if denominator == 0.0:
        return 0.0
    return float(np.sum(w_centered * w_prime_centered) / denominator)


def evaluate_thresholds(
    psnr_db: float,
    ssim_value: float,
    ber_value: float,
    ncc_value: float,
    attack: str,
    baseline_passed: bool | None = None,
) -> ThresholdResult:
    """Ocenia progi robocze sukcesu wiersza wyników.

    Dla ``attack == "none"`` próg BER zaostrza się do 0.01 (wymóg poprawności metody
    bez ataku), dla pozostałych wariantów wynosi 0.15. Wiersz z atakiem może zostać
    zaliczony wyłącznie wtedy, gdy zaliczony został jego wiersz bazowy ``none``, więc stan
    ``none = False``, ``atak = True`` jest wykluczony.

    Args:
        baseline_passed: ``passed`` wiersza ``none`` tej samej kombinacji obraz × wtyczka × ``params``;
            wymagany dla wariantu z atakiem, ignorowany dla ``none``.

    Raises:
        ValueError: Wariant z atakiem bez ``baseline_passed``.
    """
    unattacked = attack == NO_ATTACK
    if not unattacked and baseline_passed is None:
        raise ValueError(f"Wariant z atakiem {attack!r} wymaga statusu passed wiersza bazowego {NO_ATTACK!r}.")
    return ThresholdResult(
        psnr_ok=bool(psnr_db >= PSNR_MIN_DB),
        ssim_ok=bool(ssim_value >= SSIM_MIN),
        ber_ok=bool(ber_value <= (BER_MAX_UNATTACKED if unattacked else BER_MAX_ATTACKED)),
        ncc_ok=bool(ncc_value >= NCC_MIN),
        baseline_ok=unattacked or bool(baseline_passed),
    )


def summarize_results(results: pd.DataFrame, statistics: Sequence[str] = SUMMARY_STATISTICS) -> pd.DataFrame:
    """Raport zbiorczy: średnia, odchylenie standardowe, 95% przedział ufności i liczebność ``n`` w grupach.

    Grupowanie po ``plugin, params, profile, payload, attack, attack_params``, więc rozrzut
    w grupie to rozrzut po obrazach przy stałym wariancie ataku (rozrzut po kategoriach ataków
    podaje osobno tabela kompromisu ``report_mgr``). Odchylenie standardowe jest próbkowe
    (``ddof=1``), bo obrazy zbioru testowego są próbą; dla grupy z ``n = 1`` ma wartość ``NaN``.
    Granice ``<metryka>_ci_low`` i ``<metryka>_ci_high`` liczy ``confidence_bounds`` z liczbą
    niepustych wartości metryki w grupie. ``attack_psnr`` i ``attack_ssim`` wierszy ``none``
    są puste (``NaN``), więc ich statystyki w tych grupach też są ``NaN``.

    Args:
        results: Wiersze ``results.csv``.
        statistics: Statystyki ``pandas`` w kolejności kolumn; granice CI stoją po ``std``,
            a scenariusze analizy dodają ``RANGE_STATISTICS`` (wąsy min–max wykresów).

    Returns:
        Ramka z kolumnami grupującymi, kolumnami ``<metryka>_<statystyka>`` dla metryk
        ``SUMMARY_VALUE_COLUMNS`` (w tym ``_ci_low`` i ``_ci_high``) oraz kolumną ``n``.

    Raises:
        ValueError: Brak wymaganej kolumny ``results.csv``.
    """
    group_columns = list(SUMMARY_GROUP_COLUMNS)
    value_columns = list(SUMMARY_VALUE_COLUMNS)
    _require_columns(results, (*group_columns, *value_columns))

    pandas_statistics = [statistic for statistic in statistics if statistic not in CONFIDENCE_STATISTICS]
    grouped = results.groupby(group_columns, sort=True, dropna=False)
    aggregated = grouped[value_columns].agg(list(dict.fromkeys([*pandas_statistics, "mean", "std", "count"])))
    columns: dict[str, pd.Series] = {}
    for metric in value_columns:
        low, high = confidence_bounds(
            aggregated[(metric, "mean")], aggregated[(metric, "std")], aggregated[(metric, "count")], METRIC_DOMAINS[metric]
        )
        bounds = {CI_LOW: pd.Series(low, index=aggregated.index), CI_HIGH: pd.Series(high, index=aggregated.index)}
        for statistic in _with_confidence_bounds(pandas_statistics):
            columns[f"{metric}_{statistic}"] = bounds[statistic] if statistic in bounds else aggregated[(metric, statistic)]
    summary = pd.DataFrame(columns, index=aggregated.index)
    summary[SUMMARY_COUNT_COLUMN] = grouped.size()
    return summary.reset_index()


def confidence_bounds(
    mean: Sequence[float] | np.ndarray | pd.Series,
    std: Sequence[float] | np.ndarray | pd.Series,
    count: Sequence[float] | np.ndarray | pd.Series,
    domain: tuple[float, float] = (-math.inf, math.inf),
    level: float = CONFIDENCE_LEVEL,
) -> tuple[np.ndarray, np.ndarray]:
    """Granice przedziału ufności średniej z rozkładu t-Studenta, przycięte do dziedziny metryki.

    ``średnia ± t(1 − (1 − level)/2; n − 1) · s / √n`` – wariancja populacji nie jest znana,
    a próba obrazów bywa mała (5 obrazów: t = 2,776 zamiast z = 1,96). Granice są przycinane
    do ``domain`` (``METRIC_DOMAINS``): przy BER bliskim 0 i małym ``n`` dolna granica wzoru
    byłaby ujemna. Przedział nie istnieje (``NaN``) dla ``n < 2`` i dla nieskończonej średniej
    lub odchylenia (np. PSNR = ``inf`` przy ``MSE = 0``).

    Args:
        mean: Średnie grup.
        std: Odchylenia standardowe próbkowe (``ddof=1``) grup.
        count: Liczby wartości w grupach.
        domain: Dziedzina metryki ``(dolna, górna)``.
        level: Poziom ufności z przedziału ``(0, 1)``.

    Returns:
        Dolne i górne granice przedziałów (``float64``).
    """
    means = np.asarray(mean, dtype=np.float64)
    deviations = np.asarray(std, dtype=np.float64)
    counts = np.asarray(count, dtype=np.float64)
    defined = (counts >= 2) & np.isfinite(means) & np.isfinite(deviations)
    samples = np.where(defined, counts, 2.0)
    half_width = stats.t.ppf(0.5 + level / 2.0, samples - 1.0) * np.where(defined, deviations, 0.0) / np.sqrt(samples)
    low = np.where(defined, np.clip(means - half_width, *domain), np.nan)
    high = np.where(defined, np.clip(means + half_width, *domain), np.nan)
    return low, high


def is_false_positive(ber_value: float, tau: float = BER_MAX_ATTACKED) -> bool:
    """Fałszywy alarm: ekstrakcja z obrazu nieznakowanego daje ``BER ≤ τ`` (znak „wykryty”)."""
    return bool(ber_value <= tau)


def detection_rate(ber_values: Sequence[float] | np.ndarray, tau: float = BER_MAX_ATTACKED) -> float:
    """Udział wektorów z ``BER ≤ τ``: ``FPR(τ)`` dla obrazów nieznakowanych, ``TPR(τ)`` dla obrazów ze znakiem.

    Raises:
        ValueError: Pusta lista BER albo wartość spoza ``[0, 1]`` (także ``NaN``).
    """
    return float(np.mean(_require_ber_values(ber_values) <= tau))


def detection_curve(
    ber_values: Sequence[float] | np.ndarray, thresholds: Sequence[float] = FPR_THRESHOLDS
) -> np.ndarray:
    """``detection_rate`` dla każdego progu siatki: krzywa ``FPR(τ)`` albo ``TPR(τ)``.

    Raises:
        ValueError: Pusta lista BER albo wartość spoza ``[0, 1]``.
    """
    values = _require_ber_values(ber_values)
    return (values[np.newaxis, :] <= np.asarray(thresholds, dtype=np.float64)[:, np.newaxis]).mean(axis=1)


def binomial_fpr_log10(n_bits: int, tau: float = BER_MAX_ATTACKED) -> float:
    """``log10`` teoretycznego FPR losowej ekstrakcji ``K`` bitów przy progu ``τ`` (Macq i in. 2004).

    Bez znaku każdy bit zgadza się z ładunkiem z prawdopodobieństwem 1/2, więc liczba błędów
    ``E ~ Bin(K, 1/2)`` i ``P_fa(τ) = P(E ≤ ⌊τK⌋) = Σ_{e ≤ ⌊τK⌋} C(K, e) / 2^K``. Suma liczona
    na liczbach całkowitych, a wynik zwracany jako logarytm, bo przy ``τ = 0,15`` prawdopodobieństwo
    ma rząd ``10^-122`` dla ``K = 1024`` i ``10^-483`` dla ``K = 4096`` (poniżej zakresu ``float``).

    Raises:
        ValueError: ``K < 1`` albo ``τ`` spoza ``[0, 1]``.
    """
    counts = _binomial_cumulative_counts(_require_bit_count(n_bits))
    return math.log10(counts[_max_errors(n_bits, tau)]) - n_bits * math.log10(2)


def binomial_fpr(n_bits: int, tau: float = BER_MAX_ATTACKED) -> float:
    """Teoretyczny FPR losowej ekstrakcji ``K`` bitów przy progu ``τ``; poniżej zakresu ``float`` – ``0.0``."""
    return 10.0 ** binomial_fpr_log10(n_bits, tau)


def binomial_threshold(n_bits: int, target: float = FPR_TARGET) -> float:
    """Teoretyczny próg dwumianowy odniesienia: największy ``τ = e/K`` z ``P_fa(τ) ≤ α``.

    Returns:
        Próg BER albo ``NaN``, gdy już ``P_fa(0) = 2^-K`` przekracza ``α`` (bardzo krótki ładunek).

    Raises:
        ValueError: ``K < 1`` albo ``α`` spoza ``(0, 1)``.
    """
    if not 0.0 < target < 1.0:
        raise ValueError(f"Docelowy FPR musi należeć do (0, 1), otrzymano: {target}.")
    counts = _binomial_cumulative_counts(_require_bit_count(n_bits))
    limit = math.floor(Fraction(target) * 2**n_bits)
    max_errors = bisect.bisect_right(counts, limit) - 1
    return float("nan") if max_errors < 0 else max_errors / n_bits


def signature_threshold(n_bits: int, target: float = FPR_TARGET) -> int:
    """Próg weryfikacji podpisu ``τ_L`` w bitach: największe ``e`` z ``P(Bin(L, 1/2) ≤ e) ≤ α``.

    Wykorzystuje ``binomial_threshold()`` (Fernandez i in. 2023, §3.1).

    Raises:
        ValueError: Niepoprawne ``n_bits`` lub ``target``, albo brak progu spełniającego ``α``.
    """
    tau_ratio = binomial_threshold(n_bits, target)
    if math.isnan(tau_ratio):
        raise ValueError(f"Dla L={n_bits} i α={target} nie istnieje próg τ_L spełniający P_fa ≤ α.")
    return int(round(tau_ratio * n_bits))


def verify_signature(
    reference: np.ndarray, decoded: np.ndarray, tau_bits: int
) -> SignatureVerification:
    """Porównuje odkodowany podpis z podpisem wzorcowym przy progu ``tau_bits``.

    Zwraca odległość Hamminga ``HD``, ``signature_ber = HD / L``, flagę weryfikacji
    ``verified = (HD ≤ τ_L)`` oraz flagę odczytu dokładnego ``exact = (HD == 0)``.

    Raises:
        ValueError: Niepoprawne wektory bitów lub ``tau_bits`` spoza ``[0, L]``.
    """
    w, w_prime = _require_bit_pair(reference, decoded)
    if isinstance(tau_bits, bool) or not isinstance(tau_bits, (int, np.integer)) or not 0 <= int(tau_bits) <= w.size:
        raise ValueError(f"Próg tau_bits musi być liczbą całkowitą z 0..{w.size}, otrzymano: {tau_bits!r}.")
    threshold = int(tau_bits)
    hamming = int(np.sum(w != w_prime))
    return SignatureVerification(
        hamming=hamming,
        signature_ber=float(hamming / w.size),
        verified=bool(hamming <= threshold),
        exact=bool(hamming == 0),
    )


def repetition_error_probability(p: float, copies: int) -> float:
    """Teoretyczne prawdopodobieństwo błędu bitu po głosowaniu większościowym ``r`` kopii.

    Darbon i in. (2001, tab. 1) z członem remisu ``½·C(r, r/2)·p^(r/2)·(1 − p)^(r/2)`` dla parzystego ``r``
    (remis rozstrzygany kopią pierwszą daje identyczną krzywą dla ``2m`` i ``2m − 1`` w kanale i.i.d.).

    Raises:
        ValueError: ``p`` spoza ``[0, 1]`` (lub niefinityczne) albo ``copies < 1``.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float, np.floating, np.integer)):
        raise ValueError(f"Prawdopodobieństwo błędu p musi być liczbą z [0, 1], otrzymano: {p!r}.")
    prob = float(p)
    if not math.isfinite(prob) or not 0.0 <= prob <= 1.0:
        raise ValueError(f"Prawdopodobieństwo błędu p musi należeć do [0, 1], otrzymano: {p!r}.")
    count = _require_bit_count(copies)
    half = count // 2
    error_prob = float(stats.binom.sf(half, count, prob))
    if count % 2 == 0:
        error_prob += 0.5 * float(stats.binom.pmf(half, count, prob))
    return float(min(1.0, max(0.0, error_prob)))


def wilson_interval(successes: int, n: int, level: float = CONFIDENCE_LEVEL) -> tuple[float, float]:
    """Dwustronny przedział ufności Wilsona (1927) dla udziału ``successes / n`` w ``[0, 1]``.

    Unika zdegenerowanych granic zerowej szerokości dla ``0/n`` i ``n/n`` przy małej próbie.

    Raises:
        ValueError: ``n < 1``, ``successes`` spoza ``[0, n]`` lub ``level`` spoza ``(0, 1)``.
    """
    total = _require_bit_count(n)
    if isinstance(successes, bool) or not isinstance(successes, (int, np.integer)) or not 0 <= int(successes) <= total:
        raise ValueError(f"Liczba sukcesów musi być liczbą całkowitą z 0..{total}, otrzymano: {successes!r}.")
    if isinstance(level, bool) or not isinstance(level, (int, float, np.floating, np.integer)) or not 0.0 < float(level) < 1.0:
        raise ValueError(f"Poziom ufności musi należeć do (0, 1), otrzymano: {level!r}.")
    p_hat = int(successes) / total
    z = float(stats.norm.ppf(0.5 + float(level) / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)) / denom
    # Dla 0/n i n/n granica zewnętrzna jest analitycznie równa 0 albo 1; odejmowanie zmiennoprzecinkowe
    # zostawia resztę rzędu 1e-19, więc wartość skrajną przypisuje się wprost.
    low = 0.0 if successes == 0 else max(0.0, center - margin)
    high = 1.0 if successes == total else min(1.0, center + margin)
    return low, high


def threshold_at_target(
    negative_ber: Sequence[float] | np.ndarray,
    target: float = FPR_TARGET,
    thresholds: Sequence[float] = FPR_THRESHOLDS,
) -> float:
    """Empiryczny próg ``τ*``: największy próg siatki z ``FPR(τ) ≤ α`` na obrazach nieznakowanych.

    Returns:
        Próg siatki albo ``NaN``, gdy już ``FPR`` najmniejszego progu przekracza ``α``.

    Raises:
        ValueError: Pusta lista BER albo wartość spoza ``[0, 1]``.
    """
    rates = detection_curve(negative_ber, thresholds)
    allowed = [tau for tau, rate in zip(thresholds, rates) if rate <= target]
    return max(allowed) if allowed else float("nan")


def tpr_at_fpr(
    positive_ber: Sequence[float] | np.ndarray,
    negative_ber: Sequence[float] | np.ndarray,
    target: float = FPR_TARGET,
    thresholds: Sequence[float] = FPR_THRESHOLDS,
) -> tuple[float, float]:
    """``TPR@FPR``: udział obrazów ze znakiem z ``BER ≤ τ*`` przy progu ``τ*`` z ``threshold_at_target``.

    Returns:
        Para ``(τ*, TPR)``; bez progu spełniającego ``α`` – ``(NaN, 0.0)`` (detektor nie może niczego zgłosić).

    Raises:
        ValueError: Pusta lista BER albo wartość spoza ``[0, 1]``.
    """
    tau = threshold_at_target(negative_ber, target, thresholds)
    if math.isnan(tau):
        _require_ber_values(positive_ber)
        return tau, 0.0
    return tau, detection_rate(positive_ber, tau)


def summarize_fpr(
    fpr_results: pd.DataFrame, tau: float = BER_MAX_ATTACKED, target: float = FPR_TARGET
) -> pd.DataFrame:
    """Podsumowanie planu FPR: jeden wiersz na wariant wtyczki (``plugin, params, profile, payload``).

    Kolumny: ``capacity_bits``, liczba obrazów nieznakowanych ``n``, liczba fałszywych alarmów i ``fpr``
    przy progu ``τ``, statystyki BER i NCC (odchylenie próbkowe, ``NaN`` dla ``n = 1``), empiryczny próg
    ``tau_at_target`` przy ``α``, ``binomial_fpr_log10`` (referencja dwumianowa przy ``τ`` dla ``K =
    capacity_bits``) oraz ``binomial_tau`` (teoretyczny próg dwumianowy przy ``α``).

    Raises:
        ValueError: Brak wymaganej kolumny ``fpr_results.csv``.
    """
    _require_columns(fpr_results, (*FPR_GROUP_COLUMNS, "capacity_bits", "ber", "ncc"))
    rows: list[dict[str, object]] = []
    for key, group in fpr_results.groupby(list(FPR_GROUP_COLUMNS), sort=True, dropna=False):
        ber_values = group["ber"].to_numpy(dtype=np.float64)
        capacity = int(group["capacity_bits"].iloc[0])
        rows.append(
            {
                **dict(zip(FPR_GROUP_COLUMNS, key)),
                "capacity_bits": capacity,
                SUMMARY_COUNT_COLUMN: len(group),
                FALSE_POSITIVES_COLUMN: int(np.sum(ber_values <= tau)),
                FPR_COLUMN: detection_rate(ber_values, tau),
                "ber_mean": float(group["ber"].mean()),
                "ber_std": float(group["ber"].std()),
                "ber_min": float(group["ber"].min()),
                "ber_max": float(group["ber"].max()),
                "ncc_mean": float(group["ncc"].mean()),
                "ncc_std": float(group["ncc"].std()),
                TAU_AT_TARGET_COLUMN: threshold_at_target(ber_values, target),
                BINOMIAL_FPR_LOG10_COLUMN: binomial_fpr_log10(capacity, tau),
                BINOMIAL_TAU_COLUMN: binomial_threshold(capacity, target),
            }
        )
    return pd.DataFrame(rows, columns=list(FPR_SUMMARY_COLUMNS))


def summarize_tpr_at_fpr(
    results: pd.DataFrame, fpr_results: pd.DataFrame, tau: float = BER_MAX_ATTACKED, target: float = FPR_TARGET
) -> pd.DataFrame:
    """Zestawienie ``TPR@FPR``: wiersze ``results.csv`` (obrazy ze znakiem) z obrazami nieznakowanymi wariantu.

    Grupowanie jak w raporcie zbiorczym (``SUMMARY_GROUP_COLUMNS``); obrazami negatywnymi grupy są wiersze
    ``fpr_results.csv`` tego samego wariantu wtyczki (``plugin, params, profile, payload``). Kolumny:
    ``n`` i ``n_negative``, ``fpr`` i ``tpr`` przy progu ``τ`` oraz ``tau_at_target`` i ``tpr_at_target``
    przy docelowym ``α``. Grupy bez obrazów nieznakowanych wariantu są pomijane.

    Raises:
        ValueError: Brak wymaganej kolumny.
    """
    _require_columns(results, (*SUMMARY_GROUP_COLUMNS, "ber"))
    _require_columns(fpr_results, (*FPR_GROUP_COLUMNS, "ber"))
    negatives = {
        tuple(key): group["ber"].to_numpy(dtype=np.float64)
        for key, group in fpr_results.groupby(list(FPR_GROUP_COLUMNS), sort=False, dropna=False)
    }
    rows: list[dict[str, object]] = []
    for key, group in results.groupby(list(SUMMARY_GROUP_COLUMNS), sort=True, dropna=False):
        negative = negatives.get(tuple(key[: len(FPR_GROUP_COLUMNS)]))
        if negative is None:
            continue
        positive = group["ber"].to_numpy(dtype=np.float64)
        tau_star, tpr_star = tpr_at_fpr(positive, negative, target)
        rows.append(
            {
                **dict(zip(SUMMARY_GROUP_COLUMNS, key)),
                SUMMARY_COUNT_COLUMN: len(positive),
                NEGATIVE_COUNT_COLUMN: len(negative),
                FPR_COLUMN: detection_rate(negative, tau),
                TPR_COLUMN: detection_rate(positive, tau),
                TAU_AT_TARGET_COLUMN: tau_star,
                TPR_AT_TARGET_COLUMN: tpr_star,
            }
        )
    return pd.DataFrame(rows, columns=list(TPR_SUMMARY_COLUMNS))


def _require_rgb_pair(cover: np.ndarray, watermarked: np.ndarray) -> None:
    for image in (cover, watermarked):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError("Obraz musi być obiektem numpy.ndarray typu uint8.")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Oczekiwano obrazu RGB (H, W, 3), otrzymano: {image.shape}.")
    if cover.shape != watermarked.shape:
        raise ValueError(f"Różne kształty obrazów: {cover.shape} i {watermarked.shape}.")


def _with_confidence_bounds(statistics: Sequence[str]) -> list[str]:
    """Statystyki raportu zbiorczego z granicami CI wstawionymi po ``std`` (bez ``std`` – na końcu)."""
    ordered = list(statistics)
    position = ordered.index("std") + 1 if "std" in ordered else len(ordered)
    return [*ordered[:position], *CONFIDENCE_STATISTICS, *ordered[position:]]


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Brak kolumn w wynikach: {', '.join(missing)}.")


def _require_ber_values(ber_values: Sequence[float] | np.ndarray) -> np.ndarray:
    values = np.asarray(ber_values, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("Lista wartości BER nie może być pusta.")
    if not np.all((values >= 0.0) & (values <= 1.0)):
        raise ValueError("Wartości BER muszą należeć do [0, 1] (bez NaN).")
    return values


def _require_bit_count(n_bits: int) -> int:
    if isinstance(n_bits, bool) or int(n_bits) != n_bits or n_bits < 1:
        raise ValueError(f"Liczba bitów K musi być dodatnią liczbą całkowitą, otrzymano: {n_bits!r}.")
    return int(n_bits)


def _max_errors(n_bits: int, tau: float) -> int:
    if not 0.0 <= tau <= 1.0:
        raise ValueError(f"Próg BER τ musi należeć do [0, 1], otrzymano: {tau}.")
    # τ·K w arytmetyce zmiennoprzecinkowej bywa o ulp poniżej liczby całkowitej (0.29 · 100 = 28.999…),
    # a BER = e/K równe τ musi spełniać BER ≤ τ, więc przed zaokrągleniem w dół dodawana jest tolerancja.
    return min(n_bits, math.floor(tau * n_bits + 1e-9))


@functools.lru_cache(maxsize=8)
def _binomial_cumulative_counts(n_bits: int) -> tuple[int, ...]:
    """Skumulowane ``Σ_{e ≤ m} C(K, e)`` dla ``m = 0..K`` na liczbach całkowitych (bez zaokrągleń)."""
    counts: list[int] = []
    total = 0
    term = 1
    for errors in range(n_bits + 1):
        total += term
        counts.append(total)
        term = term * (n_bits - errors) // (errors + 1)
    return tuple(counts)


def _require_bit_pair(reference_bits: np.ndarray, extracted_bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.asarray(reference_bits).ravel()
    w_prime = np.asarray(extracted_bits).ravel()
    if w.size == 0:
        raise ValueError("Wektor bitów nie może być pusty.")
    if w.size != w_prime.size:
        raise ValueError(f"Różne długości wektorów bitów: {w.size} i {w_prime.size}.")
    for bits in (w, w_prime):
        if not np.isin(bits, (0, 1)).all():
            raise ValueError("Wektor bitów może zawierać wyłącznie wartości 0 i 1.")
    return w.astype(np.uint8), w_prime.astype(np.uint8)
