"""Zamknięta lista deterministycznych ataków na obraz 512x512 (8 klasycznych i rodzina DL) oraz ich kaskada.

Każdy atak to funkcja
``ndarray -> ndarray`` działająca w RAM: przyjmuje obraz ``uint8`` o kształcie
``(512, 512)`` lub ``(512, 512, 3)`` (RGB) i zwraca obraz o tym samym kształcie
i typie. Ataki losowe są deterministyczne dzięki jawnemu parametrowi ``seed``.
Ataki DL (``dl_attack_names()``) importują ``core.dl_attacks`` i ``torch`` wyłącznie przy
wywołaniu, więc 8 ataków klasycznych (``CLASSICAL_ATTACKS``) działa bez ``torch``.
Kaskada to lista kroków ``(nazwa, parametry)`` wykonywanych po kolei;
``cascade_steps`` zwraca obraz po każdym kroku (łańcuch kaskady w GUI).
Parametry są walidowane (``PARAM_RANGES``, nieparzystość ``kernel``, liczby skończone, typ)
w ``resolve_params`` oraz przy każdym bezpośrednim wywołaniu funkcji ataku (dekorator
``_validated_attack``); ``PARAM_INFO`` niesie etykietę i opis każdego parametru dla kontrolek GUI.
"""

import functools
import inspect
import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import cv2
import numpy as np

from core.image_mgr import COVER_SHAPE_RGB, COVER_SHAPE_Y, COVER_SIZE, to_cover

AttackParams = Mapping[str, Any]
AttackStep = tuple[str, AttackParams]
Cascade = Sequence[AttackStep]


@dataclass(frozen=True)
class AttackSpec:
    """Pozycja rejestru: funkcja ataku i jej parametry domyślne."""

    function: Callable[..., np.ndarray]
    defaults: Mapping[str, Any]


@dataclass(frozen=True)
class ParamInfo:
    """Etykieta parametru ataku (z jednostką, jeśli parametr ją ma) i jednozdaniowy opis."""

    label: str
    description: str


SEED_RANGE: tuple[int, int] = (0, 2**31 - 1)
KERNEL_RANGE: tuple[int, int] = (1, 31)
ODD_PARAMS: frozenset[str] = frozenset({"kernel"})
CASCADE_SEPARATOR: str = "+"
FAMILY_CLASSICAL: str = "classical"
FAMILY_DL: str = "dl"
CLASSICAL_ATTACKS: tuple[str, ...] = (
    "jpeg",
    "gaussian_noise",
    "salt_pepper",
    "gaussian_blur",
    "median",
    "rotation",
    "scaling",
    "cropping",
)
"""8 ataków klasycznych – domyślny zestaw startowy niewymagający ``torch``."""

PARAM_RANGES: Mapping[str, Mapping[str, tuple[float, float]]] = MappingProxyType(
    {
        "jpeg": MappingProxyType({"quality": (1, 100)}),
        "gaussian_noise": MappingProxyType({"sigma": (0.0, 50.0), "seed": SEED_RANGE}),
        "salt_pepper": MappingProxyType({"amount": (0.0, 1.0), "seed": SEED_RANGE}),
        "gaussian_blur": MappingProxyType({"kernel": KERNEL_RANGE}),
        "median": MappingProxyType({"kernel": KERNEL_RANGE}),
        "rotation": MappingProxyType({"angle": (-180.0, 180.0)}),
        "scaling": MappingProxyType({"factor": (0.1, 2.0)}),
        "cropping": MappingProxyType(
            {
                "x": (0, COVER_SIZE - 1),
                "y": (0, COVER_SIZE - 1),
                "width": (0, COVER_SIZE),
                "height": (0, COVER_SIZE),
                "fraction": (0.0, 1.0),
            }
        ),
        "dl_regen": MappingProxyType({"quality": (1, 8)}),
        "dl_adv": MappingProxyType({"epsilon": (0.0, 8.0)}),
    }
)
"""Domknięte zakresy ``(min, max)`` wszystkich parametrów liczbowych ataków."""

PARAM_INFO: Mapping[str, Mapping[str, ParamInfo]] = MappingProxyType(
    {
        "jpeg": MappingProxyType(
            {
                "quality": ParamInfo(
                    "Jakość kompresji",
                    "Współczynnik jakości kodera JPEG; mniejsza wartość to silniejsza kompresja i większe zniekształcenie.",
                ),
            }
        ),
        "gaussian_noise": MappingProxyType(
            {
                "sigma": ParamInfo(
                    "Odchylenie szumu [poziomy jasności]",
                    "Odchylenie standardowe addytywnego szumu N(0, σ²) dodawanego niezależnie do każdego kanału.",
                ),
                "seed": ParamInfo("Ziarno generatora", "Ziarno generatora szumu; ta sama wartość daje identyczny atak."),
            }
        ),
        "salt_pepper": MappingProxyType(
            {
                "amount": ParamInfo(
                    "Udział zakłóconych pikseli",
                    "Ułamek pikseli ustawianych na 0 albo 255 z równym prawdopodobieństwem.",
                ),
                "seed": ParamInfo(
                    "Ziarno generatora", "Ziarno generatora wyboru pikseli; ta sama wartość daje identyczny atak."
                ),
            }
        ),
        "gaussian_blur": MappingProxyType(
            {
                "kernel": ParamInfo(
                    "Rozmiar jądra [px]",
                    "Bok kwadratowego jądra rozmycia (wartość nieparzysta); odchylenie gaussianu wynika z rozmiaru jądra.",
                ),
            }
        ),
        "median": MappingProxyType(
            {
                "kernel": ParamInfo(
                    "Rozmiar okna [px]", "Bok kwadratowego okna filtru medianowego (wartość nieparzysta)."
                ),
            }
        ),
        "rotation": MappingProxyType(
            {
                "angle": ParamInfo(
                    "Kąt obrotu [°]", "Kąt obrotu wokół środka obrazu; narożniki spoza obrazu wypełnia czerń."
                ),
                "oracle_resync": ParamInfo(
                    "Obrót odwrotny o znany kąt",
                    "Po obrocie wykonuje obrót odwrotny, co oddziela utratę synchronizacji od strat interpolacji.",
                ),
            }
        ),
        "scaling": MappingProxyType(
            {
                "factor": ParamInfo(
                    "Współczynnik skali",
                    "Krotność skalowania przed powrotem do 512x512; wartość poniżej 1 usuwa wysokie częstotliwości.",
                ),
            }
        ),
        "cropping": MappingProxyType(
            {
                "x": ParamInfo(
                    "Lewa krawędź fragmentu [px]", "Kolumna lewego górnego narożnika fragmentu na siatce 512x512."
                ),
                "y": ParamInfo(
                    "Górna krawędź fragmentu [px]", "Wiersz lewego górnego narożnika fragmentu na siatce 512x512."
                ),
                "width": ParamInfo(
                    "Szerokość fragmentu [px]",
                    "Szerokość fragmentu; 0 razem z wysokością 0 oznacza wariant `fraction`.",
                ),
                "height": ParamInfo(
                    "Wysokość fragmentu [px]",
                    "Wysokość fragmentu; 0 razem z szerokością 0 oznacza wariant `fraction`.",
                ),
                "oracle_resync": ParamInfo(
                    "Fragment w pierwotnym położeniu",
                    "Zostawia fragment w pierwotnym położeniu na wyzerowanym tle zamiast sprowadzać go do 512x512.",
                ),
                "fraction": ParamInfo(
                    "Udział wyzerowanego brzegu",
                    "Ułamek powierzchni obrazu wyzerowany na brzegu w wariancie bez obszaru.",
                ),
            }
        ),
        "dl_regen": MappingProxyType(
            {
                "quality": ParamInfo(
                    "Poziom jakości kodeka",
                    "Poziom wyuczonego kodeka `bmshj2018-factorized`; 1 to najsilniejsza kompresja i regeneracja, 8 najsłabsza.",
                ),
            }
        ),
        "dl_adv": MappingProxyType(
            {
                "epsilon": ParamInfo(
                    "Budżet perturbacji ε [poziomy jasności]",
                    "Największa zmiana luminancji piksela (norma L∞) wnoszona przez generator; 0 pozostawia obraz bez zmian, 8 to górna granica treningu.",
                ),
            }
        ),
    }
)
"""Etykieta i opis każdego parametru każdego ataku – jedyne źródło dla GUI, CLI i raportu PDF."""


def _validated_attack(function: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    """Waliduje obraz i parametry ataku przy każdym wywołaniu, także z pominięciem ``resolve_params``.

    Nazwa funkcji jest nazwą ataku w ``ATTACKS``; parametry pominięte w wywołaniu przyjmują
    wartości domyślne sygnatury i również przechodzą walidację.
    """
    signature = inspect.signature(function)

    @functools.wraps(function)
    def validated(*args: Any, **kwargs: Any) -> np.ndarray:
        arguments = signature.bind(*args, **kwargs)
        arguments.apply_defaults()
        params = dict(arguments.arguments)
        _require_attack_input(params.pop("image"))
        _validate_params(function.__name__, params)
        return function(*args, **kwargs)

    return validated


@_validated_attack
def jpeg(image: np.ndarray, quality: int = 75) -> np.ndarray:
    """Kompresja JPEG o jakości ``quality`` (1–100) i dekompresja w pamięci."""
    is_rgb = image.ndim == 3
    encoder_input = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if is_rgb else image
    encoded_ok, buffer = cv2.imencode(".jpg", encoder_input, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not encoded_ok:
        raise RuntimeError("Kompresja JPEG nie powiodła się.")
    decode_flag = cv2.IMREAD_COLOR if is_rgb else cv2.IMREAD_GRAYSCALE
    decoded = cv2.imdecode(buffer, decode_flag)
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB) if is_rgb else decoded


@_validated_attack
def gaussian_noise(image: np.ndarray, sigma: float = 5.0, seed: int = 42) -> np.ndarray:
    """Addytywny szum gaussowski N(0, ``sigma``²), niezależny dla każdego kanału."""
    noise = np.random.default_rng(seed).normal(0.0, sigma, image.shape)
    return _to_uint8(image.astype(np.float64) + noise)


@_validated_attack
def salt_pepper(image: np.ndarray, amount: float = 0.01, seed: int = 42) -> np.ndarray:
    """Szum impulsowy: ułamek ``amount`` pikseli ustawiony na 0 lub 255 z równym prawdopodobieństwem.

    Na obrazie RGB zakłócony piksel zmienia wszystkie kanały naraz (czarny lub biały).
    """
    rng = np.random.default_rng(seed)
    corrupted = rng.random(COVER_SHAPE_Y) < amount
    salt = rng.random(COVER_SHAPE_Y) < 0.5
    attacked = image.copy()
    attacked[corrupted & salt] = 255
    attacked[corrupted & ~salt] = 0
    return attacked


@_validated_attack
def gaussian_blur(image: np.ndarray, kernel: int = 3) -> np.ndarray:
    """Rozmycie gaussowskie jądrem ``kernel x kernel``; sigma wyznaczana przez OpenCV z rozmiaru jądra."""
    return cv2.GaussianBlur(image, (kernel, kernel), 0)


@_validated_attack
def median(image: np.ndarray, kernel: int = 3) -> np.ndarray:
    """Filtr medianowy o oknie ``kernel x kernel``."""
    return cv2.medianBlur(image, kernel)


@_validated_attack
def rotation(image: np.ndarray, angle: float = 5.0, oracle_resync: bool = False) -> np.ndarray:
    """Obrót o ``angle`` stopni wokół środka z zachowaniem rozmiaru; narożniki wypełnia czerń.

    Przy ``oracle_resync=True`` po obrocie wykonywany jest obrót odwrotny o znany kąt,
    więc pozostają straty interpolacji i utraconych narożników bez rozsynchronizowania.
    """
    rotated = _rotate(image, angle)
    return _rotate(rotated, -angle) if oracle_resync else rotated


@_validated_attack
def scaling(image: np.ndarray, factor: float = 0.5) -> np.ndarray:
    """Skalowanie o współczynnik ``factor`` i powrót do 512x512 (siatka zachowana).

    Zmniejszanie interpolacją ``INTER_AREA``, powiększanie ``INTER_LINEAR``.
    """
    scaled_size = max(1, round(COVER_SIZE * factor))
    scaled = cv2.resize(image, (scaled_size, scaled_size), interpolation=_resize_interpolation(COVER_SIZE, scaled_size))
    return cv2.resize(scaled, (COVER_SIZE, COVER_SIZE), interpolation=_resize_interpolation(scaled_size, COVER_SIZE))


@_validated_attack
def cropping(
    image: np.ndarray,
    x: int = 0,
    y: int = 0,
    width: int = 0,
    height: int = 0,
    oracle_resync: bool = False,
    fraction: float = 0.1,
) -> np.ndarray:
    """Fragment ``obraz[y : y + height, x : x + width]`` jako nowy obraz (zrzut ekranu fragmentu).

    Fragment jest sprowadzany do 512x512 regułą ``image_mgr.to_cover``. Przy
    ``oracle_resync=True`` fragment zostaje w pierwotnym położeniu na wyzerowanym tle.
    Pusty obszar (``width = height = 0``) oznacza wariant ``fraction``: wyzerowany brzeg
    obejmujący ułamek ``fraction`` powierzchni, rozmiar i położenie treści zachowane.
    """
    if width == 0:
        return _zero_border(image, fraction)
    region = (slice(y, y + height), slice(x, x + width))
    if oracle_resync:
        attacked = np.zeros_like(image)
        attacked[region] = image[region]
        return attacked
    return _fragment_as_image(image[region])


@_validated_attack
def dl_regen(image: np.ndarray, quality: int = 3) -> np.ndarray:
    """Atak regeneracyjny DL (Regen-VAE wg WAVES): kompresja i rekonstrukcja kodekiem ``bmshj2018-factorized``.

    ``quality`` (1–8) wybiera poziom jakości kodeka; mniejsza wartość to silniejsza regeneracja.
    Obraz 2-D jest sprowadzany do luminancji Y po rekonstrukcji RGB (``core.dl_attacks.regenerate``).

    Raises:
        FileNotFoundError: Brak pobranych wag poziomu ``quality`` w ``core/checkpoints/``.
    """
    from core import dl_attacks

    return dl_attacks.regenerate(image, quality)


@_validated_attack
def dl_adv(image: np.ndarray, epsilon: float = 4.0) -> np.ndarray:
    """Atak adwersarialny DL: perturbacja luminancji wyuczonego generatora z budżetem L∞ ``epsilon``.

    ``epsilon`` (0–8 poziomów jasności, zakres treningu) ogranicza zmianę Y każdego piksela;
    na obrazie RGB ta sama perturbacja trafia do R, G i B (``core.dl_attacks.perturb_luminance``).

    Raises:
        FileNotFoundError: Brak wag ``core/checkpoints/dl_adv_generator.pt``.
        ValueError: Suma SHA-256 lub metadane wag niezgodne z generatorem z ``core.dl_attacks``.
    """
    from core import dl_attacks

    return dl_attacks.perturb_luminance(image, epsilon)


ATTACKS: Mapping[str, AttackSpec] = MappingProxyType(
    {
        "jpeg": AttackSpec(jpeg, MappingProxyType({"quality": 75})),
        "gaussian_noise": AttackSpec(gaussian_noise, MappingProxyType({"sigma": 5.0, "seed": 42})),
        "salt_pepper": AttackSpec(salt_pepper, MappingProxyType({"amount": 0.01, "seed": 42})),
        "gaussian_blur": AttackSpec(gaussian_blur, MappingProxyType({"kernel": 3})),
        "median": AttackSpec(median, MappingProxyType({"kernel": 3})),
        "rotation": AttackSpec(rotation, MappingProxyType({"angle": 5.0, "oracle_resync": False})),
        "scaling": AttackSpec(scaling, MappingProxyType({"factor": 0.5})),
        "cropping": AttackSpec(
            cropping,
            MappingProxyType(
                {"x": 0, "y": 0, "width": 0, "height": 0, "oracle_resync": False, "fraction": 0.1}
            ),
        ),
        "dl_regen": AttackSpec(dl_regen, MappingProxyType({"quality": 3})),
        "dl_adv": AttackSpec(dl_adv, MappingProxyType({"epsilon": 4.0})),
    }
)


def attack_names() -> list[str]:
    """Nazwy wszystkich ataków: najpierw 8 klasycznych, po nich ataki DL."""
    return list(ATTACKS)


def classical_attack_names() -> list[str]:
    """8 ataków klasycznych – lista startowa GUI i zestaw bramki wtyczek bez importu ``torch``."""
    return list(CLASSICAL_ATTACKS)


def dl_attack_names() -> list[str]:
    """Ataki rodziny DL w kolejności rejestru (po klasycznych)."""
    return [name for name in ATTACKS if name not in CLASSICAL_ATTACKS]


def attack_family(label: str) -> str:
    """Rodzina ataku albo kaskady (kolumna ``attack``, kroki połączone ``+``): ``classical`` albo ``dl``.

    Kaskada z co najmniej jednym krokiem DL należy do rodziny DL.

    Raises:
        KeyError: Nieznana nazwa ataku w etykiecie (także ``none``).
    """
    steps = label.split(CASCADE_SEPARATOR)
    for name in steps:
        _get_spec(name)
    return FAMILY_DL if any(name not in CLASSICAL_ATTACKS for name in steps) else FAMILY_CLASSICAL


def resolve_params(name: str, overrides: AttackParams | None = None) -> dict[str, Any]:
    """Zwraca komplet parametrów ataku: domyślne nadpisane przez ``overrides``.

    Wartości tekstowe (np. z CLI) są rzutowane na typ wartości domyślnej;
    ``"true"`` i ``"false"`` dla parametrów logicznych. Wartości liczbowe muszą być skończone
    i należeć do ``PARAM_RANGES``. Wynik trafia do manifestu ataków.

    Raises:
        KeyError: Nieznana nazwa ataku lub parametru.
        ValueError: Wartości nie da się rzutować na typ parametru, ``NaN`` lub ``inf``, wartość
            spoza zakresu, parzyste ``kernel`` albo obszar ``cropping`` poza obrazem.
    """
    defaults = _get_spec(name).defaults
    unknown = set(overrides or {}) - set(defaults)
    if unknown:
        raise KeyError(f"Atak {name!r} nie ma parametrów {sorted(unknown)}; dozwolone: {sorted(defaults)}.")
    resolved = dict(defaults)
    for param_name, value in (overrides or {}).items():
        resolved[param_name] = _coerce(param_name, value, defaults[param_name])
    _validate_params(name, resolved)
    return resolved


def apply_attack(image: np.ndarray, name: str, params: AttackParams | None = None) -> np.ndarray:
    """Wykonuje atak ``name`` z parametrami domyślnymi nadpisanymi przez ``params``."""
    return _get_spec(name).function(image, **resolve_params(name, params))


def apply_cascade(image: np.ndarray, cascade: Cascade) -> np.ndarray:
    """Wykonuje po kolei kroki kaskady ``[(nazwa, parametry), ...]``.

    Raises:
        ValueError: Kaskada jest pusta.
    """
    return cascade_steps(image, cascade)[-1]


def cascade_steps(image: np.ndarray, cascade: Cascade) -> list[np.ndarray]:
    """Obraz po każdym kroku kaskady; ostatni element jest równy ``apply_cascade(image, cascade)``.

    Raises:
        ValueError: Kaskada jest pusta.
    """
    if not cascade:
        raise ValueError("Kaskada ataków nie może być pusta.")
    steps: list[np.ndarray] = []
    attacked = image
    for name, params in cascade:
        attacked = apply_attack(attacked, name, params)
        steps.append(attacked)
    return steps


def region_from_box(
    x_range: Sequence[float], y_range: Sequence[float], shape: tuple[int, int] = COVER_SHAPE_Y
) -> dict[str, int]:
    """Prostokąt zaznaczenia z wykresu → parametry ``x``, ``y``, ``width``, ``height`` obszaru.

    ``x_range`` i ``y_range`` to granice zaznaczenia w pikselach (w dowolnej kolejności).
    Granice są zaokrąglane do całkowitych i przycinane do obrazu o kształcie ``shape``
    ``(height, width)``: domyślnie siatka 512x512 ataku ``cropping``, przy wczytywaniu
    z dysku – obraz pierwotny. Zaznaczenie całkowicie poza obrazem daje obszar pusty
    (w ataku ``cropping`` wariant ``fraction``).
    """
    height, width = shape
    left, right = _clipped_span(x_range, width)
    top, bottom = _clipped_span(y_range, height)
    if right <= left or bottom <= top:
        return {"x": 0, "y": 0, "width": 0, "height": 0}
    return {"x": left, "y": top, "width": right - left, "height": bottom - top}


def _get_spec(name: str) -> AttackSpec:
    if name not in ATTACKS:
        raise KeyError(f"Nieznany atak {name!r}; dozwolone: {attack_names()}.")
    return ATTACKS[name]


def _coerce(param_name: str, value: Any, default: Any) -> Any:
    if isinstance(default, bool):
        return _coerce_bool(param_name, value)
    if isinstance(default, int):
        return _coerce_int(param_name, value)
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Parametr {param_name} musi być liczbą, otrzymano: {value!r}.") from error


def _coerce_bool(param_name: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ValueError(f"Parametr {param_name} musi być wartością logiczną (true/false), otrzymano: {value!r}.")


def _coerce_int(param_name: str, value: Any) -> int:
    try:
        as_float = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Parametr {param_name} musi być liczbą całkowitą, otrzymano: {value!r}.") from error
    if isinstance(value, bool) or not as_float.is_integer():
        raise ValueError(f"Parametr {param_name} musi być liczbą całkowitą, otrzymano: {value!r}.")
    return int(as_float)


def _validate_params(name: str, params: Mapping[str, Any]) -> None:
    """Typ, skończoność, zakres ``PARAM_RANGES`` i nieparzystość każdego parametru oraz obszar ``cropping``.

    Raises:
        ValueError: Wartość liczbowa niebędąca liczbą, ``NaN`` lub ``inf``, niecałkowita dla parametru
            całkowitego, spoza zakresu, parzyste ``kernel`` albo obszar ``cropping`` poza obrazem.
        TypeError: Parametr logiczny innego typu niż ``bool``.
    """
    for param_name, default in _get_spec(name).defaults.items():
        value = params[param_name]
        if isinstance(default, bool):
            _require_bool(name, param_name, value)
        else:
            _require_number_in_range(name, param_name, value, integral=isinstance(default, int))
    if name == "cropping":
        _require_crop_region(params["x"], params["y"], params["width"], params["height"])


def _clipped_span(bounds: Sequence[float], limit: int) -> tuple[int, int]:
    low, high = sorted(bounds)
    return int(np.clip(round(low), 0, limit)), int(np.clip(round(high), 0, limit))


def _zero_border(image: np.ndarray, fraction: float) -> np.ndarray:
    # Zachowany centralny kwadrat ma bok 512·sqrt(1 − fraction), więc fraction to udział utraconej powierzchni.
    kept_side = round(COVER_SIZE * np.sqrt(1.0 - fraction))
    border = (COVER_SIZE - kept_side) // 2
    attacked = np.zeros_like(image)
    kept = slice(border, border + kept_side)
    attacked[kept, kept] = image[kept, kept]
    return attacked


def _fragment_as_image(fragment: np.ndarray) -> np.ndarray:
    cover = to_cover(fragment)
    return cover[:, :, 0].copy() if fragment.ndim == 2 else cover


def _require_crop_region(x: int, y: int, width: int, height: int) -> None:
    if (width == 0) != (height == 0):
        raise ValueError(f"Obszar cropping wymaga width i height obu zerowych albo obu dodatnich, otrzymano: {width}x{height}.")
    if x < 0 or y < 0 or width < 0 or height < 0 or x + width > COVER_SIZE or y + height > COVER_SIZE:
        raise ValueError(
            f"Obszar cropping (x={x}, y={y}, width={width}, height={height}) musi mieścić się w obrazie {COVER_SIZE}x{COVER_SIZE}."
        )


def _rotate(image: np.ndarray, angle: float) -> np.ndarray:
    center = ((COVER_SIZE - 1) / 2.0, (COVER_SIZE - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (COVER_SIZE, COVER_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _resize_interpolation(source_size: int, target_size: int) -> int:
    return cv2.INTER_AREA if target_size < source_size else cv2.INTER_LINEAR


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.round(image), 0, 255).astype(np.uint8)


def _require_attack_input(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise TypeError("Atak przyjmuje wyłącznie np.ndarray typu uint8.")
    if image.shape not in (COVER_SHAPE_Y, COVER_SHAPE_RGB):
        raise ValueError(f"Atak przyjmuje obraz {COVER_SHAPE_Y} lub {COVER_SHAPE_RGB}, otrzymano: {image.shape}.")


def _require_bool(name: str, param_name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"Parametr {name}.{param_name} musi być typu bool, otrzymano: {value!r}.")


def _require_number_in_range(name: str, param_name: str, value: Any, integral: bool) -> None:
    label = f"Parametr {name}.{param_name}"
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{label} musi być liczbą, otrzymano: {value!r}.")
    if not math.isfinite(value):
        raise ValueError(f"{label} musi być liczbą skończoną, otrzymano: {value!r}.")
    if integral and not isinstance(value, numbers.Integral):
        raise ValueError(f"{label} musi być liczbą całkowitą, otrzymano: {value!r}.")
    low, high = PARAM_RANGES[name][param_name]
    if not low <= value <= high:
        raise ValueError(f"{label} musi należeć do [{low}, {high}], otrzymano: {value!r}.")
    if param_name in ODD_PARAMS and value % 2 == 0:
        raise ValueError(f"{label} musi być liczbą nieparzystą, otrzymano: {value!r}.")
