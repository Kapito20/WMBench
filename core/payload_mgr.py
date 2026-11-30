"""Ładunek znaku wodnego: profile A i B, tryby ``logo``, ``random`` i ``signature``.

Ładunek to zawsze wektor ``uint8``
o kształcie ``(n_bits,)`` z wartościami ``{0, 1}``.
"""

import hashlib
import unicodedata
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.image_mgr import read_image_file

DEFAULT_RANDOM_SEED: int = 42
GRAY_LEVEL_MAX: int = 255
ALPHA_IMAGE_CHANNELS: int = 4
SCALED_MASK_THRESHOLD: float = 0.5

SIGNATURE_HASH_NAME: str = "sha3-256"
SIGNATURE_LENGTHS: tuple[int, ...] = (32, 64, 128, 256)
DEFAULT_SIGNATURE_BITS: int = 64
SIGNATURE_TEXT_MAX_CHARS: int = 1024
HEX_DIGITS: frozenset[str] = frozenset("0123456789abcdefABCDEF")


@dataclass(frozen=True)
class PayloadProfile:
    """Profil ładunku: binarne logo kwadratowe o boku ``side`` pikseli."""

    name: str
    side: int

    @property
    def n_bits(self) -> int:
        """Liczba bitów ładunku (jeden bit na piksel logo)."""
        return self.side * self.side

    @property
    def config_key(self) -> str:
        """Nazwa profilu w ``PLUGIN_CONFIG["supported_profiles"]``."""
        return f"Profile_{self.name}"


PROFILES: dict[str, PayloadProfile] = {
    "A": PayloadProfile(name="A", side=32),
    "B": PayloadProfile(name="B", side=64),
}


def get_profile(name: str) -> PayloadProfile:
    """Zwraca profil po nazwie ``"A"`` / ``"B"`` lub kluczu ``"Profile_A"`` / ``"Profile_B"``.

    Raises:
        ValueError: Nieznany profil.
    """
    key = name.strip().removeprefix("Profile_").upper()
    if key not in PROFILES:
        raise ValueError(f"Nieznany profil ładunku: {name!r}. Dostępne: {', '.join(PROFILES)}.")
    return PROFILES[key]


def load_logo(path: str | Path) -> np.ndarray:
    """Wczytuje plik logo jako obraz szary ``uint8`` w oryginalnym rozmiarze.

    Logo z kanałem przezroczystości (RGBA) jest kompozytowane na białym tle przed konwersją
    do skali szarości, więc przezroczyste tło nie staje się czarne.

    Raises:
        FileNotFoundError: Plik nie istnieje.
        ValueError: Plik jest uszkodzony, nie jest obsługiwanym obrazem albo jego zawartość
            nie jest dostępna lokalnie (``image_mgr.read_image_file``).
    """
    encoded = read_image_file(path)
    decoded = encoded.decode(cv2.IMREAD_UNCHANGED)
    if _has_alpha(decoded):
        return cv2.cvtColor(_composite_on_white(decoded), cv2.COLOR_RGB2GRAY)
    if decoded.ndim == 2 and decoded.dtype == np.uint8:
        return decoded
    return encoded.decode(cv2.IMREAD_GRAYSCALE)


def load_logo_rgb(path: str | Path) -> np.ndarray:
    """Wczytuje plik logo jako RGB ``uint8`` w oryginalnym rozmiarze (import i przygotowanie logo).

    Kanał przezroczystości jest kompozytowany na białym tle jak w ``load_logo``; obraz bez niego
    daje to samo co ``image_mgr.load_original_rgb``. Plik jest odczytywany z dysku jeden raz.

    Raises:
        FileNotFoundError: Plik nie istnieje.
        ValueError: Plik jest uszkodzony, nie jest obsługiwanym obrazem albo jego zawartość
            nie jest dostępna lokalnie.
    """
    encoded = read_image_file(path)
    decoded = encoded.decode(cv2.IMREAD_UNCHANGED)
    if _has_alpha(decoded):
        return _composite_on_white(decoded)
    # Drugie dekodowanie z pamięci (IMREAD_COLOR) uwzględnia orientację EXIF i 16-bitową głębię
    # dokładnie jak load_original_rgb; tryb IMREAD_UNCHANGED tego nie robi.
    return cv2.cvtColor(encoded.decode(cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


@dataclass(frozen=True)
class BinaryLogo:
    """Logo czarno-białe w rozmiarze profilu i próg, którym je zbinaryzowano."""

    image: np.ndarray
    threshold: int
    automatic: bool

    @property
    def white_fraction(self) -> float:
        """Udział pikseli białych (bitów ``1``)."""
        return float(np.mean(self.image > 0))

    def describe_threshold(self) -> str:
        """Próg w postaci do wyświetlenia: ``Otsu 127`` albo ``stały 200``."""
        return f"{'Otsu' if self.automatic else 'stały'} {self.threshold}"


def binarize_logo(
    logo: np.ndarray, profile: PayloadProfile, threshold: int | None = None, invert: bool = False
) -> BinaryLogo:
    """Sprowadza logo do obrazu czarno-białego ``(side, side)`` profilu.

    Kolejność: binaryzacja w pełnej rozdzielczości (piksel jaśniejszy od progu jest biały),
    dopełnienie do kwadratu kolorem tła, skalowanie maski do boku profilu z progiem 0,5.

    Args:
        logo: Obraz szary ``(H, W)`` lub RGB ``(H, W, 3)``, ``uint8``.
        profile: Profil ładunku wyznaczający bok logo.
        threshold: Próg ``0..254``; ``None`` – próg Otsu.
        invert: Zamiana czerni i bieli po binaryzacji.

    Returns:
        Logo ``(side, side)`` z wartościami ``{0, 255}`` i zastosowany próg.

    Raises:
        ValueError: Próg spoza ``0..254`` lub nieobsługiwany kształt logo.
    """
    gray = _as_grayscale(logo)
    level = _otsu_threshold(gray) if threshold is None else _require_threshold(threshold)
    mask = gray > level
    if invert:
        mask = ~mask
    scaled = _scale_mask(_pad_to_square(mask), profile.side)
    return BinaryLogo(image=scaled.astype(np.uint8) * GRAY_LEVEL_MAX, threshold=level, automatic=threshold is None)


def logo_to_bits(logo: np.ndarray, profile: PayloadProfile) -> np.ndarray:
    """Zamienia logo na ładunek: ``binarize_logo`` z progiem Otsu, spłaszczenie wierszami.

    Piksel jaśniejszy od progu Otsu daje bit ``1``.

    Args:
        logo: Obraz szary ``(H, W)`` lub RGB ``(H, W, 3)``, ``uint8``.
        profile: Profil ładunku wyznaczający bok logo.

    Returns:
        Wektor ``uint8`` o kształcie ``(profile.n_bits,)`` z wartościami ``{0, 1}``.
    """
    return (binarize_logo(logo, profile).image > 0).flatten().astype(np.uint8)


def bits_to_logo(bits: np.ndarray, profile: PayloadProfile) -> np.ndarray:
    """Odtwarza obraz logo ``(side, side)`` z wartościami ``{0, 255}`` z wektora bitów.

    Raises:
        ValueError: Długość wektora różna od ``profile.n_bits`` lub wartości spoza ``{0, 1}``.
    """
    flat = _require_bit_vector(bits, profile.n_bits)
    return (flat.reshape(profile.side, profile.side) * 255).astype(np.uint8)


def random_bits(image_name: str, profile: PayloadProfile, seed: int = DEFAULT_RANDOM_SEED) -> np.ndarray:
    """Generuje deterministyczny ładunek losowy dla danego obrazu.

    Ziarno generatora to ``[seed, crc32(rdzeń_nazwy)]``, gdzie rdzeń to nazwa pliku
    bez katalogu i rozszerzenia. Dzięki temu ``datasets/boss/1.pgm`` i jego kopia
    ``0_cover/1.png`` w sesji dostają ten sam ładunek.

    Raises:
        ValueError: Ujemne ``seed`` lub pusta nazwa obrazu.
    """
    if seed < 0:
        raise ValueError(f"Ziarno ładunku musi być nieujemne, otrzymano: {seed}.")
    name_stem = Path(image_name).stem
    if not name_stem:
        raise ValueError("Nazwa obrazu dla ładunku random nie może być pusta.")
    rng = np.random.default_rng([seed, zlib.crc32(name_stem.encode("utf-8"))])
    return rng.integers(0, 2, size=profile.n_bits, dtype=np.uint8)


@dataclass(frozen=True)
class DecodedSignature:
    """Wynik dekodowania podpisu kodem powtórzeniowym z głosowaniem większościowym."""

    bits: np.ndarray
    copies: int
    ties: int


def clean_signature_text(text: str) -> str:
    """Treść podpisu bez białych znaków na brzegach (``str.strip``) – postać zapisywana w manifeście i haszowana.

    Spacje i znaki nowej linii wewnątrz tekstu pozostają bez zmian.

    Raises:
        ValueError: Wartość nie jest tekstem.
    """
    if not isinstance(text, str):
        raise ValueError(f"Treść podpisu musi być tekstem, otrzymano: {type(text).__name__}.")
    return text.strip()


def signature_bits(text: str, n_bits: int = DEFAULT_SIGNATURE_BITS) -> np.ndarray:
    """Wyznacza ``n_bits`` bitów (MSB-first) skrótu SHA3-256 tekstu po obcięciu białych znaków i normalizacji NFC.

    Skrót FIPS 202 jest obcinany do ``n_bits`` skrajnych lewych bitów (NIST SP 800-107 Rev. 1).
    Białe znaki na brzegach (``clean_signature_text``) nie zmieniają podpisu.

    Raises:
        ValueError: Pusty tekst (lub same białe znaki), tekst ponad ``SIGNATURE_TEXT_MAX_CHARS``
            albo długość ``n_bits`` spoza ``SIGNATURE_LENGTHS``.
    """
    normalized = _validate_signature_text(text)
    length = _validate_signature_length(n_bits)
    digest = hashlib.sha3_256(normalized.encode("utf-8")).digest()
    unpacked = np.unpackbits(np.frombuffer(digest, dtype=np.uint8), bitorder="big")
    return unpacked[:length].copy()


def signature_hex(bits: np.ndarray) -> str:
    """Zapisuje wektor bitów podpisu w postaci szesnastkowej (``L / 4`` małych cyfr, MSB-first).

    Raises:
        ValueError: Długość spoza ``SIGNATURE_LENGTHS`` lub wartości spoza ``{0, 1}``.
    """
    flat = _require_nonempty_bits(bits)
    _validate_signature_length(int(flat.size))
    return np.packbits(flat, bitorder="big").tobytes().hex()


def signature_from_hex(digest: str) -> np.ndarray:
    """Odtwarza wektor bitów ``uint8`` z zapisu szesnastkowego (``L / 4`` cyfr, MSB-first).

    Raises:
        ValueError: Niepoprawny zapis szesnastkowy lub długość spoza ``SIGNATURE_LENGTHS``.
    """
    if not isinstance(digest, str) or not digest:
        raise ValueError("Skrót szesnastkowy podpisu nie może być pusty.")
    n_bits = len(digest) * 4
    if n_bits not in SIGNATURE_LENGTHS or any(ch not in HEX_DIGITS for ch in digest):
        allowed = ", ".join(str(length // 4) for length in SIGNATURE_LENGTHS)
        raise ValueError(f"Oczekiwano zapisu szesnastkowego o długości {allowed} cyfr, otrzymano: {digest!r}.")
    raw = bytes.fromhex(digest)
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big").copy()


def repeat_signature(signature: np.ndarray, n_bits: int) -> np.ndarray:
    """Powiela podpis na nośniku o długości ``n_bits``: kopia ``k`` leży na ``k·L … k·L + L − 1``.

    Raises:
        ValueError: Niepoprawny wektor bitów, niedodatnie ``n_bits`` lub ``n_bits`` niepodzielne przez ``L``.
    """
    flat = _require_nonempty_bits(signature)
    length = int(flat.size)
    target = _require_positive_int(n_bits, "długość nośnika n_bits")
    if target % length != 0:
        raise ValueError(f"Długość nośnika ({target}) musi być wielokrotnością długości podpisu ({length}).")
    return np.tile(flat, target // length).astype(np.uint8)


def decode_signature(
    carrier: np.ndarray, signature_length: int, capacity_bits: int | None = None
) -> DecodedSignature:
    """Dekoduje podpis głosowaniem większościowym pełnych kopii w obrębie ``capacity_bits``.

    Przy parzystej liczbie kopii remis (połowa zer i połowa jedynek) rozstrzyga kopia pierwsza,
    a liczba pozycji z remisem trafia do ``ties``.

    Raises:
        ValueError: Niepoprawny wektor bitów, niepoprawne parametry albo ``r_eff = 0`` pełnych kopii.
    """
    flat = _require_nonempty_bits(carrier)
    length = _require_positive_int(signature_length, "długość podpisu L")
    usable = int(flat.size)
    if capacity_bits is not None:
        if isinstance(capacity_bits, bool) or not isinstance(capacity_bits, (int, np.integer)) or int(capacity_bits) < 0:
            raise ValueError(f"Pojemność capacity_bits musi być nieujemną liczbą całkowitą, otrzymano: {capacity_bits!r}.")
        usable = min(usable, int(capacity_bits))
    copies = usable // length
    if copies < 1:
        raise ValueError(
            f"Pojemność ({usable} bitów) nie mieści ani jednej pełnej kopii podpisu o długości {length} bitów."
        )
    matrix = flat[: copies * length].reshape(copies, length)
    ones = matrix.sum(axis=0, dtype=np.int64)
    is_tie = (2 * ones) == copies
    majority = (2 * ones > copies).astype(np.uint8)
    decoded = np.where(is_tie, matrix[0], majority).astype(np.uint8)
    return DecodedSignature(bits=decoded, copies=copies, ties=int(np.sum(is_tie)))


def _validate_signature_text(text: str) -> str:
    cleaned = clean_signature_text(text)
    if not cleaned:
        raise ValueError("Treść podpisu nie może być pusta ani składać się wyłącznie z białych znaków.")
    if len(cleaned) > SIGNATURE_TEXT_MAX_CHARS:
        raise ValueError(
            f"Treść podpisu przekracza limit {SIGNATURE_TEXT_MAX_CHARS} znaków (otrzymano: {len(cleaned)})."
        )
    return unicodedata.normalize("NFC", cleaned)


def _validate_signature_length(n_bits: int) -> int:
    if isinstance(n_bits, bool) or not isinstance(n_bits, (int, np.integer)) or int(n_bits) not in SIGNATURE_LENGTHS:
        allowed = ", ".join(str(length) for length in SIGNATURE_LENGTHS)
        raise ValueError(f"Długość podpisu L musi należeć do {{{allowed}}}, otrzymano: {n_bits!r}.")
    return int(n_bits)


def _require_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"Parametr {name} musi być dodatnią liczbą całkowitą, otrzymano: {value!r}.")
    return int(value)


def _require_nonempty_bits(bits: np.ndarray) -> np.ndarray:
    flat = np.asarray(bits).ravel()
    if flat.size == 0:
        raise ValueError("Wektor bitów nie może być pusty.")
    if not np.isin(flat, (0, 1)).all():
        raise ValueError("Wektor bitów może zawierać wyłącznie wartości 0 i 1.")
    return flat.astype(np.uint8)


def _has_alpha(decoded: np.ndarray) -> bool:
    return decoded.ndim == 3 and decoded.shape[2] == ALPHA_IMAGE_CHANNELS


def _composite_on_white(bgra: np.ndarray) -> np.ndarray:
    # Kompozycja „over” na białym tle: C = α·C_obraz + (1 − α)·1 w skali [0, 1] głębi pliku (8 lub 16 bitów).
    full_scale = float(np.iinfo(bgra.dtype).max) if np.issubdtype(bgra.dtype, np.integer) else 1.0
    color_rgb = bgra[..., 2::-1].astype(np.float64) / full_scale
    alpha = bgra[..., 3:].astype(np.float64) / full_scale
    composite = color_rgb * alpha + (1.0 - alpha)
    return np.clip(np.round(composite * GRAY_LEVEL_MAX), 0, GRAY_LEVEL_MAX).astype(np.uint8)


def _as_grayscale(logo: np.ndarray) -> np.ndarray:
    if not isinstance(logo, np.ndarray) or logo.dtype != np.uint8:
        raise TypeError("Logo musi być obiektem numpy.ndarray typu uint8.")
    if logo.ndim == 2:
        return logo
    if logo.ndim == 3 and logo.shape[2] == 3:
        return cv2.cvtColor(logo, cv2.COLOR_RGB2GRAY)
    raise ValueError(f"Oczekiwano logo szarego (H, W) lub RGB (H, W, 3), otrzymano: {logo.shape}.")


def _otsu_threshold(gray: np.ndarray) -> int:
    level, _ = cv2.threshold(gray, 0, GRAY_LEVEL_MAX, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(level)


def _require_threshold(threshold: int) -> int:
    if not 0 <= threshold < GRAY_LEVEL_MAX:
        raise ValueError(f"Próg binaryzacji musi należeć do 0..{GRAY_LEVEL_MAX - 1}, otrzymano: {threshold}.")
    return int(threshold)


def _pad_to_square(mask: np.ndarray) -> np.ndarray:
    """Dopełnia maskę do kwadratu wartością przeważającą na brzegu, aby skalowanie nie zmieniło proporcji."""
    height, width = mask.shape
    if height == width:
        return mask
    border = np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    background = bool(np.mean(border) >= SCALED_MASK_THRESHOLD)
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    square = np.full((side, side), background)
    square[top : top + height, left : left + width] = mask
    return square


def _scale_mask(mask: np.ndarray, side: int) -> np.ndarray:
    """Skaluje maskę binarną: przy zmniejszaniu udział bieli w polu piksela, przy powiększaniu najbliższy sąsiad."""
    interpolation = cv2.INTER_AREA if mask.shape[0] >= side else cv2.INTER_NEAREST
    scaled = cv2.resize(mask.astype(np.float32), (side, side), interpolation=interpolation)
    return scaled >= SCALED_MASK_THRESHOLD


def _require_bit_vector(bits: np.ndarray, expected_length: int) -> np.ndarray:
    flat = np.asarray(bits).ravel()
    if flat.size != expected_length:
        raise ValueError(f"Oczekiwano {expected_length} bitów, otrzymano: {flat.size}.")
    if not np.isin(flat, (0, 1)).all():
        raise ValueError("Wektor bitów może zawierać wyłącznie wartości 0 i 1.")
    return flat.astype(np.uint8)
