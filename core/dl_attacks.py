"""Ataki DL: architektury przepisane w PyTorch i inferencja w RAM.

Moduł importuje ``torch`` na poziomie modułu,
dlatego ``core/attack_mgr.py`` importuje go wyłącznie wewnątrz funkcji ataku DL, a 8 ataków
klasycznych działa bez ``torch``. Atak DL nie zna wtyczki ani klucza: jeden przebieg sieci w przód
w ``torch.no_grad()``. Urządzenie wybierane jest automatycznie (GPU, jeśli dostępne, inaczej CPU),
a model ładowany raz na urządzenie. Wagi leżą w ``core/checkpoints/`` (kodeki ``dl_regen`` pobierane
poza Gitem, generator ``dl_adv`` w repozytorium) i są sprawdzane sumą SHA-256 przy pierwszym ładowaniu.

Klasa ``AdversarialGenerator`` (atak ``dl_adv``) jest jedynym źródłem architektury
generatora dla treningu (``training/adversarial_env.py``) i inferencji.
"""

import functools
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from core.image_mgr import split_luminance

CHECKPOINTS_DIR: Path = Path(__file__).resolve().parent / "checkpoints"
PIXEL_MAX: float = 255.0
CUDA_DEVICE: str = "cuda"
CPU_DEVICE: str = "cpu"

REGEN_MODEL: str = "bmshj2018-factorized"
REGEN_WEIGHTS_URL: str = "https://compressai.s3.amazonaws.com/models/v1"
REGEN_KERNEL_SIZE: int = 5
REGEN_STRIDE: int = 2
GDN_BETA_MIN: float = 1e-6
REPARAM_OFFSET: float = 2**-18
HUB_HASH_PREFIX_LENGTH: int = 8
HASH_CHUNK_BYTES: int = 1 << 20

GENERATOR_ARCHITECTURE: str = "residual-unet"
GENERATOR_VERSION: str = "1.0.0"
GENERATOR_BASE_CHANNELS: int = 32
GENERATOR_LEVELS: int = 4
GENERATOR_KERNEL_SIZE: int = 3
GENERATOR_INPUT_CHANNELS: int = 2
EPSILON_MAX: float = 8.0
"""Górna granica budżetu L∞ ε w poziomach jasności (siatka WAVES 2/255–8/255); skala kanału ε/ε_max."""
ADV_GENERATOR_FILE: str = "dl_adv_generator.pt"
ADV_GENERATOR_SHA256: str = "901a3258d9b7425c631310684b3c25c77304b1a2a6f56885a7cec14c62d0082f"
"""Suma SHA-256 wag finalnych generatora po treningu ``training/adversarial_env.py``."""
ADV_EPSILON_DISCRETE: str = "discrete"
ADV_EPSILON_CONTINUOUS: str = "continuous"


@dataclass(frozen=True)
class RegenCheckpoint:
    """Wagi kodeka ``bmshj2018-factorized`` (strata MSE) jednego poziomu jakości model zoo CompressAI."""

    quality: int
    sha256: str
    channels: int
    latent_channels: int

    @property
    def file_name(self) -> str:
        """Nazwa pliku: sufiks to prefiks sumy SHA-256 (konwencja ``torch.hub``, której CompressAI nie sprawdza)."""
        return f"{REGEN_MODEL}-prior-{self.quality}-{self.sha256[:HUB_HASH_PREFIX_LENGTH]}.pth.tar"

    @property
    def path(self) -> Path:
        """Ścieżka docelowa pliku wag w ``core/checkpoints/``."""
        return CHECKPOINTS_DIR / self.file_name

    @property
    def url(self) -> str:
        """Adres pobrania pliku wag z model zoo CompressAI."""
        return f"{REGEN_WEIGHTS_URL}/{self.file_name}"


REGEN_CHECKPOINTS: Mapping[int, RegenCheckpoint] = MappingProxyType(
    {
        checkpoint.quality: checkpoint
        for checkpoint in (
            RegenCheckpoint(1, "446d5c7f56d4d5108dc7fb2532cbe45bbf2e78f1778384b04526a8fcd641f5c5", 128, 192),
            RegenCheckpoint(2, "87279a02c94e25e4f20ed6ac4b451f729d84cffe4966090b2076cf6989fb0d08", 128, 192),
            RegenCheckpoint(3, "5c6f152b2597de5e0f9143e8173d8c0529310aec523d07e9e9ced96825621d82", 128, 192),
            RegenCheckpoint(4, "1ed4405a126e2b9eec3ee82cbc443738c0547c7ea1389204d607273257cf769d", 128, 192),
            RegenCheckpoint(5, "866ba797185ecdc85f8999f1476f99ef427f98faffb2da94a66c9b92a0a95d89", 128, 192),
            RegenCheckpoint(6, "9b02ea3a9a85544d07ba82777dfedc9c36d6f12fba91603004c207b673d826ff", 192, 320),
            RegenCheckpoint(7, "6dfd6734f875c4334079fa9511f795f5dc097e9c3d81cb2f06527068da5ed6f0", 192, 320),
            RegenCheckpoint(8, "5232faa3d90d29dc8dfe49fef3efca12ca1013adc127a7f473fd6156c758f58a", 192, 320),
        )
    }
)
"""Poziomy jakości 1–8 kodeka: pełne sumy SHA-256 i szerokości warstw ``(N, M)`` z model zoo CompressAI."""


class LowerBound(nn.Module):
    """Ograniczenie dolne ``max(x, bound)``; bufor ``bound`` odpowiada kluczowi wag CompressAI."""

    bound: torch.Tensor

    def __init__(self, bound: float) -> None:
        super().__init__()
        self.register_buffer("bound", torch.tensor([bound], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Element tensora nie mniejszy niż ``bound``."""
        return torch.max(x, self.bound)


class NonNegativeParametrizer(nn.Module):
    """Reparametryzacja nieujemna parametrów GDN: ``max(p, bound)² − pedestal`` (CompressAI)."""

    pedestal: torch.Tensor

    def __init__(self, minimum: float = 0.0) -> None:
        super().__init__()
        pedestal = REPARAM_OFFSET**2
        self.register_buffer("pedestal", torch.tensor([pedestal], dtype=torch.float32))
        self.lower_bound = LowerBound((minimum + pedestal) ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Wartość nieujemna parametru przechowywanego w postaci reparametryzowanej."""
        return self.lower_bound(x) ** 2 - self.pedestal


class GDN(nn.Module):
    """Uogólniona normalizacja dywizyjna GDN i jej odwrotność IGDN (Ballé, Laparra, Simoncelli 2016)."""

    def __init__(self, channels: int, inverse: bool = False) -> None:
        super().__init__()
        self.inverse = inverse
        self.beta_reparam = NonNegativeParametrizer(minimum=GDN_BETA_MIN)
        self.beta = nn.Parameter(torch.ones(channels))
        self.gamma_reparam = NonNegativeParametrizer()
        self.gamma = nn.Parameter(torch.eye(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """GDN: ``y_i = x_i / sqrt(β_i + Σ_j γ_ij·x_j²)``; IGDN mnoży przez pierwiastek zamiast dzielić."""
        channels = x.size(1)
        beta = self.beta_reparam(self.beta)
        gamma = self.gamma_reparam(self.gamma).reshape(channels, channels, 1, 1)
        norm = F.conv2d(x**2, gamma, beta)
        return x * (torch.sqrt(norm) if self.inverse else torch.rsqrt(norm))


class FactorizedPriorCodec(nn.Module):
    """Kodek ``bmshj2018-factorized`` (Ballé i in., ICLR 2018) bez kodowania entropijnego.

    ``x̂ = clamp(g_s(round(g_a(x) − m) + m), 0, 1)``, gdzie ``m`` to mediany kanałów wąskiego
    gardła (``entropy_bottleneck.quantiles[:, :, 1]``). Kodowanie entropijne jest bezstratne,
    więc jego pominięcie nie zmienia ``x̂``.
    """

    medians: torch.Tensor

    def __init__(self, channels: int, latent_channels: int) -> None:
        super().__init__()
        self.g_a = nn.Sequential(
            _conv(3, channels),
            GDN(channels),
            _conv(channels, channels),
            GDN(channels),
            _conv(channels, channels),
            GDN(channels),
            _conv(channels, latent_channels),
        )
        self.g_s = nn.Sequential(
            _deconv(latent_channels, channels),
            GDN(channels, inverse=True),
            _deconv(channels, channels),
            GDN(channels, inverse=True),
            _deconv(channels, channels),
            GDN(channels, inverse=True),
            _deconv(channels, 3),
        )
        self.register_buffer("medians", torch.zeros(1, latent_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Rekonstrukcja ``x̂`` obrazu ``x`` (B×3×H×W, wartości w [0, 1])."""
        latent = self.g_a(x)
        # Kwantyzacja ewaluacyjna CompressAI (tryb "dequantize"): zaokrąglenie względem mediany kanału, bez szumu.
        quantized = torch.round(latent - self.medians) + self.medians
        return self.g_s(quantized).clamp(0.0, 1.0)


class AdversarialGenerator(nn.Module):
    """Generator ataku ``dl_adv``: residual U-Net na luminancji z budżetem L∞ ``ε``.

    Wejście to kanał ``Y/255`` i stały kanał ``ε/ε_max``, wyjście – perturbacja
    ``δ_Y = ε·tanh(G)``, więc ``|δ_Y| ≤ ε`` wynika z konstrukcji, a nie ze straty. Poziomy mają
    ``base_channels·2^l`` kanałów (32–256), w dół max-pooling, w górę splot transponowany 2x2
    i połączenia pomijające. Ostatnia warstwa 1x1 startuje od zer (atak tożsamościowy, ``δ = 0``),
    pozostałe sploty – od inicjalizacji He.
    Bok obrazu musi dzielić się przez ``2^(levels − 1)``.
    """

    def __init__(self, base_channels: int = GENERATOR_BASE_CHANNELS, levels: int = GENERATOR_LEVELS) -> None:
        super().__init__()
        widths = [base_channels * 2**level for level in range(levels)]
        inputs = [GENERATOR_INPUT_CHANNELS, *widths[:-1]]
        self.encoders = nn.ModuleList(_double_conv(source, width) for source, width in zip(inputs, widths, strict=True))
        coarse_to_fine = list(reversed(widths))
        self.upsamplers = nn.ModuleList(
            nn.ConvTranspose2d(coarse, fine, kernel_size=2, stride=2)
            for coarse, fine in zip(coarse_to_fine, coarse_to_fine[1:])
        )
        self.decoders = nn.ModuleList(_double_conv(2 * fine, fine) for fine in coarse_to_fine[1:])
        self.output = nn.Conv2d(widths[0], 1, kernel_size=1)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        # He (std = sqrt(2/N), N – wejścia neuronu) jak w U-Net (Ronneberger i in. 2015, §3): domyślna
        # inicjalizacja PyTorch bez normalizacji wygasza aktywacje do RMS ≈ 0,03 przed warstwą wyjściową,
        # a wtedy δ < 0,5 znika po zaokrągleniu i generator nie opuszcza ataku tożsamościowego.
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)) and module is not self.output:
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, luminance: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
        """Perturbacja ``δ_Y`` ``(B, H, W)`` w poziomach jasności (float32).

        Args:
            luminance: Kanał Y ``(B, H, W)`` w poziomach jasności [0, 255].
            epsilon: Budżet ``(B,)`` w poziomach jasności, ``0 ≤ ε ≤ ε_max``.
        """
        budget = epsilon.reshape(-1, 1, 1, 1).to(luminance.dtype)
        features = torch.cat(
            [luminance[:, None] / PIXEL_MAX, (budget / EPSILON_MAX).expand(-1, 1, *luminance.shape[1:])], dim=1
        )
        skips: list[torch.Tensor] = []
        for level, encoder in enumerate(self.encoders):
            features = encoder(features if level == 0 else F.max_pool2d(features, 2))
            skips.append(features)
        for upsampler, decoder, skip in zip(self.upsamplers, self.decoders, reversed(skips[:-1]), strict=True):
            features = decoder(torch.cat([upsampler(features), skip], dim=1))
        raw = self.output(features)[:, 0].float()
        return epsilon.reshape(-1, 1, 1).float() * torch.tanh(raw)


def inference_device() -> torch.device:
    """Urządzenie ataków DL: GPU, jeśli ``torch.cuda.is_available()``, inaczej CPU.

    Na GPU włącza deterministyczne algorytmy cuDNN (wynik powtarzalny w obrębie urządzenia)
    i sploty w pełnej precyzji FP32 zamiast TF32.
    """
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # TF32 (domyślny dla splotów cuDNN na GPU Ampere i nowszych) przesuwa latent o ~1e-2, więc zaokrąglenie
        # round(y − m) zmienia się dla ~5% wartości obrazu (do 23 poziomów jasności względem CPU); FP32 – ~0,01%.
        torch.backends.cudnn.allow_tf32 = False
        return torch.device(CUDA_DEVICE)
    return torch.device(CPU_DEVICE)


def device_label() -> str:
    """Urządzenie ataków DL do środowiska ``manifest.json``: ``cpu`` albo ``cuda (<nazwa GPU>)``."""
    device = inference_device()
    if device.type == CUDA_DEVICE:
        return f"{CUDA_DEVICE} ({torch.cuda.get_device_name(device)})"
    return CPU_DEVICE


def regenerate(image: np.ndarray, quality: int) -> np.ndarray:
    """Atak ``dl_regen`` (Regen-VAE wg WAVES): kompresja i rekonstrukcja kodekiem poziomu ``quality``.

    Obraz RGB ``uint8`` trafia do kodeka jako ``float32`` w [0, 1], a wynik wraca jako
    ``round(255·x̂)``. Obraz 2-D (kanał Y) jest powielany do 3 kanałów, a wynik sprowadzany
    do luminancji pomostem ``image_mgr.split_luminance``.

    Raises:
        FileNotFoundError: Brak pliku wag poziomu ``quality`` w ``core/checkpoints/``.
        ValueError: Suma SHA-256 pliku wag niezgodna z ``REGEN_CHECKPOINTS``.
    """
    rgb = np.repeat(image[..., np.newaxis], 3, axis=2) if image.ndim == 2 else np.ascontiguousarray(image)
    device = inference_device()
    codec = _regen_codec(quality, device.type)
    with torch.no_grad():
        batch = torch.from_numpy(rgb).to(device).permute(2, 0, 1).unsqueeze(0).float() / PIXEL_MAX
        reconstructed = codec(batch)[0].permute(1, 2, 0).cpu().numpy()
    attacked = np.clip(np.round(reconstructed * PIXEL_MAX), 0, PIXEL_MAX).astype(np.uint8)
    return split_luminance(attacked)[0] if image.ndim == 2 else attacked


def perturb_luminance(image: np.ndarray, epsilon: float) -> np.ndarray:
    """Atak ``dl_adv``: perturbacja luminancji ``δ_Y = ε·tanh(G(Y, ε))`` wyuczonego generatora.

    Generator dostaje kanał Y obrazu: obraz 2-D wprost, obraz RGB przez pomost
    ``image_mgr.split_luminance``. Na obrazie RGB ta sama ``δ_Y`` trafia do R, G i B, więc Cb i Cr
    nie zmieniają się (z dokładnością do zaokrąglenia), a obraz szary pozostaje szary. Wynik
    ``clip(round(I + δ_Y))`` w float32 jest liczony jak w ocenie treningowej (``training/adversarial_env.py``),
    stąd ``max |I_a − I| ≤ ⌈ε⌉``, a ``ε = 0`` zwraca obraz bez zmian.

    Raises:
        FileNotFoundError: Brak pliku ``core/checkpoints/dl_adv_generator.pt``.
        ValueError: Suma SHA-256 pliku różna od ``ADV_GENERATOR_SHA256`` albo metadane checkpointu
            (architektura, wersja, zakres ``ε``) niezgodne z generatorem z tego modułu.
    """
    device = inference_device()
    generator = _adversarial_generator(device.type)
    luminance = np.ascontiguousarray(image) if image.ndim == 2 else split_luminance(image)[0]
    with torch.no_grad():
        budget = torch.tensor([float(epsilon)], dtype=torch.float32, device=device)
        delta = generator(torch.from_numpy(luminance).to(device).float().unsqueeze(0), budget)[0]
        pixels = torch.from_numpy(np.ascontiguousarray(image)).to(device).float()
        shift = delta if image.ndim == 2 else delta.unsqueeze(-1)
        attacked = torch.clamp(torch.round(pixels + shift), 0.0, PIXEL_MAX).to(torch.uint8)
    return attacked.cpu().numpy()


def adversarial_generator_path() -> Path:
    """Ścieżka wag generatora ``dl_adv`` w ``core/checkpoints/``."""
    return CHECKPOINTS_DIR / ADV_GENERATOR_FILE


def generator_signature() -> dict[str, Any]:
    """Architektura generatora wymagana w metadanych checkpointu ``dl_adv``."""
    return {
        "architecture": GENERATOR_ARCHITECTURE,
        "version": GENERATOR_VERSION,
        "base_channels": GENERATOR_BASE_CHANNELS,
        "levels": GENERATOR_LEVELS,
        "epsilon_max": EPSILON_MAX,
    }


@functools.lru_cache(maxsize=None)
def _adversarial_generator(device_type: str) -> AdversarialGenerator:
    """Generator ``dl_adv`` ładowany raz na urządzenie (bufor procesu) po kontroli SHA-256 i metadanych."""
    path = adversarial_generator_path()
    recovery = (
        "Plik jest częścią repozytorium (wyjątek w .gitignore): "
        f"przywróć go poleceniem git checkout -- core/checkpoints/{ADV_GENERATOR_FILE}."
    )
    saved = _verified_state(path, ADV_GENERATOR_SHA256, recovery)
    generator = AdversarialGenerator()
    generator.load_state_dict(_generator_state(saved, path.name))
    generator.requires_grad_(False)
    return generator.eval().to(device_type)


def _generator_state(saved: Mapping[str, Any], file_name: str) -> Mapping[str, torch.Tensor]:
    """``state_dict`` generatora z checkpointu ``{"state_dict", "meta"}`` po kontroli metadanych.

    Raises:
        ValueError: Brak kluczy checkpointu, architektura, wersja, rozmiar albo ``ε_max`` inne niż
            w ``generator_signature()`` lub zakres ``ε_train`` niesięgający ``ε_max``.
    """
    meta = saved.get("meta")
    if not isinstance(meta, Mapping) or not isinstance(saved.get("state_dict"), Mapping):
        raise ValueError(f"Plik {file_name} nie jest checkpointem generatora dl_adv (wymagane klucze state_dict i meta).")
    expected = generator_signature()
    found = {name: meta.get(name) for name in expected}
    if found != expected:
        raise ValueError(f"Metadane wag {file_name} nie pasują do generatora z core.dl_attacks: {found} ≠ {expected}.")
    _require_training_budgets(meta.get("epsilon_train"), file_name)
    return saved["state_dict"]


def _require_training_budgets(epsilon_train: Any, file_name: str) -> None:
    """Budżety ``ε_train`` checkpointu leżą w ``[0, ε_max]`` i sięgają ``ε_max``.

    Parametr ``epsilon`` ataku (0–``ε_max``) nie wychodzi więc poza zakres treningu. Budżet poniżej
    najmniejszego ``ε_train`` jest dotrzymany z konstrukcji (``δ = ε·tanh(G)``), a skuteczność
    generatora jest tam interpolacją w stronę ataku tożsamościowego ``ε = 0``.

    Raises:
        ValueError: Nieznany tryb ``ε_train``, budżet spoza ``[0, ε_max]`` albo maksimum różne od ``ε_max``.
    """
    budget_key = {ADV_EPSILON_DISCRETE: "values", ADV_EPSILON_CONTINUOUS: "range"}
    budgets = None
    if isinstance(epsilon_train, Mapping) and epsilon_train.get("mode") in budget_key:
        budgets = epsilon_train.get(budget_key[epsilon_train["mode"]])
    valid = (
        isinstance(budgets, list | tuple)
        and len(budgets) > 0
        and all(_is_budget(value) for value in budgets)
        and max(budgets) == EPSILON_MAX
    )
    if not valid:
        raise ValueError(
            f"Zakres ε_train w metadanych wag {file_name} ({epsilon_train!r}) musi leżeć w [0, {EPSILON_MAX:g}] "
            f"i sięgać {EPSILON_MAX:g} – górnej granicy parametru epsilon ataku dl_adv."
        )


def _is_budget(value: Any) -> bool:
    """Liczba (nie ``bool``) z przedziału ``[0, ε_max]``."""
    return isinstance(value, float | int) and not isinstance(value, bool) and 0.0 <= value <= EPSILON_MAX


@functools.lru_cache(maxsize=None)
def _regen_codec(quality: int, device_type: str) -> FactorizedPriorCodec:
    """Kodek poziomu ``quality`` ładowany raz na urządzenie (bufor procesu)."""
    checkpoint = REGEN_CHECKPOINTS[quality]
    state = _verified_state(
        checkpoint.path, checkpoint.sha256, f"Pobierz {checkpoint.url} i zapisz jako {checkpoint.path}."
    )
    codec = FactorizedPriorCodec(checkpoint.channels, checkpoint.latent_channels)
    codec.load_state_dict(_codec_state(state))
    codec.requires_grad_(False)
    return codec.eval().to(device_type)


def _codec_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Wagi ``g_a``, ``g_s`` i mediany wąskiego gardła z ``state_dict`` modelu CompressAI."""
    codec_state = {key: value for key, value in state.items() if key.startswith(("g_a.", "g_s."))}
    quantiles = state["entropy_bottleneck.quantiles"]
    codec_state["medians"] = quantiles[:, 0, 1].reshape(1, -1, 1, 1)
    return codec_state


def _verified_state(path: Path, sha256: str, recovery: str) -> dict[str, Any]:
    """Zawartość pliku wag (``torch.load`` z ``weights_only=True``) po sprawdzeniu pełnej sumy SHA-256.

    Raises:
        FileNotFoundError: Brak pliku ``path`` (komunikat podaje ścieżkę i sposób odtworzenia ``recovery``).
        ValueError: Suma SHA-256 pliku różna od ``sha256``.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Brak pliku wag ataku DL: {path}. {recovery}")
    digest = file_sha256(path)
    if digest != sha256:
        raise ValueError(f"Suma SHA-256 pliku wag {path.name} to {digest}, oczekiwano {sha256}.")
    return torch.load(path, map_location=CPU_DEVICE, weights_only=True)


def file_sha256(path: Path) -> str:
    """Suma SHA-256 zawartości pliku (szesnastkowo) liczona fragmentami."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _conv(in_channels: int, out_channels: int) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels, out_channels, REGEN_KERNEL_SIZE, stride=REGEN_STRIDE, padding=REGEN_KERNEL_SIZE // 2
    )


def _double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    """Dwa sploty 3x3 z ReLU (blok poziomu U-Net); bez normalizacji, która usuwałaby stały kanał ε."""
    padding = GENERATOR_KERNEL_SIZE // 2
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, GENERATOR_KERNEL_SIZE, padding=padding),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, GENERATOR_KERNEL_SIZE, padding=padding),
        nn.ReLU(inplace=True),
    )


def _deconv(in_channels: int, out_channels: int) -> nn.ConvTranspose2d:
    return nn.ConvTranspose2d(
        in_channels,
        out_channels,
        REGEN_KERNEL_SIZE,
        stride=REGEN_STRIDE,
        padding=REGEN_KERNEL_SIZE // 2,
        output_padding=REGEN_STRIDE - 1,
    )
