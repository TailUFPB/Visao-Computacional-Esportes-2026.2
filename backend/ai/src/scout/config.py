"""Configuração do Scout: canais monitorados e limites, lidos de um arquivo TOML."""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from .quality import QualityThresholds

ChannelKind = Literal["partner", "third_party"]
Confidence = Literal["low", "medium", "high"]
TriageProvider = Literal["featherless", "anthropic"]

CHANNEL_ID_PREFIX = "UC"
CONFIDENCE_ORDER: tuple[Confidence, ...] = ("low", "medium", "high")
DEFAULT_CONFIG_PATH = Path("scout/channels.toml")
DEFAULT_DB_PATH = Path("scout/scout.db")
DEFAULT_REPORTS_DIR = Path("scout/reports")
DEFAULT_WORK_DIR = Path("scout/work")
DEFAULT_LOCK_PATH = Path("scout/scout.lock")


class ConfigError(ValueError):
    """O arquivo de configuração está ausente ou inválido."""


@dataclass(frozen=True)
class ChannelConfig:
    channel_id: str
    name: str
    kind: ChannelKind
    league: str | None = None
    # Só baixa do YouTube quando o dono do canal autorizou; o padrão é o parceiro entregar o arquivo.
    allow_download: bool = False
    # Pasta onde o parceiro deixa os arquivos originais (por exemplo, uma pasta sincronizada do Drive).
    file_source: str | None = None
    # Calibrações feitas neste mesmo local e câmera; só são reaproveitadas se o enquadramento conferir.
    calibrations: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScoutConfig:
    channels: tuple[ChannelConfig, ...]
    # Buscas por palavra-chave para achar canais de terceiros; cada uma custa 100 unidades de cota.
    search_queries: tuple[str, ...] = ()
    max_uploads_per_channel: int = 25
    max_search_results: int = 25
    min_duration_s: int = 300
    triage_min_confidence: Confidence = "high"
    max_triage_per_run: int = 50
    triage_provider: TriageProvider = "featherless"
    # None usa o modelo padrão do provedor.
    triage_model: str | None = None
    # Teto de gasto da triagem por execução; ao atingir, o resto fica para a próxima.
    triage_budget_usd_per_run: float = 0.05
    # Com saldo abaixo disto a triagem não roda (só vale para provedores que informam saldo).
    min_credits_usd: float = 1.0
    # Cada jogo ocupa a GPU por dezenas de minutos; o limite cabe numa madrugada.
    max_jobs_per_run: int = 3
    # Argumentos extras para o main_3x3.py, por exemplo ["--roster-limit"].
    pipeline_args: tuple[str, ...] = ()
    quality: QualityThresholds = QualityThresholds()

    def channel(self, channel_id: str) -> ChannelConfig | None:
        return next((c for c in self.channels if c.channel_id == channel_id), None)


def _parse_channel(raw: dict[str, Any], index: int) -> ChannelConfig:
    where = f"[[channels]] nº {index + 1}"
    channel_id = raw.get("channel_id", "")
    if not isinstance(channel_id, str) or not channel_id.startswith(CHANNEL_ID_PREFIX):
        raise ConfigError(f"{where}: channel_id precisa ser o id do canal (começa com 'UC'), recebi {channel_id!r}")
    kind = raw.get("kind")
    if kind not in get_args(ChannelKind):
        raise ConfigError(f"{where}: kind precisa ser 'partner' ou 'third_party', recebi {kind!r}")
    allow_download = bool(raw.get("allow_download", False))
    if allow_download and kind != "partner":
        raise ConfigError(f"{where}: allow_download só é aceito em canais 'partner'")
    return ChannelConfig(
        channel_id=channel_id,
        name=str(raw.get("name") or channel_id),
        kind=kind,
        league=raw.get("league"),
        allow_download=allow_download,
        file_source=raw.get("file_source"),
        calibrations=tuple(raw.get("calibrations", ())),
    )


def parse_config(data: dict[str, Any]) -> ScoutConfig:
    channels = tuple(_parse_channel(raw, i) for i, raw in enumerate(data.get("channels", [])))
    ids = [c.channel_id for c in channels]
    if len(ids) != len(set(ids)):
        raise ConfigError("Há channel_id repetido em [[channels]]")
    settings = data.get("settings", {})
    confidence = settings.get("triage_min_confidence", "high")
    if confidence not in CONFIDENCE_ORDER:
        raise ConfigError(f"triage_min_confidence precisa ser low, medium ou high, recebi {confidence!r}")
    defaults = ScoutConfig(channels=())
    provider = settings.get("triage_provider", defaults.triage_provider)
    if provider not in get_args(TriageProvider):
        raise ConfigError(f"triage_provider precisa ser featherless ou anthropic, recebi {provider!r}")
    try:
        quality = QualityThresholds(**data.get("quality", {}))
    except TypeError as error:
        raise ConfigError(f"[quality] tem um limiar desconhecido: {error}") from error
    return ScoutConfig(
        channels=channels,
        search_queries=tuple(settings.get("search_queries", ())),
        max_uploads_per_channel=int(settings.get("max_uploads_per_channel", defaults.max_uploads_per_channel)),
        max_search_results=int(settings.get("max_search_results", defaults.max_search_results)),
        min_duration_s=int(settings.get("min_duration_s", defaults.min_duration_s)),
        triage_min_confidence=confidence,
        max_triage_per_run=int(settings.get("max_triage_per_run", defaults.max_triage_per_run)),
        triage_provider=provider,
        triage_model=settings.get("triage_model"),
        triage_budget_usd_per_run=float(settings.get("triage_budget_usd_per_run",
                                                     defaults.triage_budget_usd_per_run)),
        min_credits_usd=float(settings.get("min_credits_usd", defaults.min_credits_usd)),
        max_jobs_per_run=int(settings.get("max_jobs_per_run", defaults.max_jobs_per_run)),
        pipeline_args=tuple(settings.get("pipeline_args", ())),
        quality=quality,
    )


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> ScoutConfig:
    if not path.is_file():
        raise ConfigError(f"Configuração não encontrada: {path}. Copie scout/channels.example.toml para {path}.")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path} não é um TOML válido: {error}") from error
    return parse_config(data)
