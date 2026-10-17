"""Configuração lida das variáveis de ambiente (nunca de arquivos versionados)."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

SAMPLE_DATA_DIR = Path(__file__).resolve().parent.parent / "sample_data"
DEFAULT_ORIGINS = ("http://localhost:3000",)


@dataclass(frozen=True)
class Settings:
    supabase_url: Optional[str] = None
    supabase_anon_key: Optional[str] = None
    supabase_service_key: Optional[str] = None
    ingest_token: Optional[str] = None
    allowed_origins: tuple[str, ...] = field(default=DEFAULT_ORIGINS)
    data_dir: Path = SAMPLE_DATA_DIR

    @property
    def uses_supabase(self) -> bool:
        return bool(self.supabase_url and self.supabase_anon_key)


def load_settings() -> Settings:
    origins = os.environ.get("ALLOWED_ORIGINS", "")
    return Settings(
        supabase_url=os.environ.get("SUPABASE_URL") or None,
        supabase_anon_key=os.environ.get("SUPABASE_ANON_KEY") or None,
        supabase_service_key=os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or None,
        ingest_token=os.environ.get("INGEST_TOKEN") or None,
        allowed_origins=tuple(o.strip() for o in origins.split(",") if o.strip()) or DEFAULT_ORIGINS,
        data_dir=Path(os.environ.get("SPOTAI_DATA_DIR", SAMPLE_DATA_DIR)),
    )
