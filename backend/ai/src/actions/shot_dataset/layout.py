"""Layout em disco do dataset de clipes, split por jogo e manifesto de versão.

data/shooting/                 (fora do git — ver docs/modelos/arremesso.md)
├── tracks/<game_id>.npz       cache de detecção + track + pose por jogo
├── clips.csv                  candidatos e rótulos manuais
├── splits.json                jogos de treino, validação e teste
├── rims.json                  posição do aro por jogo (por trecho, se a câmera troca)
├── camera_cuts.json           trocas de câmera por jogo (camera_cuts.py; refeito sozinho)
├── sweeps.json                varredura do jogo inteiro: até onde cada jogo foi assistido
├── duplicates_reviewed.json   pares de arremessos próximos já conferidos (não são duplicata)
├── window_cache/              janelas do replay por jogo (window_cache.py; refeito sozinho, pode apagar)
├── ball/<game_id>.npz         bola e aro com limiar baixo nas janelas pós-release
├── outcome_features.csv       movimento da rede por arremesso (acerto/erro sem precisar do vídeo)
└── MANIFEST.json              versão congelada: hashes e contagens
"""

import hashlib
import json
import subprocess
import numpy as np

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Union

from .clips import load_clips

DEFAULT_DATASET_DIR = Path("data/shooting")


@dataclass(frozen=True)
class ShotDatasetLayout:
    root: Path = DEFAULT_DATASET_DIR

    @property
    def tracks_dir(self) -> Path:
        return self.root / "tracks"

    @property
    def clips_csv(self) -> Path:
        return self.root / "clips.csv"

    @property
    def splits_json(self) -> Path:
        return self.root / "splits.json"

    @property
    def rims_json(self) -> Path:
        return self.root / "rims.json"

    @property
    def camera_cuts_json(self) -> Path:
        return self.root / "camera_cuts.json"

    @property
    def sweeps_json(self) -> Path:
        return self.root / "sweeps.json"

    @property
    def duplicates_json(self) -> Path:
        return self.root / "duplicates_reviewed.json"

    @property
    def ball_dir(self) -> Path:
        """Cache de bola por jogo (acerto/erro): data/shooting/ball/<jogo>.npz."""
        return self.root / "ball"

    @property
    def outcome_features_csv(self) -> Path:
        return self.root / "outcome_features.csv"

    @property
    def manifest_json(self) -> Path:
        return self.root / "MANIFEST.json"

    def tracks_path(self, game_id: str) -> Path:
        return self.tracks_dir / f"{game_id}.npz"

    def ball_path(self, game_id: str) -> Path:
        return self.ball_dir / f"{game_id}.npz"

    def game_ids(self) -> List[str]:
        return sorted(p.stem for p in self.tracks_dir.glob("*.npz"))


@dataclass(frozen=True)
class GameSplit:
    """Treino, validação e teste separados por jogo — nenhum jogo aparece em dois lados.

    O teste fica fora do treino e da escolha de limiar: só é medido no fim.
    """
    train: List[str]
    val: List[str]
    test: List[str] = field(default_factory=list)

    def __post_init__(self):
        sides = (("treino", self.train), ("validação", self.val), ("teste", self.test))
        for i, (name_a, a) in enumerate(sides):
            for name_b, b in sides[i + 1:]:
                overlap = set(a) & set(b)
                if overlap:
                    raise ValueError(f"Jogos em {name_a} e {name_b} ao mesmo tempo: {sorted(overlap)}")

    def games(self, side: str) -> List[str]:
        """Jogos de um lado ('train', 'val' ou 'test')."""
        if side not in ("train", "val", "test"):
            raise ValueError(f"Lado do split desconhecido: {side}")
        return getattr(self, side)

    def save(self, path: Union[str, Path]) -> None:
        data = {"train": self.train, "val": self.val}
        if self.test:
            data["test"] = self.test
        Path(path).write_text(json.dumps(data, indent=2) + "\n")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "GameSplit":
        data = json.loads(Path(path).read_text())
        return cls(train=sorted(data["train"]), val=sorted(data["val"]), test=sorted(data.get("test", [])))

    def check_covers(self, game_ids: Sequence[str]) -> None:
        missing = sorted(set(game_ids) - set(self.train) - set(self.val) - set(self.test))
        if missing:
            raise ValueError(
                f"Jogos sem split: {missing}. Atribua-os em splits.json "
                "(um jogo novo nunca entra sozinho em nenhum lado)."
            )


def make_game_split(game_ids: Sequence[str], val_fraction: float, seed: int = 0) -> GameSplit:
    """Sorteia jogos inteiros para validação (pelo menos 1, se houver >= 2 jogos)."""
    games = sorted(set(game_ids))
    n_val = max(1, int(round(len(games) * val_fraction))) if len(games) >= 2 else 0
    rng = np.random.default_rng(seed)
    val = sorted(rng.choice(games, size=n_val, replace=False).tolist()) if n_val else []
    return GameSplit(train=[g for g in games if g not in val], val=val)


def extend_game_split(split: GameSplit, game_ids: Sequence[str], val_games: Sequence[str] = ()) -> GameSplit:
    """Acrescenta ao split os jogos ainda sem lado, sem mover os já atribuídos.

    `val_games` vão para a validação; os demais jogos novos, para o treino.
    """
    # O teste conta como atribuído: um jogo de teste nunca vira treino aqui.
    assigned = set(split.train) | set(split.val) | set(split.test)
    moved = sorted(set(val_games) & assigned)
    if moved:
        raise ValueError(f"Jogos já têm split (use --force para refazer): {moved}")
    unknown = sorted(set(val_games) - set(game_ids))
    if unknown:
        raise ValueError(f"Jogos sem cache: {unknown}")
    new = sorted(set(game_ids) - assigned)
    return GameSplit(
        train=sorted(split.train + [g for g in new if g not in val_games]),
        val=sorted(split.val + list(val_games)),
        test=split.test,
    )


def write_manifest(layout: ShotDatasetLayout, version: str) -> Dict:
    """Congela uma versão do dataset: sha256 de cada arquivo + contagens de rótulos."""
    # emendas_*.json também sobem para o Drive com a pasta: sem eles no manifesto,
    # a cópia não tem como ser conferida
    files = (
        sorted(layout.tracks_dir.glob("*.npz"))
        + sorted(layout.ball_dir.glob("*.npz"))
        + sorted(layout.root.glob("emendas_*.json"))
        + [p for p in (layout.clips_csv, layout.splits_json, layout.rims_json, layout.camera_cuts_json,
                       layout.sweeps_json, layout.duplicates_json, layout.outcome_features_csv)
           if p.exists()]
    )
    clips = load_clips(layout.clips_csv)
    by_game: Dict[str, Counter] = {}
    for clip in clips:
        by_game.setdefault(clip.game_id, Counter())[clip.label or "pending"] += 1

    manifest = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "files": {p.relative_to(layout.root).as_posix(): _sha256(p) for p in files},  # / também no Windows
        "labels": dict(Counter(c.label or "pending" for c in clips)),
        "labels_by_game": {g: dict(c) for g, c in sorted(by_game.items())},
        "outcomes": dict(Counter(c.outcome or "pending" for c in clips if c.label == "shot")),
    }
    layout.manifest_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def dataset_fingerprint(layout: ShotDatasetLayout) -> str:
    """Hash curto do estado atual (clips + splits + caches), gravado junto ao modelo."""
    digest = hashlib.sha256()
    for path in sorted(layout.tracks_dir.glob("*.npz")) + [layout.clips_csv, layout.splits_json, layout.rims_json]:
        if path.exists():
            digest.update(path.name.encode())
            digest.update(_sha256(path).encode())
    return digest.hexdigest()[:12]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
