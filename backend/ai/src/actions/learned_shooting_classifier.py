import joblib
import numpy as np

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from .base_shooting_classifier import BaseShootingClassifier
from .pose_features import PoseFeatures, best_arm
from .rule_based_shooting_classifier import RuleBasedShootingClassifier
from .temporal_features import CHANNELS, window_tensor
from .shooting_state_manager import ShootingStateManager
from .window_features import WindowFeatureBuilder

DEFAULT_SHOOTING_MODEL_PATH = "models/shooting/shot_gbm.joblib"
MODEL_FORMAT_VERSION = 1

# Operação da regra (baseline) — os mesmos defaults do ShootingStateManager
RULE_WINDOW_SIZE = 24
RULE_ENTER_SCORE = 0.6
RULE_EXIT_SCORE = 0.35


@dataclass
class ShootingModelBundle:
    """Modelo treinado + tudo que a inferência precisa para reproduzir o treino.

    Salvo com joblib (pickle): carregue apenas arquivos de origem confiável.
    """
    model: Any                   # estimador sklearn com predict_proba
    feature_names: List[str]
    window_size: int             # janela (frames) usada no treino
    enter_score: float           # histerese escolhida na validação cruzada
    exit_score: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    refractory_frames: int = 0   # bundles antigos não têm: sem refratário

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"format_version": MODEL_FORMAT_VERSION, **self.__dict__}, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ShootingModelBundle":
        payload = joblib.load(Path(path))
        version = payload.pop("format_version", None)
        if version != MODEL_FORMAT_VERSION:
            raise ValueError(
                f"{path}: formato {version}, esperado {MODEL_FORMAT_VERSION}. Retreine o modelo."
            )
        return cls(**payload)


class LearnedShootingClassifier(BaseShootingClassifier):
    """Classificador treinado sobre features agregadas da janela (GBM).

    Se o modelo tem `uses_sequence` (BlendedShootingModel, v6), recebe também
    a janela inteira como tensor (temporal_features.window_tensor).

    Só classifica janelas completas: o treino só viu janelas cheias, e uma
    janela curta (track recém-criado) está fora da distribuição — o modelo
    dispararia no início de todo track. O score por frame isolado (track sem
    ID) continua vindo da regra: o modelo só aprendeu janelas temporais.

    Filtro de custo: no release o punho está acima da linha dos ombros. Se
    isso não acontece em nenhum frame da janela, não há release e o modelo
    nem roda (~6 ms a menos por jogador/frame). O treino reporta quantos
    arremessos rotulados esse filtro descartaria.
    """

    def __init__(
        self,
        model: Any,
        feature_builder: Optional[WindowFeatureBuilder] = None,
        fallback: Optional[BaseShootingClassifier] = None,
        min_window_frames: int = 1,
        min_valid_frames_in_window: int = 5,
        min_wrist_height: Optional[float] = 0.0,
    ):
        self.model = model
        self.feature_builder = feature_builder or WindowFeatureBuilder()
        self.fallback = fallback or RuleBasedShootingClassifier()
        self.min_window_frames = min_window_frames
        self.min_valid_frames_in_window = min_valid_frames_in_window
        self.min_wrist_height = min_wrist_height

    @classmethod
    def from_bundle(cls, bundle: ShootingModelBundle) -> "LearnedShootingClassifier":
        builder = WindowFeatureBuilder()
        if builder.feature_names != bundle.feature_names:
            raise ValueError(
                "Features do modelo salvo não batem com o WindowFeatureBuilder atual. "
                "Retreine o modelo."
            )
        if getattr(bundle.model, "uses_sequence", False) and list(bundle.model.channels) != CHANNELS:
            raise ValueError(
                "Canais do modelo temporal salvo não batem com temporal_features atual. Retreine o modelo."
            )
        return cls(bundle.model, feature_builder=builder, min_window_frames=bundle.window_size)

    def score_frame(self, features: PoseFeatures) -> float:
        return self.fallback.score_frame(features)

    def score_window(
        self, window: Sequence[PoseFeatures], detector_prior: Sequence[bool]
    ) -> float:
        if len(window) < self.min_window_frames:
            return 0.0
        # Mesmo guard da regra: pouca pose válida não é evidência de arremesso
        if sum(f.valid for f in window) < self.min_valid_frames_in_window:
            return 0.0
        if not self.passes_wrist_gate(window):
            return 0.0
        x = self.feature_builder.build(window, detector_prior)[np.newaxis, :]
        if getattr(self.model, "uses_sequence", False):
            seq = window_tensor(window, detector_prior)[np.newaxis]
            return float(self.model.predict_proba_window(x, seq)[0, 1])
        return float(self.model.predict_proba(x)[0, 1])


    def passes_wrist_gate(self, window: Sequence[PoseFeatures]) -> bool:
        """Algum frame com o punho (braço mais alto) >= min_wrist_height alturas-de-torso."""
        if self.min_wrist_height is None:
            return True
        return any(
            f.valid and best_arm(f)[0] >= self.min_wrist_height for f in window
        )


def create_shooting_state_manager(
    model_path: Optional[Union[str, Path]] = DEFAULT_SHOOTING_MODEL_PATH,
    window_size: Optional[int] = None,
    enter_score: Optional[float] = None,
    exit_score: Optional[float] = None,
    refractory_frames: Optional[int] = None,
) -> ShootingStateManager:
    """Monta o ShootingStateManager com o modelo aprendido ou, sem ele, com a regra.

    A regra é o fallback quando o arquivo não existe ou não pode ser usado
    (formato antigo, features divergentes). Janela e histerese vêm do bundle
    do modelo, a menos que sejam sobrescritas explicitamente.
    """
    classifier: BaseShootingClassifier
    defaults = (RULE_WINDOW_SIZE, RULE_ENTER_SCORE, RULE_EXIT_SCORE, 0)

    if model_path is not None and Path(model_path).exists():
        try:
            bundle = ShootingModelBundle.load(model_path)
            classifier = LearnedShootingClassifier.from_bundle(bundle)
            defaults = (bundle.window_size, bundle.enter_score, bundle.exit_score, bundle.refractory_frames)
            print(f"[shooting] modelo aprendido: {model_path}")
        except (ValueError, OSError, KeyError, TypeError) as exc:
            print(f"[shooting] AVISO: modelo {model_path} inválido ({exc}); usando a regra.")
            classifier = RuleBasedShootingClassifier()
    else:
        if model_path is not None:
            print(f"[shooting] modelo {model_path} não encontrado; usando a regra.")
        classifier = RuleBasedShootingClassifier()

    return ShootingStateManager(
        classifier=classifier,
        window_size=window_size if window_size is not None else defaults[0],
        enter_score=enter_score if enter_score is not None else defaults[1],
        exit_score=exit_score if exit_score is not None else defaults[2],
        refractory_frames=refractory_frames if refractory_frames is not None else defaults[3],
    )
