"""Em que dispositivo roda cada etapa com modelo, num lugar só.

Ordem: ``CV_<ETAPA>_DEVICE`` (ex. ``CV_POSE_DEVICE``), depois ``CV_DEVICE``, depois a GPU
``cuda`` se houver, senão CPU. Sob ROCm o PyTorch expõe a placa AMD como ``cuda``, então o
mesmo caminho vale para NVIDIA e AMD.

MPS (GPU do Mac) fica fora da escolha automática de propósito: no M4 a pose em MPS mediu
1,64 s/frame contra 0,13 em CPU. Quem quiser, pede pela variável. Sem variável, no Mac
tudo continua em CPU e a saída bate com os caches da Task 4.

O detector não passa por aqui: o rfdetr escolhe sozinho (cuda > mps > cpu).
"""
import os

VALID = ('cpu', 'cuda', 'mps')


def torch_device(stage, cuda_available=None):
    """Nome do dispositivo para ``stage`` ('pose', 'reid'); ``cuda_available`` permite testar sem GPU."""
    for env in (f'CV_{stage.upper()}_DEVICE', 'CV_DEVICE'):
        value = os.environ.get(env, '').strip().lower()
        if value:
            if value.split(':')[0] not in VALID:
                raise SystemExit(f'{env}={value!r} não é um dispositivo; use cpu, cuda, cuda:N ou mps')
            return value
    if cuda_available is None:
        import torch
        cuda_available = torch.cuda.is_available()
    return 'cuda' if cuda_available else 'cpu'
