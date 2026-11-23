"""Prepara o ambiente de um PC com GPU sem trocar o PyTorch da placa, e roda o diagnóstico.

Pensado para Windows com GPU AMD. O pyproject.toml fixa torch==2.8.0 e, fora do macOS, puxa a
build CUDA da NVIDIA: numa placa AMD isso instala o torch errado e tudo roda em CPU sem aviso.
Por isso ``uv sync`` não serve aqui. Este script:

  1. cria o venv (Python 3.12) se não existir, e põe pip nele se faltar (venv do uv vem sem);
  2. confere se o torch do venv enxerga a GPU. Se enxerga, mantém. Se não há torch, ou o que há
     não vê a GPU (build de CPU ou da NVIDIA), instala — ou reinstala — pelo índice passado em
     ``--torch-index``. O endereço sai da página oficial da AMD e muda a cada versão, então não
     vem fixo aqui;
  3. instala as outras dependências do pyproject, sem torch/torchvision/torchaudio, com o torch
     instalado preso por restrição: se alguma pedir outra versão, o pip falha em vez de trocá-lo;
  4. roda ``scripts/diagnostico_pc.py``.

Uso, na raiz do repositório:
    py -3.12 scripts\\preparar_pc.py --simular                    # mostra o plano, não instala nada
    py -3.12 scripts\\preparar_pc.py --torch-index <URL da AMD>
Página da AMD: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

PAGINA_AMD = ('https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/'
              'installrad/windows/install-pytorch.html')
PYTORCH = ('torch', 'torchvision', 'torchaudio')


def nome(requisito):
    """Nome normalizado de um requisito (PEP 503): 'open_clip_torch==3.3.0' -> 'open-clip-torch'."""
    return re.sub(r'[-_.]+', '-', re.match(r'\s*([A-Za-z0-9_.-]+)', requisito).group(1)).lower()


def dependencias_sem_torch(texto_pyproject):
    return [d for d in tomllib.loads(texto_pyproject)['project']['dependencies'] if nome(d) not in PYTORCH]


def restricoes(versoes):
    """Arquivo de restrições que prende cada pacote do PyTorch já instalado na versão atual."""
    return ''.join(f'{p}=={v}\n' for p, v in versoes.items() if v)


def decidir_torch(versao, gpu_ok, tem_indice):
    """O que fazer com o torch do venv: 'manter', 'instalar', 'reinstalar' ou 'parar'."""
    if versao and gpu_ok:
        return 'manter'
    if tem_indice:
        return 'reinstalar' if versao else 'instalar'
    return 'parar'


def tem_pip(py):
    return py.exists() and subprocess.run([str(py), '-m', 'pip', '--version'], capture_output=True).returncode == 0


def mostrar(cmd, plataforma=sys.platform):
    """O comando como se digita: com aspas onde o shell precisaria (o ``>=`` viraria redirecionamento).
    No Windows, aspas duplas em todo argumento com espaço ou símbolo do PowerShell ou do cmd: o
    list2cmdline só põe aspas por causa de espaço, e ``pip install numpy>=2.0.0`` colado no
    PowerShell instala qualquer numpy e grava um arquivo chamado ``=2.0.0``."""
    partes = [str(c) for c in cmd]
    if plataforma != 'win32':
        return shlex.join(partes)
    especiais = set(' \t<>|&^()%!;,=`$@{}\'')
    return ' '.join(f'"{p}"' if not p or especiais & set(p) else p for p in partes)


def python_do_venv(venv):
    return venv / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')


def versoes_instaladas(py):
    """Versões do PyTorch no venv e se o torch de lá enxerga a GPU (chave 'gpu')."""
    if not py.exists():
        return {**{p: None for p in PYTORCH}, 'gpu': False}
    codigo = ('import importlib.metadata as m, json\n'
              f'v = {{}}\nfor p in {PYTORCH!r}:\n'
              '    try: v[p] = m.version(p)\n'
              '    except m.PackageNotFoundError: v[p] = None\n'
              'try:\n    import torch; v["gpu"] = bool(torch.cuda.is_available())\n'
              'except Exception: v["gpu"] = False\n'
              'print(json.dumps(v))')
    return json.loads(subprocess.run([str(py), '-c', codigo], capture_output=True, text=True, check=True).stdout)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--repo', default='.')
    a.add_argument('--venv', help='padrão: <repo>/.venv')
    a.add_argument('--torch-index', help='índice de pacotes da AMD para o torch, copiado da página oficial')
    a.add_argument('--simular', action='store_true', help='só mostra o plano; não cria nem instala nada')
    args = a.parse_args()
    repo = Path(args.repo).resolve()
    venv = Path(args.venv).resolve() if args.venv else repo / '.venv'
    py = python_do_venv(venv)

    def passo(descricao, cmd):
        print(f'\n> {descricao}\n  {mostrar(cmd)}', flush=True)
        if not args.simular:
            subprocess.run([str(c) for c in cmd], check=True)

    if sys.version_info[:2] != (3, 12):
        print(f'aviso: este Python é {sys.version.split()[0]}; o projeto foi testado em 3.12 (use py -3.12)')
    if args.simular:
        print('SIMULAÇÃO: nada será criado nem instalado.')

    if not py.exists():
        passo('cria o venv', [sys.executable, '-m', 'venv', venv])
    elif not tem_pip(py):
        passo('põe pip no venv (venv criado pelo uv vem sem)', [py, '-m', 'ensurepip', '--upgrade'])
    versoes = versoes_instaladas(py)
    acao = decidir_torch(versoes['torch'], versoes['gpu'], bool(args.torch_index))
    if acao == 'parar':
        motivo = (f'O torch {versoes["torch"]} do venv não enxerga a GPU (build de CPU ou da NVIDIA).'
                  if versoes['torch'] else 'Falta o torch da GPU.')
        print(f'\n{motivo} Pegue o índice de pacotes na página da AMD e rode de novo com'
              f' --torch-index <URL>:\n  {PAGINA_AMD}\nNão use uv sync: ele instala a build da NVIDIA.')
        return 0 if args.simular else 1
    if acao == 'manter':
        print(f'\ntorch {versoes["torch"]} já instalado e enxergando a GPU; mantido.')
    else:
        if acao == 'reinstalar':
            passo(f'tira o torch {versoes["torch"]}, que não enxerga a GPU',
                  [py, '-m', 'pip', 'uninstall', '-y', *PYTORCH])
        passo('instala o torch da GPU (índice da AMD)',
              [py, '-m', 'pip', 'install', '--index-url', args.torch_index, 'torch', 'torchvision'])
        versoes = versoes_instaladas(py) if not args.simular else {'torch': '<versão instalada>', 'torchvision': None}

    deps = dependencias_sem_torch((repo / 'pyproject.toml').read_text(encoding='utf-8')) \
        if (repo / 'pyproject.toml').exists() else ['<dependências do pyproject.toml>']
    with tempfile.TemporaryDirectory() as tmp:
        prende = Path(tmp) / 'restricoes.txt'
        if not args.simular:
            prende.write_text(restricoes(versoes), encoding='utf-8')
        passo(f'instala o resto das dependências, sem tocar no torch ({restricoes(versoes).strip().replace(chr(10), ", ") or "nada a prender"})',
              [py, '-m', 'pip', 'install', '-c', prende, *deps])
    passo('confere se a GPU responde',
          [py, '-c', 'import torch; ok = torch.cuda.is_available(); '
                     'print("GPU:", torch.cuda.get_device_name(0) if ok else "NENHUMA"); raise SystemExit(0 if ok else 1)'])
    passo('roda o diagnóstico', [py, repo / 'scripts/diagnostico_pc.py', '--repo', repo])
    return 0


if __name__ == '__main__':
    sys.exit(main())
