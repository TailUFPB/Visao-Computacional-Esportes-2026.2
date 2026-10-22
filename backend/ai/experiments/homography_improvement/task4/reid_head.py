"""Re-ID ajustado a cada partida (rodada 4): uma camada linear sobre os embeddings OSNet x1_0.

Rótulos automáticos, sem anotação: cada pedaço de track longe de contato com companheira de time
(``offline_refine.events``) é uma pessoa; dois pedaços do mesmo trecho que existem ao mesmo tempo
são pessoas diferentes. A camada aprende a aproximar os frames do mesmo pedaço e afastar os de
pedaços simultâneos (perda de tripleto). Pedaços de trechos diferentes nunca viram negativos.

O treino usa só tempo de jogo fora de todos os trechos de teste (testes 1, 2 e 3 inteiros).

Uso:
    .venv/bin/python experiments/homography_improvement/task4/reid_head.py train   # grava task4/reid_head_<partida>.pt
    .venv/bin/python experiments/homography_improvement/task4/reid_head.py eval    # religação com os embeddings novos no dev
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import offline_refine  # noqa: E402
import r4_eval  # noqa: E402

FPS = 15


def start_of(stem):
    return float(stem.rpartition('_')[2][:-1])


def test_intervals(game):
    """Intervalos (s de jogo) cobertos por trechos de teste da partida."""
    return [(start_of(s), start_of(s) + 60) for s in r4_eval.GROUPS['testes'] if s.startswith(game)]


def tracklets(clip, stem, forbidden):
    """Lista de (frames, embeddings) de pedaços limpos, fora dos intervalos proibidos."""
    rows, features, embeddings = clip['rows'], clip['features'], clip['embeddings']
    tracks = offline_refine.observations(rows)
    teams = offline_refine.track_teams(tracks)
    emb = offline_refine.clean_embeddings(rows, features, embeddings)
    risky = defaultdict(set)
    for group, a, b in offline_refine.events(rows, tracks, teams, contact_iou=.1, long_gap=15):
        for tid in group:
            risky[tid].update(range(a - 2, b + 3))
    start = start_of(stem)
    pieces = []
    for tid in tracks:
        frames = sorted(f for (f, t) in emb if t == tid)
        run = []
        for f in frames + [None]:
            ok = f is not None and f not in risky[tid] and not any(lo <= start + f / FPS < hi for lo, hi in forbidden)
            if ok and (not run or f - run[-1] <= 3):
                run.append(f)
                continue
            if len(run) >= 8:
                pieces.append({'tid': tid, 'team': teams[tid], 'frames': run, 'emb': np.array([emb[g, tid] for g in run], np.float32)})
            run = [f] if ok else []
    return pieces


def triplets(pieces, rng, count, head=None, candidates=8, min_apart=15):
    """(âncora, positivo, negativo): positivo do mesmo pedaço a pelo menos ``min_apart`` frames;
    negativo de um pedaço simultâneo do mesmo time no mesmo trecho, o mais difícil entre ``candidates``."""
    spans = [(min(p['frames']), max(p['frames'])) for p in pieces]
    rivals = [[j for j, q in enumerate(pieces) if j != i and q['team'] == p['team']
               and spans[j][0] <= spans[i][1] and spans[i][0] <= spans[j][1]] for i, p in enumerate(pieces)]
    usable = [i for i, r in enumerate(rivals) if r]
    anchors, positives, negatives = [], [], []
    for _ in range(count):
        i = usable[rng.integers(len(usable))]
        frames = np.array(pieces[i]['frames'])
        a = rng.integers(len(frames))
        far = np.flatnonzero(np.abs(frames - frames[a]) >= min_apart)
        b = far[rng.integers(len(far))] if len(far) else rng.integers(len(frames))
        options = []
        for _ in range(candidates):
            j = rivals[i][rng.integers(len(rivals[i]))]
            options.append(pieces[j]['emb'][rng.integers(len(pieces[j]['emb']))])
        anchors.append(pieces[i]['emb'][a])
        positives.append(pieces[i]['emb'][b])
        negatives.append(np.array(options))
    anchors, positives, negatives = (torch.tensor(np.array(x)) for x in (anchors, positives, negatives))
    if head is None:
        return anchors, positives, negatives[:, 0]
    with torch.no_grad():
        dist = 1 - torch.einsum('bd,bkd->bk', head(anchors), head(negatives))
    return anchors, positives, negatives[torch.arange(count), dist.argmin(dim=1)]


class Head(torch.nn.Module):
    """x + W x, normalizado: começa igual ao OSNet (W = 0) e só se afasta se a perda pedir."""
    def __init__(self, dim=512):
        super().__init__()
        self.linear = torch.nn.Linear(dim, dim)
        torch.nn.init.zeros_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        return torch.nn.functional.normalize(x + self.linear(x), dim=-1)


def train(game, steps=1500, batch=256, margin=.5, seed=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    forbidden = test_intervals(game)
    groups = []
    for stem in r4_eval.GROUPS['dev']:
        if stem.startswith(game):
            pieces = tracklets(r4_eval.load(stem), stem, forbidden)
            if pieces:
                groups.append(pieces)
    head = Head()
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.TripletMarginLoss(margin=margin)
    for step in range(steps):
        pieces = groups[step % len(groups)]
        a, p, n = triplets(pieces, rng, batch, head)
        loss = loss_fn(head(a), head(p), head(n))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 150 == 0:
            print(game[:13], step, round(loss.item(), 4), flush=True)
    stats = {'trechos': len(groups), 'pedacos': sum(len(g) for g in groups),
             'frames': int(sum(len(p['frames']) for g in groups for p in g))}
    torch.save({'state': head.state_dict(), 'stats': stats, 'forbidden': forbidden}, HERE / f'reid_head_{game}.pt')
    print(game, stats)


def apply(clip, game):
    """Troca os embeddings do trecho pelos da camada da partida (mesmo formato do cache)."""
    head = Head()
    head.load_state_dict(torch.load(HERE / f'reid_head_{game}.pt')['state'])
    out = []
    with torch.no_grad():
        for r in clip['embeddings']:
            e = r['embeddings']
            out.append({**r, 'embeddings': head(torch.tensor(np.array(e, np.float32))).tolist() if e else []})
    return out


GAMES = ['Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB', 'Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL']


def main():
    a = argparse.ArgumentParser()
    a.add_argument('stage', choices=['train', 'eval'])
    a.add_argument('--group', default='dev')
    args = a.parse_args()
    if args.stage == 'train':
        for game in GAMES:
            train(game)
        return
    clips = {s: r4_eval.load(s) for s in r4_eval.GROUPS[args.group]}
    tuned = {s: apply(c, next(g for g in GAMES if s.startswith(g))) for s, c in clips.items()}
    frozen = json.loads((HERE / 'r4_frozen.json').read_text())['parameters']
    for name, embs in [('osnet', None), ('ajustado', tuned)]:
        for margin in ([.02, .05, .1, .15] if embs is None else [.1, .2, .3, .5]):
            res = []
            for s, c in clips.items():
                r4_eval.activate(s)
                rows, _ = offline_refine.relink(c['rows'], c['features'], embs[s] if embs else c['embeddings'], margin=margin, window=90)
                rows = offline_refine.fill(rows, c['features'], **frozen['fill'])
                res.append(r4_eval.measure(c, rows))
            print(name, margin, r4_eval.summary(res), flush=True)


if __name__ == '__main__':
    main()
