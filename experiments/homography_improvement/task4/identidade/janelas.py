"""Identidade de jogadoras por agrupamento em janelas (09/12/2026).

Entrada em todo o módulo: listas indexadas por quadro (mesmo formato do pipeline Paulista):
  rows[f]     = {'frame': f, 'players': [{'id': track_id, 'team', 'bbox', 'detection_index', 'interpolated'?}]}
  features[f] = {'items': [{'index', 'confidence', 'overlap'?, ...}]}
  vectors[f]  = {detection_index: vetor OSNet 512}
`cuts` = quadros onde o rastreador reinicia. A saída troca 'id' do rastreador pela identidade.

Resultados no Paulista E2 10 min (acertos dev/teste nas refs corrigidas):
  r5 (atual) 67/82 · offline antigo (global_ids v6 no tempo todo) 104/88
  ids_offline 111/95 (conferido no Colab em 09/12, sem arquivo de métrica prévio)
  AoVivo (atraso 30 s, janela 4 min) 100/91 conferido; no lab: atraso 10 s 96/87 · 5 s 94/85
  AoVivo: a primeira saída só sai com 60 s de jogo (precisa de 1 min para a primeira métrica).
Os passos de preenchimento (R.fixed_fill) ficam com quem chama.
"""
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import global_ids_v6 as G

DIM, REG = 13, 1e-1


def learn_sup_win(pairs, dim=DIM, reg=REG, min_emb=3):
    """LDA com pseudo-rótulos por janela: negativos só entre identidades da MESMA janela."""
    import scipy.linalg
    within, B = [], []
    for tl, label in pairs:
        groups = defaultdict(list)
        for x in tl:
            if x['i'] in label and len(x.get('raw', [])) >= min_emb:
                groups[(x['team'], label[x['i']])] += x['raw']
        means = []
        for (tm, _), E in groups.items():
            E = np.asarray(E); within.append(E - E.mean(0)); means.append((tm, E.mean(0)))
        for a in range(len(means)):
            for b in range(a + 1, len(means)):
                if means[a][0] == means[b][0]:
                    B.append(means[a][1] - means[b][1])
    Wt = np.concatenate(within); Sw = Wt.T @ Wt / len(Wt)
    B = np.asarray(B); Sb = B.T @ B / len(B)
    Sw += reg * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
    vals, vecs = scipy.linalg.eigh(Sb, Sw)
    return vecs[:, np.argsort(vals)[::-1][:dim]]


class _Ligador:
    """Liga rótulos de cada janela às identidades globais já emitidas (Hungarian por time)."""

    def __init__(self):
        self.glob = {}; self.nxt = 1

    def janela(self, tl, lab, lo, hi):
        cur = {}
        for x in tl:
            l = lab.get(x['i'])
            if l is not None:
                for f in x['frames']:
                    cur[(f, x['track'])] = (x['team'], l)
        cnt, teams = defaultdict(Counter), {}
        for (f, tr), (tm, l) in cur.items():
            teams[l] = tm
            g = self.glob.get((f, tr))
            if g is not None:
                cnt[l][g] += 1
        mapping = {}
        for tm in set(teams.values()):
            ls = [l for l in teams if teams[l] == tm]
            gs = sorted({g for l in ls for g in cnt[l]})
            if ls and gs:
                M = np.array([[cnt[l][g] for g in gs] for l in ls], float)
                for i, j in zip(*linear_sum_assignment(-M)):
                    if M[i, j] > 0:
                        mapping[ls[i]] = gs[j]
            for l in ls:
                if l not in mapping:
                    mapping[l] = self.nxt; self.nxt += 1
        for (f, tr), (tm, l) in cur.items():
            if lo <= f < hi and (f, tr) not in self.glob:
                self.glob[(f, tr)] = mapping[l]


def _reescreve(rows, glob):
    out = []
    for r in rows:
        ps, seen = [], set()
        for p in r['players']:
            if p.get('interpolated'):
                continue
            q = dict(p)
            if p['id'] is not None:
                q['id'] = glob.get((r['frame'], p['id']))
            if q['id'] is not None and q['id'] in seen:
                q['id'] = None
            seen.add(q['id']); ps.append(q)
        out.append(dict(r, players=ps))
    return out


def _janelas(rows, features, vectors, cuts, W, win, step, collect=None, **gkw):
    n = len(rows); lig = _Ligador()
    for t in range(step, n + step, step):
        t = min(t, n); a = max(0, t - win)
        _, _, tl, lab = G.global_ids(rows[a:t], features, vectors, cuts=[c for c in cuts if a <= c < t],
                                     proj=W, return_labels=True, **gkw)
        if collect is not None:
            collect.append((tl, lab))
        lig.janela(tl, lab, t - step if t > step else 0, t)
        if t >= n:
            break
    return lig.glob


def ids_offline(segmentos, W0=None, rounds_full=2, rounds_win=3, win=5400, step=900):
    """Melhor versão offline (111/94). `segmentos` = lista de (rows, features, vectors, cuts) do MESMO jogo
    (ex.: os dois tempos); a métrica é aprendida com todos juntos. Passos: LDA sem rótulos (ou W0) →
    auto-treino no tempo todo → auto-treino com pseudo-rótulos das janelas → janelas de 3 min (min_emb=2).
    Devolve (lista de saídas por segmento, W)."""
    W = W0
    if W is None:
        tls = [G.global_ids(r, f, v, cuts=c, return_tracklets=True) for r, f, v, c in segmentos]
        W, _ = G.learn_metric(tls, dim=DIM, reg=REG); del tls
        for _ in range(rounds_full):
            P = [G.global_ids(r, f, v, cuts=c, proj=W, return_labels=True)[2:] for r, f, v, c in segmentos]
            W = G.learn_metric_sup([tuple(x) for x in P], dim=DIM, reg=REG)
    for _ in range(rounds_win):
        P = []
        for r, f, v, c in segmentos:
            _janelas(r, f, v, c, W, win, step, collect=P)
        W = learn_sup_win(P)
    outs = [_reescreve(r, _janelas(r, f, v, c, W, win, step, min_emb=2)) for r, f, v, c in segmentos]
    return outs, W


class AoVivo:
    """Identidade ao vivo com atraso `step` quadros. Use push() a cada quadro; devolve a lista de
    quadros cujas identidades ficaram prontas (vazia na maioria das chamadas).
    Padrão: janela 4 min, atraso 30 s a 30 fps (100/92). step=300 → 10 s; 150 → 5 s."""

    def __init__(self, win=7200, step=900, warm=3600, refit_max=18000):
        self.win, self.step, self.warm, self.refit_max = win, step, warm, refit_max
        self.rows, self.features, self.vectors, self.cuts = [], [], [], []
        self.lig = _Ligador(); self.W = None; self.emitidos = 0; self.primeiro = 1800

    def cut(self):
        self.cuts.append(len(self.rows))

    def push(self, row, feature, vector):
        f = len(self.rows)
        self.rows.append(dict(row, frame=f)); self.features.append(feature); self.vectors.append(vector)
        if (f + 1) % self.step or (self.W is None and f + 1 < self.primeiro):
            return []
        return self._passo()

    def flush(self):
        return self._passo() if self.emitidos < len(self.rows) else []

    def _passo(self, t=None):
        t = len(self.rows) if t is None else t; a0 = 0
        if self.W is None or t >= self.warm:
            tl = G.global_ids(self.rows[a0:t], self.features, self.vectors,
                              cuts=[c for c in self.cuts if a0 <= c < t], return_tracklets=True)
            self.W, _ = G.learn_metric([tl], dim=DIM, reg=REG)
        a = max(0, t - self.win)
        _, _, tl, lab = G.global_ids(self.rows[a:t], self.features, self.vectors,
                                     cuts=[c for c in self.cuts if a <= c < t], proj=self.W, return_labels=True)
        lo = self.emitidos
        self.lig.janela(tl, lab, lo, t); self.emitidos = t
        return _reescreve(self.rows[lo:t], self.lig.glob)
