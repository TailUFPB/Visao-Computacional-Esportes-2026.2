"""Identidade global offline: quebra cada track em tracklets nos contatos/lacunas e agrupa
os tracklets por time com aparência média, proibindo juntar tracklets simultâneos."""
from collections import defaultdict, Counter
import numpy as np


def _iou(a, b):
    a, b = np.asarray(a[:4], float), np.asarray(b[:4], float)
    inter = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
    ua = np.maximum(a[2:] - a[:2], 0).prod() + np.maximum(b[2:] - b[:2], 0).prod() - inter
    return float(inter / max(ua, 1e-8))


def global_ids(rows, features, vectors, cuts=(), contact_iou=.05, gap=15, min_emb=3, min_conf=.8,
               k_per_team=4, max_dist=.45, same_track_bonus=.1, team_names=('black', 'white'), hard_stop=False,
               linkage='centroid', inherit=True, proj=None, return_tracklets=False,
               absorb=None, drop_small=0, return_labels=False, jersey=None,
               inherit_app=False, app_bonus=.1, app_max=.6):
    # 1) observações reais por track
    obs = defaultdict(dict)
    for r in rows:
        for p in r['players']:
            if p['id'] is not None and not p.get('interpolated'):
                obs[p['id']][r['frame']] = p
    team = {t: Counter(p['team'] for p in fr.values()).most_common(1)[0][0] for t, fr in obs.items()}
    # 2) contatos com companheiras de time
    contact = set()
    for r in rows:
        ps = [p for p in r['players'] if p['id'] is not None and not p.get('interpolated')]
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                a, b = ps[i], ps[j]
                if team[a['id']] == team[b['id']] and _iou(a['bbox'], b['bbox']) > contact_iou:
                    contact.add((r['frame'], a['id'])); contact.add((r['frame'], b['id']))
    cutset = set(cuts)
    # 3) tracklets
    tl = []  # dict(track, team, frames, emb, contact)
    for t, fr in obs.items():
        cur = None; prev_f = None; prev_c = None
        for f in sorted(fr):
            c = (f, t) in contact
            new = cur is None or f - prev_f > gap or c != prev_c or any(prev_f < x <= f for x in cutset)
            if new:
                cur = dict(track=t, team=team[t], frames=[], embs=[], contact=c); tl.append(cur)
            cur['frames'].append(f)
            if not c:
                info = {d['index']: d for d in features[f]['items']}
                d = info.get(fr[f]['detection_index'])
                e = vectors[f].get(fr[f]['detection_index']) if d is not None else None
                if d is not None and e is not None and d['confidence'] >= min_conf and not d.get('overlap'):
                    e = np.asarray(e, float)
                    cur.setdefault('raw', []).append(e / (np.linalg.norm(e) + 1e-8))
                    if proj is not None: e = e @ proj
                    cur['embs'].append(e / (np.linalg.norm(e) + 1e-8))
            prev_f, prev_c = f, c
    for i, x in enumerate(tl):
        x['i'] = i; x['fs'] = set(x['frames']); x['start'] = x['frames'][0]; x['end'] = x['frames'][-1]
    if return_tracklets:
        return tl
    # 4) agrupamento por time
    label = {}
    CENT = {}
    next_label = 1
    for tm in sorted({x['team'] for x in tl}):
        items = [x for x in tl if x['team'] == tm and len(x['embs']) >= min_emb]
        if not items:
            continue
        clusters = [dict(sum=np.sum(x['embs'], 0), n=len(x['embs']), fs=set(x['fs']), members=[x],
                         num=(jersey or {}).get(x['i'])) for x in items]
        if jersey:  # pré-junta tracklets com o mesmo número (sem conflito de tempo)
            merged = []
            for c in sorted(clusters, key=lambda c: -len(c['fs'])):
                tgt = next((m for m in merged if c['num'] is not None and m['num'] == c['num'] and not (m['fs'] & c['fs'])), None)
                if tgt is None: merged.append(c)
                else:
                    tgt['sum'] = tgt['sum'] + c['sum']; tgt['n'] += c['n']; tgt['fs'] |= c['fs']; tgt['members'] += c['members']
            clusters = merged
        M = np.array([np.mean(x['embs'], 0) / (np.linalg.norm(np.mean(x['embs'], 0)) + 1e-8) for x in items])
        DD = 1 - M @ M.T
        pos = {x['i']: k for k, x in enumerate(items)}
        def dist(a, b):
            if linkage == 'average':
                ia = [pos[x['i']] for x in a['members']]; ib = [pos[x['i']] for x in b['members']]
                d = float(DD[np.ix_(ia, ib)].mean())
            else:
                ma = a['sum'] / np.linalg.norm(a['sum']); mb = b['sum'] / np.linalg.norm(b['sum'])
                d = 1 - float(ma @ mb)
            # continuidade: mesmo track físico e tracklets vizinhos no tempo
            for x in a['members']:
                for y in b['members']:
                    if x['track'] == y['track'] and (0 < y['start'] - x['end'] <= gap or 0 < x['start'] - y['end'] <= gap):
                        return d - same_track_bonus
            return d
        while True:
            best = None
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    a, b = clusters[i], clusters[j]
                    if a['fs'] & b['fs']:
                        continue
                    if a.get('num') is not None and b.get('num') is not None and a['num'] != b['num']:
                        continue
                    d = dist(a, b)
                    if best is None or d < best[0]:
                        best = (d, i, j)
            if best is None or (best[0] > max_dist and (hard_stop or len(clusters) <= k_per_team)):
                break
            if best[0] > max_dist and len(clusters) > k_per_team and best[0] > 1.0:
                break
            d, i, j = best
            a, b = clusters[i], clusters.pop(j)
            a['sum'] = a['sum'] + b['sum']; a['n'] += b['n']; a['fs'] |= b['fs']; a['members'] += b['members']
            if a.get('num') is None: a['num'] = b.get('num')
        clusters.sort(key=lambda c: -len(c['fs']))
        if absorb is not None and len(clusters) > k_per_team:
            big, small = clusters[:k_per_team], clusters[k_per_team:]
            keep = []
            for c in small:
                mc = c['sum'] / np.linalg.norm(c['sum'])
                opts = [(1 - float(mc @ (b['sum'] / np.linalg.norm(b['sum']))), b) for b in big if not (b['fs'] & c['fs'])]
                opts.sort(key=lambda t: t[0])
                if opts and opts[0][0] <= absorb:
                    b = opts[0][1]; b['sum'] = b['sum'] + c['sum']; b['n'] += c['n']; b['fs'] |= c['fs']; b['members'] += c['members']
                elif len(c['fs']) >= drop_small:
                    keep.append(c)
            clusters = big + keep
        for c in clusters:
            for x in c['members']:
                label[x['i']] = next_label
            CENT[next_label] = (tm, c['sum'] / np.linalg.norm(c['sum']))
            next_label += 1
    # 5) tracklets sem aparência (contatos, curtos): herdam do vizinho do mesmo track, se livre
    occupied = defaultdict(set)
    for x in tl:
        if x['i'] in label:
            for f in x['fs']:
                occupied[label[x['i']]].add(f)
    by_track = defaultdict(list)
    for x in tl:
        by_track[x['track']].append(x)
    for t, xs in (by_track.items() if inherit else []):
        xs.sort(key=lambda x: x['start'])
        for k, x in enumerate(xs):
            if x['i'] in label:
                continue
            cands = []
            for off in range(1, len(xs)):
                for kk in (k - off, k + off):
                    if 0 <= kk < len(xs) and xs[kk]['i'] in label:
                        cands.append(label[xs[kk]['i']])
                if cands:
                    break
            if inherit_app and x['embs']:
                e = np.mean(x['embs'], 0); e = e / (np.linalg.norm(e) + 1e-8)
                opts = []
                for lab, (tm, c) in CENT.items():
                    if tm != x['team'] or (occupied[lab] & x['fs']): continue
                    d = 1 - float(e @ c) - (app_bonus if lab in cands[:1] else 0)
                    opts.append((d, lab))
                if opts:
                    d, lab = min(opts)
                    if d <= app_max:
                        label[x['i']] = lab; occupied[lab] |= x['fs']; continue
            for lab in cands:
                if not (occupied[lab] & x['fs']):
                    label[x['i']] = lab; occupied[lab] |= x['fs']; break
    # 6) reescreve ids
    where = {}
    for x in tl:
        for f in x['frames']:
            where[(f, x['track'])] = label.get(x['i'])
    out = []
    for r in rows:
        ps = []
        for p in r['players']:
            if p['id'] is None or p.get('interpolated'):
                if not p.get('interpolated'):
                    ps.append(dict(p))
                continue
            q = dict(p); q['id'] = where.get((r['frame'], p['id'])); ps.append(q)
        # nunca duas caixas com o mesmo id no quadro
        seen = set()
        for q in ps:
            if q['id'] is not None:
                if q['id'] in seen:
                    q['id'] = None
                seen.add(q['id'])
        out.append(dict(r, players=ps))
    stats = dict(tracklets=len(tl), com_aparencia=sum(len(x['embs']) >= min_emb for x in tl),
                 rotulados=len(label), identidades=next_label - 1)
    if return_labels:
        return out, stats, tl, label
    return out, stats


def learn_metric(tracklet_lists, dim=64, reg=1e-2, min_emb=3):
    """Projeção tipo LDA sem rótulos: dentro do tracklet = mesma pessoa; tracklets do mesmo time
    que coexistem no tempo = pessoas diferentes. Retorna matriz (512, dim)."""
    within = []; diffs = []
    for tl in tracklet_lists:
        good = [x for x in tl if len(x['embs']) >= min_emb]
        for x in good:
            E = np.asarray(x['embs']); within.append(E - E.mean(0))
        by_team = {}
        for x in good: by_team.setdefault(x['team'], []).append(x)
        for xs in by_team.values():
            for a in range(len(xs)):
                for b in range(a + 1, len(xs)):
                    if xs[a]['fs'] & xs[b]['fs']:
                        diffs.append(np.mean(xs[a]['embs'], 0) - np.mean(xs[b]['embs'], 0))
    W = np.concatenate(within); B = np.asarray(diffs)
    Sw = W.T @ W / len(W); Sb = B.T @ B / max(len(B), 1)
    Sw += reg * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
    import scipy.linalg
    vals, vecs = scipy.linalg.eigh(Sb, Sw)
    order = np.argsort(vals)[::-1][:dim]
    return vecs[:, order], dict(pares_negativos=len(B), amostras_dentro=len(W), autovalores=vals[order][:5].round(3).tolist())


def learn_metric_sup(tl_label_pairs, dim=16, reg=1e-1, min_emb=3, proj=None):
    """LDA com pseudo-rótulos (clusters da rodada anterior). Embeddings crus (512)."""
    within = []; means = []
    for tl, label in tl_label_pairs:
        groups = defaultdict(list)
        for x in tl:
            if x['i'] in label and len(x.get('raw', [])) >= min_emb:
                groups[(x['team'], label[x['i']])] += x['raw']
        for (tm, lab), E in groups.items():
            E = np.asarray(E); within.append(E - E.mean(0)); means.append((tm, E.mean(0), len(E)))
    W = np.concatenate(within); Sw = W.T @ W / len(W)
    B = [];
    for a in range(len(means)):
        for b in range(a + 1, len(means)):
            if means[a][0] == means[b][0]: B.append(means[a][1] - means[b][1])
    B = np.asarray(B); Sb = B.T @ B / len(B)
    Sw += reg * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
    import scipy.linalg
    vals, vecs = scipy.linalg.eigh(Sb, Sw)
    return vecs[:, np.argsort(vals)[::-1][:dim]]
