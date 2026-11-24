"""Segunda passada sobre o tracking de um trecho inteiro (rodada 4 da Task 4).

O tracker decide frame a frame; aqui o trecho já foi gravado, então dá para olhar antes e depois:

- ``relink``: em cada contato entre companheiras de time (caixas sobrepostas) ou sumiço longo,
  compara a aparência da história de cada ID com o pedaço seguinte de cada track (média dos
  embeddings de detecções limpas) e permuta os IDs dali em diante se a aparência pedir.
- ``fill``: lacunas curtas de um ID recebem a detecção que já estava lá (``?`` ou de confiança
  baixa) ou, sem detecção, a posição interpolada, marcada ``interpolated`` (não é observação).
- ``flicker``: piscadas e cobertura de ID em todos os frames, sem rótulo.
"""
import copy
from bisect import bisect_right
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

import game_config


def box_iou(a, b):
    a, b = np.asarray(a[:4], float), np.asarray(b[:4], float)
    inter = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
    union = np.maximum(a[2:] - a[:2], 0).prod() + np.maximum(b[2:] - b[:2], 0).prod() - inter
    return float(inter / max(union, 1e-8))


def observations(rows):
    """{id: {frame: jogadora}} só com observações reais (sem as interpoladas)."""
    tracks = defaultdict(dict)
    for r in rows:
        for p in r['players']:
            if p['id'] is not None and not p.get('interpolated'):
                tracks[p['id']][r['frame']] = p
    return tracks


def track_teams(tracks):
    names = set(game_config.team_names())
    teams = {}
    for tid, seen in tracks.items():
        votes = Counter(p['team'] for p in seen.values())
        named = [t for t, _ in votes.most_common() if t in names]
        teams[tid] = named[0] if named else votes.most_common(1)[0][0]
    return teams


def flicker(rows, max_gap=15):
    """Piscadas (ID some e volta em até ``max_gap`` frames), fração com ID e frames com 6 IDs."""
    seen = defaultdict(list)
    shown = with_id = full = valid = 0
    for r in rows:
        if not r['valid']:
            continue
        valid += 1
        ids = {p['id'] for p in r['players'] if p['id'] is not None}
        shown += len(r['players'])
        with_id += sum(p['id'] is not None for p in r['players'])
        full += len(ids) >= 6
        for tid in ids:
            seen[tid].append(r['frame'])
    gaps = [b - a for frames in seen.values() for a, b in zip(frames, frames[1:])]
    return {'piscadas': sum(1 < g <= max_gap for g in gaps), 'lacunas_longas': sum(g > max_gap for g in gaps),
            'ids': len(seen), 'com_id': with_id / max(1, shown), 'frames_6ids': full / max(1, valid),
            'interpoladas': sum(p.get('interpolated', False) for r in rows for p in r['players'])}


def lerp(a, b, t):
    return ((1 - t) * np.asarray(a, float) + t * np.asarray(b, float)).tolist()


def fill(rows, features, max_gap=15, min_iou=.3, interpolate=True, detect_gap=None, world_gate=.7, gate_speed=1.5, fps=15):
    """Preenche lacunas curtas de cada ID com a detecção do frame ou com a posição interpolada.

    Lacunas de até ``max_gap`` frames: detecção mais sobreposta à caixa interpolada, senão a posição
    interpolada. Lacunas maiores, até ``detect_gap``: só detecções, perto da posição esperada na
    quadra (``world_gate`` + ``gate_speed`` × segundos até a observação mais próxima); sem interpolar.
    """
    rows = copy.deepcopy(rows)
    tracks = observations(rows)
    teams = track_teams(tracks)
    names = set(game_config.team_names())
    detect_gap = max(max_gap, detect_gap or max_gap)
    wanted = defaultdict(list)
    for tid, seen in tracks.items():
        frames = sorted(seen)
        for a, b in zip(frames, frames[1:]):
            if not 1 < b - a <= detect_gap or not all(rows[g]['valid'] for g in range(a + 1, b)):
                continue
            for g in range(a + 1, b):
                wanted[g].append((tid, seen[a], seen[b], (g - a) / (b - a), b - a <= max_gap, min(g - a, b - g) / fps))
    for g, needs in wanted.items():
        row = rows[g]
        taken = {p['detection_index'] for p in row['players'] if p['id'] is not None}
        items = [d for d in features[g]['items'] if d['index'] not in taken]
        expected = [lerp(pa['bbox'], pb['bbox'], t) for _, pa, pb, t, _, _ in needs]
        cost = np.full((len(needs), len(items)), 1e5)
        for i, (tid, pa, pb, t, short, seconds) in enumerate(needs):
            where = np.array(lerp(pa['world'], pb['world'], t))
            for j, d in enumerate(items):
                if d['team'] in names and teams[tid] in names and d['team'] != teams[tid]:
                    continue
                if short:
                    overlap = box_iou(expected[i], d['bbox'])
                    if overlap >= min_iou:
                        cost[i, j] = 1 - overlap
                else:
                    distance = float(np.linalg.norm(np.asarray(d['world']) - where))
                    gate = world_gate + gate_speed * seconds
                    if distance <= gate:
                        cost[i, j] = 1 + distance / gate
        matched = set()
        if cost.size:
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] >= 1e5:
                    continue
                matched.add(i)
                d, tid = items[j], needs[i][0]
                unknown = [p for p in row['players'] if p['id'] is None and p['detection_index'] == d['index']]
                if unknown:
                    unknown[0]['id'] = tid
                else:
                    row['players'].append({'id': tid, 'detection_index': int(d['index']), 'bbox': list(d['bbox']),
                                           'foot_px': list(d['foot']), 'world': list(d['world']), 'raw_world': list(d['world']),
                                           'source': d['source'], 'team': d['team'], 'projectable': bool(d['projectable']),
                                           'filled': True})
        # Com a segunda passada (detect_gap > max_gap) a interpolação fica só para ela: a primeira
        # interpolava as lacunas curtas e a segunda, que não vê interpoladas como observação,
        # interpolava as mesmas de novo (o mesmo ID duas vezes na linha). As detecções não mudam.
        if not interpolate or detect_gap > max_gap:
            continue
        for i, (tid, pa, pb, t, short, _) in enumerate(needs):
            if i in matched or not short:
                continue
            row['players'].append({'id': tid, 'detection_index': -1, 'bbox': expected[i], 'foot_px': lerp(pa['foot_px'], pb['foot_px'], t),
                                   'world': lerp(pa['world'], pb['world'], t), 'raw_world': lerp(pa['world'], pb['world'], t),
                                   'source': 'interpolated', 'team': teams[tid],
                                   'projectable': bool(pa['projectable'] and pb['projectable']), 'interpolated': True})
    if detect_gap > max_gap:
        # As detecções das lacunas longas deixam lacunas curtas entre elas: segunda passada curta.
        return fill(rows, features, max_gap, min_iou, interpolate)
    return rows


def clean_embeddings(rows, features, embeddings, min_confidence=.8):
    """{(frame, id): embedding normalizado} das detecções confiáveis e sem sobreposição."""
    out = {}
    for r in rows:
        f = r['frame']
        info = {d['index']: d for d in features[f]['items']}
        for p in r['players']:
            d = info.get(p['detection_index'])
            if p['id'] is None or p.get('interpolated') or d is None or d['confidence'] < min_confidence or d.get('overlap'):
                continue
            e = np.asarray(embeddings[f]['embeddings'][p['detection_index']], float)
            out[f, p['id']] = e / (np.linalg.norm(e) + 1e-8)
    return out


def events(rows, tracks, teams, contact_iou, long_gap, gap_window=15):
    """Momentos de risco: (tracks envolvidos, início, fim), já unidos quando se encostam."""
    raw = []
    contact = defaultdict(list)
    for r in rows:
        ps = [p for p in r['players'] if p['id'] is not None and not p.get('interpolated')]
        for i, a in enumerate(ps):
            for b in ps[i + 1:]:
                if teams[a['id']] == teams[b['id']] and box_iou(a['bbox'], b['bbox']) > contact_iou:
                    contact[tuple(sorted((a['id'], b['id'])))].append(r['frame'])
    for pair, frames in contact.items():
        start = previous = frames[0]
        for f in frames[1:] + [None]:
            if f is None or f - previous > 3:
                raw.append((set(pair), start, previous))
                start = f
            previous = f if f is not None else previous
    for tid, seen in tracks.items():
        frames = sorted(seen)
        for a, b in zip(frames, frames[1:]):
            if b - a > long_gap:
                mates = {o for o, s in tracks.items() if o != tid and teams[o] == teams[tid]
                         and any(b - gap_window <= f <= b + gap_window for f in s)}
                raw.append(({tid} | mates, a + 1, b - 1))
    raw.sort(key=lambda e: e[1])
    merged = []
    for group, start, end in raw:
        for m in merged:
            if m[0] & group and start <= m[2] + 2 and m[1] <= end + 2:
                m[0] |= group
                m[1], m[2] = min(m[1], start), max(m[2], end)
                break
        else:
            merged.append([set(group), start, end])
    return sorted(merged, key=lambda e: e[2])


def relink(rows, features, embeddings, contact_iou=.1, margin=.05, long_gap=15, window=45, min_count=3, min_confidence=.8):
    """Desfaz trocas de ID entre companheiras de time comparando antes e depois de cada contato."""
    tracks = observations(rows)
    teams = track_teams(tracks)
    emb = clean_embeddings(rows, features, embeddings, min_confidence)
    by_track = defaultdict(list)
    for (f, tid), e in sorted(emb.items()):
        by_track[tid].append((f, e))
    # Identidade de cada track físico ao longo do tempo: pontos de mudança (frame, id).
    label = {tid: [(-1, tid)] for tid in tracks}

    def identity(tid, f):
        changes = label[tid]
        return changes[bisect_right([c[0] for c in changes], f) - 1][1]

    found = events(rows, tracks, teams, contact_iou, long_gap)
    changes = 0
    for k, (group, start, end) in enumerate(found):
        after_limit = {}
        for tid in group:
            later = [s for g, s, _ in found[k + 1:] if tid in g and s > end]
            after_limit[tid] = min([end + window] + later)
        before, after = {}, {}
        for tid in group:
            after_e = [e for f, e in by_track[tid] if end < f < after_limit[tid]]
            if len(after_e) >= min_count:
                after[tid] = np.mean(after_e, axis=0)
        current = {tid: identity(tid, start - 1) for tid in group}
        for ident in set(current.values()):
            history = [e for t in tracks for f, e in by_track[t] if f < start and identity(t, f) == ident]
            if len(history) >= min_count:
                before[ident] = np.mean(history, axis=0)
        members = [tid for tid in group if tid in after and current[tid] in before]
        if len(members) < 2:
            continue
        idents = [current[t] for t in members]
        dist = np.array([[1 - before[i] @ after[t] / (np.linalg.norm(before[i]) * np.linalg.norm(after[t]) + 1e-8)
                          for t in members] for i in idents])
        rr, cc = linear_sum_assignment(dist)
        keep = float(np.trace(dist))
        best = float(dist[rr, cc].sum())
        if best + margin >= keep:
            continue
        for r_, c_ in zip(rr, cc):
            if r_ != c_:
                label[members[c_]].append((end + 1, idents[r_]))
                label[members[c_]].sort()
        changes += 1
    out = copy.deepcopy(rows)
    for r in out:
        for p in r['players']:
            if p['id'] is not None and p['id'] in label:
                p['id'] = identity(p['id'], r['frame'])
    return out, changes
