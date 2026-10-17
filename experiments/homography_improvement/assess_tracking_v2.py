"""Sparse identity evaluation: report swaps, coverage and identity purity together."""
import argparse
import json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from paulista_pipeline import OUT
from geometry import project

def assess(rows,refs):
    ids=defaultdict(list);pairs=[];errors=[];missing=0;uncertain=0;clipped=0
    for ref in refs['references']:
        accepted=ref.get('detection_indices',[ref.get('detection_index')])
        observed=[p for p in rows[ref['frame']]['players'] if p['detection_index'] in accepted]
        if not observed:missing+=1;continue
        p=observed[0]
        if p['id'] is None:uncertain+=1
        else:ids[ref['person']].append(p['id']);pairs.append((ref['person'],p['id']))
        if not p['projectable']:clipped+=1;continue
        if 'foot_px' in ref:
            h=np.array(rows[ref['frame']]['camera_to_world'])
            errors.append(float(np.linalg.norm(project([p['world']],np.linalg.inv(h))[0]-ref['foot_px'])))
    names=sorted({n for n,_ in pairs});numbers=sorted({i for _,i in pairs})
    counts=np.array([[sum(n==name and i==number for n,i in pairs) for number in numbers] for name in names])
    matched=int(counts[linear_sum_assignment(-counts)].sum()) if counts.size else 0
    active=[r for r in rows if r['valid']]
    def projected(p):
        return p['projectable'] and 'world' in p and 0<=p['world'][0]<=15 and 0<=p['world'][1]<=11
    return {'references':len(refs['references']),'missing_references':missing,'uncertain_references':uncertain,
            'clipped_references':clipped,'manual_identity_changes':sum(sum(a!=b for a,b in zip(seq,seq[1:])) for seq in ids.values()),
            'consistent_identity_matches_optimal_mapping':matched,'identity_match_fraction_all_references':matched/max(1,len(refs['references'])),
            'manual_ids':dict(ids),'shoe_display_mean_px':float(np.mean(errors)) if errors else None,
            'uncertain_observations':sum(p['id'] is None for r in active for p in r['players']),
            'uncertain_map_observations':sum(p['id'] is None and projected(p) for r in active for p in r['players']),
            'distinct_ids':len({p['id'] for r in active for p in r['players'] if p['id'] is not None}),
            'mean_observed_people_valid':sum(len(r['players']) for r in active)/max(1,len(active)),
            'frames_with_more_than_six_observed':sum(len(r['players'])>6 for r in active),
            'mean_projected_people_valid':sum(projected(p) for r in active for p in r['players'])/max(1,len(active)),
            'frames_with_more_than_six_projected':sum(sum(projected(p) for p in r['players'])>6 for r in active),
            'reference_note':refs['note']}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--references',default=str(Path(__file__).with_name('paulista_player_references.json')))
    parser.add_argument('--output',default=str(OUT/'tracking_v2/metrics.json'));args=parser.parse_args()
    refs=json.loads(Path(args.references).read_text());report={}
    paths=[OUT/'cache/final.jsonl']+sorted((OUT/'tracking_v2').glob('*.jsonl'))
    for path in paths:
        if path.stem=='features' or path.stem.startswith('reid_embeddings'):continue
        rows=[json.loads(l) for l in path.read_text().splitlines()]
        report[path.stem]=assess(rows,refs)
    Path(args.output).write_text(json.dumps(report,indent=2))
    print(json.dumps({name:{k:v for k,v in metrics.items() if k not in ['manual_ids','reference_note']} for name,metrics in report.items()},indent=2))
