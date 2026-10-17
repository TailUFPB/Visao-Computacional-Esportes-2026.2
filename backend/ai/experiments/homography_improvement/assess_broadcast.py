"""Coverage, independent shoe samples, ID checks, camera state and jitter together."""
import json
from pathlib import Path
import numpy as np
from geometry import project
from paulista_pipeline import OUT

refs=json.loads((Path(__file__).parent/'paulista_player_references.json').read_text())
report={}
for mode in ['baseline','team_bbox','team_pose','final']:
    rows=[json.loads(l) for l in (OUT/f'cache/{mode}.jsonl').read_text().splitlines()]
    errors=[];ids={};missing=0;map_missing=0;history={};invalid=0;outside=[];uncertain=0
    for ref in refs['references']:
        observed=[p for p in rows[ref['frame']]['players'] if p['detection_index']==ref['detection_index']]
        if not observed:missing+=1;continue
        p=observed[0]
        if p['id'] is None:uncertain+=1
        else:ids.setdefault(ref['person'],[]).append(p['id'])
        if not p['projectable']:map_missing+=1;continue
        h=np.array(rows[ref['frame']]['camera_to_world'])
        pixel=project([p['world']],np.linalg.inv(h))[0]
        errors.append(float(np.linalg.norm(pixel-ref['foot_px'])))
    for row in rows:
        invalid+=not row['valid']
        for p in row['players']:
            if not p['projectable'] or p['id'] is None:continue
            history.setdefault(p['id'],[]).append((row['frame'],np.array(p['world']),np.array(p['raw_world'])))
    swaps=sum(sum(a!=b for a,b in zip(seq,seq[1:])) for seq in ids.values())
    jitter=[];lag=[];displacement=[]
    for seq in history.values():
        for (fa,a,ra),(fb,b,rb),(fc,c,rc) in zip(seq,seq[1:],seq[2:]):
            if fb-fa==1 and fc-fb==1:
                jitter.append(float(np.linalg.norm(c-2*b+a)));displacement.append(float(np.linalg.norm(c-rc)))
        # Estimate on longest continuous observed run, rather than ignoring tracks with any gap.
        runs=[];run=[]
        for entry in seq:
            if run and entry[0]!=run[-1][0]+1:runs.append(run);run=[]
            run.append(entry)
        runs.append(run);run=max(runs,key=len)
        if len(run)>30:
            raw=np.array([v[2] for v in run]);display=np.array([v[1] for v in run])
            scores=[np.mean(np.linalg.norm(raw[:-k or None]-display[k:],axis=1)) for k in range(5)]
            lag.append(int(np.argmin(scores)))
    report[mode]={'frame_count':len(rows),'manual_reference_count':len(refs['references']),
        'manual_reference_missing':missing,'manual_map_points_suppressed_clipping':map_missing,
        'manual_references_with_uncertain_id':uncertain,
        'display_error_mean_px':float(np.mean(errors)) if errors else None,
        'manual_identity_changes':swaps,'manual_ids':ids,
        'distinct_ids':len({p['id'] for r in rows for p in r['players'] if p['id'] is not None}),
        'uncertain_id_observations':sum(p['id'] is None for r in rows for p in r['players']),
        'mean_observed_people_per_valid_frame':sum(len(r['players']) for r in rows if r['valid'])/max(1,len(rows)-invalid),
        'projection_suspended_frames':int(invalid),
        'jitter_second_difference_p90_nominal_m':float(np.percentile(jitter,90)) if jitter else None,
        'filter_displacement_mean_nominal_m':float(np.mean(displacement)) if displacement else None,
        'estimated_lag_frames':lag}
report['limitations']=refs['note']+' Different coverage across modes; errors exclude absent/suppressed observations. Team colors configured for this match.'
(OUT/'metrics/pipeline.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
