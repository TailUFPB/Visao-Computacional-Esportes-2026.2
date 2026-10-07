import json
from pathlib import Path
import cv2
import numpy as np
from geometry import project
from evaluate_lines import evaluate
from paulista_pipeline import OUT,ROOT

ref=json.loads((ROOT/'assets/homography_validation/paulista_10m30s_arcs.json').read_text())
regs=[json.loads(l) for l in (OUT/'cache/registration.jsonl').read_text().splitlines()]
warp=np.array(regs[ref['source_frame_in_test']]['current_to_reference'])
result={}
for name in ['automatic_median','refined']:
    cfg=json.loads((OUT/f'config/{name}.json').read_text())
    cfg['camera_to_world']=(np.array(cfg['camera_to_world'])@warp).tolist()
    result[name]=evaluate(ref,cfg)
    im=cv2.imread(str(ROOT/ref['source_image']))
    h=np.array(cfg['camera_to_world'])
    for arc in ref['validation_arcs']:
        t=np.linspace(0,np.pi,400)
        curve=np.array(arc['center_m'])+arc['radius_m']*np.c_[np.cos(t),np.sin(t)]
        q=project(curve,np.linalg.inv(h))
        cv2.polylines(im,[q.astype(np.int32)],False,(0,255,255),1)
        for p in arc['image_px']:cv2.circle(im,tuple(p),4,(255,0,255),-1)
    cv2.imwrite(str(OUT/f'images/geometry_holdout_{name}.jpg'),im)
(OUT/'metrics/geometry_holdout.json').write_text(json.dumps(result,indent=2))
print({k:{n:v for n,v in r.items() if n!='details'} for k,r in result.items()})
