"""Freeze existing manual temporal reference annotations as reproducible benchmarks."""
import json
import hashlib
import shutil
from pathlib import Path
import numpy as np
import cv2
from geometry import OUT,ANNOTATIONS,matrices
from evaluate_lines import evaluate

ROOT=Path(__file__).resolve().parents[2]
references=json.loads((Path(__file__).parent/'holdout.json').read_text())
dest=ROOT/'assets/homography_validation'
dest.mkdir(parents=True,exist_ok=True)
summary={}
for scene in ('indoor','outdoor'):
    source=OUT/scene/'images/holdout_20s.png'
    image=dest/f'{scene}_20s.png'
    shutil.copy2(source,image)
    ref={**references[scene],'source_image':str(image.relative_to(ROOT)),
         'source_time_s':20,'source_size_px':[640,360] if scene=='indoor' else [1280,720],
         'source_sha256':hashlib.sha256(image.read_bytes()).hexdigest(),
         'units':'nominal_m','dimension_note':ANNOTATIONS[scene]['dimension_note'],
         'annotation_note':'manual visual samples; approx 3px indoor / 4px outdoor uncertainty; not surveyed physical coordinates'}
    (dest/f'{scene}_20s_lines.json').write_text(json.dumps(ref,indent=2))
    old,new=matrices(scene)
    initial=new if scene=='indoor' else old
    automatic=json.loads((OUT/scene/'config/line_refined.json').read_text())
    variants={'marco':old,'assisted_current_video':initial,'automatic_line_candidate':np.array(automatic['camera_to_world'])}
    if scene=='outdoor':
        raw=json.loads((ROOT/'assets/homografia_outdoor.json').read_text())
        source_points=np.float32([[p['x'],p['y']] for p in raw['pontos_original']])
        target_points=np.float32([[p['x'],p['y']] for p in raw['pontos_target']])
        original,consensus=cv2.findHomography(source_points,target_points,cv2.RANSAC,5)
        target_to_world=cv2.getPerspectiveTransform(np.float32([[630,10],[630,357],[320,357],[320,10]]),np.float32([[0,0],[15,0],[15,11],[0,11]]))
        variants['original_unrefined']=target_to_world@original@np.diag([3.,3.,1.])
    result={}
    for name,h in variants.items():
        calibration={'camera_to_world':h.tolist(),'source_size_px':ref['source_size_px'],'depth_m':ANNOTATIONS[scene]['depth_m']}
        (OUT/scene/f'config/benchmark_{name}.json').write_text(json.dumps(calibration,indent=2))
        result[name]=evaluate(ref,calibration)
    result['lens_probe']=json.loads((OUT/scene/'metrics/lens_probe.json').read_text())
    (OUT/scene/'metrics/benchmark_geometry.json').write_text(json.dumps(result,indent=2))
    summary[scene]={name:{k:v for k,v in report.items() if k!='details'} for name,report in result.items() if name!='lens_probe'}
print(json.dumps(summary,indent=2))
