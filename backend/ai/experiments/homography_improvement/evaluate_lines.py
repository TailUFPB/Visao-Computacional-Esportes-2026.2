"""Reusable reference-line evaluator: independent image annotations + camera H.

Distances to known court lines/arcs are not point-to-point correspondence errors.
Both pixels and nominal metres are reported explicitly.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import cv2
from geometry import ANNOTATIONS,validation

def evaluate(reference,calibration):
    width,height=reference['source_size_px']
    refs=reference['validation_lines']+reference.get('validation_arcs',[])
    for group in refs:
        if not group['image_px']:raise ValueError('Empty reference group')
        for x,y in group['image_px']:
            if not (0<=x<width and 0<=y<height):raise ValueError('Reference outside image')
    if calibration.get('source_size_px') not in (None,reference['source_size_px']):
        raise ValueError('Calibration/reference coordinate sizes differ')
    h=np.array(calibration['camera_to_world'],float)
    if h.shape!=(3,3) or not np.isfinite(h).all() or abs(np.linalg.det(h))<1e-12:
        raise ValueError('Invalid homography')
    original=ANNOTATIONS.get('_evaluation')
    try:
        ANNOTATIONS['_evaluation']=copy.deepcopy(reference)
        return validation('_evaluation',h)
    finally:
        if original is None:ANNOTATIONS.pop('_evaluation',None)
        else:ANNOTATIONS['_evaluation']=original

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--references',required=True);p.add_argument('--calibration',required=True);p.add_argument('--output',required=True)
    p.add_argument('--video',help='Optional source video: verify annotated time and extract at the reference coordinate size')
    p.add_argument('--reference-time',type=float,help='Override time when using a pre-cut clip')
    a=p.parse_args();reference=json.loads(Path(a.references).read_text())
    if a.video:
        cap=cv2.VideoCapture(a.video)
        if not cap.isOpened():raise ValueError('Cannot read source video')
        time=a.reference_time if a.reference_time is not None else reference.get('source_time_s',0)
        cap.set(cv2.CAP_PROP_POS_MSEC,time*1000);ok,frame=cap.read();cap.release()
        if not ok:raise ValueError('Annotated time absent in video')
        frame=cv2.resize(frame,tuple(reference['source_size_px']))
        cv2.imwrite(str(Path(a.output).with_suffix('.source.png')),frame)
    r=evaluate(reference,json.loads(Path(a.calibration).read_text()))
    Path(a.output).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='details'},indent=2))
