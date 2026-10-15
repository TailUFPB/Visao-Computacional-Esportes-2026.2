"""Automatically refine an assisted calibration against observed white court lines.

No held-out reference coordinates are used by the optimizer. An initial court
orientation is required: anonymous white segments do not identify the court.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from geometry import court_curves, project, matrices, OUT, ANNOTATIONS, validation

def white_lines(image):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    # White line centres, not all edges of coloured court regions.
    mask=cv2.inRange(hsv,np.array([0,0,155]),np.array([179,90,255]))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    return mask

def refine(image,initial,depth,maximum_shift=10):
    h,w=image.shape[:2]
    mask=white_lines(image)
    distance=cv2.distanceTransform(255-mask,cv2.DIST_L2,5)
    anchors=np.float32([[5.05,0],[9.95,0],[9.95,5.8],[5.05,5.8]])
    pixels=project(anchors,np.linalg.inv(initial)).astype(np.float64)
    curves=court_curves(depth)
    samples=[]
    for curve in curves:
        for a,b in zip(curve,curve[1:]):
            n=max(2,int(np.linalg.norm(b-a)/.12)+1)
            samples.extend(np.linspace(a,b,n,endpoint=False))
    samples=np.asarray(samples)
    visible=project(samples,np.linalg.inv(initial))
    keep=(visible[:,0]>8)&(visible[:,0]<w-8)&(visible[:,1]>8)&(visible[:,1]<h-8)
    samples=samples[keep]
    visible=visible[keep]
    initial_distance=cv2.remap(distance,visible[:,0].reshape(-1,1),visible[:,1].reshape(-1,1),cv2.INTER_LINEAR).ravel()
    # Ignore portions absent from the actual court (e.g. a full template circle
    # while only a semicircle is painted). This is a local assisted refinement.
    samples=samples[initial_distance<6]
    if len(samples)<30 or cv2.countNonZero(mask)<100:
        return initial.copy(),{'accepted':False,'reason':'insufficient visible line evidence'}
    def matrix(delta):
        return cv2.getPerspectiveTransform(anchors,(pixels+delta.reshape(4,2)).astype(np.float32))
    def residual(delta):
        q=project(samples,matrix(delta))
        x=np.clip(q[:,0],0,w-1).astype(np.float32).reshape(-1,1)
        y=np.clip(q[:,1],0,h-1).astype(np.float32).reshape(-1,1)
        d=cv2.remap(distance,x,y,cv2.INTER_LINEAR).ravel()
        outside=np.maximum(-q,0).sum(axis=1)+np.maximum(q-[w-1,h-1],0).sum(axis=1)
        return np.r_[np.minimum(d,20)+outside,delta*.15]
    def jacobian(delta):
        # cv2 samples float32 maps: default tiny finite differences round to zero.
        columns=[]
        for j in range(8):
            step=np.zeros(8);step[j]=.4
            columns.append((residual(delta+step)-residual(delta-step))/.8)
        return np.asarray(columns).T
    fit=least_squares(residual,np.zeros(8),jac=jacobian,bounds=(-maximum_shift,maximum_shift),
                      loss='soft_l1',f_scale=2,max_nfev=150)
    before=residual(np.zeros(8))[:-8]
    after=residual(fit.x)[:-8]
    candidate=np.linalg.inv(matrix(fit.x))
    accepted=np.mean(after)<np.mean(before) and np.isfinite(candidate).all()
    info={'accepted':bool(accepted),'line_sample_count':len(samples),
          'before_line_distance_px':float(np.mean(before)),
          'after_line_distance_px':float(np.mean(after)),
          'anchor_shift_px':fit.x.reshape(4,2).tolist(),
          'note':'training alignment score; not an independent error measurement'}
    return candidate if accepted else initial.copy(),info

def draw(image,h,depth,path):
    im=image.copy()
    for curve in court_curves(depth):
        q=project(curve,np.linalg.inv(h))
        if np.isfinite(q).all() and np.abs(q).max()<1e6:
            cv2.polylines(im,[q.astype(np.int32)],False,(0,255,255),2,cv2.LINE_AA)
    cv2.imwrite(str(path),im)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scene',choices=['indoor','outdoor'])
    p.add_argument('--image');p.add_argument('--calibration');p.add_argument('--output')
    a=p.parse_args()
    if a.scene:
        image=cv2.imread(str(OUT/a.scene/'images/median.png'))
        old,new=matrices(a.scene)
        initial=new if a.scene=='indoor' else old
        depth=ANNOTATIONS[a.scene]['depth_m']
        dest=OUT/a.scene/'config/line_refined.json'
    else:
        image=cv2.imread(a.image)
        cfg=json.loads(Path(a.calibration).read_text())
        initial=np.array(cfg['camera_to_world']);depth=cfg['depth_m'];dest=Path(a.output)
    refined,info=refine(image,initial,depth)
    result={'camera_to_world':refined.tolist(),'depth_m':depth,'source_size_px':[image.shape[1],image.shape[0]],'fit':info}
    if a.scene:
        result['development_before']=validation(a.scene,initial)
        result['development_after']=validation(a.scene,refined)
    dest.write_text(json.dumps(result,indent=2))
    draw(image,refined,depth,dest.with_suffix('.png'))
    print(json.dumps(info,indent=2))
