"""Conservative radial-distortion probe from straight court markings.

The nominal camera matrix is assumed, not measured. Results test whether a
one-parameter correction helps straightness; they do not identify a lens/ISP.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from line_refinement import white_lines

def straightness(points):
    center=points.mean(axis=0)
    _,_,v=np.linalg.svd(points-center,full_matrices=False)
    return float(np.sqrt(np.mean(((points-center)@v[-1])**2)))

def probe(image,h):
    height,width=image.shape[:2]
    mask=white_lines(image);yy,xx=np.where(mask>0);pixels=np.c_[xx,yy].astype(float)
    world_lines=[np.array([1.,0,-u]) for u in [0,5.05,9.95,15]]+[np.array([0.,1,-v]) for v in [0,5.8,11]]
    groups=[]
    for line in world_lines:
        li=h.T@line;li/=np.linalg.norm(li[:2])
        near=pixels[np.abs(np.c_[pixels,np.ones(len(pixels))]@li)<3]
        if len(near)<50:continue
        # Only central floor, not crowd/scoreboard or collinear advertising.
        near=near[(near[:,1]>height*.30)&(near[:,1]<height*.84)]
        if len(near)<50 or np.linalg.norm(np.ptp(near,axis=0))<width*.12:continue
        groups.append(near[::max(1,len(near)//500)])
    if len(groups)<3:return {'valid':False,'reason':'too few long visible straight markings'}
    K=np.array([[width,0,width/2],[0,width,height/2],[0,0,1]],float)
    scores=[]
    for k in np.linspace(-.1,.1,41):
        ds=np.array([k,0,0,0,0],float)
        errors=[straightness(cv2.undistortPoints(g.astype(np.float64).reshape(-1,1,2),K,ds,P=K).reshape(-1,2)) for g in groups]
        scores.append({'k1':round(float(k),4),'straightness_rms_px':float(np.mean(errors))})
    best=min(scores,key=lambda s:s['straightness_rms_px']);raw=scores[20]
    improvement=raw['straightness_rms_px']-best['straightness_rms_px']
    return {'valid':True,'group_count':len(groups),'raw':raw,'best_candidate':best,
            'absolute_gain_px':improvement,'recommended':'retain_raw' if improvement<.3 else 'candidate_requires_independent_reprojection_test',
            'note':'assumed intrinsics and automatically selected narrow line strips; not a physical lens calibration or proof of no distortion',
            'grid':scores}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--image',required=True);p.add_argument('--calibration',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();im=cv2.imread(a.image);cfg=json.loads(Path(a.calibration).read_text())
    h=np.array(cfg['camera_to_world']);r=probe(im,h);Path(a.output).write_text(json.dumps(r,indent=2))
    print({k:v for k,v in r.items() if k!='grid'})
