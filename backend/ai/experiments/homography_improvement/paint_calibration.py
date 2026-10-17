"""Scene-specific automatic seed from a yellow rectangular basketball lane.

This is not a generic learned 3x3 calibrator. It requires a fully visible yellow
painted lane and a side camera with basket at image right; fail closed otherwise.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from line_refinement import draw

def yellow_lane(image):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([15,45,130]),np.array([40,255,255]))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError('No yellow lane: manual seed or another detector required')
    contour=max(contours,key=cv2.contourArea)
    if cv2.contourArea(contour)<image.shape[0]*image.shape[1]*.02:
        raise ValueError('Yellow region too small')
    # Players can split the paint into disconnected pieces: include nearby
    # yellow components inside a dilated bounding region of the dominant lane.
    x,y,w,h=cv2.boundingRect(contour)
    nearby=[c for c in contours if cv2.contourArea(c)>100 and
            x-500<cv2.boundingRect(c)[0]<x+w+50 and y-100<cv2.boundingRect(c)[1]<y+h+50]
    hull=cv2.convexHull(np.vstack(nearby))
    polygon=None
    for fraction in np.linspace(.005,.06,100):
        p=cv2.approxPolyDP(hull,fraction*cv2.arcLength(hull,True),True)
        if len(p)==4:
            polygon=p.reshape(4,2).astype(np.float32);break
    if polygon is None:
        raise ValueError('Lane boundary did not form four corners')
    # Known camera orientation is configured, not inferred semantically.
    top=polygon[np.argmin(polygon[:,1])]
    right=polygon[np.argmax(polygon[:,0])]
    bottom=polygon[np.argmax(polygon[:,1])]
    left=polygon[np.argmin(polygon[:,0])]
    ordered=np.array([top,right,bottom,left],np.float32)
    if len(np.unique(ordered,axis=0))!=4:
        raise ValueError(f'Ambiguous lane orientation: {polygon.tolist()}')
    if np.any(ordered[:,0]<4) or np.any(ordered[:,0]>image.shape[1]-5):
        raise ValueError('Lane clipped by frame edge')
    world=np.float32([[5.05,0],[9.95,0],[9.95,5.8],[5.05,5.8]])
    H=cv2.getPerspectiveTransform(ordered,world)
    return H,ordered,mask

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--image',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();im=cv2.imread(a.image)
    h,corners,mask=yellow_lane(im)
    dest=Path(a.output)
    dest.write_text(json.dumps({'camera_to_world':h.tolist(),'source_size_px':[im.shape[1],im.shape[0]],
        'depth_m':11,'lane_corners_px':corners.tolist(),
        'method':'automatic yellow lane mask + convex quadrilateral; configured basket-right orientation',
        'assumptions':'lane width 4.9m/depth 5.8m; full court 15x11m; not physically surveyed'},indent=2))
    draw(im,h,11,dest.with_suffix('.png'));cv2.imwrite(str(dest.with_name('yellow_mask.png')),mask)
    print(corners.tolist())
