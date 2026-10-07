"""Optional shoe-colour descriptors; identity labels are never consulted."""
import json
import cv2
import numpy as np
from paulista_pipeline import OUT,frames
from tracking_v2 import DEST

def main():
    rows=[json.loads(l) for l in (DEST/'features.jsonl').read_text().splitlines()]
    poses=[json.loads(l) for l in (OUT/'cache/pose.jsonl').read_text().splitlines()]
    result=[]
    for i,im in frames():
        descriptors={}
        for p in rows[i]['items']:
            pose=poses[i]['poses'][p['index']];hist=np.zeros(96,np.float32)
            h=p['bbox'][3]-p['bbox'][1];radius=max(4,int(h*.04))
            if pose is not None:
                for index in [15,16]:
                    point=pose[index]
                    if point[0] is None or point[2] is None or point[2]<.65:continue
                    x,y=int(point[0]),int(point[1]+h*.035)
                    crop=im[max(0,y-radius):min(im.shape[0],y+radius),max(0,x-radius):min(im.shape[1],x+radius)]
                    if crop.size:
                        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
                        hist+=cv2.calcHist([hsv],[0,1,2],None,[8,3,4],[0,180,0,256,0,256]).flatten()
            hist=np.sqrt(hist/(hist.sum()+1e-8));descriptors[p['index']]=hist.tolist()
        result.append({'frame':i,'shoes':descriptors})
    (DEST/'visual_attributes.json').write_text(json.dumps(result))

if __name__=='__main__':main()
