"""Raw detection crops for manual identity audit, without tracker outputs."""
import json
import cv2
import numpy as np
from paulista_pipeline import OUT,frames

def main(samples=None):
    if samples is None:samples=[30,60,120,180,240,270,390,510,570,630,690,810,855]
    rows=[json.loads(l) for l in (OUT/'cache/detections.jsonl').read_text().splitlines()]
    dest=OUT/'tracking_v2/reference_sheets';dest.mkdir(parents=True,exist_ok=True)
    for i,im in frames():
        if i not in samples:continue
        cells=[]
        for j,d in enumerate(rows[i]['detections']):
            if d[4]<.4:continue
            x1,y1,x2,y2=np.array(d[:4],int);crop=im[max(0,y1):y2,max(0,x1):x2]
            cell=np.full((290,170,3),230,np.uint8)
            scale=min(160/crop.shape[1],250/crop.shape[0]);small=cv2.resize(crop,None,fx=scale,fy=scale)
            cell[30:30+small.shape[0],5:5+small.shape[1]]=small
            cv2.putText(cell,f'frame {i} det {j}',(5,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(20,20,20),1)
            cells.append(cell)
        if cells:cv2.imwrite(str(dest/f'frame_{i:04d}.jpg'),np.hstack(cells))

if __name__=='__main__':main()
