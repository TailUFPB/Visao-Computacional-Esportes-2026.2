"""OSNet embeddings from unchanged detection boxes. Resume append-only.

Device from devices.torch_device('reid'): CPU on the Mac unless CV_REID_DEVICE/CV_DEVICE say otherwise."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from vendor.osnet import osnet_x0_25,osnet_x1_0
from paulista_pipeline import ROOT,OUT,frames
import weights
from devices import torch_device

def load_model(size='x0_25'):
    path=weights.reid_path(size)
    state=torch.load(path,map_location='cpu',weights_only=True)
    state=state.get('state_dict',state)
    state={k.removeprefix('module.'):v for k,v in state.items()}
    constructor=osnet_x0_25 if size=='x0_25' else osnet_x1_0
    model=constructor(num_classes=state['classifier.weight'].shape[0],pretrained=False)
    model.load_state_dict(state,strict=True);model.eval()
    return model

def manifest_devices(previous,device,processed):
    """Dispositivos que calcularam as linhas do cache: rodada sem frame novo não muda o registro."""
    old=[] if previous is None else previous.get('devices',[previous['device']] if previous.get('device') else [])
    return sorted(set(old)|({device} if processed else set()))

def device_label(devices):
    return devices[0] if len(devices)==1 else 'misto: '+'+'.join(devices)

def crop_tensor(im,box):
    x1,y1,x2,y2=np.array(box[:4],int)
    crop=im[max(0,y1):min(im.shape[0],y2),max(0,x1):min(im.shape[1],x2)]
    if crop.size==0:raise ValueError('Empty crop')
    rgb=cv2.cvtColor(cv2.resize(crop,(128,256)),cv2.COLOR_BGR2RGB).astype(np.float32)/255
    rgb=(rgb-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    return torch.from_numpy(rgb.transpose(2,0,1).copy())

def main(size='x0_25'):
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    device=torch_device('reid')
    dest=OUT/'tracking_v2';dest.mkdir(exist_ok=True)
    suffix='' if size=='x0_25' else '_x1'
    path=dest/f'reid_embeddings{suffix}.jsonl'
    start=len(path.read_text().splitlines()) if path.exists() else 0
    model=load_model(size).to(device);rows=[json.loads(l) for l in (OUT/'cache/detections.jsonl').read_text().splitlines()]
    started=time.monotonic();processed=0
    with path.open('a') as file,torch.inference_mode():
        for i,im in frames():
            if i<start:continue
            processed+=1
            boxes=rows[i]['detections'];embeddings=[]
            if boxes:
                tensor=torch.stack([crop_tensor(im,d) for d in boxes]).to(device)
                vectors=torch.nn.functional.normalize(model(tensor),dim=1).cpu().numpy()
                embeddings=vectors.tolist()
            file.write(json.dumps({'frame':i,'embeddings':embeddings})+'\n');file.flush()
            if i%150==0:print('reid',i,'elapsed_s',round(time.monotonic()-started,1),flush=True)
    files=[weights.reid_path(size),Path(__file__).parent/'vendor/osnet.py',OUT/'cache/detections.jsonl']
    manifest_path=dest/f'reid_manifest{suffix}.json'
    previous=json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    devices=manifest_devices(previous,device,processed)
    manifest={'model':f'OSNet {size} MSMT17 combineall','source':'https://huggingface.co/kaiyangzhou/osnet',
              'preprocess':'RGB 256x128 ImageNet normalization, L2 output','device':device_label(devices),'devices':devices,'frames':len(rows),
              'sha256':{(str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    manifest_path.write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--size',choices=['x0_25','x1_0'],default='x0_25')
    main(parser.parse_args().size)
