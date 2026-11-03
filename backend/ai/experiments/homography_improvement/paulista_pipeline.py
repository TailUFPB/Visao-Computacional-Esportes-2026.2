"""CPU broadcast experiment: cache inference, register camera and replay variants."""
import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import weights
cv2.setNumThreads(2)

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'outputs/issue-20/paulista'
CLIP=ROOT/'videos/campeonato_paulista_3x3/teste_10m_11m.mp4'

def frames(limit=None):
    cap=cv2.VideoCapture(str(CLIP))
    if not cap.isOpened():raise RuntimeError(str(CLIP))
    i=0
    try:
        while limit is None or i<limit:
            ok,im=cap.read()
            if not ok:break
            yield i,im;i+=1
    finally:cap.release()

def prepare():
    samples=[]
    for i,im in frames():
        if i in [0,30,90,150,300,450,600,750,899]:
            cv2.imwrite(str(OUT/f'images/frame_{i:04d}.jpg'),im)
        if i<150 and i%5==0:samples.append(im)
    if not samples:raise RuntimeError('Empty clip')
    cv2.imwrite(str(OUT/'images/median.jpg'),np.median(samples,axis=0).astype(np.uint8))

def resume_point(existing):
    """Frame por onde continuar, recusando cache fora de ordem ou com frame repetido.

    O cache é escrito em append e tudo depois dele lê por índice de linha, então dois
    processos no mesmo arquivo duplicam frames em silêncio e desalinham pose, times,
    features e as referências de identidade. Melhor falhar alto.
    """
    frames=[r['frame'] for r in existing]
    if frames!=list(range(len(frames))):
        raise SystemExit('cache de detecções inconsistente (frame repetido ou fora de ordem); apague e rode de novo')
    return len(frames)


def detect():
    import torch
    torch.set_num_threads(2)
    from src.detectors.players.rfdetr_detector import RFDETRDetector
    detector=RFDETRDetector(weights_path=str(weights.detector_path()),confidence=.2,optimize_inference=False)
    # Só `player`, de propósito. Parece defeito — quem está com a bola ou arremessando também
    # sai como player-in-possession/jump-shot/layup-dunk/shot-block — mas aceitar essas classes
    # foi medido e piora: 102 -> 99 acertos em teste1+teste2. O RF-DETR não faz NMS entre
    # classes, então a mesma pessoa vem com dois rótulos, e das 2750 caixas a mais só 209
    # chegam ao rastreador (o resto cai em conf<0.25, fora de quadra ou no deduplicate do
    # `features`); essas 209 são jogador no ar ou em aglomeração, onde o pé projetado erra.
    # Ver docs/task4-chaves/filtro-de-classe.md.
    names=detector.class_names
    entries=names.items() if isinstance(names,dict) else enumerate(names)
    player_ids={int(k) for k,v in entries if str(v).lower()=='player'}
    dest=OUT/'cache/detections.jsonl'
    existing=[json.loads(l) for l in dest.read_text().splitlines()] if dest.exists() else []
    start=resume_point(existing)
    with dest.open('a') as f:
        for i,im in frames():
            if i<start:continue
            all_det=detector.detect(im)
            ds=[d for d in all_det if int(d[5]) in player_ids]
            f.write(json.dumps({'frame':i,'detections':ds})+'\n');f.flush()
            if i%30==0:print('detect',i,'people',len(ds),flush=True)

def pose():
    import torch
    torch.set_num_threads(2)
    from src.pose.pose_estimator import PoseEstimator
    estimator=PoseEstimator(weights_path=str(weights.pose_path()),image_size=256,keypoint_conf_threshold=.4,device='cpu')
    rows=[json.loads(l) for l in (OUT/'cache/detections.jsonl').read_text().splitlines()]
    dest=OUT/'cache/pose.jsonl'
    start=len(dest.read_text().splitlines()) if dest.exists() else 0
    with dest.open('a') as f:
        for (i,im),row in zip(frames(),rows):
            if i<start:continue
            crops=[];origins=[];boxes=[];indexes=[]
            for j,d in enumerate(row['detections']):
                x1,y1,x2,y2=d[:4];w=x2-x1;h=y2-y1
                a,b=max(0,int(x1-w*.12)),max(0,int(y1-h*.08))
                c,e=min(im.shape[1],int(x2+w*.12)),min(im.shape[0],int(y2+h*.08))
                if c<=a or e<=b:continue
                crops.append(im[b:e,a:c]);origins.append((a,b));boxes.append(np.array(d[:4]));indexes.append(j)
            poses=estimator.estimate_on_crops(crops,origins,boxes)
            items=[None]*len(row['detections'])
            for j,p in zip(indexes,poses):
                if p is not None:items[j]=[[float(v) if np.isfinite(v) else None for v in k] for k in p]
            f.write(json.dumps({'frame':i,'poses':items})+'\n');f.flush()
            if i%30==0:print('pose',i,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(epilog='Para todas as etapas (calibração, tracking, avaliação) use run_game.py.')
    p.add_argument('stage',choices=['prepare','detect','pose'])
    p.add_argument('--video',help='corte a processar (padrão: trecho original de 10-11 min)')
    p.add_argument('--out',help='pasta de saída (padrão: outputs/issue-20/paulista)')
    a=p.parse_args()
    if a.video:CLIP=Path(a.video).resolve()
    if a.out:OUT=Path(a.out).resolve()
    for d in ['images','cache']:(OUT/d).mkdir(parents=True,exist_ok=True)
    globals()[a.stage]()
