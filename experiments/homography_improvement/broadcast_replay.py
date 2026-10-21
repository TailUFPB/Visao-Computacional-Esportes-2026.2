"""Paired replay of cached public broadcast; no inference variation between modes."""
import argparse
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np
import supervision as sv
from paulista_pipeline import OUT,frames
from geometry import project,court_curves
from tracking import foot,appearance,deduplicate
from camera_guard import CameraGuard
from recovery_tracking import RecoveryTracker,team
from evaluate_pipeline import colour,world_pixel
import game_config

def registration():
    reference=cv2.imread(str(OUT/'images/median.jpg'))
    guard=CameraGuard(reference)
    dets=[json.loads(l) for l in (OUT/'cache/detections.jsonl').read_text().splitlines()] if (OUT/'cache/detections.jsonl').exists() else []
    rows=[]
    for i,im in frames():
        boxes=dets[i]['detections'] if i<len(dets) else []
        h,info=guard.estimate(im,boxes)
        rows.append({'frame':i,'current_to_reference':None if h is None else h.tolist(),**info})
        if i%150==0:print('registration',i,info,flush=True)
    (OUT/'cache/registration.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (OUT/'cache/registration_manifest.json').write_text(json.dumps(registration_signature(),indent=2))
    return rows

def registration_signature():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [OUT/'images/median.jpg',OUT/'cache/detections.jsonl',Path(__file__).parent/'camera_guard.py']}

def item(im,d,p,h,j,method):
    fp,source=foot(d,p,method,sole_fraction=.06,maximum_lift_fraction=.12)
    return {'bbox':np.array(d[:4]),'confidence':d[4],'index':j,'foot':fp,
            'world':project([fp],h)[0].astype(float),'source':source,
            'association_world':project([[(d[0]+d[2])/2,d[3]]],h)[0].astype(float),
            'appearance':appearance(im,d),'team':team(im,d),
            'projectable':d[3]<im.shape[0]-2 and d[0]>1 and d[2]<im.shape[1]-2}

def serial(tid,d,position):
    return {'id':None if tid is None else int(tid),'detection_index':int(d['index']),'bbox':d['bbox'].tolist(),
            'foot_px':d['foot'].tolist(),'world':np.asarray(position).tolist(),
            'raw_world':d['world'].tolist(),'source':d['source'],'team':d['team'],
            'projectable':bool(d['projectable'])}

def replay():
    detections=[json.loads(l) for l in (OUT/'cache/detections.jsonl').read_text().splitlines()]
    poses=[json.loads(l) for l in (OUT/'cache/pose.jsonl').read_text().splitlines()]
    manifest=OUT/'cache/registration_manifest.json'
    regs=[json.loads(l) for l in (OUT/'cache/registration.jsonl').read_text().splitlines()] if manifest.exists() and json.loads(manifest.read_text())==registration_signature() else registration()
    initial=np.array(json.loads((OUT/'config/automatic_median.json').read_text())['camera_to_world'])
    refined=np.array(json.loads((OUT/'config/refined.json').read_text())['camera_to_world'])
    trackers={mode:RecoveryTracker(smooth=mode=='final') for mode in ['team_bbox','team_pose','final']}
    baseline=sv.ByteTrack(track_activation_threshold=.5,lost_track_buffer=45,minimum_consecutive_frames=2,frame_rate=15)
    result={m:[] for m in ['baseline','team_bbox','team_pose','final']}
    for (i,im),dr,pr,reg in zip(frames(),detections,poses,regs):
        raw=dr['detections']
        baseitems=[item(im,d,pr['poses'][j],initial,j,'bbox') for j,d in enumerate(raw) if d[4]>=.4]
        ds=sv.Detections(xyxy=np.array([d['bbox'] for d in baseitems]),confidence=np.array([d['confidence'] for d in baseitems]),class_id=np.full(len(baseitems),4)) if baseitems else sv.Detections.empty()
        tracked=baseline.update_with_detections(ds)
        baseplayers=[]
        for box,tid in zip(tracked.xyxy,tracked.tracker_id):
            d=min(baseitems,key=lambda p:np.linalg.norm(p['bbox']-box));baseplayers.append(serial(tid,d,d['world']))
        result['baseline'].append({'frame':i,'players':baseplayers,'valid':True,'camera_to_world':initial.tolist()})
        active=reg['valid'] and reg['current_to_reference'] is not None
        h=refined@np.array(reg['current_to_reference']) if active else None
        for mode,tracker in trackers.items():
            players=[]
            if active:
                items=deduplicate([item(im,d,pr['poses'][j],h,j,'bbox' if mode=='team_bbox' else 'pose') for j,d in enumerate(raw) if d[4]>=.3],.6)
                for d in items:
                    a=d['bbox'];d['overlap']=any(k is not d and
                        np.maximum(np.minimum(a[2:],k['bbox'][2:])-np.maximum(a[:2],k['bbox'][:2]),0).prod()>
                        .2*np.maximum(a[2:]-a[:2],0).prod() for k in items)
                players=[serial(s.tid,d,s.display) for s,d in tracker.update(items)]
                if mode=='final':
                    assigned={p['detection_index'] for p in players}
                    for d in items:
                        if (d['index'] not in assigned and d['team'] in game_config.team_names() and d['confidence']>=.65 and
                                game_config.in_court(d['association_world'],0)):
                            # Position observed, identity uncertain: never silently hide
                            # a visible athlete or pretend an invented ID is recovered.
                            players.append(serial(None,d,d['world']))
            else:tracker.pause()
            result[mode].append({'frame':i,'players':players,'valid':active,'reason':reg['reason'],
                                 'camera_to_world':None if h is None else h.tolist()})
        if i%150==0:print('replay',i,'observed',len(result['final'][-1]['players']),flush=True)
    for mode,rows in result.items():
        (OUT/f'cache/{mode}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return result

def render_row(im,row,title,trails):
    camera=cv2.resize(im,(960,540))
    court=np.full((540,600,3),245,np.uint8)
    for curve in court_curves(11):
        cv2.polylines(court,[np.array([world_pixel(p) for p in curve],np.int32)],False,(110,110,110),1,cv2.LINE_AA)
    for p in row['players']:
        c=colour(p['id']) if p['id'] is not None else game_config.draw_colour(p['team'])
        label=str(p['id']) if p['id'] is not None else '?'
        a=np.array(p['bbox'])*.75
        # Interpolated positions (offline_refine.fill) are estimates: thin box, hollow foot.
        estimated=p.get('interpolated',False)
        cv2.rectangle(camera,tuple(a[:2].astype(int)),tuple(a[2:].astype(int)),c,1 if estimated else 2)
        cv2.putText(camera,label,(int(a[0]),max(42,int(a[1])-5)),cv2.FONT_HERSHEY_SIMPLEX,.7,c,2)
        cv2.circle(camera,tuple((np.array(p['foot_px'])*.75).astype(int)),4,c,1 if estimated else -1)
        if not p['projectable']:continue
        u,v=p['world']
        if not (0<=u<=15 and 0<=v<=11):continue
        loc=world_pixel([u,v]);hist=trails.setdefault(p['id'],[]) if p['id'] is not None else []
        hist.append(loc);del hist[:-15]
        if len(hist)>1:cv2.polylines(court,[np.array(hist,np.int32)],False,c,1)
        cv2.circle(court,loc,7,c,-1)
        cv2.putText(court,label,(loc[0]+8,loc[1]+4),cv2.FONT_HERSHEY_SIMPLEX,.6,(30,30,30),1)
    if not row['valid']:
        trails.clear()
        cv2.putText(court,'PROJECAO SUSPENSA',(40,450),cv2.FONT_HERSHEY_SIMPLEX,.9,(20,20,200),2)
        cv2.putText(court,'Camera nao confirmada',(40,480),cv2.FONT_HERSHEY_SIMPLEX,.6,(30,30,30),1)
    cv2.rectangle(camera,(0,0),(960,35),(20,20,20),-1)
    cv2.putText(camera,title,(10,24),cv2.FONT_HERSHEY_SIMPLEX,.57,(255,255,255),1)
    cv2.putText(court,f"Atletas observados: {len(row['players'])}",(40,520),cv2.FONT_HERSHEY_SIMPLEX,.6,(30,30,30),1)
    return np.hstack([camera,court])

def render(outputs):
    comparison=cv2.VideoWriter(str(OUT/'videos/comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),15,(1560,1080))
    final=cv2.VideoWriter(str(OUT/'videos/improved.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),15,(1560,540))
    trails={'baseline':{},'final':{}}
    try:
        for i,im in frames():
            if i>=len(outputs['final']):break
            top=render_row(im,outputs['baseline'][i],'ANTES: calibracao automatica inicial + bbox + ByteTrack',trails['baseline'])
            bottom=render_row(im,outputs['final'][i],'DEPOIS: linhas + camera validada + equipes + recuperacao + pes',trails['final'])
            pair=np.vstack([top,bottom]);comparison.write(pair);final.write(bottom)
            if i in [30,90,150,300,450,600,750,899]:cv2.imwrite(str(OUT/f'images/comparison_{i:04d}.jpg'),pair)
    finally:comparison.release();final.release()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration-only',action='store_true');p.add_argument('--reuse',action='store_true');p.add_argument('--no-video',action='store_true')
    a=p.parse_args()
    if a.registration_only:registration()
    else:
        outputs={m:[json.loads(l) for l in (OUT/f'cache/{m}.jsonl').read_text().splitlines()] for m in ['baseline','team_bbox','team_pose','final']} if a.reuse else replay()
        if not a.no_video:render(outputs)
