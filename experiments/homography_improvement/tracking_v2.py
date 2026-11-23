"""CPU tracking experiment: optical continuity, appearance galleries, no lifetime quota.

Does not train a new detector or infer invisible players as observed.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from paulista_pipeline import OUT,frames
from broadcast_replay import item,serial,render_row
from tracking import deduplicate
from recovery_tracking import RecoveryTracker
import game_config

DEST=OUT/'tracking_v2'

def descriptor(image,box):
    x1,y1,x2,y2=box[:4];w=x2-x1;h=y2-y1
    parts=[]
    for lo,hi in [(0,.22),(.22,.52),(.52,.78)]:
        a,b=max(0,int(x1+.2*w)),min(image.shape[1],int(x2-.2*w))
        c,d=max(0,int(y1+lo*h)),min(image.shape[0],int(y1+hi*h))
        crop=image[c:d,a:b]
        if crop.size:
            hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
            hist=cv2.calcHist([hsv],[0,1,2],None,[8,3,4],[0,180,0,256,0,256]).flatten()
            hist=np.sqrt(hist/(hist.sum()+1e-8))
        else:hist=np.zeros(96)
        parts.append(hist)
    return np.concatenate(parts).astype(np.float32)

def appearance_distance(a,b):
    if a.size!=288:
        return float(np.clip(1-np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8),0,2))
    # Head helps distinguish hair/skin; uniforms alone cannot separate teammates.
    distances=[np.linalg.norm(x-y)/np.sqrt(2) for x,y in zip(a.reshape(3,-1),b.reshape(3,-1))]
    return float(np.dot(distances,[.4,.35,.25]))

def box_iou(a,b):
    inter=np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0).prod()
    union=np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod()-inter
    return float(inter/max(union,1e-8))

def optical_boxes(previous,current,boxes):
    """Box shift by Lucas-Kanade on corners inside each box. Same output as the original per-box
    version, ~9x faster: corners are searched only in the box crop (with an 8 px margin, so the
    corner response sees the same neighbourhood as on the full image) and all boxes' points go
    through one forward and one backward LK call (each point is tracked independently)."""
    H,W=previous.shape[:2];points,owners,heights=[],[],[]
    for k,box in enumerate(boxes):
        x1,y1,x2,y2=np.asarray(box[:4],int);w=x2-x1;h=y2-y1;heights.append(h)
        a,b=max(0,int(x1+.15*w)),min(W,int(x2-.15*w))
        c,d=max(0,int(y1+.08*h)),min(H,int(y1+.70*h))
        if b<=a or d<=c:continue
        A,B,C,D=max(0,a-8),min(W,b+8),max(0,c-8),min(H,d+8)
        mask=np.zeros((D-C,B-A),np.uint8);mask[c-C:d-C,a-A:b-A]=255
        found=cv2.goodFeaturesToTrack(previous[C:D,A:B],40,.015,4,mask=mask)
        if found is not None and len(found)>=5:
            points.append(found+np.float32([A,C]));owners+=[k]*len(found)
    result=[None]*len(boxes)
    if not points:return result
    points=np.concatenate(points);owners=np.array(owners)
    moved,status,_=cv2.calcOpticalFlowPyrLK(previous,current,points,None,winSize=(21,21),maxLevel=3)
    back,back_status,_=cv2.calcOpticalFlowPyrLK(current,previous,moved,None,winSize=(21,21),maxLevel=3)
    good_all=(status.ravel()==1)&(back_status.ravel()==1)&(np.linalg.norm(back-points,axis=2).ravel()<1.5)
    for k in sorted(set(owners.tolist())):
        sel=owners==k;good=good_all[sel];h=heights[k]
        if good.sum()>=5:
            delta=(moved[sel]-points[sel])[good,0];shift=np.median(delta,axis=0)
            residual=np.linalg.norm(delta-shift,axis=1)
            if np.median(residual)<max(7,.08*h) and np.linalg.norm(shift)<max(80,.7*h):
                result[k]={'bbox':(np.asarray(boxes[k][:4])+np.tile(shift,2)).tolist(),'points':int(good.sum()),'spread_px':float(np.median(residual))}
    return result

def prepare():
    detections=[json.loads(l) for l in (OUT/'cache/detections.jsonl').read_text().splitlines()]
    poses=[json.loads(l) for l in (OUT/'cache/pose.jsonl').read_text().splitlines()]
    regs=[json.loads(l) for l in (OUT/'cache/registration.jsonl').read_text().splitlines()]
    refined=np.array(json.loads((OUT/'config/refined.json').read_text())['camera_to_world'])
    import team_model
    teams=team_model.lookup(OUT)
    previous=None;previous_boxes=[];rows=[]
    for (i,im),dr,pr,reg in zip(frames(),detections,poses,regs):
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        flow=optical_boxes(previous,gray,previous_boxes) if previous is not None and reg['valid'] and regs[i-1]['valid'] else [None]*len(previous_boxes)
        h=refined@np.array(reg['current_to_reference']) if reg['valid'] else None
        items=[]
        if h is not None:
            for j,d in enumerate(dr['detections']):
                if d[4]<.25:continue
                p=item(im,d,pr['poses'][j],h,j,'pose')
                if teams is not None:p['team']=team_model.label(teams,i,j)
                if p['team']=='official' or not game_config.in_court(p['association_world']):continue
                p['descriptor']=descriptor(im,d)
                items.append(p)
            items=deduplicate(items,.6)
            for p in items:
                p['overlap']=any(q is not p and box_iou(p['bbox'],q['bbox'])>.12 for q in items)
        rows.append({'frame':i,'valid':bool(reg['valid']),'reason':reg['reason'],'camera_to_world':None if h is None else h.tolist(),
                     'flow_previous_detections':flow,'items':[{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in p.items()} for p in items]})
        previous=gray;previous_boxes=dr['detections']
        if i%150==0:print('features',i,flush=True)
    (DEST/'features.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),newline='\n')

class GalleryTracker:
    def __init__(self,flow_weight=2.,appearance_weight=1.,max_gap=150):
        self.states=[];self.next_id=1;self.flow_weight=flow_weight;self.appearance_weight=appearance_weight;self.max_gap=max_gap

    def update(self,row):
        frame=row['frame'];items=row['items'];states=[s for s in self.states if frame-s['last']<=self.max_gap]
        for p in items:
            for key in ['bbox','association_world','world','descriptor','foot']:p[key]=np.array(p[key])
        cost=np.full((len(states),len(items)),1e5)
        for i,s in enumerate(states):
            gap=frame-s['last'];expected=s['position']+s['velocity']*min(gap/15,.4)
            flow=None
            if gap==1 and s['index']<len(row['flow_previous_detections']):flow=row['flow_previous_detections'][s['index']]
            for j,p in enumerate(items):
                distance=np.linalg.norm(p['association_world']-expected)
                gate=min(7.,1.5+3.5*gap/15)
                predicted_box=np.array(flow['bbox']) if flow else s['bbox']
                overlap=box_iou(predicted_box,p['bbox'])
                app=min(appearance_distance(g,p['descriptor']) for g in s['gallery'])
                mismatch=p['team'] not in (s['team'],'unknown')
                if distance>gate and overlap<.3:continue
                if gap>15 and app>.65:continue
                # Continuity outranks a transient team-colour mistake at an overlap.
                if mismatch and not(gap<=2 and overlap>.35):continue
                cost[i,j]=distance/gate+self.appearance_weight*app
                if gap<=5:
                    center=np.linalg.norm((predicted_box[:2]+predicted_box[2:]-p['bbox'][:2]-p['bbox'][2:])/2)
                    size=max(40,np.linalg.norm(predicted_box[2:]-predicted_box[:2]))
                    cost[i,j]=center/size+self.appearance_weight*.5*app+self.flow_weight*(1-overlap)
                if gap>15:cost[i,j]+=.2*gap/self.max_gap
        assignments=[];used=set()
        matches=[]
        if cost.size:
            # Recent tracks get first claim on their observations. Dormant tracks
            # must not steal a continuous athlete just because they lack an IoU term.
            remaining=set(range(len(items)))
            for recent in [True,False]:
                indices=[i for i,s in enumerate(states) if (frame-s['last']<=5)==recent]
                cols=sorted(remaining)
                if not indices or not cols:continue
                rr,cc=linear_sum_assignment(cost[np.ix_(indices,cols)])
                for ri,cj in zip(rr,cc):
                    i,j=indices[ri],cols[cj]
                    if cost[i,j]<1e5:matches.append((i,j));remaining.remove(j)
            for i,j in matches:
                if cost[i,j]>=1e5:continue
                s,p=states[i],items[j];gap=frame-s['last'];used.add(j)
                velocity=(p['association_world']-s['position'])/(gap/15)
                norm=np.linalg.norm(velocity)
                if norm>9:velocity*=9/norm
                s['velocity']=.6*velocity+.4*s['velocity'] if gap<5 else np.zeros(2)
                s['last']=frame;s['position']=p['association_world'].copy();s['bbox']=p['bbox'].copy();s['index']=p['index'];s['seen']+=1
                if p['confidence']>.8 and not p['overlap'] and frame-s['gallery_frame']>=15:
                    s['gallery'].append(p['descriptor'].copy());s['gallery']=s['gallery'][-8:];s['gallery_frame']=frame
                assignments.append((s,p))
        for j,p in enumerate(items):
            if j in used or p['confidence']<.65 or p['team']=='unknown':continue
            s={'id':self.next_id,'team':p['team'],'position':p['association_world'].copy(),'velocity':np.zeros(2),'bbox':p['bbox'].copy(),
               'gallery':[p['descriptor'].copy()],'gallery_frame':frame,'last':frame,'index':p['index'],'seen':1}
            self.states.append(s);self.next_id+=1;assignments.append((s,p))
        # New tracks require repeated observations; unconfirmed observations are explicit '?'.
        players=[serial(s['id'] if s['seen']>=3 else None,p,p['world']) for s,p in assignments]
        assigned={p['detection_index'] for p in players}
        for p in items:
            if p['index'] not in assigned and p['confidence']>=.65 and p['team'] in game_config.team_names():
                players.append(serial(None,p,p['world']))
        return {k:row[k] for k in ['frame','valid','reason','camera_to_world']}|{'players':players}

def run(name='flow_gallery',flow_weight=2.,appearance_weight=1.,max_gap=150):
    rows=[json.loads(l) for l in (DEST/'features.jsonl').read_text().splitlines()]
    tracker=GalleryTracker(flow_weight,appearance_weight,max_gap)
    output=[]
    for row in rows:
        if row['valid']:out=tracker.update(row)
        else:
            for s in tracker.states:s['velocity'][:]=0
            out={k:row[k] for k in ['frame','valid','reason','camera_to_world']}|{'players':[]}
        output.append(out)
    (DEST/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in output),newline='\n')
    return output

def incremental(name,appearance_weight=1.,flow_weight=0.,quota=None,cascade=False,neural=False,descriptor_gate=None,long_gap_motion_weight=1.,reid_size='x0_25',attribute_weight=0.,cuts=(),active_quota_frames=None,team_mismatch_cost=None,team_vote_decay=None,swap_check=None):
    rows=[json.loads(l) for l in (DEST/'features.jsonl').read_text().splitlines()]
    embedding_file='reid_embeddings.jsonl' if reid_size=='x0_25' else 'reid_embeddings_x1.jsonl'
    embeddings=[json.loads(l) for l in (DEST/embedding_file).read_text().splitlines()] if neural else None
    attributes=json.loads((DEST/'visual_attributes.json').read_text()) if attribute_weight else None
    tracker=RecoveryTracker(smooth=True,max_per_team=quota,descriptor_weight=appearance_weight,flow_weight=flow_weight,cascade=cascade,
                            descriptor_gate=descriptor_gate,long_gap_motion_weight=long_gap_motion_weight,active_quota_frames=active_quota_frames,
                            team_mismatch_cost=team_mismatch_cost,team_vote_decay=team_vote_decay,swap_check=swap_check)
    result=[];cuts=set(cuts)
    import team_model
    teams=team_model.lookup(OUT)
    for row in rows:
        players=[]
        if row['frame'] in cuts:tracker.cut()
        if row['valid']:
            items=[p for p in row['items'] if p['confidence']>=.3]
            for p in items:
                # Time de baixa confiança vira unknown na associação (team_model.min_confidence).
                if teams is not None:p['team']=team_model.label(teams,row['frame'],p['index'])
                if neural:
                    embedding=embeddings[row['frame']]['embeddings'][p['index']]
                    if attribute_weight:
                        head=p['descriptor'][:96]
                        shoes=attributes[row['frame']]['shoes'].get(str(p['index']),[0.]*96)
                        embedding=np.r_[embedding,attribute_weight*np.array(head),attribute_weight*np.array(shoes)]
                    p['descriptor']=embedding
                for key in ['bbox','association_world','world','descriptor','foot','appearance']:p[key]=np.array(p[key],np.float32)
                p['previous_flow']=row['flow_previous_detections']
            players=[serial(s.tid,p,s.display) for s,p in tracker.update(items)]
            assigned={p['detection_index'] for p in players}
            for p in items:
                if p['index'] not in assigned and p['confidence']>=.65 and p['team'] in game_config.team_names():
                    players.append(serial(None,p,p['world']))
        else:tracker.pause()
        result.append({k:row[k] for k in ['frame','valid','reason','camera_to_world']}|{'players':players})
    (DEST/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result),newline='\n')
    if swap_check:print('destrocas',tracker.swaps)
    return result

def render(name):
    old=[json.loads(l) for l in (OUT/'cache/final.jsonl').read_text().splitlines()]
    new=[json.loads(l) for l in (DEST/f'{name}.jsonl').read_text().splitlines()]
    writer=cv2.VideoWriter(str(DEST/f'{name}_comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),15,(1560,1080))
    trails=[{},{}]
    try:
        for i,im in frames():
            pair=np.vstack([render_row(im,old[i],'ETAPA ANTERIOR: acompanhamento por movimento e cor',trails[0]),
                            render_row(im,new[i],'NOVO: continuidade visual + galeria + entradas de atletas',trails[1])])
            writer.write(pair)
            if i in [90,150,450,600,750,899]:cv2.imwrite(str(DEST/f'{name}_{i:04d}.jpg'),pair)
    finally:writer.release()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run','incremental','render']);p.add_argument('--name',default='flow_gallery')
    p.add_argument('--flow-weight',type=float,default=2.);p.add_argument('--appearance-weight',type=float,default=1.);p.add_argument('--max-gap',type=int,default=150)
    p.add_argument('--quota',type=int);p.add_argument('--cascade',action='store_true');p.add_argument('--neural',action='store_true')
    a=p.parse_args();DEST.mkdir(parents=True,exist_ok=True)
    if a.stage=='prepare':prepare()
    elif a.stage=='run':run(a.name,a.flow_weight,a.appearance_weight,a.max_gap)
    elif a.stage=='incremental':incremental(a.name,a.appearance_weight,a.flow_weight,a.quota,a.cascade,a.neural)
    else:render(a.name)
