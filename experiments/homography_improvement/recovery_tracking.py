"""Observed-only team-aware tracking with bounded prediction and lost-ID recovery."""
from dataclasses import dataclass,field
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from tracking import appearance,deduplicate
import game_config

def team(image,box):
    return game_config.classify(image,box)

@dataclass
class Athlete:
    tid:int
    team:str
    position:np.ndarray
    velocity:np.ndarray
    display:np.ndarray
    histogram:np.ndarray
    bbox:np.ndarray
    filter_mean:np.ndarray
    filter_covariance:np.ndarray
    missed:int=0
    observed:int=1
    descriptor_gallery:list=field(default_factory=list)
    detection_index:int=-1
    raw_world:object=None  # last measured foot position (world), for flow-only observations

class RecoveryTracker:
    def __init__(self,fps=15,smooth=True,max_per_team=3,descriptor_weight=0.,flow_weight=0.,cascade=False,descriptor_gate=None,long_gap_motion_weight=1.,active_quota_frames=None,team_mismatch_cost=None,team_vote_decay=None,swap_check=None,lost_descriptor_gate=None,lost_after=5):
        self.fps=fps;self.dt=1/fps;self.smooth=smooth;self.states=[];self.next_id=1
        self.max_per_team=max_per_team;self.descriptor_weight=descriptor_weight;self.flow_weight=flow_weight
        self.cascade=cascade
        self.descriptor_gate=descriptor_gate;self.long_gap_motion_weight=long_gap_motion_weight
        # None: quota de vida inteira (original). N: só contam tracks vistos nos últimos N frames.
        self.active_quota_frames=active_quota_frames
        # None: time diferente bloqueia a associação (original). Número: vira custo extra, e o
        # time do track passa a ser o mais votado (votos com decaimento team_vote_decay).
        self.team_mismatch_cost=team_mismatch_cost;self.team_vote_decay=team_vote_decay
        # None: desligado. Dict (overlap_iou, window, margin): depois que dois tracks do mesmo
        # time se sobrepõem e se separam, destroca os IDs se a aparência pedir.
        self.swap_check=swap_check;self.frame=0;self.overlaps={};self.swaps=0
        # None: desligado. Número: gate do descritor mais apertado só no reencontro (vaga sem ver a
        # atleta há mais de lost_after frames). reid_auto TRK3: .40 levou 115/103 -> 117/105, trocas 18/13 -> 10/12.
        self.lost_descriptor_gate=lost_descriptor_gate;self.lost_after=lost_after
    def check_swaps(self,result):
        from tracking_v2 import appearance_distance,box_iou
        cfg=self.swap_check;window=cfg.get('window',30);margin=cfg.get('margin',.05)
        pairs=[(a,b) for a in result for b in result if a[0].tid<b[0].tid and a[0].team==b[0].team]
        for (sa,da),(sb,db) in pairs:
            key=(sa.tid,sb.tid)
            if box_iou(da['bbox'],db['bbox'])>cfg.get('overlap_iou',.1):self.overlaps[key]=self.frame;continue
            last=self.overlaps.get(key)
            if last is None or self.frame-last>window or da.get('overlap') or db.get('overlap'):continue
            if not(sa.descriptor_gallery and sb.descriptor_gallery and 'descriptor' in da and 'descriptor' in db):continue
            dist=lambda s,d:min(appearance_distance(g,d['descriptor']) for g in s.descriptor_gallery)
            same=dist(sa,da)+dist(sb,db);swap=dist(sa,db)+dist(sb,da)
            del self.overlaps[key]
            if swap+margin<same:
                # A pessoa física fica com posição e caixa; a identidade (ID, aparência, time) troca.
                sa.tid,sb.tid=sb.tid,sa.tid
                sa.descriptor_gallery,sb.descriptor_gallery=sb.descriptor_gallery,sa.descriptor_gallery
                sa.histogram,sb.histogram=sb.histogram,sa.histogram
                self.swaps+=1
        self.overlaps={k:v for k,v in self.overlaps.items() if self.frame-v<=window}
    def cut(self,gap=30):
        # Emenda do vídeo limpo: as pessoas reaparecem em outro lugar. Sem velocidade e com
        # o gate de posição aberto, a religação fica por conta da aparência.
        for s in self.states:s.velocity[:]=0;s.missed=max(s.missed,gap)
    def skip(self,n):
        # Live mode: n source frames went by without analysis. Advance time without touching
        # velocities (unlike pause, which is for camera cuts).
        for s in self.states:s.missed+=n
        self.frame+=n
    def observe_flow(self,s,point,world,bbox):
        # Live mode: position carried by optical flow between two analysed frames. Same motion
        # and display update as a matched detection; appearance, gallery, team votes and the
        # observation count stay untouched (there is no detection to learn from).
        self._observe(s,point,world,s.missed)
        s.bbox=np.asarray(bbox,np.float32).copy();s.missed=0
    def _observe(self,s,point,world,gap):
        measured_velocity=(point-s.position)/max(self.dt,gap*self.dt)
        speed=np.linalg.norm(measured_velocity)
        if speed>9:measured_velocity*=9/speed
        s.velocity=.45*measured_velocity+.55*s.velocity if gap<=4 else np.zeros(2)
        s.position=point.copy();s.raw_world=world.copy()
        if gap>4 or not self.smooth:
            s.display=world.copy()
            s.filter_mean=np.r_[world,0.,0.]
            s.filter_covariance=np.diag([.04,.04,2.,2.])
        else:
            dt=gap*self.dt
            F=np.eye(4);F[0,2]=F[1,3]=dt
            C=np.array([[1.,0,0,0],[0,1.,0,0]])
            Q=64*np.array([[dt**4/4,0,dt**3/2,0],[0,dt**4/4,0,dt**3/2],
                          [dt**3/2,0,dt**2,0],[0,dt**3/2,0,dt**2]])
            mean=F@s.filter_mean;cov=F@s.filter_covariance@F.T+Q
            R=np.eye(2)*.15**2
            K=cov@C.T@np.linalg.inv(C@cov@C.T+R)
            s.filter_mean=mean+K@(world-C@mean)
            I=np.eye(4)-K@C
            s.filter_covariance=I@cov@I.T+K@R@K.T
            s.display=s.filter_mean[:2].copy()
    def pause(self):
        # Across a camera cut there is no justified velocity continuation.
        for s in self.states:s.velocity[:]=0;s.missed+=1
    def update(self,items):
        items=deduplicate(items,.6)
        names=game_config.team_names()+['unknown']
        candidates=[d for d in items if d['team'] in names and game_config.in_court(d['association_world'])]
        for s in self.states:s.missed+=1
        cost=np.full((len(self.states),len(candidates)),1e5)
        for i,s in enumerate(self.states):
            # Never extrapolate forever: cap prediction horizon to .4 s.
            prediction=s.position+s.velocity*min(s.missed*self.dt,.4)
            for j,d in enumerate(candidates):
                mismatch=d['team'] not in (s.team,'unknown')
                if mismatch and self.team_mismatch_cost is None:continue
                distance=np.linalg.norm(d['association_world']-prediction)
                colour=cv2.compareHist(s.histogram,d['appearance'],cv2.HISTCMP_BHATTACHARYYA)
                gate=min(8.,.8+4*s.missed*self.dt)
                if distance<=gate and colour<.85:
                    a,b=s.bbox,d['bbox']
                    intersection=np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0).prod()
                    union=np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod()-intersection
                    iou=intersection/max(union,1e-8)
                    cost[i,j]=distance/gate+.7*colour+.9*(1-iou)/min(s.missed,5)
                    if mismatch:cost[i,j]+=self.team_mismatch_cost
                    if self.descriptor_weight and s.descriptor_gallery and 'descriptor' in d:
                        from tracking_v2 import appearance_distance
                        descriptor_cost=min(appearance_distance(g,d['descriptor']) for g in s.descriptor_gallery)
                        gate_d=self.descriptor_gate
                        if self.lost_descriptor_gate is not None and s.missed>self.lost_after:gate_d=self.lost_descriptor_gate
                        if gate_d is not None and descriptor_cost>gate_d:
                            cost[i,j]=1e5;continue
                        cost[i,j]+=self.descriptor_weight*descriptor_cost
                    if s.missed>15:cost[i,j]-=(1-self.long_gap_motion_weight)*distance/gate
                    if self.flow_weight and s.missed==1 and d.get('previous_flow') is not None and s.detection_index>=0:
                        flow=d['previous_flow']
                        if s.detection_index<len(flow) and flow[s.detection_index] is not None:
                            from tracking_v2 import box_iou
                            cost[i,j]+=self.flow_weight*(1-box_iou(np.array(flow[s.detection_index]['bbox']),d['bbox']))
        used=set();result=[]
        if cost.size:
            if self.cascade:
                matches=[];remaining=set(range(len(candidates)))
                for recent in [True,False]:
                    indices=[i for i,s in enumerate(self.states) if (s.missed<=5)==recent]
                    cols=sorted(remaining)
                    if not indices or not cols:continue
                    a,b=linear_sum_assignment(cost[np.ix_(indices,cols)])
                    for ri,cj in zip(a,b):
                        i,j=indices[ri],cols[cj]
                        if cost[i,j]<1e5:matches.append((i,j));remaining.remove(j)
                rr,cc=zip(*matches) if matches else ([],[])
            else:rr,cc=linear_sum_assignment(cost)
            for i,j in zip(rr,cc):
                if cost[i,j]>=1e5:continue
                s,d=self.states[i],candidates[j];used.add(j)
                gap=s.missed
                self._observe(s,d['association_world'],d['world'],gap)
                # Keep appearance stable through overlaps and uncertain detections.
                if d['confidence']>.8 and gap<=2 and not d.get('overlap',False):
                    s.histogram=.99*s.histogram+.01*d['appearance']
                if self.team_vote_decay is not None and d['team'] in game_config.team_names():
                    votes=getattr(s,'votes',None) or {s.team:1.}
                    votes={k:v*self.team_vote_decay for k,v in votes.items()}
                    votes[d['team']]=votes.get(d['team'],0.)+1.
                    s.votes=votes;s.team=max(votes,key=votes.get)
                s.bbox=d['bbox'].copy();s.missed=0;s.observed+=1
                s.detection_index=d.get('index',-1)
                if 'descriptor' in d and d['confidence']>.8 and not d.get('overlap',False) and s.observed%15==0:
                    s.descriptor_gallery.append(d['descriptor'].copy())
                    if len(s.descriptor_gallery)>8:
                        s.descriptor_gallery=s.descriptor_gallery[:4]+s.descriptor_gallery[-4:]
                result.append((s,d))
        self.frame+=1
        if self.swap_check:self.check_swaps(result)
        for j,d in enumerate(candidates):
            if j in used or d['confidence']<.65 or d['team']=='unknown':continue
            limit=self.max_per_team.get(d['team']) if isinstance(self.max_per_team,dict) else self.max_per_team
            window=self.active_quota_frames
            if limit is not None and sum(s.team==d['team'] and (window is None or s.missed<=window) for s in self.states)>=limit:continue
            if any(np.linalg.norm(d['association_world']-s.position)<.7 and s.missed<3 for s in self.states):continue
            s=Athlete(self.next_id,d['team'],d['association_world'].copy(),np.zeros(2),d['world'].copy(),d['appearance'].copy(),d['bbox'].copy(),np.r_[d['world'],0.,0.],np.diag([.04,.04,2.,2.]))
            s.raw_world=d['world'].copy()
            self.next_id+=1;self.states.append(s);result.append((s,d))
            s.detection_index=d.get('index',-1)
            if 'descriptor' in d:s.descriptor_gallery=[d['descriptor'].copy()]
        return result
