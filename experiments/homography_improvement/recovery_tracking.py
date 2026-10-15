"""Observed-only team-aware tracking with bounded prediction and lost-ID recovery."""
from dataclasses import dataclass,field
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from tracking import appearance,deduplicate

def team(image,box):
    x1,y1,x2,y2=box[:4];w=x2-x1;h=y2-y1
    a,b=max(0,int(x1+w*.22)),min(image.shape[1],int(x2-w*.22))
    c,d=max(0,int(y1+h*.20)),min(image.shape[0],int(y1+h*.52))
    if b<=a or d<=c:return 'unknown'
    hsv=cv2.cvtColor(image[c:d,a:b],cv2.COLOR_BGR2HSV)
    hue,sat,val=cv2.split(hsv)
    pink=((hue>=140)&(hue<=179)&(sat>=95)&(val>=100)).mean()
    green=((hue>=35)&(hue<=95)&(sat>=60)&(val>=90)).mean()
    dark=(val<95).mean()
    if green>.12:return 'official'
    if pink>.13:return 'pink'
    if dark>.28:return 'black'
    return 'unknown'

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

class RecoveryTracker:
    def __init__(self,fps=15,smooth=True,max_per_team=3,descriptor_weight=0.,flow_weight=0.,cascade=False,descriptor_gate=None,long_gap_motion_weight=1.):
        self.fps=fps;self.dt=1/fps;self.smooth=smooth;self.states=[];self.next_id=1
        self.max_per_team=max_per_team;self.descriptor_weight=descriptor_weight;self.flow_weight=flow_weight
        self.cascade=cascade
        self.descriptor_gate=descriptor_gate;self.long_gap_motion_weight=long_gap_motion_weight
    def pause(self):
        # Across a camera cut there is no justified velocity continuation.
        for s in self.states:s.velocity[:]=0;s.missed+=1
    def update(self,items):
        items=deduplicate(items,.6)
        candidates=[d for d in items if d['team'] in ('pink','black','unknown') and
                    -.6<=d['association_world'][0]<=15.6 and -.6<=d['association_world'][1]<=11.6]
        for s in self.states:s.missed+=1
        cost=np.full((len(self.states),len(candidates)),1e5)
        for i,s in enumerate(self.states):
            # Never extrapolate forever: cap prediction horizon to .4 s.
            prediction=s.position+s.velocity*min(s.missed*self.dt,.4)
            for j,d in enumerate(candidates):
                if d['team'] not in (s.team,'unknown'):continue
                distance=np.linalg.norm(d['association_world']-prediction)
                colour=cv2.compareHist(s.histogram,d['appearance'],cv2.HISTCMP_BHATTACHARYYA)
                gate=min(8.,.8+4*s.missed*self.dt)
                if distance<=gate and colour<.85:
                    a,b=s.bbox,d['bbox']
                    intersection=np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0).prod()
                    union=np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod()-intersection
                    iou=intersection/max(union,1e-8)
                    cost[i,j]=distance/gate+.7*colour+.9*(1-iou)/min(s.missed,5)
                    if self.descriptor_weight and s.descriptor_gallery and 'descriptor' in d:
                        from tracking_v2 import appearance_distance
                        descriptor_cost=min(appearance_distance(g,d['descriptor']) for g in s.descriptor_gallery)
                        if self.descriptor_gate is not None and descriptor_cost>self.descriptor_gate:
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
                point=d['association_world']
                measured_velocity=(point-s.position)/max(self.dt,gap*self.dt)
                speed=np.linalg.norm(measured_velocity)
                if speed>9:measured_velocity*=9/speed
                s.velocity=.45*measured_velocity+.55*s.velocity if gap<=4 else np.zeros(2)
                s.position=point.copy()
                if gap>4 or not self.smooth:
                    s.display=d['world'].copy()
                    s.filter_mean=np.r_[d['world'],0.,0.]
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
                    s.filter_mean=mean+K@(d['world']-C@mean)
                    I=np.eye(4)-K@C
                    s.filter_covariance=I@cov@I.T+K@R@K.T
                    s.display=s.filter_mean[:2].copy()
                # Keep appearance stable through overlaps and uncertain detections.
                if d['confidence']>.8 and gap<=2 and not d.get('overlap',False):
                    s.histogram=.99*s.histogram+.01*d['appearance']
                s.bbox=d['bbox'].copy();s.missed=0;s.observed+=1
                s.detection_index=d.get('index',-1)
                if 'descriptor' in d and d['confidence']>.8 and not d.get('overlap',False) and s.observed%15==0:
                    s.descriptor_gallery.append(d['descriptor'].copy())
                    if len(s.descriptor_gallery)>8:
                        s.descriptor_gallery=s.descriptor_gallery[:4]+s.descriptor_gallery[-4:]
                result.append((s,d))
        for j,d in enumerate(candidates):
            if j in used or d['confidence']<.65 or d['team']=='unknown':continue
            limit=self.max_per_team.get(d['team']) if isinstance(self.max_per_team,dict) else self.max_per_team
            if limit is not None and sum(s.team==d['team'] for s in self.states)>=limit:continue
            if any(np.linalg.norm(d['association_world']-s.position)<.7 and s.missed<3 for s in self.states):continue
            s=Athlete(self.next_id,d['team'],d['association_world'].copy(),np.zeros(2),d['world'].copy(),d['appearance'].copy(),d['bbox'].copy(),np.r_[d['world'],0.,0.],np.diag([.04,.04,2.,2.]))
            self.next_id+=1;self.states.append(s);result.append((s,d))
            s.detection_index=d.get('index',-1)
            if 'descriptor' in d:s.descriptor_gallery=[d['descriptor'].copy()]
        return result
