"""Court-coordinate assisted roster tracking with motion, jersey colour and bounded persistence."""
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def deduplicate(detections, threshold=.5):
    """Suppress near-identical player boxes, without merging ordinary overlaps."""
    kept=[]
    for d in sorted(detections,key=lambda d:d['confidence'],reverse=True):
        a=d['bbox']; duplicate=False
        for k in kept:
            b=k['bbox']; lo=np.maximum(a[:2],b[:2]); hi=np.minimum(a[2:],b[2:])
            intersection=np.maximum(hi-lo,0).prod()
            union=np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod()-intersection
            if intersection/max(union,1e-8)>threshold:
                duplicate=True; break
        if not duplicate:
            kept.append(d)
    return kept


def foot(det, pose=None, method="bbox", sole_fraction=.025, maximum_lift_fraction=None):
    x1, y1, x2, y2 = det[:4]
    fallback = np.array([(x1+x2)/2, y2], float)
    if method != "pose" or pose is None:
        return fallback, "bbox"
    ankles = []
    for idx in (15,16):
        p = pose[idx]
        if p[0] is not None and p[1] is not None and p[2] is not None and p[2] >= .45:
            ankles.append(np.array(p, float))
    if len(ankles) != 2 or min(p[2] for p in ankles) < .65:
        return fallback, "bbox"
    # The lower visible ankle is less likely to be the raised/swinging foot.
    ankle = max(ankles, key=lambda p:p[1])
    p = ankle[:2].copy(); p[0] = np.mean([a[0] for a in ankles]); p[1] += sole_fraction*(y2-y1)
    if maximum_lift_fraction is not None and y2-p[1]>maximum_lift_fraction*(y2-y1):
        return fallback,"bbox"
    if not (x1-.1*(x2-x1) <= p[0] <= x2+.1*(x2-x1) and y1+.5*(y2-y1) <= p[1] <= y2+.05*(y2-y1)):
        return fallback, "bbox"
    return p, "pose"


def appearance(frame, det):
    x1,y1,x2,y2 = det[:4]
    a,b = max(0,int(x1+.2*(x2-x1))), min(frame.shape[1],int(x2-.2*(x2-x1)))
    c,d = max(0,int(y1+.28*(y2-y1))), min(frame.shape[0],int(y1+.60*(y2-y1)))
    if b<=a or d<=c:
        return np.ones((16,4),np.float32)/64
    hsv=cv2.cvtColor(frame[c:d,a:b],cv2.COLOR_BGR2HSV)
    hist=cv2.calcHist([hsv],[0,1],None,[16,4],[0,180,0,256])
    return (hist/(hist.sum()+1e-8)).astype(np.float32)


@dataclass
class State:
    tid: int
    mean: np.ndarray
    covariance: np.ndarray
    histogram: np.ndarray
    raw: np.ndarray
    display: np.ndarray
    bbox: np.ndarray
    offset: np.ndarray
    missed: int=0
    seen: int=1
    history: list=field(default_factory=list)


class CourtTracker:
    def __init__(self, fps=30, width=15, depth=14, smooth=True):
        self.dt=1/fps; self.width=width; self.depth=depth; self.smooth=smooth
        self.states={}
        self.F=np.eye(4); self.F[0,2]=self.F[1,3]=self.dt
        self.C=np.array([[1.,0,0,0],[0,1.,0,0]])
        dt=self.dt
        self.Q=64*np.array([[dt**4/4,0,dt**3/2,0],[0,dt**4/4,0,dt**3/2],
                            [dt**3/2,0,dt**2,0],[0,dt**3/2,0,dt**2]])

    def seed(self, detections, indexes):
        for tid,idx in enumerate(indexes,1):
            d=detections[idx]; p=d.get("association_world",d["world"])
            self.states[tid]=State(tid,np.r_[p,0.,0.],np.diag([.08,.08,4.,4.]),
                                   d["appearance"].copy(),d["world"].copy(),d["world"].copy(),
                                   d["bbox"].copy(),d["world"]-p)

    def update(self, detections):
        detections=deduplicate(detections)
        states=list(self.states.values())
        for s in states:
            s.mean=self.F@s.mean
            s.covariance=self.F@s.covariance@self.F.T+self.Q
            s.missed+=1
        cost=np.full((len(states),len(detections)),1e5)
        for i,s in enumerate(states):
            for j,d in enumerate(detections):
                p=d.get("association_world",d["world"])
                if not (-.35<=p[0]<=self.width+.35 and -.35<=p[1]<=self.depth+.35):
                    continue
                distance=np.linalg.norm(p-s.mean[:2])
                gate=min(3.5,.65+8*self.dt*s.missed)
                colour=cv2.compareHist(s.histogram,d["appearance"],cv2.HISTCMP_BHATTACHARYYA)
                if distance<=gate and colour<.8:
                    a,b=s.bbox,d["bbox"]
                    lo=np.maximum(a[:2],b[:2]); hi=np.minimum(a[2:],b[2:])
                    intersection=np.maximum(hi-lo,0).prod()
                    union=np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod()-intersection
                    iou=intersection/max(union,1e-8)
                    cost[i,j]=distance + .7*colour
        assigned={}
        if cost.size:
            rr,cc=linear_sum_assignment(cost)
            for i,j in zip(rr,cc):
                if cost[i,j] >= 1e5:
                    continue
                s,d=states[i],detections[j]
                R=np.eye(2)*.17**2
                anchor=d.get("association_world",d["world"])
                innovation=anchor-self.C@s.mean
                V=self.C@s.covariance@self.C.T+R
                K=s.covariance@self.C.T@np.linalg.inv(V)
                s.mean=s.mean+K@innovation
                I=np.eye(4)-K@self.C
                s.covariance=I@s.covariance@I.T+K@R@K.T
                speed=np.linalg.norm(s.mean[2:])
                if speed>10:
                    s.mean[2:]*=10/speed
                alpha=min(.9,.55+.35*speed/4)
                if s.missed>3:
                    s.display=d["world"].copy()
                elif self.smooth:
                    offset=d["world"]-anchor
                    # Pose refines display but never controls identity association.
                    if np.linalg.norm(offset)<=.7:
                        s.offset=.25*offset+.75*s.offset
                    s.display=alpha*(s.mean[:2]+s.offset)+(1-alpha)*s.display
                else:
                    s.display=d["world"].copy()
                s.raw=d["world"].copy()
                s.histogram=.96*s.histogram+.04*d["appearance"]
                s.bbox=d["bbox"].copy()
                s.missed=0; s.seen+=1
                s.history.append(s.display.tolist()); s.history=s.history[-30:]
                assigned[s.tid]=j
        # Only observed tracks are drawn. No fabricated sixth player during occlusion.
        return [(s, detections[assigned[s.tid]]) for s in states if s.tid in assigned]
