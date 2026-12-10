"""Register the calibrated floor; suppress unregistered camera views (not replay detection)."""
import cv2
import numpy as np

class CameraGuard:
    def __init__(self,reference):
        self.shape=reference.shape[:2]
        self.orb=cv2.ORB_create(nfeatures=2500,fastThreshold=10)
        self.matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
        self.kp,self.desc=self.orb.detectAndCompute(reference,self.mask(reference))
        self.good_streak=0
    def mask(self,im,boxes=()):
        h,w=im.shape[:2]
        mask=np.zeros((h,w),np.uint8);mask[int(h*.40):,:]=255
        # Scoreboard is fixed to screen, not to court: never register on it.
        mask[int(h*.85):int(h*.93),int(w*.25):int(w*.75)]=0
        for box in boxes:
            x1,y1,x2,y2=box[:4]
            cv2.rectangle(mask,(max(0,int(x1)-4),max(0,int(y1)-4)),
                          (min(w-1,int(x2)+4),min(h-1,int(y2)+4)),0,-1)
        return mask
    def estimate(self,im,boxes=()):
        kp,desc=self.orb.detectAndCompute(im,self.mask(im,boxes))
        info={'valid':False,'reason':'not_enough_floor_matches','inliers':0}
        if desc is None or self.desc is None:return self.failed(info)
        pairs=self.matcher.knnMatch(desc,self.desc,k=2)
        good=[a for pair in pairs if len(pair)==2 for a,b in [pair] if a.distance<.72*b.distance]
        if len(good)<14:return self.failed(info)
        src=np.float32([kp[m.queryIdx].pt for m in good])
        dst=np.float32([self.kp[m.trainIdx].pt for m in good])
        h,ok=cv2.findHomography(src,dst,cv2.RANSAC,3,maxIters=2000)
        if h is None:return self.failed(info)
        n=int(ok.sum());info['inliers']=n
        if n<14:info['reason']='camera_view_not_compatible';return self.failed(info)
        selected=ok.ravel().astype(bool)
        q=cv2.perspectiveTransform(src[selected,None,:],h)[:,0,:]
        error=float(np.median(np.linalg.norm(q-dst[selected],axis=1)))
        info['median_registration_error_px']=error
        height,width=self.shape
        corners=np.float32([[width*.35,height*.55],[width*.8,height*.5],[width*.75,height*.8],[width*.3,height*.8]])
        mapped=cv2.perspectiveTransform(corners[:,None,:],h)[:,0,:]
        displacement=float(np.max(np.linalg.norm(mapped-corners,axis=1)))
        info['max_floor_shift_px']=displacement
        spread=np.ptp(src[selected],axis=0)
        if n<14 or error>2 or displacement>180 or spread[0]<width*.15 or spread[1]<height*.08:
            info['reason']='camera_view_not_compatible';return self.failed(info)
        self.good_streak+=1
        info.update(valid=self.good_streak>=3,reason='registered' if self.good_streak>=3 else 'confirming_return')
        return h,info
    def failed(self,info):
        self.good_streak=0
        return None,info
