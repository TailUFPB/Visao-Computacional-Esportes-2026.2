import unittest
import cv2
import numpy as np
from camera_guard import CameraGuard
from paint_calibration import yellow_lane
from recovery_tracking import RecoveryTracker,team
from evaluate_lines import evaluate
from line_refinement import refine
from geometry import court_curves,project

class BroadcastTests(unittest.TestCase):
    def test_automatic_line_refinement_synthetic(self):
        im=np.full((540,600,3),(150,70,20),np.uint8)
        world_to_image=np.array([[32.,0,50],[0,32.,45],[0,0,1]])
        for curve in court_curves(11):
            p=project(curve,world_to_image).astype(np.int32)
            cv2.polylines(im,[p],False,(255,255,255),3)
        shifted=world_to_image.copy();shifted[:2,2]+=3
        _,info=refine(im,np.linalg.inv(shifted),11)
        self.assertTrue(info['accepted'])
        self.assertLess(info['after_line_distance_px'],info['before_line_distance_px'])

    def test_yellow_lane_synthetic(self):
        im=np.full((720,1280,3),(200,80,20),np.uint8)
        quad=np.array([[950,300],[1200,430],[650,530],[520,350]],np.int32)
        cv2.fillConvexPoly(im,quad,(20,230,240))
        h,points,_=yellow_lane(im)
        self.assertEqual(points.shape,(4,2));self.assertTrue(np.isfinite(h).all())
    def test_no_lane_fails_closed(self):
        with self.assertRaises(ValueError):yellow_lane(np.zeros((720,1280,3),np.uint8))
    def test_green_official_excluded(self):
        hsv=np.full((150,60,3),(65,180,220),np.uint8)
        im=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
        self.assertEqual(team(im,[0,0,60,150]),'official')
    def data(self,point=(7.,5.)):
        return {'bbox':np.array([10.,10,40,100]),'confidence':.95,'team':'pink',
                'world':np.array(point),'association_world':np.array(point),
                'appearance':np.ones((16,4),np.float32)/64}
    def test_lost_id_recovers(self):
        t=RecoveryTracker();s=t.update([self.data()])[0][0];tid=s.tid
        for _ in range(30):self.assertEqual(t.update([]),[])
        recovered=t.update([self.data((8.,5.))])
        self.assertEqual(recovered[0][0].tid,tid)
    def test_never_extrapolate_missing_player_as_observed(self):
        t=RecoveryTracker();t.update([self.data()])
        self.assertEqual(t.update([]),[])
    def test_pause_preserves_identity_and_stops_velocity(self):
        t=RecoveryTracker();s=t.update([self.data()])[0][0];s.velocity[:]=3
        t.pause();np.testing.assert_allclose(s.velocity,0);self.assertEqual(s.tid,1)
    def test_blank_camera_invalid(self):
        g=CameraGuard(np.zeros((360,640,3),np.uint8));h,info=g.estimate(np.zeros((360,640,3),np.uint8))
        self.assertIsNone(h);self.assertFalse(info['valid'])
    def test_reference_bounds_rejected(self):
        ref={'source_size_px':[640,360],'validation_lines':[{'image_px':[[900,300]],'axis':0,'value':0}]}
        with self.assertRaises(ValueError):evaluate(ref,{'camera_to_world':np.eye(3).tolist()})
    def test_coordinate_mismatch_rejected(self):
        ref={'source_size_px':[640,360],'validation_lines':[{'image_px':[[10,30]],'axis':0,'value':0}]}
        with self.assertRaises(ValueError):evaluate(ref,{'camera_to_world':np.eye(3).tolist(),'source_size_px':[1280,720]})

if __name__=='__main__':unittest.main()
