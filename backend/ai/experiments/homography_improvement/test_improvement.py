import unittest
import numpy as np
from geometry import ANNOTATIONS, matrices, project, validation
from tracking import CourtTracker, foot, deduplicate

class ImprovementTests(unittest.TestCase):
    def test_duplicate_boxes(self):
        a={'bbox':np.array([10,10,30,60]),'confidence':.9}
        b={'bbox':np.array([11,10,31,60]),'confidence':.7}
        c={'bbox':np.array([25,10,45,60]),'confidence':.8}
        self.assertEqual(len(deduplicate([a,b,c])),2)

    def test_calibration_corners(self):
        for scene in ('indoor','outdoor'):
            _,h=matrices(scene)
            refs=ANNOTATIONS[scene]['training']
            np.testing.assert_allclose(project([r['image_px'] for r in refs],h),
                                       [r['court_m'] for r in refs],atol=1e-4)

    def test_round_trip(self):
        _,h=matrices('indoor')
        points=np.array([[300,220],[500,300]],float)
        np.testing.assert_allclose(project(project(points,h),np.linalg.inv(h)),points,atol=1e-3)

    def test_no_unconditional_calibration_promotion(self):
        old,new=matrices('outdoor')
        self.assertLess(validation('outdoor',old)['mean_px'],validation('outdoor',new)['mean_px'])

    def test_indoor_independent_features(self):
        old,new=matrices('indoor')
        self.assertLess(validation('indoor',new)['mean_px'],validation('indoor',old)['mean_px']/5)

    def test_pose_fallback(self):
        pose=[[None,None,0]]*17
        p,source=foot([10,10,30,60],pose,'pose')
        np.testing.assert_allclose(p,[20,60]); self.assertEqual(source,'bbox')

    def test_pose_valid_two_ankles(self):
        pose=[[None,None,0] for _ in range(17)]
        pose[15]=[17,55,.9]; pose[16]=[23,57,.9]
        p,source=foot([10,10,30,60],pose,'pose')
        np.testing.assert_allclose(p,[20,58.25]); self.assertEqual(source,'pose')

    def test_missing_detections_never_fabricate_players(self):
        tracker=CourtTracker()
        d={'bbox':np.array([10,10,30,60]),'confidence':.9,'world':np.array([7.,5.]),
           'appearance':np.ones((16,4),np.float32)/64}
        tracker.seed([d],[0])
        self.assertEqual(tracker.update([]),[])
        self.assertEqual(len(tracker.states),1)

    def test_observed_identity(self):
        tracker=CourtTracker()
        d={'bbox':np.array([10,10,30,60]),'confidence':.9,'world':np.array([7.,5.]),
           'appearance':np.ones((16,4),np.float32)/64}
        tracker.seed([d],[0])
        result=tracker.update([d])
        self.assertEqual(result[0][0].tid,1)
        np.testing.assert_allclose(result[0][0].display,[7,5])

if __name__=='__main__':
    unittest.main()
