import unittest
import cv2
import numpy as np
from tracking_v2 import optical_boxes,appearance_distance
from recovery_tracking import RecoveryTracker
from assess_tracking_v2 import assess

class TrackingTests(unittest.TestCase):
    def person(self,x):
        return {'bbox':np.array([x*30,20,x*30+20,100]),'confidence':.95,'team':'pink',
                'world':np.array([x,5.]),'association_world':np.array([x,5.]),
                'appearance':np.ones((16,4),np.float32)/64,'index':int(x)}
    def test_optional_quota_allows_new_physical_identity(self):
        tracker=RecoveryTracker(max_per_team=None)
        self.assertEqual(len(tracker.update([self.person(x) for x in [2,4,6,8]])),4)
    def test_defaults_preserve_old_quota(self):
        tracker=RecoveryTracker()
        self.assertEqual(len(tracker.update([self.person(x) for x in [2,4,6,8]])),3)
    def test_embedding_distance(self):
        a=np.zeros(512);a[0]=1;b=np.zeros(512);b[1]=1
        self.assertAlmostEqual(appearance_distance(a,a),0,places=6)
        self.assertAlmostEqual(appearance_distance(a,b),1,places=6)
    def test_flow_translation(self):
        rng=np.random.default_rng(42);im=rng.integers(0,256,(160,180),np.uint8)
        next_im=cv2.warpAffine(im,np.array([[1.,0,4],[0,1,3]]),(180,160))
        box=np.array([30.,20,100,140]);flow=optical_boxes(im,next_im,[box])[0]
        self.assertIsNotNone(flow)
        np.testing.assert_allclose(np.array(flow['bbox'])-box,[4,3,4,3],atol=.6)
    def test_unknown_ids_not_counted_as_correct(self):
        refs={'note':'synthetic','references':[{'frame':0,'detection_index':0,'person':'a'}]}
        rows=[{'valid':True,'players':[{'id':None,'detection_index':0,'projectable':False}]}]
        result=assess(rows,refs)
        self.assertEqual(result['uncertain_references'],1)
        self.assertEqual(result['consistent_identity_matches_optimal_mapping'],0)
    def test_one_id_cannot_correctly_represent_two_people(self):
        refs={'note':'synthetic','references':[{'frame':0,'detection_index':0,'person':'a'},
                                             {'frame':1,'detection_index':0,'person':'b'}]}
        rows=[{'valid':True,'players':[{'id':1,'detection_index':0,'projectable':False}]} for _ in range(2)]
        self.assertEqual(assess(rows,refs)['consistent_identity_matches_optimal_mapping'],1)

if __name__=='__main__':unittest.main()
