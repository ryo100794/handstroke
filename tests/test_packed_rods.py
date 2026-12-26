import unittest
import numpy as np
from handstroke.packed_rods import packed_initial,project,constraints
from handstroke.discrete_hairs import capsule_contacts

class PackedRodsTest(unittest.TestCase):
    def test_packed_geometry(self):
        frame={'root_px':[0,0],'shaft_base_height_px':2.,'shaft_height_px':.4,'hairs':[{'anchor_xy':[0.,0.]},{'anchor_xy':[.4,0.]}]}
        hairs=[{'tip_gap_px':.2},{'tip_gap_px':0.}]
        P,taper=packed_initial(frame,hairs,6,.04)
        self.assertIsNone(capsule_contacts(P,.04*1.15))
        self.assertGreater(P[0,-1,2],P[1,-1,2])
        np.testing.assert_allclose(P[:,0,:2],[[0,0],[.4,0]])
    def test_coupled_global_constraint(self):
        P=np.array([[[0.,0.,1.],[-.1,0.,.6],[.1,0.,.05]],[[.4,0.,1.],[.3,0.,.6],[.1,0.,.05]]])
        R=np.linalg.norm(np.diff(P,axis=1),axis=2)
        roots=P[:,0].copy()
        P,s=project(P,R,.06,20,80)
        self.assertLess(s['max_capsule_penetration'],.001)
        self.assertLess(s['max_segment_relative_error'],.001)
        self.assertLess(s['plane_violation'],.001)
        np.testing.assert_array_equal(P[:,0],roots)
    def test_no_air_force(self):
        P=np.array([[[0.,0.,2.],[0.,0.,1.],[0.,0.,.5]]])
        R=np.linalg.norm(np.diff(P,axis=1),axis=2)
        P,s=project(P,R,.02)
        self.assertEqual(s['reaction_projection'],0.)
        self.assertEqual(s['max_segment_relative_error'],0.)
if __name__=='__main__':unittest.main()
