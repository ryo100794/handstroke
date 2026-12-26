import unittest
import numpy as np
from handstroke.motion_control import normal_axis
class NormalControl(unittest.TestCase):
 def test_z_and_force_are_exclusive(self):
  for m,z,f in [('z',1.,2.),('load',1.,2.),('z',None,None),('load',None,None)]:
   with self.assertRaises(ValueError):normal_axis(m,z=z,load=f,gaps=[0,0.1],H0=2.)
 def test_fixed_z_diff_stiffness(self):
  a=normal_axis('z',z=1.,gaps=[0,.1],H0=2.,stiffness=2.)
  b=normal_axis('z',z=1.,gaps=[0,.1],H0=2.,stiffness=4.)
  self.assertAlmostEqual(b['load_actual'],2*a['load_actual'])
  self.assertIsNone(a['normal_load_command'])
 def test_force_solves_z(self):
  a=normal_axis('load',load=3.,gaps=[0,.1],H0=2.,stiffness=2.)
  b=normal_axis('load',load=3.,gaps=[0,.1],H0=2.,stiffness=4.)
  self.assertAlmostEqual(a['load_actual'],3.);self.assertAlmostEqual(b['load_actual'],3.)
  self.assertGreater(b['z_actual_px'],a['z_actual_px']);self.assertIsNone(a['z_command_px'])
 def test_clamp_and_residual(self):
  a=normal_axis('load',load=100.,gaps=[0,.1],H0=2.,stiffness=2.,z_bounds=(.8,3.))
  self.assertTrue(a['saturated']);self.assertEqual(a['z_actual_px'],.8);self.assertLess(a['load_residual'],0.)
 def test_air_has_no_force(self):
  a=normal_axis('z',z=3.,gaps=[0,.1],H0=2.)
  self.assertEqual(a['load_actual'],0.)
