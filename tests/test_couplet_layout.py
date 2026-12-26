import unittest
import numpy as np
from handstroke.couplet_layout import layout
class CoupletLayoutTest(unittest.TestCase):
 def test_panel_order_partition(self):
  g=np.full((120,100),30,np.uint8);g[:,7:47]=220;g[:,53:93]=220
  for x in [21,67]:
   for y in [15,50,87]:g[y:y+15,x:x+10]=35
  g[20:24,10:13]=30
  q=layout(g);self.assertEqual(len(q['panels']),2);self.assertEqual(len(q['boxes']),6)
  self.assertGreater(q['boxes'][0][0],50);self.assertLess(q['boxes'][-1][0],50)
  self.assertTrue(np.array_equal(q['main']|q['other_or_uncertain'],q['foreground']))
  self.assertFalse(np.any(q['main']&q['other_or_uncertain']))
if __name__=='__main__':unittest.main()
