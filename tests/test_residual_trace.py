import unittest,numpy as np
from handstroke.residual_trace import trace_remaining,vanished_ink_components
from handstroke.jpstroke import graph,thin
class ResidualTest(unittest.TestCase):
 def test_fork_and_isolated(self):
  m=np.zeros((12,12),bool);m[2:9,5]=1;m[5,2:9]=1;m[10,10]=1
  p,r,c,l,d=graph(m);ids={tuple(q):i for i,q in enumerate(p)}
  a,b=ids[(5,2)],ids[(5,3)];used=np.zeros(len(p),int);used[[a,b]]=1
  result,e=trace_remaining(p,r,c,used,{tuple(sorted((a,b))):1},np.ones_like(m,float),(0,0),2)
  self.assertEqual(e['combined_vertex_coverage'],1);self.assertEqual(e['combined_edge_coverage'],1)
  all_edges={tuple(sorted((int(i),int(j)))) for i,j in zip(r,c)}
  expected=all_edges-{tuple(sorted((a,b)))}
  actual=[];verts=set()
  for path in result:
   self.assertIsNone(path['stroke_index']);self.assertFalse(path['order_known'])
   q=[ids[(x['x_px'],x['y_px'])] for x in path['points']];verts.update(q)
   actual.extend(tuple(sorted((i,j))) for i,j in zip(q[:-1],q[1:]))
  self.assertEqual(set(actual),expected);self.assertEqual(len(actual),len(expected));self.assertIn(ids[(10,10)],verts)
 def test_cycle(self):
  m=np.zeros((10,10),bool);m[2,2:7]=1;m[6,2:7]=1;m[2:7,2]=1;m[2:7,6]=1
  p,r,c,l,d=graph(m);paths,e=trace_remaining(p,r,c,np.zeros(len(p),int),{},np.ones_like(m,float),(0,0),2)
  self.assertEqual(len(paths),1);q=paths[0]['points'];self.assertEqual(q[0],q[-1]);self.assertEqual(e['total_edge_count'],len(q)-1)
 def test_vanished(self):
  m=np.zeros((8,8),bool);m[1:3,1:3]=1;m[5:7,5]=1;s=m.copy();s[1:3,1:3]=0
  q=vanished_ink_components(m,s,(0,0));self.assertEqual(len(q),1);self.assertEqual(len(q[0]['pixels']),4);self.assertIsNone(q[0]['stroke_index'])
