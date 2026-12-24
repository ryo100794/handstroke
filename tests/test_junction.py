import unittest
from handstroke.junction_hypotheses import *
from PIL import Image,ImageDraw
def draw_shape(kind):
 im=Image.new('L',(75,75));d=ImageDraw.Draw(im)
 lines={'plus':[(7,37,67,37),(37,7,37,67)],'x':[(7,7,67,67),(7,67,67,7)],'t':[(7,10,67,10),(37,10,37,67)],'double':[(8,22,67,22),(8,51,67,51),(37,7,37,67)],'bent':[(10,10,61,10),(61,10,61,61)]}
 if kind=='ring':d.rectangle((10,10,61,61),outline=255,width=5)
 elif kind=='dot':d.ellipse((32,32,38,38),fill=255)
 else:
    for l in lines[kind]:d.line(l,fill=255,width=5)
 return np.asarray(im)>0
class TestJunction(unittest.TestCase):
 def test_plus_count(self):
    g=JunctionGraph(draw_shape('plus'));hs,local=g.candidates()
    self.assertEqual(len(local),1);self.assertEqual(len(local[0]['options']),10);self.assertEqual(len(hs),10)
    self.assertEqual(sorted(len(h['paths']) for h in hs),[2,2,2,3,3,3,3,3,3,4])
 def test_split_all(self):
    g=JunctionGraph(draw_shape('plus'));h,local=g.candidates()
    self.assertEqual(len(h[1]['paths']),4)
    self.assertTrue(all(o['kind']=='all_split' for o in [local[0]['options'][h[1]['choices'][0]]]))
 def test_straight_wins_geometry(self):
    for k in ('plus','x'):
        g=JunctionGraph(draw_shape(k));hs,l=g.candidates();pairs=l[0]['options'][hs[0]['choices'][0]]['pairs']
        self.assertEqual(len(pairs),2);self.assertLess(max(p['turn_deg'] for p in pairs),20.)
 def test_right_turn_alternative(self):
    g=JunctionGraph(draw_shape('plus'));hs,l=g.candidates()
    alt=[h for h in hs if len(h['paths'])==2 and h['geometry_cost']>.2]
    self.assertEqual(len(alt),2)
    for h in alt:
        v=vectors(h['paths']);self.assertGreaterEqual(len(v),4);self.assertEqual(len(set(v[:,5])),2)
 def test_three_way(self):
    g=JunctionGraph(draw_shape('t'));hs,l=g.candidates()
    self.assertEqual(len(l[0]['options']),4);self.assertEqual(len(hs),4)
 def test_no_artificial_edges(self):
    for k in ('plus','x','t','double','ring','dot','bent'):
        g=JunctionGraph(draw_shape(k));hs,l=g.candidates()
        for h in hs:
            self.assertEqual(h['coverage']['branch_edges'],h['coverage']['all_branch_edges'])
            self.assertEqual(sum(len(ids) for ids in h['arc_ids']),len(g.arcs))
            for a in h['paths']:
                for p in a:self.assertTrue(g.mask[int(p[1]),int(p[0])])
 def test_multiple_junctions(self):
    g=JunctionGraph(draw_shape('double'));hs,l=g.candidates(budget=8)
    self.assertGreaterEqual(len(l),2);self.assertLessEqual(len(hs),8)
    self.assertEqual(len(set(tuple(h['choices']) for h in hs)),len(hs))
    self.assertTrue(any(all(l[j]['options'][i]['kind']=='all_split' for j,i in enumerate(h['choices'])) for h in hs))
 def test_no_junction(self):
    for k in ('ring','dot','bent'):
        g=JunctionGraph(draw_shape(k));hs,l=g.candidates();self.assertEqual(len(l),0);self.assertEqual(len(hs),1)
 def test_exclusive_ports(self):
    g=JunctionGraph(draw_shape('plus'));hs,l=g.candidates()
    for o in l[0]['options']:
        ports=o['split_ports']+[p for u in o['pairs'] for p in u['ports']]
        self.assertEqual(sorted(ports),l[0]['ports']);self.assertEqual(len(set(ports)),len(ports))
 def test_group_score(self):
    # Identical geometric vectors, different source path grouping.
    a=np.array([[0,0,1,0,1,0],[0,1,1,0,1,1]],np.float32);b=a.copy();b[:,5]=0.
    pa=labeled_points(a);pb=labeled_points(b);d=cdist(pa[0],pb[0])
    self.assertGreater(group_cost(pa,pb,d),0);self.assertAlmostEqual(group_cost(pa,pa,cdist(pa[0],pa[0])),0)
if __name__=='__main__':unittest.main()
