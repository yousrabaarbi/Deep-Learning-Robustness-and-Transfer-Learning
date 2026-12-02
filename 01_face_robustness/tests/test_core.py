import unittest
import numpy as np
from src.metrics import verify,identify,paired_bootstrap,threshold
from src.degrade import apply,CONDITIONS
class TestCore(unittest.TestCase):
    def test_conditions(self):
        self.assertEqual(len(CONDITIONS),26)
        im=np.random.default_rng(1).integers(0,256,(250,250,3),dtype=np.uint8)
        for k,v in CONDITIONS:
            a=apply(im,k,v,[40,40,210,210],3);b=apply(im,k,v,[40,40,210,210],3)
            self.assertEqual(a.shape,im.shape);self.assertTrue(np.array_equal(a,b))
        self.assertLess(apply(im,'darkening',4).mean(),apply(im,'darkening',1.5).mean())
        self.assertGreater(np.mean(apply(im,'occlusion',.4,[40,40,210,210],3)==0),np.mean(apply(im,'occlusion',.1,[40,40,210,210],3)==0))
    def test_metrics(self):
        y=np.tile([0,1,0,1],10);s=np.tile([.1,.8,.2,.9],10);fold=np.repeat(np.arange(10),4)
        r,d=verify(y,s,fold,np.ones(40,bool));self.assertEqual(r['auc'],1);self.assertEqual(r['fixed_clean_accuracy'],1)
        self.assertEqual(len(d),40);self.assertEqual(r['fixed_clean_far001_far'],0)
        r,_=verify(y,s,fold,y==0);self.assertEqual(r['fixed_clean_tar'],0)
    def test_identification(self):
        a=np.eye(3);r,c,_=identify(a,a,np.arange(3),[1,1,1],[1,0,1]);self.assertAlmostEqual(r['rank1'],2/3);self.assertEqual(r['rank1_detected'],1)
        self.assertEqual(paired_bootstrap([0,1],[0,1]),(0,0,0))
if __name__=='__main__':unittest.main()
