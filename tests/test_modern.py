import unittest,torch
from modern import GPT
class ModernTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42); self.m=GPT(context=16).eval(); self.x=torch.randint(256,(2,10))
    def test_cache(self):
        full=self.m(self.x)[0]; a,c=self.m.cached(self.x[:,:5]); b,c=self.m.cached(self.x[:,5:],c)
        torch.testing.assert_close(torch.cat((a,b),1),full,atol=1e-6,rtol=1e-5)
        self.assertEqual(c[0][0].shape,(2,2,10,16))
    def test_rollover(self):
        self.assertTrue(torch.equal(self.m.generate(self.x,20,0),self.m.generate(self.x,20,0,use_cache=False)))
    def test_causal(self):
        torch.testing.assert_close(self.m(self.x)[0][:,:5],self.m(self.x[:,:5])[0],atol=1e-6,rtol=1e-5)
    def test_gradient(self):
        self.m(self.x,self.x)[1].backward(); self.assertTrue(torch.isfinite(self.m.token.weight.grad).all())
