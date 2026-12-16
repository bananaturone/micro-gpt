import unittest
import torch
from model import GPT
class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2); torch.manual_seed(42); self.m=GPT(context=8,width=32).eval(); self.x=torch.randint(256,(2,8))
    def test_shapes_gradients(self):
        logits,loss=self.m(self.x,self.x); self.assertEqual(logits.shape,(2,8,256)); loss.backward(); self.assertIsNotNone(self.m.token.weight.grad)
    def test_causality(self):
        y=self.x.clone(); y[:,4:]=(y[:,4:]+1)%256; torch.testing.assert_close(self.m(self.x)[0][:,:4],self.m(y)[0][:,:4])
    def test_tied_weights(self): self.assertIs(self.m.token.weight,self.m.output.weight)
    def test_generation(self): self.assertEqual(self.m.generate(self.x,12,0).shape,(2,20))
    def test_greedy_determinism(self): torch.testing.assert_close(self.m.generate(self.x,5,0),self.m.generate(self.x,5,0))
    def test_context(self):
        with self.assertRaises(ValueError): self.m(torch.zeros(1,9,dtype=torch.long))
    def test_mode_restored(self):
        self.m.train(); self.m.generate(self.x,1); self.assertTrue(self.m.training)
    def test_top_k_one(self): torch.testing.assert_close(self.m.generate(self.x,5,1,1),self.m.generate(self.x,5,0))
