import unittest
import torch
from model import GPT
class ModelTests(unittest.TestCase):
    def test_shapes_and_gradients(self):
        m=GPT(12,context=8); x=torch.randint(12,(2,8)); logits,loss=m(x,x); self.assertEqual(logits.shape,(2,8,12)); loss.backward(); self.assertIsNotNone(m.token.weight.grad)
    def test_causality(self):
        m=GPT(12,context=8).eval(); x=torch.randint(12,(1,8)); y=x.clone(); y[:,4:]=(y[:,4:]+1)%12
        torch.testing.assert_close(m(x)[0][:,:4],m(y)[0][:,:4])
    def test_generation(self):
        m=GPT(12,context=8); self.assertEqual(m.generate(torch.zeros((1,1),dtype=torch.long),10).shape,(1,11))
