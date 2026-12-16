import torch
from torch import nn
from torch.nn import functional as F

class Attention(nn.Module):
    def __init__(self, width, heads, context):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width)
        self.register_buffer('mask', torch.ones(context, context, dtype=torch.bool).tril())

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = [z.reshape(b,t,self.heads,c//self.heads).transpose(1,2) for z in self.qkv(x).chunk(3,dim=-1)]
        scores = (q @ k.transpose(-2,-1)) / (c//self.heads)**0.5
        scores = scores.masked_fill(~self.mask[:t,:t], float('-inf'))
        return self.proj((scores.softmax(-1) @ v).transpose(1,2).reshape(b,t,c))

class Block(nn.Module):
    def __init__(self, width, heads, context):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = Attention(width, heads, context)
        self.ff = nn.Sequential(nn.Linear(width,4*width), nn.GELU(), nn.Linear(4*width,width))
    def forward(self,x):
        x = x + self.attn(self.ln1(x))
        return x + self.ff(self.ln2(x))

class GPT(nn.Module):
    def __init__(self, vocab, context=64, width=64, heads=4, layers=2):
        super().__init__()
        self.context = context
        self.token = nn.Embedding(vocab,width)
        self.position = nn.Embedding(context,width)
        self.blocks = nn.Sequential(*[Block(width,heads,context) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width,vocab,bias=False)
    def forward(self,x,targets=None):
        h = self.token(x) + self.position(torch.arange(x.size(1),device=x.device))
        logits = self.output(self.norm(self.blocks(h)))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0,1),targets.flatten())
        return logits,loss
    @torch.no_grad()
    def generate(self,x,n,temperature=1.0):
        if temperature <= 0: raise ValueError('temperature must be positive')
        for _ in range(n):
            logits,_ = self(x[:,-self.context:])
            next_token = torch.multinomial((logits[:,-1]/temperature).softmax(-1),1)
            x = torch.cat((x,next_token),dim=1)
        return x
