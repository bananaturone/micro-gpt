import torch
from torch import nn
from torch.nn import functional as F

class Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        b,t,c = x.shape
        q,k,v = [z.reshape(b,t,self.heads,c//self.heads).transpose(1,2) for z in self.qkv(x).chunk(3,-1)]
        # PyTorch selects an available optimized attention backend.
        h = F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=self.dropout if self.training else 0.)
        return self.proj(h.transpose(1,2).reshape(b,t,c))

class Block(nn.Module):
    def __init__(self,width,heads,dropout):
        super().__init__()
        self.n1 = nn.LayerNorm(width)
        self.n2 = nn.LayerNorm(width)
        self.attn = Attention(width,heads,dropout)
        self.ff = nn.Sequential(nn.Linear(width,4*width),nn.GELU(),nn.Linear(4*width,width))
        self.drop = nn.Dropout(dropout)

    def forward(self,x):
        x = x + self.drop(self.attn(self.n1(x)))
        return x + self.drop(self.ff(self.n2(x)))

class GPT(nn.Module):
    def __init__(self,vocab=256,context=64,width=64,heads=4,layers=2,dropout=.1):
        super().__init__()
        if min(vocab,context,width,heads,layers)<=0 or width%heads or not 0<=dropout<1:
            raise ValueError('invalid model configuration')
        self.context=context
        self.token=nn.Embedding(vocab,width)
        self.position=nn.Embedding(context,width)
        self.blocks=nn.Sequential(*[Block(width,heads,dropout) for _ in range(layers)])
        self.norm=nn.LayerNorm(width)
        self.output=nn.Linear(width,vocab,bias=False)
        self.apply(self.init_weights)
        self.output.weight=self.token.weight

    @staticmethod
    def init_weights(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,std=.02)
            if isinstance(m,nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self,x,targets=None):
        if not 0<x.shape[1]<=self.context: raise ValueError('invalid context length')
        h=self.token(x)+self.position(torch.arange(x.shape[1],device=x.device))
        logits=self.output(self.norm(self.blocks(h)))
        return logits, None if targets is None else F.cross_entropy(logits.flatten(0,1),targets.flatten())

    @torch.no_grad()
    def generate(self,x,n,temperature=.8,top_k=40):
        if n<0 or temperature<0 or top_k<0: raise ValueError('invalid sampling settings')
        was_training=self.training
        self.eval()
        try:
            for _ in range(n):
                logits=self(x[:,-self.context:])[0][:,-1]
                if temperature==0: token=logits.argmax(-1,keepdim=True)
                else:
                    logits=logits/temperature
                    if top_k:
                        cutoff=logits.topk(min(top_k,logits.shape[-1])).values[:,-1:]
                        logits=logits.masked_fill(logits<cutoff,float('-inf'))
                    token=torch.multinomial(logits.softmax(-1),1)
                x=torch.cat((x,token),1)
            return x
        finally: self.train(was_training)
