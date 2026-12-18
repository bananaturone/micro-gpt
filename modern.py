import torch
from torch import nn
from torch.nn import functional as F

class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__(); self.weight=nn.Parameter(torch.ones(width))
    def forward(self,x):
        return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)).to(x.dtype)*self.weight

def rope(x, offset):
    d=x.shape[-1]; inv=10000**(-torch.arange(0,d,2,device=x.device).float()/d)
    phase=torch.arange(offset,offset+x.shape[-2],device=x.device)[:,None]*inv
    a,b=x[...,::2],x[...,1::2]; c,s=phase.cos().to(x.dtype),phase.sin().to(x.dtype)
    return torch.stack((a*c-b*s,a*s+b*c),-1).flatten(-2)

class Block(nn.Module):
    def __init__(self,w,h,kv,drop):
        super().__init__(); self.h=h; self.kv=kv; self.d=w//h; self.drop=drop
        self.n1=RMSNorm(w); self.n2=RMSNorm(w)
        self.q=nn.Linear(w,w,bias=False); self.k=nn.Linear(w,kv*self.d,bias=False); self.v=nn.Linear(w,kv*self.d,bias=False); self.o=nn.Linear(w,w,bias=False)
        hidden=((8*w//3+7)//8)*8
        self.gate=nn.Linear(w,hidden,bias=False); self.up=nn.Linear(w,hidden,bias=False); self.down=nn.Linear(hidden,w,bias=False)
    def forward(self,x,past=None):
        b,t,w=x.shape; z=self.n1(x); offset=0 if past is None else past[0].shape[-2]
        def shape(y,h): return y.reshape(b,t,h,self.d).transpose(1,2)
        q=rope(shape(self.q(z),self.h),offset); k=rope(shape(self.k(z),self.kv),offset); v=shape(self.v(z),self.kv)
        if past is not None: k=torch.cat((past[0],k),-2); v=torch.cat((past[1],v),-2)
        mask=torch.arange(k.shape[-2],device=x.device)[None,:]<=torch.arange(offset,offset+t,device=x.device)[:,None]
        y=F.scaled_dot_product_attention(q,k.repeat_interleave(self.h//self.kv,1),v.repeat_interleave(self.h//self.kv,1),attn_mask=mask,dropout_p=self.drop if self.training else 0)
        x=x+self.o(y.transpose(1,2).reshape(b,t,w)); z=self.n2(x)
        return x+self.down(F.silu(self.gate(z))*self.up(z)),(k,v)

class GPT(nn.Module):
    def __init__(self,vocab=256,context=64,width=64,heads=4,layers=2,dropout=.1,kv_heads=2):
        super().__init__()
        if min(vocab,context,width,heads,layers,kv_heads)<=0 or width%heads or (width//heads)%2 or heads%kv_heads: raise ValueError('invalid dimensions')
        self.context=context; self.token=nn.Embedding(vocab,width); self.blocks=nn.ModuleList([Block(width,heads,kv_heads,dropout) for _ in range(layers)]); self.norm=RMSNorm(width); self.output=nn.Linear(width,vocab,bias=False)
        for m in self.modules():
            if isinstance(m,(nn.Linear,nn.Embedding)): nn.init.normal_(m.weight,std=.02)
        self.output.weight=self.token.weight
    def cached(self,x,past=None):
        offset=0 if past is None else past[0][0].shape[-2]
        if not 0<x.shape[1]<=self.context-offset: raise ValueError('context exceeded')
        h=self.token(x); cache=[]
        for i,block in enumerate(self.blocks):
            h,kv=block(h,None if past is None else past[i]); cache.append(kv)
        return self.output(self.norm(h)),cache
    def forward(self,x,targets=None):
        logits,_=self.cached(x)
        return logits,None if targets is None else F.cross_entropy(logits.flatten(0,1),targets.flatten())
    @torch.no_grad()
    def generate(self,x,n,temperature=.8,top_k=40,use_cache=True):
        if n<0 or temperature<0 or top_k<0 or x.shape[1]==0: raise ValueError('invalid generation settings')
        mode=self.training; self.eval(); cache=None
        try:
            for _ in range(n):
                if not use_cache or cache is None or cache[0][0].shape[-2]>=self.context: logits,cache=self.cached(x[:,-self.context:])
                else: logits,cache=self.cached(x[:,-1:],cache)
                z=logits[:,-1]
                if temperature==0: token=z.argmax(-1,keepdim=True)
                else:
                    z=z/temperature
                    if top_k: z=z.masked_fill(z<z.topk(min(top_k,z.shape[-1])).values[:,-1:],float('-inf'))
                    token=torch.multinomial(z.softmax(-1),1)
                x=torch.cat((x,token),1)
            return x
        finally: self.train(mode)
