"""Fixed linear soft Laplace kernels. All matrices include quadrature factor 1/N."""
import math
import numpy as np
import torch

INV4PI=1/(4*math.pi)

def kernel_blocks(x, y, eps, n):
    delta=x[:,None,:]-y[None,:,:]
    inv=torch.rsqrt(delta.square().sum(2)+eps*eps)
    g=(INV4PI/n)*inv
    d=delta*((INV4PI/n)*inv**3)[:,:,None]
    return g,d.permute(2,0,1).contiguous()

class DenseKernel:
    name="cached"
    def __init__(self, x, eps, block=256):
        self.x=x; self.eps=eps; self.n=len(x)
        n=self.n
        required=4*n*n*x.element_size()
        if x.is_cuda and required > .4*(torch.cuda.mem_get_info(x.device)[0]+torch.cuda.memory_reserved(x.device)-torch.cuda.memory_allocated(x.device)):
            raise MemoryError("Dense kernel budget exceeded; use the hierarchical or tiled backend")
        self.g=torch.empty((n,n),device=x.device,dtype=x.dtype)
        self.d=torch.empty((3,n,n),device=x.device,dtype=x.dtype)
        for start in range(0,n,block):
            g,d=kernel_blocks(x[start:start+block],x,eps,n)
            self.g[start:start+block]=g
            self.d[:,start:start+block]=d
        self.storage_bytes=required

    def scalar(self, f):
        return self.g@f

    def dipole(self, v):
        # [N,M,3] -> [N,M], all probes batched.
        return sum(self.d[k]@v[:,:,k] for k in range(3))

    def gradient(self, f):
        return torch.stack([self.d[k]@f for k in range(3)],dim=2)

    def column_moments(self):
        sg=self.g.square().sum(0)
        sd=self.d.square().sum(1).T
        sgd=(self.d*self.g[None]).sum(1).T
        return sg,sd,sgd

class TiledKernel:
    """Exact bounded-workspace fallback. Quadratic arithmetic, no far truncation."""
    name="tiled"
    def __init__(self,x,eps,block=256):
        self.x=x; self.eps=eps; self.n=len(x); self.block=block
        self.storage_bytes=x.numel()*x.element_size()
    def _blocks(self):
        for i in range(0,self.n,self.block):
            yield i,kernel_blocks(self.x[i:i+self.block],self.x,self.eps,self.n)
    def scalar(self,f):
        return torch.cat([g@f for i,(g,d) in self._blocks()])
    def dipole(self,v):
        return torch.cat([sum(d[k]@v[:,:,k] for k in range(3)) for i,(g,d) in self._blocks()])
    def gradient(self,f):
        return torch.cat([torch.stack([d[k]@f for k in range(3)],2) for i,(g,d) in self._blocks()])
    def column_moments(self):
        sg=torch.zeros(self.n,device=self.x.device,dtype=self.x.dtype)
        sd=torch.zeros((self.n,3),device=self.x.device,dtype=self.x.dtype)
        gd=torch.zeros_like(sd)
        for i,(g,d) in self._blocks():
            sg+=g.square().sum(0)
            sd+=d.square().sum(1).T
            gd+=(d*g[None]).sum(1).T
        return sg,sd,gd

def farthest_points(x, m):
    x=np.asarray(x)
    m=min(m,len(x))
    chosen=[]; dist=np.full(len(x),np.inf)
    index=int(np.argmax(np.sum((x-x.mean(0))**2,axis=1)))
    for _ in range(m):
        chosen.append(index)
        dist=np.minimum(dist,np.sum((x-x[index])**2,axis=1))
        dist[chosen]=-1
        index=int(np.argmax(dist))
    return np.array(chosen)

def probes(x, eps, m, kind="anchors", seed=123):
    n=len(x)
    if kind=="all":
        ids=np.arange(n)
    else:
        ids=farthest_points(x.detach().cpu().numpy(),min(m,n))
    if kind in ("anchors","all"):
        # g[i,r]=G(z_r,x_i), d[i,r,k]=partial_yk G(z_r,x_i).
        g,d=kernel_blocks(x[ids],x,eps,1)
        return g.T.contiguous(),d.permute(2,1,0).contiguous(),ids.tolist()
    if kind=="smooth":
        gen=torch.Generator(device=x.device).manual_seed(seed)
        freq=torch.randn((3,m),device=x.device,dtype=x.dtype,generator=gen)*2
        phase=torch.rand(m,device=x.device,dtype=x.dtype,generator=gen)*(2*math.pi)
        eta=torch.cos(x@freq+phase)
        eta[:,0]=1
    elif kind=="sketch":
        gen=torch.Generator(device=x.device).manual_seed(seed)
        eta=2*torch.randint(0,2,(n,m),device=x.device,generator=gen).to(x.dtype)-1
        eta/=math.sqrt(m)
    else:
        raise ValueError(kind)
    # Exact contraction of full reciprocal rows. Fixed test coefficients.
    back=TiledKernel(x,eps)
    return back.scalar(eta),-back.gradient(eta),[]
