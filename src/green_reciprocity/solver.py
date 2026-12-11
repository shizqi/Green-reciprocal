"""Position-only Green reciprocity with trace scaling and LSQR."""
import math,time
import numpy as np
import torch
from scipy.spatial import cKDTree
from .kernels import DenseKernel,TiledKernel,probes

def graph(points,k,device,dtype):
    tree=cKDTree(points)
    distance,idx=tree.query(points,k=min(k+1,len(points)),workers=2)
    edges=np.column_stack((np.repeat(np.arange(len(points)),idx.shape[1]-1),idx[:,1:].ravel()))
    edges=np.unique(np.sort(edges,axis=1),axis=0)
    lengths=np.linalg.norm(points[edges[:,0]]-points[edges[:,1]],axis=1)
    scale=max(float(np.median(lengths)),1e-12)
    weight=np.exp(-(lengths/scale)**2)
    edge=torch.tensor(edges,device=device,dtype=torch.long)
    sqrtw=torch.tensor(np.sqrt(weight),device=device,dtype=dtype)
    degree=torch.zeros(len(points),device=device,dtype=dtype)
    degree.index_add_(0,edge[:,0],sqrtw.square())
    degree.index_add_(0,edge[:,1],sqrtw.square())
    return edge,sqrtw,degree

class GRSystem:
    def __init__(self,points,eps,m=64,alpha=1,beta=5,k=4,ridge=1e-8,
                 device="cpu",dtype=torch.float32,backend="cached",probe_kind="anchors",**kwargs):
        self.x=torch.as_tensor(points,device=device,dtype=dtype)
        self.n=len(points); self.dtype=dtype; self.device=self.x.device
        factory={"cached":DenseKernel,"tiled":TiledKernel}
        if backend=="hierarchical":
            from .hierarchical import HierarchicalKernel
            factory["hierarchical"]=HierarchicalKernel
        self.kernel=factory[backend](self.x,eps,**kwargs)
        self.gp,self.dp,self.anchor_ids=probes(self.x,eps,m,probe_kind)
        self.m=self.gp.shape[1]
        self.edges,self.sqrtw,degree=graph(np.asarray(points),k,device,dtype)
        sg,sd,sgd=self.kernel.column_moments()
        diag_r=(sg[:,None]*self.dp.square().sum(1)
                +sd*self.gp.square().sum(1)[:,None]
                -2*sgd*(self.dp*self.gp[:,:,None]).sum(1)).clamp_min(0)
        trace_b=sd.sum()
        self.rec_weight=float(alpha*trace_b/diag_r.sum().clamp_min(1e-30))
        self.sr=math.sqrt(self.rec_weight)
        diag_p=sd+self.rec_weight*diag_r
        self.lam=float(beta*diag_p.sum()/(3*degree.sum()).clamp_min(1e-30))
        self.mu=float(ridge*diag_p.mean())
        self.sh=math.sqrt(self.lam); self.sm=math.sqrt(self.mu)
        diag=diag_p+self.lam*degree[:,None]+self.mu
        self.scale=torch.rsqrt(diag.clamp_min(1e-30))
        self.graph_start=self.n*(1+self.m)
        self.row_count=self.graph_start+3*len(self.edges)+3*self.n
        self.col_count=3*self.n
        self.trace=float(diag.sum())
        self.meta={"epsilon":eps,"m":self.m,"alpha":alpha,"beta":beta,"k":k,"ridge":ridge,
                   "reciprocity_weight":self.rec_weight,"graph_lambda":self.lam,"mu":self.mu,
                   "backend":backend,"probe_kind":probe_kind,"kernel_storage_bytes":self.kernel.storage_bytes,
                   "kernel_stats":getattr(self.kernel,"stats",{})}


    def reciprocal(self,q):
        first=self.kernel.scalar((self.dp*q[:,None,:]).sum(2))
        return first-self.kernel.dipole(self.gp[:,:,None]*q[:,None,:])

    def physical_forward(self,q):
        q=q.reshape(self.n,3).to(self.dtype)
        b=self.kernel.dipole(q[:,None,:])[:,0]
        c=self.sr*self.reciprocal(q)
        e=self.edges
        h=self.sh*self.sqrtw[:,None]*(q[e[:,0]]-q[e[:,1]])
        return torch.cat((b,c.flatten(),h.flatten(),self.sm*q.flatten()))

    def physical_adjoint(self,u):
        n=self.n
        b=u[:n,None]; c=u[n:n+n*self.m].reshape(n,self.m)*self.sr
        # D^T=-D, S^T=S for these fixed symmetric geometric approximations.
        gc=self.kernel.scalar(c)
        out=(self.dp*gc[:,:,None]).sum(1)
        grad=self.kernel.gradient(torch.cat((b,c),1))
        out-=grad[:,0,:]
        out+=(self.gp[:,:,None]*grad[:,1:,:]).sum(1)
        start=self.graph_start
        h=u[start:start+3*len(self.edges)].reshape(-1,3)
        h=h*(self.sh*self.sqrtw[:,None])
        out.index_add_(0,self.edges[:,0],h)
        out.index_add_(0,self.edges[:,1],-h)
        out+=self.sm*u[start+3*len(self.edges):].reshape(n,3)
        return out

    def forward(self,z):
        return self.physical_forward(z.reshape(self.n,3)*self.scale)

    def adjoint(self,u):
        return (self.physical_adjoint(u)*self.scale).flatten()

    def rhs(self):
        out=torch.zeros(self.row_count,device=self.device,dtype=self.dtype)
        out[:self.n]=-.5
        return out

def lsqr(system,maxiter=60,tol=2e-6,check_every=20,progress=None,initial_q=None,
         iterate_callback=None,deadline=None):
    started=time.perf_counter();observation_s=0.
    b=system.rhs()
    z=torch.zeros(system.col_count,device=system.device,dtype=torch.float64)
    if initial_q is not None:
        initial=torch.as_tensor(initial_q,device=system.device,dtype=torch.float64)
        if initial.shape!=(system.n,3) or not bool(torch.isfinite(initial).all()):
            raise ValueError('initial_q must be finite Nx3 vectors in the normalized coordinate frame')
        z.copy_((initial/system.scale.double()).flatten())
    rhsgrad=torch.linalg.vector_norm(system.adjoint(b)).clamp_min(1e-30)
    history=[]; total=0; converged=False;deadline_hit=False
    tiny=torch.tensor(1e-30,device=system.device,dtype=system.dtype)
    # Residual correction reduces loss of orthogonality in float32.
    for phase in range(3):
        if total>=maxiter: break
        if deadline is not None and time.perf_counter()>=deadline:
            deadline_hit=True;break
        u=b-system.forward(z.to(system.dtype))
        beta=torch.linalg.vector_norm(u)
        u=u/beta.clamp_min(tiny)
        v=system.adjoint(u)
        alpha=torch.linalg.vector_norm(v)
        v=v/alpha.clamp_min(tiny)
        w=v.clone(); phibar=beta.clone(); rhobar=alpha.clone()
        for iteration in range(maxiter-total):
            u=system.forward(v)-alpha*u
            beta=torch.linalg.vector_norm(u)
            u=u/beta.clamp_min(tiny)
            vnew=system.adjoint(u)-beta*v
            alpha=torch.linalg.vector_norm(vnew)
            v=vnew/alpha.clamp_min(tiny)
            rho=torch.sqrt(rhobar.square()+beta.square()).clamp_min(tiny)
            co=rhobar/rho; si=beta/rho
            theta=si*alpha; rhobar=-co*alpha
            phi=co*phibar; phibar=si*phibar
            z.add_(((phi/rho)*w).double())
            w=v-(theta/rho)*w
            total+=1
            if deadline is not None:
                if system.x.is_cuda:torch.cuda.synchronize(system.x.device)
                deadline_hit=time.perf_counter()>=deadline
            if total%check_every==0 or total==maxiter or deadline_hit:
                r=system.forward(z.to(system.dtype))-b
                nr=float(torch.linalg.vector_norm(system.adjoint(r))/rhsgrad)
                rr=float(torch.linalg.vector_norm(r)/torch.linalg.vector_norm(b))
                history.append({"iteration":total,"normal_residual":nr,"relative_residual":rr})
                if iterate_callback is not None:
                    diagnostic=dict(history[-1],solver_elapsed_s=time.perf_counter()-started-observation_s)
                    observed=time.perf_counter()
                    iterate_callback(diagnostic,z.reshape(system.n,3)*system.scale.double())
                    observation_s+=time.perf_counter()-observed
                if progress is not None:
                    progress(history[-1])
                if not math.isfinite(nr): raise FloatingPointError("Nonfinite LSQR residual")
                if nr<=tol:
                    converged=True
                    break
                if deadline_hit:break
                if iteration>=199 and phase<2: break
        if converged or deadline_hit: break
    q=z.reshape(system.n,3)*system.scale.double()
    r=system.physical_forward(q)-b
    nr=float(torch.linalg.vector_norm(system.adjoint(r))/rhsgrad)
    return q,{"iterations":total,"converged":nr<=tol,"normal_residual":nr,
              "observation_s":observation_s,
              "stop_reason":"residual" if nr<=tol else ("time_budget" if deadline_hit else "iteration_limit"),
              "gauss_rms":float(torch.sqrt(r[:system.n].square().mean())),
              "weighted_reciprocity_rms":float(torch.sqrt(r[system.n:system.n*(system.m+1)].square().mean())),
              "history":history}


def validate_config(config):
    allowed = {"device", "dtype", "backend", "probe_kind", "m", "c", "eps",
               "alpha", "beta", "k", "ridge", "maxiter", "tol", "progress",
               "initial_q", "iterate_callback", "time_budget", "leaf_size",
               "theta", "precision", "block"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError("Unknown GR options: " + ", ".join(sorted(unknown)))
    for key, default in (("m", 64), ("k", 4), ("maxiter", 60), ("block", 256)):
        value = config.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(key + " must be a positive integer")
    for key, default in (("alpha", 1), ("beta", 5), ("ridge", 1e-8), ("tol", 2e-6)):
        value = config.get(key, default)
        if not math.isfinite(value) or value < 0:
            raise ValueError(key + " must be finite and nonnegative")
    for key in ("c", "eps"):
        value = config.get(key)
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(key + " must be positive and finite")
    backend = config.get("backend", "cached")
    if backend not in ("cached", "tiled", "hierarchical"):
        raise ValueError("backend must be cached, tiled or hierarchical")
    if config.get("probe_kind", "anchors") not in ("anchors", "all", "sketch", "smooth"):
        raise ValueError("Unknown probe_kind")
    device = torch.device(config.get("device", "cpu"))
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Only CPU and CUDA devices are supported")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use device='cpu', backend='cached' for small inputs")
    dtype = config.get("dtype", torch.float32)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64")
    if backend == "hierarchical":
        if device.type != "cuda" or dtype != torch.float32:
            raise ValueError("Hierarchical backend requires CUDA float32")
        if config.get("leaf_size", 32) not in (16, 32, 64):
            raise ValueError("leaf_size must be 16, 32 or 64")
        if not 0 < config.get("theta", .4) < 1:
            raise ValueError("theta must lie in (0, 1)")
        if config.get("precision", "ieee") not in ("auto", "ieee", "tf32x3"):
            raise ValueError("precision must be auto, ieee or tf32x3")
        if "block" in config:
            raise ValueError("block is only used by cached and tiled backends")
    elif set(config) & {"leaf_size", "theta", "precision"}:
        raise ValueError("leaf_size, theta and precision require the hierarchical backend")

@torch.no_grad()
def orient(points,**config):
    """Return weighted vectors in RMS-normalized coordinates and diagnostics.

    Defaults: paper weights and 64 anchors, cached CPU backend, 60 LSQR steps.
    Use device="cuda", backend="hierarchical", precision="ieee" for the
    manuscript backend. See docs/algorithm.md for scaling and API options.
    """
    validate_config(config)
    x=np.asarray(points,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=3 or len(x)<8 or not np.isfinite(x).all():
        raise ValueError("Expected finite Nx3 positions, N>=8")
    mean=x.mean(0); length=np.sqrt(np.mean(np.sum((x-mean)**2,axis=1)))
    if not np.isfinite(length) or length<=0: raise ValueError("Degenerate point cloud")
    x=(x-mean)/length
    c=config.pop("c",.03)
    eps=config.pop("eps",None)
    if eps is None: eps=c*len(x)**(-.25)
    maxiter=config.pop("maxiter",60); tol=config.pop("tol",2e-6)
    progress=config.pop("progress",None)
    initial_q=config.pop("initial_q",None)
    iterate_callback=config.pop("iterate_callback",None)
    time_budget=config.pop("time_budget",None)
    if time_budget is not None and (not math.isfinite(time_budget) or time_budget<=0):
        raise ValueError('time_budget must be a positive finite number of seconds')
    device=torch.device(config.get("device","cpu"))
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    start=time.perf_counter()
    deadline=None if time_budget is None else start+time_budget
    system=GRSystem(x,eps,**config)
    if system.x.is_cuda: torch.cuda.synchronize(system.x.device)
    construction=time.perf_counter()-start
    start=time.perf_counter()
    q,info=lsqr(system,maxiter=maxiter,tol=tol,progress=progress,initial_q=initial_q,
                iterate_callback=iterate_callback,deadline=deadline)
    info['initial_guess_used']=initial_q is not None
    if system.x.is_cuda: torch.cuda.synchronize(system.x.device)
    info.update(system.meta)
    info.update({"construction_s":construction,"solve_s":time.perf_counter()-start,
                 "scale":length,"center":mean.tolist()})
    info["total_s"]=info["construction_s"]+info["solve_s"]
    info['iterative_solver']='lsqr'
    if time_budget is not None:
        info['time_budget_s']=time_budget
        info['budget_overrun_s']=max(0.,info['total_s']-time_budget)
    return q.cpu().numpy(),info

