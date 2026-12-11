"""Symmetric multilevel first-order kernel with matrix-free tiled near field.

The linear operator and its column norms use the same fixed dual-tree blocks.
Tree geometry never depends on the unknown vector. Near blocks are evaluated
on demand, and only admissible far-node blocks are stored.
"""
import math,time
import numpy as np
import torch
import triton
from . import hierarchical_gpu as gpu
from .kernels import INV4PI
from .tree_geometry import (build_tree, interactions, far_coefficients,
                           far_column_polynomials)


class HierarchicalKernel:
    name = 'hierarchical'

    def __init__(self,x,eps,leaf_size=32,theta=.4,precision='ieee',**kwargs):
        if x.device.type != 'cuda' or x.dtype != torch.float32:
            raise ValueError('Hierarchical backend requires CUDA float32')
        version=tuple(int(v) for v in triton.__version__.split('.')[:2])
        if precision=='auto':precision='tf32x3' if version>=(3,5) else 'ieee'
        if precision not in ('ieee','tf32x3'):
            raise ValueError('Use ieee or three-term tf32x3, not plain TF32')
        if precision=='tf32x3' and version<(3,5) and torch.cuda.get_device_capability(x.device)[0]>=10:
            raise ValueError('Blackwell tf32x3 requires Triton >=3.5 here; use precision=ieee or install a compatible PyTorch/Triton environment')
        self.x=x.contiguous(); self.eps=float(eps); self.n=len(x)
        self.theta=theta; self.leaf_size=leaf_size; self.precision=precision
        start=time.perf_counter()
        xp=x.detach().cpu().numpy()
        tree=build_tree(xp,leaf_size)
        self.tree=tree; self.nc=tree['leaves']; self.depth=tree['depth']
        fp,fc,np_,nc=interactions(tree,theta)
        # Check the disjoint partition before allocating GPU interactions.
        counts=tree['counts']; leaves=self.nc
        covered=0; near_points=0
        for a in range(1,2*leaves):
            covered += int(counts[a])*int(counts[fc[fp[a]:fp[a+1]]].sum())
        for a in range(leaves):
            v=int(counts[leaves+a])*int(counts[leaves+nc[np_[a]:np_[a+1]]].sum())
            covered+=v; near_points+=v
        if covered != self.n**2:
            raise AssertionError(f'Tree partition covers {covered}, expected {self.n**2}')
        estimate=68*len(fc)+4*len(nc)+200*self.n
        free=torch.cuda.mem_get_info(x.device)[0]+torch.cuda.memory_reserved(x.device)-torch.cuda.memory_allocated(x.device)
        if estimate>.65*free:
            raise MemoryError(f'Hierarchical cache needs about {estimate/2**30:.2f} GiB; increase theta or leaf_size')
        coeff=far_coefficients(tree['centers'],fp,fc,self.eps,INV4PI/self.n)
        polynomial=far_column_polynomials(tree['centers'],counts,tree['sums'],tree['cov'],fp,fc,coeff,leaves)
        diag=np.zeros((self.n,7),dtype=np.float32)
        for start_leaf in range(0,leaves,2048):
            end_leaf=min(start_leaf+2048,leaves)
            ids=tree['order'][start_leaf:end_leaf]
            delta=xp[ids].astype(np.float64)-tree['centers'][leaves+start_leaf:leaves+end_leaf,None,:]
            basis=np.stack([np.ones(ids.shape),delta[:,:,0],delta[:,:,1],delta[:,:,2],
                            delta[:,:,0]**2,delta[:,:,1]**2,delta[:,:,2]**2,
                            delta[:,:,0]*delta[:,:,1],delta[:,:,0]*delta[:,:,2],delta[:,:,1]*delta[:,:,2]],2)
            values=np.einsum('lpq,lkq->lpk',basis,polynomial[start_leaf:end_leaf])
            valid=ids>=0;diag[ids[valid]]=values[valid]
        def put(a):return torch.from_numpy(np.ascontiguousarray(a)).to(x.device)
        self.centers=put(tree['centers']);self.order=put(tree['order'])
        self.far_ptr=put(fp);self.far_col=put(fc);self.coeff=put(coeff)
        self.near_ptr=put(np_);self.near_col=put(nc);self.far_diag=put(diag)
        self.storage_bytes=sum(t.numel()*t.element_size() for t in
            [self.centers,self.order,self.far_ptr,self.far_col,self.coeff,self.near_ptr,self.near_col,self.far_diag])
        self.stats={'nodes':2*leaves-1,'leaves':leaves,'depth':self.depth,
                    'far_node_pairs':len(fc),'near_leaf_pairs':len(nc),'near_point_pairs':near_points,
                    'covered_point_pairs':covered,'theta':theta,'leaf_size':leaf_size,
                    'near_matrix_stored':False,'precision':precision,'geometry_seconds':time.perf_counter()-start}

    def _moments(self,f):
        f=f.contiguous();m=f.shape[1];bc=min(32,triton.next_power_of_2(m))
        mom=torch.empty((2*self.nc,4,m),device=f.device,dtype=f.dtype)
        gpu.leaf_moments[(self.nc,triton.cdiv(m,bc))](self.x,self.order,self.centers,f,mom,
            m,self.nc,self.leaf_size,bc,num_warps=4,enable_fp_fusion=False)
        for level in range(self.depth-1,-1,-1):
            start=1<<level
            gpu.upward[(start,triton.cdiv(m,bc))](self.centers,mom,m,start,bc,num_warps=4,enable_fp_fusion=False)
        return mom

    def _apply(self,k,f,mom=None):
        f=f.contiguous();m=f.shape[1]
        if mom is None:mom=self._moments(f)
        bc=min(32,triton.next_power_of_2(m))
        loc=torch.empty_like(mom)
        gpu.far_apply[(2*self.nc,triton.cdiv(m,bc))](self.far_ptr,self.far_col,self.coeff,mom,loc,m,k,bc,16,
            num_warps=4,enable_fp_fusion=False)
        for level in range(1,self.depth+1):
            start=1<<level
            gpu.downward[(start,triton.cdiv(m,bc))](self.centers,loc,m,start,bc,num_warps=4,enable_fp_fusion=False)
        out=torch.empty((self.n,m),device=f.device,dtype=f.dtype)
        near_bc=max(16,bc)
        gpu.near_apply[(self.nc,triton.cdiv(m,near_bc))](self.x,self.order,self.near_ptr,self.near_col,f,out,
            m,self.leaf_size,k,near_bc,self.eps**2,INV4PI/self.n,self.precision,num_warps=4,num_stages=1,enable_fp_fusion=False)
        gpu.evaluate_local[(self.nc,triton.cdiv(m,bc))](self.x,self.order,self.centers,loc,out,
            m,self.nc,self.leaf_size,bc,num_warps=4,enable_fp_fusion=False)
        return out

    def scalar(self,f):return self._apply(0,f)
    def _vector(self,f,gradient):
        f=f.contiguous();m=f.shape[1]
        mom=self._moments(f if gradient else f.reshape(self.n,3*m))
        out_m=3*m if gradient else m
        bc=min(32,triton.next_power_of_2(m))
        out_bc=min(32,triton.next_power_of_2(out_m))
        loc=torch.empty((2*self.nc,4,out_m),device=f.device,dtype=f.dtype)
        gpu.far_vector[(2*self.nc,triton.cdiv(m,bc),3 if gradient else 1)](
            self.far_ptr,self.far_col,self.coeff,mom,loc,m,gradient,bc,16,num_warps=4,enable_fp_fusion=False)
        for level in range(1,self.depth+1):
            start=1<<level
            gpu.downward[(start,triton.cdiv(out_m,out_bc))](self.centers,loc,out_m,start,out_bc,num_warps=4,enable_fp_fusion=False)
        out=torch.empty((self.n,out_m),device=f.device,dtype=f.dtype)
        near_bc=max(16,bc)
        gpu.near_vector[(self.nc,triton.cdiv(m,near_bc))](self.x,self.order,self.near_ptr,self.near_col,f,out,
            m,self.leaf_size,gradient,near_bc,self.eps**2,INV4PI/self.n,self.precision,
            num_warps=4,num_stages=1,enable_fp_fusion=False)
        gpu.evaluate_local[(self.nc,triton.cdiv(out_m,out_bc))](self.x,self.order,self.centers,loc,out,
            out_m,self.nc,self.leaf_size,out_bc,num_warps=4,enable_fp_fusion=False)
        return out.reshape(self.n,m,3) if gradient else out
    def gradient(self,f):return self._vector(f,True)
    def dipole(self,v):return self._vector(v,False)
    def column_moments(self):
        diag=torch.empty_like(self.far_diag)
        gpu.near_column_moments[(self.nc,)](self.x,self.order,self.near_ptr,self.near_col,diag,
            self.leaf_size,self.eps**2,INV4PI/self.n,num_warps=4,enable_fp_fusion=False)
        diag+=self.far_diag
        return diag[:,0],diag[:,1:4],diag[:,4:7]
