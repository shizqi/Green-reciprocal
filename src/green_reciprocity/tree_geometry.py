"""Fixed balanced spatial tree and symmetric dual-tree interaction partition.

Only positions determine the tree, admissibility and expansion centers.
No dense leaf-by-leaf matrix or point-pair list is constructed.
"""
import numpy as np
from numba import njit


def build_tree(points, leaf_size=32):
    if leaf_size not in (16, 32, 64):
        raise ValueError('leaf_size must be 16, 32 or 64')
    x = np.asarray(points, dtype=np.float32)
    n = len(x)
    depth = max(0, int(np.ceil(np.log2(max(1, n / leaf_size)))))
    leaves = 1 << depth
    order = np.arange(n, dtype=np.int32)
    start = np.zeros(2 * leaves, dtype=np.int64)
    stop = np.zeros_like(start)
    stop[1] = n
    for node in range(1, leaves):
        lo, hi = start[node], stop[node]
        ids = order[lo:hi]
        axis = int(np.ptp(x[ids], axis=0).argmax())
        mid = len(ids) // 2
        order[lo:hi] = ids[np.argpartition(x[ids, axis], mid)]
        start[2 * node], stop[2 * node] = lo, lo + mid
        start[2 * node + 1], stop[2 * node + 1] = lo + mid, hi
    centers = np.zeros((2 * leaves, 3), dtype=np.float32)
    radii = np.zeros(2 * leaves, dtype=np.float64)
    counts = stop - start
    sums = np.zeros((2 * leaves, 3), dtype=np.float64)
    cov = np.zeros((2 * leaves, 3, 3), dtype=np.float64)
    # O(N log N) geometry work, bounded temporary memory at each level.
    xp = x[order].astype(np.float64)
    for level in range(depth + 1):
        a, b = 1 << level, 1 << (level + 1)
        cuts = start[a:b]
        centers[a:b] = np.add.reduceat(xp, cuts, axis=0) / counts[a:b, None]
        labels = np.repeat(np.arange(a, b), counts[a:b])
        delta = xp - centers[labels].astype(np.float64)
        radii[a:b] = np.sqrt(np.maximum.reduceat((delta * delta).sum(1), cuts))
        sums[a:b] = np.add.reduceat(delta, cuts, axis=0)
        for i in range(3):
            for j in range(3):
                cov[a:b, i, j] = np.add.reduceat(delta[:, i] * delta[:, j], cuts)
    padded = np.full((leaves, leaf_size), -1, dtype=np.int32)
    for leaf in range(leaves):
        node = leaves + leaf
        padded[leaf, :counts[node]] = order[start[node]:stop[node]]
    return dict(centers=centers, radii=radii, counts=counts,
                sums=sums, cov=cov, order=padded, leaves=leaves,
                depth=depth, leaf_size=leaf_size)


@njit(cache=True)
def _pairs(centers, radii, leaves, theta, far_ptr, near_ptr, fill,
           far_col, near_col):
    # Depth-first traversal: stack is O(tree depth), not O(number of pairs).
    sa = np.empty(512, np.int32)
    sb = np.empty(512, np.int32)
    sa[0] = sb[0] = 1
    top = 1
    fc = far_ptr.copy()
    nc = near_ptr.copy()
    while top:
        top -= 1
        a, b = sa[top], sb[top]
        if a == b:
            if a >= leaves:
                i = a - leaves
                if fill:
                    near_col[nc[i]] = i
                nc[i] += 1
            else:
                sa[top:top+3] = np.array([2*a, 2*a+1, 2*a], np.int32)
                sb[top:top+3] = np.array([2*a, 2*a+1, 2*a+1], np.int32)
                top += 3
            continue
        delta = centers[a].astype(np.float64) - centers[b].astype(np.float64)
        dist2 = (delta * delta).sum()
        if (radii[a] + radii[b]) ** 2 < theta ** 2 * dist2:
            if fill:
                far_col[fc[a]] = b
                far_col[fc[b]] = a
            fc[a] += 1
            fc[b] += 1
        elif a >= leaves and b >= leaves:
            i, j = a - leaves, b - leaves
            if fill:
                near_col[nc[i]] = j
                near_col[nc[j]] = i
            nc[i] += 1
            nc[j] += 1
        else:
            if b >= leaves or (a < leaves and radii[a] >= radii[b]):
                sa[top], sb[top] = 2*a, b
                sa[top+1], sb[top+1] = 2*a+1, b
            else:
                sa[top], sb[top] = a, 2*b
                sa[top+1], sb[top+1] = a, 2*b+1
            top += 2
        if top > 508:
            raise RuntimeError('Dual-tree stack overflow')
    return fc, nc


def interactions(tree, theta):
    if not 0 < theta < 1:
        raise ValueError('Require 0 < theta < 1')
    c, r, leaves = tree['centers'], tree['radii'], tree['leaves']
    empty = np.empty(0, dtype=np.int32)
    fc, nc = _pairs(c, r, leaves, theta, np.zeros(2*leaves, np.int64),
                    np.zeros(leaves, np.int64), False, empty, empty)
    fp = np.concatenate(([0], np.cumsum(fc)))
    nptr = np.concatenate(([0], np.cumsum(nc)))
    if max(fp[-1], nptr[-1]) >= 2**31:
        raise MemoryError('Interaction list exceeds int32 addressing')
    fcol = np.empty(fp[-1], np.int32)
    ncol = np.empty(nptr[-1], np.int32)
    _pairs(c, r, leaves, theta, fp[:-1], nptr[:-1], True, fcol, ncol)
    # Sorting improves locality and makes reductions reproducible.
    for i in range(2*leaves):
        fcol[fp[i]:fp[i+1]].sort()
    for i in range(leaves):
        ncol[nptr[i]:nptr[i+1]].sort()
    return fp.astype(np.int32), fcol, nptr.astype(np.int32), ncol


@njit(cache=True)
def far_coefficients(centers, ptr, col, eps, scale):
    """Coefficients [kernel, value/3 derivatives], for each directed block."""
    coef = np.empty((len(col), 4, 4), dtype=np.float32)
    for a in range(1, len(centers)):
        for t in range(ptr[a], ptr[a+1]):
            b = col[t]
            d = centers[a].astype(np.float64) - centers[b].astype(np.float64)
            v = 1 / np.sqrt((d*d).sum() + eps*eps)
            coef[t, 0, 0] = scale*v
            for k in range(3):
                coef[t, 0, k+1] = -scale*d[k]*v**3
                coef[t, k+1, 0] = scale*d[k]*v**3
                for l in range(3):
                    coef[t, k+1, l+1] = scale*((1. if k==l else 0.)*v**3 - 3*d[k]*d[l]*v**5)
    return coef


@njit(cache=True)
def far_column_polynomials(tree_c, counts, sums, cov, ptr, col, coeff, leaves):
    """Exact column squared/cross norms of the chosen hierarchical matrix.

    Seven scalar quadratic polynomials: G^2, Dx^2,Dy^2,Dz^2,G*Dx,G*Dy,G*Dz.
    Disjoint dual-tree blocks permit summing these without cross-block terms.
    """
    h = np.zeros((2*leaves, 7, 10), dtype=np.float64)
    ki = np.array([0,1,2,3,0,0,0])
    kj = np.array([0,1,2,3,1,2,3])
    for a in range(1, 2*leaves):
        for t in range(ptr[a], ptr[a+1]):
            b = col[t]
            for pair in range(7):
                k, l = ki[pair], kj[pair]
                fk, fl = float(coeff[t,k,0]), float(coeff[t,l,0])
                jk = coeff[t,k,1:].astype(np.float64)
                jl = coeff[t,l,1:].astype(np.float64)
                sk = (jk*sums[a]).sum()
                sl = (jl*sums[a]).sum()
                cross = 0.
                for u in range(3):
                    for v in range(3):
                        cross += jk[u]*cov[a,u,v]*jl[v]
                h[b,pair,0] += counts[a]*fk*fl + fk*sl + fl*sk + cross
                for u in range(3):
                    h[b,pair,1+u] -= counts[a]*(fk*jl[u]+fl*jk[u])+sl*jk[u]+sk*jl[u]
                    h[b,pair,4+u] += counts[a]*jk[u]*jl[u]
                h[b,pair,7] += counts[a]*(jk[0]*jl[1]+jk[1]*jl[0])
                h[b,pair,8] += counts[a]*(jk[0]*jl[2]+jk[2]*jl[0])
                h[b,pair,9] += counts[a]*(jk[1]*jl[2]+jk[2]*jl[1])
    for child in range(2, 2*leaves):
        parent = child//2
        d = tree_c[child].astype(np.float64)-tree_c[parent].astype(np.float64)
        for pair in range(7):
            p = h[parent,pair]
            h[child,pair,0] += p[0]+(p[1:4]*d).sum()+(p[4:7]*d*d).sum()+p[7]*d[0]*d[1]+p[8]*d[0]*d[2]+p[9]*d[1]*d[2]
            h[child,pair,1] += p[1]+2*p[4]*d[0]+p[7]*d[1]+p[8]*d[2]
            h[child,pair,2] += p[2]+2*p[5]*d[1]+p[7]*d[0]+p[9]*d[2]
            h[child,pair,3] += p[3]+2*p[6]*d[2]+p[8]*d[0]+p[9]*d[1]
            h[child,pair,4:] += p[4:]
    return h[leaves:]
