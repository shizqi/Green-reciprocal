"""Triton kernels for fixed first-order hierarchical Laplace summation."""
import triton
import triton.language as tl


@triton.jit
def leaf_moments(X, ORDER, CENTER, F, MOM, M: tl.constexpr, NC: tl.constexpr,
                 L: tl.constexpr, BC: tl.constexpr):
    leaf = tl.program_id(0)
    chan = tl.program_id(1)*BC+tl.arange(0, BC)
    ids = tl.load(ORDER+leaf*L+tl.arange(0, L))
    f = tl.load(F+ids[:,None]*M+chan[None,:], (ids[:,None]>=0)&(chan[None,:]<M), 0)
    node = NC+leaf
    dx = tl.load(X+ids*3, ids>=0, 0)-tl.load(CENTER+node*3)
    dy = tl.load(X+ids*3+1, ids>=0, 0)-tl.load(CENTER+node*3+1)
    dz = tl.load(X+ids*3+2, ids>=0, 0)-tl.load(CENTER+node*3+2)
    tl.store(MOM+(node*4)*M+chan, tl.sum(f,0), chan<M)
    tl.store(MOM+(node*4+1)*M+chan, tl.sum(f*dx[:,None],0), chan<M)
    tl.store(MOM+(node*4+2)*M+chan, tl.sum(f*dy[:,None],0), chan<M)
    tl.store(MOM+(node*4+3)*M+chan, tl.sum(f*dz[:,None],0), chan<M)


@triton.jit
def upward(CENTER, MOM, M: tl.constexpr, START: tl.constexpr, BC: tl.constexpr):
    p = START+tl.program_id(0)
    chan = tl.program_id(1)*BC+tl.arange(0,BC)
    a, b = 2*p, 2*p+1
    ma = tl.load(MOM+a*4*M+chan,chan<M,0)
    mb = tl.load(MOM+b*4*M+chan,chan<M,0)
    tl.store(MOM+p*4*M+chan,ma+mb,chan<M)
    for d in tl.static_range(3):
        da = tl.load(CENTER+a*3+d)-tl.load(CENTER+p*3+d)
        db = tl.load(CENTER+b*3+d)-tl.load(CENTER+p*3+d)
        va = tl.load(MOM+(a*4+d+1)*M+chan,chan<M,0)
        vb = tl.load(MOM+(b*4+d+1)*M+chan,chan<M,0)
        tl.store(MOM+(p*4+d+1)*M+chan,va+vb+da*ma+db*mb,chan<M)


@triton.jit
def far_apply(PTR, COL, COEF, MOM, LOC, M: tl.constexpr, K: tl.constexpr,
              BC: tl.constexpr, BS: tl.constexpr):
    a = tl.program_id(0)
    chan = tl.program_id(1)*BC+tl.arange(0,BC)
    start, end = tl.load(PTR+a), tl.load(PTR+a+1)
    offsets = tl.arange(0,BS)
    o0 = tl.full((BS,BC),0,tl.float32)
    ox = tl.full((BS,BC),0,tl.float32)
    oy = tl.full((BS,BC),0,tl.float32)
    oz = tl.full((BS,BC),0,tl.float32)
    for t in range(start,end,BS):
        ids = t+offsets
        b = tl.load(COL+ids,ids<end,0)
        v = tl.load(COEF+ids*16+K*4,ids<end,0)
        jx = tl.load(COEF+ids*16+K*4+1,ids<end,0)
        jy = tl.load(COEF+ids*16+K*4+2,ids<end,0)
        jz = tl.load(COEF+ids*16+K*4+3,ids<end,0)
        mask = (ids[:,None]<end)&(chan[None,:]<M)
        m0 = tl.load(MOM+b[:,None]*4*M+chan[None,:],mask,0)
        mx = tl.load(MOM+(b[:,None]*4+1)*M+chan[None,:],mask,0)
        my = tl.load(MOM+(b[:,None]*4+2)*M+chan[None,:],mask,0)
        mz = tl.load(MOM+(b[:,None]*4+3)*M+chan[None,:],mask,0)
        o0 += v[:,None]*m0-jx[:,None]*mx-jy[:,None]*my-jz[:,None]*mz
        ox += jx[:,None]*m0
        oy += jy[:,None]*m0
        oz += jz[:,None]*m0
    tl.store(LOC+a*4*M+chan,tl.sum(o0,0),chan<M)
    tl.store(LOC+(a*4+1)*M+chan,tl.sum(ox,0),chan<M)
    tl.store(LOC+(a*4+2)*M+chan,tl.sum(oy,0),chan<M)
    tl.store(LOC+(a*4+3)*M+chan,tl.sum(oz,0),chan<M)


@triton.jit
def downward(CENTER, LOC, M: tl.constexpr, START: tl.constexpr, BC: tl.constexpr):
    child = START+tl.program_id(0)
    parent = child//2
    chan = tl.program_id(1)*BC+tl.arange(0,BC)
    value = tl.load(LOC+child*4*M+chan,chan<M,0)+tl.load(LOC+parent*4*M+chan,chan<M,0)
    for d in tl.static_range(3):
        slope = tl.load(LOC+(parent*4+d+1)*M+chan,chan<M,0)
        delta = tl.load(CENTER+child*3+d)-tl.load(CENTER+parent*3+d)
        value += slope*delta
        old = tl.load(LOC+(child*4+d+1)*M+chan,chan<M,0)
        tl.store(LOC+(child*4+d+1)*M+chan,old+slope,chan<M)
    tl.store(LOC+child*4*M+chan,value,chan<M)


@triton.jit
def evaluate_local(X, ORDER, CENTER, LOC, OUT, M: tl.constexpr, NC: tl.constexpr,
                   L: tl.constexpr, BC: tl.constexpr):
    leaf = tl.program_id(0)
    chan = tl.program_id(1)*BC+tl.arange(0,BC)
    ids = tl.load(ORDER+leaf*L+tl.arange(0,L))
    node = NC+leaf
    v = tl.load(LOC+node*4*M+chan,chan<M,0)[None,:]+tl.full((L,BC),0,tl.float32)
    for d in tl.static_range(3):
        delta = tl.load(X+ids*3+d,ids>=0,0)-tl.load(CENTER+node*3+d)
        v += delta[:,None]*tl.load(LOC+(node*4+d+1)*M+chan,chan<M,0)[None,:]
    mask = (ids[:,None]>=0)&(chan[None,:]<M)
    old = tl.load(OUT+ids[:,None]*M+chan[None,:],mask,0)
    tl.store(OUT+ids[:,None]*M+chan[None,:],old+v,mask)


@triton.jit
def near_apply(X, ORDER, PTR, COL, F, OUT, M: tl.constexpr, L: tl.constexpr,
               K: tl.constexpr, BC: tl.constexpr, EPS2: tl.constexpr,
               SCALE: tl.constexpr, PRECISION: tl.constexpr):
    leaf = tl.program_id(0)
    chan = tl.program_id(1)*BC+tl.arange(0,BC)
    a = tl.load(ORDER+leaf*L+tl.arange(0,L))
    ax = tl.load(X+a*3,a>=0,0)
    ay = tl.load(X+a*3+1,a>=0,0)
    az = tl.load(X+a*3+2,a>=0,0)
    start, end = tl.load(PTR+leaf), tl.load(PTR+leaf+1)
    acc = tl.full((L,BC),0,tl.float32)
    for t in range(start,end):
        leafb = tl.load(COL+t)
        b = tl.load(ORDER+leafb*L+tl.arange(0,L))
        dx = ax[:,None]-tl.load(X+b*3,b>=0,0)[None,:]
        dy = ay[:,None]-tl.load(X+b*3+1,b>=0,0)[None,:]
        dz = az[:,None]-tl.load(X+b*3+2,b>=0,0)[None,:]
        inv = tl.rsqrt(dx*dx+dy*dy+dz*dz+EPS2)
        if K == 0:
            v = SCALE*inv
        elif K == 1:
            v = SCALE*dx*inv*inv*inv
        elif K == 2:
            v = SCALE*dy*inv*inv*inv
        else:
            v = SCALE*dz*inv*inv*inv
        v = tl.where((a[:,None]>=0)&(b[None,:]>=0),v,0.)
        f = tl.load(F+b[:,None]*M+chan[None,:],(b[:,None]>=0)&(chan[None,:]<M),0)
        acc = tl.dot(v,f,acc,input_precision=PRECISION)
    tl.store(OUT+a[:,None]*M+chan[None,:],acc,(a[:,None]>=0)&(chan[None,:]<M))


@triton.jit
def near_column_moments(X, ORDER, PTR, COL, OUT, L: tl.constexpr,
                        EPS2: tl.constexpr, SCALE: tl.constexpr):
    leaf = tl.program_id(0)
    a = tl.load(ORDER+leaf*L+tl.arange(0,L))
    ax = tl.load(X+a*3,a>=0,0)
    ay = tl.load(X+a*3+1,a>=0,0)
    az = tl.load(X+a*3+2,a>=0,0)
    start,end = tl.load(PTR+leaf),tl.load(PTR+leaf+1)
    g2 = tl.full((L,),0,tl.float32)
    x2 = tl.full((L,),0,tl.float32)
    y2 = tl.full((L,),0,tl.float32)
    z2 = tl.full((L,),0,tl.float32)
    gx = tl.full((L,),0,tl.float32)
    gy = tl.full((L,),0,tl.float32)
    gz = tl.full((L,),0,tl.float32)
    for t in range(start,end):
        b = tl.load(ORDER+tl.load(COL+t)*L+tl.arange(0,L))
        dx = ax[:,None]-tl.load(X+b*3,b>=0,0)[None,:]
        dy = ay[:,None]-tl.load(X+b*3+1,b>=0,0)[None,:]
        dz = az[:,None]-tl.load(X+b*3+2,b>=0,0)[None,:]
        inv = tl.rsqrt(dx*dx+dy*dy+dz*dz+EPS2)
        g = tl.where((a[:,None]>=0)&(b[None,:]>=0),SCALE*inv,0.)
        d0,d1,d2 = g*inv*inv*dx,g*inv*inv*dy,g*inv*inv*dz
        g2 += tl.sum(g*g,1)
        x2 += tl.sum(d0*d0,1)
        y2 += tl.sum(d1*d1,1)
        z2 += tl.sum(d2*d2,1)
        gx -= tl.sum(g*d0,1)
        gy -= tl.sum(g*d1,1)
        gz -= tl.sum(g*d2,1)
    tl.store(OUT+a*7,g2,a>=0)
    tl.store(OUT+a*7+1,x2,a>=0)
    tl.store(OUT+a*7+2,y2,a>=0)
    tl.store(OUT+a*7+3,z2,a>=0)
    tl.store(OUT+a*7+4,gx,a>=0)
    tl.store(OUT+a*7+5,gy,a>=0)
    tl.store(OUT+a*7+6,gz,a>=0)


@triton.jit
def far_vector(PTR, COL, COEF, MOM, LOC, M: tl.constexpr, GRAD: tl.constexpr,
               BC: tl.constexpr, BS: tl.constexpr):
    a = tl.program_id(0)
    chan = tl.program_id(1)*BC+tl.arange(0,BC)
    start,end = tl.load(PTR+a),tl.load(PTR+a+1)
    offset = tl.arange(0,BS)
    o0 = tl.full((BS,BC),0,tl.float32)
    ox = tl.full((BS,BC),0,tl.float32)
    oy = tl.full((BS,BC),0,tl.float32)
    oz = tl.full((BS,BC),0,tl.float32)
    for t in range(start,end,BS):
        ids=t+offset
        b=tl.load(COL+ids,ids<end,0)
        mask=(ids[:,None]<end)&(chan[None,:]<M)
        for k in tl.static_range(1 if GRAD else 3):
            if GRAD:
                component=tl.program_id(2)
                stride=M
                ch=chan
            else:
                component=k
                stride=3*M
                ch=chan*3+k
            cbase=ids*16+(component+1)*4
            v=tl.load(COEF+cbase,ids<end,0)
            jx=tl.load(COEF+cbase+1,ids<end,0)
            jy=tl.load(COEF+cbase+2,ids<end,0)
            jz=tl.load(COEF+cbase+3,ids<end,0)
            m0=tl.load(MOM+b[:,None]*4*stride+ch[None,:],mask,0)
            mx=tl.load(MOM+(b[:,None]*4+1)*stride+ch[None,:],mask,0)
            my=tl.load(MOM+(b[:,None]*4+2)*stride+ch[None,:],mask,0)
            mz=tl.load(MOM+(b[:,None]*4+3)*stride+ch[None,:],mask,0)
            o0+=v[:,None]*m0-jx[:,None]*mx-jy[:,None]*my-jz[:,None]*mz
            ox+=jx[:,None]*m0
            oy+=jy[:,None]*m0
            oz+=jz[:,None]*m0
    if GRAD:
        out_stride=3*M
        out_ch=chan*3+tl.program_id(2)
    else:
        out_stride=M
        out_ch=chan
    tl.store(LOC+a*4*out_stride+out_ch,tl.sum(o0,0),chan<M)
    tl.store(LOC+(a*4+1)*out_stride+out_ch,tl.sum(ox,0),chan<M)
    tl.store(LOC+(a*4+2)*out_stride+out_ch,tl.sum(oy,0),chan<M)
    tl.store(LOC+(a*4+3)*out_stride+out_ch,tl.sum(oz,0),chan<M)


@triton.jit
def near_vector(X, ORDER, PTR, COL, F, OUT, M: tl.constexpr, L: tl.constexpr,
                GRAD: tl.constexpr, BC: tl.constexpr, EPS2: tl.constexpr,
                SCALE: tl.constexpr, PRECISION: tl.constexpr):
    leaf=tl.program_id(0)
    chan=tl.program_id(1)*BC+tl.arange(0,BC)
    a=tl.load(ORDER+leaf*L+tl.arange(0,L))
    ax=tl.load(X+a*3,a>=0,0)
    ay=tl.load(X+a*3+1,a>=0,0)
    az=tl.load(X+a*3+2,a>=0,0)
    start,end=tl.load(PTR+leaf),tl.load(PTR+leaf+1)
    o0=tl.full((L,BC),0,tl.float32)
    o1=tl.full((L,BC),0,tl.float32)
    o2=tl.full((L,BC),0,tl.float32)
    for t in range(start,end):
        b=tl.load(ORDER+tl.load(COL+t)*L+tl.arange(0,L))
        dx=ax[:,None]-tl.load(X+b*3,b>=0,0)[None,:]
        dy=ay[:,None]-tl.load(X+b*3+1,b>=0,0)[None,:]
        dz=az[:,None]-tl.load(X+b*3+2,b>=0,0)[None,:]
        inv=tl.rsqrt(dx*dx+dy*dy+dz*dz+EPS2)
        factor=tl.where((a[:,None]>=0)&(b[None,:]>=0),SCALE*inv*inv*inv,0.)
        mask=(b[:,None]>=0)&(chan[None,:]<M)
        if GRAD:
            f=tl.load(F+b[:,None]*M+chan[None,:],mask,0)
            o0=tl.dot(factor*dx,f,o0,input_precision=PRECISION)
            o1=tl.dot(factor*dy,f,o1,input_precision=PRECISION)
            o2=tl.dot(factor*dz,f,o2,input_precision=PRECISION)
        else:
            f0=tl.load(F+(b[:,None]*M+chan[None,:])*3,mask,0)
            f1=tl.load(F+(b[:,None]*M+chan[None,:])*3+1,mask,0)
            f2=tl.load(F+(b[:,None]*M+chan[None,:])*3+2,mask,0)
            o0=tl.dot(factor*dx,f0,o0,input_precision=PRECISION)
            o0=tl.dot(factor*dy,f1,o0,input_precision=PRECISION)
            o0=tl.dot(factor*dz,f2,o0,input_precision=PRECISION)
    mask=(a[:,None]>=0)&(chan[None,:]<M)
    if GRAD:
        ptr=OUT+(a[:,None]*M+chan[None,:])*3
        tl.store(ptr,o0,mask)
        tl.store(ptr+1,o1,mask)
        tl.store(ptr+2,o2,mask)
    else:
        tl.store(OUT+a[:,None]*M+chan[None,:],o0,mask)
