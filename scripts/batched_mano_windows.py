"""Local Adam for independent windows. A window never shares its norm or momentum with another."""
from collections import defaultdict
import torch


def window_model(run_model, model, betas, pose, orient, transl):
    """Keep MANO's GEMM launch shape fixed when another unrelated window is added."""
    block = 8
    vertices, joints = [], []
    for start in range(0,len(pose),block):
        parts = [v[start:start+block] for v in (orient,pose,transl)]
        count,width = parts[0].shape[:2]
        if count < block:
            parts = [torch.cat([v,v[-1:].detach().expand(block-count,-1,-1)]) for v in parts]
        v,j,_ = run_model(model,betas.expand(block*width,-1),*(p.flatten(0,1) for p in parts))
        vertices.append(v[:count*width])
        joints.append(j[:count*width])
    return torch.cat(vertices),torch.cat(joints)


def optimize(initial, objective, iterations, lr, early_stop):
    params = [v.detach().clone().requires_grad_() for v in initial]
    optimizer = torch.optim.Adam(params, lr=lr, foreach=False)
    count = len(params[0])
    active = torch.ones(count, dtype=torch.bool, device=params[0].device)
    steps = torch.zeros_like(active, dtype=torch.long)
    stable = torch.zeros_like(steps)
    previous = torch.full_like(active, float('inf'), dtype=params[0].dtype)
    for iteration in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        losses = objective(*params)
        if losses.shape != (count,):
            raise ValueError('Expected one scalar objective per window')
        losses.sum().backward()
        with torch.no_grad():
            squares = [p.grad.flatten(1).square().sum(1) for p in params]
            scale = (5/(torch.stack(squares).sum(0).sqrt()+1e-6)).clamp(max=1)
            # A frozen row must keep its value even when Adam has residual momentum.
            for param in params:
                param.grad.mul_((scale*active)[:, None, None])
                if optimizer.state[param]:
                    for name in ('exp_avg','exp_avg_sq'):
                        optimizer.state[param][name].masked_fill_(~active[:, None, None], 0)
            optimizer.step()
            steps += active.long()
            if early_stop:
                delta = (losses-previous).abs()/previous.abs().clamp_min(1e-8)
                stable = torch.where(delta < 1e-5, stable+1, 0)
                if iteration+1 >= 100:
                    active &= stable < 50
                    if not active.any():
                        break
                previous = losses.detach()
    return [p.detach() for p in params], steps.tolist()


def fit_segments(segments, width, overlap, params, objective, limit, iterations, lr, early_stop):
    """Tail windows use their true length. Boundary anchors are the solved adjacent even windows."""
    plans = []
    for first, last in segments:
        size = min(width, last-first+1)
        step = size-min(overlap, size-1)
        plans.append([(s,min(s+size,last+1)) for s in range(first,last+1,step)])
    records = []
    for parity in (0,1):
        groups = defaultdict(list)
        for windows in plans:
            for i in range(parity,len(windows),2):
                lo,hi = windows[i]
                anchor = []
                if parity:
                    for neighbour in (i-1,i+1):
                        if 0 <= neighbour < len(windows):
                            left,right = windows[neighbour]
                            anchor.extend(range(max(lo,left),min(hi,right)))
                groups[hi-lo].append((lo,hi,sorted(set(anchor))))
        for size,group in groups.items():
            device=params[0].device
            ids=torch.tensor([list(range(lo,hi)) for lo,hi,_ in group],device=device)
            mask=torch.tensor([[t in anchor for t in range(lo,hi)] for lo,hi,anchor in group],device=device)
            initial=[p.detach()[ids] for p in params]
            def loss(*values):
                base=objective(ids, values)
                anchor_loss=torch.zeros_like(base)
                for cur, ref, weight in zip(values,initial,(1,.25,5)):
                    anchor_loss += weight*((cur-ref).square().mean(-1)*mask).sum(1)/mask.sum(1).clamp_min(1)
                return base+objective.boundary_weight*anchor_loss
            values,counts=optimize(initial,loss,iterations,lr,early_stop)
            for row,(lo,hi,_) in enumerate(group):
                with torch.no_grad():
                    for target,value in zip(params,values):
                        target[lo:hi].copy_(value[row])
                limit(ids[row])
                records.append(dict(start=lo,end=hi,parity=parity,iterations=counts[row]))
    return records


def observation_cost(points, target, weights):
    residual=points-target
    finite=torch.isfinite(residual).all(-1)
    clean=torch.where(finite[...,None],residual,0.)
    weights=torch.where(finite,weights,0.)
    robust=torch.sqrt(clean.square().sum(-1)+.006**2)-.006
    return (weights*robust).flatten(1).sum(1)/weights.flatten(1).sum(1).clamp_min(1.)


def temporal_cost(parameters, strength, weights):
    def mean(delta, factor):
        return (delta.square().mean(-1)*factor).sum(1)/factor.sum(1).clamp_min(1.)
    pose,orient,transl=parameters
    first=[v[:,1:]-v[:,:-1] for v in parameters]
    result=weights[0]*mean(first[0],strength)
    result+=weights[1]*(.25*mean(first[1],strength)+5*mean(first[2],strength))
    factor=torch.maximum(strength[:,1:],strength[:,:-1])
    for p,k in zip((pose,orient,transl),(1,.25,5)):
        result+=weights[2]*k*mean(p[:,2:]-2*p[:,1:-1]+p[:,:-2],factor)
    return result
