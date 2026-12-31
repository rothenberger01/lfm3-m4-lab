"""Training only. Expected verification work over one teacher trajectory.

Index i is an already observed anchor. There are T-i greedy steps left.
Survival s[i,d-1] means that at least d+1 steps will be emitted. The last
step is always the target's prediction. No token information is retained
in the output checkpoint or passed to the live proposal algorithm.
"""
import numpy as np

def clipped(s):
    s=np.asarray(s,dtype=np.float64)
    if s.ndim!=2 or not len(s) or not 1<=s.shape[-1]<=7:
        raise ValueError("Need T anchors and one to seven tree depths")
    if not np.isfinite(s).all() or np.any(s>1.000001) or np.any(s<-.000001):
        raise ValueError("Invalid survival")
    if np.any(np.diff(s,axis=1)>.00001):raise ValueError("Non-prefix probabilities")
    s=np.minimum.accumulate(s.clip(0.,1.),axis=1)
    return np.where(np.arange(len(s))[:,None]+1+np.arange(s.shape[1])<len(s),s,0.)

def plan(s):
    """O(7T) backward values, forward visitation, analytic derivative.

    The negative gradient can have either sign. An extra step now can
    start the next block at a less favorable position. Only include
    possible advances. Emitting the last step of the response is mandatory.
    """
    s=clipped(s)
    t,d=s.shape
    probs=-np.diff(np.pad(s,((0,0),(1,1)),constant_values=((0,0),(1,0))),axis=1)
    work=np.zeros(t+d+1)
    for i in range(t-1,-1,-1):
        work[i]=1.+probs[i]@work[i+1:i+2+d]
    visit=np.zeros(t+d+1)
    visit[0]=1.
    for i in range(t):
        visit[i+1:i+2+d]+=visit[i]*probs[i]
    if not np.isclose(visit[t],1.) or not np.isclose(work[0],visit[:t].sum()):
        raise ArithmeticError("Backward and forward expected work disagree")
    im=np.arange(t)[:,None]+np.arange(1,d+1)
    slope=visit[:t,None]*(work[im]-work[im+1])
    return work[:t+1],visit[:t+1],slope

def reference_weights(s,mix=.08):
    """Interpolate a small geometric law to visit anchors off the main path.
    Normalize the fixed first-order surrogate to fractional change in work.
    """
    if not 0<=mix<=1:raise ValueError("Need 0..1 geometric mixing")
    s=clipped(s)
    prior=.55**np.arange(1,1+s.shape[1])
    w,p,b=plan((1.-mix)*s+mix*prior)
    weight=b*((1.-mix)*len(s)/w[0])
    return weight.astype(np.float32),w[0],p[:len(s)]

def soft_path(model,hp,unary,label):
    """Approximate prefix inclusion, monotonically non-increasing in depth.

    The normal 16-way selector can miss the greedy word. For derivatives
    near this boundary only, replace the weakest *non-gold* slot by gold.
    A separate membership term measures its true, unmodified rank margin.
    These counterfactual paths are used exclusively by the distillation loss.
    """
    import mlx.core as mx
    from tree_loss import top,gather,edges,budget
    n,d,v=unary.shape
    gold=label["truth"][:,:,:1]
    z17,i17=top(unary,17)
    vals,pick=top(z17,16)
    ix=gather(i17,pick)
    winner=gather(unary,gold)
    weakest=mx.argmin(mx.stop_gradient(vals),axis=-1,keepdims=True)
    weakest_score=mx.min(vals,axis=-1,keepdims=True)
    present=mx.any(ix==gold,axis=-1,keepdims=True)
    # With gold in the shortlist the sixteenth *other* token is 17th
    # globally, even when gold itself is first or there is a tie.
    boundary=mx.where(present,
                      mx.min(z17,axis=-1,keepdims=True),weakest_score)
    change=(~present)&(mx.arange(16)==weakest)
    indices=mx.stop_gradient(mx.where(change,gold,ix))
    scores=mx.where(change,winner,vals)
    words=label["ids"][indices]
    mass=mx.minimum(0.,mx.logsumexp(scores,axis=-1)-mx.logsumexp(unary,axis=-1))
    lp=edges(model.pred,model.succ,hp,words,scores,label["parent"][:,0],
             model.opt.correction,mass)
    selected,cutoff,_=budget(lp,indices==gold)
    temp=float(model.opt.pass_temp)
    cover=(winner-boundary).squeeze(-1)
    # Gold path scores are nonincreasing. The kth best wrong path cutoff
    # is nondecreasing as its remaining node budget is consumed.
    inclusion=mx.sigmoid((selected-cutoff)/temp)
    log_member=-mx.logaddexp(0.,-cover/temp)
    member=mx.exp(mx.cumsum(log_member,axis=1))
    survive=inclusion*member*label["valid"].astype(mx.float32)
    measured=((selected>=cutoff)&present.squeeze(-1)&label["valid"]).astype(mx.float32)
    return survive,mx.stop_gradient(measured)

def penalty(model,hp,unary,label):
    """Gradient of predicted remaining work at the frozen reference policy."""
    import mlx.core as mx
    s,_=soft_path(model,hp,unary,label)
    count=mx.maximum(label["valid"][:,0].astype(mx.float32).sum(),1.)
    return mx.sum((1.-s)*label["work_weight"])/count

def prepare(model,params,paths,words,opts,kwargs,emit):
    import time
    import mlx.core as mx
    from lessons import lessons
    from pathlib import Path
    start=time.monotonic()
    records={}
    def forecast(p,x,lab):
        y,hp=model.hidden(p,x)
        uni=model.unary(y,lab["ids"])
        return soft_path(model,hp,uni,lab)
    run=mx.compile(forecast) if opts.compile else forecast
    clock=np.random.default_rng(294)
    n=hard=soft=negative=0
    visits=effective=0.
    for i,file in enumerate(paths):
        if file in records:raise ValueError("Duplicate teacher record in sampling policy")
        path=[];hard_path=[]
        for x,lab in lessons(file,words,clock,ordered=True,**kwargs):
            s,h=run(params,x,lab)
            mx.eval(s,h,lab["valid"])
            k=int(np.asarray(lab["valid"])[:,0].sum())
            path.append(np.asarray(s)[:k].copy())
            hard_path.append(np.asarray(h)[:k].copy())
        rows=np.concatenate(path)
        # An unreachable gold path cannot become reachable again.
        actual=clipped(np.minimum.accumulate(np.concatenate(hard_path),axis=1))
        cost=plan(actual)[0][0]
        weight,expect,p=reference_weights(rows,opts.pass_mix)
        records[file]=weight
        n+=len(rows)
        soft+=expect
        hard+=cost
        negative+=int((weight<0).sum())
        visits+=float(p.sum())
        effective+=float(p.sum()**2/(p@p))
        if i==0 or (i+1)%50==0 or i+1==len(paths):
            emit(event="policy_reference",sequences=i+1,anchors=n,soft_passes=soft,
                 hard_diagnostic_passes=hard,negative_terms=negative,expected_visits=visits,
                 effective_anchors=effective,seconds=time.monotonic()-start)
    return records
