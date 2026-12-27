"""Training-time ranking at the seven-node verification cutoff.

For each depth keep the correct path separately and the seven strongest
incorrect paths. Every edge is a log probability plus a nonpositive mass
term. An omitted wrong node has seven wrong nodes at least as good; no
descendant of that omitted node can displace one of the global best seven.
For depth d (one-based), the reference path consumes d of the seven slots.
Its inclusion requires beating the (8-d)th strongest competing node globally.

The choice of the reference path and its tokens are used by the training
loss only. Gradients pass through selected scores, not discrete indices.
"""
import mlx.core as mx

NODES=7
NEG=-1.e5


def gather(data,idx):
    return mx.take_along_axis(data,idx,axis=-1)


def top(data,n):
    idx=mx.argpartition(-mx.stop_gradient(data),n-1,axis=-1)[...,:n]
    return gather(data,idx),idx


def edges(pred,succ,hp,words,unary,anchor,correction,mass):
    # This lattice uses only neural predictions and the last observed word.
    # Labels have no role in the shortlist or in any transition score.
    n,d,k=unary.shape
    roots=mx.broadcast_to(anchor.reshape(n,1,1),(n,1,k))
    parents=mx.concatenate([roots,words[:,:-1]],axis=1)
    left=pred[parents]*hp[:,:,None,:]
    right=mx.swapaxes(succ[words],-1,-2)
    pair=(left@right).astype(mx.float32)
    energy=(unary[:,:,None,:]+float(correction)*pair)/1.15
    return energy-mx.logsumexp(energy,axis=-1,keepdims=True)+mass[:,:,None,None]*.4


def budget(lp,matches):
    n,d,k,_=lp.shape
    if lp.shape!=(n,d,k,k) or matches.shape!=(n,d,k) or not 1<=d<=NODES or k<=NODES:
        raise ValueError("Invalid lattice shape")
    ok=mx.any(matches,axis=-1)
    rank=mx.argmax(matches,axis=-1)
    prev=mx.zeros((n,1),dtype=mx.int32)
    gold=mx.zeros((n,1),dtype=mx.float32)
    alive=mx.ones((n,1),dtype=mx.bool_)
    alternatives=[]
    gold_path=[]
    reachable=[]
    index=mx.arange(n)[:,None]
    for step in range(d):
        # Branch 0 follows the teacher only if its word was in the list.
        link=lp[:,step][index,prev]
        if step:
            weights=mx.concatenate([gold,current],axis=1)
        else:
            weights=gold
        child=link+weights[...,None]
        follows=matches[:,step]&alive
        alive=alive&ok[:,step:step+1]
        choice=rank[:,step:step+1].astype(mx.int32)
        hit=gather(child[:,0],choice)
        # Missing gold nodes never displace real competing paths.
        gold=mx.where(alive,hit,NEG)
        off=mx.where(follows,NEG,child[:,0])
        if step:off=mx.concatenate([off,child[:,1:].reshape(n,-1)],axis=1)
        current,which=top(off,NODES)
        prev=mx.concatenate([choice,(which%k).astype(mx.int32)],axis=1)
        gold_path.append(gold)
        alternatives.append(current)
        reachable.append(alive)
    pool=mx.concatenate(alternatives,axis=-1)
    order=mx.argsort(-mx.stop_gradient(pool),axis=-1)[:,:NODES]
    cutoff=gather(pool,order)[:,::-1][:,:d]
    return mx.concatenate(gold_path,axis=1),cutoff,mx.concatenate(reachable,axis=1)


def smooth_gap(z,delta,cap):
    # A monotone bounded penalty. Far misses still receive the main CE.
    a=(z+delta)/.40
    return .40*(mx.logaddexp(a,0.)-mx.logaddexp(a-cap/.40,0.))


def objective(model,hp,unary,label,weights):
    best17,ix17=top(unary,17)
    select,sub=top(best17,16)
    idx=gather(ix17,sub)
    words=label["ids"][idx]
    mass=mx.minimum(0.,mx.logsumexp(select,axis=-1)-mx.logsumexp(unary,axis=-1))
    lp=edges(model.pred,model.succ,hp,words,select,label["parent"][:,0],model.opt.correction,mass)
    gold=label["truth"][:,:,:1]
    score,cutoff,reachable=budget(lp,idx==gold)
    # Local inclusion against the sixteenth unary. If the correct word is
    # the last included word, use the first omitted competitor as a margin.
    last=mx.min(select,axis=-1)
    winner=gather(unary,gold).squeeze(-1)
    threshold=mx.where(last==winner,mx.min(best17,axis=-1),last)
    coverage=smooth_gap(threshold-winner,.35,4.)
    boundary=mx.where(reachable,smooth_gap(cutoff-score,.20,3.5),0.)
    denom=mx.maximum(mx.sum(weights),1.)
    loss=mx.sum(weights*(float(model.opt.tree_loss)*boundary+
                         float(model.opt.cover_loss)*coverage))/denom
    valid=label["valid"].astype(mx.float32)
    stat=mx.stack([mx.sum(valid*reachable,axis=0),
                   mx.sum(valid*reachable*(score>=cutoff),axis=0),
                   mx.sum(valid*boundary,axis=0),
                   mx.sum(valid*coverage,axis=0)],axis=1)
    return loss,stat
