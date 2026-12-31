"""Fit a correction to DFlash2 once, never to LFM3 or to held-out prompts.

Lives separately from the inference benchmark. Each training step uses many
past causal anchors; no training numbers are reported as inference speed.
"""
import argparse, json, os, time, hashlib, gc
from pathlib import Path
import numpy as np
import mlx.core as mx
from student import weights, Student
from lessons import lessons


def emit(**data):
    print(json.dumps(data,ensure_ascii=False,allow_nan=False),flush=True)


def aggregate(rows,curriculum=False):
    m=sum(np.asarray(x[1],np.float64) for x in rows)
    count=m[:,0]
    valid=np.maximum(1.,count)
    ext={}
    if curriculum:
        hint=m[:,-4:]
        m=m[:,:-4]
        ext=dict(hint_trials=float(hint[:,0].sum()),hint_active=float(hint[:,1].sum()),
                 hint_wins=float(hint[:,2].sum()),hint_penalty=float(hint[:,3].sum()))
    if m.shape[1]==8:
        ext.update(reachable_paths=(m[:,4]/valid).round(5).tolist(),
                 selected_paths=(m[:,5]/valid).round(5).tolist(),
                 estimated_stride=float(1.+m[:,5].sum()/valid[0]),
                 boundary_loss=(m[:,6]/valid).round(5).tolist(),
                 coverage_loss=(m[:,7]/valid).round(5).tolist())
    return dict(steps=len(rows),anchors=int(count[0]),loss=float(np.mean([x[0] for x in rows])),
                conditional_loss=(m[:,2]/valid).round(5).tolist(),
                unary_loss=(m[:,3]/valid).round(5).tolist(),
                conditional_hits=(m[:,1]/valid).round(5).tolist(),**ext)


def teacher_check(model,p,visible):
    # Substitute nonzero content for the current target row and every
    # subsequent row. No position of the draft may depend on this change.
    x=visible["taps"]
    sample={k:v[:1] if k!="taps" else x for k,v in visible.items()}
    f=model.hidden(p,sample)[0]
    mask=mx.arange(x.shape[0])[:,None]>=visible["pos"][0]
    alternate=dict(sample,taps=mx.where(mask,mx.ones_like(x)*.25,x).astype(x.dtype))
    g=model.hidden(p,alternate)[0]
    error=float(mx.max(mx.abs(f-g)).item())
    emit(test="future_taps",anchor=int(sample["pos"].item()),max_error=error)
    if error!=0:raise ValueError("Future context changed the proposal")


def main(opt):
    if not (1<=opt.depth<=7 and 1<=opt.batch<=128 and 1<=opt.top<=32
            and 0<=opt.hard<=1 and 0<=opt.unary<=1 and opt.epochs>=1
            and opt.lr>0 and opt.tau>0 and 0.<opt.decay<=1. and opt.l2>=0):
        raise ValueError("Invalid lesson configuration")
    if opt.save and (not opt.save.endswith('.npz') or Path(opt.save).exists()):
        raise ValueError("Use a new output file ending in .npz")
    # Bound storage for five layers of gathered K/V, attention probabilities
    # and gradients on this 16 GiB machine. Keys are duplicated per anchor.
    if opt.context<32 or opt.context>4096 or opt.vocab>128000 or opt.vocab<opt.top:
        raise ValueError("Unexpected context size or shortlist")
    if opt.batch*(opt.context+16)>45056 or opt.batch*opt.depth*opt.vocab>6_000_000:
        raise ValueError("Reduce batch or vocabulary for 16 GiB unified memory")
    mx.set_cache_limit(192*1024**2)
    rng=np.random.default_rng(opt.seed)
    mx.random.seed(opt.seed)
    roots=[Path(opt.data).absolute()]+[Path(s).absolute() for s in (opt.extra_data or [])]
    if opt.extra_data:
        from transfer_paths import paths,relative
        train,val=paths(roots,train_counts=opt.train_counts,val_counts=opt.val_counts,top=opt.top)
    else:
        train=sorted((Path(opt.data)/'train').glob('[0-9]*.npz'))[:opt.train_count]
        val=sorted((Path(opt.data)/'val').glob('[0-9]*.npz'))[:opt.val_count]
    if not train or not val:raise ValueError("Need separate training and validation shards")
    corpus=hashlib.sha256()
    for shard in train+val:
        rel=relative(shard,roots) if opt.extra_data else shard.relative_to(opt.data).as_posix()
        corpus.update(rel.encode("utf-8"))
        with shard.open('rb') as stream:
            corpus.update(hashlib.file_digest(stream,"sha256").digest())
    data_sha=corpus.hexdigest()
    cfg={k:v for k,v in vars(opt).items() if k not in ("data","extra_data","save","init_from")}
    if opt.extra_data:
        cfg["extra_data"]=[p.name for p in roots[1:]]
        cfg["train_counts"]=[sum(p.parent.parent==r for p in train) for r in roots]
        cfg["val_counts"]=[sum(p.parent.parent==r for p in val) for r in roots]
    if opt.init_from:
        cfg["init_sha256"]=hashlib.sha256(Path(opt.init_from).read_bytes()).hexdigest()
    emit(settings=cfg,train_files=len(train),val_files=len(val),metric="offline training only",corpus_sha256=data_sha)
    start=time.monotonic()
    d,order=weights()
    model=Student(d,opt)
    teacher_options={}
    if opt.hidden_loss or opt.dense_loss:
        from final_hidden import LastLayer
        layer=LastLayer()
        model.out_weight=layer.n4
        teacher_options["output_layer"]=layer
    p=model.init()
    if opt.init_from:
        with np.load(opt.init_from,allow_pickle=False) as ck:
            if int(ck["version"])!=1:raise ValueError("Unknown initial checkpoint version")
            for name in ck.files:
                if name in ("recipe","version"):continue
                vec=ck[name]
                if (name not in p or vec.shape!=p[name].shape or vec.dtype!=np.float32
                        or not np.isfinite(vec).all() or not model.strength[name]):
                    raise ValueError("Incompatible initialization for "+name)
                p[name]=mx.array(vec)/model.strength[name]
        mx.eval(p)
    emit(parameters=sum(x.size for x in p.values()),keys=list(p),
         startup_s=time.monotonic()-start,active_mb=mx.get_active_memory()/1e6)
    assert not any('embed' in k or 'head' in k for k in p)
    kwargs=dict(count=opt.batch,depth=opt.depth,max_ctx=opt.context,top=opt.top,negatives=opt.vocab)
    curriculum=opt.curriculum!="off"
    if curriculum:
        import draft_curriculum as cur
        policy=cur.Settings(mode=opt.curriculum,weight=opt.aux_weight,pace=opt.pace,
                rows=opt.aux_rows,pool=opt.aux_pool,reveals=opt.reveals,window=opt.train_window)
        cur.configure(model,order,policy,frozen=dict(p) if opt.fixed_aux else None)
    schedule={}
    if opt.pass_loss:
        from pass_schedule import prepare
        schedule=prepare(model,p,train+val,order,opt,kwargs,emit)
    def batches(paths,training):
        seq=list(paths)
        generator=rng if training else np.random.default_rng(917)
        if training:generator.shuffle(seq)
        for file in seq:
            fn=cur.stream if curriculum else lessons
            lead=(model,training) if curriculum else ()
            yield from fn(*lead,file,order,generator,groups=opt.groups if training else opt.val_groups,
                               work_weight=schedule.get(file),**teacher_options,**kwargs)
    teacher_check(model,p,next(batches(train[:1],True))[0])

    grad=mx.value_and_grad(model.objective)
    def step(p,mom,vel,visible,label,lr,bias):
        (loss,stat),gp=grad(p,visible,label)
        norm=mx.sqrt(sum(mx.sum(g*g) for g in gp.values()))
        coef=mx.minimum(mx.array(1.),float(opt.clip)/mx.maximum(norm,mx.array(1e-10)))
        new,m,v={},{},{}
        for k in p:
            g=gp[k]*coef
            m[k]=mom[k]*.9+g*.1
            v[k]=vel[k]*.98+g*g*.02
            delta=m[k]*mx.rsqrt(v[k]+1.e-14)
            new[k]=p[k]*(1.-lr*opt.wd)-lr*bias*delta
        return new,m,v,loss,stat,norm
    fn=mx.compile(step) if opt.compile else step
    score=mx.compile(model.objective) if opt.compile else model.objective

    def evaluate(params,epoch,batch=0):
        out=[]
        start=time.monotonic()
        for visible,label in batches(val,False):
            loss,stat=score(params,visible,label)
            mx.eval(loss,stat)
            out.append((loss.item(),np.asarray(stat)))
        res=aggregate(out)
        emit(split="validation",epoch=epoch,batch=batch,elapsed_s=time.monotonic()-start,
             peak_mb=mx.get_peak_memory()/1e6,**res)
        return res["loss"]

    def save(params,epoch,quality,batch):
        if not opt.save:return
        rec=dict(settings=cfg,training_requests=len(train),validation_requests=len(val),corpus_sha256=data_sha,
                 epoch=epoch,batch=batch,validation_loss=quality)
        partial=Path(opt.save).with_suffix(".partial.npz")
        model.snapshot(params,partial,rec)
        os.replace(partial,opt.save)
        emit(saved=Path(opt.save).name,epoch=epoch,batch=batch,
             sha256=hashlib.sha256(Path(opt.save).read_bytes()).hexdigest())

    baseline=evaluate(p,0)
    best=float("inf")
    mom=model.init()
    vel=model.init()
    mx.eval(p,mom,vel)
    batch_id=0
    stale=0
    def decide(epoch):
        nonlocal best,stale
        quality=evaluate(p,epoch,batch_id)
        if not np.isfinite(quality):raise ValueError("Nonfinite evaluation")
        if quality<best:
            save(p,epoch,quality,batch_id)
            best=quality
            stale=0
        else:stale+=1
        return bool(opt.patience and stale>=opt.patience)
    for epoch in range(1,opt.epochs+1):
        train_start=time.monotonic()
        stats=[]
        done=False
        for visible,label in batches(train,True):
            batch_id+=1
            bias=np.sqrt(1.-.98**batch_id)/(1.-.9**batch_id)
            lr=opt.lr*min(1.,batch_id/max(1,opt.warmup))*opt.gamma**(epoch-1)
            p,mom,vel,l,s,norm=fn(p,mom,vel,visible,label,mx.array(float(lr)),mx.array(float(bias)))
            mx.eval(p,mom,vel,l,s,norm)
            stats.append((l.item(),np.asarray(s)))
            if not np.isfinite(stats[-1][0]) or not np.isfinite(norm.item()):
                raise FloatingPointError(f"Training diverged at batch {batch_id}")
            if batch_id<=2 or batch_id%opt.log==0:
                emit(batch=batch_id,epoch=epoch,lr=lr,grad_norm=norm.item(),
                    elapsed_s=time.monotonic()-train_start,peak_mb=mx.get_peak_memory()/1e6,
                    **aggregate(stats[-opt.log:],curriculum))
            if opt.eval_every and batch_id%opt.eval_every==0:
                done=decide(epoch)
                if done:break
        emit(split="train",epoch=epoch,elapsed_s=time.monotonic()-train_start,**aggregate(stats,curriculum))
        if not opt.eval_every or batch_id%opt.eval_every:
            done=decide(epoch)
        if done:
            emit(stopped="no validation improvement",epoch=epoch,batch=batch_id)
            break
        gc.collect()
    emit(initial_validation=baseline,best_validation=best,delta=best-baseline,
         total_s=time.monotonic()-start,peak_mb=mx.get_peak_memory()/1e6)


def arguments():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",default=os.environ.get("TEACHER_DATA"))
    parser.add_argument("--extra-data",nargs="+")
    parser.add_argument("--train-counts",type=int,nargs="+")
    parser.add_argument("--val-counts",type=int,nargs="+")
    parser.add_argument("--save")
    parser.add_argument("--init-from",help="Use saved DFlash2 deltas as a starting point. Reset optimizer.")
    parser.add_argument("--eval-every",type=int,default=0)
    parser.add_argument("--patience",type=int,default=0)
    parser.add_argument("--train",nargs="+",default=["small"],
        choices=["io","rms","conv","fc","dynamic","attn","ff","sel","all","small"])
    parser.add_argument("--precision",choices=["bf16","fp16","fp32"],default="bf16")
    parser.add_argument("--compile",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--shared",choices=["none","mixed","compact","wide"],default="none")
    parser.add_argument("--lag-gain",type=float,default=0.)
    parser.add_argument("--mix-gain",type=float,default=0.)
    parser.add_argument("--mix-groups",type=int,default=128)
    parser.add_argument("--rank-adapter",type=int,default=0,choices=(0,16,32,64))
    parser.add_argument("--rank-gain",type=float,default=1.)
    parser.add_argument("--hidden-loss",type=float,default=0.)
    parser.add_argument("--dense-loss",type=float,default=0.)
    parser.add_argument("--edge-gain",type=float,default=0.)
    parser.add_argument("--context-gain",type=float,default=0.)
    parser.add_argument("--local-gain",type=float,default=0.)
    parser.add_argument("--local-groups",type=int,default=4)
    parser.add_argument("--curriculum",default="off",choices=("off","pace","shift","window","partial","refine"))
    parser.add_argument("--aux-weight",type=float,default=.35)
    parser.add_argument("--pace",type=float,default=0.)
    parser.add_argument("--aux-rows",type=int,default=16)
    parser.add_argument("--aux-pool",type=int,default=8192)
    parser.add_argument("--reveals",type=int,default=2)
    parser.add_argument("--train-window",type=int,default=8)
    parser.add_argument("--fixed-aux",action=argparse.BooleanOptionalAction,default=False)
    for k,v in dict(seed=379,epochs=3,batch=32,context=512,top=16,vocab=8192,first_layer=0,depth=5,
                    train_count=None,val_count=None,groups=None,val_groups=1,log=30,warmup=12).items():
        parser.add_argument("--"+k.replace("_","-"),default=v,type=int)
    for k,v in dict(lr=.0006,wd=.05,l2=1.,clip=1.,hard=.6,unary=.2,correction=.6,decay=.65,
                    tau=1.,gamma=.65,scale_gain=2.,tree_loss=0.,cover_loss=0.,
                    pass_loss=0.,pass_mix=.08,pass_temp=.6,position_gain=0.).items():
        parser.add_argument("--"+k.replace("_","-"),default=v,type=float)
    args=parser.parse_args()
    if not args.data:parser.error("Pass --data with the local teacher archive")
    if not (0<=args.hidden_loss<=32 and 0<=args.dense_loss<=16):
        parser.error("Invalid auxiliary teacher weights")
    if (args.hidden_loss or args.dense_loss) and args.curriculum!="off":
        parser.error("Use plain lessons with hidden supervision")
    if not (0<=args.edge_gain<=8 and 0<=args.context_gain<=8):
        parser.error("Unexpected basis scale")
    if args.edge_gain and (args.tree_loss or args.cover_loss or args.pass_loss or args.curriculum!="off"):
        parser.error("Use the ordinary selector objective with an adjustable codebook")
    if (args.edge_gain or args.context_gain) and args.precision!="fp16":
        parser.error("Use FP16 for device-folded selector and context training")
    if args.extra_data:
        if args.train_count is not None or args.val_count is not None:
            parser.error("With --extra-data use --train-counts and --val-counts instead")
    elif args.train_counts is not None or args.val_counts is not None:
        parser.error("Use --train-count and --val-count for a single archive")
    if args.pass_loss<0 or not 0<=args.pass_mix<=1 or args.pass_temp<=0:
        parser.error("Invalid pass-cost options")
    if not 0<=args.position_gain<=8:
        parser.error("Use a positional step scale in 0..8")
    if not 0<=args.mix_gain<=8:parser.error("Use a mixing scale in 0..8")
    if not 0<args.rank_gain<=8:parser.error("Use a rank step multiplier in (0,8]")
    if args.tree_loss<0 or args.cover_loss<0:parser.error("Ranking multipliers must be nonnegative")
    if args.tree_loss or args.cover_loss or args.pass_loss:
        if args.depth!=7 or args.vocab<17 or args.lag_gain:
            parser.error("The verification loss requires all seven rows and the normal Markov selector")
    return args


if __name__=="__main__":main(arguments())
