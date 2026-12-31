"""Differentiable DFlash2 with the actual M4 proposal geometry.

One training batch groups anchors from the same teacher sequence so the
projection of its context is computed once. Each query masks every context
row at or after its own anchor. The seven future tokens are *mask* tokens,
never teacher inputs. Only the loss function has access to future IDs.
"""
import os, json
from pathlib import Path
import mlx.core as mx
import numpy as np
from drafter import DFlash2, MASK
from draft_tune import tensors
from engine import frequencies


class Embedding:
    bits=4
    group_size=64
    def __init__(self,model):
        raw=mx.load(str(Path(model)/"model.safetensors"))
        for field in ("weight","scales","biases"):
            setattr(self,field,raw["language_model.model.embed_tokens."+field])
        mx.eval(self.weight,self.scales,self.biases)
    def __call__(self,ids):
        return mx.dequantize(self.weight[ids],self.scales[ids],self.biases[ids],
                             group_size=64,bits=4)


def weights(model=None):
    model=model or os.environ["TARGET"]
    freq=frequencies("ru",model)
    d=DFlash2(os.environ["DFLASH"],Embedding(model),freq=freq,vocab=65536,topk=16)
    f=np.zeros(128000,np.float64)
    f[:len(freq)]=freq
    f[124893:125033]=np.inf
    return d,np.argsort(-f,kind="stable").astype(np.int32)


def conv(x,mix,base,wide=False):
    # First dimension enumerates independent anchors. Never shift across it.
    a,b=x.shape[:2]
    now=x.reshape(a,b,128,16)
    prev=mx.concatenate([mx.zeros_like(now[:,:1]),now[:,:-1]],axis=1)
    t=base.reshape(1,-1,2,128,16)+mix[...,None]
    if wide:
        now,prev,t=[v.astype(mx.float32) for v in (now,prev,t)]
    return (now*t[:,:,0]+prev*t[:,:,1]).reshape(a,b,2048)


def rotary(x,c,s):
    a,b=mx.split(x,2,axis=-1)
    return mx.concatenate([a*c-b*s,a*s+b*c],axis=-1).astype(x.dtype)


def rms(x,w):
    # Both FP16 and FP32 residuals are possible, particularly in the last FFN.
    return mx.fast.rms_norm(x,None,1e-5).astype(w.dtype)*w


class Student:
    def __init__(self,d,opt):
        self.d=d
        self.opt=opt
        self.dtype={"fp16":mx.float16,"bf16":mx.bfloat16,"fp32":mx.float32}[opt.precision]
        self.origin={}
        self.strength={}
        self.q4=set()
        self.qscale={}
        self.param_shape={}
        for k,v in tensors(d).items():
            matrix=isinstance(v,tuple)
            if matrix:
                self.q4.add(k)
                shape=v[1].shape
                # Q4_0 in draft4.metal first multiplies the signed nibble
                # by a half scale, then accumulates products in float.
                unit=mx.ones_like(v[1])
                raw=mx.dequantize(v[0],unit,-8*unit,group_size=32,bits=4,dtype=mx.float16)
                val=(raw.reshape(*shape,32)*v[1][...,None]).reshape(raw.shape)
            else:
                shape=v.shape
                val=v
            group=k.split("_",1)[-1]
            if not matrix:
                if group.endswith("_base"):kind="conv"
                elif group in ("hnorm","norm"):kind="io"
                else:kind="rms"
            elif group.endswith("_dynamic"):kind="dynamic"
            elif group in ("gu","down"):kind="ff"
            elif group in ("qkv","o"):kind="attn"
            else:kind=group
            if (kind in opt.train or "all" in opt.train or
                 ("small" in opt.train and kind in ("conv","rms","io"))):
                if not k[0].isdigit() or int(k[0])>=opt.first_layer:
                    self.param_shape[k]=shape
                    if matrix:
                        self.strength[k]=float(opt.scale_gain)
                        self.qscale[k]=v[1]
                        val=raw
                    else:
                        r=mx.sqrt(mx.mean(mx.square(val.astype(mx.float32)))).item()
                        self.strength[k]=float(max(.005, min(r,2.)))
            self.origin[k]=val.astype(mx.float16 if k in self.qscale else self.dtype)
            mx.eval(self.origin[k])
        self.pred=d.pred.astype(self.dtype)
        self.succ=d.succ.astype(self.dtype)
        from ctx_training import initialize
        initialize(self,d,opt)
        self.mask=d.mask_embed.reshape(1,1,2048).astype(self.dtype)
        self.pos_gain=float(getattr(opt,"position_gain",0.))
        self.fixed_positions=getattr(d,"position",None)
        self.fixed_mix=getattr(d,"mixer",None)
        self.fixed_ab=getattr(d,"adapter",None)
        self.fixed_local=getattr(d,"local_value",None)
        if getattr(opt,"local_gain",0.):
            from draft_local import shape as local_shape
            if self.fixed_local is not None:raise ValueError("Cannot fit an installed local adapter")
            self.param_shape["local_value"]=local_shape(opt.local_groups)
            self.strength["local_value"]=float(opt.local_gain)
        self.rank=int(getattr(opt,"rank_adapter",0))
        if self.rank:
            from draft_rank import shape,initial
            if self.fixed_ab is not None:raise ValueError("Cannot fit an installed adapter")
            self.ab0=mx.array(initial(self.rank))
            mx.eval(self.ab0)
            self.param_shape["draft_ab"]=shape(self.rank)
            self.strength["draft_ab"]=float(opt.rank_gain)
        self.mix_gain=float(getattr(opt,"mix_gain",0.))
        if self.mix_gain:
            from draft_mix import dimensions
            if self.fixed_mix is not None:raise ValueError("Cannot fit an installed mixer")
            self.param_shape["mix_slots"]=dimensions(opt.mix_groups)
            self.strength["mix_slots"]=self.mix_gain
        if self.pos_gain:
            from draft_slots import fields
            if self.fixed_positions:raise ValueError("Cannot fit an already installed slot table")
            for k,shape in fields():
                self.param_shape[k]=shape
                base=self.mask if k=="slot_mask" else self.origin[k[5:]]
                r=mx.sqrt(mx.mean(mx.square(base.astype(mx.float32)))).item()
                self.strength[k]=float(max(.005,min(2.,r)))*self.pos_gain
        pos=mx.arange(4096+16,dtype=mx.float32)
        theta=pos[:,None]*mx.array((1e6**(-np.arange(64,dtype=np.float64)/64)).astype(np.float32))
        self.c=mx.cos(theta)
        self.s=mx.sin(theta)
        mx.eval(self.c,self.s,self.mask,self.pred,self.succ)
        if getattr(opt,"lag_gain",0.):
            self.param_shape["lags"]=(5,3,256)
            self.strength["lags"]=float(opt.lag_gain)
        if not self.param_shape:raise ValueError("Empty calibration")

    def init(self):
        return {k:mx.zeros(v,mx.float32) for k,v in self.param_shape.items()}

    def snapshot(self,p,out,recipe):
        corr={k:np.array(a*self.strength[k],dtype=np.float32) for k,a in p.items()}
        if not all(np.isfinite(v).all() for v in corr.values()):raise ValueError("Calibration diverged")
        np.savez(out,version=np.int32(1),recipe=json.dumps(recipe,ensure_ascii=False),**corr)

    def params(self,p):
        w=self.origin.copy()
        for k,s in self.qscale.items():
            if k not in p:
                w[k]=(w[k].reshape(*s.shape,32)*s[...,None]).reshape(w[k].shape).astype(self.dtype)
        for k,delta in p.items():
            if k=="local_value":continue
            if k in ("lags","mix_slots","draft_ab","edge_basis","ctx_scale","ctx_norm") or k.startswith("slot_"):continue
            a=delta*self.strength[k]
            if k in self.q4:
                # A single parameter multiplies all 32 dequantized weights.
                # The code vector and its zero point are frozen.
                scale=(self.qscale[k].astype(mx.float32)*(1.+a)).astype(mx.float16)
                w[k]=(w[k].reshape(*a.shape,32)*scale[...,None]).reshape(w[k].shape).astype(self.dtype)
            else:
                w[k]=(w[k].astype(mx.float32)+a).astype(self.dtype)
        if self.pos_gain:
            for key,v in p.items():
                if key.startswith("slot_"):
                    name=key[5:]
                    base=self.mask[0] if name=="mask" else w[name][:,None]
                    w[name]=(base.astype(mx.float32)+v*self.strength[key]).astype(self.dtype)
        if self.fixed_positions:
            for key,v in self.fixed_positions.items():
                w[key[5:]]=(v if key=="slot_mask" else v.transpose(1,0,2,3)).astype(self.dtype)
        return w

    def hidden(self,p,batch,*,draft_fill=None):
        w=self.params(p)
        local=self.fixed_local
        if "local_value" in p:local=(p["local_value"]*self.strength["local_value"]).astype(mx.float16)
        ab=self.fixed_ab
        if self.rank:
            from draft_rank import weights as rank_weights
            ab=rank_weights(self.ab0,p["draft_ab"],self.strength["draft_ab"],self.dtype)
        elif ab is not None:
            ab=tuple(z.astype(self.dtype) for z in ab)
        if ab is not None:
            from draft_rank import apply as low_rank
        def adapt(x,site):return low_rank(x,ab,site) if ab is not None else x
        mix=self.fixed_mix
        if self.mix_gain:mix=(p["mix_slots"]*self.mix_gain).astype(mx.float16)
        if mix is not None:
            from draft_mix import apply as mix_residual
        x=batch["taps"].astype(self.dtype)
        pos=batch["pos"]
        n=pos.size
        t=x.shape[0]
        # The prefix projection contains no cross-position operations.
        context=rms(x@w["fc"].T,w["hnorm"])
        tokens=self.d.embed(batch["anchor"]).astype(self.dtype)
        masks=mx.broadcast_to(w.get("mask",self.mask),(n,7,2048))
        if draft_fill is not None:
            from draft_curriculum import apply_fill
            masks=apply_fill(self,masks,draft_fill)
        h=mx.concatenate([tokens[:,None],masks],axis=1)
        visible=mx.arange(t)[None,:]<pos[:,None]
        visible=mx.concatenate([visible,mx.ones((n,16),dtype=mx.bool_)],axis=-1)
        mask=mx.where(visible[:,None,None,:],0.,-1e9).astype(self.dtype)
        positions=pos[:,None]+mx.arange(16)[None,:]
        c,s=self.c[positions][:,None],self.s[positions][:,None]
        for i in range(5):
            prefix=str(i)+"_"
            def layer(tag):return w[prefix+tag]
            def start(x,which):
                m=(x@layer(which+"_dynamic").T).reshape(n,8,2,2,128)
                b=layer(which+"_base")
                return conv(x,m[:,:,0],b[0]),(m[:,:,1],b[1])
            u,post=start(adapt(rms(h,layer("an")),2*i),"attn")
            qkv=layer("qkv")
            if self.split_context:
                from ctx_training import context as context_projection
                kv,ctx_norm=context_projection(self,p,w,i)
            else:kv,ctx_norm=qkv[2048:],layer("kn")
            ck,cv=mx.split(context@kv.T,2,axis=-1)
            ck=ck.reshape(1,t,4,128).transpose(0,2,1,3)
            ck=rotary(rms(ck,ctx_norm),self.c[:t],self.s[:t])
            cv=cv.reshape(1,t,4,128).transpose(0,2,1,3)
            q,k,v=mx.split(u@qkv.T,[2048,2560],axis=-1)
            q=q.reshape(n,8,16,128).transpose(0,2,1,3)
            q=rotary(rms(q,layer("qn")),c[:,:,:8],s[:,:,:8])
            def pad(z):
                z=z.reshape(n,8,4,128).transpose(0,2,1,3)
                return mx.concatenate([z,mx.broadcast_to(z[:,:,-1:],(n,4,8,128))],axis=2)
            k=rotary(rms(pad(k),layer("kn")),c,s)
            v=pad(v)
            shared=getattr(self.opt,"shared","none")
            if shared=="none":
                keys=mx.concatenate([mx.broadcast_to(ck,(n,4,t,128)),k],axis=2)
                vals=mx.concatenate([mx.broadcast_to(cv,(n,4,t,128)),v],axis=2)
                att=mx.fast.scaled_dot_product_attention(q,keys,vals,scale=128.**-.5,mask=mask)
            else:
                from shared_context import shared_attention
                att=shared_attention(q,ck,cv,k,v,mask,mode=shared)
            if local is not None:
                from draft_local import apply as apply_local
                att=apply_local(att,cv,v,pos,local[i])
            out=att.transpose(0,2,1,3).reshape(n,8,2048)@layer("o").T
            h=h+conv(out,*post)
            if mix is not None:h=mix_residual(h,mix,i*2)
            u,post=start(adapt(rms(h,layer("fn")),2*i+1),"ffn")
            gate,up=mx.split(u@layer("gu").T,2,axis=-1)
            out=((gate*mx.sigmoid(gate))*up)@layer("down").T
            h=h+conv(out,*post,wide=i==4)
            if mix is not None:h=mix_residual(h,mix,i*2+1)
        y=adapt(rms(h[:,1:],w["norm"]),10)
        return y,y@w["sel"].T


    def unary(self,y,ids):
        n,d,k=y.shape
        head=self.d.embed
        e=mx.dequantize(head.weight[ids],head.scales[ids].astype(mx.float16),
                        head.biases[ids].astype(mx.float16),group_size=64,bits=4).astype(self.dtype)
        return (y.reshape(-1,k)@e.T).reshape(n,d,-1).astype(mx.float32)

    def objective(self,p,visible,label):
        y,hp=self.hidden(p,visible)
        valid=label["valid"].astype(mx.float32)
        n,d=valid.shape
        ids=label["ids"]
        # The conditional selector can depend on the previous word on a
        # hypothetical branch. Teacher forcing happens *only* in this loss.
        y,hp=y[:,:d],hp[:,:d]
        latent=y
        unary=self.unary(y,ids)
        from ctx_training import selected
        parent=selected(self,p,label["parent"],0)
        successor=selected(self,p,ids,1)
        key=hp*parent
        trans=(key.reshape(-1,256)@successor.T).reshape(n,d,-1).astype(mx.float32)
        combined=unary+float(self.opt.correction)*trans
        if "lags" in p:
            # A rank at depth j (already sampled on a prospective branch)
            # can change scores beyond j+1. Use only positions 1..i-1.
            # A past token's 256-vector is weighted using both the current
            # field and the field associated with that earlier position.
            y=mx.zeros((n,d,256),dtype=mx.float32)
            weights=(p["lags"]*self.strength["lags"]).astype(mx.float16).astype(mx.float32)
            for lag in range(1,min(6,d-1)):
                scale=weights[lag-1]
                now=hp[:,1+lag:].astype(mx.float32)
                before=hp[:,1:d-lag].astype(mx.float32)
                v=(now*scale[0]+before*scale[1]+scale[2])*parent[:,1:d-lag].astype(mx.float32)
                y=y+mx.concatenate([mx.zeros_like(y[:,:1+lag]),v],axis=1)
            combined=combined+(y.astype(self.dtype).reshape(-1,256)@successor.T).reshape(n,d,-1).astype(mx.float32)
        joint=combined/1.15
        truth=label["truth"]
        teach=label["teacher"].astype(mx.float32)
        # Sparse cross-entropy. No probability is put on unseen teacher
        # logits; the shortlist always includes the actual greedy winner.
        soft=mx.softmax((teach-teach[:,:,:1])/float(self.opt.tau),axis=-1)
        def ce(values):
            logits=mx.take_along_axis(values,truth,axis=-1)
            mean=mx.sum(logits*soft,axis=-1)
            expected=self.opt.hard*logits[:,:,0]+(1.-self.opt.hard)*mean
            return mx.logsumexp(values,axis=-1)-expected
        weights=valid*mx.power(float(self.opt.decay),mx.arange(d,dtype=mx.float32))
        cond=ce(joint)
        free=ce(unary)
        data=mx.sum(weights*((1.-self.opt.unary)*cond+self.opt.unary*free))/mx.sum(weights)
        reg=sum(mx.mean(x*x) for x in p.values())/len(p)
        loss=data+self.opt.l2*reg
        if getattr(self.opt,"hidden_loss",0.):
            from final_hidden import align_hidden
            loss=loss+self.opt.hidden_loss*align_hidden(self,latent,label,weights)
        if getattr(self.opt,"dense_loss",0.):
            # This is a training-only, restricted FP16 readout. Values are
            # never substituted for original teacher logits or greedy labels.
            teacher=self.unary(label["future_hidden"].astype(self.dtype),ids)
            tau=float(self.opt.tau)
            q=mx.stop_gradient(mx.softmax(teacher/tau,axis=-1))
            logits=joint/tau
            kde=mx.logsumexp(logits,axis=-1)-mx.sum(q*logits,axis=-1)
            loss=loss+self.opt.dense_loss*tau**2*mx.sum(kde*weights)/mx.sum(weights)
        # Diagnostic teacher-forced metrics are not a speed prediction.
        hit=mx.argmax(joint,axis=-1)==truth[:,:,0]
        hits=valid*hit
        counts=mx.sum(valid,axis=0)
        metric=mx.stack([counts,mx.sum(hits,axis=0),mx.sum(valid*cond,axis=0),
                        mx.sum(valid*free,axis=0)],axis=1)
        if getattr(self.opt,"tree_loss",0.) or getattr(self.opt,"cover_loss",0.):
            from tree_loss import objective as train_tree
            penalty,paths=train_tree(self,hp,unary,label,weights)
            metric=mx.concatenate([metric,paths],axis=1)
            loss=loss+penalty
        if getattr(self.opt,"pass_loss",0.):
            from pass_schedule import penalty as work_penalty
            loss=loss+self.opt.pass_loss*work_penalty(self,hp,unary,label)
        if "curriculum_train" in label:
            from draft_curriculum import objective as hints
            extra,diag=hints(self,p,visible,label,y,hp,unary,joint,weights,cond,free)
            metric=mx.concatenate([metric,diag],axis=1)
            loss=loss+extra
        return loss,mx.stop_gradient(metric)
