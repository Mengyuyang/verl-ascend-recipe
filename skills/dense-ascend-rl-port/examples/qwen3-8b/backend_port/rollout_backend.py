"""CPU reference rollout. Ranks execute sequentially; summation models TP all-reduce."""
from threading import Lock

import torch
from torch.nn import functional as F


def norm(x, scale, eps):
    return F.rms_norm(x,(x.shape[-1],),scale,eps)


def rotate(x, position, theta):
    d=x.shape[-1]
    inv=theta**(-torch.arange(0,d,2,dtype=torch.float32)/d)
    phase=torch.outer(position.float(),inv)
    angles=torch.cat((phase,phase),dim=-1)
    first,second=x.chunk(2,dim=-1)
    return x*angles.cos()[None,None]+torch.cat((-second,first),dim=-1)*angles.sin()[None,None]


class PackedLayer:
    def __init__(self, state, prefix, cfg, tp):
        h,kv,d=cfg.num_attention_heads,cfg.num_key_value_heads,cfg.head_dim
        if h%tp or h%kv or cfg.intermediate_size%tp or (kv%tp and tp%kv):
            raise ValueError("unsupported rollout TP/heads combination")
        self.qheads=h//tp
        self.kvheads=max(1,kv//tp)
        self.dim=d
        self.eps=cfg.rms_norm_eps
        self.theta=cfg.rope_theta
        def get(key):
            return state[prefix+key+".weight"]
        self.qnorm,self.knorm=get("self_attn.q_norm"),get("self_attn.k_norm")
        self.input_norm,self.post_norm=get("input_layernorm"),get("post_attention_layernorm")
        q,k,v=[get("self_attn."+tag+"_proj") for tag in ("q","k","v")]
        self.ranks=[]
        for rank in range(tp):
            # Groups can span several query ranks. KV must be replicated in that case.
            first=(rank*self.qheads)//(h//kv)
            rows=slice(first*d,(first+self.kvheads)*d)
            packed=torch.cat([q.chunk(tp)[rank],k[rows],v[rows]])
            fc1=torch.cat([get("mlp.gate_proj").chunk(tp)[rank],get("mlp.up_proj").chunk(tp)[rank]])
            self.ranks.append((packed,get("self_attn.o_proj").chunk(tp,dim=1)[rank],
                               fc1,get("mlp.down_proj").chunk(tp,dim=1)[rank]))

    def forward(self, hidden, position, past):
        x=norm(hidden,self.input_norm,self.eps)
        attention=[]
        next_cache=[]
        for r,(qkv,out,_,_) in enumerate(self.ranks):
            q,k,v=F.linear(x,qkv).split([self.qheads*self.dim,self.kvheads*self.dim,self.kvheads*self.dim],-1)
            def heads(t):
                return t.reshape(*t.shape[:2],-1,self.dim).transpose(1,2)
            q=rotate(norm(heads(q),self.qnorm,self.eps),position,self.theta)
            k=rotate(norm(heads(k),self.knorm,self.eps),position,self.theta)
            v=heads(v)
            if past is not None:
                k=torch.cat((past[r][0],k),dim=2)
                v=torch.cat((past[r][1],v),dim=2)
            next_cache.append((k,v))
            repeats=self.qheads//self.kvheads
            scores=q@k.repeat_interleave(repeats,dim=1).transpose(-1,-2)*self.dim**-0.5
            future=torch.arange(k.shape[2])[None,:]>position[:,None]
            probs=scores.masked_fill(future,float("-inf")).softmax(-1)
            context=probs@v.repeat_interleave(repeats,dim=1)
            attention.append(F.linear(context.transpose(1,2).reshape(*x.shape[:2],-1),out))
        residual=hidden+torch.stack(attention).sum(0)
        x=norm(residual,self.post_norm,self.eps)
        parts=[]
        for _,_,fc1,fc2 in self.ranks:
            gate,up=F.linear(x,fc1).chunk(2,dim=-1)
            parts.append(F.linear(F.silu(gate)*up,fc2))
        return residual+torch.stack(parts).sum(0),next_cache


class Snapshot:
    def __init__(self,state,cfg,tp):
        self.embedding=state["model.embed_tokens.weight"]
        self.norm=state["model.norm.weight"]
        self.head=state["lm_head.weight"]
        self.eps=cfg.rms_norm_eps
        self.layers=[PackedLayer(state,f"model.layers.{i}.",cfg,tp) for i in range(cfg.num_hidden_layers)]

    @torch.no_grad()
    def logits(self, ids, cache=None):
        start=0 if cache is None else cache[0][0][0].shape[2]
        pos=torch.arange(start,start+ids.shape[1])
        x=F.embedding(ids,self.embedding)
        updated=[]
        for i,layer in enumerate(self.layers):
            x,kv=layer.forward(x,pos,None if cache is None else cache[i])
            updated.append(kv)
        return F.linear(norm(x,self.norm,self.eps),self.head),updated


class RolloutGroup:
    """Build in staging. Pin the returned generation to each request and its KV cache."""
    def __init__(self,cfg,tp,replicas,schema):
        self.cfg,self.tp,self.replicas,self.schema=cfg,tp,replicas,schema
        self.lock=Lock()
        self.version=-1
        self.snapshots=()

    def acquire(self):
        with self.lock:
            if not self.snapshots:
                raise RuntimeError("no complete generation")
            return self.version,self.snapshots

    def publish(self,version,buckets):
        with self.lock:
            previous=self.version
        if version!=previous+1:
            raise ValueError("out-of-order policy version")
        weights={}
        for bucket in buckets:
            for key,value in bucket:
                if key in weights or key not in self.schema:
                    raise ValueError(f"duplicate or unexpected parameter: {key}")
                if (value.shape,value.dtype)!=self.schema[key]:
                    raise ValueError(f"invalid tensor: {key}")
                weights[key]=value.detach().clone()
        missing=self.schema.keys()-weights.keys()
        if missing:
            raise ValueError(f"incomplete update: {sorted(missing)[0]}")
        snapshots=tuple(Snapshot(weights,self.cfg,self.tp) for _ in range(self.replicas))
        with self.lock:
            if self.version!=previous:
                raise RuntimeError("another writer already published this generation")
            self.version,self.snapshots=version,snapshots

