"""Logical Megatron-style TP/PP checkpoint for the standard Qwen3 dense block."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Shape:
    layers: int
    width: int
    heads: int
    groups: int
    dim: int
    ffn: int

    @property
    def config(self):
        from types import SimpleNamespace
        return SimpleNamespace(num_attention_heads=self.heads,num_key_value_heads=self.groups,head_dim=self.dim)

    @classmethod
    def from_config(cls, cfg):
        if cfg.model_type != "qwen3" or cfg.attention_bias or cfg.tie_word_embeddings:
            raise ValueError("this example requires dense Qwen3, no QKV bias, independent output head")
        return cls(cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads,
                   cfg.num_key_value_heads, cfg.head_dim, cfg.intermediate_size)


def partition_checkpoint(state, shape, tp, stage_layers, layout=None):
    """Model checkpoint writer; in particular FC1 packs gate and up on EACH rank."""
    order = [g for stage in stage_layers for g in stage]
    if sorted(order) != list(range(shape.layers)) or tp < 1 or shape.groups % tp or shape.ffn % tp:
        raise ValueError("invalid stage ownership or actor TP")
    if shape.heads % shape.groups:
        raise ValueError("expected integral GQA groups")
    shards = {}
    for stage, layers in enumerate(stage_layers):
        for local, global_layer in enumerate(layers):
            prefix = f"model.layers.{global_layer}."
            def get(key):
                return state[prefix + key + ".weight"].detach()
            q, k, v = [get("self_attn." + tag + "_proj") for tag in ("q","k","v")]
            if layout is not None:
                qkv_parts=layout.pack_ranks(q,k,v,shape.config,tp)
            else:
                blocks = [x.reshape(shape.groups, -1, shape.dim, shape.width) for x in (q,k,v)]
                qkv_parts = torch.cat(blocks, dim=1).reshape(-1,shape.width).chunk(tp)
            gate, up = get("mlp.gate_proj").chunk(tp), get("mlp.up_proj").chunk(tp)
            for rank in range(tp):
                shards[stage,local,rank] = {
                    "qkv": qkv_parts[rank].clone(),
                    "fc1": torch.cat((gate[rank],up[rank])),
                    "proj": get("self_attn.o_proj").chunk(tp,dim=1)[rank].clone(),
                    "fc2": get("mlp.down_proj").chunk(tp,dim=1)[rank].clone(),
                    "input_norm": get("input_layernorm").clone(),
                    "post_norm": get("post_attention_layernorm").clone(),
                    "q_norm": get("self_attn.q_norm").clone(),
                    "k_norm": get("self_attn.k_norm").clone(),
                }
    edges = {k:state[k].detach().clone() for k in ("model.embed_tokens.weight","model.norm.weight","lm_head.weight")}
    return edges, shards


def export_named(shards, edges, shape, tp, stage_layers, layout=None):
    """Export one global layer at a time. Replica disagreements are actionable errors."""
    yield from edges.items()
    expected = {(s,i,r) for s,layers in enumerate(stage_layers) for i in range(len(layers)) for r in range(tp)}
    if set(shards) != expected:
        raise ValueError("missing or extra PP/TP shard")
    for stage,layers in enumerate(stage_layers):
        for local,global_layer in enumerate(layers):
            ranks=[shards[stage,local,r] for r in range(tp)]
            prefix=f"model.layers.{global_layer}."
            def emit(key,tensor):
                return prefix+key+".weight",tensor
            for src,dst in (("input_norm","input_layernorm"),("post_norm","post_attention_layernorm"),
                            ("q_norm","self_attn.q_norm"),("k_norm","self_attn.k_norm")):
                weight=ranks[0][src]
                if any(not torch.equal(other[src],weight) for other in ranks[1:]):
                    raise ValueError(f"replicated parameter differs: layer={global_layer} key={src}")
                yield emit(dst,weight)
            parts=[r["qkv"] for r in ranks]
            if layout is None:
                q_per_group=shape.heads//shape.groups
                blocks=torch.cat(parts).view(shape.groups,q_per_group+2,shape.dim,shape.width)
                logical=[part.reshape(-1,shape.width) for part in blocks.split([q_per_group,1,1],dim=1)]
            else:
                logical=layout.unpack_ranks(parts,shape.config)
            for tag,weight in zip(("q","k","v"),logical):
                yield emit("self_attn."+tag+"_proj",weight)
            # Splitting AFTER concatenating ranks silently interleaves gate/up.
            halves=[r["fc1"].chunk(2) for r in ranks]
            for i,name in enumerate(("gate_proj","up_proj")):
                yield emit("mlp."+name,torch.cat([pair[i] for pair in halves]))
            yield emit("mlp.down_proj",torch.cat([r["fc2"] for r in ranks],dim=1))
            yield emit("self_attn.o_proj",torch.cat([r["proj"] for r in ranks],dim=1))

