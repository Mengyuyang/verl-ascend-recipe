"""Probe the packed-weight dispatch of PR 903 on CPU, with instrumented rank-local loaders."""
import __future__
import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch


def run(path):
    data=path.read_bytes().replace(b"\r\n",b"\n")
    blob=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
    if blob!="059601892490d3b77a19092870236738b3194c25":
        raise ValueError("expected the Qwen3 model file from the reviewed upstream diff")
    model=next(n for n in ast.parse(data).body if isinstance(n,ast.ClassDef) and n.name=="Qwen3Model")
    method=next(n for n in model.body if isinstance(n,ast.FunctionDef) and n.name=="load_weights")
    def direct(param,weight):
        param.copy_(weight)
    scope=dict(default_weight_loader=direct,maybe_remap_kv_scale_name=lambda name,params:name,
               is_pp_missing_parameter=lambda name,runner:not name.startswith(runner.prefix))
    exec(compile(ast.Module([method],[]),str(path),"exec",flags=__future__.annotations.compiler_flag),scope)
    keys=["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","mlp.gate_proj","mlp.up_proj",
          "self_attn.q_norm","self_attn.k_norm"]
    weights={f"layers.{l}.{key}.weight":torch.full((2,3),10*l+i+1.) for l in range(2) for i,key in enumerate(keys)}
    total_events=0
    for layer in range(2):
        prefix=f"layers.{layer}."
        storage={}
        calls=[]
        def packed(name,ids):
            # Model a packed parameter whose real vLLM weight_loader receives a shard id.
            dest=torch.zeros(len(ids),2,3)
            def load(param,weight,shard):
                param[ids.index(shard)].copy_(weight)
                calls.append(shard)
            dest.weight_loader=load
            storage[prefix+name+".weight"]=dest
            return dest
        qkv=packed("self_attn.qkv_proj",["q","k","v"])
        mlp=packed("mlp.gate_up_proj",[0,1])
        for tag in ("q","k"):
            storage[prefix+"self_attn."+tag+"_norm.weight"]=torch.zeros(2,3)
        runner=SimpleNamespace(prefix=prefix,quant_config=None,named_parameters=lambda remove_duplicate:storage.items())
        loaded=scope["load_weights"](runner,reversed(list(weights.items())))
        assert loaded==set(storage)
        for i,key in enumerate(keys):
            actual=qkv[i] if i<3 else mlp[i-3] if i<5 else storage[prefix+key+".weight"]
            assert torch.equal(actual,weights[prefix+key+".weight"]),key
        assert len(calls)==5
        total_events+=len(calls)
    return dict(upstream_blob=blob,pp_ownership_cases=2,packed_shard_calls=total_events,
                directly_loaded_norms=4,scope="upstream Python loader; injected CPU storage and PP predicates")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("qwen3_py",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    result=json.dumps(run(a.qwen3_py),indent=2)
    if a.out:a.out.write_text(result+"\n",encoding="utf8")
    print(result)
