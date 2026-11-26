"""Run trusted verl checkout conversion code without initializing distributed devices."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch


def import_layout(tree):
    path=tree/"verl/models/mcore/qwen3_qkv.py"
    spec=importlib.util.spec_from_file_location("candidate_qwen3_qkv",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def converter(path):
    # Only execute these two original class definitions. Their external config imports
    # are annotations; convert_param receives normal PyTorch tensors.
    data=path.read_bytes()
    nodes=[n for n in ast.parse(data).body if isinstance(n,ast.ClassDef) and n.name in
           ("McoreToHFWeightConverterBase","McoreToHFWeightConverterDense")]
    scope={"torch":torch,"PretrainedConfig":object,"TransformerConfig":object}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),scope)
    return scope["McoreToHFWeightConverterDense"](None,None)


def check(base,patched,community=None):
    rel=Path("verl/models/mcore/weight_converter.py")
    names=["decoder.layers.3.self_attention."+tag+"_layernorm.weight" for tag in ("q","k")]
    weights=[torch.arange(16.),-torch.arange(16.)]
    old,fixed=converter(base/rel),converter(patched/rel)
    failures=[]
    for key,weight in zip(names,weights):
        try:
            old.convert_param(key,[weight])
        except NotImplementedError as exc:
            failures.append(str(exc))
        else:
            raise AssertionError("baseline already supports this parameter")
    def exercise(candidate):
        for key,tag,value in zip(names,("q","k"),weights):
            out,actual=candidate.convert_param(key,[value])
            assert out==[f"model.layers.3.self_attn.{tag}_norm.weight"]
            assert torch.equal(actual[0],value)
    exercise(fixed)
    result=dict(baseline_errors=failures,candidate_qk_names_passed=2)
    if community:
        exercise(converter(community))
        result["community_converter_qk_names_passed"]=2
    layout=import_layout(patched)
    cfg=SimpleNamespace(num_attention_heads=8,num_key_value_heads=2,head_dim=4)
    checks=[]
    for bias in (True,False):
        tail=() if bias else (24,)
        values=[torch.arange(rows*int(torch.Size(tail).numel())).reshape(rows,*tail)+i*10000
                for i,rows in enumerate((32,8,8))]
        logical=[t.reshape(-1,4,*tail) for t in values]
        for tp in (1,2,4,8):
            parts=layout.pack_ranks(*values,cfg,tp)
            for rank,part in enumerate(parts):
                by_group={}
                for q_idx in range(rank*8//tp,(rank+1)*8//tp):
                    by_group.setdefault(q_idx//4,[]).append(logical[0][q_idx])
                expected=torch.cat([torch.cat(qs+[logical[1][g],logical[2][g]]) for g,qs in by_group.items()])
                assert torch.equal(part,expected)
            restored=layout.unpack_ranks(parts,cfg)
            assert all(torch.equal(a,b) for a,b in zip(restored,values))
            checks.append(dict(tp=tp,kind="bias" if bias else "weight",exact=True))
        if not bias:
            broken=layout.pack_ranks(*values,cfg,4)
            broken[1][-1]+=1
            try:layout.unpack_ranks(broken,cfg)
            except ValueError as exc:result["bad_kv_replica"]=str(exc)
            else:raise AssertionError("corrupt replicated KV accepted")
    result["layout_checks"]=checks
    return result


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("baseline",type=Path)
    a.add_argument("candidate",type=Path)
    a.add_argument("--community-converter",type=Path)
    a.add_argument("--out",type=Path)
    args=a.parse_args()
    result=json.dumps(check(args.baseline,args.candidate,args.community_converter),indent=2)
    if args.out:args.out.write_text(result+"\n",encoding="utf8")
    print(result)
