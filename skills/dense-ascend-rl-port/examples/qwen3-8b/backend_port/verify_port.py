"""Replay one HF actor update, logical TP/PP conversion and rollout generation change."""
import argparse
import json
from itertools import islice
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from rollout_backend import RolloutGroup
from training_bridge import Shape, export_named, partition_checkpoint


def batches(iterator, size):
    stream=iter(iterator)
    while True:
        chunk=list(islice(stream,size))
        if not chunk:
            return
        yield chunk


def maxerr(a,b):
    return float((a.detach()-b.detach()).abs().max())


def grpo(actor, tokens):
    # Adjacent rows share a prompt; response IDs are fixed for deterministic correctness testing.
    group_rewards=torch.tensor([[1.,0.],[0.,1.]])
    advantage=(group_rewards-group_rewards.mean(1,keepdim=True))/group_rewards.std(1,keepdim=True,unbiased=False)
    logits=actor(tokens,use_cache=False).logits[:,2:-1]
    lp=logits.log_softmax(-1).gather(-1,tokens[:,3:,None]).squeeze(-1)
    ratio=(lp-lp.detach()).exp()
    adv=advantage.reshape(-1,1)
    loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
    optimizer=torch.optim.SGD(actor.parameters(),lr=.025)
    optimizer.zero_grad()
    loss.backward()
    g=torch.nn.utils.clip_grad_norm_(actor.parameters(),1.)
    optimizer.step()
    assert torch.isfinite(g) and g>0
    return float(g)


def run(verl_tree=None):
    from check_historical import import_layout
    layout=import_layout(verl_tree) if verl_tree else None
    torch.set_num_threads(1)
    torch.manual_seed(137)
    cfg=Qwen3Config(vocab_size=89,hidden_size=96,intermediate_size=144,num_hidden_layers=4,
                    num_attention_heads=8,num_key_value_heads=2,head_dim=16,max_position_embeddings=128,
                    tie_word_embeddings=False,attention_dropout=0.0,rope_theta=1_000_000.)
    cfg._attn_implementation="eager"
    actor=Qwen3ForCausalLM(cfg).eval()
    # Otherwise all-one RMS scales make swapped or missing q/k_norm difficult to detect.
    with torch.no_grad():
        for layer in actor.model.layers:
            layer.self_attn.q_norm.weight.uniform_(.65,1.35)
            layer.self_attn.k_norm.weight.uniform_(.65,1.35)
    tokens=torch.tensor([[1,2,3,4,5],[1,2,3,7,8],[1,7,2,4,3],[1,7,2,6,5]])
    stages=[[0,2],[1,3]]
    shape=Shape.from_config(cfg)
    group=RolloutGroup(cfg,4,2,{k:(v.shape,v.dtype) for k,v in actor.state_dict().items()})

    def dump():
        edges,shards=partition_checkpoint(actor.state_dict(),shape,2,stages,layout)
        return dict(export_named(shards,edges,shape,2,stages,layout)),shards

    baseline,initial_shards=dump()
    def check_roundtrip(state):
        expected=actor.state_dict()
        assert state.keys()==expected.keys()
        for k,value in state.items():
            if not torch.equal(value,expected[k]):
                raise AssertionError(k)

    check_roundtrip(baseline)
    def hf():return actor(tokens,use_cache=False).logits.detach()
    v0=hf()
    group.publish(0,batches(baseline.items(),5))
    version,pinned=group.acquire()
    assert version==0
    before,past=pinned[0].logits(tokens[:,:3])
    initial_error=maxerr(before,v0[:,:3])
    # A plausible gate/up reconstruction error preserves every matrix size.
    broken=dict(baseline)
    cat=torch.cat([initial_shards[0,0,r]["fc1"] for r in range(2)])
    broken["model.layers.0.mlp.gate_proj.weight"],broken["model.layers.0.mlp.up_proj.weight"]=cat.chunk(2)
    faulty=RolloutGroup(cfg,4,1,group.schema)
    faulty.publish(0,[broken.items()])
    faulty_logits,_=faulty.acquire()[1][0].logits(tokens)
    wrong_fc1=maxerr(faulty_logits,v0)
    assert wrong_fc1>1e-3

    norm=grpo(actor,tokens)
    updated,_=dump()
    check_roundtrip(updated)
    v1=hf()
    changed=sum(not torch.equal(baseline[k],v) for k,v in updated.items())
    assert changed and maxerr(v0,v1)>1e-3
    missing="model.layers.3.self_attn.k_norm.weight"
    try:
        group.publish(1,batches(((k,v) for k,v in updated.items() if k!=missing),5))
    except ValueError as err:
        failure=str(err)
        assert missing in failure
    else:
        raise AssertionError("incomplete update was published")
    assert group.acquire()[0]==0
    # Retry delivery with a different bucket ordering.
    group.publish(1,batches(reversed(list(updated.items())),3))
    version,replicas=group.acquire()
    assert version==1
    errors=[]
    for snapshot in replicas:
        out,_=snapshot.logits(tokens)
        _,kv=snapshot.logits(tokens[:,:3])
        # Sequential decode, including a second append to the same generation.
        middle,kv=snapshot.logits(tokens[:,3:4],kv)
        end,_=snapshot.logits(tokens[:,4:],kv)
        errors.extend([maxerr(out,v1),maxerr(middle,v1[:,3:4]),maxerr(end,v1[:,4:])])
    old_tail,_=pinned[0].logits(tokens[:,3:],past)
    pinned_error=maxerr(old_tail,v0[:,3:])
    assert max([initial_error,pinned_error,*errors])<2e-5
    return dict(scope="CPU FP32, random reduced Qwen3 with real Transformers forward/backward",
                layout_source="applied verl patch" if layout else "standalone CPU reference",
                torch=str(torch.__version__),train_tp=2,logical_pp_stages=stages,
                rollout_tp=4,kv_heads=2,replicas=len(replicas),tensors_verified_per_version=len(updated),
                roundtrip_versions=2,grad_norm=norm,updated_tensors=changed,wrong_fc1_max_logit_error=wrong_fc1,
                incomplete_error=failure,version_after_rejected_update=0,
                old_inflight_decode_error=pinned_error,v0_prefill_error=initial_error,
                v0_v1_max_logit_change=maxerr(v0,v1),v1_full_and_cached_max_logit_error=max(errors))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    p.add_argument("--verl-tree",type=Path,help="checkout with the supplied patch applied")
    a=p.parse_args()
    result=json.dumps(run(a.verl_tree),indent=2,allow_nan=False)
    if a.out:a.out.write_text(result+"\n",encoding="utf8")
    print(result)
