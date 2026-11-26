"""Executable CPU fault fixtures. No production backend is patched by this script."""
import argparse
import json
from collections import defaultdict

import torch
from torch.nn import functional as F


class CheckFailed(Exception):
    """Expected semantic or dispatch failure in a deliberately faulty adapter."""


def qkv(fixed):
    # One integer label per weight row; columns do not influence head ordering.
    q = torch.arange(4096)
    k = torch.arange(4096, 5120)
    v = torch.arange(5120, 6144)
    if fixed:
        grouped = [w.reshape(8, -1) for w in (q, k, v)]
        output = torch.cat(grouped, dim=1).flatten()
    else:
        output = torch.cat([q, k, v])
    # Independent oracle: map each target row back to one of the three HF tensors.
    rows = torch.arange(6144)
    group, offset = rows // 768, rows % 768
    reference = torch.where(offset < 512, group * 512 + offset,
                torch.where(offset < 640, 4096 + group*128 + offset-512,
                            5120 + group*128 + offset-640))
    mismatch = torch.nonzero(output != reference).flatten()
    if len(mismatch):
        row = int(mismatch[0])
        raise CheckFailed(f"QKV row {row}: expected HF row id {reference[row].item()}, got {output[row].item()}")
    return dict(rows=output.numel(), exact_tp_slices=sum(torch.equal(a,b) for a,b in
                zip(output.chunk(4), reference.chunk(4))))


def norm(fixed):
    # Model a CUDA-only registry. Both the fallback and the oracle execute on CPU.
    registry = {"cuda": F.rms_norm}
    if fixed:
        def fallback(x, shape, weight, eps):
            v = x.float()
            return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight
        registry["npu"] = fallback
    if "npu" not in registry:
        raise CheckFailed("NotImplementedError: no Q/K RMSNorm implementation registered for npu")
    gen = torch.Generator().manual_seed(17)
    checked = 0
    peak = 0.
    for heads in (8,32):
        for length in (1,7):
            x = torch.randn(1,length,heads,128,generator=gen,requires_grad=True)
            w = torch.randn(128,generator=gen,requires_grad=True)
            upstream = torch.randn(x.shape,generator=gen)
            a = registry["npu"](x,(128,),w,1e-6)
            b = F.rms_norm(x,(128,),w,1e-6)
            for observed, expected in zip((a,*torch.autograd.grad(a,(x,w),upstream)),
                                          (b,*torch.autograd.grad(b,(x,w),upstream))):
                peak=max(peak,float((observed-expected).detach().abs().max()))
                if not torch.allclose(observed,expected,rtol=1e-5,atol=1e-5):
                    raise CheckFailed("RMSNorm forward or backward differs from CPU oracle")
                checked+=1
    return dict(quantities=checked,max_abs_error=peak,dtype="float32")


def rope(fixed):
    # Sentinel fallback of 1 is intentional; this fixture only verifies field transfer.
    def convert(config):
        if config.get("rope_type","default") != "yarn":
            return {}
        value = config.get("mscale_all_dim")
        return {"mscale_all_dim": (1. if value is None else value) if fixed else (value or 1.)}
    cases = [({},{}), ({"rope_type":"yarn"},{"mscale_all_dim":1.}),
             ({"rope_type":"yarn","mscale_all_dim":0.},{"mscale_all_dim":0.}),
             ({"rope_type":"yarn","mscale_all_dim":0.5},{"mscale_all_dim":0.5})]
    for config,expected in cases:
        out=convert(config)
        if out!=expected:
            raise CheckFailed(f"provider.mscale_all_dim: expected {expected['mscale_all_dim']}, got {out['mscale_all_dim']}")
    return dict(config_cases=len(cases),explicit_zero=convert(cases[2][0])["mscale_all_dim"])


def cache(fixed):
    masks = [[0,0,1,1,1],[1,1,1,1,1]]
    block_size=4
    traces=[]
    for mask in masks:
        length=sum(mask)
        for i in range(3):
            pos=(length if fixed else len(mask)) + i
            # Oracle: re-run the unpadded token sequence with no cache.
            expected=len([1 for token in mask if token] + [1]*(i+1))-1
            if pos!=expected:
                raise CheckFailed(f"decode position: expected {expected}, got {pos} (padded width {len(mask)})")
            traces.append([pos,pos//block_size,pos%block_size])
    return dict(positions=[row[0] for row in traces], block_size=block_size)


def grpo(fixed):
    # Two prompts, 2 sampled replies each, gathered in a different order from generation.
    batch=[('A',0,1.),('B',0,1.),('A',1,0.),('B',1,0.)]
    groups=defaultdict(list)
    for i,(uid,_,_) in enumerate(batch):
        groups[uid if fixed else i//2].append(i)
    rewards=torch.tensor([r for _,_,r in batch])
    adv=torch.zeros_like(rewards)
    for ids in groups.values():
        r=rewards[ids]
        adv[ids]=(r-r.mean())/(r.std(unbiased=False)+1e-6)
    # Single-token responses, no padding/KL/decay. One clipped policy-gradient step.
    policy=torch.nn.Parameter(torch.zeros(2))
    optim=torch.optim.SGD([policy],lr=0.1)
    actions=torch.tensor([a for _,a,_ in batch])
    logp=policy.log_softmax(0)[actions]
    ratio=(logp-logp.detach()).exp()
    loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
    loss.backward()
    grad=policy.grad.norm().item()
    old=policy.detach().clone()
    optim.step()
    changed=int((policy.detach()!=old).sum())
    active=sum(bool(adv[ids].abs().any()) for ids in groups.values())
    if not (active and grad>0 and changed):
        raise CheckFailed(f"GRPO step: active_groups={active}, grad_norm={grad:g}, changed_parameters={changed}")
    return dict(active_groups=active,grad_norm=grad,changed_parameters=changed)


def sync(fixed):
    v0=torch.tensor([0.,0.])
    v1=torch.tensor([0.4,-0.4])
    replicas=[{"weight":v0.clone(),"version":0} for _ in range(2)]
    for idx,replica in enumerate(replicas):
        if not fixed:replica["version"]=1
        if fixed or idx==0:
            replica["weight"].copy_(v1)
            if fixed:replica["version"]=1
    reference=v1.log_softmax(0)
    for idx,replica in enumerate(replicas):
        actual=replica["weight"].log_softmax(0)
        delta=float((actual-reference).abs().max())
        if replica["version"]!=1 or delta>1e-6:
            raise CheckFailed(f"rollout[{idx}]: published v{replica['version']}, max_logp_error={delta:.6f}")
    return dict(replicas=len(replicas),published_version=1,max_logp_error=0.)


CASES=dict(qkv=qkv,norm=norm,rope=rope,cache=cache,grpo=grpo,sync=sync)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",choices=["all",*CASES],default="all")
    p.add_argument("--mode",choices=["before","after","replay"],default="replay")
    args=p.parse_args()
    phases=["before","after"] if args.mode=="replay" else [args.mode]
    result=[]
    ok=True
    for name,fn in CASES.items():
        if args.case not in ("all",name):continue
        for phase in phases:
            try:
                row=dict(passed=True,result=fn(phase=="after"))
            except CheckFailed as exc:
                row=dict(passed=False,error=str(exc))
            result.append(dict(case=name,phase=phase,**row))
            expected=phase=="after" if args.mode=="replay" else True
            ok=ok and row["passed"]==expected
    print(json.dumps(dict(scope="controlled CPU fixtures",cases=result),indent=2,allow_nan=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
