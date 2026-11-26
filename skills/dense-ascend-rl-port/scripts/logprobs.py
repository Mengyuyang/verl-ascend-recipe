"""Measure response-token log probabilities for the same HF checkpoint on two devices."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local Hugging Face checkpoint")
    parser.add_argument("--device", choices=["cpu", "cuda", "npu"], required=True)
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--atol", type=float, help="maximum absolute log-prob delta, in nats")
    args = parser.parse_args()
    if bool(args.reference) != (args.atol is not None):
        parser.error("pass --reference and --atol together")
    if args.atol is not None and not (math.isfinite(args.atol) and args.atol >= 0):
        parser.error("--atol must be finite and nonnegative")
    if args.reference and args.out.resolve() == args.reference.resolve():
        parser.error("choose a different output file for the target measurement")
    if args.device == "npu":
        import torch_npu  # registers the device
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=getattr(torch, args.dtype),
        attn_implementation="eager",
    ).eval().to(args.device)
    # Tokenize each segment independently so the response boundary is unambiguous.
    cases = []
    with torch.inference_mode():
        for prompt, response in [("2 + 3 =", " 5"), ("Count after three:", " four, five.")]:
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            suffix = tokenizer.encode(response, add_special_tokens=False)
            ids = torch.tensor([prefix + suffix], device=args.device)
            logits = model(ids, use_cache=False).logits[0, len(prefix)-1:-1].float()
            values = logits.log_softmax(-1).gather(1, ids[0, len(prefix):, None]).flatten()
            cases.append(dict(ids=prefix + suffix, response_start=len(prefix), logp=values.tolist()))
    result = dict(architecture=type(model).__name__, parameters=sum(p.numel() for p in model.parameters()),
                  config_sha256=hashlib.sha256((args.model/"config.json").read_bytes()).hexdigest(),
                  torch=str(torch.__version__), device=args.device, dtype=args.dtype, cases=cases)
    if args.reference:
        ref = json.loads(args.reference.read_text(encoding="utf-8"))
        keys = ("architecture", "parameters", "config_sha256", "dtype")
        if any(result[k] != ref[k] for k in keys) or len(cases) != len(ref["cases"]):
            raise ValueError("incompatible reference metadata")
        errors = []
        for a, b in zip(cases, ref["cases"]):
            if (a["ids"], a["response_start"]) != (b["ids"], b["response_start"]):
                raise ValueError("different token IDs or response boundary")
            if len(a["logp"]) != len(b["logp"]):
                raise ValueError("different number of response tokens")
            errors.extend(abs(x-y) for x, y in zip(a["logp"], b["logp"]))
        result.update(max_abs_error=max(errors), atol=args.atol, passed=all(e <= args.atol for e in errors))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    if result.get("passed") is False:
        raise SystemExit("token log-prob discrepancy exceeds tolerance")


if __name__ == "__main__":
    main()
