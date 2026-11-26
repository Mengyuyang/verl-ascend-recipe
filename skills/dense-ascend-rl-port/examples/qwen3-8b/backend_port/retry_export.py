"""Replay a failure-driven export repair loop against trusted verl c9787146 source."""
import argparse
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REL = Path("verl/models/mcore")
STAGES = {"registry": "registry.py", "qk_norm": "weight_converter.py"}


def experiment(tree, focus):
    import torch
    from check_historical import converter

    hf = SimpleNamespace(architectures=["Qwen3ForCausalLM"])
    dense = converter(tree / REL / "weight_converter.py")
    if focus != "qk_norm":
        # Use the historical registry function with its distributed config constructor stubbed.
        path = tree / REL / "registry.py"
        fn = next(n for n in ast.parse(path.read_bytes()).body
                  if isinstance(n, ast.FunctionDef) and n.name == "get_mcore_weight_converter")
        scope = dict(PretrainedConfig=object, torch=torch, McoreToHFWeightConverterDense=type(dense),
                     McoreToHFWeightConverterQwen2Moe=object, hf_to_mcore_config=lambda *_: None)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
        dense = scope[fn.name](hf, torch.float32)
        if focus == "registry":
            return
    for tag in ("q", "k"):
        weights = torch.tensor([1., -2., 3.])
        names, values = dense.convert_param(f"decoder.layers.3.self_attention.{tag}_layernorm.weight", [weights])
        if names != [f"model.layers.3.self_attn.{tag}_norm.weight"] or not torch.equal(values[0], weights):
            raise AssertionError(f"wrong key or tensor for {tag}_norm")


def identify(stderr):
    for line in reversed(stderr.splitlines()):
        if line.startswith("ValueError: Model architectures Qwen3ForCausalLM weight converter are not supported"):
            return "registry", line
        if line.startswith("NotImplementedError: Unsupported parameter name: decoder.layers.3.self_attention.q_layernorm.weight"):
            return "qk_norm", line
    raise RuntimeError(stderr)


def launch(tree, focus):
    return subprocess.run([sys.executable, str(Path(__file__).resolve()), str(tree), "--probe", focus],
                          capture_output=True, text=True, timeout=90)


def repair_loop(source, candidate):
    for filename in STAGES.values():
        dest = candidate / REL / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / REL / filename, dest)
    events = []
    handled = set()
    while True:
        result = launch(candidate, "all")
        if result.returncode == 0:
            events.append(dict(experiment=len(handled)+1, result="passed", verified=["q_norm", "k_norm"]))
            return events
        stage, error = identify(result.stderr)
        if stage in handled:
            raise RuntimeError("Identical failure after repair: " + error)
        filename = (REL / STAGES[stage]).as_posix()
        command = ["git", "apply", "--include=" + filename]
        patch = str(HERE / "verl-dense.patch")
        subprocess.run(command + ["--check", patch], cwd=candidate, check=True)
        subprocess.run(command + [patch], cwd=candidate, check=True)
        check = launch(candidate, stage)
        if check.returncode:
            raise RuntimeError("Focused check failed; experiment not relaunched. " + check.stderr)
        handled.add(stage)
        events.append(dict(experiment=len(handled), result="failed", error=error, modified=filename,
                           focused_check="passed", action="relaunch_same_export"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--probe", choices=["all", *STAGES], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe:
        experiment(args.source, args.probe)
    else:
        with tempfile.TemporaryDirectory() as work:
            events = repair_loop(args.source.resolve(), Path(work))
        report = json.dumps(dict(scope="CPU historical verl export; prepared repairs; distributed config stubbed",
                                 events=events), indent=2)
        if args.out:
            args.out.write_text(report + "\n", encoding="utf-8")
        print(report)

