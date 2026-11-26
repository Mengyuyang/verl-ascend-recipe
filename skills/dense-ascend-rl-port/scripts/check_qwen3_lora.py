"""Read the Qwen3 class declarations expected by the v0.7.3 LoRA interface."""
import argparse
import ast
import json
from pathlib import Path

def check(path):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    model = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == "Qwen3ForCausalLM")
    fields = {}
    for stmt in model.body:
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            target = stmt.target if isinstance(stmt, ast.AnnAssign) else stmt.targets[0]
            if isinstance(target, ast.Name) and target.id in (
                    "embedding_modules", "embedding_padding_modules", "supported_lora_modules"):
                fields[target.id] = ast.literal_eval(stmt.value)
    expected = {"embedding_modules": {}, "embedding_padding_modules": [],
                "supported_lora_modules": ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]}
    return {"scope": "Qwen3 v0.7.3 LoRA class declarations", "found": fields,
            "missing": [key for key in expected if key not in fields],
            "matches_upstream_fix": fields == expected}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    result = check(parser.parse_args().source)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["matches_upstream_fix"] else 1)

