"""Copy beside a patched backend module. Call record_hit *inside* the changed branch."""
import hashlib
import json
import os
import uuid
from pathlib import Path

_seen = set()
_files = {}


def record_hit(source_file, symbol, role, **facts):
    dest = os.environ.get("PORT_EVIDENCE_DIR")
    if not dest:
        return
    source = Path(source_file).resolve()
    pid = os.getpid()
    rank = os.environ.get("RANK", "unknown")
    key = (pid, source, symbol, role, rank, facts.get("policy_version"))
    if key in _seen:
        return
    if pid not in _files:
        _files[pid] = uuid.uuid4().hex
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    item = dict(rank=rank, role=role, symbol=symbol,
                source=source.name, sha256=digest, facts=facts)
    directory = Path(dest)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{_files[pid]}.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    _seen.add(key)
