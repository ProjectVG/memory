"""Gold freezing: SHA-256 manifest of every data file.

python -m memlab.eval.freeze write    # once, before any system is run (committed with the data)
python -m memlab.eval.freeze verify   # the runner calls verify() and refuses to run on mismatch
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data"
MANIFEST = ROOT / "MANIFEST.json"

def _files():
    return sorted(p for p in ROOT.rglob("*") if p.is_file() and p.name != "MANIFEST.json")

def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write():
    files = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in _files()}
    total = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in files.items()).encode()).hexdigest()
    MANIFEST.write_text(json.dumps({"version": "K-COMPANION v1", "total": total, "files": files}, indent=1), encoding="utf-8")
    return total

class GoldChanged(RuntimeError):
    pass

def verify() -> str:
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    now = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in _files()}
    bad = sorted(k for k in set(m["files"]) | set(now) if m["files"].get(k) != now.get(k))
    if bad:
        raise GoldChanged(f"data differs from frozen manifest: {bad[:5]} ... ({len(bad)} files). "
                          "Changing gold after results requires a new dataset version (v2) with a written reason.")
    return m["total"]

if __name__ == "__main__":
    print(write() if sys.argv[1:] == ["write"] else verify())
