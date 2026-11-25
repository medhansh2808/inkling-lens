"""Download only Inkling's public vocabulary matrix for offline training."""
import json
import struct
from pathlib import Path
from huggingface_hub import HfFileSystem, HfApi, hf_hub_download

repo = "thinkingmachines/Inkling-2-Mini"
rev = HfApi().model_info(repo).sha
index = json.loads(Path(hf_hub_download(repo, "model.safetensors.index.json", revision=rev)).read_text())
key = "model.llm.unembed.weight"
shard = index["weight_map"][key]
out = Path(".leaderboard/learned/head.safetensors")
out.parent.mkdir(parents=True, exist_ok=True)
from safetensors import safe_open
if out.exists():
    with safe_open(out, framework="pt") as f:
        assert f.get_slice("weight").get_shape()[1] == 2304
    raise SystemExit("Vocabulary matrix already present")
with HfFileSystem().open(f"{repo}@{rev}/{shard}", "rb", block_size=8<<20) as src:
    size, = struct.unpack("<Q", src.read(8))
    spec = json.loads(src.read(size))[key]
    lo, hi = spec["data_offsets"]
    assert spec["dtype"] in ("BF16", "F16", "F32") and spec["shape"][1] == 2304, spec
    header = json.dumps({"weight": {**spec, "data_offsets":[0, hi-lo]}}).encode()
    header += b" " * (-len(header) % 8)
    src.seek(8+size+lo)
    tmp = out.with_suffix(".part")
    with tmp.open("wb") as dst:
        dst.write(struct.pack("<Q", len(header)) + header)
        remaining = hi-lo
        while remaining:
            data = src.read(min(8<<20, remaining))
            if not data:
                raise EOFError("Short vocabulary matrix download")
            dst.write(data)
            remaining -= len(data)
    tmp.replace(out)
print(out, spec["shape"], rev)
