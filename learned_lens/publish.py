"""Explicitly upload only the trained adapter to a private HF model repo."""
import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi

p = argparse.ArgumentParser()
p.add_argument("repository", help="Your HF username/repository")
args = p.parse_args()
weights = Path(".leaderboard/learned/adapter.safetensors")
name = "adapter-" + hashlib.sha256(weights.read_bytes()).hexdigest()[:16] + ".safetensors"
api = HfApi()
api.create_repo(args.repository, private=True, exist_ok=True)
api.upload_file(path_or_fileobj=str(weights), path_in_repo=name, repo_id=args.repository)
Path(__file__).with_name("entry").joinpath("weights.json").write_text(
    json.dumps(dict(repository=args.repository, filename=name)))
