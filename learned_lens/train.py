"""Fit linear and nonlinear residual adapters to two visits, select by validation macro recall@10."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ROOT = Path(".leaderboard/learned")


def load_data(split, device):
    folder = ROOT / split
    chunks = [torch.load(p, weights_only=True) for p in sorted(folder.glob("*.pt"))]
    x = torch.cat([c["x"] for c in chunks]).float().to(device)
    assert len(x) == int((folder / "count").read_text())
    labels = [torch.tensor(row) for c in chunks for row in c["labels"]]
    labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-1).to(device)
    return x, labels, [f for c in chunks for f in c["family"]]


class Adapter(torch.nn.Module):
    def __init__(self, dim, rank, nonlinear):
        super().__init__()
        self.down = torch.nn.Parameter(torch.randn(2, dim, rank) / dim**0.5)
        self.up = torch.nn.Parameter(torch.zeros(2, rank, dim))
        self.nonlinear = nonlinear

    def forward(self, x):
        z = torch.einsum("bvd,vdr->bvr", x, self.down)
        if self.nonlinear:
            z = F.gelu(z)
        return x + torch.einsum("bvr,vrd->bvd", z, self.up)


def logits(adapter, x, head):
    return (adapter(x).to(head.dtype) @ head.T).float()


@torch.no_grad()
def evaluate(adapter, data, head):
    x, labels, families = data
    hits = []
    for a, b in zip(x.split(12), labels.split(12)):
        ids = logits(adapter, a, head).topk(10).indices
        hits.extend((ids.unsqueeze(-1) == b[:,None,None,:]).flatten(1).any(1).tolist())
    rates = {fam: sum(h for h,f in zip(hits,families) if f == fam)/families.count(fam)
             for fam in sorted(set(families))}
    return sum(rates.values())/len(rates), rates


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rank", type=int, default=32)
    args = p.parse_args()
    device = torch.device(args.device)
    head = load_file(str(ROOT/"head.safetensors"))["weight"][:200058].to(
        device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    train = load_data("train", device)
    val = load_data("validation", device)
    x, labels, _ = train
    out = ROOT / "adapter.safetensors"
    best = -1
    for nonlinear in (False, True):
        torch.manual_seed(17)
        model = Adapter(x.shape[-1], args.rank, nonlinear).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        for epoch in range(args.epochs+1):
            if epoch:
                for idx in torch.randperm(len(x), device=device).split(16):
                    scores = logits(model, x[idx], head)
                    aliases = labels[idx,None,:].expand(-1,2,-1)
                    correct = scores.gather(-1, aliases.clamp_min(0)).masked_fill(aliases < 0, -torch.inf)
                    loss = (scores.logsumexp(-1) - correct.logsumexp(-1)).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                    optimizer.step()
            score, rates = evaluate(model,val,head)
            print(f"nonlinear={nonlinear} epoch={epoch} validation recall@10={rates}",flush=True)
            if score > best:
                best = score
                state = {k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()}
                state["nonlinear"] = torch.tensor([int(nonlinear)])
                tmp = out.with_suffix(".tmp")
                save_file(state,str(tmp)); tmp.replace(out)
    print(f"Selected macro recall@10 {best:.3f}; next evaluate challenge votes on independent prompts.")


if __name__ == "__main__":
    main()
