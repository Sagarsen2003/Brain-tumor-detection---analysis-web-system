"""Train without looking at the test split. Run evaluate.py after training."""
import argparse
import hashlib
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from imaging import ROOT, MODELS, SIZE, normalized
from networks import ScanNet, objective


def augment(x, y):
    # The same affine transform must be applied to the mask and its image.
    rand = torch.rand((len(x), 6), device=x.device) - 0.5
    angle, scale = rand[:, 0] * 0.30, 1 + rand[:, 1] * 0.18
    co, si = angle.cos() * scale, angle.sin() * scale
    flip = rand[:, 2].sign()
    transform = torch.stack([co * flip, -si, 0.1 * rand[:, 3],
                             si * flip, co, 0.1 * rand[:, 4]], 1).reshape(-1, 2, 3)
    grid = F.affine_grid(transform, x.shape, align_corners=False)
    x = F.grid_sample(x + 1, grid, align_corners=False)
    x = (x * (1 + 0.25 * rand[:, 5, None, None, None]) - 1).clamp(-1, 1)
    return x, F.grid_sample(y, grid, mode="nearest", align_corners=False)


def train(name, epochs, batch, device, resume=False):
    torch.manual_seed(42)
    with np.load(ROOT / "data/train.npz") as data:
        x = torch.from_numpy(normalized(data["x"])).to(device)
        y = torch.from_numpy(data["y"][:, None]).to(device, torch.float32)
        labels = torch.from_numpy(data["labels"]).to(device, torch.long)
    net = ScanNet(name == "DCN").to(device, memory_format=torch.channels_last)
    print(name, device, "parameters", sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    steps = (len(x) + batch - 1) // batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.003, epochs=epochs,
                                                   steps_per_epoch=steps, pct_start=0.12)
    history = []
    checkpoint = ROOT / f"data/{name}.resume.pt"
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (epochs, batch) != (state["epochs"], state["batch"]):
            raise ValueError("Resume with the original batch size and epoch count")
        net.load_state_dict(state["model"])
        history = state["history"]
        if "optimizer" in state:
            opt.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
        else:
            # Legacy weight-only checkpoint. Advance the schedule without gradients.
            for _ in range(len(history) * steps):
                opt.step()
                scheduler.step()
        torch.manual_seed(42 + len(history))
        print("Resuming after epoch", len(history), flush=True)
    for epoch in range(len(history), epochs):
        net.train()
        start = time.monotonic()
        correct = loss_sum = 0
        for idx in torch.randperm(len(x), device=device).split(batch):
            inputs, masks = augment(x[idx], y[idx])
            opt.zero_grad(set_to_none=True)
            out = net(inputs.contiguous(memory_format=torch.channels_last))
            loss = objective(out, labels[idx], masks)
            loss.backward()
            opt.step()
            scheduler.step()
            loss_sum += loss.detach() * len(idx)
            correct += (out[0].detach().argmax(1) == labels[idx]).sum()
        history.append({"loss": loss_sum.item() / len(x), "accuracy": correct.item() / len(x)})
        print(f"{name} {epoch+1}/{epochs} loss {loss_sum.item()/len(x):.3f} "
              f"train accuracy {correct.item()/len(x):.3f} {time.monotonic()-start:.1f}s", flush=True)
        torch.save(net.state_dict(), ROOT / f"data/{name}.pt")
        torch.save({"model": net.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": scheduler.state_dict(), "history": history,
                    "epochs": epochs, "batch": batch}, checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)
    net.cpu().eval()
    names = ["input", "logits", "mask", "embedding"]
    torch.onnx.export(net, torch.zeros(1, 1, SIZE, SIZE), str(MODELS / f"{name}.onnx"),
                      input_names=names[:1], output_names=names[1:], opset_version=17,
                      dynamic_axes={key: {0: "batch"} for key in names}, dynamo=False)
    metadata = {"history": history, "sha256": hashlib.sha256((MODELS / f"{name}.onnx").read_bytes()).hexdigest()}
    (ROOT / f"data/{name}.json").write_text(json.dumps(metadata), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model", choices=["CNN", "DCN", "both"], default="both")
    args = parser.parse_args()
    MODELS.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    for model in (["CNN", "DCN"] if args.model == "both" else [args.model]):
        train(model, args.epochs, args.batch, "cuda" if torch.cuda.is_available() else "cpu", args.resume)
