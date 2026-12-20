"""Retrain a fixed-bit BearingFixQ from the MixQ searched architecture.

- warm-starts convolution/BN weights from best_supernet.pth when available
- trains only on the train split of split_seed2026.json (file-level 70/15/15)
- selects checkpoint by val accuracy; test split is evaluated only once at end
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))
from specnet.model import BearingFixQ  # noqa: E402

CLASS_NAMES = ["Normal", "IR", "OR", "B"]
N_CLS = 4


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def augment(x, roll_max=6, p_time_mask=0.4, noise_std=0.02):
    b, c, h, w = x.shape
    if roll_max > 0:
        shift = torch.randint(-roll_max, roll_max + 1, (b, 1, 1, 1))
        cols = torch.arange(w).view(1, 1, 1, w)
        gather_idx = (cols + shift) % w
        x = torch.gather(x, 3, gather_idx.expand(b, c, h, w))
    if p_time_mask > 0:
        do_mask = torch.rand(b, 1, 1, 1) < p_time_mask
        widths = torch.randint(1, 4, (b, 1, 1, 1))
        starts = torch.randint(0, w, (b, 1, 1, 1))
        cols = torch.arange(w).view(1, 1, 1, w)
        mask = do_mask & (cols >= starts) & (cols < starts + widths)
        x = x.masked_fill(mask, 0.0)
    if noise_std > 0:
        x = x + torch.randn_like(x) * noise_std
    return x.clamp(0.0, 1.0)


def compute_metrics(y_true, y_pred):
    y_true = y_true.long()
    y_pred = y_pred.long()
    n = len(y_true)
    acc = (y_true == y_pred).float().mean().item() if n else 0.0
    cm = torch.zeros(N_CLS, N_CLS, dtype=torch.long)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[t, p] += 1
    recalls = cm.diag().float() / cm.sum(1).clamp(min=1).float()
    return {
        "acc": round(acc, 4),
        "bal": round(recalls.mean().item(), 4),
        "recall": [round(v, 4) for v in recalls.tolist()],
        "confusion": cm.tolist(),
        "n": int(n),
    }


@torch.no_grad()
def run_inference(model, feat, indices, batch_size=256):
    model.eval()
    preds = []
    for start in range(0, len(indices), batch_size):
        batch = feat[indices[start:start + batch_size]].float()
        preds.append(model(batch).argmax(dim=1))
    if not preds:
        return torch.zeros(0, dtype=torch.long)
    return torch.cat(preds)


def load_supernet_weights(model, ckpt_path):
    if not ckpt_path or not os.path.exists(ckpt_path):
        print("warm-start skipped: missing", ckpt_path)
        return
    ckpt = torch.load(ckpt_path, weights_only=False)
    super_sd = ckpt["model"]
    fixed_sd = model.state_dict()
    copied = 0
    missing_params = []
    for key, value in model.named_parameters():
        if key.endswith("conv.bias") and "layers." in key:
            src_key = key.replace(".conv.bias", ".mix_weight.conv.weight")
            # supernet MixQuantConv2d has no head bias; keep fixed head bias.
            if key == "layers.20.conv.bias":
                continue
        elif key.endswith(".conv.weight"):
            src_key = key.replace(".conv.weight", ".mix_weight.conv.weight")
        else:
            src_key = key
        if src_key in super_sd and super_sd[src_key].shape == value.shape:
            fixed_sd[key] = super_sd[src_key].clone()
            copied += 1
        else:
            missing_params.append((key, src_key))
    model.load_state_dict(fixed_sd, strict=False)
    if "layers.20.conv.bias" in fixed_sd:
        with torch.no_grad():
            model.layers[20].conv.bias.zero_()
    print("warm-start copied", copied, "params; uninitialized", missing_params, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=r"D:\AITemp\sess_5dd4ece2\data\cwru_cache.pt")
    parser.add_argument("--split", default=os.path.join(ROOT, "runs", "splits", "split_seed2026.json"))
    parser.add_argument("--arch", default=os.path.join(ROOT, "runs", "search_mixq", "arch.json"))
    parser.add_argument("--supernet", default=os.path.join(ROOT, "runs", "search_mixq", "best_supernet.pth"))
    parser.add_argument("--init-fixed", default=None,
                        help="optional BearingFixQ checkpoint to fine-tune (same architecture)")
    parser.add_argument("--out", default=os.path.join(ROOT, "runs", "fixed_mixq"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--mixup", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--roll-max", type=int, default=6)
    parser.add_argument("--p-time-mask", type=float, default=0.4)
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--no-warmstart", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    with open(args.arch, "r", encoding="utf-8") as fp:
        arch = json.load(fp)
    layers = sorted(arch["layers"], key=lambda x: x["layer_idx"])
    wbits = [int(x["wbit"]) for x in layers]
    abits = [int(x["abit"]) for x in layers]
    if len(wbits) != 9:
        raise ValueError("expected 9 layers in arch.json, got %d" % len(wbits))
    widths = (int(layers[0]["outplane"]), int(layers[2]["outplane"]),
              int(layers[4]["outplane"]), int(layers[6]["outplane"]))
    print("arch wbits", wbits, "abits", abits, "widths", widths, flush=True)

    cache = torch.load(args.cache, weights_only=False)
    with open(args.split, "r", encoding="utf-8") as fp:
        split_payload = json.load(fp)
    file_split = split_payload["files"]
    idx_by_split = {"train": [], "val": [], "test": []}
    for i, fname in enumerate(cache["files"]):
        if fname not in file_split:
            raise KeyError("cache file not in split: %s" % fname)
        idx_by_split[file_split[fname]["split"]].append(i)
    feat = cache["feat"]
    labels = cache["labels"]
    train_idx = torch.tensor(idx_by_split["train"], dtype=torch.long)
    val_idx = torch.tensor(idx_by_split["val"], dtype=torch.long)
    test_idx = torch.tensor(idx_by_split["test"], dtype=torch.long)

    model = BearingFixQ(in_ch=feat.shape[1], n_cls=N_CLS, widths=widths, wbits=wbits, abits=abits)
    if args.init_fixed:
        init_ckpt = torch.load(args.init_fixed, map_location="cpu", weights_only=False)
        model.load_state_dict(init_ckpt["model"])
        print("fixed-init loaded", args.init_fixed, flush=True)
    elif not args.no_warmstart:
        load_supernet_weights(model, args.supernet)
    print("fixed params", model.count_params(), "wbits", wbits, "abits", abits, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    y_train = labels[train_idx]
    class_count = torch.bincount(y_train, minlength=N_CLS).float()
    sample_prob = 1.0 / class_count[y_train]
    sample_prob = sample_prob / sample_prob.sum()
    n_train = len(train_idx)
    steps_per_epoch = math.ceil(n_train / args.bs)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup

    def lr_at(step):
        if step < warmup_steps:
            return args.lr * (step + 1) / max(1, warmup_steps)
        ratio = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        min_ratio = args.min_lr / args.lr
        return args.lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (
            1.0 + math.cos(math.pi * min(1.0, ratio))))

    report = {"args": vars(args), "arch": arch, "history": [], "best_val": None, "test": None}
    best_score = (-1.0, -1.0)
    best_state = None
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        order = torch.multinomial(sample_prob, n_train, replacement=True)
        loss_sum = correct = acc_seen = seen = 0.0
        for start in range(0, n_train, args.bs):
            idx = train_idx[order[start:start + args.bs]]
            xb = feat[idx].float()
            yb = labels[idx]
            xb = augment(xb, roll_max=args.roll_max, p_time_mask=args.p_time_mask, noise_std=args.noise_std)
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            optimizer.zero_grad()
            use_mixup = args.mixup > 0 and np.random.rand() < 0.5
            if use_mixup:
                perm = torch.randperm(len(xb))
                lam = float(np.random.beta(args.mixup, args.mixup))
                mixed = lam * xb + (1.0 - lam) * xb[perm]
                out = model(mixed)
                loss = lam * F.cross_entropy(out, yb, label_smoothing=args.label_smoothing)
                loss = loss + (1.0 - lam) * F.cross_entropy(out, yb[perm], label_smoothing=args.label_smoothing)
            else:
                out = model(xb)
                loss = F.cross_entropy(out, yb, label_smoothing=args.label_smoothing)
            loss.backward()
            optimizer.step()
            step += 1
            loss_sum += loss.item() * len(xb)
            seen += len(xb)
            if not use_mixup:
                correct += (out.argmax(dim=1) == yb).sum().item()
                acc_seen += len(xb)
        train_acc = correct / acc_seen if acc_seen else 0.0
        val_pred = run_inference(model, feat, val_idx)
        val_m = compute_metrics(labels[val_idx], val_pred)
        print("ep %02d/%02d loss %.4f train_acc %.4f val_acc %.4f val_bal %.4f time %.1fs" % (
            epoch + 1, args.epochs, loss_sum / max(1, seen), train_acc,
            val_m["acc"], val_m["bal"], time.time() - t0), flush=True)
        report["history"].append({
            "epoch": epoch + 1, "loss": round(loss_sum / max(1, seen), 5),
            "train_acc": round(train_acc, 4), "val": val_m,
        })
        score = (val_m["acc"], val_m["bal"])
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            report["best_val"] = val_m
            report["best_epoch"] = epoch + 1
            torch.save({
                "model": model.state_dict(), "model_params": model.model_params(),
                "arch": arch, "val": val_m, "epoch": epoch + 1, "args": vars(args),
            }, os.path.join(args.out, "best_fixed.pth"))
        torch.save({
            "model": model.state_dict(), "model_params": model.model_params(),
            "arch": arch, "val": val_m, "epoch": epoch + 1, "args": vars(args),
        }, os.path.join(args.out, "last_fixed.pth"))
        with open(os.path.join(args.out, "fixed_report.json"), "w", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2)

    if best_state is not None:
        model.load_state_dict(best_state)
    test_pred = run_inference(model, feat, test_idx)
    test_m = compute_metrics(labels[test_idx], test_pred)
    report["test"] = test_m
    passes = (
        test_m["acc"] >= 0.99 and test_m["bal"] >= 0.99
        and min(test_m["recall"]) >= 0.98 and test_m["recall"][0] >= 0.99
    )
    report["acceptance"] = {
        "pass": bool(passes),
        "thresholds": "acc>=0.99, bal>=0.99, per-class recall>=0.98, Normal recall>=0.99",
    }
    with open(os.path.join(args.out, "fixed_report.json"), "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)
    print("BEST_VAL", report.get("best_val"), "TEST", test_m, "PASS", passes, flush=True)
    print("done time", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
