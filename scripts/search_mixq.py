"""Supernet search training for BearingMixQ using the AnyPackingNet MixQ flow.

Uses the framework's MixActivConv2d supernet with separate weight and
architecture (alpha) optimizers, complexity regularization, and fetch_best_arch.
Only the train split is used for updates; the val split selects checkpoints.
The test split stays untouched until the fixed-bit model is built.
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
from specnet.model import BearingMixQ  # noqa: E402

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
    total = len(y_true)
    acc = (y_true == y_pred).float().mean().item() if total else 0.0
    cm = torch.zeros(N_CLS, N_CLS, dtype=torch.long)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[t, p] += 1
    recalls = cm.diag().float() / cm.sum(1).clamp(min=1).float()
    return {
        "acc": round(acc, 4),
        "bal": round(recalls.mean().item(), 4),
        "recall": [round(v, 4) for v in recalls.tolist()],
        "confusion": cm.tolist(),
        "n": int(total),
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


def arch_to_dict(model, best_arch):
    layers = []
    layer_idx = 0
    for m in model.modules():
        if isinstance(m, model.conv_func):
            wi = int(best_arch["best_weight"][layer_idx])
            ai = int(best_arch["best_activ"][layer_idx])
            layers.append({
                "layer_idx": layer_idx,
                "wbit": int(m.mix_weight.bits[wi]),
                "abit": int(m.mix_activ.bits[ai]),
                "wbit_index": wi,
                "abit_index": ai,
                "search_wbits": list(m.mix_weight.bits),
                "search_abits": list(m.mix_activ.bits),
                "kernel_size": int(m.kernel_size),
                "inplane": int(m.inplane),
                "outplane": int(m.outplane),
            })
            layer_idx += 1
    return {"layers": layers, "n_layers": len(layers)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=r"D:\AITemp\sess_5dd4ece2\data\cwru_cache.pt")
    parser.add_argument("--split", default=os.path.join(ROOT, "runs", "splits", "split_seed2026.json"))
    parser.add_argument("--out", default=os.path.join(ROOT, "runs", "search_mixq"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--lra", type=float, default=0.01)
    parser.add_argument("--alpha-wd", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--mixup", type=float, default=0.4)
    parser.add_argument("--widths", type=int, nargs="+", default=[16, 32, 48, 64])
    parser.add_argument("--wbits", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--abits", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--roll-max", type=int, default=6)
    parser.add_argument("--p-time-mask", type=float, default=0.4)
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--complexity-decay", type=float, default=0.0001)
    parser.add_argument("--complexity-decay-trivial", type=float, default=0.0)
    parser.add_argument("--print-every", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    cache = torch.load(args.cache, weights_only=False)
    with open(args.split, "r", encoding="utf-8") as fp:
        split_payload = json.load(fp)
    file_split = split_payload["files"]
    files = cache["files"]
    idx_by_split = {"train": [], "val": [], "test": []}
    for i, fname in enumerate(files):
        if fname not in file_split:
            raise KeyError("cache file not in split: %s" % fname)
        idx_by_split[file_split[fname]["split"]].append(i)
    feat = cache["feat"]
    labels = cache["labels"]
    train_idx = torch.tensor(idx_by_split["train"], dtype=torch.long)
    val_idx = torch.tensor(idx_by_split["val"], dtype=torch.long)
    test_idx = torch.tensor(idx_by_split["test"], dtype=torch.long)
    print("data", tuple(feat.shape), "split files",
          {k: len(v) for k, v in split_payload["splits"].items()},
          "windows", {k: int(len(v)) for k, v in idx_by_split.items()},
          flush=True)

    model = BearingMixQ(
        in_ch=feat.shape[1], n_cls=N_CLS, widths=tuple(args.widths),
        wbits=args.wbits, abits=args.abits, share_weight=True,
    )
    params, alpha_params = [], []
    for name, param in model.named_parameters():
        if "alpha" in name:
            alpha_params.append(param)
        else:
            params.append(param)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    arch_optimizer = torch.optim.SGD(
        alpha_params, lr=args.lra, momentum=0.9, weight_decay=args.alpha_wd
    )
    print("params", sum(p.numel() for p in params), "alpha_params", sum(p.numel() for p in alpha_params),
          flush=True)

    y_train = labels[train_idx]
    class_count = torch.bincount(y_train, minlength=N_CLS).float()
    sample_prob = 1.0 / class_count[y_train]
    sample_prob = sample_prob / sample_prob.sum()
    n_train = len(train_idx)
    steps_per_epoch = math.ceil(n_train / args.bs)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup

    def lr_at(step, base, min_ratio):
        if step < warmup_steps:
            return base * (step + 1) / max(1, warmup_steps)
        ratio = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return base * min_ratio + 0.5 * base * (1.0 - min_ratio) * (
            1.0 + math.cos(math.pi * min(1.0, ratio)))

    report = {"args": vars(args), "history": [], "best_val": None, "best_arch": None}
    best_val = -1.0
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        order = torch.multinomial(sample_prob, n_train, replacement=True)
        loss_sum = 0.0
        ce_sum = 0.0
        comp_sum = 0.0
        correct = 0
        acc_seen = 0
        seen = 0
        for start in range(0, n_train, args.bs):
            idx = train_idx[order[start:start + args.bs]]
            xb = feat[idx].float()
            yb = labels[idx]
            xb = augment(xb, roll_max=args.roll_max, p_time_mask=args.p_time_mask, noise_std=args.noise_std)
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, args.lr, args.min_lr / args.lr)
            for group in arch_optimizer.param_groups:
                group["lr"] = lr_at(step, args.lra, 0.1)
            optimizer.zero_grad()
            arch_optimizer.zero_grad()
            use_mixup = args.mixup > 0 and np.random.rand() < 0.5
            if use_mixup:
                perm = torch.randperm(len(xb))
                lam = float(np.random.beta(args.mixup, args.mixup))
                mixed = lam * xb + (1.0 - lam) * xb[perm]
                out = model(mixed)
                ce = lam * F.cross_entropy(out, yb, label_smoothing=args.label_smoothing)
                ce = ce + (1.0 - lam) * F.cross_entropy(out, yb[perm], label_smoothing=args.label_smoothing)
            else:
                out = model(xb)
                ce = F.cross_entropy(out, yb, label_smoothing=args.label_smoothing)
            comp = 0.0
            if args.complexity_decay != 0:
                comp += args.complexity_decay * model.complexity_loss()
            if args.complexity_decay_trivial != 0:
                comp += args.complexity_decay_trivial * model.complexity_loss_trivial()
            loss = ce + comp
            loss.backward()
            optimizer.step()
            arch_optimizer.step()
            step += 1
            loss_sum += loss.item() * len(xb)
            ce_sum += ce.item() * len(xb)
            comp_sum += float(comp) * len(xb)
            seen += len(xb)
            if not use_mixup:
                correct += (out.argmax(dim=1) == yb).sum().item()
                acc_seen += len(xb)
        train_acc = (correct / acc_seen) if acc_seen else 0.0
        val_pred = run_inference(model, feat, val_idx)
        val_m = compute_metrics(labels[val_idx], val_pred)
        arch, bitops, bita, bitw, mixbitops, mixbita, mixbitw, dsps, mixdsps = model.fetch_best_arch()
        arch_dict = arch_to_dict(model, arch)
        print("ep %02d/%02d loss %.4f ce %.4f comp %.4f train_acc %.4f val_acc %.4f val_bal %.4f time %.1fs" % (
            epoch + 1, args.epochs, loss_sum / max(1, seen), ce_sum / max(1, seen),
            comp_sum / max(1, seen), train_acc, val_m["acc"], val_m["bal"], time.time() - t0), flush=True)
        print("  arch_w", [l["wbit"] for l in arch_dict["layers"]],
              "arch_a", [l["abit"] for l in arch_dict["layers"]], flush=True)
        entry = {
            "epoch": epoch + 1,
            "train_loss": round(loss_sum / max(1, seen), 5),
            "val": val_m,
            "arch": arch_dict,
        }
        report["history"].append(entry)
        checkpoint = {
            "model": model.state_dict(),
            "model_params": model.model_params(),
            "arch": arch_dict,
            "epoch": epoch + 1,
            "val": val_m,
            "args": vars(args),
        }
        torch.save(checkpoint, os.path.join(args.out, "last_supernet.pth"))
        if val_m["acc"] > best_val:
            best_val = val_m["acc"]
            report["best_val"] = val_m
            report["best_arch"] = arch_dict
            report["best_epoch"] = epoch + 1
            torch.save(checkpoint, os.path.join(args.out, "best_supernet.pth"))
            with open(os.path.join(args.out, "arch.json"), "w", encoding="utf-8") as fp:
                json.dump(arch_dict, fp, indent=2)
        with open(os.path.join(args.out, "search_report.json"), "w", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2)
    print("done best_val_acc", best_val, "time", time.time() - t0, flush=True)
    print("test windows reserved:", len(test_idx), flush=True)


if __name__ == "__main__":
    main()
