"""Train the 4-class BearingCNN with leave-one-load-out CV and final all-data training."""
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
sys.path.insert(0, os.path.join(ROOT, "src"))
from specnet.model import BearingCNN  # noqa: E402
from specnet.data import FS  # noqa: E402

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


def fit_model(feat, labels, train_idx, args, prefix=""):
    set_seed(args.seed)
    model = BearingCNN(
        in_ch=args.in_ch, n_cls=N_CLS, widths=tuple(args.widths),
        wbit=args.wbit, abit=args.abit)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    y_train = labels[train_idx]
    class_count = torch.bincount(y_train, minlength=N_CLS).float()
    sample_prob = 1.0 / class_count[y_train]
    sample_prob = sample_prob / sample_prob.sum()
    n_train = len(train_idx)
    steps_per_epoch = math.ceil(n_train / args.bs)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup

    def current_lr(step):
        if step < warmup_steps:
            return args.lr * (step + 1) / max(1, warmup_steps)
        ratio = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, ratio)))

    t0 = time.time()
    step = 0
    for epoch in range(args.epochs):
        model.train()
        order = torch.multinomial(sample_prob, n_train, replacement=True)
        loss_sum = 0.0
        correct = 0
        seen = 0
        acc_seen = 0
        for start in range(0, n_train, args.bs):
            idx = train_idx[order[start:start + args.bs]]
            xb = feat[idx].float()
            yb = labels[idx]
            xb = augment(xb, roll_max=args.roll_max, p_time_mask=args.p_time_mask, noise_std=args.noise_std)
            for group in optimizer.param_groups:
                group["lr"] = current_lr(step)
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
            if not use_mixup:
                correct += (out.argmax(dim=1) == yb).sum().item()
                acc_seen += len(xb)
            seen += len(xb)
        if (epoch + 1) % args.print_every == 0 or epoch == args.epochs - 1:
            train_acc = ("%.4f" % (correct / acc_seen)) if acc_seen else "n/a"
            print("%s ep%02d loss %.4f train_acc %s lr %.2e t %.1fs" % (
                prefix, epoch + 1, loss_sum / max(1, seen), train_acc,
                current_lr(step - 1), time.time() - t0), flush=True)
    return model, time.time() - t0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=r"D:\AITemp\sess_5dd4ece2\data\cwru_cache.pt")
    parser.add_argument("--out", default=os.path.join(ROOT, "runs", "cwru_final"))
    parser.add_argument("--mode", choices=("cv", "all"), default="cv")
    parser.add_argument("--folds", default="")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--mixup", type=float, default=0.4)
    parser.add_argument("--widths", type=int, nargs="+", default=[16, 32, 48, 64])
    parser.add_argument("--wbit", type=int, default=4)
    parser.add_argument("--abit", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--in-ch", type=int, default=2)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--roll-max", type=int, default=6)
    parser.add_argument("--p-time-mask", type=float, default=0.4)
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--print-every", type=int, default=30)
    parser.add_argument("--save-folds", action="store_true")
    parser.add_argument("--tag", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    cache = torch.load(args.cache, weights_only=False)
    feat = cache["feat"]
    labels = cache["labels"]
    loads = cache["loads"]
    starts = cache["starts"]
    if args.in_ch != feat.shape[1]:
        print("note: in_ch set to cache channels", feat.shape[1], "instead of", args.in_ch, flush=True)
        args.in_ch = feat.shape[1]
    os.makedirs(args.out, exist_ok=True)
    print("data", tuple(feat.shape), "threads", args.threads, "args", vars(args), flush=True)

    if args.mode == "cv":
        folds = [int(v) for v in args.folds.split(",")] if args.folds else [0, 1, 2, 3]
        results = []
        ys, ps, ys_non, ps_non = [], [], [], []
        for fold in folds:
            test_mask = loads == fold
            test_idx = torch.where(test_mask)[0]
            train_idx = torch.where(~test_mask)[0]
            print("=== fold %d train %d test %d ===" % (fold, len(train_idx), len(test_idx)), flush=True)
            model, elapsed = fit_model(feat, labels, train_idx, args, prefix="f%d" % fold)
            pred = run_inference(model, feat, test_idx)
            y = labels[test_idx]
            m = compute_metrics(y, pred)
            nonoverlap = starts[test_idx] % FS == 0
            mn = compute_metrics(y[nonoverlap], pred[nonoverlap])
            m.update({
                "fold": fold,
                "n_test": int(len(test_idx)),
                "n_train": int(len(train_idx)),
                "n_test_nonoverlap": int(nonoverlap.sum()),
                "acc_nonoverlap": mn["acc"],
                "bal_nonoverlap": mn["bal"],
                "recall_nonoverlap": mn["recall"],
                "confusion_nonoverlap": mn["confusion"],
                "train_time_s": round(elapsed, 1),
            })
            print("fold %d test_acc %.4f bal %.4f nonoverlap_acc %.4f time %.1fs" % (
                fold, m["acc"], m["bal"], mn["acc"], elapsed), flush=True)
            if args.save_folds:
                torch.save({"model": model.state_dict(), "model_params": model.model_params()},
                           os.path.join(args.out, "fold%d.pth" % fold))
            results.append(m)
            ys.append(y)
            ps.append(pred)
            ys_non.append(y[nonoverlap])
            ps_non.append(pred[nonoverlap])
        y_all, p_all = torch.cat(ys), torch.cat(ps)
        y_non, p_non = torch.cat(ys_non), torch.cat(ps_non)
        pooled = compute_metrics(y_all, p_all)
        pooled_non = compute_metrics(y_non, p_non)
        report = {
            "protocol": "leave-one-load-out CV",
            "folds": results,
            "pooled_test": pooled,
            "pooled_test_nonoverlap": pooled_non,
            "fold_acc_mean": round(float(np.mean([r["acc"] for r in results])), 4),
            "fold_acc_std": round(float(np.std([r["acc"] for r in results])), 4),
            "nonoverlap_acc_mean": round(float(np.mean([r["acc_nonoverlap"] for r in results])), 4),
            "args": vars(args),
        }
        print("POOLED all-window acc %.4f bal %.4f" % (pooled["acc"], pooled["bal"]), flush=True)
        print("POOLED non-overlap acc %.4f bal %.4f" % (pooled_non["acc"], pooled_non["bal"]), flush=True)
        print("fold acc mean %.4f std %.4f" % (report["fold_acc_mean"], report["fold_acc_std"]), flush=True)
        print("recall", pooled["recall"], flush=True)
        print("confusion", pooled["confusion"], flush=True)
        suffix = ("_" + args.tag) if args.tag else ""
        with open(os.path.join(args.out, "report%s.json" % suffix), "w", encoding="utf-8") as fp:
            json.dump(report, fp, indent=2, ensure_ascii=False)
        print("saved", os.path.join(args.out, "report%s.json" % suffix), flush=True)
    else:
        all_idx = torch.arange(len(labels))
        print("=== train all windows %d ===" % len(all_idx), flush=True)
        model, elapsed = fit_model(feat, labels, all_idx, args, prefix="all")
        pred = run_inference(model, feat, all_idx)
        metrics = compute_metrics(labels, pred)
        print("train_acc %.4f (overfit check) time %.1fs" % (metrics["acc"], elapsed), flush=True)
        suffix = ("_" + args.tag) if args.tag else ""
        checkpoint = {
            "model": model.state_dict(),
            "model_params": model.model_params(),
            "train_acc": metrics["acc"],
            "args": vars(args),
        }
        out_path = os.path.join(args.out, "final%s.pth" % suffix)
        torch.save(checkpoint, out_path)
        with open(os.path.join(args.out, "final_report%s.json" % suffix), "w", encoding="utf-8") as fp:
            json.dump({"train_metrics": metrics, "args": vars(args)}, fp, indent=2)
        print("saved", out_path, flush=True)


if __name__ == "__main__":
    main()
