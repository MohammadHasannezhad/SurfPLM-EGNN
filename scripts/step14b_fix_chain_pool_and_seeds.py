#!/usr/bin/env python3
r"""
Step 14B: Fix Per-Chain Relative Pooling (`chain_relative_pool`) & Re-Run
          3-Seed Flagship Stability + Fair End-to-End Full (2C)
=========================================================================
Root cause identified by `diagnose_step14_vs_step9b.py`:
  In `step14`, `SurfPLMEGNNCompactPlus.forward()` used `h - h.mean(dim=0)`
  across the collated 16-protein supergraph during training instead of
  per-chain pooling (`chain_relative_pool(h, batch_idx, graph_sizes)` as in
  `step9b_train_eval_esm650m.py` lines 575-580 & 678).
  - Models 1A (MLP), 1B (GBDT), 2A (GCNII), and 2B (Edge-GAT) do NOT use
    `h_rel`, so their Step 14 results are 100% valid and preserved as-is.
  - Only Stage 3 (3-seed Compact+) and Model 2C (End-to-End Full) used
    `h_rel` and are re-run cleanly here with exact `chain_relative_pool`,
    updating `step14_fair_baselines_results.json` & `.pt` in place.

Usage:
  python step14b_fix_chain_pool_and_seeds.py            # Re-runs 3-seed Compact+ AND 2C (recommended)
  python step14b_fix_chain_pool_and_seeds.py --only-s3  # Re-runs ONLY 3-seed Compact+ (~45 min)
  python step14b_fix_chain_pool_and_seeds.py --only-2c  # Re-runs ONLY 2C End-to-End Full (~35 min)
"""

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

BASE_DIR = r"D:\QSurfPLM_650M" if os.path.isdir(r"D:\QSurfPLM_650M") else os.getcwd()
sys.path.insert(0, BASE_DIR)
import step14_fair_plm_baselines_and_seeds as s14

OUT_JSON = s14.OUT_JSON
OUT_PREDS = s14.OUT_PREDS
SPLIT_NAMES = s14.SPLIT_NAMES


def chain_relative_pool(h: torch.Tensor, batch_idx: torch.Tensor, graph_sizes: torch.Tensor) -> torch.Tensor:
    """Exact per-chain mean subtraction (matches step9b_train_eval_esm650m.py lines 575-580)."""
    n_g = graph_sizes.shape[0]
    g_sum = torch.zeros((n_g, h.shape[1]), dtype=h.dtype, device=h.device)
    g_sum.index_add_(0, batch_idx, h)
    g_mean = g_sum / graph_sizes.unsqueeze(1).clamp(min=1.0)
    return h - g_mean[batch_idx]


def collate_supergraph_with_batch(x_list, g_list):
    xs, eis, eas, ys, b_idxs, g_sizes = [], [], [], [], [], []
    offset = 0
    for gi, (x, g) in enumerate(zip(x_list, g_list)):
        L = x.shape[0]
        xs.append(x)
        eis.append(g["edge_index"] + offset)
        eas.append(g["edge_attr"])
        ys.append(g["y"])
        b_idxs.append(torch.full((L,), gi, dtype=torch.long))
        g_sizes.append(float(L))
        offset += L
    return (
        torch.cat(xs, dim=0),
        torch.cat(eis, dim=1),
        torch.cat(eas, dim=0),
        torch.cat(ys, dim=0),
        torch.cat(b_idxs, dim=0),
        torch.tensor(g_sizes, dtype=torch.float32),
    )


class SurfPLMEGNNCompactPlusExact(nn.Module):
    """Exact step9b architecture with per-chain `chain_relative_pool`."""
    def __init__(self, node_dim=55, edge_dim=21, hidden_dim=28, num_layers=3, num_heads=4,
                 feat_drop=0.10, dropout=0.20, edge_drop=0.15):
        super().__init__()
        self.feat_drop = nn.Dropout(feat_drop)
        self.skip = nn.Linear(node_dim, 1, bias=True)
        self.node_in = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList([
            s14.MultiHeadGatedE3Layer(hidden_dim, edge_dim, num_heads, dropout=dropout, edge_drop=edge_drop)
            for _ in range(num_layers)
        ])
        self.jk_norm = nn.LayerNorm((num_layers + 1) * hidden_dim)
        self.out = nn.Linear((num_layers + 1) * hidden_dim, 1, bias=False)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.04)

    def forward(self, x, edge_index, edge_attr, batch_idx, graph_sizes):
        h = self.node_in(self.feat_drop(x))
        hs = []
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
            hs.append(h)
        h_rel = chain_relative_pool(h, batch_idx, graph_sizes)
        h_jk = self.jk_norm(torch.cat(hs + [h_rel], dim=-1))
        return (self.skip(x) + self.out(h_jk)).squeeze(-1)


@torch.no_grad()
def predict_batched(model, x_list, g_list, device, batch_size=24):
    model.eval()
    probs = []
    for s0 in range(0, len(x_list), batch_size):
        sub_x = x_list[s0:s0 + batch_size]
        sub_g = g_list[s0:s0 + batch_size]
        bx, bei, bea, _, bidx, gsz = collate_supergraph_with_batch(sub_x, sub_g)
        z = model(bx.to(device), bei.to(device), bea.to(device), bidx.to(device), gsz.to(device))
        p_all = torch.sigmoid(z).cpu().numpy().astype(np.float32)
        pos = 0
        for x in sub_x:
            L = x.shape[0]
            probs.append(p_all[pos:pos + L])
            pos += L
    return probs


def train_5fold_exact(
    model_name,
    model_fn,
    feature_mode,
    splits,
    graphs,
    x55,
    fold_of,
    device,
    epochs=36,
    lr=3.5e-3,
    wd=3e-3,
    batch_size=16,
    base_seed=42,
):
    t_all = time.time()
    n_tr = len(splits["Train_335"])
    oof_preds = [None] * n_tr
    test_accum = {sp: [np.zeros(len(r["labels"]), dtype=np.float64) for r in splits[sp]] for sp in SPLIT_NAMES[1:]}
    n_params = None

    print(f"\n{'=' * 104}")
    print(f"[EXACT STEP9B TRAIN] {model_name} | features={feature_mode} | epochs={epochs}, lr={lr}, wd={wd}, base_seed={base_seed}")
    print(f"{'=' * 104}")

    for f in range(5):
        tf = time.time()
        seed = base_seed + 100 * f
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        tr_idx = [i for i in range(n_tr) if fold_of[i] != f]
        va_idx = [i for i in range(n_tr) if fold_of[i] == f]

        if feature_mode == "x55":
            fold_x = {sp: [torch.tensor(a, dtype=torch.float32) for a in x55[f][sp]] for sp in SPLIT_NAMES}
        else:
            fold_x = s14.build_raw1307_fold_tensors(splits, fold_of, f)

        model = model_fn().to(device)
        if n_params is None:
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  Trainable parameters: {n_params:,}")

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        def lr_lambda(ep):
            if ep < 3:
                return float(ep + 1) / 3.0
            prog = float(ep - 3) / max(1, epochs - 3)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        criterion = nn.BCEWithLogitsLoss()

        va_x = [fold_x["Train_335"][i] for i in va_idx]
        va_g = [graphs["Train_335"][i] for i in va_idx]
        va_y = np.concatenate([splits["Train_335"][i]["labels"] for i in va_idx])

        best_score = -1.0
        best_state = copy.deepcopy(model.state_dict())

        for ep in range(epochs):
            model.train()
            perm = np.random.permutation(tr_idx)
            for b0 in range(0, len(perm), batch_size):
                b_ids = perm[b0:b0 + batch_size].tolist()
                bx, bei, bea, by, bidx, gsz = collate_supergraph_with_batch(
                    [fold_x["Train_335"][i] for i in b_ids],
                    [graphs["Train_335"][i] for i in b_ids],
                )
                opt.zero_grad(set_to_none=True)
                logits = model(bx.to(device), bei.to(device), bea.to(device), bidx.to(device), gsz.to(device))
                loss = criterion(logits, by.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= 12 or (ep + 1) % 2 == 0:
                va_p = np.concatenate(predict_batched(model, va_x, va_g, device, batch_size=24))
                sc = 0.5 * (roc_auc_score(va_y, va_p) + average_precision_score(va_y, va_p))
                if sc > best_score:
                    best_score = sc
                    best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        va_probs = predict_batched(model, va_x, va_g, device, batch_size=24)
        for idx, pr in zip(va_idx, va_probs):
            oof_preds[idx] = pr

        for sp in SPLIT_NAMES[1:]:
            sp_probs = predict_batched(model, fold_x[sp], graphs[sp], device, batch_size=24)
            for i, pr in enumerate(sp_probs):
                test_accum[sp][i] += pr / 5.0

        print(f"  Fold {f + 1}/5 done in {time.time() - tf:5.1f}s | Best Val 0.5*(AUC+PR) = {100.0 * best_score:.2f}%")
        del fold_x, model, best_state
        gc.collect()

    preds = {"Train_335": oof_preds}
    for sp in SPLIT_NAMES[1:]:
        preds[sp] = [a.astype(np.float32) for a in test_accum[sp]]

    metrics = s14.evaluate_all_splits(splits, preds)
    metrics["params"] = int(n_params)
    metrics["train_time_sec"] = float(time.time() - t_all)
    print(
        f"  [RESULT] {model_name} ({n_params:,}p, {metrics['train_time_sec']:.1f}s) -> "
        f"OOF: {metrics['Train_335']['auroc']:.2f}/{metrics['Train_335']['auprc']:.2f} | "
        f"Test_60: {metrics['Test_60']['auroc']:.2f}/{metrics['Test_60']['auprc']:.2f} (MCC {metrics['Test_60']['mcc']:.3f}) | "
        f"UBtest_31: {metrics['UBtest_31']['auroc']:.2f}/{metrics['UBtest_31']['auprc']:.2f} | "
        f"Test_315: {metrics['Test_315']['auroc']:.2f}/{metrics['Test_315']['auprc']:.2f}"
    )
    return metrics, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-s3", action="store_true", help="Only re-run 3-seed Flagship Compact+")
    ap.add_argument("--only-2c", action="store_true", help="Only re-run 2C End-to-End SurfPLM-EGNN-Full")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, os.cpu_count() or 4))

    with open(OUT_JSON, "r", encoding="utf-8") as f:
        results = json.load(f)
    saved_preds = torch.load(OUT_PREDS, map_location="cpu", weights_only=False)

    splits = s14.load_splits()
    x55, fold_of = s14.load_crossfit_x55(splits)
    graphs = s14.build_all_graphs(splits)

    run_s3 = not args.only_2c
    run_2c = not args.only_s3

    # 1. Re-run 3-Seed Flagship Compact+ (d=28, 20,172p) with exact chain_relative_pool
    if run_s3:
        seed_runs = {}
        for bseed in (42, 1042, 2042):
            sk = f"seed_{bseed}"
            m, p = train_5fold_exact(
                f"3. Flagship Compact+ (d=28, 20,172p) [base_seed={bseed}]",
                lambda: SurfPLMEGNNCompactPlusExact(node_dim=55, edge_dim=21, hidden_dim=28, num_layers=3, num_heads=4,
                                                    feat_drop=0.10, dropout=0.20, edge_drop=0.15),
                "x55", splits, graphs, x55, fold_of, device,
                epochs=36, lr=3.5e-3, wd=3e-3, batch_size=16, base_seed=bseed,
            )
            seed_runs[sk] = m
            saved_preds[f"CompactPlus_{sk}"] = p
            results["multiseed_compact_plus"]["runs"] = seed_runs
            s14.save_checkpoint(results, saved_preds)

        summary = {}
        for sp in SPLIT_NAMES:
            summary[sp] = {}
            for mk in ("auroc", "auprc", "mcc", "ece10", "brier"):
                vals = [seed_runs[sk][sp][mk] for sk in sorted(seed_runs.keys())]
                summary[sp][mk] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)),
                    "values": vals,
                }
        results["multiseed_compact_plus"]["summary"] = summary
        s14.save_checkpoint(results, saved_preds)

    # 2. Re-run 2C End-to-End SurfPLM-EGNN-Full (1307D, d=64) with exact chain_relative_pool for 100% fairness
    if run_2c:
        k_full = "2C. End-to-End SurfPLM-EGNN-Full (No Bottleneck, ESM-2 650M)"
        m, p = train_5fold_exact(
            k_full,
            lambda: SurfPLMEGNNCompactPlusExact(node_dim=1307, edge_dim=21, hidden_dim=64, num_layers=3, num_heads=4,
                                                feat_drop=0.20, dropout=0.30, edge_drop=0.15),
            "raw1307", splits, graphs, x55, fold_of, device,
            epochs=30, lr=2.0e-3, wd=5e-3, batch_size=16, base_seed=42,
        )
        results["models"][k_full] = m
        saved_preds[k_full] = p
        s14.save_checkpoint(results, saved_preds)

    # 3. Recompute Paired Wilcoxon Significance against the exact fixed Flagship seed_42
    ref_preds = saved_preds["CompactPlus_seed_42"]
    print(f"\n{'=' * 108}")
    print("EXACT PAIRED WILCOXON SIGNIFICANCE: FLAGSHIP Compact+ (20K, Exact Chain-Pool) vs. ALL STAGE 1 & 2 BASELINES")
    print(f"{'=' * 108}")
    results["paired_wilcoxon_vs_flagship"] = {}
    for mk in sorted(results["models"].keys()):
        if mk in saved_preds:
            pw = s14.paired_wilcoxon_vs_ref(splits, ref_preds, saved_preds[mk])
            results["paired_wilcoxon_vs_flagship"][mk] = pw
            u = pw["Unique_Bound_375"]
            t6 = pw["Test_60"]
            print(
                f"  vs. {mk:<58} | Test_60: {t6['mean_delta']:+5.2f}% (p={t6['wilcoxon_p']:.2e}) | "
                f"Unique_375: {u['mean_delta']:+5.2f}% [{u['ci95'][0]:+5.2f},{u['ci95'][1]:+5.2f}] "
                f"({u['wins']}/{u['n']} wins, p={u['wilcoxon_p']:.2e})"
            )
    s14.save_checkpoint(results, saved_preds)

    # 4. Print Final Clean Summary
    print(f"\n{'=' * 116}")
    print("FINAL VERIFIED STEP 14B SUMMARY (EXACT PER-CHAIN POOLING)")
    print(f"{'=' * 116}")
    hdr = f"{'Model':<58} | {'Params':>9} | {'Test_60 AUC/PR (MCC)':>21} | {'UB31 AUC/PR':>12} | {'T315 AUC/PR':>12}"
    print(hdr)
    print("-" * len(hdr))
    for mk in sorted(results["models"].keys()):
        m = results["models"][mk]
        ps = f"{m['params']:,}" if isinstance(m["params"], int) else str(m["params"])
        print(
            f"{mk:<58} | {ps:>9} | "
            f"{m['Test_60']['auroc']:5.2f}/{m['Test_60']['auprc']:5.2f} ({m['Test_60']['mcc']:.3f}) | "
            f"{m['UBtest_31']['auroc']:5.2f}/{m['UBtest_31']['auprc']:5.2f} | "
            f"{m['Test_315']['auroc']:5.2f}/{m['Test_315']['auprc']:5.2f}"
        )

    s = results["multiseed_compact_plus"]["summary"]
    print("-" * len(hdr))
    print(
        f"{'3-Seed Flagship Compact+ (d=28, mean +/- std)':<58} | {'20,172':>9} | "
        f"{s['Test_60']['auroc']['mean']:5.2f}+/-{s['Test_60']['auroc']['std']:.2f} / "
        f"{s['Test_60']['auprc']['mean']:5.2f}+/-{s['Test_60']['auprc']['std']:.2f} | "
        f"{s['UBtest_31']['auroc']['mean']:5.2f}+/-{s['UBtest_31']['auroc']['std']:.2f} | "
        f"{s['Test_315']['auroc']['mean']:5.2f}+/-{s['Test_315']['auroc']['std']:.2f}"
    )
    print("\n[3-SEED DETAILED MEAN +/- STD]")
    for sp in SPLIT_NAMES:
        d = s[sp]
        print(
            f"  {sp:<10}: AUROC={d['auroc']['mean']:.2f} +/- {d['auroc']['std']:.2f}% | "
            f"AUPRC={d['auprc']['mean']:.2f} +/- {d['auprc']['std']:.2f}% | "
            f"MCC={d['mcc']['mean']:.3f} +/- {d['mcc']['std']:.3f} | "
            f"ECE10={d['ece10']['mean']:.4f} +/- {d['ece10']['std']:.4f}"
        )

    print(f"\nSTEP 14B COMPLETE in {(time.time() - t0)/60.0:.1f} min! Updated -> '{OUT_JSON}'")


if __name__ == "__main__":
    main()
