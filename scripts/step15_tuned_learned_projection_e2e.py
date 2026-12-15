#!/usr/bin/env python3
r"""
Step 15: Hyperparameter-Tuned End-to-End Learned-Projection Baseline (ESM-2 650M)
=================================================================================
Directly addresses the strict peer-review question:
  "Were the end-to-end ESM-2 650M GNN baselines under-tuned? What if you keep the
   exact compact d=28 4H-JK E(3)-MPNN head (20,172 params) and replace the analytical
   nested Ridge bottleneck with a jointly LEARNED linear projection (1280D -> 28D +
   27D Geo = 55D, or 1307D -> 55D) with systematic tuning of weight decay, feature
   dropout, and learning rate?"

Protocol (100% Zero Test Leakage):
  PART A — Validation Sweep on Outer Fold 0 (Train_335 ONLY, zero test access):
    Evaluates 6 regularization configurations spanning 2.5 orders of magnitude of
    projection weight decay (0.01 to 2.00), feature dropout (0.20 to 0.50),
    learning rate (8e-4 to 2e-3), and both split (1280->28 + Geo27) and joint
    (1307->55) learned projections feeding the exact 20,172p d=28 Compact+ head
    with exact per-chain relative pooling (`chain_relative_pool`).
    Selects the single best configuration strictly by Fold-0 validation
    0.5*(AUROC + AUPRC).

  PART B — Full 5-Fold PDB-Grouped Evaluation of the Best Tuned Config:
    Trains the winning learned-projection configuration across all 5 PDB-grouped
    folds (36 epochs, matching flagship Compact+), evaluates zero-shot on
    Test_60, UBtest_31, and Test_315, and runs exact paired per-chain Wilcoxon
    tests against flagship Compact+ (20,172p, from step14b) across Test_60 and
    all 375 unique bound targets.

Features:
  - Reuses cached ESM-2 650M splits (ZERO ESM-2 re-extraction)
  - Incremental checkpoint saving after every sweep config & after full 5-fold run
    to `step15_tuned_e2e_results.json` and `step15_tuned_e2e_preds.pt`
  - Estimated CPU runtime: ~35-45 minutes total (~18 min sweep + ~22 min 5-fold)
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
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

BASE_DIR = r"D:\QSurfPLM_650M" if os.path.isdir(r"D:\QSurfPLM_650M") else os.getcwd()
sys.path.insert(0, BASE_DIR)
import step14_fair_plm_baselines_and_seeds as s14
import step14b_fix_chain_pool_and_seeds as s14b

OUT_JSON = os.path.join(BASE_DIR, "step15_tuned_e2e_results.json")
OUT_PREDS = os.path.join(BASE_DIR, "step15_tuned_e2e_preds.pt")
SPLIT_NAMES = s14.SPLIT_NAMES


class LearnedBottleneckCompactPlus(nn.Module):
    """
    Replaces the analytical nested Ridge bottleneck with a jointly learned linear
    projection while keeping the EXACT 20,172-parameter d=28 4H-JK E(3)-MPNN head
    and exact per-chain relative pooling (`chain_relative_pool`) identical to flagship.

    Modes:
      - "split_28": Learned Linear(1280 -> 28) + LN on ESM-2, concatenated with 27D Geo -> 55D
                    (35,924 projection params + 20,172 GNN params = 56,096 total)
      - "joint_55": Learned Linear(1307 -> 55) + LN on [ESM-2 || Geo27] -> 55D
                    (72,050 projection params + 20,172 GNN params = 92,222 total)
    """
    def __init__(
        self,
        proj_mode="split_28",
        proj_drop=0.35,
        gnn_feat_drop=0.10,
        gnn_dropout=0.20,
        edge_drop=0.15,
    ):
        super().__init__()
        self.proj_mode = proj_mode
        self.proj_drop = nn.Dropout(proj_drop)
        if proj_mode == "split_28":
            self.proj = nn.Sequential(
                nn.Linear(1280, 28, bias=True),
                nn.LayerNorm(28),
            )
        elif proj_mode == "joint_55":
            self.proj = nn.Sequential(
                nn.Linear(1307, 55, bias=True),
                nn.LayerNorm(55),
            )
        else:
            raise ValueError(f"Unknown proj_mode: {proj_mode}")

        self.gnn = s14b.SurfPLMEGNNCompactPlusExact(
            node_dim=55,
            edge_dim=21,
            hidden_dim=28,
            num_layers=3,
            num_heads=4,
            feat_drop=gnn_feat_drop,
            dropout=gnn_dropout,
            edge_drop=edge_drop,
        )

    def forward(self, x, edge_index, edge_attr, batch_idx, graph_sizes):
        if self.proj_mode == "split_28":
            h_sem = self.proj(self.proj_drop(x[:, :1280]))
            x55 = torch.cat([h_sem, x[:, 1280:]], dim=-1)
        else:
            x55 = self.proj(self.proj_drop(x))
        return self.gnn(x55, edge_index, edge_attr, batch_idx, graph_sizes)


SWEEP_CONFIGS = [
    {
        "id": "C1_split28_wd0.01_drop0.20",
        "label": "Split 1280->28 + Geo27 (WD=0.01, Drop=0.20, lr=2e-3)",
        "proj_mode": "split_28",
        "proj_wd": 0.01,
        "gnn_wd": 3e-3,
        "proj_drop": 0.20,
        "gnn_dropout": 0.20,
        "lr": 2.0e-3,
    },
    {
        "id": "C2_split28_wd0.10_drop0.35",
        "label": "Split 1280->28 + Geo27 (WD=0.10, Drop=0.35, lr=2e-3)",
        "proj_mode": "split_28",
        "proj_wd": 0.10,
        "gnn_wd": 5e-3,
        "proj_drop": 0.35,
        "gnn_dropout": 0.25,
        "lr": 2.0e-3,
    },
    {
        "id": "C3_split28_wd0.50_drop0.50",
        "label": "Split 1280->28 + Geo27 (WD=0.50, Drop=0.50, lr=1.5e-3)",
        "proj_mode": "split_28",
        "proj_wd": 0.50,
        "gnn_wd": 5e-3,
        "proj_drop": 0.50,
        "gnn_dropout": 0.25,
        "lr": 1.5e-3,
    },
    {
        "id": "C4_split28_wd2.00_drop0.50",
        "label": "Split 1280->28 + Geo27 (WD=2.00, Drop=0.50, lr=1e-3)",
        "proj_mode": "split_28",
        "proj_wd": 2.00,
        "gnn_wd": 5e-3,
        "proj_drop": 0.50,
        "gnn_dropout": 0.25,
        "lr": 1.0e-3,
    },
    {
        "id": "C5_split28_wd0.25_drop0.40_lr8e-4",
        "label": "Split 1280->28 + Geo27 (WD=0.25, Drop=0.40, lr=8e-4)",
        "proj_mode": "split_28",
        "proj_wd": 0.25,
        "gnn_wd": 1e-2,
        "proj_drop": 0.40,
        "gnn_dropout": 0.25,
        "lr": 8.0e-4,
    },
    {
        "id": "C6_joint55_wd0.25_drop0.40",
        "label": "Joint 1307->55 Proj (WD=0.25, Drop=0.40, lr=1.5e-3)",
        "proj_mode": "joint_55",
        "proj_wd": 0.25,
        "gnn_wd": 5e-3,
        "proj_drop": 0.40,
        "gnn_dropout": 0.25,
        "lr": 1.5e-3,
    },
]


def build_optimizer(model, cfg):
    proj_decay, proj_nodecay, gnn_decay, gnn_nodecay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_proj = name.startswith("proj.")
        no_decay = (p.ndim == 1) or name.endswith(".bias") or ("norm" in name.lower())
        if is_proj:
            (proj_nodecay if no_decay else proj_decay).append(p)
        else:
            (gnn_nodecay if no_decay else gnn_decay).append(p)
    return torch.optim.AdamW(
        [
            {"params": proj_decay, "weight_decay": cfg["proj_wd"]},
            {"params": proj_nodecay, "weight_decay": 0.0},
            {"params": gnn_decay, "weight_decay": cfg["gnn_wd"]},
            {"params": gnn_nodecay, "weight_decay": 0.0},
        ],
        lr=cfg["lr"],
    )


def train_single_fold(cfg, fold_idx, fold_x, splits, graphs, fold_of, device, epochs=36, base_seed=42):
    tf = time.time()
    n_tr = len(splits["Train_335"])
    seed = base_seed + 100 * fold_idx
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    tr_idx = [i for i in range(n_tr) if fold_of[i] != fold_idx]
    va_idx = [i for i in range(n_tr) if fold_of[i] == fold_idx]

    model = LearnedBottleneckCompactPlus(
        proj_mode=cfg["proj_mode"],
        proj_drop=cfg["proj_drop"],
        gnn_feat_drop=0.10,
        gnn_dropout=cfg["gnn_dropout"],
        edge_drop=0.15,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = build_optimizer(model, cfg)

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
    best_auc, best_pr, best_ep = 0.0, 0.0, 0
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(tr_idx)
        for b0 in range(0, len(perm), 16):
            b_ids = perm[b0:b0 + 16].tolist()
            bx, bei, bea, by, bidx, gsz = s14b.collate_supergraph_with_batch(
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

        if ep >= 6 and (ep >= 12 or (ep + 1) % 2 == 0):
            va_p = np.concatenate(s14b.predict_batched(model, va_x, va_g, device, batch_size=24))
            auc = float(roc_auc_score(va_y, va_p))
            pr = float(average_precision_score(va_y, va_p))
            sc = 0.5 * (auc + pr)
            if sc > best_score:
                best_score, best_auc, best_pr, best_ep = sc, auc, pr, ep + 1
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    va_probs = s14b.predict_batched(model, va_x, va_g, device, batch_size=24)
    elapsed = time.time() - tf
    return {
        "model": model,
        "n_params": int(n_params),
        "va_idx": va_idx,
        "va_probs": va_probs,
        "best_val_score": 100.0 * best_score,
        "best_val_auroc": 100.0 * best_auc,
        "best_val_auprc": 100.0 * best_pr,
        "best_epoch": int(best_ep),
        "elapsed_sec": float(elapsed),
    }


def save_state(results_dict, preds_dict):
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=2)
    torch.save(preds_dict, OUT_PREDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-epochs", type=int, default=26, help="Epochs per config in Fold-0 val sweep (default: 26)")
    ap.add_argument("--full-epochs", type=int, default=36, help="Epochs per fold in final 5-fold run (default: 36)")
    ap.add_argument("--force", action="store_true", help="Ignore existing checkpoint and re-run from scratch")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, os.cpu_count() or 4))

    print("=" * 108)
    print(f"STEP 15: TUNED END-TO-END LEARNED-PROJECTION BASELINE (ESM-2 650M, EXACT d=28 COMPACT+ HEAD)")
    print(f"Device: {device} | CPU threads: {torch.get_num_threads()} | Sweep epochs: {args.sweep_epochs} | Full epochs: {args.full_epochs}")
    print("=" * 108)

    results = {"fold0_sweep": {}, "best_config": None, "best_5fold": None, "paired_wilcoxon_vs_flagship": None}
    saved_preds = {}
    if not args.force and os.path.isfile(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            results = json.load(f)
        print(f"[RESUME] Loaded existing sweep configs: {list(results.get('fold0_sweep', {}).keys())}")
    if not args.force and os.path.isfile(OUT_PREDS):
        saved_preds = torch.load(OUT_PREDS, map_location="cpu", weights_only=False)

    splits = s14.load_splits()
    _, fold_of = s14.load_crossfit_x55(splits)
    graphs = s14.build_all_graphs(splits)

    # --------------------------------------------------------------------------
    # PART A: Fold-0 Validation Hyperparameter Sweep (Zero Test-Set Exposure!)
    # --------------------------------------------------------------------------
    print(f"\n{'=' * 108}")
    print("PART A: FOLD-0 VALIDATION HYPERPARAMETER SWEEP (Train_335 ONLY — ZERO TEST EXPOSURE)")
    print(f"{'=' * 108}")

    fold0_x = s14.build_raw1307_fold_tensors(splits, fold_of, 0)
    for cfg in SWEEP_CONFIGS:
        cid = cfg["id"]
        if not args.force and cid in results["fold0_sweep"]:
            r = results["fold0_sweep"][cid]
            print(f"  [SKIP] {cid:<34} | Params={r['params']:,} | Val AUC={r['val_auroc']:.2f}% | PR={r['val_auprc']:.2f}% | 0.5*(A+P)={r['val_score']:.2f}% (ep {r['best_epoch']})")
            continue
        out = train_single_fold(cfg, 0, fold0_x, splits, graphs, fold_of, device, epochs=args.sweep_epochs, base_seed=42)
        results["fold0_sweep"][cid] = {
            "config": cfg,
            "params": out["n_params"],
            "val_auroc": out["best_val_auroc"],
            "val_auprc": out["best_val_auprc"],
            "val_score": out["best_val_score"],
            "best_epoch": out["best_epoch"],
            "elapsed_sec": out["elapsed_sec"],
        }
        print(
            f"  [SWEEP] {cid:<34} | Params={out['n_params']:,} | Val AUC={out['best_val_auroc']:.2f}% | "
            f"PR={out['best_val_auprc']:.2f}% | 0.5*(A+P)={out['best_val_score']:.2f}% (ep {out['best_epoch']:2d}, {out['elapsed_sec']:.1f}s)"
        )
        del out["model"]
        gc.collect()
        save_state(results, saved_preds)

    del fold0_x
    gc.collect()

    best_cid = max(results["fold0_sweep"].keys(), key=lambda k: results["fold0_sweep"][k]["val_score"])
    best_cfg = results["fold0_sweep"][best_cid]["config"]
    results["best_config"] = best_cfg
    print(f"\n>>> SELECTED BEST CONFIG (Fold-0 Val): {best_cid} | Val 0.5*(AUC+PR) = {results['fold0_sweep'][best_cid]['val_score']:.2f}%")

    # --------------------------------------------------------------------------
    # PART B: Full 5-Fold Training & Zero-Shot Evaluation of Winning Tuned Config
    # --------------------------------------------------------------------------
    if args.force or results.get("best_5fold") is None or "Tuned_LearnedProj_E2E" not in saved_preds:
        print(f"\n{'=' * 108}")
        print(f"PART B: FULL 5-FOLD EVALUATION OF WINNING CONFIG: {best_cfg['label']}")
        print(f"{'=' * 108}")

        t_5f = time.time()
        n_tr = len(splits["Train_335"])
        oof_preds = [None] * n_tr
        test_accum = {sp: [np.zeros(len(r["labels"]), dtype=np.float64) for r in splits[sp]] for sp in SPLIT_NAMES[1:]}
        n_params = None

        for f in range(5):
            fold_x = s14.build_raw1307_fold_tensors(splits, fold_of, f)
            out = train_single_fold(best_cfg, f, fold_x, splits, graphs, fold_of, device, epochs=args.full_epochs, base_seed=42)
            n_params = out["n_params"]
            for idx, pr in zip(out["va_idx"], out["va_probs"]):
                oof_preds[idx] = pr
            for sp in SPLIT_NAMES[1:]:
                sp_probs = s14b.predict_batched(out["model"], fold_x[sp], graphs[sp], device, batch_size=24)
                for i, pr in enumerate(sp_probs):
                    test_accum[sp][i] += pr / 5.0
            print(
                f"  Fold {f + 1}/5 done in {out['elapsed_sec']:5.1f}s | Best Val AUC={out['best_val_auroc']:.2f}%, "
                f"PR={out['best_val_auprc']:.2f}% (0.5*(A+P)={out['best_val_score']:.2f}%, ep {out['best_epoch']})"
            )
            del fold_x, out["model"]
            gc.collect()

        preds = {"Train_335": oof_preds}
        for sp in SPLIT_NAMES[1:]:
            preds[sp] = [a.astype(np.float32) for a in test_accum[sp]]

        metrics = s14.evaluate_all_splits(splits, preds)
        metrics["params"] = int(n_params)
        metrics["config_id"] = best_cid
        metrics["train_time_sec"] = float(time.time() - t_5f)
        results["best_5fold"] = metrics
        saved_preds["Tuned_LearnedProj_E2E"] = preds
        save_state(results, saved_preds)

    m = results["best_5fold"]
    print(f"\n{'=' * 114}")
    print("FINAL RESULT — TUNED END-TO-END LEARNED-PROJECTION COMPACT+ (ESM-2 650M, EXACT d=28 HEAD)")
    print(f"{'=' * 114}")
    print(
        f"  Config: {best_cid} ({m['params']:,} params)\n"
        f"  Train_335 OOF : AUROC={m['Train_335']['auroc']:.2f}% | AUPRC={m['Train_335']['auprc']:.2f}% | MCC={m['Train_335']['mcc']:.3f}\n"
        f"  Test_60       : AUROC={m['Test_60']['auroc']:.2f}% | AUPRC={m['Test_60']['auprc']:.2f}% | MCC={m['Test_60']['mcc']:.3f} | ECE10={m['Test_60']['ece10']:.4f}\n"
        f"  UBtest_31     : AUROC={m['UBtest_31']['auroc']:.2f}% | AUPRC={m['UBtest_31']['auprc']:.2f}% | MCC={m['UBtest_31']['mcc']:.3f}\n"
        f"  Test_315      : AUROC={m['Test_315']['auroc']:.2f}% | AUPRC={m['Test_315']['auprc']:.2f}% | MCC={m['Test_315']['mcc']:.3f}"
    )

    # Paired Wilcoxon test against Step 14B exact Flagship Compact+ (seed_42)
    if os.path.isfile(s14.OUT_PREDS):
        s14_preds = torch.load(s14.OUT_PREDS, map_location="cpu", weights_only=False)
        ref = s14_preds.get("CompactPlus_seed_42")
        if ref is not None:
            pw = s14.paired_wilcoxon_vs_ref(splits, ref, saved_preds["Tuned_LearnedProj_E2E"])
            results["paired_wilcoxon_vs_flagship"] = pw
            save_state(results, saved_preds)
            t6 = pw["Test_60"]
            u = pw["Unique_Bound_375"]
            ub = pw["UBtest_31"]
            print("\n[PAIRED WILCOXON: FLAGSHIP Compact+ (20K, Ridge Bottleneck) minus TUNED LEARNED-PROJECTION E2E]")
            print(f"  Test_60 (N=60)        : {t6['mean_delta']:+5.2f}% [{t6['ci95'][0]:+5.2f}, {t6['ci95'][1]:+5.2f}] ({t6['wins']}/{t6['n']} wins, p={t6['wilcoxon_p']:.2e})")
            print(f"  UBtest_31 (N=31)      : {ub['mean_delta']:+5.2f}% [{ub['ci95'][0]:+5.2f}, {ub['ci95'][1]:+5.2f}] ({ub['wins']}/{ub['n']} wins, p={ub['wilcoxon_p']:.2e})")
            print(f"  Unique_Bound_375 (375): {u['mean_delta']:+5.2f}% [{u['ci95'][0]:+5.2f}, {u['ci95'][1]:+5.2f}] ({u['wins']}/{u['n']} wins, p={u['wilcoxon_p']:.2e})")

    # Print Sweep Summary Table
    print(f"\n{'=' * 114}")
    print("FOLD-0 HYPERPARAMETER TUNING SWEEP SUMMARY (FOR SUPPORTING INFORMATION TABLE S11)")
    print(f"{'=' * 114}")
    print(f"{'Config ID':<34} | {'Params':>7} | {'Proj WD':>7} | {'Drop':>5} | {'LR':>6} | {'Val AUC':>7} | {'Val PR':>6} | {'0.5(A+P)':>8}")
    print("-" * 114)
    for cfg in SWEEP_CONFIGS:
        cid = cfg["id"]
        r = results["fold0_sweep"][cid]
        star = " *" if cid == best_cid else ""
        print(
            f"{cid:<34} | {r['params']:7,d} | {cfg['proj_wd']:7.2f} | {cfg['proj_drop']:5.2f} | "
            f"{cfg['lr']:6.4f} | {r['val_auroc']:6.2f}% | {r['val_auprc']:5.2f}% | {r['val_score']:7.2f}%{star}"
        )

    print(f"\nSTEP 15 COMPLETE in {(time.time() - t0)/60.0:.1f} min! Saved -> '{OUT_JSON}'")


if __name__ == "__main__":
    main()
