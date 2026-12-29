"""Train routers on saved NFCorpus train/dev label CSVs and evaluate on held-out test.

Computes:
- TF-IDF + LogReg router across multiple seeds (saved best seed by dev accuracy)
- Optional BertRouter (bert-base-uncased) across seeds (best checkpoint by dev accuracy)
- All 5 strategies on official test split: bm25, light, heavy, oracle, adaptive
- Router overhead (mean & median ms/query), route distributions, variance across seeds
- Paired bootstrap (10,000 resamples) and Wilcoxon signed-rank p-values on held-out nDCG@10
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.experiments import QueryLabel, evaluate
from app.metrics import utilities
from app.router import N_CLASSES, STRATEGIES, BertRouter, TfidfLogRegRouter, choose


def _load_labels(path: Path) -> list[QueryLabel]:
    out: list[QueryLabel] = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out.append(
                QueryLabel(
                    qid=row["qid"],
                    query=row["query"],
                    ndcg=[float(row[f"{s}_ndcg"]) for s in STRATEGIES],
                    mrr=[float(row[f"{s}_mrr"]) for s in STRATEGIES],
                    eff=[float(row[f"{s}_effectiveness"]) for s in STRATEGIES],
                    latency=[float(row[f"{s}_latency"]) for s in STRATEGIES],
                    utility=[float(row[f"{s}_utility"]) for s in STRATEGIES],
                    label=int(row["class"]),
                )
            )
    return out


def _relabel_with_lambda(labels: list[QueryLabel], lam: float) -> list[QueryLabel]:
    out: list[QueryLabel] = []
    for l in labels:
        u = utilities(l.eff, l.latency, lam)
        best = max(range(N_CLASSES), key=lambda c: (u[c], -c))
        out.append(QueryLabel(l.qid, l.query, l.ndcg, l.mrr, l.eff, l.latency, u, best))
    return out


def _paired_tests(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 42) -> dict:
    """Two-sided paired bootstrap and Wilcoxon signed-rank test on per-query differences (a - b)."""
    from scipy.stats import wilcoxon

    diffs = [x - y for x, y in zip(a, b)]
    mean_diff = statistics.fmean(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    boot_means = [statistics.fmean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot)]
    boot_means.sort()
    ci_lo = boot_means[int(0.025 * n_boot)]
    ci_hi = boot_means[int(0.975 * n_boot)]
    # Two-sided bootstrap p-value under null centered at 0
    centered_p = min(
        1.0,
        2.0
        * min(
            sum(m <= 0 for m in boot_means) / n_boot,
            sum(m >= 0 for m in boot_means) / n_boot,
        ),
    )
    if all(d == 0 for d in diffs):
        wilcoxon_p = 1.0
    else:
        wilcoxon_p = float(wilcoxon(diffs, zero_method="wilcox").pvalue)
    return {
        "mean_diff": round(mean_diff, 5),
        "bootstrap_95ci": [round(ci_lo, 5), round(ci_hi, 5)],
        "bootstrap_p": round(centered_p, 5),
        "wilcoxon_p": round(wilcoxon_p, 5),
    }


def _eval_detailed(labels: list[QueryLabel], router, min_confidence: float = 0.0) -> dict:
    report = evaluate(labels, router, min_confidence=min_confidence)
    chosen, overheads = [], []
    for l in labels:
        t0 = time.perf_counter()
        probs = router.predict_proba(l.query)
        overheads.append(time.perf_counter() - t0)
        chosen.append(choose(probs, min_confidence)[0])
    adaptive_ndcg = [l.ndcg[c] for l, c in zip(labels, chosen)]
    report["router_median_overhead_ms"] = round(statistics.median(overheads) * 1000, 3)
    report["router_mean_overhead_ms"] = round(statistics.fmean(overheads) * 1000, 3)
    report["significance_vs_adaptive_ndcg10"] = {
        name: _paired_tests(adaptive_ndcg, [l.ndcg[c] for l in labels])
        for c, name in enumerate(STRATEGIES)
    }
    return report


def _print_table(title: str, ev: dict) -> None:
    print(f"\n=== {title} (n={ev['n_queries']}) ===")
    print(f"{'strategy':10s} {'nDCG@10':>8s} {'MRR@10':>8s} {'mean ms':>9s} {'median ms':>10s}")
    for name, s in ev["strategies"].items():
        print(f"{name:10s} {s['ndcg@10']:8.4f} {s['mrr@10']:8.4f} {s['mean_latency_ms']:9.3f} {s['median_latency_ms']:10.3f}")
    print(f"oracle dist  : {ev['oracle_distribution']}")
    print(f"adaptive dist: {ev['adaptive_distribution']}  (acc vs oracle={ev['router_accuracy_vs_oracle']})")
    print(f"router OH ms : mean={ev['router_mean_overhead_ms']:.3f}  median={ev['router_median_overhead_ms']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels-dir", default=str(ROOT / "results" / "nfcorpus_full"))
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    ap.add_argument("--out", default=str(ROOT / "results" / "nfcorpus_eval.json"))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--with-bert", action="store_true")
    ap.add_argument("--bert-epochs", type=int, default=6)
    ap.add_argument("--bert-seeds", default="0,1,2")
    ap.add_argument("--offline", action="store_true", default=True)
    args = ap.parse_args()

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    labels_dir = Path(args.labels_dir)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_labels = _load_labels(labels_dir / "labels_train.csv")
    dev_labels = _load_labels(labels_dir / "labels_dev.csv")
    test_labels = _load_labels(labels_dir / "labels_test.csv")

    assert not ({l.qid for l in train_labels} & {l.qid for l in dev_labels})
    assert not ({l.qid for l in train_labels} & {l.qid for l in test_labels})
    assert not ({l.qid for l in dev_labels} & {l.qid for l in test_labels})

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    results: dict = {
        "splits": {"train": len(train_labels), "dev": len(dev_labels), "test": len(test_labels)},
        "label_distributions": {
            sp: {STRATEGIES[c]: sum(l.label == c for l in data) for c in range(N_CLASSES)}
            for sp, data in (("train", train_labels), ("dev", dev_labels), ("test", test_labels))
        },
        "tfidf_runs": [],
    }

    # --- TF-IDF + LogisticRegression across seeds (select best by DEV accuracy) ---
    best_tfidf = None
    best_dev_acc = -1.0
    for seed in seeds:
        router = TfidfLogRegRouter(balance="downsample", seed=seed)
        fit_info = router.fit([l.query for l in train_labels], [l.label for l in train_labels])
        dev_ev = evaluate(dev_labels, router)
        test_ev = _eval_detailed(test_labels, router)
        run = {
            "seed": seed,
            "fit": fit_info,
            "dev_accuracy_vs_oracle": dev_ev["router_accuracy_vs_oracle"],
            "dev_adaptive": dev_ev["strategies"]["adaptive"],
            "test_evaluation": test_ev,
        }
        results["tfidf_runs"].append(run)
        if dev_ev["router_accuracy_vs_oracle"] > best_dev_acc:
            best_dev_acc = dev_ev["router_accuracy_vs_oracle"]
            best_tfidf = (seed, router, test_ev)

    tfidf_ndcgs = [r["test_evaluation"]["strategies"]["adaptive"]["ndcg@10"] for r in results["tfidf_runs"]]
    tfidf_accs = [r["test_evaluation"]["router_accuracy_vs_oracle"] for r in results["tfidf_runs"]]
    results["tfidf_summary"] = {
        "seeds": seeds,
        "selected_seed_by_dev": best_tfidf[0],
        "test_adaptive_ndcg10_mean": round(statistics.fmean(tfidf_ndcgs), 4),
        "test_adaptive_ndcg10_std": round(statistics.stdev(tfidf_ndcgs), 4) if len(tfidf_ndcgs) > 1 else 0.0,
        "test_accuracy_mean": round(statistics.fmean(tfidf_accs), 4),
        "test_accuracy_std": round(statistics.stdev(tfidf_accs), 4) if len(tfidf_accs) > 1 else 0.0,
        "selected_test_evaluation": best_tfidf[2],
    }
    tfidf_path = models_dir / "tfidf_router.joblib"
    best_tfidf[1].save(tfidf_path)
    results["tfidf_saved_to"] = str(tfidf_path)
    _print_table(f"TF-IDF Router (selected seed={best_tfidf[0]} by dev)", best_tfidf[2])
    print(
        f"TF-IDF across seeds {seeds}: nDCG@10 = {results['tfidf_summary']['test_adaptive_ndcg10_mean']:.4f} "
        f"+/- {results['tfidf_summary']['test_adaptive_ndcg10_std']:.4f}, "
        f"acc = {results['tfidf_summary']['test_accuracy_mean']:.4f} +/- {results['tfidf_summary']['test_accuracy_std']:.4f}"
    )

    # --- Optional lambda sweep on TF-IDF (uses saved latencies/effs, no GPU) ---
    sweep = {}
    for lam in (0.0, 0.05, 0.2):
        tr_l = _relabel_with_lambda(train_labels, lam)
        dv_l = _relabel_with_lambda(dev_labels, lam)
        te_l = _relabel_with_lambda(test_labels, lam)
        r = TfidfLogRegRouter(balance="downsample", seed=0)
        r.fit([l.query for l in tr_l], [l.label for l in tr_l])
        te_ev = evaluate(te_l, r)
        sweep[str(lam)] = {
            "train_label_dist": {STRATEGIES[c]: sum(l.label == c for l in tr_l) for c in range(N_CLASSES)},
            "oracle": te_ev["strategies"]["oracle"],
            "adaptive": te_ev["strategies"]["adaptive"],
            "adaptive_dist": te_ev["adaptive_distribution"],
            "accuracy_vs_oracle": te_ev["router_accuracy_vs_oracle"],
        }
    results["lambda_sweep_tfidf_seed0"] = sweep

    # --- Optional BertRouter (paper's bert-base-uncased router) ---
    if args.with_bert:
        import torch
        from app.router import downsample_to_minority

        bert_seeds = [int(s.strip()) for s in args.bert_seeds.split(",") if s.strip()]
        results["bert_runs"] = []
        best_bert = None
        best_bert_dev = -1.0
        for seed in bert_seeds:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            # Train on downsampled official train; select best epoch using official dev split (no train leakage).
            tq, tl = downsample_to_minority([l.query for l in train_labels], [l.label for l in train_labels], seed=seed)
            router = BertRouter(model_name="bert-base-uncased", max_length=64, device="cuda")
            router._setup("bert-base-uncased")
            opt = torch.optim.AdamW(router._model.parameters(), lr=3e-5)
            rng = random.Random(seed)
            best_acc, best_state = -1.0, None
            t0 = time.perf_counter()
            for ep in range(1, args.bert_epochs + 1):
                router._model.train()
                perm = list(range(len(tq)))
                rng.shuffle(perm)
                for s in range(0, len(perm), 32):
                    batch = perm[s : s + 32]
                    enc = router._encode([tq[i] for i in batch])
                    y = torch.tensor([tl[i] for i in batch], device=router.device)
                    loss = router._model(**enc, labels=y).loss
                    loss.backward()
                    opt.step()
                    opt.zero_grad()
                dev_acc = router._accuracy([l.query for l in dev_labels], [l.label for l in dev_labels])
                if dev_acc > best_acc:
                    best_acc = dev_acc
                    best_state = {k: v.detach().cpu().clone() for k, v in router._model.state_dict().items()}
                print(f"  [bert seed={seed}] epoch {ep}/{args.bert_epochs} dev_acc={dev_acc:.4f} (best={best_acc:.4f})", flush=True)
            if best_state is not None:
                router._model.load_state_dict(best_state)
            train_s = time.perf_counter() - t0
            test_ev = _eval_detailed(test_labels, router)
            results["bert_runs"].append(
                {
                    "seed": seed,
                    "epochs": args.bert_epochs,
                    "train_samples_downsampled": len(tq),
                    "train_seconds": round(train_s, 2),
                    "best_dev_accuracy": round(best_acc, 4),
                    "test_evaluation": test_ev,
                }
            )
            if best_acc > best_bert_dev:
                best_bert_dev = best_acc
                if best_bert is not None:
                    del best_bert[1]
                best_bert = (seed, router, test_ev)
            else:
                del router
            torch.cuda.empty_cache()

        bert_ndcgs = [r["test_evaluation"]["strategies"]["adaptive"]["ndcg@10"] for r in results["bert_runs"]]
        bert_accs = [r["test_evaluation"]["router_accuracy_vs_oracle"] for r in results["bert_runs"]]
        results["bert_summary"] = {
            "seeds": bert_seeds,
            "epochs": args.bert_epochs,
            "selected_seed_by_dev": best_bert[0],
            "test_adaptive_ndcg10_mean": round(statistics.fmean(bert_ndcgs), 4),
            "test_adaptive_ndcg10_std": round(statistics.stdev(bert_ndcgs), 4) if len(bert_ndcgs) > 1 else 0.0,
            "test_accuracy_mean": round(statistics.fmean(bert_accs), 4),
            "test_accuracy_std": round(statistics.stdev(bert_accs), 4) if len(bert_accs) > 1 else 0.0,
            "selected_test_evaluation": best_bert[2],
        }
        bert_dir = models_dir / "bert_router"
        best_bert[1].save(bert_dir)
        results["bert_saved_to"] = str(bert_dir)
        _print_table(f"BERT Router (selected seed={best_bert[0]} by dev)", best_bert[2])
        print(
            f"BERT across seeds {bert_seeds}: nDCG@10 = {results['bert_summary']['test_adaptive_ndcg10_mean']:.4f} "
            f"+/- {results['bert_summary']['test_adaptive_ndcg10_std']:.4f}, "
            f"acc = {results['bert_summary']['test_accuracy_mean']:.4f} +/- {results['bert_summary']['test_accuracy_std']:.4f}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full evaluation -> {out_path}")


if __name__ == "__main__":
    main()
