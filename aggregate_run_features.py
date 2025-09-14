"""
aggregate_run_features.py

Given a *single run folder* (e.g. outputs/runs/pilotcombi),
1) find its summary CSV,
2) filter rows by p-value (default alpha=0.005),
3) gather per-(patient,model,channel) feature importances,
4) combine them into global rankings,
5) produce a channels×models accuracy heatmap and a few helper CSVs.

Usage:
  python aggregate_run_features.py --run_dir <run folder> [--alpha 0.005] [--topk 0]

Outputs (written next to the summary CSV):
  - agg_feature_importance.csv  (feature, score, count, sum_weight, avg_weight, freq)
  - agg_feature_top20.png       (bar chart by score)
  - channel_model_accuracy.csv  (pivot table)
  - channel_model_heatmap.png
  - rows_used.csv               (the exact summary rows that contributed)
  - missing_importances.json    (list of rows that had no feature_importance.csv)

Notes:
- Each per-row importance vector is L1-normalized before aggregation.
- Row weight: w = max(0, acc - 0.5)/0.5  (=> 0 at 50%, 1 at 100%); multiplied by a size weight if n_test present.
- You can optionally keep only the top-K features per row via --topk (0 means use all).
- If your summary filename isn't "summary_all_patients*.csv", the script will auto-detect common variants.
"""

import argparse, json, math, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUMMARY_CANDIDATES = [
    "summary_all_patients.csv",
    "summary_all_patients_combi.csv",
    "summary.csv",
    "all_patients_summary.csv",
]

ACC_COL_CANDIDATES = ["accuracy","acc","test_acc","acc_test","acc_cv","acc_val","avg_acc"]
NTEST_COL_CANDIDATES = ["n_test","n_total","n","test_size"]
PV_COL_CANDIDATES = ["p_value","pval","p","pvalue"]

def find_summary_csv(run_dir: Path) -> Path:
    # Prefer exact matches first, then any CSV starting with summary* in run_dir
    for name in SUMMARY_CANDIDATES:
        p = run_dir / name
        if p.exists():
            return p
    cand = list(run_dir.glob("summary*.csv"))
    if cand:
        cand.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return cand[0]
    raise SystemExit(f"No summary CSV found in {run_dir} (tried {SUMMARY_CANDIDATES} and summary*.csv)")

def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    # try case-insensitive
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in lower:
            return lower[c]
    return None

def read_summary(run_dir: Path):
    sp = find_summary_csv(run_dir)
    df = pd.read_csv(sp)
    # normalize columns
    # essential columns: patient, model, channel, p_value, accuracy
    # allow case insensitivity
    cols_lower = {c.lower(): c for c in df.columns}
    def col(name):
        return cols_lower.get(name, name)
    for need in ["patient","model","channel"]:
        if need not in cols_lower:
            raise SystemExit(f"Summary missing '{need}' column. Found: {df.columns.tolist()}")
    acc_col = pick_col(df, ACC_COL_CANDIDATES)
    if not acc_col:
        raise SystemExit(f"Couldn't locate an accuracy column among {ACC_COL_CANDIDATES}. Found: {df.columns.tolist()}")
    p_col = pick_col(df, PV_COL_CANDIDATES)
    if not p_col:
        # allow running purely on accuracy if no p available
        p_col = None
    ntest_col = pick_col(df, NTEST_COL_CANDIDATES)

    return sp, df, acc_col, p_col, ntest_col

def find_importance_csv(run_dir: Path, pid: int, model: str, channel: str):
    # Expected path: p{pid}_*/model=MODEL/channel=CHANNEL/feature_importance.csv
    patt1 = f"p{pid}_*/**/model={model}/channel={channel}/feature_importance.csv"
    hits = list(run_dir.glob(patt1))
    if not hits:
        # broader: any feature_importance.csv under model=.../channel=...
        hits = list(run_dir.glob(f"**/model={model}/channel={channel}/feature_importance.csv"))
    if not hits:
        return None
    hits.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return hits[0]

def read_importance_csv(path: Path) -> pd.Series | None:
    try:
        df = pd.read_csv(path, index_col=0)
        if df.shape[1] == 0:
            # may be headerless two columns
            df = pd.read_csv(path, header=None, names=["feature","importance"])
            s = pd.Series(df["importance"].values, index=df["feature"].values, dtype=float)
        else:
            col = df.columns[0]
            s = df[col].astype(float)
            s.index = s.index.astype(str)
        s = s.abs()
        s_sum = float(s.sum())
        if s_sum > 0:
            s = s / s_sum
        return s
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="Folder containing a run's summary and model outputs.")
    ap.add_argument("--alpha", type=float, default=0.005, help="p-value threshold to pick rows (if p present).")
    ap.add_argument("--topk", type=int, default=0, help="Keep only top-K features per row before normalization. 0=all.")
    ap.add_argument("--min_acc", type=float, default=0.5, help="Minimum accuracy to include a row.")
    ap.add_argument("--models", type=str, default="", help="Optional comma list of models to include.")
    ap.add_argument("--per_channel", action="store_true", help="Keep feature@channel as key instead of feature only.")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    summary_path, df, acc_col, p_col, ntest_col = read_summary(run_dir)

    # Filter rows
    keep = df[acc_col] >= args.min_acc
    if p_col is not None:
        keep &= df[p_col] < args.alpha
    if args.models:
        allow = set([m.strip() for m in args.models.split(",") if m.strip()])
        keep &= df["model"].isin(allow)
    df_used = df[keep].copy()
    if df_used.empty:
        raise SystemExit("No rows passed filters. Try relaxing --alpha or --min_acc, or check column names.")

    # Row weight: function of accuracy and test size
    def row_weight(row):
        acc = float(row[acc_col])
        w_acc = max(0.0, (acc - 0.5) / 0.5)  # 0 @ 50%, 1 @ 100%
        if ntest_col and ntest_col in row:
            ntest = float(row[ntest_col]) if pd.notnull(row[ntest_col]) else 0.0
            w_size = min(1.0, ntest / 100.0)
        else:
            w_size = 1.0
        return w_acc * w_size

    agg = {}
    counts = {}
    wsum = {}
    missing = []

    for _, r in df_used.iterrows():
        pid = int(r["patient"])
        model = str(r["model"])
        channel = str(r["channel"])
        imp_path = find_importance_csv(run_dir, pid, model, channel)
        if not imp_path:
            missing.append({"patient": pid, "model": model, "channel": channel, "reason": "no_importance_file"})
            continue

        s = read_importance_csv(imp_path)
        if s is None or s.empty:
            missing.append({"patient": pid, "model": model, "channel": channel, "reason": "empty_importance"})
            continue

        if args.topk and args.topk > 0:
            s = s.sort_values(ascending=False).head(args.topk)
            s = s / (s.sum() + 1e-12)

        w = row_weight(r)

        for feat, val in s.items():
            key = f"{feat}@{channel}" if args.per_channel else feat
            agg[key]  = agg.get(key, 0.0) + w * float(val)
            counts[key] = counts.get(key, 0) + 1
            wsum[key] = wsum.get(key, 0.0) + w

    if not agg:
        raise SystemExit("No feature importances could be aggregated (all missing/filtered).")

    out = pd.DataFrame({
        "feature": list(agg.keys()),
        "score": list(agg.values()),
        "count": [counts[k] for k in agg.keys()],
        "sum_weight": [wsum[k] for k in agg.keys()],
    })
    out["avg_weight"] = out["sum_weight"] / out["count"]
    out = out.sort_values("score", ascending=False).reset_index(drop=True)
    out["freq"] = out["count"] / len(df_used)

    base = summary_path.parent
    out_path = base / "agg_feature_importance.csv"
    out.to_csv(out_path, index=False)

    # Plot top-20
    top = out.head(20)
    plt.figure(figsize=(9, 5))
    plt.barh(top["feature"][::-1], top["score"][::-1])
    plt.xlabel("Weighted importance (aggregated)")
    plt.title("Top 20 features (weighted)")
    plt.tight_layout()
    plt.savefig(base / f"agg_feature_top20_{args.alpha}.png", dpi=150)
    plt.close()

    # Channel × model accuracy heatmap (mean across rows)
    try:
        pivot = df.pivot_table(index="channel", columns="model", values=acc_col, aggfunc="mean")
        pivot.to_csv(base / "channel_model_accuracy.csv")
        plt.figure(figsize=(max(6, 0.5*pivot.shape[1]+3), max(6, 0.3*pivot.shape[0]+3)))
        plt.imshow(pivot.values, aspect="auto")
        plt.xticks(range(pivot.shape[1]), pivot.columns, rotation=45, ha="right")
        plt.yticks(range(pivot.shape[0]), pivot.index)
        plt.colorbar(label="Accuracy")
        plt.title("Channel × Model Accuracy (mean)")
        plt.tight_layout()
        plt.savefig(base / "channel_model_heatmap.png", dpi=150)
        plt.close()
    except Exception as e:
        (base / "channel_model_heatmap.ERROR.txt").write_text(str(e))

    # Rows used + missing log
    df_used.to_csv(base / "rows_used.csv", index=False)
    (base / "missing_importances.json").write_text(json.dumps(missing, indent=2))

    print("Done.\n"
          f"- Summary used: {summary_path}\n"
          f"- Aggregated features: {out_path}\n"
          f"- Top-20 plot: {base/'agg_feature_top20.png'}\n"
          f"- Channel×Model heatmap: {base/'channel_model_heatmap.png'}\n"
          f"- Rows used: {base/'rows_used.csv'}\n"
          f"- Missing importances: {base/'missing_importances.json'}")
if __name__ == "__main__":
    main()
