#!/usr/bin/env python3
"""
wbcic2c_univariate.py
---------------------
Per-channel univariate MI pipeline for WBCIC 2C CSVs produced by wbcic2c_ingest.py.
Emits a directory layout compatible with your feature_summarizer.py and graph_maker.py.

Outputs under: --out_root / p{pid}_{task}_{mode} / model=... / channel=...
and a cross-subject summary CSV at: <out_root>/summary_all_patients.csv

NEW:
- --session_combi: Combine all sessions of a patient into one analysis (epochs are renumbered;
  channel set is the intersection across that patient's sessions).
"""
import argparse, json, logging, os, re
from pathlib import Path
from typing import List, Tuple, Dict, Iterable
from datetime import datetime
import numpy as np
import pandas as pd
from tqdm import tqdm

# SciPy / sklearn
from scipy import stats
from scipy.signal import welch
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# ---------- Feature helpers (SPI, bands, etc.) ----------
def infer_fs(times: np.ndarray) -> float:
    dt = np.median(np.diff(times))
    fs = 1.0 / dt
    return float(np.round(fs))

def bandpass_waveform_auto(x: np.ndarray, fs: float, fmin: float, fmax: float) -> np.ndarray:
    """Short zero-phase FIR via MNE for short epochs (safe with few samples)."""
    import mne
    if x.size == 0:
        return x
    if len(x) < int(3 * fs):
        fl = max(31, min(len(x) - 1, int(0.2 * fs)))  # ~0.2 s taps
    else:
        fl = 'auto'
    xf = mne.filter.filter_data(x[np.newaxis, :], sfreq=fs, l_freq=fmin, h_freq=fmax,
                                filter_length=fl, fir_design='firwin', fir_window='hamming',
                                method='fir', verbose='ERROR')
    return xf[0]

def hjorth_params(x: np.ndarray) -> Tuple[float, float]:
    dx = np.diff(x, prepend=x[0])
    ddx = np.diff(dx, prepend=dx[0])
    var0 = np.var(x) + 1e-12
    var1 = np.var(dx) + 1e-12
    var2 = np.var(ddx) + 1e-12
    activity = var0
    mobility = np.sqrt(var1 / var0)
    complexity = np.sqrt((var2 / var1) - (var1 / var0)) if var1 > 0 else 0.0
    return mobility, complexity

def spi50_waveform(x: np.ndarray, fs: float, fmin: float, fmax: float) -> float:
    xb = bandpass_waveform_auto(x, fs, fmin, fmax)
    if xb.size == 0:
        return np.nan
    med = np.median(xb)
    b = (xb > med).astype(np.int8)
    diffs = np.diff(b)
    change_idx = np.where(diffs != 0)[0] + 1
    starts = np.r_[0, change_idx]
    ends = np.r_[change_idx, len(b)]
    runs = ends - starts
    return float(np.std(runs) / (np.mean(runs) + 1e-12))

def spi_states_waveform(x: np.ndarray, fs: float, fmin: float, fmax: float, prefix: str) -> Dict[str, float]:
    xb = bandpass_waveform_auto(x, fs, fmin, fmax)
    if xb.size == 0:
        return {f"{prefix}_s{k}_cv": np.nan for k in range(4)}
    q1, q2, q3 = np.quantile(xb, [0.25, 0.50, 0.75])
    s = np.empty_like(xb, dtype=np.int8)
    s[xb <= q1] = 0
    s[(xb > q1) & (xb <= q2)] = 1
    s[(xb > q2) & (xb <= q3)] = 2
    s[xb > q3] = 3
    diffs = np.diff(s)
    change_idx = np.where(diffs != 0)[0] + 1
    starts = np.r_[0, change_idx]
    ends = np.r_[change_idx, len(s)]
    run_states = s[starts]
    run_lengths = ends - starts
    out = {}
    for k in range(4):
        rl = run_lengths[run_states == k]
        if rl.size == 0:
            out[f"{prefix}_s{k}_cv"] = np.nan
        else:
            out[f"{prefix}_s{k}_cv"] = float(np.std(rl) / (np.mean(rl) + 1e-12))
    return out

def extract_features_for_epoch(
    x: np.ndarray,
    fs: float,
    include_gamma: bool = True,
    spi_bands=None,
    feature_mode: str = "all",
) -> Dict[str, float]:
    import numpy as np
    from scipy.signal import welch

    # --- band edges (no overlap) ---
    bands = {"theta": (4, 7), "mu": (8, 13), "beta": (13, 30)}
    if include_gamma:
        bands["gamma"] = (30, 45)

    feats: Dict[str, float] = {}

    # ===== DOMAIN-10 FEATURES =====
    if feature_mode != "spi_only":
        f, Pxx = welch(x, fs=fs, nperseg=min(256, len(x)), noverlap=None)
        in_band = lambda lo, hi: (f >= lo) & (f < hi)
        mask_total = in_band(4, 45)
        Ptot = np.trapz(Pxx[mask_total], f[mask_total]) + 1e-12

        for name, (lo, hi) in bands.items():
            m = in_band(lo, hi)
            bp = np.trapz(Pxx[m], f[m]) + 1e-12
            feats[f"logvar_{name}"] = float(np.log(bp))
            feats[f"rel_{name}"] = float(bp / Ptot)

        def _hjorth_mob(s):
            v = np.var(s)
            return float(np.sqrt(np.var(np.diff(s)) / (v + 1e-12)))
        def _hjorth_comp(s):
            mob = _hjorth_mob(s)
            mob_d = _hjorth_mob(np.diff(s))
            return float(mob_d / (mob + 1e-12))

        feats["hjorth_mob"] = _hjorth_mob(x)
        feats["hjorth_comp"] = _hjorth_comp(x)

        desired = [
            "hjorth_comp",
            "rel_theta",
            "hjorth_mob",
            "rel_mu",
            "logvar_mu",
            "logvar_beta",
            "logvar_gamma",
            "rel_gamma",
            "logvar_theta",
            "rel_beta",
        ]
        feats = {k: feats[k] for k in desired if k in feats}

    # ===== SPI FEATURES =====
    if spi_bands is None:
        spi_bands = set(bands.keys())

    for name, (lo, hi) in bands.items():
        if name in spi_bands:
            feats[f"spi50_{name}"] = spi50_waveform(x, fs, lo, hi)

    for name, (lo, hi) in bands.items():
        if name in spi_bands:
            feats.update(
                spi_states_waveform(x, fs, lo, hi, prefix=f"spi_states_{name}")
            )

    return feats

def build_feature_table(raw_df: pd.DataFrame, include_gamma=True, use_tqdm=True, spi_bands=None, feature_mode='all') -> Tuple[pd.DataFrame, float]:
    chan_cols = [c for c in raw_df.columns if c.startswith("EEG-")]
    labels_by_epoch = raw_df[["epoch","label"]].drop_duplicates().set_index("epoch")["label"]
    fs = infer_fs(raw_df["time"].values)
    epochs = list(raw_df["epoch"].unique())
    rows = []
    it_epochs = tqdm(epochs, desc="Extracting features (epochs)", leave=False) if use_tqdm else epochs
    for ep in it_epochs:
        seg = raw_df[raw_df["epoch"] == ep]
        it_ch = tqdm(chan_cols, desc=f" epoch {ep} channels", leave=False) if use_tqdm else chan_cols
        for ch in it_ch:
            x = seg[ch].to_numpy()
            # if any NaN in this channel/epoch, skip (prevents feature calc failures)
            if not np.isfinite(x).all():
                continue
            feats = extract_features_for_epoch(x, fs, include_gamma=include_gamma, spi_bands=spi_bands, feature_mode=feature_mode)
            rows.append({"epoch": int(ep), "channel": ch, "label": labels_by_epoch.loc[ep], **feats})
    feat_df = pd.DataFrame(rows)
    return feat_df, fs

# ---------- Modeling helpers ----------
def get_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=80, max_depth=3, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=42),
        "SVM(linear)": SVC(kernel="linear", C=1.0, class_weight="balanced",
                           probability=False, random_state=42,
                           decision_function_shape="ovr"),
        "ElasticNetLogReg": LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.5,
            max_iter=4000, class_weight="balanced",
            random_state=42)
    }

def build_pipelines(models: Dict[str, object], zscore_all: bool = False) -> Dict[str, Pipeline]:
    pipes = {}
    for name, clf in models.items():
        steps = [("imputer", SimpleImputer(strategy="median"))]
        # If --zscore, scale for ALL models (incl. RF). Otherwise keep old behavior.
        if zscore_all or name != "RandomForest":
            steps.append(("scaler", StandardScaler()))
        # SelectKBest is after scaling; fit inside CV (no leakage).
        steps.append(("fs", SelectKBest(score_func=f_classif, k=10)))
        steps.append(("clf", clf))
        pipes[name] = Pipeline(steps)
    return pipes


def binomial_p_value(n_correct: int, n_total: int, p0: float) -> float:
    return float(stats.binom.sf(n_correct-1, n_total, p0))

def select_feature_columns(feat_df: pd.DataFrame, feature_mode: str):
    meta = ["epoch","channel","label"]
    all_cols = [c for c in feat_df.columns if c not in meta]
    spi_cols = [c for c in all_cols if c.startswith("spi50_") or c.startswith("spi_states_")]
    non_spi_cols = [c for c in all_cols if c not in spi_cols]

    if feature_mode == "spi_only":
        chosen = spi_cols
    elif feature_mode == "spi_50":
        chosen = [c for c in all_cols if c.startswith("spi50_")]
    elif feature_mode == "no_spi":
        chosen = non_spi_cols
    elif feature_mode == "domain_spi_50":
        chosen = non_spi_cols + [c for c in all_cols if c.startswith("spi50_")]
    elif feature_mode == "domain_noise":
        # use domain only here; noise gets added inside CV
        chosen = non_spi_cols
    else:
        chosen = non_spi_cols + spi_cols

    if len(chosen) == 0:
        raise ValueError(f"No features selected for mode '{feature_mode}'.")
    return chosen


def choose_outer_splits(y: np.ndarray, max_splits=5) -> int:
    _, counts = np.unique(y, return_counts=True)
    min_per_class = counts.min()
    return max(2, min(max_splits, int(min_per_class)))

def run_univariate_channel(
    feat_df: pd.DataFrame, channel: str, out_dir: Path, label_encoder: LabelEncoder,
    feature_cols: List[str], p0: float, k_grid=(5,8,10), use_tqdm=True,
    zscore_all: bool = False, feature_mode: str = "all"
):
    ch_df = feat_df[feat_df["channel"] == channel].reset_index(drop=True)
    if ch_df.empty:
        return []
    y = label_encoder.transform(ch_df["label"].values)

    # Base X from selected feature columns
    X_base = ch_df[feature_cols].to_numpy()

    # ----- Build label-independent but structured noise if requested -----
    noise_full = None
    if feature_mode == "domain_noise":
        # Identify how many SPI columns exist for this channel to match count (usually 20)
        all_cols = [c for c in feat_df.columns if c not in ["epoch","channel","label"]]
        spi_cols = [c for c in all_cols if c.startswith("spi50_") or c.startswith("spi_states_")]
        n_noise = max(1, len(spi_cols))  # fallback to >=1
        n_rows = len(ch_df)

        # Use the SPI column stats to match scale; if missing, default to 0/1
        if spi_cols:
            spi_mat = ch_df[spi_cols].to_numpy()
            col_means = np.nan_to_num(np.nanmean(spi_mat, axis=0), nan=0.0)
            col_stds  = np.nan_to_num(np.nanstd(spi_mat, axis=0),  nan=1.0)
        else:
            col_means = np.zeros(n_noise)
            col_stds  = np.ones(n_noise)

        # Correlated Gaussian noise (rho=0.5 off-diagonal) for plausibility/confusability
        rho = 0.5
        Sigma = np.full((n_noise, n_noise), rho, dtype=float)
        np.fill_diagonal(Sigma, 1.0)

        rng = np.random.RandomState(42)  # deterministic per channel for reproducibility
        Z = rng.multivariate_normal(mean=np.zeros(n_noise), cov=Sigma, size=n_rows)

        # Match marginal scale of SPI features
        # If counts differ (shouldn't), broadcast safely
        scale = (col_stds[:n_noise] if len(col_stds) >= n_noise else np.pad(col_stds, (0, n_noise-len(col_stds)), constant_values=1.0))
        shift = (col_means[:n_noise] if len(col_means) >= n_noise else np.pad(col_means, (0, n_noise-len(col_means)), constant_values=0.0))
        noise_full = Z * scale + shift

        # Concatenate to domain base
        X = np.hstack([X_base, noise_full])
    else:
        X = X_base
    # --------------------------------------------------------------------

    n_splits = choose_outer_splits(y, max_splits=5)
    models = get_models()
    pipes = build_pipelines(models, zscore_all=zscore_all)

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    gs = GridSearchCV(pipes[list(models.keys())[0]], {"fs__k": list(k_grid)}, cv=inner,
                      scoring="accuracy", n_jobs=-1, refit=True)  # template; we'll overwrite per model below

    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for model_name, pipe in pipes.items():
        y_true_all, y_pred_all = [], []
        fold_importances = []

        for tr, te in outer.split(X, y):
            # No label leakage: noise_full (if any) was generated without labels and is sliced here.
            # Grid search per-fold
            gs = GridSearchCV(pipe, {"fs__k": list(k_grid)}, cv=inner,
                              scoring="accuracy", n_jobs=-1, refit=True)
            gs.fit(X[tr], y[tr])
            best_pipe = gs.best_estimator_
            y_pred = best_pipe.predict(X[te])

            y_true_all.extend(y[te]); y_pred_all.extend(y_pred)

            try:
                fs = best_pipe.named_steps["fs"]
                mask = fs.get_support()
                imp = pd.Series(mask.astype(int), index=[*feature_cols] + ([] if noise_full is None else [f"noise_{i}" for i in range(noise_full.shape[1])]))
                fold_importances.append(imp)
            except Exception:
                pass

        acc = accuracy_score(y_true_all, y_pred_all)
        f1m = f1_score(y_true_all, y_pred_all, average="macro")
        n_total = len(y_true_all)
        n_correct = int(np.sum(np.array(y_true_all) == np.array(y_pred_all)))
        pval = binomial_p_value(n_correct, n_total, p0=p0)

        ch_dir = out_dir / f"model={model_name}" / f"channel={channel}"
        ch_dir.mkdir(parents=True, exist_ok=True)
        if fold_importances:
            mean_imp = pd.concat(fold_importances, axis=1).mean(axis=1).sort_values(ascending=False)
            mean_imp.to_csv(ch_dir / "feature_importance.csv", header=["importance"])

        rows.append({
            "model": model_name, "channel": channel,
            "accuracy": float(acc), "f1_macro": float(f1m),
            "n_total": int(n_total), "n_correct": int(n_correct), "p_value": float(pval)
        })

    return rows


def mode_label(feature_mode: str) -> str:
    return {
        "all":"combi",
        "spi_only":"spi_only",
        "no_spi":"no_spi",
        "spi_50":"spi_50",
        "domain_spi_50":"domain_spi_50",
        "domain_noise":"domain_noise",
    }[feature_mode]


def patient_out_dir(root_out: Path, pid: int, binary: bool, feature_mode: str) -> Tuple[Path, str]:
    tag = f"p{pid}_{'binary' if binary else 'multiclass'}_{mode_label(feature_mode)}"
    d = root_out / tag
    d.mkdir(parents=True, exist_ok=True)
    return d, tag

def parse_subjects_arg(arg: str) -> List[str]:
    if arg.lower() == "all":
        return ["all"]
    return [s.strip() for s in arg.split(",") if s.strip()]

def parse_pid_sid_from_name(name: str) -> Tuple[int, int]:
    m = re.search(r"sub-(\d+)_ses-(\d+)", name)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))

def intersect_channels_across(files: Iterable[Path], include: set, exclude: set) -> List[str]:
    """Return the intersection of EEG-* columns across given CSVs after include/exclude filtering."""
    common = None
    for fp in files:
        df_head = pd.read_csv(fp, nrows=1)
        chans = [c for c in df_head.columns if c.startswith("EEG-")]
        if include:
            chans = [c for c in chans if c.replace("EEG-","") in include]
        if exclude:
            chans = [c for c in chans if c.replace("EEG-","") not in exclude]
        s = set(chans)
        common = s if common is None else (common & s)
    return sorted(common or [])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_dir", type=str, required=True, help="Folder with WBCIC2C_sub-xxx_ses-yy.csv files (from ingest).")
    ap.add_argument("--subjects", type=str, default="all", help='Either "all" or comma list like 001,002.')
    ap.add_argument("--binary", action="store_true", help="Binary left/right (default on).")
    ap.add_argument("--include_channels", type=str, default="", help="Optional include filter (comma list, matches CSV column suffixes).")
    ap.add_argument("--exclude_channels", type=str, default="", help="Optional exclude filter.")
    ap.add_argument("--include_gamma", type=int, default=1, help="Include gamma band in SPI + domain features (1/0).")
    ap.add_argument(
        "--feature_mode", type=str, default="all",
        choices=["all","spi_only","no_spi","domain_spi_50","spi_50","domain_noise"],
        help="Feature set: all = domain+SPI, spi_only = SPI only, no_spi = domain only, domain_noise = domain + label-independent noise."
    )

    ap.add_argument("--spi_bands", type=str, default="", help="Comma-separated bands for SPI (theta,mu,beta,gamma). If empty: all.")
    ap.add_argument("--out_root", type=str, required=True, help="Output root (e.g., outputs/runs/2025-09-05_2C_spiOnly_ds250_car_ch10).")
    ap.add_argument("--run_tag", type=str, default="", help="Optional extra tag for the run_id.")
    ap.add_argument("--no_tqdm", action="store_true", help="Disable progress bars.")
    ap.add_argument("--verbose", action="store_true", help="Verbose logging (DEBUG).")
    ap.add_argument("-z", "--zscore", action="store_true",
                    help="Z-score features within each CV training fold (no label leakage).")
    ap.add_argument("--session_combi", action="store_true",
                    help="Combine all sessions per patient into a single analysis (intersects channel set; renumbers epochs).")
    args = ap.parse_args()

    # Build a human-readable run_id (kept for provenance)
    ch_list = [s.strip() for s in args.include_channels.split(",") if s.strip()]
    ch_tag = f"ch{len(ch_list) if ch_list else 'All'}"
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_id = args.run_tag or f"{ts}_2C_{args.feature_mode}_{ch_tag}"

    # Redirect provenance under this run directory
    run_dir = Path(args.out_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save run config
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    csv_dir = Path(args.csv_dir)
    out_root = Path(args.out_root); out_root.mkdir(parents=True, exist_ok=True)

    # Persist config/provenance at out_root too (legacy)
    cfg = vars(args).copy()
    (out_root / "config.json").write_text(json.dumps(cfg, indent=2))

    include = {s.strip() for s in args.include_channels.split(",") if s.strip()}
    exclude = {s.strip() for s in args.exclude_channels.split(",") if s.strip()}

    # Collect CSVs
    files = sorted(csv_dir.glob("WBCIC2C_sub-*_ses-*.csv"))
    if args.subjects.lower() != "all":
        keep = {s.strip() for s in args.subjects.split(",") if s.strip()}
        files = [p for p in files if any(re.search(fr"sub-({s})", p.name) for s in keep)]
    if not files:
        raise SystemExit(f"No CSV files found in {csv_dir} (subjects filter={args.subjects}).")

    # Helper to parse subject/session
    parsed = [(p,)+parse_pid_sid_from_name(p.name) for p in files]
    parsed = [(p, pid, sid) for (p, pid, sid) in parsed if pid is not None]

    all_rows = []

    if args.session_combi:
        logging.info("Running in --session_combi mode: combining sessions per patient.")
        if args.zscore:
            logging.info("Z-scoring features inside CV folds (no leakage).")

        # Group files by patient
        by_patient: Dict[int, List[Path]] = {}
        for p, pid, sid in parsed:
            by_patient.setdefault(pid, []).append(p)

        for pid in tqdm(sorted(by_patient.keys()), desc="Patients"):
            patient_files = sorted(by_patient[pid])
            patient_dir, tag = patient_out_dir(out_root, pid, args.binary, args.feature_mode)

            # Intersect channels across sessions for this patient (after include/exclude)
            common_chans = intersect_channels_across(patient_files, include, exclude)
            if not common_chans:
                logging.warning(f"Patient {pid}: no common EEG-* channels across sessions after include/exclude; skipping.")
                continue

            # Build combined raw with unique epochs
            combined = []
            epoch_offset = 0
            for p in patient_files:
                raw = pd.read_csv(p)
                if args.binary:
                    raw = raw[raw["label"].isin(["left","right"])].copy()

                # Filter channels to intersection
                use = ["epoch","label","time"] + common_chans
                missing = [c for c in use if c not in raw.columns]
                if missing:
                    # Shouldn't happen because we intersected, but guard anyway.
                    logging.debug(f"{p.name}: missing expected columns {missing}; skipping this session for Patient {pid}.")
                    continue

                # Make epoch ids unique across sessions
                max_ep = int(raw["epoch"].max()) if len(raw) else -1
                raw = raw[use].copy()
                raw["epoch"] = raw["epoch"].astype(int) + epoch_offset
                epoch_offset += (max_ep + 1) if max_ep >= 0 else 0

                combined.append(raw)

            if not combined:
                logging.warning(f"Patient {pid}: no usable sessions after filtering; skipping.")
                continue

            raw_combined = pd.concat(combined, ignore_index=True)

            # Build features
            spi_bands = None
            if args.spi_bands and args.spi_bands.strip().lower() not in {"", "all", "auto"}:
                toks = [t.strip().lower() for t in args.spi_bands.split(",") if t.strip()]
                allowed = {"theta","mu","beta","gamma"}
                spi_bands = {t for t in toks if t in allowed}
                if "gamma" in spi_bands and not args.include_gamma:
                    logging.warning("`--spi_bands` includes 'gamma' but --include_gamma=0; ignoring 'gamma'.")
                    spi_bands.discard("gamma")

            feat_df, fs = build_feature_table(raw_combined, include_gamma=bool(args.include_gamma),
                                              use_tqdm=not args.no_tqdm, spi_bands=spi_bands,
                                              feature_mode=args.feature_mode)

            if feat_df.empty:
                logging.warning(f"Patient {pid}: feature table is empty after combination; skipping.")
                continue

            # Label encoder and baseline chance
            le = LabelEncoder().fit(feat_df["label"])
            p0 = 1.0 / len(le.classes_)

            # Feature columns
            feature_cols = select_feature_columns(feat_df, args.feature_mode)

            # Per-channel loop (combined sessions)
            res_rows = []
            for ch in sorted(feat_df["channel"].unique()):
                ch_out_dir = patient_dir / "model_outputs"
                rows = run_univariate_channel(feat_df, ch, ch_out_dir, le, feature_cols, p0=p0,
                                              k_grid=(5,8,10), use_tqdm=not args.no_tqdm, zscore_all=args.zscore,feature_mode=args.feature_mode)
                for r in rows:
                    r["patient"] = pid
                    r["session"] = "all"   # mark as combined
                    r["task"] = "binary" if args.binary else "multiclass"
                    r["feature_mode"] = args.feature_mode
                    res_rows.append(r)

            # Per-patient summary.csv
            if res_rows:
                pd.DataFrame(res_rows).sort_values(["model","accuracy"], ascending=[True, False]) \
                    .to_csv(patient_dir / "summary.csv", index=False)
                all_rows.extend(res_rows)

    else:
        # Original per-session behavior
        for p, pid, sid in tqdm(parsed, desc="Subjects"):
            patient_dir, tag = patient_out_dir(out_root, pid, args.binary, args.feature_mode)

            raw = pd.read_csv(p)
            # Filter to binary left/right (labels are 'left'/'right' from ingest)
            if args.binary:
                raw = raw[raw["label"].isin(["left","right"])].copy()
            # Channel include/exclude
            chan_cols = [c for c in raw.columns if c.startswith("EEG-")]
            include_set = {s.strip() for s in args.include_channels.split(",") if s.strip()}
            exclude_set = {s.strip() for s in args.exclude_channels.split(",") if s.strip()}
            if include_set:
                chan_cols = [c for c in chan_cols if c.replace("EEG-","") in include_set]
            if exclude_set:
                chan_cols = [c for c in chan_cols if c.replace("EEG-","") not in exclude_set]
            # Rebuild raw with selected columns for feature extraction
            use = ["epoch","label","time"] + chan_cols
            raw = raw[use]

            # Build features
            spi_bands = None
            if args.spi_bands and args.spi_bands.strip().lower() not in {"", "all", "auto"}:
                toks = [t.strip().lower() for t in args.spi_bands.split(",") if t.strip()]
                allowed = {"theta","mu","beta","gamma"}
                spi_bands = {t for t in toks if t in allowed}
                if "gamma" in spi_bands and not args.include_gamma:
                    logging.warning("`--spi_bands` includes 'gamma' but --include_gamma=0; ignoring 'gamma'.")
                    spi_bands.discard("gamma")

            feat_df, fs = build_feature_table(raw, include_gamma=bool(args.include_gamma), use_tqdm=not args.no_tqdm,
                                              spi_bands=spi_bands, feature_mode=args.feature_mode)

            if feat_df.empty:
                logging.warning(f"{p.name}: feature table is empty; skipping.")
                continue

            # Label encoder and baseline chance
            le = LabelEncoder().fit(feat_df["label"])
            p0 = 1.0 / len(le.classes_)

            # Feature columns
            feature_cols = select_feature_columns(feat_df, args.feature_mode)
            # Per-channel loop
            res_rows = []
            for ch in sorted(feat_df["channel"].unique()):
                ch_out_dir = patient_dir / "model_outputs"  # base container (compat with your summarizer expects deeper dirs)
                rows = run_univariate_channel(feat_df, ch, ch_out_dir, le, feature_cols, p0=p0, k_grid=(5,8,10), use_tqdm=not args.no_tqdm, zscore_all=args.zscore, feature_mode=args.feature_mode)
                for r in rows:
                    r["patient"] = pid
                    r["session"] = sid
                    r["task"] = "binary" if args.binary else "multiclass"
                    r["feature_mode"] = args.feature_mode
                    res_rows.append(r)

            # Per-patient summary.csv
            if res_rows:
                pd.DataFrame(res_rows).sort_values(["model","accuracy"], ascending=[True, False]).to_csv(patient_dir / "summary.csv", index=False)
                all_rows.extend(res_rows)

    # Cross-subject summary
    if all_rows:
        df_all = pd.DataFrame(all_rows)
        sort_cols = ["patient","model","accuracy"] if "session" not in df_all.columns else ["patient","model","accuracy"]
        df_all.sort_values(sort_cols, ascending=[True, True, False]).to_csv(out_root / "summary_all_patients.csv", index=False)

    logging.info("Done.")

if __name__ == "__main__":
    main()
