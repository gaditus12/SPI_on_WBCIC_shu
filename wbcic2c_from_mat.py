
#!/usr/bin/env python3
"""
wbcic2c_from_mat.py
-------------------
Read WBCIC-SHU *processed* .mat files (derivatives) directly and emit long-format
CSV per subject/session suitable for the univariate pipeline.

Assumes .mat contains:
- an epoched EEG array (channels x samples x trials), e.g. shape (58, 1000, 200)
- a labels vector of length n_trials with values 1/2 or strings 'left'/'right'

Channel names are taken from the MAT file if present; otherwise falls back to the
BIDS sidecar 'task-motorimagery_channels.tsv' (first N EEG rows).

Time vector is built as np.linspace(0, 4.0, n_samples, endpoint=False) because the
processed trials are 4.0 s long. Sampling rate is inferred (n_samples / 4.0).

Usage:
  python wbcic2c_from_mat.py --root <root> --out <csv_dir>
  [--include_channels "C3,Cz,C4,..."] [--exclude_channels "Fp1,Fp2,..."]

It writes files like:
  <out>/WBCIC2C_sub-001_ses-01.csv
"""
import argparse, re
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio

def find_array(matdict, min_trials=100, max_trials=400):
    """Heuristic finder for (channels, samples, trials) EEG array and labels."""
    eeg_key, eeg = None, None
    lab_key, lab = None, None
    ch_names = None

    # Try common keys first
    for k in ["data", "eeg", "EEG", "x", "X"]:
        if k in matdict:
            arr = np.asarray(matdict[k])
            if arr.ndim == 3 and arr.shape[2] >= min_trials and arr.shape[2] <= max_trials:
                eeg_key, eeg = k, arr
                break

    if eeg is None:
        # search
        for k,v in matdict.items():
            if k.startswith("__"): continue
            arr = np.asarray(v)
            if arr.ndim == 3 and arr.shape[2] >= min_trials and arr.shape[2] <= max_trials:
                eeg_key, eeg = k, arr
                break

    # labels
    for k in ["labels","label","y","Y","targets","Labels"]:
        if k in matdict:
            lab = np.asarray(matdict[k]).squeeze()
            lab_key = k
            break
    if lab is None:
        # search 1D vector with length==n_trials
        if eeg is not None:
            n_trials = eeg.shape[2]
            for k,v in matdict.items():
                if k.startswith("__"): continue
                arr = np.asarray(v).squeeze()
                if arr.ndim == 1 and arr.size == n_trials:
                    lab_key, lab = k, arr
                    break

    # channel names (optional)
    for k in ["ch_names","channels","chanlabels","chan_names","labels_ch"]:
        if k in matdict:
            ch = np.asarray(matdict[k]).squeeze()
            try:
                ch_names = [str(x) for x in ch.tolist()]
            except Exception:
                pass
            break

    return (eeg_key, eeg), (lab_key, lab), ch_names

def load_sidecar_channels(sidecar_path: Path, n_ch: int):
    if not sidecar_path.exists():
        return None
    try:
        import pandas as pd
        df = pd.read_csv(sidecar_path, sep="\t")
        if "type" in df.columns:
            df["type"] = df["type"].astype(str).str.strip().str.upper()
            df = df[df["type"] == "EEG"]
        name_col = "name" if "name" in df.columns else df.columns[0]
        names = [str(x).strip() for x in df[name_col].tolist()]
        # If the sidecar has more names than MAT channels, truncate; if fewer, pad.
        if len(names) >= n_ch:
            return names[:n_ch]
        else:
            pad = [f"Ch{k+1}" for k in range(len(names), n_ch)]
            return names + pad
    except Exception:
        return None


def normalize_labels(lab):
    if np.issubdtype(lab.dtype, np.number):
        return np.where(lab.astype(int) == 1, "left", "right")
    low = np.char.lower(lab.astype(str))
    return np.where(np.char.find(low, "left") >= 0, "left", "right")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Dataset root with 'derivatives' folder.")
    ap.add_argument("--glob", default="derivatives/2C dataset_processeddata/**/sub-*_ses-*_task-motorimagery_eeg.mat",
                    help="Glob to find processed MAT files under root.")
    ap.add_argument("--out", required=True, help="Directory to write CSVs.")
    ap.add_argument("--include_channels", type=str, default="", help="Comma list without EEG- prefix.")
    ap.add_argument("--exclude_channels", type=str, default="", help="Comma list without EEG- prefix.")
    ap.add_argument("--sidecar_channels", type=str, default="task-motorimagery_channels.tsv",
                    help="Path to channels.tsv at dataset root (used if MAT lacks names).")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    mats = sorted(root.glob(args.glob))
    if not mats:
        raise SystemExit(f"No MAT files found with pattern {args.glob} under {root}")

    include = {s.strip() for s in args.include_channels.split(",") if s.strip()}
    exclude = {s.strip() for s in args.exclude_channels.split(",") if s.strip()}

    sidecar_path = root / args.sidecar_channels
    print(f"[INFO] sidecar_channels path: {sidecar_path}  exists={sidecar_path.exists()}")


    for mat_path in mats:
        d = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
        (eeg_key, eeg), (lab_key, lab), ch_names = find_array(d)
        if eeg is None or lab is None:
            raise RuntimeError(f"{mat_path.name}: could not locate EEG array and labels (found {eeg_key}, {lab_key}).")
        # expected shape: (channels, samples, trials)
        if eeg.shape[0] < eeg.shape[1] and eeg.shape[1] < eeg.shape[2]:
            pass  # likely (ch, samples, trials)
        elif eeg.shape[-1] == eeg.shape[0]:
            # maybe (trials, samples, channels) -> transpose
            eeg = np.transpose(eeg, (2,1,0))  # (trials, samples, channels)
            eeg = np.transpose(eeg, (2,1,0))  # back to (ch, samples, trials)
        # basics
        n_ch, n_samp, n_trials = eeg.shape
        fs = n_samp / 4.0  # 4.0 s MI window per trial
        t = np.linspace(0, 4.0, n_samp, endpoint=False)

        # channel names
        if (ch_names is None) or (len(ch_names) != n_ch):
            ch_names = load_sidecar_channels(sidecar_path, n_ch) or [f"Ch{idx+1}" for idx in range(n_ch)]

        src = "MAT" if ch_names and not ch_names[0].startswith("Ch") else "SIDECAR/GENERIC"
        print(f"[INFO] {mat_path.name}: using {len(ch_names)} channel names from {src}. First 5: {ch_names[:5]}")

        
        # label text
        labels_txt = normalize_labels(np.asarray(lab).squeeze())
        if labels_txt.size != n_trials:
            raise RuntimeError(f"{mat_path.name}: label length {labels_txt.size} != trials {n_trials}")

        # subject/session
        m = re.search(r"sub-(\d+).*?ses-(\d+)", mat_path.name)
        if not m:
            m = re.search(r"sub-(\d+).*?ses-(\d+)", str(mat_path))
        sub = f"{int(m.group(1)):03d}" if m else "000"
        ses = f"{int(m.group(2)):02d}" if m else "01"

        # include/exclude
        keep_idx = list(range(n_ch))
        if include:
            keep_idx = [i for i, nm in enumerate(ch_names) if nm in include]
            if not keep_idx:
                raise SystemExit(
                    "No channels matched your --include_channels list.\n"
                    f"Requested: {sorted(include)}\n"
                    f"Available: {ch_names[:10]} ... (total {len(ch_names)})\n"
                    "Tip: ensure the sidecar path is correct or pass an absolute path via --sidecar_channels."
                )

        if exclude:
            keep_idx = [i for i in keep_idx if ch_names[i] not in exclude]

        # build long dataframe
        rows = []
        for ep in range(n_trials):
            row = {"subject": sub, "session": ses, "epoch": ep, "label": labels_txt[ep], "time": t}
            for i in keep_idx:
                row[f"EEG-{ch_names[i]}"] = eeg[i, :, ep]
            rows.append(pd.DataFrame(row))
        df = pd.concat(rows, ignore_index=True)

        out_csv = out_dir / f"WBCIC2C_sub-{sub}_ses-{ses}.csv"
        df.to_csv(out_csv, index=False)
        print(f"Wrote {out_csv}  (shape={df.shape}, fs≈{fs:.1f} Hz, channels={len(keep_idx)}/{n_ch})")

if __name__ == "__main__":
    main()
