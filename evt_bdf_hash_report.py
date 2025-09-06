
#!/usr/bin/env python3
"""
evt_bdf_hash_report.py
----------------------
Recursively scan a dataset root for `evt.bdf` files, compute SHA-256 hashes,
and extract quick signal stats (length, sfreq, min/max, unique-count preview).
Outputs a CSV summary you can share for debugging.

Usage (PowerShell / CMD):
  python evt_bdf_hash_report.py --root "<DATASET_ROOT>" --out evt_report.csv

Examples:
  python evt_bdf_hash_report.py --root "root" --out evt_report.csv

Notes:
- If MNE can't read an evt.bdf, the script still reports hash + size.
- Stats read only the first channel (most evt.bdf have 1 channel).
"""
import argparse, hashlib, os, sys, csv
from pathlib import Path

def sha256_of_file(path: Path, chunk=1024*1024):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Dataset root (folder that contains 'sourcedata' etc.)")
    ap.add_argument("--out", required=True, help="CSV output path")
    args = ap.parse_args()

    root = Path(args.root)
    evt_files = sorted(root.rglob("evt.bdf"))

    rows = []
    for p in evt_files:
        row = {"file": str(p), "size_bytes": None, "sha256": None,
               "mne_ok": 0, "n_channels": None, "sfreq": None,
               "n_samples_ch0": None, "min_ch0": None, "max_ch0": None,
               "num_changes_ch0": None}
        try:
            row["size_bytes"] = p.stat().st_size
        except Exception:
            pass
        try:
            row["sha256"] = sha256_of_file(p)
        except Exception:
            pass

        # Try MNE stats
        try:
            import mne, numpy as np
            raw = mne.io.read_raw_bdf(p, preload=True, verbose="ERROR")
            row["mne_ok"] = 1
            row["n_channels"] = len(raw.ch_names)
            row["sfreq"] = float(raw.info["sfreq"])
            data, _ = raw.get_data(picks=[0], return_times=True)  # first (and often only) channel
            x = data[0]
            row["n_samples_ch0"] = int(x.size)
            row["min_ch0"] = float(np.min(x))
            row["max_ch0"] = float(np.max(x))
            diff = np.diff(x)
            row["num_changes_ch0"] = int((diff != 0).sum())
        except Exception as e:
            # leave MNE fields as None
            pass

        rows.append(row)

    # Write CSV
    out = Path(args.out)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                           ["file","size_bytes","sha256","mne_ok","n_channels","sfreq","n_samples_ch0","min_ch0","max_ch0","num_changes_ch0"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"Wrote {out} with {len(rows)} files.")

if __name__ == "__main__":
    main()
