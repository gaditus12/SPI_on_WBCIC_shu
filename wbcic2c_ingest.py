
#!/usr/bin/env python3
"""
wbcic2c_ingest.py
-----------------
Ingest WBCIC_SHU Motor Imagery (2C) BDF recordings into a long CSV format
that the univariate per-channel pipeline expects.

It will:
- Find BDFs under --root (recursively). Typical layout:
    <root>/sourcedata/2C dataset/sub-001/ses-01/eeg/data.bdf
- Extract MI events (left/right) from the BioSemi Status channel or annotations
- Epoch the *full* MI window (default 0..4.0 s after MI onset)
- Downsample to --downsample Hz (default 250)
- Re-reference to common average (CAR)
- Drop non-EEG channels; allow include/exclude channel lists
- Save one CSV per subject/session with columns:
    subject,session,epoch,label,time,EEG-<ch1>,EEG-<ch2>,...

Example:
    python wbcic2c_ingest.py --root "/path/to/WBCIC_MI_2C" --subjects 001,002,003 --out ./outputs/runs/pilot/csv

Notes:
- If event codes differ, override with --event-left/--event-right (defaults 1 and 2)
- If a separate evt.bdf exists, we try to read events from it as a fallback.
"""
import argparse, json, os, re, sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import mne

def find_bdfs(root: Path, subjects: Optional[List[str]] = None) -> List[Tuple[Path, Optional[Path], str, str]]:
    """
    Return list of tuples: (data_bdf, evt_bdf_or_None, subject, session)
    """
    hits = []
    for p in root.rglob("data.bdf"):
        parts = p.parts
        sub = next((s for s in parts if s.startswith("sub-")), None)
        ses = next((s for s in parts if s.startswith("ses-")), None)
        if sub is None or ses is None:
            continue
        sub_id = re.sub(r"^sub-", "", sub)
        if (subjects is not None) and (sub_id not in subjects):
            continue
        evt = p.with_name("evt.bdf")
        hits.append((p, evt if evt.exists() else None, sub_id, re.sub(r"^ses-", "", ses)))
    hits.sort(key=lambda t: (t[2], t[3]))
    return hits

def safe_event_map_from_sidecar(sidecar_path: Optional[Path]) -> Dict[int, str]:
    """
    Try to parse BIDS events sidecar (may contain minor JSON glitches).
    Fallback to {1:'left-hand',2:'right-hand',3:'foot'} if can't parse.
    """
    default = {1: "left-hand", 2: "right-hand", 3: "foot"}
    if sidecar_path is None or not sidecar_path.exists():
        return default
    try:
        txt = sidecar_path.read_text(encoding="utf-8")
        # Fix a few common issues (trailing commas, missing commas between entries, ellipsis artifacts)
        txt = txt.replace("...\n", "\n")
        txt = re.sub(r'("right-hand"\s*:\s*".*?")\s*("foot")', r'\1,\n      \2', txt, flags=re.S)
        txt = re.sub(r'("2"\s*:\s*".*?")\s*("3")', r'\1,\n      \2', txt, flags=re.S)
        data = json.loads(txt)
        levels = data.get("value", {}).get("Levels") or data.get("trial_type", {}).get("Levels")
        if isinstance(levels, dict):
            out = {}
            for k,v in levels.items():
                try:
                    kk = int(k)
                    out[kk] = v
                except Exception:
                    # Not numeric key (like 'left-hand'): ignore here
                    pass
            # If numeric mapping present, prefer it
            if out:
                return out
        return default
    except Exception:
        return default

def get_event_id_mapping(sidecar_path: Optional[Path], left_code: int, right_code: int) -> Dict[str, int]:
    # This returns an event_id mapping suitable for mne.Epochs
    # e.g., {"left": 1, "right": 2}
    _ = safe_event_map_from_sidecar(sidecar_path)  # we don't use names robustly; codes are supplied or default
    return {"left": int(left_code), "right": int(right_code)}

def pick_eeg(raw: mne.io.BaseRaw) -> List[int]:
    picks = mne.pick_types(raw.info, eeg=True, eog=False, ecg=False, misc=False, stim=False, exclude=())
    return list(picks)

def read_events_from_tsv(tsv_path: Path, sfreq: float) -> np.ndarray:
    import pandas as pd, numpy as np, re

    # Accept tab/comma/space, handle BOMs
    df = pd.read_csv(
        tsv_path,
        sep=r"[,\t ]+",
        engine="python",
        comment="#",
        encoding="utf-8-sig",   # strips BOM if present
    )

    # Normalize column names: lowercase, strip spaces/quotes
    df.columns = (
        df.columns.str.strip().str.lower()
        .str.replace('"', "", regex=False)
        .str.replace("'", "", regex=False)
    )

    # Try common header variants
    # onset (sec) column
    onset_col = next((c for c in df.columns if c in ["onset", "start", "t0"]), None)
    if onset_col is None:
        raise ValueError(f"{tsv_path} missing 'onset' (or 'start'/'t0') column")

    # label column: trial_type / value / label / class
    label_col = next((c for c in df.columns if c in ["trial_type", "value", "label", "class"]), None)
    if label_col is None:
        raise ValueError(f"{tsv_path} missing 'trial_type' or label-like column")

    # duration is optional; we don't need it for event construction
    onset_s = pd.to_numeric(df[onset_col], errors="coerce").to_numpy()
    if np.isnan(onset_s).any():
        raise ValueError(f"{tsv_path} has non-numeric onsets")

    # Normalize labels to {left,right} then to {1,2}
    lab = (
        df[label_col].astype(str).str.lower()
        .str.replace("hand", "", regex=False).str.strip()
        .replace({"l": "left", "r": "right", "1": "left", "2": "right"})
    )

    code = lab.map({"left": 1, "right": 2}).astype("Int64")
    mask = code.isin([1, 2]).to_numpy()
    if not mask.any():
        raise ValueError(f"{tsv_path} has no left/right rows after normalization")

    onset_samps = np.round(onset_s * sfreq).astype(int)
    events = np.c_[onset_samps[mask], np.zeros(np.sum(mask), dtype=int), code[mask].to_numpy(dtype=int)]
    return events

def build_fixed_schedule_events(first_mi_onset_s: float, trials: int, order: str, trial_len_s: float, sfreq: float) -> np.ndarray:
    # order like "L,R,R,L,..." (commas optional)
    import numpy as np
    ord_list = [t.strip().upper() for t in order.replace(",", " ").split() if t.strip()]
    if len(ord_list) == 1 and len(ord_list[0]) in (1,2):
        # single char means repeat? not supported; require explicit list
        pass
    if len(ord_list) not in (trials,):
        raise ValueError("ORDER length must equal TRIALS for fixed schedule.")
    codes = np.array([1 if t in ("L","LEFT") else 2 for t in ord_list], dtype=int)
    onsets = first_mi_onset_s + np.arange(trials) * trial_len_s
    samps = np.round(onsets * sfreq).astype(int)
    return np.c_[samps, np.zeros_like(samps), codes]

def get_events(raw: mne.io.BaseRaw, evt_bdf: Optional[Path], args) -> np.ndarray:
    # 0) If user forced a stim channel
    if args.stim_channel:
        if args.stim_channel in raw.ch_names:
            rc = raw.copy(); rc.set_channel_types({args.stim_channel: "stim"})
            ev = mne.find_events(rc, stim_channel=args.stim_channel, shortest_event=1, initial_event=True, verbose="ERROR")
            if len(ev): return ev
    # 1) annotations
    try:
        if getattr(raw, "annotations", None) and len(raw.annotations):
            ev, _ = mne.events_from_annotations(raw)
            if len(ev): return ev
    except Exception:
        pass
    # 2) auto-detect stim in data.bdf
    try:
        ev = mne.find_events(raw, stim_channel=None, shortest_event=1, initial_event=True, verbose="ERROR")
        if len(ev): return ev
    except Exception:
        pass
    # 3) evt.bdf, auto then promote any trigger-like to stim
    if evt_bdf is not None and evt_bdf.exists():
        try:
            raw_evt = mne.io.read_raw_bdf(evt_bdf, preload=False, verbose="ERROR")
            try:
                ev = mne.find_events(raw_evt, stim_channel=None, shortest_event=1, initial_event=True, verbose="ERROR")
                if len(ev): return ev
            except Exception:
                pass
            # promote candidates
            cands = [c for c in raw_evt.ch_names if any(k in c.lower() for k in ["status","sti","trig","trigger"])]
            for cand in cands:
                rc = raw_evt.copy(); rc.set_channel_types({cand: "stim"})
                ev = mne.find_events(rc, stim_channel=cand, shortest_event=1, initial_event=True, verbose="ERROR")
                if len(ev): return ev
        except Exception:
            pass
    # 4) BIDS events.tsv (per-file or global)
    if args.events_tsv and Path(args.events_tsv).exists():
        return read_events_from_tsv(Path(args.events_tsv), sfreq=raw.info["sfreq"])
    # 5) Fixed schedule fallback
    if args.fixed_schedule:
        # format: "TRIALS=120,ORDER=L,R,...,FIRST_MI_ONSET=1.5,TRIAL_LEN=7.5"
        kv = dict([tuple(s.split("=",1)) for s in args.fixed_schedule.split(",")])
        trials = int(kv["TRIALS"])
        order = kv["ORDER"]
        first_mi = float(kv.get("FIRST_MI_ONSET", "1.5"))
        trial_len = float(kv.get("TRIAL_LEN", "7.5"))
        return build_fixed_schedule_events(first_mi, trials, order, trial_len, raw.info["sfreq"])
    # If we get here, we really have nothing
    raise RuntimeError("No events found (and no --events_tsv / --fixed_schedule provided).")

def build_long_df(epochs: mne.Epochs, labels: List[str], picks: List[int]) -> pd.DataFrame:
    data = epochs.get_data()[:, picks, :]  # shape (n_epochs, n_ch, n_times)
    ch_names = [epochs.ch_names[i] for i in picks]
    times = epochs.times  # seconds, length n_times

    rows = []
    for ep_idx in range(data.shape[0]):
        mat = data[ep_idx]  # (n_ch, n_times)
        row = {
            "epoch": np.full(mat.shape[1], ep_idx, dtype=int),
            "label": np.full(mat.shape[1], labels[ep_idx], dtype=object),
            "time": times.copy()
        }
        # add channels as columns
        for ci, ch in enumerate(ch_names):
            row[f"EEG-{ch}"] = mat[ci]
        rows.append(pd.DataFrame(row))
    out = pd.concat(rows, ignore_index=True)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True, help="Root of the dataset (BIDS-like folder).")
    ap.add_argument("--subjects", type=str, default="all", help='Either "all" or comma list like 001,002.')
    ap.add_argument("--sessions", type=str, default="all", help='Optional filter (e.g., "01,02").')
    ap.add_argument("--include_channels", type=str, default="", help="Comma list; if set, restrict to these.")
    ap.add_argument("--exclude_channels", type=str, default="", help="Comma list; drop these after picking EEG.")
    ap.add_argument("--event_left", type=int, default=1, help="Event code for left-hand MI.")
    ap.add_argument("--event_right", type=int, default=2, help="Event code for right-hand MI.")
    ap.add_argument("--mi_window", type=str, default="0:4.0", help='Seconds after MI onset, e.g., "0:4.0".')
    ap.add_argument("--downsample", type=float, default=250.0, help="Resample epochs to this Hz.")
    ap.add_argument("--out", type=str, required=True, help="Output folder for CSVs (e.g., outputs/runs/<run_id>/csv).")
    ap.add_argument("--car", action="store_true", help="Apply common average reference (default ON).")
    ap.add_argument("--no_car", action="store_true", help="Disable CAR (overrides --car).")
    ap.add_argument("--stim_channel", type=str, default="", help="Force a specific stim channel (e.g., 'Status' or 'STI 014').")
    ap.add_argument("--events_tsv", type=str, default="", help="Path to a BIDS *_events.tsv (onset/duration/trial_type).")
    ap.add_argument("--fixed_schedule", type=str, default="", help='Fallback recipe, e.g., TRIALS=120,ORDER=L,R,L,R,...,FIRST_MI_ONSET=1.5,TRIAL_LEN=7.5')

    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    subs = None if args.subjects.lower() == "all" else [s.strip() for s in args.subjects.split(",") if s.strip()]
    sess_filter = None if args.sessions.lower() == "all" else [s.strip() for s in args.sessions.split(",") if s.strip()]

    sidecar = root / "task-motorimagery_events.json"
    event_id = get_event_id_mapping(sidecar if sidecar.exists() else None, args.event_left, args.event_right)

    include = {s.strip() for s in args.include_channels.split(",") if s.strip()}
    exclude = {s.strip() for s in args.exclude_channels.split(",") if s.strip()}

    tmin_str, tmax_str = [t.strip() for t in args.mi_window.split(":")]
    tmin, tmax = float(tmin_str), float(tmax_str)

    pairs = find_bdfs(root, subjects=subs)
    if len(pairs) == 0:
        raise SystemExit(f"No data.bdf found under {root} (with subjects={subs}).")

    for data_bdf, evt_bdf, sub_id, ses_id in pairs:
        if sess_filter and (ses_id not in sess_filter):
            continue

        print(f"[sub-{sub_id} ses-{ses_id}] Reading {data_bdf.name} ...")
        raw = mne.io.read_raw_bdf(data_bdf, preload=True, verbose="ERROR")

        # Drop non-EEG and get picks
        picks_eeg = pick_eeg(raw)
        if len(picks_eeg) == 0:
            raise RuntimeError("No EEG channels found.")
        # Optionally set CAR
        if not args.no_car:
            raw.set_eeg_reference('average', projection=False, verbose="ERROR")

        # Events
        events = get_events(raw, evt_bdf, args)

        # Keep only left/right codes
        keep_codes = set(event_id.values())
        mask = np.isin(events[:, 2], list(keep_codes))
        events_lr = events[mask]
        if len(events_lr) == 0:
            print(f"  !! No left/right events found for sub-{sub_id} ses-{ses_id}. Skipping.")
            continue

        # Build epochs
        epochs = mne.Epochs(raw, events_lr, event_id=event_id, tmin=tmin, tmax=tmax,
                            baseline=None, preload=True, detrend=None, verbose="ERROR",
                            reject_by_annotation=True)

        # Channel include/exclude
        ch_names = np.array(epochs.ch_names)
        keep_idx = [i for i, ch in enumerate(ch_names) if ch in ch_names]  # start with all
        if include:
            keep_idx = [i for i, ch in enumerate(ch_names) if ch in include]
            if not keep_idx:
                print("  !! --include_channels resulted in empty set; falling back to all EEG.")
                keep_idx = list(range(len(ch_names)))
        if exclude:
            keep_idx = [i for i in keep_idx if ch_names[i] not in exclude]

        # Downsample epochs
        if args.downsample and epochs.info["sfreq"] != float(args.downsample):
            epochs = epochs.copy().resample(float(args.downsample), npad="auto")

        labels = [epochs.events[i, 2] for i in range(len(epochs))]
        # Map to text labels 'left'/'right'
        inv = {v:k for k,v in event_id.items()}
        label_names = [inv[c] for c in labels]

        df_long = build_long_df(epochs, label_names, keep_idx)
        df_long.insert(0, "subject", f"{int(sub_id):03d}")
        df_long.insert(1, "session", f"{int(ses_id):02d}")

        # Save
        out_name = f"WBCIC2C_sub-{int(sub_id):03d}_ses-{int(ses_id):02d}.csv"
        out_path = out_dir / out_name
        df_long.to_csv(out_path, index=False)
        print(f"  -> wrote {out_path}  (shape={df_long.shape})")

if __name__ == "__main__":
    main()
