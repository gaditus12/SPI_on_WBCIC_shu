
#!/usr/bin/env python3
"""
make_fixed_events_tsv.py
Create a simple BIDS-like events.tsv for WBCIC 2C when triggers are missing.

Usage (PowerShell / CMD):
  python make_fixed_events_tsv.py --trials 120 --pattern ALT --first_mi 1.5 --trial_len 7.5 --out events_sub-001_ses-01.tsv
Or to specify an explicit order:
  python make_fixed_events_tsv.py --trials 8 --order "L,R,L,R,L,R,L,R" --first_mi 1.5 --trial_len 7.5 --out events.tsv
"""
import argparse, sys
from pathlib import Path

def build_order(trials:int, pattern:str=None, order:str=None):
    if order:
        seq = [t.strip().upper() for t in order.replace(",", " ").split() if t.strip()]
        if len(seq) != trials:
            raise SystemExit(f"--order has {len(seq)} entries but --trials is {trials}")
        return seq
    pattern = (pattern or "ALT").upper()
    if pattern in ("ALT","ALTERNATE","ALT_LR"):
        seq = (["L","R"] * ((trials+1)//2))[:trials]
        return seq
    raise SystemExit(f"Unsupported --pattern {pattern}. Use ALT or provide --order.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, required=True)
    ap.add_argument("--pattern", type=str, default="ALT", help="ALT to alternate L and R, or use --order to specify explicit list.")
    ap.add_argument("--order", type=str, default="", help='Comma/space-separated list like "L,R,L,R,..." length must equal --trials.')
    ap.add_argument("--first_mi", type=float, default=1.5, help="Seconds from record start to first MI onset.")
    ap.add_argument("--trial_len", type=float, default=7.5, help="Seconds between consecutive MI onsets.")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    seq = build_order(args.trials, pattern=args.pattern, order=args.order)
    onsets = [args.first_mi + i*args.trial_len for i in range(args.trials)]
    labels = ["left" if s=="L" else "right" for s in seq]

    # Write minimal BIDS-like TSV
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as f:
        f.write("onset	duration	trial_type")
        for o, lab in zip(onsets, labels):
            f.write(f"{o}	4.0	{lab}")
    print(f"Wrote {out} with {len(onsets)} events.")

if __name__ == "__main__":
    main()
