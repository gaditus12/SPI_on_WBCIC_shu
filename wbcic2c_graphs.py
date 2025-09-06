
#!/usr/bin/env python3
"""
wbcic2c_graphs.py
-----------------
Thin wrapper to call your existing graph_maker.py on a given run's summary CSV.
"""

import argparse, subprocess, sys
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="outputs/runs/<run_id>")
    ap.add_argument("--graph_script", default="graph_maker.py", help="Path to your existing graph_maker.py")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    summary = run_dir / "summary_all_patients.csv"
    if not summary.exists():
        print(f"No summary_all_patients.csv found in {run_dir}")
        sys.exit(1)

    # Example: you can adapt to your script's CLI
    # Here, we just print a hint; leave actual plotting to your tool.
    print(f"Run dir: {run_dir}")
    print(f"Summary: {summary}")
    print("Call your graph_maker.py with this summary as needed.")

if __name__ == "__main__":
    main()
