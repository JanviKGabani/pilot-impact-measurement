"""
Run the whole project end to end (or a single step).

    python run_all.py            # every step built so far
    python run_all.py --step 2   # just step 2

Each step lives in its own module (src/stepNN_*.py) with a run() function. Steps are imported
only when they run, so the project works while it is still being built step by step.
"""
import argparse
import importlib
from pathlib import Path

STEPS = {
    1: ("Simulate data + load DuckDB", "src.step01_data"),
    2: ("A/B test (agent-level randomized)", "src.step02_ab_test"),
    3: ("CUPED variance reduction", "src.step03_cuped"),
    4: ("Difference-in-differences", "src.step04_did"),
    5: ("Synthetic control", "src.step05_synth"),
    6: ("Compare methods vs. truth", "src.step06_compare"),
    7: ("Cookie Cats A/B test (public data)", "src.step07_cookie_cats"),
    8: ("Card & Krueger diff-in-diff (public data)", "src.step08_card_krueger"),
    9: ("California Prop 99 synthetic control (public data)", "src.step09_prop99"),
    10: ("Executive summary (results.md)", "src.step10_summary"),
    12: ("README results tables", "src.step12_readme"),
}


def available(module: str) -> bool:
    return (Path(__file__).parent / (module.replace(".", "/") + ".py")).exists()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, choices=sorted(STEPS), help="run only this step")
    args = parser.parse_args()
    for num, (name, module) in STEPS.items():
        if args.step is not None and args.step != num:
            continue
        if args.step is None and not available(module):
            continue  # not built yet
        print(f"\n######## Step {num}: {name} ########")
        importlib.import_module(module).run()
