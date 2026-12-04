from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(args: list[str]) -> None:
    print("\n>", " ".join(args))
    subprocess.run(args, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pipeline completo Athletic XI Predictor")
    ap.add_argument("--refresh", action="store_true", help="Actualiza web oficial y Football-Data")
    ap.add_argument("--show-browser", action="store_true")
    args = ap.parse_args()
    py = sys.executable

    c = [py, "collect_history.py"]
    if args.refresh:
        c.append("--refresh")
    if args.show_browser:
        c.append("--show-browser")
    run(c)

    c = [py, "collect_opponent_context.py"]
    if args.refresh:
        c.append("--refresh")
    run(c)

    Path("data/input").mkdir(parents=True, exist_ok=True)
    run([py, "prepare_model_dataset.py"])
    run([py, "train_model.py"])
    run([py, "visualize_prediction.py"])

    print("\nPipeline completado.")
    print("Predicción: data/model/next_match_prediction.csv")
    print("XI pintado:  data/model/xi_predicho.png")
    print("XI vector:   data/model/xi_predicho.svg")
    print("Métricas:   data/model/model_metrics.json")
    print("Backtest:   data/model/backtest_metrics.csv")


if __name__ == "__main__":
    main()
