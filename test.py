import argparse
from pathlib import Path

from relay_vad.config import load_config
from relay_vad.evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description="Evaluate a released or locally trained checkpoint.")
    parser.add_argument("--dataset", choices=["ucf", "xd"], required=True)
    parser.add_argument("--stage", choices=["teacher", "student"], default="student")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--raw", action="store_true")
    cli = parser.parse_args()
    ds, stage, seed = cli.dataset, cli.stage, cli.seed
    args = load_config(f"configs/{ds}_{stage}.json", f"configs/{ds}.yaml", seed)
    checkpoint = cli.checkpoint or Path(f"weights/{ds}/{stage}/seed{seed}.pkl")
    evaluate(args, checkpoint, cli.device, not cli.raw)


if __name__ == "__main__":
    main()
