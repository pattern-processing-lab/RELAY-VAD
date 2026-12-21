import argparse
from pathlib import Path

from relay_vad.config import load_config
from relay_vad.export_teacher import export_teacher
from relay_vad.fusion import fuse
from relay_vad.train import run


def main():
    parser = argparse.ArgumentParser(description="Train a Teacher, then distill it into a Student of the same seed.")
    parser.add_argument("--dataset", choices=["ucf", "xd"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher", type=Path, help="Use an existing Teacher checkpoint")
    parser.add_argument("--device", default="cuda")
    cli = parser.parse_args()
    ds = cli.dataset
    data = f"configs/{ds}.yaml"
    teacher = load_config(f"configs/{ds}_teacher.json", data, cli.seed)
    student = load_config(f"configs/{ds}_student.json", data, cli.seed)
    target = Path(student.distill_teacher_cache)
    root = target.parent
    checkpoint = cli.teacher
    if checkpoint is None:
        run(teacher, root / "teacher", cli.device)
        checkpoint = root / "teacher/best.pkl"
    lap = root / "lap.npz"
    export_teacher(teacher, checkpoint, lap, cli.device)
    fuse(lap, Path(teacher.prism_first_cache).with_name("prism_dense.npz"), target)
    run(student, root / "student", cli.device)


if __name__ == "__main__":
    main()
