"""Compare stabilization modes on the annotated car1 10 Hz clip."""

import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from . import dev_parameters as dev
else:
    import dev_parameters as dev

ROOT = Path(__file__).resolve().parents[1]


def main():
    video = ROOT / dev.CAR1_VIDEO
    annotations = ROOT / dev.CAR1_ANNOTATIONS
    with TemporaryDirectory(prefix="nanotrack-car1-") as folder:
        dataset = Path(folder)
        # The evaluator expects Clip_N names and MOT columns with a target ID.
        (dataset / "Clip_1.mp4").symlink_to(video)
        with annotations.open(newline="") as source, (dataset / "Clip_1_refined.txt").open("w") as output:
            writer = csv.writer(output)
            for row in csv.DictReader(source):
                if not all(row[key] for key in ("x", "y", "width", "height")):
                    continue
                writer.writerow([row["frame"], 1, row["x"], row["y"], row["width"], row["height"], 1])
        command = [
            sys.executable, "-m", "nanotrack_tools.evaluate_purdue",
            "--videos", folder, "--annotations", folder, "--clips", "1",
            "--headless", "--save-tracks",
        ]
        for mode in ("off", "on"):
            print(f"car1 stabilization {mode}", flush=True)
            flags = ["--no-stabilize"] if mode == "off" else []
            subprocess.run([*command, *flags], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
