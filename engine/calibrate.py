"""Rebuild the optional proposal-only deltas from synthetic target trajectories."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DISTILL = HERE / "fast/bench/distill"


def fit(argv):
    parser = argparse.ArgumentParser(prog="tasor calibrate")
    parser.add_argument("destination", type=Path, help="new directory on a writable local volume")
    parser.add_argument("--plan", action="store_true", help="print recipe without training")
    parser.add_argument("--smoke", action="store_true", help="tiny diagnostic corpus and one epoch per stage")
    args = parser.parse_args(argv)
    root = args.destination.absolute()
    if root.parts[1:2] == ("Volumes",) and (len(root.parts) < 4 or not Path(*root.parts[:3]).is_mount()):
        parser.error("Missing scratch volume")
    if not args.plan:
        if root.exists() or not root.parent.is_dir() or root.resolve() != root:
            parser.error("Use a new directory under an existing, non-symlinked parent")
        if shutil.disk_usage(root.parent).free < (1 if args.smoke else 6) * 1024**3:
            parser.error("Insufficient scratch space")
        root.mkdir(mode=0o700)
        (root / "fit").mkdir()
    env = dict(os.environ, LFM4_TRAIN_ROOT=str(root))
    env.pop("TASOR_CALIBRATION", None)
    for script, *params in json.loads((HERE / "calibration.json").read_text()):
        if script not in ("collect.py", "train.py"):
            raise ValueError(script)
        if args.smoke:
            changes = {"--train": "32", "--val": "32", "--cap": "64"} if script == "collect.py" else {
                "--epochs": "1", "--train-count": "1", "--val-count": "1", "--batch": "4"}
            for key, value in changes.items():
                params[params.index(key) + 1] = value
        cmd = [sys.executable, "-B", str(DISTILL / script)]
        cmd += [x.format(corpus=root / "lessons", output=root / "fit") for x in params]
        print(shlex.join(cmd), flush=True)
        if not args.plan:
            subprocess.run(cmd, env=env, check=True)
    if args.smoke:
        print("Diagnostic only. Do not use this fit for published comparisons.")
    elif not args.plan:
        print("export TASOR_CALIBRATION=" + shlex.quote(str(root / "fit/teach128.npz")))
