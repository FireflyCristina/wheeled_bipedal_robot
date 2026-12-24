"""Run one training family without modifying the selected deployment weights."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
HEADING = ROOT / "training/heading"
SIM = ROOT / "sim"


def run(script, *args, cwd=ROOT):
    # Legacy and 107 share module names but use different simulators.
    paths = [script.parent, ROOT / "tools"]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    print("Running", script.name, *args, flush=True)
    subprocess.run([sys.executable, "-B", "-u", script, *map(str, args)],
                   env=env, cwd=cwd, check=True)


def heading(out):
    project = ROOT / "versions/048"
    (out / ".pio").mkdir()
    subprocess.run(["g++", "-O2", "-std=c++11", "-shared", "-static",
                    "-I", project / "src", project / "test/host/adaptive.cpp",
                    "-o", out / ".pio/adaptive.dll"], check=True)
    run(HEADING / "curriculum.py", "--expanded", "--heading", "--adaptive",
        "--reward", "v2", "--park-odom", "--init", HEADING / "parent.pt",
        "--out", "teacher", "--envs", 12, "--workers", 6, "--horizon", 1400,
        "--updates", 12, "--validate", 6, "--seed", 3417, cwd=out)
    run(HEADING / "distill_s3.py", "--adaptive", "--source", "teacher/policy.pt",
        "--out", "student", cwd=out)
    run(HEADING / "validate_s3.py", "--adaptive", "--out", "student", cwd=out)
    run(HEADING / "export_s3.py", "student/policy.pt", "s3_weights.h", cwd=out)


def mainline(out, start):
    parent = []
    if start == "106":
        run(SIM / "train_106.py", "--root", out / "106")
        require_finished(out / "106", 150)
        parent = ["--parent", out / "106/best.pt"]
    teacher = []
    if start != "distill":
        run(SIM / "train_107.py", "--root", out / "107", *parent)
        require_finished(out / "107", 20)
        teacher = ["--teacher", out / "107/best.pt"]
    for script in ("distill_107.py", "deploy_107.py"):
        run(SIM / script, "--out", out / "D8", *teacher)


def require_finished(path, steps):
    import json
    records = (path / "training.jsonl").read_text().splitlines()
    last = json.loads(records[-1])
    if (path / "STOP").exists() or (last["step"] < steps and last["stale"] < 5):
        raise RuntimeError(f"Training paused at {path}. Resume before continuing.")


def verify():
    with TemporaryDirectory() as tmp:
        header = Path(tmp) / "s3_weights.h"
        run(HEADING / "export_s3.py", HEADING / "student.pt", header)
        for version in ("048", "055-final"):
            reference = ROOT / "versions" / version / "src/s3_weights.h"
            if header.read_text() != reference.read_text():
                raise ValueError(f"Heading export mismatch for {version}")
        sys.path.insert(0, str(SIM))
        sys.path.insert(1, str(ROOT / "tools"))
        from distill_107 import CK, SHA, VERSION, teacher
        from export_104 import export
        teacher()
        d8 = Path(tmp) / "weights_107.h"
        export(CK, SHA, ROOT / "release/107-step020/student.pt", 20, VERSION, d8)
        if d8.read_bytes() != (ROOT / "src/weights_107.h").read_bytes():
            raise ValueError("D8 export mismatch")
        print("048, 055-final and 107R2 headers verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", choices=["heading", "106", "107", "distill", "verify"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.start == "verify":
        verify()
        sys.exit(0)
    if not args.out:
        parser.error("--out is required for training")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.start == "heading":
        heading(output)
    else:
        mainline(output, args.start)
