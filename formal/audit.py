"""Build the proof and audit an independent import using an existing Mathlib tree."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
MATHLIB_REV = "fc4f59e577feb1a4956671bc04ac18aaaf8cd842"


def run(cmd, cwd, env=None):
    p = subprocess.run(cmd, cwd=cwd, env=env, text=True, encoding="utf-8",
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(p.stdout, end="", flush=True)
    print(f"exit {p.returncode}", flush=True)
    p.check_returncode()
    return p.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mathlib", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=Path("lean"))
    args = parser.parse_args()
    ml = args.mathlib.resolve()
    print("git -C <mathlib> rev-parse HEAD")
    if run(["git", "rev-parse", "HEAD"], ml).strip() != MATHLIB_REV:
        raise SystemExit("Expected Mathlib v4.36.0")
    print("lean --version")
    if "version 4.36.0," not in run([args.lean, "--version"], ROOT):
        raise SystemExit("Expected Lean v4.36.0")
    for name in ("WallFluxCertificate.lean", "Audit.lean", "lean-toolchain", "audit.py"):
        print(name, "SHA256", hashlib.sha256((ROOT / name).read_bytes()).hexdigest())
    with tempfile.TemporaryDirectory(dir=ROOT) as output:
        libs = [Path(output), ml / ".lake/build/lib/lean"]
        libs.extend(sorted((ml / ".lake/packages").glob("*/.lake/build/lib/lean")))
        env = dict(os.environ, LEAN_NUM_THREADS="1", LEAN_PATH=os.pathsep.join(map(str, libs)))
        print("lean -j1 -o <temp>/WallFluxCertificate.olean WallFluxCertificate.lean")
        run([args.lean, "-j1", "-o", Path(output) / "WallFluxCertificate.olean",
             "WallFluxCertificate.lean"], ROOT, env)
        print("lean -j1 Audit.lean")
        result = run([args.lean, "-j1", "Audit.lean"], ROOT, env)
    targets = re.findall(r"^#print axioms (\w+)", (ROOT / "Audit.lean").read_text(), re.M)
    if "rounding_aware_cold_wall_certificate" not in targets:
        raise SystemExit("Missing main theorem audit")
    for name in targets:
        match = re.search(r"'WallFluxCertificate\." + name +
                          r"' depends on axioms:\s*\[([^\]]*)\]", result)
        if not match or not set(re.split(r",\s*", match[1])) <= {
                "propext", "Classical.choice", "Quot.sound"}:
            raise SystemExit(f"Check axiom output for {name}")
    print(f"Inspected {len(targets)} declarations including the main theorem.")


if __name__ == "__main__":
    main()
