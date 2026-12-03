"""Regenerate the December follow-up figures and tables from the archived measurements."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath
from shutil import copyfileobj, copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent


def replay(output):
    from .adjoints_public import read_bundle, replay_cost, replay_reliability
    from .crossover_plots import plot
    from .unknowns_plot import plot as plot_by_unknowns

    evidence = HERE / "evidence"
    frozen = {}
    for line in (HERE / "registrations.sha256").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        frozen[name] = digest
    with TemporaryDirectory() as work:
        receipts = Path(work)
        with ZipFile(evidence / "crossover.zip") as bundle:
            manifest = json.loads(bundle.read("SHA256SUMS.json"))
            if manifest.get("registration.json") != frozen["crossover/registration.json"]:
                raise ValueError("Crossover schedule differs from the published registration")
            names = bundle.namelist()
            if (set(names) != set(manifest) | {"SHA256SUMS.json"}
                    or len(names) != len(manifest) + 1):
                raise ValueError("Crossover receipt inventory mismatch")
            seen = set()
            for member in bundle.infolist():
                if member.filename == "SHA256SUMS.json":
                    continue
                name = PurePosixPath(member.filename)
                allowed = (len(name.parts) == 2 and name.parts[0] in
                           {"started", "monitor", "raw", "references"} and name.suffix == ".json")
                if ((name.as_posix() != "registration.json" and not allowed)
                        or name in seen or "\\" in member.filename or ":" in member.filename):
                    raise ValueError(f"Unexpected crossover evidence member: {member.filename}")
                seen.add(name)
                target = receipts.joinpath(*name.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as dest, bundle.open(member) as source:
                    copyfileobj(source, dest)
                with target.open("rb") as saved:
                    if file_digest(saved, "sha256").hexdigest() != manifest[member.filename]:
                        raise ValueError(f"Crossover receipt hash mismatch: {member.filename}")
        subprocess.run([sys.executable, "-m", "round5.crossover", "verify",
                        "--output", str(receipts)], cwd=HERE.parent, check=True)
        plot(receipts / "analysis")
        copytree(receipts / "analysis", output / "crossover", dirs_exist_ok=True)
        plot_by_unknowns(output / "crossover")
    for filename, analyze in (("adjoints", replay_cost), ("reliability", replay_reliability)):
        dest = output / filename
        dest.mkdir(parents=True, exist_ok=True)
        records = read_bundle(evidence / (filename + ".zip"))
        if filename == "adjoints" and sha256(records["freeze.json"]).hexdigest() != frozen["adjoints/freeze.json"]:
            raise ValueError("Adjoint schedule differs from the published registration")
        analyze(records, dest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/round5"))
    replay(parser.parse_args().output)
