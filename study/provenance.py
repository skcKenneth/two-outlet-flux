"""Verify the public measurement archive and its premeasurement source receipt."""
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REGISTRATION_SHA256 = "138a05a3609cf808ad632b10264f4a685f21d9340700d383c0bfedefb17e4986"
MEASUREMENTS_SHA256 = "733c66cd525dea55b45c6009fea8dd2d86b11c9672d7f0db300d6dc9b55ed79f"
COMPARATOR_SHA256 = "552c071610c5d9e08dd9415c23f1e01261079ee6d2f55380801c471c2f50dfb0"
KERNEL_FILES = ("certificate.py", "direct.py", "fixed.py", "fv.py", "inputs.py",
                "monitor.py", "policies.py", "reference.py", "sources.json")
ARCHIVED_FILES = ("crossover.py", "crossover_numerics.py", "equal_assurance.py", "residual_study.py")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate_registration_sources(registration, registration_sha, current_sources):
    """Check the published measurement against its original sources and new runs against theirs."""
    if registration_sha != REGISTRATION_SHA256:
        if registration["code"] != current_sources:
            raise ValueError("Current source files differ from this run's frozen receipt")
        return

    # These eleven inputs remain byte-identical. Four superseded orchestration
    # files have separate archived copies. Basenames are unique in the frozen
    # receipt, so each recorded role identifies exactly one source file.
    clean_sources = {name: ROOT / "solver" / name for name in KERNEL_FILES}
    clean_sources.update({"RESIDUAL_PROTOCOL.md": ROOT / "study/PROTOCOL.md",
                          "residual_numerics.py": ROOT / "study/numerics.py"})
    hashes = {name: digest(path.read_bytes()) for name, path in clean_sources.items()}
    with ZipFile(DATA / "registered_sources.zip") as archive:
        if sorted(archive.namelist()) != sorted(ARCHIVED_FILES):
            raise ValueError("The original source inventory is incomplete or duplicated")
        hashes.update({name: digest(archive.read(name)) for name in ARCHIVED_FILES})
    original = registration["code"]
    by_name = {PurePosixPath(path).name: value for path, value in original.items()}
    if len(by_name) != len(original) or hashes != by_name:
        raise ValueError("An original source differs from its premeasurement receipt")


def verify_published_inputs():
    """Validate sealed measurements, registered source identities, cohort and comparator using stdlib."""
    manifest = (DATA / "registration.sha256").read_text(encoding="ascii").split()
    if manifest != [REGISTRATION_SHA256, "registration.json"]:
        raise ValueError("The published registration digest changed")
    bundle = DATA / "measurements.zip"
    if digest(bundle.read_bytes()) != MEASUREMENTS_SHA256:
        raise ValueError("The published measurements archive changed")
    with ZipFile(bundle) as z:
        frozen = z.read("registration.json")
        if digest(frozen) != REGISTRATION_SHA256:
            raise ValueError("Archived measurements and public registration disagree")
        registration = json.loads(frozen)
        validate_registration_sources(registration, REGISTRATION_SHA256, None)
    if digest((DATA / "adjoint_comparators.csv").read_bytes()) != COMPARATOR_SHA256:
        raise ValueError("The earlier measurement extract differs from its published input")
    return registration
