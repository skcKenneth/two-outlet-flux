"""Atomic receipts, environment recording and scheduling helpers."""
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write_new(path, record):
    path.parent.mkdir(parents=True,exist_ok=True)
    data = (json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data)
        temp = Path(f.name)
    try:
        if os.name == 'nt':
            # Windows rename fails if the destination already exists.
            os.rename(temp,path)
        else:
            os.link(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def environment():
    import psutil
    from importlib.metadata import version
    return dict(python=platform.python_version(),os=platform.system(),os_release=platform.release(),
                architecture=platform.machine(),cpu=platform.processor(),
                physical_ram_bytes=psutil.virtual_memory().total,logical_cpus=psutil.cpu_count(),
                packages={name:version(name) for name in ('numpy','scipy','pyamg','cvxopt','psutil','threadpoolctl')})


def pool_record():
    from threadpoolctl import threadpool_info
    pools = []
    for record in threadpool_info():
        file = Path(record['filepath'])
        parts = [x.lower() for x in file.parts]
        package = next((x for x in ('cvxopt','cvxopt.libs','numpy.libs','scipy.libs','numpy','scipy')
                        if x in parts),'runtime')
        pools.append(dict(library=file.name,package=package,api=record.get('internal_api'),
                          version=record.get('version'),threads=record['num_threads']))
    return pools


def utc():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def scheduler_lock(out):
    with (out / "scheduler.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def save_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
