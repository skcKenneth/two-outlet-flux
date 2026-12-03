"""Apply the study's nominal wall-time and sampled process-tree RSS limits."""
from contextlib import suppress
import sys
import time

import psutil


RSS_LIMIT_BYTES = 10 * 2**30
WALL_LIMIT_SECONDS = 300
SAMPLE_SECONDS = 0.025


def _stop(worker, children):
    # Refresh once in case a child started since the last sample.
    with suppress(psutil.Error, OSError):
        children.update(worker.children(recursive=True))
    try:
        with suppress(psutil.NoSuchProcess):
            worker.kill()
        for child in children:
            with suppress(psutil.NoSuchProcess):
                child.kill()
    finally:
        worker.wait()
        psutil.wait_procs(children, timeout=3)


def monitor(command) -> int:
    """Run a fresh worker with inherited streams. Limits and failures return nonzero."""
    start = time.monotonic()
    worker = None
    children = set()
    peak = 0
    status, code = "COMPLETE", 0
    try:
        worker = psutil.Popen(command)
        while worker.poll() is None:
            with suppress(psutil.NoSuchProcess):
                children.update(worker.children(recursive=True))
            resident = 0
            for process in (worker, *children):
                with suppress(psutil.NoSuchProcess):
                    if process.is_running():
                        resident += process.memory_info().rss
            peak = max(peak, resident)
            if peak >= RSS_LIMIT_BYTES:
                status, code = "RSS_LIMIT", 125
                break
            if time.monotonic() - start >= WALL_LIMIT_SECONDS:
                status, code = "TIME_LIMIT", 124
                break
            time.sleep(SAMPLE_SECONDS)
        else:
            code = worker.returncode
            if code:
                status = "WORKER_ERROR"
    except KeyboardInterrupt:
        status, code = "INTERRUPTED", 130
    except (OSError, psutil.Error) as error:
        status, code = f"MONITOR_ERROR ({type(error).__name__})", 1
    finally:
        if worker is not None and (worker.poll() is None or children):
            _stop(worker, children)
    print(f"{status}  elapsed={time.monotonic() - start:.2f}s"
          f"  peak_tree_rss={peak / 2**30:.3f} GiB  exit={code}", file=sys.stderr)
    return code
