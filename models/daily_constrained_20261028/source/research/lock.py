from contextlib import contextmanager
from pathlib import Path
import os,time

@contextmanager
def file_lock(path: Path, timeout: float = 0):
    """Блокировка ОС освобождается даже после аварии; существование файла не означает занятость."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a+b")
    if f.tell() == 0:
        f.write(b" "); f.flush()
    f.seek(0)
    locked = False
    try:
        deadline = time.monotonic() + timeout
        while not locked:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"артефакт занят другим процессом: {path}") from exc
                time.sleep(min(.01, max(0, deadline - time.monotonic())))
        yield
    finally:
        if locked:
            f.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()
