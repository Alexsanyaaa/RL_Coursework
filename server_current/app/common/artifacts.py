"""Атомарная запись и блокировка артефактов без зависимостей от PyTorch."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import time


def atomic_json(path: Path, value) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2, default=str)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def atomic_model(model, path: Path) -> None:
    path = Path(path)
    fd, tmp = tempfile.mkstemp(suffix=".zip", prefix=".model-", dir=path.parent)
    os.close(fd)
    try:
        model.save(tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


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


def file_stamp(path: Path) -> tuple:
    p = Path(path)
    st = p.stat() if p.exists() else None
    return (str(p.resolve()), st.st_mtime_ns, st.st_size) if st else (str(p.resolve()), 0, 0)
