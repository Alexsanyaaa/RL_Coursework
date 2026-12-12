"""Заморозка обученного прогона.

Замороженный прогон (файл frozen.json в каталоге прогона) не трогают ни train.train, ни run_all —
ни переобучение, ни дообучение. Во frozen.json записываются SHA-256 весов; compare перед оценкой
проверяет, что файлы моделей не изменились.

python -m train.freeze --stage final --run ppo__R1_profit --seed 0 [--note "лучшая по val"]
python -m train.freeze --stage final --all                         # все завершённые прогоны этапа
python -m train.freeze --stage final --run ppo__R1_profit --seed 0 --unfreeze
python -m train.freeze --stage final --verify                      # проверить контрольные суммы
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from common.artifacts import file_lock, atomic_json

from common.dataset import RESULTS_DIR
RESULTS = RESULTS_DIR
FROZEN = "frozen.json"
WEIGHTS = ("model_best.zip", "model_final.zip")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_frozen(run_dir: Path) -> bool:
    return (Path(run_dir) / FROZEN).exists()


def freeze(run_dir: Path, note: str = "") -> dict:
    with file_lock(Path(run_dir) / ".run.lock"):
        return _freeze(run_dir, note)


def _freeze(run_dir: Path, note: str = "") -> dict:
    run_dir = Path(run_dir)
    if not (run_dir / "summary.json").exists():
        raise RuntimeError(f"{run_dir}: прогон не завершён (нет summary.json) — замораживать нечего")
    summ = json.loads((run_dir / "summary.json").read_text())
    if summ.get("status") != "completed" or not all((run_dir / f).exists() for f in WEIGHTS):
        raise RuntimeError("прогон не завершён или отсутствуют модели")
    info = {
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": note,
        "sha256": {f: sha256(run_dir / f) for f in WEIGHTS if (run_dir / f).exists()},
        "val_sharpe_mean": summ.get("sharpe_mean"),
        "best_step": summ.get("best_step"),
        "total_timesteps": summ.get("total_timesteps"),
    }
    atomic_json(run_dir / FROZEN, info)
    return info


def unfreeze(run_dir: Path) -> None:
    with file_lock(Path(run_dir) / ".run.lock"):
        (Path(run_dir) / FROZEN).unlink(missing_ok=True)


def verify(run_dir: Path) -> list[str]:
    """Пустой список — веса совпадают с зафиксированными при заморозке (или прогон не заморожен)."""
    run_dir = Path(run_dir)
    if not is_frozen(run_dir):
        return []
    try:
        info = json.loads((run_dir / FROZEN).read_text(encoding="utf-8"))
        if not isinstance(info, dict) or not isinstance(info.get("sha256"), dict):
            raise ValueError("нет контрольных сумм")
        if set(info["sha256"]) != set(WEIGHTS):
            raise ValueError("неполный набор контрольных сумм")
    except (OSError, ValueError) as exc:
        return [f"{run_dir / FROZEN}: некорректная заморозка ({exc})"]
    problems = []
    for f, h in info.get("sha256", {}).items():
        p = run_dir / f
        if not p.exists():
            problems.append(f"{p}: файл удалён после заморозки")
        elif sha256(p) != h:
            problems.append(f"{p}: веса изменились после заморозки")
    return problems


def run_dirs(stage: str) -> list[Path]:
    return sorted(p.parent for p in (RESULTS / stage).glob("*/seed*/summary.json"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True)
    p.add_argument("--run", help="каталог прогона, например ppo__R1_profit")
    p.add_argument("--seed", type=int)
    p.add_argument("--all", action="store_true", help="все завершённые прогоны этапа")
    p.add_argument("--note", default="")
    p.add_argument("--unfreeze", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()

    if a.all or a.verify and not a.run:
        dirs = run_dirs(a.stage)
    elif a.run is not None and a.seed is not None:
        dirs = [RESULTS / a.stage / a.run / f"seed{a.seed}"]
    else:
        p.error("укажите --run и --seed или --all")

    bad = 0
    for d in dirs:
        if a.verify:
            problems = verify(d)
            state = "не заморожен" if not is_frozen(d) else ("ok" if not problems else "НАРУШЕНА")
            print(f"{d}: {state}")
            for pr in problems:
                print("   !!", pr)
            bad += bool(problems)
        elif a.unfreeze:
            unfreeze(d)
            print(f"[unfrozen] {d}")
        else:
            info = freeze(d, a.note)
            print(f"[frozen] {d}: val sharpe_mean={info['val_sharpe_mean']}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
