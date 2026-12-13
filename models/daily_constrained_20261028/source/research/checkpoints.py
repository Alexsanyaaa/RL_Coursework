import json,os,pickle,random,shutil,time,uuid
from pathlib import Path
import numpy as np
import torch
from .io import atomic_json,replace_retry
from .checksum import sha256

def _generation_order(path: Path) -> tuple:
    """mtime каталогов меняется при распаковке; порядок задают сами чекпоинты."""
    try:
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        step = int(path.name.split("_", 2)[1])
        if manifest["timesteps"] != step:
            return (-1, 0)
        return (step, float(manifest["created_at"]))
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return (-1, 0)

def latest_checkpoint(out: Path) -> Path | None:
    root = Path(out) / "checkpoints"
    candidates = sorted(root.glob("step_*"), key=_generation_order, reverse=True)
    for p in candidates:
        if p.resolve().parent != root.resolve() or _generation_order(p)[0] < 0:
            continue
        try:
            m = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            if not {"model.zip", "state.pkl"}.issubset(m["sha256"]):
                continue
            if all(Path(name).name == name and (p / name).is_file() and sha256(p / name) == h
                   for name, h in m["sha256"].items()):
                return p
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return None

def restore_checkpoint(algo, path: Path, out: Path):
    # Только локальные артефакты проекта: pickle нельзя использовать для чужих моделей.
    with (path / "state.pkl").open("rb") as f:
        state = pickle.load(f)
    extra = {"buffer_size": 1} if algo.off_policy else {}
    model = algo.cls.load(path / "model.zip", env=state["env"], device="cpu", force_reset=False, **extra)
    if algo.off_policy:
        if not (path / "buffer.pkl").exists():
            raise RuntimeError("нет буфера в точке продолжения")
        model.load_replay_buffer(path / "buffer.pkl", truncate_last_traj=False)
        model.buffer_size = model.replay_buffer.buffer_size
    random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    for source, dest in [("best.zip", "model_best.zip"), ("best_metrics.json", "best_metrics.json"),
                         ("val_per_episode_best.csv", "val_per_episode_best.csv")]:
        if (path / source).exists():
            shutil.copy2(path / source, Path(out) / dest)
        else:
            (Path(out) / dest).unlink(missing_ok=True)
    return model, state

def save_checkpoint(model,out,callback,minutes):
    out=Path(out);root=out/'checkpoints';root.mkdir(exist_ok=True)
    token=uuid.uuid4().hex;pending=root/f'pending_{token}';pending.mkdir()
    model.save(pending/'model.zip')
    if hasattr(model,'save_replay_buffer'):model.save_replay_buffer(pending/'buffer.pkl')
    state=dict(env=model.get_env(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
               history=callback.history,best=callback.best,best_step=callback.best_step,last_eval=callback._last,train_minutes=minutes)
    with (pending/'state.pkl').open('wb') as f:
        pickle.dump(state,f,protocol=pickle.HIGHEST_PROTOCOL);f.flush();os.fsync(f.fileno())
    if (out/'model_best.zip').exists():
        for name,dest in [('model_best.zip','best.zip'),('best_metrics.json','best_metrics.json'),
                          ('val_per_episode_best.csv','val_per_episode_best.csv')]:shutil.copy2(out/name,pending/dest)
    manifest=dict(timesteps=int(model.num_timesteps),created_at=time.time(),
                  sha256={p.name:sha256(p) for p in pending.iterdir() if p.is_file()})
    atomic_json(pending/'manifest.json',manifest)
    target=root/f'step_{model.num_timesteps}_{token}';replace_retry(pending,target)
    atomic_json(out/'latest_checkpoint.json',{'directory':target.name})
    generations=sorted(root.glob('step_*'),key=_generation_order,reverse=True)
    for old in generations[2:]:
        if old.resolve().parent!=root.resolve():raise RuntimeError('Checkpoint path outside its root')
        try:
            for f in old.iterdir():
                if f.is_file():f.unlink()
            old.rmdir()
        except OSError as exc:
            # Published generations remain authoritative; an antivirus-held obsolete
            # file must not kill a valid training run. Retry cleanup on next save.
            if getattr(exc,'winerror',None) not in (5,32,33):raise
            print('[cleanup deferred]',old.name,flush=True)
    return target
