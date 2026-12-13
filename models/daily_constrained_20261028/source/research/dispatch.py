"""Isolated queue: failed jobs do not cancel independent runs.

Only Windows sharing/access conflicts get one automatic retry. Other failures
remain visible and the dispatcher returns failure after finishing other jobs.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .io import atomic_json
from dataclasses import dataclass

@dataclass(frozen=True)
class Job:
    key: str
    command: tuple
    folder: Path
    year: int
    variant: str
    seed: int

def stop_processes(processes):
    for p in processes:
        if p.poll() is None:
            p.terminate()
    deadline=time.monotonic()+5
    for p in processes:
        try:
            p.wait(timeout=max(.01,deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()



def sharing_failure(path):
    text=Path(path).read_text(encoding='utf-8',errors='replace')[-16000:]
    text=text.rsplit('--- attempt ',1)[-1]
    return 'PermissionError:' in text and any(f'[WinError {n}]' in text for n in (5,32,33))


def run_jobs(jobs,workers,on_complete,state_path,deadline=None):
    if workers<1:raise ValueError('workers must be positive')
    if len({j.key for j in jobs})!=len(jobs) or len({j.folder.resolve() for j in jobs})!=len(jobs):
        raise ValueError('Duplicate job or folder')
    pending=list(jobs);active={};state={j.key:dict(status='queued',attempts=0,log=str(j.folder/'worker.log')) for j in jobs}
    env=dict(os.environ,PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    def publish(status):atomic_json(state_path,dict(status=status,workers=workers,jobs=state))
    publish('running')
    try:
        while active or pending:
            if deadline is not None and time.time()>=deadline:raise TimeoutError
            while pending and len(active)<workers:
                job=pending.pop(0);job.folder.mkdir(parents=True,exist_ok=True)
                row=state[job.key];row['attempts']+=1
                with (job.folder/'worker.log').open('ab',buffering=0) as log:
                    log.write(f'\n--- attempt {row["attempts"]} {time.strftime("%Y-%m-%d %H:%M:%S")} ---\n'.encode())
                    p=subprocess.Popen(job.command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                active[p]=job;row.update(status='running',pid=p.pid)
                print('->',job.key,f'[attempt={row["attempts"]}, pid={p.pid}]',flush=True);publish('running')
            for p,job in list(active.items()):
                rc=p.poll()
                if rc is None:continue
                del active[p];row=state[job.key];row['returncode']=rc
                if rc==124 and deadline is not None:raise TimeoutError
                if rc:
                    if row['attempts']<2 and sharing_failure(job.folder/'worker.log'):
                        row['status']='retrying';pending.append(job)
                        print('[retry sharing conflict]',job.key,flush=True)
                    else:
                        row['status']='failed'
                        print('[FAILED]',job.key,'see',job.folder/'worker.log',flush=True)
                else:
                    try:on_complete(job)
                    except Exception as exc:
                        row.update(status='failed',collection_error=repr(exc))
                        print('[FAILED result validation]',job.key,repr(exc),flush=True)
                    else:row['status']='completed'
                publish('running')
            if active:time.sleep(.1)
    except BaseException as exc:
        old=signal.signal(signal.SIGINT,signal.SIG_IGN)
        try:stop_processes(list(active))
        finally:signal.signal(signal.SIGINT,old)
        for row in state.values():
            if row['status'] in ('queued','running','retrying'):row['status']='interrupted'
        publish('bounded_stop' if isinstance(exc,TimeoutError) else 'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed')
        raise
    failed=[key for key,row in state.items() if row['status']=='failed']
    publish('failed' if failed else 'completed')
    if failed:raise RuntimeError(f'{len(failed)} failed jobs; successful jobs retained. See {state_path}: '+', '.join(failed))
