"""Resumable, lock-protected grid execution for run_fl.py jobs (decision 2026-12-04).

A job is a run_fl.py argument list. Its run folder is computed by run_fl.parse + run_fl.run_dir, the same code the run
itself uses.

Per job:
- done        summary.json exists                      -> skipped
- locked      <run_dir>.lock held by a live process     -> skipped (another runner owns it)
- stale lock  lock owner no longer alive                -> lock removed, then treated as below
- incomplete  run folder exists without summary.json    -> moved (never deleted) to <out>/_incomplete/<stamp>/..., rerun
- todo                                                  -> run

Nothing is overwritten: run_fl.py is never given --overwrite. The lock is created atomically (O_EXCL) and holds the
owner's PID.

Ctrl+C: the first interrupt stops new launches. Running children get the terminal's SIGINT (and the runner forwards one
if it was signalled alone). The runner waits for them, releases their locks and returns with interrupted=True. Their
half-written folders are quarantined and rerun on the next invocation.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def job_dir(argv):
    sys.path.insert(0, str(HERE))
    import run_fl
    from iot_fl.data_fl import DEFAULT_TASK
    a = run_fl.parse(list(argv))
    d = run_fl.run_dir(a, a.task or DEFAULT_TASK[a.dataset])
    return (d if d.is_absolute() else HERE / d), Path(a.out) if Path(a.out).is_absolute() else HERE / a.out


def lock_path(d):
    return Path(str(d) + '.lock')


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def status(d):
    if (d / 'summary.json').exists():
        return 'done'
    lk = lock_path(d)
    if lk.exists():
        try:
            pid = int(json.loads(lk.read_text())['pid'])
        except (ValueError, KeyError, json.JSONDecodeError):
            pid = -1
        if pid > 0 and pid_alive(pid):
            return 'locked'
        lk.unlink(missing_ok=True)                       # stale lock
    return 'incomplete' if d.exists() else 'todo'


def acquire(d):
    lk = lock_path(d)
    lk.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, 'w') as f:
        json.dump({'pid': os.getpid(), 'started': time.strftime('%Y-%m-%d %H:%M:%S')}, f)
    return True


def release(d):
    lock_path(d).unlink(missing_ok=True)


def quarantine(d, out_root, stamp):
    dest = out_root / '_incomplete' / stamp / d.relative_to(out_root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(d), str(dest))
    return dest


def default_command(argv, threads):
    cmd = [sys.executable, '-u', str(HERE / 'run_fl.py'), *argv]
    if threads and '--threads' not in argv:
        cmd += ['--threads', str(threads)]
    return cmd


def run_jobs(jobs, lanes=1, threads=None, log=print, command=default_command, joblog_dir=None, poll=0.2):
    """jobs: list of run_fl argv lists. Returns a dict of counts and per-job records."""
    stamp = time.strftime('%Y%m%d-%H%M%S')
    queue = list(jobs)
    running = {}
    rec = {'done_before': 0, 'locked_elsewhere': 0, 'quarantined': [], 'ok': 0, 'failed': [], 'interrupted': False,
           'jobs': []}
    state = {'stop': False, 'forwarded': False}

    def on_sigint(signum, frame):
        state['stop'] = True

    old = signal.signal(signal.SIGINT, on_sigint)
    t0 = time.time()
    try:
        while (queue and not state['stop']) or running:
            while not state['stop'] and queue and len(running) < lanes:
                argv = queue.pop(0)
                d, out_root = job_dir(argv)
                st = status(d)
                if st == 'done':
                    rec['done_before'] += 1
                    continue
                if st == 'locked' or not acquire(d):
                    rec['locked_elsewhere'] += 1
                    continue
                if (d / 'summary.json').exists():          # finished between status() and acquire()
                    release(d)
                    rec['done_before'] += 1
                    continue
                if d.exists():
                    q = quarantine(d, out_root, stamp)
                    rec['quarantined'].append(str(q))
                    log('quarantined incomplete run -> {}'.format(q))
                lf = None
                if joblog_dir is not None:
                    Path(joblog_dir).mkdir(parents=True, exist_ok=True)
                    lf = open(Path(joblog_dir) / '{}_{}.log'.format(stamp, str(d.relative_to(out_root)).replace('/', '__')), 'w')
                p = subprocess.Popen(command(argv, threads), cwd=str(HERE), stdout=lf or subprocess.DEVNULL,
                                     stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
                running[p] = (argv, d, time.time(), lf)
                log('start [{} running] {}'.format(len(running), d.relative_to(out_root)))
            if state['stop'] and running and not state['forwarded']:
                for p in running:
                    if p.poll() is None:
                        p.send_signal(signal.SIGINT)
                state['forwarded'] = True
            for p in [p for p in running if p.poll() is not None]:
                argv, d, ts, lf = running.pop(p)
                if lf:
                    lf.close()
                release(d)
                ok = p.returncode == 0 and (d / 'summary.json').exists()
                rec['jobs'].append({'run_dir': str(d), 'returncode': p.returncode, 'wall_s': time.time() - ts, 'ok': ok})
                if ok:
                    rec['ok'] += 1
                else:
                    rec['failed'].append(str(d))
                log('{} rc={} {:.1f}s {}'.format('done' if ok else 'FAIL', p.returncode, time.time() - ts,
                                                 d.relative_to(out_root)))
            time.sleep(poll)
    finally:
        signal.signal(signal.SIGINT, old)
    rec['interrupted'] = state['stop']
    rec['not_started'] = len(queue)
    rec['elapsed_s'] = time.time() - t0
    return rec
