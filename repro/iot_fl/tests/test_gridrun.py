"""Resumable grid runner: job states, locks, quarantine (never delete / overwrite), parallel lanes, failures, Ctrl+C
safety and resume, and a real two-lane run of run_fl.py on a synthetic gated dataset."""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from iot_fl import data_fl
from iot_fl.gridrun import acquire, job_dir, lock_path, release, run_jobs, status
from test_fl_fedsgd import make_processed

HERE = Path(__file__).resolve().parents[1]
data_fl.DEFAULT_TASK.setdefault('synth', 'multiclass')


def job(tmp, seed, rounds=4):
    return ['--dataset', 'synth', '--task', 'multiclass', '--algorithm', 'fedavg-sgd', '--N', '3', '--partition', 'iid',
            '--seed', str(seed), '--rounds', str(rounds), '--lr', '0.1', '--eval-every', '2',
            '--datasets-root', str(tmp), '--out', str(Path(tmp) / 'out')]


def fake_command(behaviour):
    """A stand-in for run_fl.py: creates the run folder, then 'ok' writes summary.json, 'fail' exits 3,
    'sleep' sleeps (to be interrupted)."""
    def command(argv, threads):
        d = str(job_dir(argv)[0])
        code = ('import os, sys, time, json\nd = sys.argv[1]\nos.makedirs(d, exist_ok=True)\n'
                'open(os.path.join(d, "partial.txt"), "w").write("x")\n'
                "b = sys.argv[2]\n"
                "if b == 'sleep': time.sleep(60)\n"
                "if b == 'fail': sys.exit(3)\n"
                "json.dump({'ok': 1}, open(os.path.join(d, 'summary.json'), 'w'))\n")
        return [sys.executable, '-c', code, d, behaviour]
    return command


class TestGridRun(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        make_processed(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_states_locks_and_quarantine(self):
        j = job(self.tmp, 1)
        d, out = job_dir(j)
        self.assertEqual(status(d), 'todo')
        d.mkdir(parents=True)
        (d / 'partial.txt').write_text('half')
        self.assertEqual(status(d), 'incomplete')
        self.assertTrue(acquire(d))
        self.assertFalse(acquire(d))                                   # atomic
        self.assertEqual(status(d), 'locked')                          # our own live pid
        release(d)
        lock_path(d).write_text(json.dumps({'pid': 999999}))           # dead owner -> stale
        self.assertEqual(status(d), 'incomplete')
        self.assertFalse(lock_path(d).exists())
        rec = run_jobs([j], command=fake_command('ok'), log=lambda *a: None)
        self.assertEqual(rec['ok'], 1)
        self.assertEqual(len(rec['quarantined']), 1)
        q = Path(rec['quarantined'][0])
        self.assertEqual((q / 'partial.txt').read_text(), 'half')     # moved intact, not deleted
        self.assertTrue((d / 'summary.json').exists())
        self.assertEqual(status(d), 'done')
        rec2 = run_jobs([j], command=fake_command('fail'), log=lambda *a: None)
        self.assertEqual((rec2['done_before'], rec2['ok'], rec2['failed']), (1, 0, []))   # done runs never rerun

    def test_lanes_failures_and_live_lock_skip(self):
        jobs = [job(self.tmp, s) for s in range(1, 7)]
        held = job_dir(jobs[0])[0]
        self.assertTrue(acquire(held))                                 # owned by a 'live' runner (us)
        rec = run_jobs(jobs[:5], lanes=3, command=fake_command('ok'), log=lambda *a: None)
        self.assertEqual((rec['ok'], rec['locked_elsewhere']), (4, 1))
        release(held)
        rec = run_jobs([jobs[5]], command=fake_command('fail'), log=lambda *a: None)
        self.assertEqual(len(rec['failed']), 1)
        self.assertFalse(lock_path(job_dir(jobs[5])[0]).exists())     # lock released after failure

    def test_ctrl_c_then_resume(self):
        jobs = [job(self.tmp, s) for s in range(1, 5)]
        script = ('import json, sys\nsys.path.insert(0, {h!r}); sys.path.insert(0, {t!r})\n'
                  'from iot_fl import data_fl\ndata_fl.DEFAULT_TASK.setdefault("synth", "multiclass")\n'
                  'from iot_fl.gridrun import run_jobs\nfrom test_gridrun import fake_command\n'
                  'rec = run_jobs(json.loads(sys.argv[1]), lanes=2, command=fake_command("sleep"), log=lambda *a: None)\n'
                  'print(json.dumps({{"interrupted": rec["interrupted"], "ok": rec["ok"], "not_started": rec["not_started"]}}))\n'
                  ).format(h=str(HERE), t=str(HERE / 'tests'))
        p = subprocess.Popen([sys.executable, '-c', script, json.dumps(jobs)], stdout=subprocess.PIPE, text=True,
                             start_new_session=True, cwd=str(HERE))
        deadline = time.time() + 20
        while time.time() < deadline and sum(job_dir(j)[0].exists() for j in jobs) < 2:
            time.sleep(0.1)
        time.sleep(0.5)
        os.killpg(p.pid, signal.SIGINT)                                # what Ctrl+C in the terminal does
        out, _ = p.communicate(timeout=20)
        res = json.loads(out.strip().splitlines()[-1])
        self.assertEqual(res, {'interrupted': True, 'ok': 0, 'not_started': 2})
        for j in jobs:
            d = job_dir(j)[0]
            self.assertFalse(lock_path(d).exists())
            self.assertFalse((d / 'summary.json').exists())
        rec = run_jobs(jobs, lanes=2, command=fake_command('ok'), log=lambda *a: None)
        self.assertEqual((rec['ok'], len(rec['quarantined'])), (4, 2))  # the 2 half-written runs were set aside
        self.assertTrue(all(status(job_dir(j)[0]) == 'done' for j in jobs))

    def test_real_run_fl_two_lanes(self):
        jobs = [job(self.tmp, 1), job(self.tmp, 2)]

        def real_with_synth(argv, threads):
            # the real run_fl.main, in a fresh process that also knows the synthetic dataset name
            code = ('import sys, json; sys.path.insert(0, {h!r})\nfrom iot_fl import data_fl\n'
                    'data_fl.DEFAULT_TASK["synth"] = "multiclass"\nimport run_fl\n'
                    'run_fl.main(json.loads(sys.argv[1]))\n').format(h=str(HERE))
            return [sys.executable, '-c', code, json.dumps(list(argv) + ['--threads', str(threads)])]
        rec = run_jobs(jobs, lanes=2, threads=1, command=real_with_synth, log=lambda *a: None)
        self.assertEqual(rec['ok'], 2, rec)
        for j in jobs:
            d = job_dir(j)[0]
            self.assertEqual(json.loads((d / 'settings.json').read_text())['threads'], 1)
        rec2 = run_jobs(jobs, lanes=2, threads=1, command=real_with_synth, log=lambda *a: None)
        self.assertEqual(rec2['done_before'], 2)


if __name__ == '__main__':
    unittest.main()


class TestTier1Grid(unittest.TestCase):
    def test_job_counts_and_unique_run_dirs(self):
        from iot_fl.grids import tier1_ton
        jobs = tier1_ton([1, 2])
        self.assertEqual(len(jobs), 2 * (64 + 512))
        dirs = [str(job_dir(j)[0]) for j in jobs]
        self.assertEqual(len(set(dirs)), len(dirs))                       # no two jobs share a run folder
        attacks = [j for j in jobs if '--attack' in j]
        self.assertEqual(len(attacks), 2 * 512)
        n10_rffl = [j for j in attacks if j[j.index('--N') + 1] == '10' and j[1] == 'rffl']
        self.assertEqual(len(n10_rffl), 2 * 4 * 4 * 2 * 5)              # alpha_rep sweep only at N = 10
        other_rffl = [j for j in attacks if j[j.index('--N') + 1] != '10' and j[1] == 'rffl']
        self.assertTrue(all(j[j.index('--alpha-rep') + 1] == '0.95' for j in other_rffl))
        self.assertTrue(any('lf-ddos_k1_s0.25_oneshot' in d for d in dirs))

    def test_tier3_tier4_grids(self):
        from iot_fl.grids import tier1_ton, tier3_edge, tier4_ton
        t3 = tier3_edge([1])
        self.assertEqual(len(t3), 36 + 288)
        d3 = [str(job_dir(j)[0]) for j in t3]
        self.assertEqual(len(set(d3)), len(d3))
        self.assertTrue(all('/edge-ml/v1/binary/' in d for d in d3))
        self.assertTrue(all(j[j.index('--alpha-rep') + 1] in ('0.5', '0.95', '0.99') for j in t3 if j[1] == 'rffl'))
        self.assertTrue(all(j[j.index('--clip') + 1] == '0.3227' for j in t3 if '--clip' in j))
        self.assertEqual({j[j.index('--partition') + 1] for j in t3}, {'iid', 'dirichlet'})
        self.assertTrue(any('lf-Vulnerability_scanner_k1_s0.75_oneshot' in d for d in d3))
        t4 = tier4_ton([1])
        self.assertEqual(len(t4), 36 + 288)
        d4 = [str(job_dir(j)[0]) for j in t4]
        self.assertEqual(len(set(d4)), len(d4))
        for N, k in (('5', '1'), ('10', '2'), ('20', '4')):          # ~20% attackers
            ks = {j[j.index('--n-attackers') + 1] for j in t4 if '--attack' in j and j[j.index('--N') + 1] == N}
            self.assertEqual(ks, {k})
        # Tier 4 reuses Tier 1 folders (clean references, N = 5 FedAvg / FLTrust / RFFL 0.95): 460 over 5 seeds
        shared = set(d4) & {str(job_dir(j)[0]) for j in tier1_ton([1])}
        self.assertEqual(len(shared), 92)

    def test_tier2_grid_and_smoke(self):
        from iot_fl.grids import smoke_tier2, tier1_ton, tier2_ton, tier4_ton
        jobs = tier2_ton([1])
        attacks = [j for j in jobs if '--attack' in j]
        self.assertEqual(len(attacks), 608)
        dirs = [str(job_dir(j)[0]) for j in jobs]
        self.assertEqual(len(set(dirs)), len(dirs))
        sf10 = [j for j in attacks if j[j.index('--attack') + 1] == 'sign-flip' and j[j.index('--N') + 1] == '10'
                and j[1] == 'rffl']
        self.assertEqual({j[j.index('--alpha-rep') + 1] for j in sf10}, {'0', '0.5', '0.9', '0.95', '0.99'})
        mr = [j for j in attacks if j[j.index('--attack') + 1] == 'model-replacement' and j[1] == 'rffl']
        self.assertEqual({j[j.index('--alpha-rep') + 1] for j in mr}, {'0.5', '0.95', '0.99'})
        # every clean reference is a Tier 1 or Tier 4 run folder
        refs = {str(job_dir(j)[0]) for j in jobs if '--attack' not in j}
        earlier = {str(job_dir(j)[0]) for j in tier1_ton([1]) + tier4_ton([1]) if '--attack' not in j}
        self.assertTrue(refs <= earlier, sorted(refs - earlier)[:3])
        self.assertTrue(any('/sf-l1_k1_s0.25_oneshot/' in d for d in dirs))
        self.assertTrue(any('/mr-ddos_g20_k1_s0_cont/N20_' in d for d in dirs))      # gamma = N
        smoke = smoke_tier2()
        self.assertEqual(len(smoke), 16)
        self.assertTrue(all('/_smoke/' in str(job_dir(j)[0]) for j in smoke))
