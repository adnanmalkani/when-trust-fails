"""Provenance for every result directory: commit, environment, seed. Same fields as rffl's
utils/provenance.py, plus scikit-learn."""
import datetime
import platform
import subprocess
import sys


def git_state(repo_dir):
    def run(*a):
        return subprocess.run(['git', '-C', str(repo_dir)] + list(a), capture_output=True, text=True).stdout.strip()
    try:
        return {'commit': run('rev-parse', 'HEAD') or None, 'branch': run('rev-parse', '--abbrev-ref', 'HEAD') or None,
                'dirty': bool(run('status', '--porcelain'))}  # untracked code counts; outputs are gitignored
    except OSError:
        return {'commit': None, 'branch': None, 'dirty': None}


def collect(repo_dir, seed, device):
    import numpy
    import pandas
    import sklearn
    import torch
    return {
        'git': git_state(repo_dir),
        'python': sys.version.split()[0], 'python_executable': sys.executable,
        'platform': platform.platform(), 'machine': platform.machine(),
        'torch': torch.__version__, 'numpy': numpy.__version__, 'pandas': pandas.__version__,
        'scikit-learn': sklearn.__version__,
        'nnpack_enabled': bool(torch._C._get_nnpack_enabled()), 'torch_threads': torch.get_num_threads(),
        'device': str(device), 'seed': seed, 'argv': sys.argv,
        'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    }
