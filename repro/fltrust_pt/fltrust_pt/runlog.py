"""Per-round CSV logging. Rows are written as the run progresses, so an interrupted run keeps its data
(RFFL only wrote at the end). summary.json is written last; its absence marks an incomplete run."""
import csv
import json


def _fmt(values):
    return ['{:.6g}'.format(v) for v in values]


class RunLogger:
    def __init__(self, out_dir, n_clients, per_client_files):
        self.out_dir = out_dir
        self.files, self.writers = {}, {}
        header = ['iter'] + ['c{}'.format(i) for i in range(n_clients)]
        for name in per_client_files:
            cols = header + (['server'] if name == 'norm' else [])
            self._open(name, cols)
        self._open('test', ['iter', 'test_err', 'elapsed_s'])
        self._open('root_loss', ['iter', 'root_loss'])

    def _open(self, name, header):
        f = open(self.out_dir / '{}.csv'.format(name), 'w', newline='')
        w = csv.writer(f)
        w.writerow(header)
        self.files[name], self.writers[name] = f, w

    def log_round(self, it, diag):
        for name, w in self.writers.items():
            if name == 'test':
                continue
            if name == 'root_loss':
                w.writerow([it, '{:.6g}'.format(diag['root_loss'])])
                continue
            if name == 'included':
                row = [int(v) for v in diag['included'].tolist()]
            else:
                row = _fmt(diag[name].tolist())
                if name == 'norm' and 'server_norm' in diag:
                    row.append('{:.6g}'.format(float(diag['server_norm'])))
            w.writerow([it] + row)

    def log_test(self, it, test_err, elapsed):
        self.writers['test'].writerow([it, '{:.6g}'.format(test_err), '{:.1f}'.format(elapsed)])
        self.flush()

    def flush(self):
        for f in self.files.values():
            f.flush()

    def close(self):
        for f in self.files.values():
            f.close()


def write_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, sort_keys=True)
