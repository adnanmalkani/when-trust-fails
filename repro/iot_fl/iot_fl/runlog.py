"""Per-round, per-client CSV logs (IOT_PHASE2_PLAN §7); test.csv; summary.json written last."""
import csv
import json
import math


def _num(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return '' if math.isnan(v) else repr(v)
    return v


class RunLogger:
    def __init__(self, out_dir, n_clients, per_client_files, round_fields, test_fields):
        self.out = out_dir
        self.files, self.writers = {}, {}
        for name in per_client_files:
            self._open(name, ['round'] + ['c{}'.format(i) for i in range(n_clients)])
        self._open('round', ['round'] + list(round_fields))
        self.round_fields = list(round_fields)
        self._open('test', ['round', 'split'] + list(test_fields))
        self.test_fields = list(test_fields)

    def _open(self, name, header):
        f = open(self.out / '{}.csv'.format(name), 'w', newline='')
        w = csv.writer(f)
        w.writerow(header)
        self.files[name], self.writers[name] = f, w

    def log_round(self, t, per_client, scalars):
        for name, vec in per_client.items():
            self.writers[name].writerow([t] + [_num(float(v)) if not isinstance(v, bool) else int(v) for v in vec])
        self.writers['round'].writerow([t] + [_num(scalars[k]) for k in self.round_fields])

    def log_test(self, t, split, metrics):
        self.writers['test'].writerow([t, split] + [_num(metrics.get(k, float('nan'))) for k in self.test_fields])

    def flush(self):
        for f in self.files.values():
            f.flush()

    def close(self):
        for f in self.files.values():
            f.close()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))
