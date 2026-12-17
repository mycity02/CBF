"""Extend the fixed Waymo comparison with batch 05, keeping prior results read-only."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / 'analysis_outputs'
OLD = RAW / 'waymo_native_holdout400_qp_batch_projection'
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate_waymo_native_holdout_batch import METHODS, contact_events, digest, run, save_new, summarize
from bmt.runtime_assurance.metrics import latency_stats

FULL = METHODS[-1]
QPHASH = '71fdc4b33c16e8411accd0c9f3c75a6ae304c271a4b00be947e9566548f073b6'
EXPECTED5 = '77b9e9b085127588ca7a8509fcb99ce1dd9a6157e11c081e2168714c2497a7c8'
CHECKS = ROOT / 'experiments/waymo_20261216_qp_projection'
PERIOD = 100.0


def check(ok, problem):
    if not ok:
        raise ValueError(problem)


def read(path, sha=None):
    if sha is not None:
        check(digest(path) == sha, f'Checksum mismatch: {path}')
    return json.loads(path.read_bytes())


def stable(episode):
    return {k: v for k, v in episode.items() if not k.startswith(('rta_filter_', 'rta_budget_', 'rta_deadline_'))}


def time_fifth():
    import eval_td3_policy_rta as evaluation
    paired = RAW / 'waymo_native_holdout100_batch05/paired_summary.json'
    source = read(paired)
    check(source['manifest_sha256'] == EXPECTED5, 'Unexpected fifth batch')
    original = read(paired.parent / (FULL + '.json'), source['per_arm_report_sha256'][FULL])
    samples = []

    def capture(values, deadline_ms):
        check(math.isclose(deadline_ms, PERIOD), 'Unexpected simulation period')
        samples.append(list(values))
        return latency_stats(values, deadline_ms)

    folder = HERE / 'serial05'
    folder.mkdir(exist_ok=False)
    dest = folder / 'batch05_full.json'
    start = datetime.now(timezone.utc).isoformat()
    with patch.object(evaluation, 'latency_stats', capture):
        run(Path(source['manifest']).parent, FULL, dest, EXPECTED5, qp_sha256=QPHASH)
    end = datetime.now(timezone.utc).isoformat()
    replay = read(dest)
    pooled = samples.pop()
    check(len(samples) == 100 and pooled == [x for s in samples for x in s], 'Invalid samples')
    rows, differences = [], []
    for first, second, trace in zip(original['episodes'], replay['episodes'], samples, strict=True):
        check(len(trace) == second['episode_length'] and all(math.isfinite(x) and x >= 0 for x in trace),
              'Invalid trace')
        if stable(first) != stable(second):
            differences.append(second['scenario_id'])
        rows.append(dict(scenario_index=second['scenario_index'], scenario_id=second['scenario_id'],
                         samples_ms=trace))
    tracefile = folder / 'batch05_latency_trace.json'
    save_new(tracefile, dict(batch=5, deadline_ms=PERIOD, episodes=rows))
    meta = dict(started_utc=start, finished_utc=end, qp_sha256=QPHASH,
                python=sys.version.split()[0], operating_system=platform.platform(),
                cpu_identifier=os.environ.get('PROCESSOR_IDENTIFIER'), torch_threads=1,
                paired_sha256=digest(paired), report_sha256=digest(dest), trace_sha256=digest(tracefile),
                manifest_sha256=EXPECTED5, differences_vs_parallel=differences,
                serial=latency_stats(pooled, PERIOD), misses=sum(x > PERIOD for x in pooled))
    save_new(folder / 'summary.json', meta)
    print('Timing complete:', json.dumps(meta))
    check(not differences, 'Serial replay differs from parallel evaluation')


if __name__ == '__main__':
    if sys.argv[1:] == ['time']:
        time_fifth()
    else:
        raise SystemExit('use time')
