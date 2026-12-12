"""Read absolute selector costs from an existing audit; standard library only."""
import argparse
import json
from pathlib import Path

BACKENDS = ('serial', 'parallel', 'gpu', 'auto_once', 'auto_reuse')
LABELS = {0:'serial', 1:'parallel', 2:'gpu'}


def inspect(report, *, max_n=200, switches_only=False):
    if report['status'] != 'passed':
        raise ValueError('Expected a completed, passed audit')
    print('CONTEXT SETUP — milliseconds; auto includes calibration')
    for name, seconds in report['context_seconds'].items():
        print(f'{name:12s} {1000*seconds:12.3f}')
    print('\nPER-INDEX COSTS — microseconds; exclude context setup and GPU preconditioning')
    print('prep=index preparation/build; first may include a lazy index build.')
    print('sequence=prep + first + subsequent queries; delta compares complete sequences.')
    selected = 0
    for case in report['cases']:
        if case['n'] > max_n:
            continue
        rows = case['backends']
        one, reuse = rows['auto_once'], rows['auto_reuse']
        if switches_only and one['first_backend'] == reuse['last_backend']:
            continue
        selected += 1
        best = min(BACKENDS[:3], key=lambda k: rows[k]['sequence_seconds'])
        print(f"\n{case['layout']} n={case['n']} radius={case['radius']}; best forced sequence={best}")
        print('backend       prep_us    first_us warm_med_us  warm_min_us  warm_max_us sequence_us  delta_us choices')
        for name in BACKENDS:
            r = rows[name]
            warm = r['query_seconds'][1:]
            delta = r['sequence_seconds']-rows[best]['sequence_seconds']
            values = (r['build_seconds'], r['first_query_seconds'], r['median_query_seconds'],
                      min(warm), max(warm), r['sequence_seconds'], delta)
            choices = '/'.join(LABELS[b] for b in r['chosen_backends'])
            print(f'{name:12s}', ' '.join(f'{v*1e6:11.2f}' for v in values), choices)
        best_once = min(BACKENDS[:3], key=lambda k: rows[k]['build_seconds']+rows[k]['first_query_seconds'])
        extra = one['build_seconds']+one['first_query_seconds']-(rows[best_once]['build_seconds']+rows[best_once]['first_query_seconds'])
        print(f'auto_once extra per-index one-query cost vs {best_once}: {extra*1e6:.2f} us')
    print(f'\nCases displayed: {selected}')
    print('Warm min/max are observed ranges, not confidence intervals.')
    print('For a fresh-context total, add the appropriate context setup cost above.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('report', type=Path)
    p.add_argument('--max-n', type=int, default=200)
    p.add_argument('--switches-only', action='store_true')
    args = p.parse_args()
    inspect(json.loads(args.report.read_text()), max_n=args.max_n, switches_only=args.switches_only)
