"""Export the completed independent DAG confirmation, including failed comparisons."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.analyze import write_csv
from experiments.io import read_checked_json, sha, sync_parent
from .edit_closure_formal_suite_report import dag_screen_rows


def confirmed_rows(locked, report_path, receipt_path):
    receipt = json.loads(receipt_path.read_bytes())
    report = read_checked_json(report_path, receipt['report'], 'The retained DAG report changed')
    lock = read_checked_json(locked/'lock.json', receipt['lock'], 'The DAG confirmation lock changed')
    plan = read_checked_json(locked/'preregistration.json', lock['preregistration'],
                             'The DAG confirmation plan changed')
    roster = read_checked_json(locked/'roster.json', lock['roster'], 'The DAG confirmation roster changed')
    scored = {(row['cell'], row['program_id'], row['schedule']) for row in report['cases']}
    planned = {(row['group'], row['program_id'], row['schedule']) for row in roster['cases']}
    if (receipt['preregistration'] != lock['preregistration'] or receipt['missing_arms']
            or lock['arms'] != plan['arms'] or lock['horizons'] != plan['horizons']
            or receipt['cases'] != len(planned) or scored != planned
            or report['family'] != lock['family'] or report['family'] != plan['family']
            or report['matches_exact_reference'] != receipt['candidate_exact_trajectories']):
        raise ValueError('The scored DAG confirmation differs from the preregistered experiment')
    sizes = Counter(group for group, _ in {(g, p) for g, p, _ in planned})
    if sizes != plan['groups']:
        raise ValueError('The scored DAG groups have different template counts')

    matrix = {'methods': [arm for arm in lock['arms'] if arm != 'local_dag'],
              'programs_per_group': plan['groups'], 'horizons': plan['horizons'], 'schedules': plan['schedules']}
    rows = list(dag_screen_rows({'independent_report': report, 'independent_evidence': receipt}, matrix))
    admitted = (all(row['verdict'] == ('tie' if row['baseline'] == 'symbolic' else 'win') for row in rows)
                and receipt['candidate_exact_trajectories'] == receipt['cases'])
    if report['passed'] is not admitted or receipt['passed'] is not admitted:
        raise ValueError('The reproduced verdict differs from the DAG confirmation receipt')
    return rows, admitted


def markdown(rows, admitted):
    verdicts = ('win', 'tie', 'loss', 'inconclusive')
    counts = {}
    for row in rows:
        counts.setdefault(row['baseline'], Counter())[row['verdict']] += 1
    lines = ['# EditClosure DAG 独立确认', '', f'原门槛验收**{"通过" if admitted else "未通过"}**。', '',
             '| 对照 | 胜 | 平 | 负 | 区间未决 |', '|---|---:|---:|---:|---:|']
    for baseline, outcomes in sorted(counts.items()):
        lines.append(f'| `{baseline}` | ' + ' | '.join(str(outcomes[v]) for v in verdicts) + ' |')
    lines.extend(['', '神经对照采用锁定的 95% 校正配对区间。符号参考采用逐例等价。', '',
                  '上一轮未决的规模外推第 8 步结果如下。', '',
                  '| 对照 | EditClosure | 对照准确率 | 差值及 95% 区间（百分点） |',
                  '|---|---:|---:|---:|'])
    for row in rows:
        if row['group'] == 'size' and row['horizon'] == 8 and row['baseline'] in ('fresh_direct', 'fresh_reencode'):
            lines.append(f"| `{row['baseline']}` | {row['candidate_pct']:.2f}% | {row['baseline_pct']:.2f}% | "
                         f"{row['delta_pp']:+.2f} [{row['ci95_low_pp']:.2f}, {row['ci95_high_pp']:.2f}] |")
    lines.extend(['', '全部组、长度、配对差值和区间见 [逐项比较](comparisons.csv)。', ''])
    return '\n'.join(lines)


def publish(locked, report, receipt, output):
    rows, admitted = confirmed_rows(locked, report, receipt)
    with TemporaryDirectory(prefix='.dag-comparisons-', dir=output.parent) as temporary:
        staged = Path(temporary)/'tables'
        staged.mkdir()
        write_csv(staged/'comparisons.csv', rows)
        (staged/'SUMMARY.md').write_text(markdown(rows, admitted), encoding='utf-8')
        if output.exists():
            if any(sha(output/p.name) != sha(p) for p in staged.iterdir()):
                raise ValueError('Published DAG tables differ from the verified experiment')
        else:
            staged.rename(output)
            sync_parent(output)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('locked', 'report', 'receipt', 'output'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    publish(args.locked, args.report, args.receipt, args.output)
