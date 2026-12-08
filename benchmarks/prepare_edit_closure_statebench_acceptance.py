"""Freeze source-disjoint StateBench screening IDs without loading program text or labels."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import pyarrow.parquet as pq

from experiments.io import atomic_json, sha
from .datasets import STATEBENCH_REVISION


FAMILIES = ('aperiodic','periodic','r-trivial','solvable')
FORMATS = {
    'spreadsheet-cells-modular':FAMILIES,
    'status-lights':FAMILIES[:-1],
    'cube-painting':FAMILIES[:-1],
    'people-in-rooms':FAMILIES[:-1],
}
ROWS_PER_CELL = 20
SAMPLING_KEY = 'editclosure-statebench-screen-v1'
COLUMNS = ('example_id','source_example_id','complexity')


def prior_sources(paths):
    seen, previous = set(), []
    for path in paths:
        with path.open() as file:
            metadata = json.loads(next(file))
            if metadata['revision'] != STATEBENCH_REVISION:
                raise ValueError(f'A historical bundle uses a different release: {path.name}')
            seen.update(json.loads(line)['source_example_id'] for line in file)
        previous.append({'name':path.name,'sha256':sha(path)})
    return seen,previous


def available_shards(config):
    for bucket,directory in (('4k',config.raw),('16k',config.long),('32k',config.long)):
        for family in FAMILIES:
            stem = family if bucket == '4k' else f'{bucket}-{family}'
            yield bucket,family,tuple(sorted(directory.glob(stem+'-*.parquet')))
    for name,families in FORMATS.items():
        directory = config.syntax if name in ('spreadsheet-cells-modular','status-lights') else config.extra
        for family in families:
            yield name,family,tuple(sorted(directory.glob(f'{name}--{family}--test__tokens_4k-*.parquet')))


def choose(paths, bucket, family, excluded):
    available, provenance, samples = {}, [], {}
    for path in paths:
        provenance.append({'shard':path.name,'sha256':sha(path)})
        for row in pq.read_table(path,columns=list(COLUMNS)).to_pylist():
            identity, source = row['example_id'],row['source_example_id']
            if row['complexity'] != family or source in available or identity in samples:
                raise ValueError(f'Invalid or duplicate source in {bucket}/{family}')
            available[source] = identity
            samples[identity] = {'source':source,'example':identity,'shard':path.name}
    candidates = set(available)-excluded
    if len(candidates) < ROWS_PER_CELL:
        raise ValueError(f'{bucket}/{family} has only {len(candidates)} unexposed sources')
    # Identity-only order, fixed before any outcome is available. Share ranks for
    # sources that occur in more than one cell so later analysis can pair them.
    ordering = sorted(candidates,key=lambda x:(sha256(f'{SAMPLING_KEY}|{x}'.encode()).digest(),x))
    return {'bucket':bucket,'family':family,'eligible_sources':len(candidates),'shards':provenance,
            'samples':[samples[available[source]] for source in ordering[:ROWS_PER_CELL]]}


def run(config):
    excluded, evidence = prior_sources(config.exclude)
    cells = [choose(paths,bucket,family,excluded) for bucket,family,paths in available_shards(config)]
    families = defaultdict(set)
    for cell in cells:
        families[cell['bucket']].update(row['source'] for row in cell['samples'])
    selected = set().union(*families.values())
    assert len(cells) == 25 and not (excluded & selected)
    report = {'release':STATEBENCH_REVISION,'sampling':SAMPLING_KEY,'rows_per_cell':ROWS_PER_CELL,
              'source_ids':len(selected),'by_bucket_source_ids':{k:len(v) for k,v in families.items()},
              'excluded_sources':len(excluded),'exclusions':evidence,'read_columns':COLUMNS,
              'cells':cells,'source':sha(Path(__file__))}
    atomic_json(config.output,report)
    print('Screening manifest',len(cells),'cells',sum(len(c['samples']) for c in cells),'cases',
          len(selected),'original sources',len(excluded),'earlier sources excluded',flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('raw','long','syntax','extra','output'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--exclude',nargs='+',type=Path,required=True)
    config = cli.parse_args()
    if config.output.exists():
        cli.error('Use a new manifest path')
    run(config)
