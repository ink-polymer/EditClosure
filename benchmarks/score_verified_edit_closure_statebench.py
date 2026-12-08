"""Verify independent StateBench predictions and inputs before formal scoring."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

from experiments.io import sha
from . import edit_closure_statebench_rescreen as rescreen
from .edit_closure_statebench_qwen_resume import verify_completed
from .results.edit_closure_blind_intake_20261126.verify_statebench_rescreen import verify


def campaign_paths(campaign, original, output):
    return SimpleNamespace(run=campaign, original=original, output=output, roster=campaign/'roster.json',
                           bundles=campaign/'bundles', lock=campaign/'freeze.json', routes=campaign/'routes.json',
                           qwen=campaign/'qwen.json', projected=campaign/'projected-cpu.json', nfsm=campaign/'nfsm-inputs',
                           replay_projection=True, score_routed=True)


def verify_qwen(args):
    return verify_completed(SimpleNamespace(output=args.qwen, lock=args.lock, routes=args.routes, original=args.original))


def verify_nfsm(args):
    """Validate an existing NFSM result before allocating work to the remaining arms."""
    lock, groups = rescreen.routed_packet(args)
    rescreen.verify_inputs(lock, args)
    preparation = rescreen.read(args.nfsm/'preparation.json')
    expected_splits = {f'rescreen_{group}': len(rows) for group, rows in groups.items()}
    if preparation['routes'] != sha(args.routes) or preparation['new_splits'] != expected_splits:
        raise ValueError('The existing NFSM packet used different StateBench inputs or split coverage')
    frozen = rescreen.read(rescreen.NFSM_FREEZE)
    nfsm_args = SimpleNamespace(results=args.nfsm, history=rescreen.HISTORY, freeze=args.lock)
    packet, archived, manifest, _ = rescreen.official.check_inputs(nfsm_args, {**frozen, 'holdout': sha(args.lock)})
    if (packet['results'].keys() != archived['results'].keys() | expected_splits.keys()
            or any(packet['results'][split] != rows for split, rows in archived['results'].items())):
        raise ValueError('The existing NFSM packet lacks fixed splits or archived prediction parity')
    gold = rescreen.labels_reference.truth(args.bundles, rescreen.read(args.roster), lock)
    for group, routes in groups.items():
        split = f'rescreen_{group}'
        predictions, prompts = packet['results'][split], manifest['splits'][split]
        if len(predictions) != len(routes) or len(prompts) != len(routes):
            raise ValueError(f'The existing NFSM packet is incomplete in {group}')
        for route, result, prompt in zip(routes, predictions, prompts, strict=True):
            source, family, label = gold.pop((group, route['id']))
            identity = {'id': route['id'], 'source': source, 'family': family}
            state = result['prediction']
            if (any({k: item[k] for k in identity} != identity for item in (route, result, prompt))
                    or prompt['text'] != route['text'] or prompt['labels'] != label
                    or not isinstance(state, list) or len(state) != rescreen.SLOTS
                    or any(type(v) is not int or not 0 <= v <= rescreen.VALUES for v in state)
                    or result['exact'] is not (state == label)):
                raise ValueError(f'The existing NFSM prediction or prompt does not match {group}/{route["id"]}')
    if gold:
        raise ValueError('The existing NFSM packet omitted frozen StateBench programs')
    return {'packet': sha(args.nfsm/'nfsm.json'), 'verified_cases': sum(expected_splits.values())}


def score(args):
    evidence = verify(args)
    qwen = verify_qwen(args)
    evidence['verified_nfsm'] = verify_nfsm(args)
    rescreen.score(args)
    return evidence, qwen


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--campaign', type=Path, required=True)
    cli.add_argument('--original', type=Path, default=rescreen.HISTORY/'gpu')
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    score(campaign_paths(args.campaign, args.original, args.output))
