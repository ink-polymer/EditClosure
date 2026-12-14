"""Check the certified common-routing accuracy ceiling against routed NFSM."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import torch

from experiments.io import atomic_json, sha
from benchmarks.matched_torch import BITS, VALUES, eval_projected, init_projector
from benchmarks.updaters import ADD, COPY, SET, decode, encode, rational_gate_error


@torch.no_grad()
def local_gate(path, archived):
    model,(cube,write,adder) = init_projector()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    model.eval()
    write_error = rational_gate_error(model.writer,cube,write)
    adder_error = rational_gate_error(model.adder,cube,adder)
    assert write_error==Fraction(archived['details']['write_max_error'])<1
    assert adder_error==Fraction(archived['details']['adder_max_error'])<1
    pairs = torch.cartesian_prod(torch.arange(VALUES),torch.arange(VALUES))
    codes = encode(pairs,BITS)
    zero = torch.zeros(len(pairs),dtype=torch.long)
    for kind in (SET,COPY,ADD):
        operand = torch.ones_like(zero) if kind==COPY else pairs[:,1]
        edits = torch.stack((zero+kind,zero,operand),dim=1)
        after = decode(model(codes,edits))
        target = (pairs[:,0]+pairs[:,1])%VALUES if kind==ADD else pairs[:,1]
        assert torch.equal(after[:,0],target) and torch.equal(after[:,1],pairs[:,1])
    output = eval_projected(model,[((COPY,0,1),),((ADD,0,4),),((SET,0,0),)],torch.device('cpu'))
    assert [row[0] for row in output]==[0,4,0]
    assert all(all(v==VALUES for v in row[1:]) for row in output)
    return {'weights':sha(path),'local_cases_per_operation':len(pairs),'untouched_register_preserved':True,
            'unwritten_examples_checked':len(output)}


def audit(group):
    project,routed = (json.loads((group/f'{m}.json').read_bytes()) for m in ('projected','routed'))
    match = ('data_sha256','tokens_sha256','training_examples','epochs','iterations','seed','slots','gate')
    assert all(project[k]==routed[k] for k in match)
    assert routed['details']['same_public_routing_as_projector']
    assert routed['details']['extracted_table_entries']==VALUES**2
    assert project['results'].keys()==routed['results'].keys()
    splits = {}
    for name,predictions in project['results'].items():
        contestants = routed['results'][name]
        assert predictions==contestants
        splits[name] = {'cases':len(predictions),'exact':sum(r['exact'] for r in predictions),'paired_difference':0.}
    return {'local':local_gate(group/'projected.pt',project),'splits':splits,
            'projected_scores':sha(group/'projected.json'),'routed_scores':sha(group/'routed.json')}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = {g.name:audit(g) for g in args.groups}
    atomic_json(args.output,{'source':sha(__file__),'results':report})
    for label,r in report.items():
        print(label,sum(x['cases'] for x in r['splits'].values()),'matching outputs',r['local'],flush=True)
