"""Check native DMR-FastFood test references and repeated historical nodes."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re

from experiments.io import atomic_json, sha


ADDRESS = re.compile(r'T:(\d+)(?: N:(v\d+))?')
NODE = re.compile(r'(v\d+) / (.+)')


def parts(graph):
    if isinstance(graph, dict):
        for key, value in graph.items():
            yield key
            yield from parts(value)
    elif isinstance(graph, str):
        yield graph


def audit(data):
    counts = Counter()
    source_dialogues = set()
    for dialogue in data:
        past = {}
        for turn in dialogue['turns']:
            at = int(turn['turnNumber'])
            counts['turns'] += 1
            graph = turn.get('annotation')
            tokens = tuple(parts(graph))
            counts['graph_turns'] += isinstance(graph, dict)
            if ':refer' in tokens:
                counts['referring_turns'] += 1
                source_dialogues.add(dialogue['conversationId'])
            for token in tokens:
                match = ADDRESS.fullmatch(token)
                if not match:
                    continue
                counts['reference_targets'] += 1
                source, node = int(match[1]), match[2]
                if node is None:
                    counts['turn_only_targets'] += 1
                    continue
                counts['exact_turn_and_node_targets'] += 1
                target = past.get(source, {}).get(node)
                if target is None:
                    counts['no_earlier_public_node'] += 1
                    continue
                counts['resolved_earlier_nodes'] += 1
                if ' || ' in target:
                    counts['resolved_lexical_nodes'] += 1
                    matches = [(t, n) for t, nodes in past.items() for n, text in nodes.items()
                               if text.casefold() == target.casefold()]
                    if len(matches) > 1:
                        counts['lexical_duplicate_targets'] += 1
                    if max(t for t, _ in matches) != source:
                        counts['lexical_recency_wrong_turn'] += 1
            past[at] = {match[1]: match[2] for token in tokens if (match := NODE.fullmatch(token))}
    return {'dialogues': len(data), 'dialogues_with_references': len(source_dialogues), **counts}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.test.read_bytes())
    atomic_json(args.out, {'input': sha(args.test), 'implementation': sha(__file__), 'source':
        'https://github.com/amazon-science/dialogue-meaning-representation/blob/main/dataset/dmr-fastfood/test.json',
        'scope': 'decoded corpus labels only; no taxi state or matched policy scores', **audit(data)}, replace=False)
