"""Exact paired premise revision on the monadic, universal ReviseQA fragment."""

from collections import Counter
import json
import re
from time import perf_counter_ns

import numpy as np

from .datasets import file_digest


ATOM = re.compile(r'(p_[0-9]+)\(([A-Za-z0-9_]+)\)')
TOKEN = re.compile(r'p_[0-9]+\([A-Za-z0-9_]+\)|[()¬→∧⊕∨↔]')
PRECEDENCE = {'↔': 1, '→': 2, '∨': 3, '⊕': 3, '∧': 4}


class UnsupportedFormula(ValueError):
    pass


def compile_formula(formula, subject, atoms):
    source = ''.join(formula.split())
    quantified = source.startswith('∀x')
    if quantified:
        source = source[2:]
    tokens = TOKEN.findall(source)
    if ''.join(tokens) != source:
        raise UnsupportedFormula('Unsupported FOL syntax')
    it = iter(tokens)
    current = next(it, None)

    def take():
        nonlocal current
        token = current
        current = next(it, None)
        return token

    def read(minimum=1):
        token = take()
        if token == '¬':
            left = ~read(5)
        elif token == '(':
            left = read()
            if take() != ')':
                raise UnsupportedFormula('Missing close parenthesis')
        else:
            atom = ATOM.fullmatch(token or '')
            if not atom or atom[2] not in ((subject, 'x') if quantified else (subject,)):
                raise UnsupportedFormula('Expected a unary predicate with the admitted argument')
            if atom[1] not in atoms:
                raise UnsupportedFormula('Edit introduces an undeclared predicate')
            left = atoms[atom[1]]
        while PRECEDENCE.get(current, 0) >= minimum:
            op = take()
            right = read(PRECEDENCE[op] + (op != '→'))
            if op == '↔':
                left = left == right
            elif op == '→':
                left = ~left | right
            elif op == '∨':
                left = left | right
            elif op == '⊕':
                left = left ^ right
            else:
                left = left & right
        return left

    result = read()
    if current is not None:
        raise UnsupportedFormula('Unexpected formula suffix')
    return result


def answer(worlds, goal):
    if not worlds.any():
        return 'Inconsistent'
    if not np.any(worlds & ~goal):
        return 'True'
    if not np.any(worlds & goal):
        return 'False'
    return 'Uncertain'


def inconsistent_subset(context, formulas, size):
    core = sorted(context)
    for removed in list(core):
        remaining = [formula for formula in core if formula != removed]
        worlds = np.ones(size, dtype=bool)
        for formula in remaining:
            worlds &= formulas[formula]
        if not worlds.any():
            core = remaining
    return core


def compare_sample(row):
    contexts = [set(row['original_context_fol'])]
    conclusions = [row['conclusion_fol']]
    gold = [row['answer']]
    for edit in row['edits']:
        contexts.append(set(edit['edited_context_fol']))
        conclusions.append(edit['conclusion_fol'])
        gold.append(edit['answer'])
    atoms = sorted(set(ATOM.findall(' '.join(conclusions[:1] + sorted(contexts[0])))))
    names = set(arg for _, arg in atoms) - {'x'}
    predicates = sorted({predicate for predicate, _ in atoms})
    if len(names) != 1 or len(predicates) > 20:
        raise UnsupportedFormula('Requires one named entity and at most 20 unary predicates')
    size = 1 << len(predicates)
    indexes = np.arange(size, dtype=np.uint32)
    tables = {name: (indexes & (1 << i)) != 0 for i, name in enumerate(predicates)}
    subject = next(iter(names))
    formulas = {}
    compile_ns = 0
    count = np.zeros(size, dtype=np.int32)
    active = set()
    rows = []
    for i, (context, query, label) in enumerate(zip(contexts, conclusions, gold)):
        compile_start = perf_counter_ns()
        for formula in sorted((context | {query}) - formulas.keys()):
            formulas[formula] = compile_formula(formula, subject, tables)
        compile_ns += perf_counter_ns() - compile_start
        start = perf_counter_ns()
        full = np.ones(size, dtype=bool)
        for formula in sorted(context):
            full &= formulas[formula]
        full_label = answer(full, formulas[query])
        full_ns = perf_counter_ns() - start
        start = perf_counter_ns()
        for formula in sorted(active - context):
            count -= ~formulas[formula]
        for formula in sorted(context - active):
            count += ~formulas[formula]
        inc_label = answer(count == 0, formulas[query])
        inc_ns = perf_counter_ns() - start
        if not np.array_equal(full, count == 0) or inc_label != full_label:
            raise RuntimeError('Incremental and independent ReviseQA executions diverged')
        result = {'stage': i, 'gold': label, 'prediction': full_label,
                  'stale_prediction': rows[-1]['prediction'] if rows else None,
                  'added': len(context - active), 'removed': len(active - context),
                  'full_premises': len(context), 'full_ns': full_ns, 'incremental_ns': inc_ns}
        if full_label == 'Inconsistent':
            result['inconsistent_premises'] = inconsistent_subset(context, formulas, size)
        rows.append(result)
        active = context
    return {'predicates': len(predicates), 'worlds': size, 'formula_compilation_ns': compile_ns,
            'formula_table_bytes': len(formulas) * size, 'extra_incremental_state_bytes': count.nbytes, 'rows': rows}


def compare_reviseqa(directory):
    rows = {}
    unsupported = Counter()
    samples = sorted(directory.glob('ex_*.json'))
    for path in samples:
        try:
            rows[path.stem] = {'sha256': file_digest(path), **compare_sample(json.loads(path.read_text()))}
        except UnsupportedFormula as exc:
            unsupported[str(exc)] += 1
    if not rows:
        raise ValueError('No admissible ReviseQA examples')
    changes = [row for case in rows.values() for row in case['rows'][1:]]
    return {'samples': len(samples), 'verified_fragment_cases': len(rows), 'unsupported': dict(unsupported),
            'edits': len(changes), 'correct_against_published_labels': sum(r['gold'] == r['prediction'] for r in changes),
            'stale_correct': sum(r['gold'] == r['stale_prediction'] for r in changes),
            'incremental_matches_full': True, 'case_results': rows}
