"""Schedule the same closed DAG updates with a bit mask of pending nodes."""


class BitmapDAG:
    def __init__(self, program, initial, *, gate):
        self.program = program.validate()
        if len(initial) != program.roots or any(value not in (0, 1) for value in initial):
            raise ValueError('Invalid root assignments')
        self.gate = gate
        self.values = list(initial)
        self.children = [0] * program.n
        for node, (operation, parents) in enumerate(program.rules, program.roots):
            self.values.append(gate(operation, tuple(self.values[p] for p in parents)))
            for parent in parents:
                self.children[parent] |= 1 << node

    def update(self, root, value):
        if not 0 <= root < self.program.roots or value not in (0, 1):
            raise ValueError('Expected a binary root assignment')
        values = self.values
        if values[root] == value:
            return 0
        values[root] = value
        pending = self.children[root]
        calls = 0
        while pending:
            lowest = pending & -pending
            pending ^= lowest
            node = lowest.bit_length() - 1
            operation, parents = self.program.rules[node - self.program.roots]
            updated = self.gate(operation, tuple(values[p] for p in parents))
            calls += 1
            if updated != values[node]:
                values[node] = updated
                # Children come later in topological order. OR merges multiple
                # wakeups before a shared descendant is evaluated.
                pending |= self.children[node]
        return calls

    def state(self):
        return tuple(self.values)
