"""A standalone text illustration of A driving B; only Python's standard library.

The functions come first; edit RULES_A and RULES_B near the end. Rules use the
.bnet style with !, &, | (or not, and, or). A variables
referenced by B are automatically selected as outputs.

Each graph row is ``vertex successor``; ``i`` immediately after a vertex marks
it as initial in that graph, whether it is a source or target. A suffix such as
#1 distinguishes vertices with the same state but different futures. The names
A1, B1, ... are local block names for readability.
"""

import ast
from itertools import product

def parse_rules(rules):
    """Parse rule targets and expressions, including referenced variable names."""
    names, codes, referenced = [], [], set()
    for line in rules.strip().splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, expr = (part.strip() for part in line.split(",", 1))
            expr = expr.replace("!", " not ").replace("&", " and ").replace("|", " or ").strip()
            tree = ast.parse(expr, mode="eval")
            names.append(name)
            codes.append(compile(tree, name, "eval"))
            referenced.update(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))
    return names, codes, referenced


def make_bn(rules, input_names=()):
    """Turn rule text into (variable names, step(state, inputs) -> next state)."""
    names, codes, _ = parse_rules(rules)

    def step(state, inputs=()):
        values = dict(zip(names, state)) | dict(zip(input_names, inputs))
        return tuple(int(eval(code, {"__builtins__": {}}, values)) for code in codes)

    return names, step


def all_states(n):
    return list(product((0, 1), repeat=n))


def shortest_sequence(transient, period):
    """Canonical representation of an infinite eventually periodic sequence."""
    transient, period = list(transient), list(period)
    for size in range(1, len(period) + 1):
        if len(period) % size == 0 and period == period[:size] * (len(period) // size):
            period = period[:size]
            break
    while transient and transient[-1] == period[-1]:
        period = [transient.pop()] + period[:-1]
    return tuple(transient), tuple(period)


def trajectory_A(initial, bn_A):
    """Return states before the first repeated state, and the cycle start."""
    states, seen = [], {}
    state = initial
    while state not in seen:
        seen[state] = len(states)
        states.append(state)
        state = bn_A(state)
    return states, seen[state]


def output_sequence(trajectory, output_index):
    states, cycle_start = trajectory
    values = [tuple(state[i] for i in output_index) for state in states]
    return shortest_sequence(values[:cycle_start], values[cycle_start:])


def trajectory_B(initial, sequence, bn_B):
    """Stop when both B's state and the position in A's output repeat."""
    transient, period = sequence
    values = transient + period
    states, seen = [], {}
    state, position = initial, 0
    while (state, position) not in seen:
        seen[(state, position)] = len(states)
        states.append(state)
        state = bn_B(state, values[position])
        position += 1
        if position == len(values):
            position = len(transient)
    return states, seen[(state, position)]


def same_future(a, b, states, successors):
    """Compare two occurrences until states differ or an occurrence pair repeats."""
    seen = set()
    while (a, b) not in seen:
        if states[a] != states[b]:
            return False
        seen.add((a, b))
        a, b = successors[a], successors[b]
    return True


def merge_trajectories(trajectories):
    """Merge occurrences with identical state futures, including in mid-trajectory."""
    states, successors, initial = {}, {}, set()
    for number, (path, cycle_start) in enumerate(trajectories):
        initial.add((number, 0))
        for position, state in enumerate(path):
            vertex = (number, position)
            states[vertex] = state
            successors[vertex] = (number, position + 1 if position + 1 < len(path) else cycle_start)

    groups, owner = [], {}
    for vertex in states:
        for index, group in enumerate(groups):
            if same_future(vertex, group[0], states, successors):
                group.append(vertex)
                owner[vertex] = index
                break
        else:
            owner[vertex] = len(groups)
            groups.append([vertex])

    # Give an initial vertex the unsuffixed name when its state is repeated.
    initial_groups = {owner[vertex] for vertex in initial}
    order = sorted(range(len(groups)), key=lambda index: (index not in initial_groups, index))
    names, counts = {}, {}
    for index in order:
        state = "".join(map(str, states[groups[index][0]]))
        count = counts.get(state, 0)
        name = state if count == 0 else f"{state}#{count}"
        names[index] = name + ("i" if index in initial_groups else "")
        counts[state] = count + 1

    rows = []
    for index in order:
        vertex = groups[index][0]
        rows.append(f"{names[index]} {names[owner[successors[vertex]]]}")
    return "\n".join(rows)


def infer_output_A(rules_A, rules_B):
    """Find A variables referenced by B, in A's rule order."""
    names_A, _, _ = parse_rules(rules_A)
    _, _, referenced = parse_rules(rules_B)
    return [name for name in names_A if name in referenced]


def prepare_networks(rules_A, rules_B, output_A=None):
    """Build the networks and identify A's variables sent to B."""
    names_A, bn_A = make_bn(rules_A)
    if output_A is None:
        output_A = infer_output_A(rules_A, rules_B)
    if len(set(output_A)) != len(output_A):
        raise ValueError("A's output variables must be unique.")
    missing = [name for name in output_A if name not in names_A]
    if missing:
        raise ValueError(f"A has no output variables: {missing}")
    names_B, bn_B = make_bn(rules_B, input_names=output_A)
    if set(names_A) & set(names_B):
        raise ValueError("A and B must have distinct state variable names.")
    _, _, referenced_B = parse_rules(rules_B)
    missing_inputs = referenced_B.intersection(names_A) - set(output_A)
    if missing_inputs:
        raise ValueError(f"B references A variables not selected as outputs: {sorted(missing_inputs)}")
    output_index = [names_A.index(name) for name in output_A]
    return names_A, bn_A, names_B, bn_B, output_index


def build(rules_A, rules_B, output_A=None):
    """Return graph blocks, their A output sequences, and two factored strings."""
    names_A, bn_A, names_B, bn_B, output_index = prepare_networks(
        rules_A, rules_B, output_A
    )
    groups = {}
    for initial in all_states(len(names_A)):
        trajectory = trajectory_A(initial, bn_A)
        groups.setdefault(output_sequence(trajectory, output_index), []).append(trajectory)

    blocks, sequences, terms = {}, {}, []
    for number, (sequence, trajectories) in enumerate(groups.items(), 1):
        a, b = f"A{number}", f"B{number}"
        sequences[a] = sequence
        blocks[a] = merge_trajectories(trajectories)
        blocks[b] = merge_trajectories(
            [trajectory_B(initial, sequence, bn_B) for initial in all_states(len(names_B))]
        )
        terms.append((a, b))

    expression = "\n+\n".join(f"{a}\n*\n{b}" for a, b in terms)
    factored_text = "\n+\n".join(
        f"{a}\n{blocks[a]}\n*\n{b}\n{blocks[b]}" for a, b in terms
    )
    return blocks, sequences, expression, factored_text


def create_factored(rules_A, rules_B, output_A=None):
    """Return the factored representation as a text string."""
    return build(rules_A, rules_B, output_A)[3]


def create_full_stg(rules_A, rules_B, output_A=None):
    """Return one unmarked source/successor row per full-network state."""
    names_A, bn_A, names_B, bn_B, output_index = prepare_networks(
        rules_A, rules_B, output_A
    )
    rows = []
    for state in all_states(len(names_A) + len(names_B)):
        a, b = state[:len(names_A)], state[len(names_A):]
        successor = bn_A(a) + bn_B(b, tuple(a[i] for i in output_index))
        rows.append(f"{''.join(map(str, state))} {''.join(map(str, successor))}")
    return "\n".join(rows)


def sequence_text(sequence, output_A):
    glue = "" if len(output_A) == 1 else ","
    transient, period = (glue.join("".join(map(str, v)) for v in part) for part in sequence)
    return f"{transient}({period})"


# ---- 4 node network -------------------------------------------

RULES_A = """
x1, !x1 | !x2
x2, !x1 | x2
"""
RULES_B = """
x3, x4 & x1
x4, x3
"""

blocks, sequences, expression, factored_text = build(RULES_A, RULES_B)
output_A = infer_output_A(RULES_A, RULES_B)
full_text = create_full_stg(RULES_A, RULES_B) #not actually needed, has same size regardless of actual rules

print("\nExample with 4 variables")
#for name, sequence in sequences.items(): print(f"{name} output: {sequence_text(sequence, output_A)}")

for name, text in [("Factored STG", factored_text), ("Expanded STG", full_text)]:
    data = text.encode("utf-8")
    print(name, "size:", len(data), "bytes")

#show the STG in string form
print("\nFactored STG string:")
print(factored_text)
print("\nExpanded STG string:")
print(full_text)


#-----------6 node network--------------------
RULES_A = """
x1, x1 & !x3
x2, !x2 & !x3
x3, x1 | !x2
"""
RULES_B = """
x4, x5 & x1
x5, x6
x6, x4 & x5
"""

blocks, sequences, expression, factored_text = build(RULES_A, RULES_B)
output_A = infer_output_A(RULES_A, RULES_B)
full_text = create_full_stg(RULES_A, RULES_B) #not actually needed, has same size regardless of actual rules

print("\nExample with 6 variables")
#for name, sequence in sequences.items(): print(f"{name} output: {sequence_text(sequence, output_A)}")

for name, text in [("Factored STG", factored_text), ("Expanded STG", full_text)]:
    data = text.encode("utf-8")
    print(name, "size:", len(data), "bytes")

#show the STG in string form
print("\nFactored STG string:")
print(factored_text)
print("\nExpanded STG string:")
print(full_text)


#-----------20 node network--------------------
RULES_A = """
x1, x1 & x2 & x3
x2, x1 & x3
x3, (x1 & x2) | x4
x4, x5 & x8
x5, x6
x6, x7
x7, x8
x8, x9 | x3
x9, x10
x10, x1 & x3
"""
RULES_B = """
x11, x12 & x1
x12, x13
x13, x14
x14, x15
x15, x16 | x12
x16, x17
x17, x18
x18, x19 & x13
x19, x20
x20, x11
"""

blocks, sequences, expression, factored_text = build(RULES_A, RULES_B)
output_A = infer_output_A(RULES_A, RULES_B)
full_text = create_full_stg(RULES_A, RULES_B) #not actually needed, has same size regardless of actual rules

print("\nExample with 20 variables")
#for name, sequence in sequences.items(): print(f"{name} output: {sequence_text(sequence, output_A)}")

for name, text in [("Factored STG", factored_text), ("Expanded STG", full_text)]:
    data = text.encode("utf-8")
    mb = len(data) / (1024**2)
    print(f"{name} size: {len(data)} bytes ({mb:.2f} MB)")


#-----------30 node network--------------------
RULES_A = """
x1, x1 & x2 & x15
x2, x1 & x15
x3, x1
x4, x3
x5, x4 & x13
x6, x5 | x15
x7, x6
x8, x7
x9, x8 & x4
x10, x9
x11, x10
x12, x11
x13, x12
x14, x13
x15, (x1 & x2) | x14
"""
RULES_B = """
x16, x17 & x1
x17, x18
x18, x19
x19, x20
x20, x21 | x28
x21, x22
x22, x23 & x26
x23, x24
x24, x25
x25, x26
x26, x27 | !x18
x27, x28
x28, x29
x29, x30
x30, x16
"""

blocks, sequences, expression, factored_text = build(RULES_A, RULES_B)
output_A = infer_output_A(RULES_A, RULES_B)

print("\nExample with 30 variables")
#for name, sequence in sequences.items(): print(f"{name} output: {sequence_text(sequence, output_A)}")

for name, text in [("Factored STG", factored_text)]:
    data = text.encode("utf-8")
    mb = len(data) / (1024**2)
    print(f"{name} size: {len(data)} bytes ({mb:.2f} MB)")
print("Expanded STG: 66571993088 bytes (66.6GB)") #no need to compute it, has same size regardless of actual rules
