"""Separate jobs of the third pilot (Section 2 of its design): the division of the bins of the starting solution into
groups, and the merge of the solutions of the jobs (Proposition 1: their union is a solution, whose cost is the sum
of theirs)."""
import heapq
import json
import math


def num_jobs(n, per_job):
    """P = ceil(n / N), at least 1."""
    return max(1, math.ceil(n / per_job))


def group_sizes(n, P):
    """The first P - 1 groups have ceil(n / P) bins and the last the others."""
    a = math.ceil(n / P)
    sizes = [a] * (P - 1) + [n - a * (P - 1)]
    if min(sizes) <= 0:
        raise ValueError(f"{n} bins cannot form {P} groups of ceil(n / P) bins")
    return sizes


def form_groups(bins, slack, per_job):
    """Divides the bins (a list of (bin type id, [(sku id, q), ...])) into P = ceil(n / per_job) groups, each grown
    like a part: its seed is the bin not yet assigned with the largest slack, and it grows by adding, among the bins
    not yet assigned that hold a group of an SKU already in the group, the one with the largest slack, or the bin not
    yet assigned with the largest slack when there is none, until it has its size; ties by the smaller index.
    Returns the groups as lists of indices in increasing order."""
    n = len(bins)
    if n == 0:
        return []
    sizes = group_sizes(n, num_jobs(n, per_job))
    sku_bins = {}
    for k, (_, groups) in enumerate(bins):
        for sid, _ in groups:
            sku_bins.setdefault(sid, []).append(k)
    order = sorted(range(n), key=lambda k: (-slack[k], k))
    assigned = [False] * n
    ptr = 0
    out = []
    for size in sizes:
        group, heap, seen = [], [], set()

        def add(k):
            assigned[k] = True
            group.append(k)
            for sid, _ in bins[k][1]:
                if sid not in seen:
                    seen.add(sid)
                    for j in sku_bins[sid]:
                        if not assigned[j]:
                            heapq.heappush(heap, (-slack[j], j))
        while len(group) < size:
            while heap and assigned[heap[0][1]]:
                heapq.heappop(heap)
            if heap:
                add(heapq.heappop(heap)[1])
                continue
            while assigned[order[ptr]]:
                ptr += 1
            add(order[ptr])
        out.append(sorted(group))
    if sorted(k for g in out for k in g) != list(range(n)):
        raise AssertionError("the groups do not form a partition of the bins")
    return out


def total_history(histories):
    """The cost of the union of the jobs over time, from their histories [(seconds, cost)], each starting at 0: a
    list [(seconds, total cost)] starting with the total cost at the start, then one entry per later time at which
    some job's cost changed (the last value at that time)."""
    events = sorted((t, i, p, c) for i, h in enumerate(histories) for p, (t, c) in enumerate(h))   # keeps the order
    cur = [h[0][1] for h in histories]
    if any(h[0][0] != 0 for h in histories):
        raise ValueError("every history must start at time 0")
    out = [(0.0, sum(cur))]
    for t, i, _, c in events:
        cur[i] = c
        total = sum(cur)
        if t == out[-1][0] and len(out) > 1:          # the first entry is kept: the cost at the start
            out[-1] = (t, total)
        elif total != out[-1][1]:
            out.append((t, total))
    return out


def check_groups(groups, n, per_job):
    """Raises ValueError unless `groups` is a partition of range(n) into the groups of sizes group_sizes(n, P) (in
    some order of the sizes), P = num_jobs(n, per_job), each in increasing order."""
    P = num_jobs(n, per_job)
    if len(groups) != P:
        raise ValueError(f"{len(groups)} groups, {P} expected")
    if sorted(len(g) for g in groups) != sorted(group_sizes(n, P)):
        raise ValueError("the groups do not have the sizes of the rule")
    if any(list(g) != sorted(g) for g in groups) or sorted(k for g in groups for k in g) != list(range(n)):
        raise ValueError("the groups do not form a partition of the bins")


def write_groups(path, dataset, start, per_job, groups, source):
    """Writes the groups with what identifies the starting solution (heuristic, cost, bins) and their source."""
    check_groups(groups, start["bins"], per_job)
    with open(path, "w") as f:
        json.dump(dict(dataset=dataset, start=start, bins_per_job=per_job, source=source, groups=groups), f)


def read_groups(path, dataset, start, per_job):
    """The groups of the file `path`, checked against the dataset, the starting solution and the bins per job."""
    with open(path) as f:
        g = json.load(f)
    if g["dataset"] != dataset or g["start"] != start or g["bins_per_job"] != per_job:
        raise ValueError(f"{path} was made for {g['dataset']}, start {g['start']} and {g['bins_per_job']} bins per "
                         f"job, not for {dataset}, start {start} and {per_job}")
    check_groups(g["groups"], start["bins"], per_job)
    return g["groups"]
