# SPDX-License-Identifier: MIT
"""Exact 0/1 knapsack solver for the make.fun "0/1 Knapsack Blitz" bounty.

Reads one batch from /input/<id>.in (the only file in /input) and writes one
answer line per case to /output/<id>.out. Standard input is closed and
standard output is not read, so this program does all I/O through files.

Every case meets at least one of four bounds, so the solver picks the fast
exact method per case:
  (1) n * W small        -> DP over capacities
  (2) n * total value small -> DP over values (min weight per value)
  (3) n <= 30            -> meet in the middle
  (4) everything fits    -> sum of values
Python 3.13, standard library only, no network.
"""

import os
from bisect import bisect_right


def solve_capacity(items, W):
    """DP over capacities. dp[c] = best value with weight at most c."""
    dp = [0] * (W + 1)
    for w, v in items:
        prev = dp
        dp = prev[:w] + [a if a >= b + v else b + v
                         for a, b in zip(prev[w:], prev)]
    return dp[W]


def solve_value(items, W):
    """DP over values. dp[x] = min weight achieving value x."""
    total_v = 0
    for _, v in items:
        total_v += v
    inf = 1 << 62
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        if v == 0:
            continue
        prev = dp
        dp = prev[:v] + [a if a <= b + w else b + w
                         for a, b in zip(prev[v:], prev)]
    # The best value is usually near the total, so scan down from the top
    # and stop at the first achievable value instead of scanning all of dp.
    return next((x for x in range(total_v, -1, -1) if dp[x] <= W), 0)


def _subsets(part, W):
    subs = [(0, 0)]
    for w, v in part:
        subs += [(a + w, b + v) for a, b in subs if a + w <= W]
    return subs


def solve_mitm(items, W):
    """Meet in the middle for n <= 30."""
    half = len(items) // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    right.sort()
    # Prune dominated pairs: keep weights with strictly rising best value.
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    ans = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0:
            t = v + rv[i]
            if t > ans:
                ans = t
    return ans


def solve_pareto(items, W):
    """Fallback exact method: keep the nondominated (weight, value) pairs.

    Only reached if a case met none of the four bounds the rules promise;
    it is exact but can grow large, so it is a safety net, not the plan.
    """
    frontier = [(0, 0)]
    for w, v in items:
        merged = frontier + [(fw + w, fv + v) for fw, fv in frontier
                             if fw + w <= W]
        merged.sort()
        pruned = []
        best = -1
        for fw, fv in merged:
            if fv > best:
                best = fv
                pruned.append((fw, fv))
        frontier = pruned
    return frontier[-1][1] if frontier else 0


def solve_case(raw_items, W):
    """raw_items: list of (weight, value) for one case."""
    if W <= 0:
        return 0
    usable = []
    total_w = 0
    total_v = 0
    for w, v in raw_items:
        if w <= W:
            usable.append((w, v))
            total_w += w
            total_v += v
    n = len(usable)
    if n == 0:
        return 0
    if total_w <= W:
        return total_v
    # Zero-value items never change the answer; drop them to shrink n.
    items = [(w, v) for w, v in usable if v > 0]
    n = len(items)
    if n == 0:
        return 0
    total_v = 0
    for _, v in items:
        total_v += v
    cost_cap = n * (W + 1)
    cost_val = n * (total_v + 1)
    if n <= 30 and min(cost_cap, cost_val) > 100000:
        return solve_mitm(items, W)
    if cost_cap <= 2000000 and cost_cap <= cost_val:
        return solve_capacity(items, W)
    if cost_val <= 2000000:
        return solve_value(items, W)
    if cost_cap <= 2000000:
        return solve_capacity(items, W)
    return solve_pareto(items, W)


def main():
    names = os.listdir('/input')
    name = names[0]
    with open('/input/' + name, 'rb') as f:
        data = f.read()
    nums = list(map(int, data.split()))
    t = nums[0]
    pos = 1
    answers = []
    for _ in range(t):
        n = nums[pos]
        w_cap = nums[pos + 1]
        pos += 2
        raw = [(nums[pos + 2 * k], nums[pos + 2 * k + 1])
               for k in range(n)]
        pos += 2 * n
        answers.append(str(solve_case(raw, w_cap)))
    out_name = name[:-3] + '.out' if name.endswith('.in') else name + '.out'
    os.makedirs('/output', exist_ok=True)
    with open('/output/' + out_name, 'wb') as f:
        f.write(('\n'.join(answers) + '\n').encode())


if __name__ == '__main__':
    main()
