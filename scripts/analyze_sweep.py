"""Analyze the desync sweep.

Two levels of inference, reported separately on purpose:

  episode level  treats each of the 500 rollouts per arm as independent. It is the number
                 everyone quotes and it is overconfident here, because every episode in an
                 arm was produced by ONE trained policy: the arm is the randomization unit,
                 not the episode.
  arm level      treats each trained policy as one observation. Honest, and with two arms
                 per cell, nearly powerless on its own.

Reporting only the first is how a sweep like this talks itself into a finding. Reporting only
the second throws away the 500 rollouts. Both appear below, and the matched pairs - each
defect arm against the clean arm that shares its TRAINING seed - carry the headline.
"""

import itertools
import json
import math
import os
import statistics

ROOT = os.path.expanduser("~/hvdq-p8")
ARMS = ["clean_s1000", "r10_s1", "r25_s1", "r50_s1",
        "clean_s1001", "r10_s2", "r25_s2", "r50_s2"]


def load():
    out = {}
    for a in ARMS:
        out[a] = json.load(open(f"{ROOT}/results/arm_{a}.json"))
    return out


def mean(xs):
    return sum(xs) / len(xs)


def welch(a, b):
    """Welch's t on two episode samples. Returns (diff, se, t, df)."""
    na, nb = len(a), len(b)
    va, vb = statistics.variance(a), statistics.variance(b)
    se = math.sqrt(va / na + vb / nb)
    diff = mean(b) - mean(a)
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    return diff, se, diff / se, df


def fisher(a_succ, a_n, b_succ, b_n):
    """Two-sided Fisher exact on two success counts."""
    def logc(n, k):
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

    tot_s = a_succ + b_succ
    tot_n = a_n + b_n
    def p(k):
        return math.exp(logc(a_n, k) + logc(b_n, tot_s - k) - logc(tot_n, tot_s))
    obs = p(a_succ)
    lo = max(0, tot_s - b_n)
    hi = min(a_n, tot_s)
    return sum(p(k) for k in range(lo, hi + 1) if p(k) <= obs * (1 + 1e-9))


def icc(groups):
    """One-way ICC from arm-level and within-arm variance."""
    k = mean([len(g) for g in groups])
    gm = mean([x for g in groups for x in g])
    msb = sum(len(g) * (mean(g) - gm) ** 2 for g in groups) / (len(groups) - 1)
    msw = sum((x - mean(g)) ** 2 for g in groups for x in g) / sum(len(g) - 1 for g in groups)
    val = (msb - msw) / (msb + (k - 1) * msw)
    return max(0.0, val), msb, msw, k


def ols(x, y):
    """Slope, intercept, slope SE and two-sided p for a simple regression."""
    n = len(x)
    mx, my = mean(x), mean(y)
    sxx = sum((xi - mx) ** 2 for xi in x)
    b = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / sxx
    a = my - b * mx
    resid = [yi - (a + b * xi) for xi, yi in zip(x, y)]
    s2 = sum(r * r for r in resid) / (n - 2)
    se = math.sqrt(s2 / sxx)
    t = b / se
    # two-sided p from the t distribution via the regularized incomplete beta
    df = n - 2
    xbeta = df / (df + t * t)
    p = betainc(df / 2, 0.5, xbeta)
    return b, a, se, t, df, p


def betainc(a, b, x):
    """Regularized incomplete beta, enough precision for a p-value."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a
    f, c, d = 1.0, 1.0, 0.0
    for i in range(0, 300):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + num * d
        d = 1e-30 if abs(d) < 1e-30 else d
        d = 1.0 / d
        c = 1.0 + num / c
        c = 1e-30 if abs(c) < 1e-30 else c
        f *= c * d
        if abs(1.0 - c * d) < 1e-10:
            break
    return front * (f - 1.0)


def main():
    D = load()
    print("=" * 78)
    print("ARM TABLE  (shift 5 frames = 0.5 s at 10 fps, 20k steps, 500 eval episodes each)")
    print("=" * 78)
    print(f"{'arm':>12} {'rate':>6} {'tseed':>6} {'avgMaxR':>8} {'SEM':>6} "
          f"{'medMaxR':>8} {'succ':>9} {'pc%':>6} {'>=.8':>8}")
    for a in ARMS:
        d = D[a]
        print(f"{a:>12} {d['requested_rate']:>6} {d['train_seed']:>6} "
              f"{d['avg_max_reward']:>8.3f} {d['max_reward_sem']:>6.3f} "
              f"{d['median_max_reward']:>8.3f} {d['n_success']:>4}/{d['n_episodes']:<4} "
              f"{d['pc_success']:>6.1f} {d['n_above_0.8']:>4}/{d['n_episodes']}")

    print()
    print("=" * 78)
    print("MATCHED PAIRS  (each defect arm minus the clean arm sharing its TRAINING seed)")
    print("=" * 78)
    pairs = {"0.1": [], "0.25": [], "0.5": []}
    print(f"{'defect arm':>12} {'baseline':>12} {'rate':>6} {'dMaxR':>8} {'dSucc':>8}")
    for defect, base in [("r10_s1", "clean_s1000"), ("r25_s1", "clean_s1000"),
                         ("r50_s1", "clean_s1000"), ("r10_s2", "clean_s1001"),
                         ("r25_s2", "clean_s1001"), ("r50_s2", "clean_s1001")]:
        dd, db = D[defect], D[base]
        dr = dd["avg_max_reward"] - db["avg_max_reward"]
        ds = dd["n_success"] - db["n_success"]
        pairs[str(dd["requested_rate"])].append(dr)
        print(f"{defect:>12} {base:>12} {dd['requested_rate']:>6} {dr:>+8.3f} {ds:>+8d}")
    print()
    print(f"{'rate':>6} {'mean dMaxR':>11} {'the two pairs':>22} {'spread':>8}")
    for r, v in pairs.items():
        print(f"{r:>6} {mean(v):>+11.3f} {str([round(x, 3) for x in v]):>22} "
              f"{abs(v[0] - v[1]):>8.3f}")

    clean_pair_spread = abs(D["clean_s1000"]["avg_max_reward"] - D["clean_s1001"]["avg_max_reward"])
    print()
    print(f"clean-vs-clean spread (training seed alone): {clean_pair_spread:.3f}")
    print("Any per-rate spread near or above this is the measurement floor, not a defect effect.")

    print()
    print("=" * 78)
    print("EPISODE LEVEL  (overconfident: ignores that one policy produced all 500)")
    print("=" * 78)
    clean_eps = D["clean_s1000"]["max_rewards"] + D["clean_s1001"]["max_rewards"]
    clean_succ = D["clean_s1000"]["n_success"] + D["clean_s1001"]["n_success"]
    results = {}
    print(f"{'rate':>6} {'pooled n':>9} {'avgMaxR':>8} {'diff':>8} {'SE':>7} {'t':>7} "
          f"{'p (Welch)':>11} {'p (Fisher, success)':>20}")
    for r, arms in [("0.1", ["r10_s1", "r10_s2"]), ("0.25", ["r25_s1", "r25_s2"]),
                    ("0.5", ["r50_s1", "r50_s2"])]:
        eps = D[arms[0]]["max_rewards"] + D[arms[1]]["max_rewards"]
        succ = D[arms[0]]["n_success"] + D[arms[1]]["n_success"]
        diff, se, t, df = welch(clean_eps, eps)
        pw = betainc(df / 2, 0.5, df / (df + t * t))
        pf = fisher(clean_succ, len(clean_eps), succ, len(eps))
        results[r] = {"avg_max_reward": mean(eps), "diff": diff, "se": se, "t": t,
                      "p_welch": pw, "p_fisher_success": pf,
                      "n_success": succ, "n_episodes": len(eps)}
        print(f"{r:>6} {len(eps):>9} {mean(eps):>8.3f} {diff:>+8.3f} {se:>7.3f} {t:>7.2f} "
              f"{pw:>11.2e} {pf:>20.2e}")
    print(f"{'clean':>6} {len(clean_eps):>9} {mean(clean_eps):>8.3f} "
          f"{'-':>8} {'-':>7} {'-':>7} {'-':>11} {'-':>20}")

    print()
    print("=" * 78)
    print("CLUSTERING  (how much that episode-level p-value is worth)")
    print("=" * 78)
    groups = [D[a]["max_rewards"] for a in ARMS]
    val, msb, msw, k = icc(groups)
    deff = 1 + (k - 1) * val
    print(f"ICC across the 8 arms      {val:.4f}")
    print(f"mean cluster size          {k:.0f}")
    print(f"design effect              {deff:.1f}")
    print(f"effective n per arm        {k / deff:.1f}  (of {k:.0f} episodes)")
    print(f"so each episode-level SE above is understated by about {math.sqrt(deff):.1f}x")

    print()
    print("=" * 78)
    print("ARM LEVEL  (the honest unit: 8 trained policies, dose-response on rate)")
    print("=" * 78)
    x = [D[a]["requested_rate"] for a in ARMS]
    y = [D[a]["avg_max_reward"] for a in ARMS]
    b, a0, se, t, df, p = ols(x, y)
    print(f"slope                      {b:+.4f} max_reward per unit defect rate")
    print(f"slope 95% CI               [{b - 2.447 * se:+.4f}, {b + 2.447 * se:+.4f}]  (t.975,6)")
    print(f"slope SE / t / df / p      {se:.4f} / {t:.2f} / {df} / {p:.4f}")
    print(f"intercept (clean)          {a0:.3f}")
    print()
    print("Read as an exchange rate: corrupting a fraction f of episodes with a 0.5 s")
    print(f"action/observation desync costs about {abs(b):.3f} x f of mean coverage,")
    print(f"i.e. {abs(b) * 0.5:.3f} at f=0.5, against a clean baseline of {a0:.3f}.")

    exact = []
    labels = [D[a]["requested_rate"] for a in ARMS]
    clean_idx = [i for i, r in enumerate(labels) if r == 0]
    r50_idx = [i for i, r in enumerate(labels) if r == 0.5]
    obs = mean([y[i] for i in clean_idx]) - mean([y[i] for i in r50_idx])
    pool = [y[i] for i in clean_idx + r50_idx]
    for combo in itertools.combinations(range(4), 2):
        g1 = [pool[i] for i in combo]
        g2 = [pool[i] for i in range(4) if i not in combo]
        exact.append(abs(mean(g1) - mean(g2)))
    p_perm = sum(1 for e in exact if e >= abs(obs) - 1e-12) / len(exact)
    print()
    print(f"clean vs rate-0.5, arm level: diff {obs:+.3f}, exact permutation p = {p_perm:.3f}")
    print(f"  ({len(exact)} possible splits of 4 arms; the smallest p two arms per cell can")
    print("   ever produce is 1/3, so this is the design's floor, not weak evidence against.)")

    json.dump({"arms": {a: {k2: v for k2, v in D[a].items() if k2 != "max_rewards"}
                        for a in ARMS},
               "matched_pairs": {r: v for r, v in pairs.items()},
               "clean_vs_clean_spread": clean_pair_spread,
               "episode_level": results,
               "icc": val, "design_effect": deff,
               "arm_level_slope": {"slope": b, "se": se, "t": t, "df": df, "p": p,
                                   "intercept": a0,
                                   "ci95": [b - 2.447 * se, b + 2.447 * se]},
               "arm_level_permutation_p_clean_vs_r50": p_perm},
              open(f"{ROOT}/results/phase8_analysis.json", "w"), indent=1)
    print()
    print(f"written: {ROOT}/results/phase8_analysis.json")


if __name__ == "__main__":
    main()
