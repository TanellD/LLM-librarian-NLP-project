"""Decide before calling an agent and evaluate the requests it would skip."""
from dataclasses import dataclass

import numpy as np

from .evaluation import ndcg, paired
from .memory import promote


@dataclass(frozen=True)
class Route:
    local: bool
    ranking: tuple


def route(ranking, matched, passage, depth, *, match_only=False, reorder=True):
    """The caller passes no agent ranking or relevance judgments to this function."""
    if depth < 1 or depth > len(ranking):
        raise ValueError("Invalid confirmation depth")
    if not matched or (not match_only and (passage is None or passage not in ranking[:depth])):
        return Route(False, ())
    order = promote(ranking, passage) if reorder and not match_only else ranking
    return Route(True, tuple(order))


def agreement(ranking, earlier, depth):
    """Use an overlap between two retrieval lists as a reason to stay local."""
    if not 1 <= depth <= len(ranking):
        raise ValueError("Invalid confirmation depth")
    if set(ranking[:depth]).intersection(earlier):
        return Route(True, tuple(ranking))
    return Route(False, ())


def measure(block, choices, known, selected, depth, *, match_only=False, reorder=True,
            recurrence=.5, overlap=False):
    """Aggregate weighted outcomes by probe. A history never changes the agent input."""
    if not 0 <= recurrence <= 1:
        raise ValueError("Invalid recurrence weight")
    n = len(selected)
    counts = known.sum(axis=1, keepdims=True)
    if (counts == 0).any() or (counts == n).any():
        raise ValueError("Missing traffic stratum")
    weight = np.where(known, recurrence / counts, (1 - recurrence) / (n - counts))
    weight = weight / len(known)
    records = []
    for i, row in enumerate(block["queries"]):
        base = row["ranking"] if "ranking" in row else row["nvidia"]
        raw = ndcg(base, row["positive"])
        skip = local = unfamiliar = 0.
        for j in np.unique(choices[:, i]):
            if j < 0:
                continue
            if overlap:
                decision = agreement(base, selected[j], depth)
            else:
                decision = route(base, True, selected[j], depth,
                                 match_only=match_only, reorder=reorder)
            if not decision.local:
                continue
            hit = choices[:, i] == j
            mass = weight[hit, i].sum()
            skip += mass
            unfamiliar += weight[hit & ~known[:, i], i].sum()
            local += mass * ndcg(decision.ranking, row["positive"])
        records.append(dict(key=row["key"], weight=float(weight[:, i].sum()),
                            skip=float(skip), unfamiliar=float(unfamiliar),
                            local=float(local), unchanged=float(skip*raw)))
    return records


def summarize(groups):
    def total(name):
        return float(np.mean([sum(x[name] for x in rows) for rows in groups]))

    s = total("skip")
    gain = [[len(rows)*(x["local"]-x["unchanged"]) for x in rows] for rows in groups]
    worst = [np.array([len(rows)*(x["local"]-100*x["skip"]) for x in rows]) for rows in groups]
    bypass = [np.array([100*len(rows)*x["skip"] for x in rows]) for rows in groups]
    return dict(skip_pct=100*s, distinct=sum(x["skip"] > 0 for g in groups for x in g),
                unfamiliar_share_of_skips_pct=100*total("unfamiliar")/s if s else None,
                local_on_skips=total("local")/s if s else None,
                raw_on_skips=total("unchanged")/s if s else None,
                one_point_limit=min(100., (total("local")+1)/s) if s else None,
                worst_case_delta=total("local")-100*s,
                worst_case_ci=paired(worst), skip_ci_pct=paired(bypass),
                unchanged_worst_case_delta=total("unchanged")-100*s,
                promotion_delta=total("local")-total("unchanged"),
                promotion_ci=paired([np.array(x) for x in gain]))


def compare_agent(groups, traces, *, allow_partial=False, keep_order=False):
    """Fallback cancels. For partial traces bound the omitted agent utility."""
    wanted = {x["key"] for g in groups for x in g if x["skip"] > 0}
    missing = wanted.difference(traces)
    if missing and not allow_partial:
        raise ValueError(f"Missing {len(missing)} agent traces on eligible queries")
    if not wanted:
        raise ValueError("No eligible queries")
    if not wanted.intersection(traces):
        raise ValueError("No measured agent traces on eligible queries")
    local = "unchanged" if keep_order else "local"
    for key in wanted.intersection(traces):
        row = traces[key]
        if not 0 <= row["ndcg10"] <= 100:
            raise ValueError("Agent score must be in points")
        if not isinstance(row["calls"], int) or row["calls"] <= 0:
            raise ValueError("Expected positive model call counts")
        if not np.isfinite(row["usd"]) or row["usd"] < 0:
            raise ValueError("Invalid agent cost")
    stats = {"measured": len(wanted)-len(missing), "required": len(wanted)}
    if missing:
        known_gain = unknown_mass = 0.
        for g in groups:
            for x in g:
                if not x["skip"]:
                    continue
                known_gain += x[local]
                if x["key"] in missing:
                    unknown_mass += x["skip"]
                else:
                    known_gain -= x["skip"]*traces[x["key"]]["ndcg10"]
        stats["delta_bounds"] = [(known_gain-100*unknown_mass)/len(groups),
                                 known_gain/len(groups)]
        stats["missing"] = sorted(missing)
        return stats
    for column in ("ndcg10", "calls", "usd"):
        parts = []
        for rows in groups:
            values = []
            for x in rows:
                value = traces[x["key"]][column] if x["skip"] else 0.
                values.append(x[local] - x["skip"]*value if column == "ndcg10"
                              else x["skip"]*value)
            parts.append(len(rows)*np.asarray(values))
        name = {"ndcg10": "delta", "calls": "calls_avoided_per_probe",
                "usd": "gross_agent_usd_avoided_per_probe"}[column]
        stats[name] = float(np.mean([v.mean() for v in parts]))
        stats[name+"_ci"] = paired(parts)
    return stats
