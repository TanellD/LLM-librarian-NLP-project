"""Evidence selection at the earlier encounter."""


def majority(row):
    for doc, labels in zip(row["generated"], row["votes"]):
        if labels.count("direct") >= 2:
            return doc
    return None


def review(row, source="generated", cap=3, false_accept=0, false_reject=0):
    """Return (passage, probability) events and expected number of checks.

    The residual probability is abstention. An early acceptance stops review.
    """
    if not (0 <= false_accept <= 1 and 0 <= false_reject <= 1):
        raise ValueError("Error rates must be probabilities")
    if cap < 1 or cap > len(row[source]):
        raise ValueError("Review depth outside available candidates")
    reach, checks, events = 1.0, 0.0, []
    for doc in row[source][:cap]:
        checks += reach
        accept = 1 - false_reject if doc in row["positive"] else false_accept
        if accept * reach:
            events.append((doc, reach * accept))
        reach *= 1 - accept
    return events, checks
