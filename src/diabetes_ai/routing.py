"""One routing and decision rule for validation, evaluation, and inference."""

import numpy as np


def needs_follow_up(p5, policy):
    return (policy["L"] <= p5) & (p5 <= policy["U"])


def apply_route(p5, p10, policy):
    follow = needs_follow_up(p5, policy)
    score = np.where(follow, p10, p5)
    decision = score >= np.where(follow, policy["t10"], policy["t5"])
    return score, decision, follow
