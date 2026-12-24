"""Inference-time interventions for Table 4 and Appendix C.3."""

from hashlib import sha256

RULES = (
    "learned",
    "dense",
    "repeat-3",
    "repeat-2",
    "fixed-step",
    "alternating",
    "random",
)


def choose(rule, history, qid, seed=17, shell_fraction=0.10485933503836317):
    """Return a tool only after the policy has decided to retrieve."""
    step = len(history)
    if rule == "dense":
        shell = False
    elif rule == "fixed-step":
        shell = step == 2
    elif rule == "alternating":
        shell = step % 2 == 1
    elif rule in ("repeat-2", "repeat-3"):
        seen = set().union(*history[:-1])
        shell = bool(
            history
            and len(history[-1]) == 3
            and len(history[-1] & seen) >= int(rule[-1])
        )
    elif rule == "random":
        key = f"r{seed}|{qid}|{step}".encode()
        shell = int(sha256(key).hexdigest()[:16], 16) / 2**64 < shell_fraction
    else:
        raise ValueError(rule)
    return "shell" if shell else "dense_search"
