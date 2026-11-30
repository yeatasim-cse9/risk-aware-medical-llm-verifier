"""R51 synthetic-only robust marginal comparator and fixed-policy adapter.

No dataset loading, model inference, authorization or clinical certification.
The caller must freeze all candidate policies independently of calibration
labels and establish source independence before any scientific use.
"""
from math import isfinite
from pirc_v2_method import joint, probability, require, choose_action, certify_family
from pirc_v3_baselines import enforce_valid_action


def robust_marginal_action(p0, pr, *, changed, release_penalty,
                           preservation_penalty, coverage_bonus, risk_cap=.10):
    """Pointwise maximin over compatible joints, not over estimated marginals."""
    require(probability(p0) and probability(pr) and type(changed) is bool,
            "ROBUST_MARGINAL_INPUT")
    require(changed or p0 == pr, "UNCHANGED_MARGINALS")
    require(all(type(v) in (int,float) and isfinite(v) and v >= 0 for v in
                (release_penalty,preservation_penalty,coverage_bonus))
            and probability(risk_cap) and 0 < risk_cap < 1, "POLICY_PARAMETERS")
    h = min(p0,1-pr) if changed else 0.
    a = p0-release_penalty*(1-p0-risk_cap)+coverage_bonus
    r = pr-release_penalty*(1-pr-risk_cap)-preservation_penalty*h+coverage_bonus
    require(isfinite(a) and isfinite(r), "NONFINITE_SCORE")
    scores = {"abstain":0., "accept":a, "revise":r}
    return max(scores,key=scores.get), scores, h


def matched_actions(p, *, changed, original_valid, revised_valid,
                    release_penalty, preservation_penalty, coverage_bonus,
                    risk_cap=.10):
    """Compare joint and robust selectors using the same predicted marginals.
    Existing invalid-action guard is applied after selection to both arms.
    No correctness label enters this function.
    """
    p = joint(p)
    require(type(changed) is bool and type(original_valid) is bool
            and type(revised_valid) is bool, "CANDIDATE_FLAGS")
    require(changed or (p["01"] == p["10"] == 0 and
                        original_valid == revised_valid), "UNCHANGED_TRANSITION")
    p0, pr = p["10"]+p["11"], p["01"]+p["11"]
    args = dict(release_penalty=release_penalty,
                preservation_penalty=preservation_penalty,
                coverage_bonus=coverage_bonus,risk_cap=risk_cap)
    robust, _, _ = robust_marginal_action(p0,pr,changed=changed,**args)
    full, scores = choose_action(p,**args)
    require(all(isfinite(v) for v in scores.values()),"NONFINITE_SCORE")
    return {k:enforce_valid_action(a,original_valid=original_valid,
                                  revised_valid=revised_valid)
            for k,a in (("joint_policy",full),("robust_marginal_policy",robust))}


def synthetic_calibration(source_ids, original, revised, changed, actions, **targets):
    """Synthetic bridge to existing IUT/Holm. Inputs are aligned fixed actions.
    Source IDs only check exact duplicate IDs, not true independence. Real data
    use and independent policy freeze are NOT authorized or established here.
    """
    require(type(source_ids) is list and bool(source_ids) and
            all(type(x) is str and x.startswith("synthetic-") for x in source_ids)
            and len(set(source_ids)) == len(source_ids), "SYNTHETIC_UNIQUE_IDS")
    n = len(source_ids)
    require(all(type(a) is list and len(a) == n for a in
                (original,revised,changed)) and
            all(type(v) is bool for a in (original,revised,changed) for v in a),
            "ALIGNED_LABELS")
    require(all(c or a == b for a,b,c in zip(original,revised,changed)),
            "UNCHANGED_LABELS")
    require(type(actions) is dict and bool(actions),"POLICY_SET")
    policies = {}
    for name, seq in actions.items():
        require(type(seq) is list and len(seq) == n and
                all(a in ("accept","revise","abstain") for a in seq), "ACTIONS")
        policies[name] = {"actions":seq.copy(),"final":[
            a if t == "accept" else b if t == "revise" else None
            for a,b,t in zip(original,revised,seq)]}
    result = certify_family(original,policies,**targets)
    for s in result["policies"].values():
        d = s["original_correct"]
        preserved = d-s["introduced_errors"]-s["original_correct_abstentions"]
        s["original_correct_preserved"] = preserved
        s["preservation_rate"] = preserved/d if d else None
        s["correct_abstention_rate"] = s["original_correct_abstentions"]/d if d else None
        s["introduced_error_rate"] = s["introduced_errors"]/d if d else None
        s["selective_risk"] = s["released_errors"]/s["released"] if s["released"] else None
    result.update(synthetic_only=True,execution_authorized=False,
                  source_independence_verified=False)
    return result
