"""Audit paired scene outcomes and pre-contact longitudinal tracking, not runtime."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from evaluate_waymo_native_holdout_batch import ROOT, contact_events, digest, save_new


ARMS = ("td3", "qp_front", "qp_rear", "fsm_front", "full")
COMPARISONS = (("td3", "full"), ("fsm_front", "full"), ("qp_front", "qp_rear"),
               ("qp_rear", "full"))


def read(path):
    return json.loads(path.read_bytes())


def outcomes(ep):
    events = contact_events(ep["contact_audit"])
    if events != ep["events"]:
        raise ValueError("Contact audit mismatch")
    return dict(rear=events["rear"], front_side=events["front_or_side"],
                collision=ep["collision"], out=ep["out_of_road"], arrive=ep["arrive_dest"],
                clean=ep["arrive_dest"] and not (ep["out_of_road"] or ep["collision"]))


def paired(left, right):
    result = {}
    for event in left[0]:
        changes = [i for i, (a, b) in enumerate(zip(left, right)) if a[event] != b[event]]
        only_left = [i for i in changes if left[i][event]]
        only_right = [i for i in changes if right[i][event]]
        n, k = len(changes), min(len(only_left), len(only_right))
        p = min(1., 2 * sum(math.comb(n, j) for j in range(k+1)) / 2**n)
        result[event] = dict(only_left=only_left, only_right=only_right,
                             both=sum(a[event] and b[event] for a, b in zip(left, right)),
                             exact_mcnemar_two_sided_unadjusted=p)
    return result


def tracking(episodes):
    observations = []
    for ep in episodes:
        for step in ep["trace"]:
            if step["collision"] or step["vehicle_contact"]:
                break
            observations.append((ep["scenario_index"], step["step"], step["requested_accel"],
                                 step["achieved_accel"], step["steering_sent"]))
    values = np.array(observations)
    requested, actual = values[:, 2], values[:, 3]
    if not np.isfinite(values).all() or requested.min() < -6.00001 or requested.max() > 3.00001:
        raise ValueError("Invalid measurements or commands")
    errors = abs(actual - requested)
    return dict(n=len(actual), mae=float(errors.mean()), p95=float(np.quantile(errors, .95)),
                worst_abs_error=float(errors.max()), minimum=float(actual.min()), maximum=float(actual.max()),
                below_minus6=int(sum(actual < -6)), above_plus3=int(sum(actual > 3)),
                below_minus6_1=int(sum(actual < -6.1)), above_plus3_1=int(sum(actual > 3.1)),
                worst_error_index_step_command_achieved_steer=observations[int(errors.argmax())])


def compare_archive(number, method, episodes):
    base = ROOT / "analysis_outputs"
    files = {
        "td3": f"waymo_native_holdout100_batch{number:02}/none.json",
        "qp_rear": f"waymo_native_holdout500_no_fsm/batch{number:02}/hocbf_qp_no_fsm.json",
        "fsm_front": f"waymo_native_holdout100_batch{number:02}/fsm_hocbf_qp_no_rear.json",
        "full": f"waymo_native_holdout100_batch{number:02}/fsm_hocbf_qp.json",
    }
    if method not in files:
        return None
    path = base / files[method]
    original = read(path)["episodes"]
    if [e["scenario_id"] for e in original] != [e["scenario_id"] for e in episodes]:
        raise ValueError(f"Scene ID mismatch: {path}")
    changed = [i for i, (x,y) in enumerate(zip(original, episodes)) if outcomes(x) != outcomes(y)]
    return dict(archive=files[method], sha256=digest(path), changed_outcomes=changed)


def summarize(folder):
    result = {"reports": {}, "archive_checks": {}, "within_profile": {}, "across_profiles": {}}
    baseline = None
    cases = {}
    for profile in ("native", "mapped", "restricted"):
        cases[profile] = {}
        for arm in ARMS:
            path = folder / f"{profile}_{arm}.json"
            data = read(path)
            study, eps = data["actuation_study"], data["episodes"]
            signature = {key: data[key] for key in (
                "manifest_sha256", "environment_config", "input_hashes", "device", "metadrive")}
            signature.update(study_hashes=study["hashes"], ids=[e["scenario_id"] for e in eps])
            if baseline is None:
                baseline = signature
                result.update(batch=study["batch"], manifest_sha256=data["manifest_sha256"],
                              fit_overlap=study["fit_overlap"], scenario_ids=signature["ids"])
            if (signature != baseline or study["profile"] != profile or data["method"] != arm
                    or study["batch"] != result["batch"] or len(set(signature["ids"])) != 100
                    or [e["scenario_index"] for e in eps] != list(range(100))):
                raise ValueError(f"Inconsistent inputs, ordering, or label: {path}")
            if profile == "native":
                result["archive_checks"][arm] = compare_archive(study["batch"], arm, eps)
            rows = cases[profile][arm] = [outcomes(e) for e in eps]
            counts = {key: sum(row[key] for row in rows) for key in rows[0]}
            metrics = data["metrics"]
            if (counts["rear"], counts["front_side"], counts["collision"], counts["clean"]) != (
                    metrics["rear_scenes"], metrics["front_or_side_scenes"], metrics["collisions"],
                    metrics["clean_arrivals"]):
                raise ValueError(f"Inconsistent contact or arrival counts: {path}")
            exclude = set(study["fit_overlap"])
            restricted_subset = [row for i, row in enumerate(rows) if i not in exclude]
            study_result = dict(
                sha256=digest(path), counts=counts, tracking=tracking(eps),
                average_speed_mps=metrics["average_speed_mps"], reward=metrics["reward"],
                completion=metrics["completion"], unlocated=metrics["no_located_vehicle_contact_scenes"],
                non_fit_counts={key: sum(row[key] for row in restricted_subset) for key in counts},
                indexes={key: [i for i, row in enumerate(rows) if row[key]] for key in counts},
                transitions=sum(e.get("rta_fsm_transitions", 0) for e in eps))
            result["reports"][path.stem] = study_result
            print(path.stem, counts, "MAE:", round(study_result["tracking"]["mae"], 4))
        result["within_profile"][profile] = {
            a+"__"+b: paired(cases[profile][a], cases[profile][b]) for a, b in COMPARISONS}
    for profile in ("mapped", "restricted"):
        result["across_profiles"]["native__"+profile] = {
            arm: paired(cases["native"][arm], cases[profile][arm]) for arm in ARMS}
    save_new(folder / "paired_summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)
