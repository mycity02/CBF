"""Run one fixed-order arm of the actuator sensitivity study, in its own process."""

import argparse
from pathlib import Path
from unittest.mock import patch

import evaluate_metadrive_restricted_transition as transition
import evaluate_waymo_native_holdout_batch as batch
from bmt.runtime_assurance.fsm import FSMHOCBF
from bmt.runtime_assurance.fsm_ablation import NoFSMHOCBF
from bmt.runtime_assurance.rear_ablation import NoRearFSMHOCBF
from calibrate_metadrive_longitudinal import read


base = transition.base
pair = base.paired
ROOT = pair.ROOT


class NoSupervisorOrRear(NoRearFSMHOCBF, NoFSMHOCBF):
    """Both existing ablations: no maneuver choice and no following-car barriers."""


FILTERS = {
    "td3": None, "qp_front": NoSupervisorOrRear, "qp_rear": NoFSMHOCBF,
    "fsm_front": NoRearFSMHOCBF, "full": FSMHOCBF,
}


def run(number, profile, arm, folder):
    import eval_td3_policy_rta as evaluator

    campaign = read(pair.CAMPAIGN)
    source = campaign["batches"][number - 1]
    manifest = Path(source["manifest"])
    coeff = pair.CALIBRATION / "coefficients.json"
    fitted = read(coeff)
    validation = read(pair.CALIBRATION / "validation_summary.json")
    if (not validation["steady_gate_passed"] or validation["calibration_sha256"] != batch.digest(coeff)
            or tuple(fitted["physical_command_limits"]) != pair.LIMITS):
        raise ValueError("Unverified actuator calibration")
    files = [Path(__file__), Path(transition.__file__), Path(base.__file__), Path(pair.__file__),
             ROOT / "scripts/calibrate_metadrive_longitudinal.py",
             ROOT / "bmt/runtime_assurance/fsm_ablation.py", coeff]
    hashes = {str(p.relative_to(ROOT)): batch.digest(p) for p in files}
    traces = []
    restricted = profile == "restricted"
    audit_type = transition.TransitionAudit if restricted else pair.PairAudit
    arm_tag = ("calibrated_" if profile != "native" else "legacy_") + ("td3" if arm == "td3" else "rta")

    class SeriesAudit(audit_type):
        def __init__(self, env, ids):
            super().__init__(env, ids, arm_tag, fitted["multipliers"])

        def reset(self, *, seed):
            if seed != len(self.resets) or seed != len(traces):
                raise RuntimeError("Non-sequential reset")
            return super().reset(seed=seed)

        def step(self, action):
            result = super().step(action)
            if result[2] or result[3]:
                traces.append(self.trace.copy())
            return result

    def make_plugin(name, config_path, **kwargs):
        if arm == "td3":
            return None
        controller = FILTERS[arm]
        if restricted and controller is FSMHOCBF:
            controller = base.WindowFSM
        elif restricted:
            controller = type("BoundedFilter", (base.WindowFSM, controller), {})
        adapter = {"native": pair.TracedFSM, "mapped": pair.CalibratedFSM,
                   "restricted": base.RestrictedFSM}[profile]

        class StudyPlugin(adapter):
            def _make_filter(self, config):
                return controller(config)

        plugin = StudyPlugin(pair.CBFConfig.from_mapping(read(config_path)))
        plugin.name = name
        if (isinstance(plugin.filter, NoFSMHOCBF) != arm.startswith("qp_")
                or isinstance(plugin.filter, NoRearFSMHOCBF) != arm.endswith("_front")):
            raise ValueError("Unexpected ablation mode")
        return plugin

    def save(path, report):
        if len(traces) != len(report["episodes"]) or any(
                batch.digest(ROOT / p) != h for p, h in hashes.items()):
            raise RuntimeError("Incomplete traces or changed inputs")
        for ep, trace in zip(report["episodes"], traces):
            if ep["episode_length"] != len(trace):
                raise ValueError("Trace length mismatch")
            if arm.startswith("qp_") and (ep["rta_fsm_transitions"] or
                    ep["rta_mode_counts"] != {"nominal": len(trace)}):
                raise RuntimeError("Unexpected FSM activity")
            ep["trace"] = trace
        report["actuation_study"] = dict(batch=number, profile=profile, hashes=hashes,
            fixed_forces=(dict(drive=base.DRIVE, brake=base.FORCE) if restricted else None),
            low_speed_steering_window=restricted, timing_comparison_valid=False,
            fit_overlap=[ep["scenario_index"] for ep in report["episodes"]
                         if ep["scenario_id"] in fitted["per_scene"]])
        pair.save_new(path, report)

    folder.mkdir(parents=True, exist_ok=True)
    with patch.object(batch, "ContactAudit", SeriesAudit), patch.object(batch, "save_new", save), \
            patch.object(evaluator, "build_rta_plugin", make_plugin):
        batch.run(manifest.parent, arm, folder / f"{profile}_{arm}.json", source["manifest_sha256"],
                  qp_sha256=campaign["serial_qp_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--profile", choices=("native", "mapped", "restricted"), required=True)
    parser.add_argument("--arm", choices=FILTERS, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    run(args.batch, args.profile, args.arm, args.folder)
