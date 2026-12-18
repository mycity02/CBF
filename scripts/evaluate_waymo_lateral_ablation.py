"""Use the frozen 500-scene Waymo protocol without changing any existing arm."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import evaluate_waymo_native_holdout_batch as evaluation
from bmt.runtime_assurance import lateral_ablation
from bmt.runtime_assurance.types import CBFConfig
from summarize_waymo_fsm_ablation import DEFAULT_ARCHIVE, DEFAULT_OUTPUT


PLUGINS = (lateral_ablation.LongitudinalRearPlugin, lateral_ablation.NoRearEscapeReferencePlugin)
ARMS = {plugin.name: plugin for plugin in PLUGINS}
OUTPUT = evaluation.ROOT / "analysis_outputs/waymo_native_holdout500_lateral_ablation_v1"


def read(path):
    return json.loads(path.read_bytes())


def run(number, arm, folder):
    import eval_td3_policy_rta

    campaign = read(DEFAULT_ARCHIVE)
    ablation = read(DEFAULT_OUTPUT / "paired_summary.json")
    if campaign["n"] != 500 or evaluation.digest(DEFAULT_ARCHIVE) != ablation["archive_sha256"]:
        raise ValueError("The frozen 500-scene campaign differs from the FSM ablation")
    group = campaign["batches"][number - 1]
    originals = ablation["batches"][number - 1]
    if group["batch"] != number or originals["batch"] != number:
        raise ValueError("Inconsistent batch sequence")
    data = Path(group["manifest"]).parent
    baseline_path = DEFAULT_OUTPUT / f"batch{number:02d}" / f"{evaluation.NO_FSM}.json"
    if evaluation.digest(baseline_path) != originals["no_fsm_sha256"]:
        raise ValueError("Reference no-FSM arm changed")
    baseline = read(baseline_path)
    original_save = evaluation.save_new
    source_hashes = {p: evaluation.digest(p) for p in (
        Path(__file__).resolve(), Path(lateral_ablation.__file__).resolve(),
        evaluation.ROOT / "bmt/runtime_assurance/fsm_ablation.py",
    )}
    stats = []

    class Audited(ARMS[arm]):
        def reset(self, env):
            super().reset(env)
            stats.append(dict(curvature_locked=0, had_escape_reference_removed=0))

        def filter_action(self, env, nominal_action):
            action, telemetry = super().filter_action(env, nominal_action)
            if getattr(self.filter, "locked_curvature", None) is not None:
                stats[-1]["curvature_locked"] += 1
            if arm == lateral_ablation.NoRearEscapeReferencePlugin.name and telemetry.get(
                    "rta_mode") in ("escape_left", "escape_right"):
                stats[-1]["had_escape_reference_removed"] += 1
            return action, telemetry

    def build(name, config_path, **kwargs):
        if name != arm:
            raise ValueError("Wrong ablation dispatch")
        return Audited(CBFConfig.from_mapping(read(Path(config_path))))

    def save(path, report):
        for key in ("manifest_sha256", "environment_config", "metadrive", "device", "deterministic"):
            if report[key] != baseline[key]:
                raise ValueError(f"Different evaluation protocol: {key}")
        if report["runtime_assurance"]["config"] != baseline["runtime_assurance"]["config"]:
            raise ValueError("Different RTA configuration")
        expected = {k: v for k, v in baseline["input_hashes"].items()
                    if Path(k).name != "fsm_ablation.py"}
        if report["input_hashes"] != expected:
            raise ValueError("Different model, sources, or scene bytes")
        if len(stats) != 100:
            raise ValueError("Missing control telemetry")
        for ep, ref, counts in zip(report["episodes"], baseline["episodes"], stats, strict=True):
            if ep["scenario_id"] != ref["scenario_id"] or max(counts.values()) > ep["episode_length"]:
                raise ValueError("Episode pairing or control telemetry mismatch")
            if arm == lateral_ablation.LongitudinalRearPlugin.name and (
                    ep["rta_fsm_transitions"] or ep["rta_mode_counts"] != {"nominal": ep["episode_length"]}):
                raise ValueError("The longitudinal arm must not run the FSM")
            ep["ablation_steps"] = counts
        if any(evaluation.digest(p) != h for p, h in source_hashes.items()):
            raise ValueError("Ablation sources changed during evaluation")
        report["ablation"] = dict(batch=number, timing_comparison_valid=False,
                                 no_fsm_sha256=originals["no_fsm_sha256"],
                                 source_sha256={p.name: h for p, h in source_hashes.items()})
        original_save(path, report)

    target = folder / f"batch{number:02d}" / f"{arm}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with patch.object(eval_td3_policy_rta, "build_rta_plugin", build), patch.object(evaluation, "save_new", save):
        evaluation.run(data, arm, target, group["manifest_sha256"],
                       qp_sha256=campaign["serial_qp_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, type=int, choices=range(1, 6))
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.batch, args.arm, args.folder)
