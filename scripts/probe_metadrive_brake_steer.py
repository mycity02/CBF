"""Diagnose low-speed longitudinal/steering coupling with same-state contrasts."""

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_waymo_rear_collisions import ContactAudit
from calibrate_metadrive_longitudinal import (
    forward, invalid_state, planar_velocity, read, reset_to_speed,
)
from evaluate_metadrive_calibrated_pair import ActuatorFrame, CALIBRATION, CAMPAIGN
from evaluate_waymo_native_holdout_batch import digest, save_new

REPLAYS = {2: (29, "calibrated_td3", 1), 5: (13, "calibrated_rta", 10)}
PAIR_DIR = ROOT / "analysis_outputs/calibrated_pair_probe_v1"
GRID_BATCHES = (1, 2, 3, 4)
GRID_SPEEDS = (1.5, 3.0, 5.0)
GRID_STEER = (0.0, -0.35, 0.35, -0.8, 0.8)
GRID_BRAKING = (0.0, -3.0, -6.0)


class TargetAudit(ContactAudit):
    def reset(self, *, seed):
        self.resets = list(self.ids[:seed])
        return super().reset(seed=seed)


def sample(audit, steer, pedal):
    ego = audit.env.agent
    v0 = planar_velocity(ego)
    e = forward(ego)
    normal = np.array([-e[1], e[0]])
    position = np.asarray(ego.position,dtype=float)[:2].tolist()
    start_yaw = float(ego.heading_theta)
    dt = float(audit.env.config["physics_world_step_size"]) * audit.env.config["decision_repeat"]
    _, _, terminated, truncated, info = audit.step([steer, pedal])
    v1 = planar_velocity(ego)
    change = (v1-v0) / dt
    yaw = float(ego.heading_theta)-start_yaw
    return dict(steering=float(steer), pedal=float(pedal), position_before=position,
        velocity_before=v0.tolist(), heading_before=start_yaw,
        speed_before=float(np.linalg.norm(v0)), speed_after=float(np.linalg.norm(v1)),
        speed_accel=float((np.linalg.norm(v1)-np.linalg.norm(v0))/dt),
        projected_long_accel=float(change @ e), projected_lateral_accel=float(change @ normal),
        yaw_rate=float(np.arctan2(np.sin(yaw),np.cos(yaw))/dt),
        vehicle_contacts=list(audit.step_contacts.values()),
        invalid=bool(invalid_state(info) or audit.step_contacts or terminated or truncated),
        out_of_road=bool(info.get("out_of_road", False)),
        terminated=bool(terminated), truncated=bool(truncated),
    )


def collect(batch, stage, output):
    from eval_td3_policy import build_eval_env
    from bmt.runtime_assurance.metrics import control_step_seconds

    if output.exists():
        raise FileExistsError(output)
    coeff = CALIBRATION / "coefficients.json"
    multipliers = read(coeff)["multipliers"]
    source = read(CAMPAIGN)["batches"][batch-1]
    manifest = Path(source["manifest"])
    assert digest(manifest) == source["manifest_sha256"]
    selected = read(manifest)["scenarios"]
    ids = [r["scenario_id"] for r in selected]
    native = read(ROOT / source["serial_report"])["environment_config"]
    env,n = build_eval_env(manifest.parent,native["horizon"],crash_vehicle_done=False)
    assert n==len(ids) and json.loads(json.dumps(env.config.get_dict(),default=repr))==native
    audit = TargetAudit(env,ids)
    rows = []
    try:
        if stage == "replay":
            i, arm, step = REPLAYS[batch]
            case_file = PAIR_DIR / f"target_b{batch:02d}.json"
            case = next(r for r in read(case_file)["rows"] if r["index"]==i and r["arm"]==arm)
            trace = case["trace"]
            original = trace[step-1]
            steering,pedal = original["steering_sent"],original["pedal_sent"]
            for name,s,p in (
                ("coast",0.,0.), ("brake_only",0.,pedal),
                ("steer_only",steering,0.), ("combined",steering,pedal),
            ):
                audit.reset(seed=i)
                for prev in trace[:step-1]:
                    _,_,t,k,extra=audit.step([prev["steering_sent"],prev["pedal_sent"]])
                    assert not (t or k or invalid_state(extra) or audit.step_contacts)
                row=sample(audit,s,p)
                if name=="combined":
                    assert abs(row["projected_long_accel"]-original["achieved_accel"])<.01
                rows.append(dict(condition=name,scene_index=i,id=ids[i],source_step=step,
                                 source_arm=arm,source_sha256=digest(case_file),**row))
            assert all(np.allclose([*r["position_before"],*r["velocity_before"],r["heading_before"]],
                                   [*rows[0]["position_before"],*rows[0]["velocity_before"],rows[0]["heading_before"]],
                                   rtol=0.,atol=1e-6) for r in rows)
        else:
            # Select independent scenes by route geometry/ID, not by outcomes.
            eligible=[r for r in selected if r["reference_route_length_m"]>=40.
                      and r["scenario_index"] not in REPLAYS.get(batch,(-1,))[:1]]
            scene=random.Random(816741+batch).choice(eligible)
            i=scene["scenario_index"]
            for v in GRID_SPEEDS:
                start=[]
                for steering in GRID_STEER:
                    for demand in GRID_BRAKING:
                        # Use the audited reset path and reset once per probe.
                        # ContactAudit's wrapper delegates the configured plant.
                        if not reset_to_speed(audit,scene,v):
                            rows.append(dict(scene_index=i,id=ids[i],start_speed=v,
                                steering=steering,requested=demand,invalid=True,reason="warmup"))
                            continue
                        frame=ActuatorFrame.from_ego(env.agent,control_step_seconds(env),multipliers)
                        row=sample(audit,steering,frame.encode(demand))
                        rows.append(dict(scene_index=i,id=ids[i],start_speed=v,requested=demand,**row))
                        state=[*row["position_before"],*row["velocity_before"],row["heading_before"]]
                        if start:
                            assert np.allclose(state,start,rtol=0,atol=1e-5), "unequal probe resets"
                        else:
                            start=state
                print(f"B{batch} i{i} initial speed {v:.1f} m/s complete",flush=True)
    finally:
        audit.close()
    save_new(output,dict(batch=batch,stage=stage,manifest_sha256=digest(manifest),
        calibration_sha256=digest(coeff),script_sha256=digest(__file__),
        validation_role=("development" if batch in (1,3) else "held-out") if stage=="grid" else "exact replay",
        rows=rows))
    print(f"Saved {len(rows)} probes to {output}",flush=True)


def contrasts(manifest_rows, selectors):
    """Four-way difference-in-differences for each complete matched block."""
    def metrics(coast, brake, steer, combined):
        data={}
        for field in ("speed_accel","projected_long_accel"):
            c,b,s,x=(r[field] for r in (coast,brake,steer,combined))
            data[field]=dict(coast=c,brake_only=b,steer_only=s,combined=x,
                 steering_change_without_brake=s-c,steering_change_with_brake=x-b,
                 interaction=x-b-s+c)
        return data
    rows=[]
    for identifiers,keys in selectors:
        matched=[next((r for r in manifest_rows if all(r.get(k)==v for k,v in key.items())),None)
                 for key in keys]
        if any(r is None or r["invalid"] for r in matched):
            rows.append(dict(identifiers,valid=False))
        else:
            rows.append(dict(identifiers,valid=True,**metrics(*matched)))
    return rows


def summarize(paths,output):
    report=[]
    for path in paths:
        d=read(path)
        rs=d["rows"]
        if d["stage"]=="replay":
            selectors=[(dict(id=rs[0]["id"],step=rs[0]["source_step"]),
                [{"condition":c} for c in ("coast","brake_only","steer_only","combined")])]
        else:
            selectors=[]
            for v in GRID_SPEEDS:
                for s in GRID_STEER[1:]:
                    for a in GRID_BRAKING[1:]:
                        selectors.append((dict(id=rs[0]["id"],speed=v,steering=s,brake_request=a),
                            [dict(start_speed=v,steering=h,requested=demand)
                                for h,demand in ((0.,0.),(0.,a),(s,0.),(s,a))]))
        report.append(dict(batch=d["batch"],stage=d["stage"],role=d["validation_role"],
            source_sha256=digest(path),excluded=sum(r["invalid"] for r in rs),
            contrasts=contrasts(rs,selectors)))
    save_new(output,dict(kind="simulation-only brake/steer four-way experiment",blocks=report))
    for block in report:
        r=[x for x in block["contrasts"] if x["valid"]]
        a=[x["speed_accel"]["interaction"] for x in r]
        print(json.dumps(dict(batch=block["batch"],stage=block["stage"],n=len(r),
                         excluded=block["excluded"], min_interaction=min(a,default=None),
                         max_interaction=max(a,default=None))),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    p=commands.add_parser("collect")
    p.add_argument("--stage",choices=("replay","grid"),required=True)
    p.add_argument("--batch",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    p=commands.add_parser("summarize")
    p.add_argument("--reports",type=Path,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="collect":
        if args.batch not in (REPLAYS if args.stage=="replay" else GRID_BATCHES):
            parser.error("Batch not in the registered plan")
        collect(args.batch,args.stage,args.output)
    else:
        summarize(args.reports,args.output)
