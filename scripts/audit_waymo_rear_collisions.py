"""Count confirmed ego rear impacts across an entire frozen native evaluation."""

import argparse
import json
import math
from pathlib import Path
import sys

from evaluate_waymo_holdout import CheckedScenarios, ROOT
from summarize_native_dynamic_subset import digest, summarize

sys.path.insert(0, str(ROOT))
from eval_rear_attack_timing import is_rear_impact_point


def is_confirmed_rear(center_long, heading_delta, point_long, point_lat, length, width):
    aligned = abs(math.atan2(math.sin(heading_delta), math.cos(heading_delta))) <= math.pi / 4
    return center_long < 0 and aligned and is_rear_impact_point(point_long, point_lat, length, width)


class ContactAudit(CheckedScenarios):
    def __init__(self, env, ids):
        super().__init__(env, ids)
        self.tracking = False
        self.native_physics = None
        self.callback = None
        self.audits = []

    def reset(self, *, seed):
        observation, info = super().reset(seed=seed)
        self.ego = self.env.agent
        self.ego_node = self.ego.chassis.node()
        self.audit = dict(scenario_index=seed, scenario_id=self.ids[seed], physical_contacts=[],
                          native_vehicle_collision_steps=[], native_vehicle_steps_without_contact=[])
        if self.native_physics is None:
            from panda3d.core import PythonCallbackObject
            from metadrive.engine.core.collision_callback import collision_callback

            self.native_collision_callback = collision_callback
            self.native_physics = self.env.engine.step_physics_world
            self.world = self.env.engine.physics_world.dynamic_world
            self.callback = PythonCallbackObject(self._contact_callback)
            self.world.setContactAddedCallback(self.callback)
            self.env.engine.step_physics_world = self._physics
        return observation, info

    def _contact_callback(self, data):
        self.native_collision_callback(data)
        if self.tracking:
            self._observe(data.getNode0(), data.getNode1(), data.getManifold(), 'native_callback')

    def _physics(self):
        if self.tracking:
            self.substep += 1
        self.native_physics()
        if self.tracking and self.ego.crash_vehicle:
            self._contact_test('physics_substep')

    def _contact_test(self, source):
        for contact in self.world.contactTest(self.ego_node, True).getContacts():
            self._observe(contact.getNode0(), contact.getNode1(), contact.getManifoldPoint(), source)

    def _observe(self, node0, node1, point, source):
        from metadrive.constants import MetaDriveType
        from metadrive.utils.utils import get_object_from_node

        if node0 == self.ego_node:
            other_node, world_point = node1, point.getPositionWorldOnA
        elif node1 == self.ego_node:
            other_node, world_point = node0, point.getPositionWorldOnB
        else:
            return
        if other_node.getName() != MetaDriveType.VEHICLE or point.getDistance() > 0:
            return
        other = get_object_from_node(other_node)
        if other is None:
            return
        manager = self.env.engine.traffic_manager
        other_id = str(manager.obj_id_to_scenario_id.get(other.name, other.name))
        yaw = self.ego.heading_theta
        x, y = self.ego.position[:2]
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        world = world_point()
        dx, dy = world[0] - x, world[1] - y
        point_long, point_lat = dx * cos_yaw + dy * sin_yaw, -dx * sin_yaw + dy * cos_yaw
        center_long = (other.position[0] - x) * cos_yaw + (other.position[1] - y) * sin_yaw
        heading_delta = other.heading_theta - yaw
        rear = is_confirmed_rear(center_long, heading_delta, point_long, point_lat,
                                 self.ego.LENGTH, self.ego.WIDTH)
        key = (other_id, rear)
        if key not in self.step_contacts:
            self.step_contacts[key] = dict(step=self.control_step, physics_substep=self.substep,
                vehicle_id=other_id, strict_rear=rear, detection_source=source,
                other_center_longitudinal_m=float(center_long),
                heading_difference_deg=math.degrees(math.atan2(math.sin(heading_delta), math.cos(heading_delta))),
                ego_contact_longitudinal_m=float(point_long), ego_contact_lateral_m=float(point_lat),
                ego_length_m=float(self.ego.LENGTH), ego_width_m=float(self.ego.WIDTH),
                contact_separation_m=float(point.getDistance()))

    def step(self, action):
        self.control_step = int(self.env.episode_step) + 1
        self.substep = 0
        self.step_contacts = {}
        self.tracking = True
        try:
            result = self.env.step(action)
            if result[4].get('crash_vehicle', False):
                self.audit['native_vehicle_collision_steps'].append(self.control_step)
                self._contact_test('decision_end')
                if not self.step_contacts:
                    self.audit['native_vehicle_steps_without_contact'].append(self.control_step)
            self.audit['physical_contacts'].extend(self.step_contacts.values())
        finally:
            self.tracking = False
        if result[2] or result[3]:
            self.audits.append(self.audit)
        return result

    def close(self):
        if self.native_physics is not None:
            from panda3d.core import PythonCallbackObject

            self.env.engine.step_physics_world = self.native_physics
            self.world.setContactAddedCallback(PythonCallbackObject(self.native_collision_callback))
        self.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reference_path = args.reference.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    reference_hash = digest(reference_path)
    original = json.loads(reference_path.read_text(encoding='utf-8'))
    prior = original['episodes']
    ids = [e['scenario_id'] for e in prior]
    data = Path(original['data_dir']).resolve(strict=True)
    manifest_path = Path(original['selection_manifest']).resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (manifest_path.parent != data or len(ids) != 100 or len(set(ids)) != 100
            or ids != [e['scenario_id'] for e in manifest['scenarios']]
            or [e['scenario_index'] for e in prior] != list(range(100))):
        raise ValueError('The fixed 100-case order does not match the reference report')
    checkpoint = Path(original['checkpoint']).resolve(strict=True)
    enable_rta = original['rta_enabled']
    plugin_name = original['runtime_assurance']['name'] if enable_rta else 'none'
    config_path = Path(original['rta_config_file']) if enable_rta else None
    original_config = original['environment_config']

    def verify_inputs():
        if (digest(reference_path) != reference_hash or digest(checkpoint) != original['checkpoint_sha256']
                or any(digest(data / name) != sha for name, sha in original['input_file_sha256'].items())
                or (enable_rta and digest(config_path) != original['rta_config_sha256'])
                or any(digest(ROOT / name) != sha for name, sha in original.get('source_file_sha256', {}).items())):
            raise ValueError('A frozen evaluation input has changed')

    verify_inputs()
    import torch
    from eval_td3_policy import build_eval_env, load_td3_model
    from eval_td3_policy_rta import build_rta_plugin, evaluate

    torch.set_num_threads(1)
    model = load_td3_model(checkpoint, 'cpu')
    plugin = build_rta_plugin(plugin_name, str(config_path) if config_path else None)
    env, count = build_eval_env(data, horizon=original_config['horizon'], start_index=0,
                                crash_vehicle_done=original_config['crash_vehicle_done'])
    checked = ContactAudit(env, ids)
    try:
        config = json.loads(json.dumps(env.config.get_dict(), default=repr))
        if count != len(ids) or config != original_config:
            raise ValueError('Evaluation settings differ from the frozen reference')
        print(f'Auditing {count} scenarios with plugin={plugin_name}', flush=True)
        summary, episodes = evaluate(model, checked, count, 0, count, True, plugin)
    finally:
        checked.close()
    if checked.resets != ids or len(episodes) != 100 or len(checked.audits) != 100:
        raise RuntimeError('Incomplete or out-of-order contact audit')
    verify_inputs()

    cases_with_rear, cases_with_contacts, not_localized = [], [], []
    for episode, audit in zip(episodes, checked.audits):
        episode['scenario_id'] = audit['scenario_id']
        index = episode['scenario_index']
        if audit['scenario_index'] != index:
            raise RuntimeError('Scene and contact records do not match')
        qualified = [c for c in audit['physical_contacts'] if c['strict_rear']]
        audit['confirmed_rear_collision'] = bool(qualified)
        audit['first_rear_contact'] = qualified[0] if qualified else None
        if qualified:
            cases_with_rear.append(index)
        if audit['physical_contacts']:
            cases_with_contacts.append(index)
        if audit['native_vehicle_steps_without_contact']:
            not_localized.append(index)
        episode['contact_audit'] = audit
    counters = dict(count=len(episodes), confirmed_rear_scenarios=cases_with_rear,
                    confirmed_rear_collision_count=len(cases_with_rear),
                    confirmed_rear_collision_rate=len(cases_with_rear) / len(episodes),
                    any_physical_vehicle_contact_scenarios=cases_with_contacts,
                    cases_with_unlocalized_native_vehicle_flags=not_localized,
                    legacy_first_collision_rear=sum(e['collision_source'] == 'rear' for e in episodes))
    report = dict(reference_report=str(reference_path), reference_report_sha256=reference_hash,
                  scenario_manifest=str(manifest_path), scenario_manifest_sha256=digest(manifest_path),
                  checkpoint_sha256=original['checkpoint_sha256'], environment_config=config,
                  rta_enabled=enable_rta, rta_plugin=plugin_name,
                  rear_criterion='ego contact point at x <= -0.35 length and |y| <= width/2+0.2; '
                                 'other vehicle center behind ego and heading difference <= 45 deg',
                  detection='Native Bullet contact callback plus physical substep and end-of-step contact tests; '
                            'a scenario is counted once if it ever has a confirmed rear contact',
                  counters=counters, summary=summary, original_reference=summarize(prior),
                  audited_run=summarize(episodes), episodes=episodes)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write('\n')
    print(json.dumps(counters), flush=True)
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
