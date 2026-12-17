"""Verify all four paired arms, then pool matching serial full-RTA timings."""
import math
from pathlib import Path
import sys
from report import (HERE, ROOT, RAW, OLD, METHODS, FULL, EXPECTED5, CHECKS, QPHASH, PERIOD,
                    check, read, stable, save_new, contact_events, digest, summarize, latency_stats)

ARCHIVE = '5eb1be231685a9d90cf203fcc52eb0f7a58fc6f7b0b2882d774bf9df71c406b2'
TIMING = '9e223925ee01af360a410f7c385df413ca15b16359d90935eb409e0ea94b8d37'


def clean(ep):
    return ep['arrive_dest'] and not ep['out_of_road'] and not ep['collision']


def stats(arm, eps):
    m = summarize(eps)
    events = {k: sum(ep['events'][k] for ep in eps) for k in eps[0]['events']}
    events['rear_first_contact'] = events.pop('first_contact_rear')
    steps = sum(e['episode_length'] for e in eps)
    return dict(n=len(eps), **events, collision=m['collisions'], out=m['road_events'],
                arrive=m['arrivals'], clean=m['clean_arrivals'], completion=m['completion'],
                reward=m['reward'], speed=m['average_speed_mps'], total_steps=steps,
                one_step_arrivals=sum(e['arrive_dest'] and e['episode_length']==1 for e in eps),
                infeasible_steps=sum(e['rta_infeasible_steps'] for e in eps)
                    if arm.startswith('fsm_') else None)


def paired(base, full):
    counts = {}
    for event in ('rear','front','side','front_or_side','collision','out_of_road','clean'):
        def flag(e):
            if event == 'clean':
                return clean(e)
            return e.get(event, e['events'].get(event))
        rows = [(flag(b), flag(f)) for b, f in zip(base, full, strict=True)]
        n, m = rows.count((True,False)), rows.count((False,True))
        counts[event] = dict(base_only=n, full_only=m, both=rows.count((True,True)),
                             neither=rows.count((False,False)))
        check(sum(counts[event].values())==len(base), 'Unknown event state')
        if event == 'rear':
            reduced = [e for pair, e in zip(rows, full) if pair == (True, False)]
            counts[event].update(clean_in_base_only=sum(clean(e) for e in reduced),
                road_in_base_only=sum(e['out_of_road'] for e in reduced),
                collision_in_base_only=sum(e['collision'] for e in reduced),
                mcnemar_exact_two_sided_unadjusted=min(1.,2*sum(math.comb(n+m,i)
                    for i in range(min(n,m)+1))/2**(n+m)))
    return counts

def summarize_run(runs):
    return dict(metrics={k: stats(k,v) for k,v in runs.items()},
                pairs_vs_full={k:paired(v,runs[FULL]) for k,v in runs.items() if k!=FULL})


def timing_stats(samples):
    return dict(**latency_stats(samples, PERIOD), rta_deadline_misses=sum(t>PERIOD for t in samples))


def main(preview):
    archive = read(RAW / 'waymo_native_holdout400_summary.json', ARCHIVE)
    checks = read(CHECKS / 'source_hashes.json')['after']['source_sha256']
    prev = read(OLD / 'summary.json', TIMING)
    check(prev['qp_sha256']==QPHASH and prev['archive_sha256']==ARCHIVE, 'Prior run hash')
    if not preview:
        last = read(HERE / 'serial05/summary.json')
        for field in ('python','operating_system','cpu_identifier','torch_threads','qp_sha256'):
            check(prev[field] == last[field], field)
    all_runs = {m:[] for m in METHODS}
    scenes, batches, samples, misses = [], [], [], []
    common, config = None, None
    for i in range(1,6):
        p = RAW / f'waymo_native_holdout100_batch{i:02d}/paired_summary.json'
        if i < 5:
            ref = archive['batch_reports'][i-1]
            ps = read(p, ref['paired_sha256'])
            mh = ref['manifest_sha256']
        else:
            ps = read(p, None if preview else last['paired_sha256'])
            mh = EXPECTED5
        check(mh == ps['manifest_sha256'], 'Manifest hash')
        manifest = read(Path(ps['manifest']), mh)
        rows = manifest['scenarios']
        check(len(rows)==100 and not manifest['sampling']['uses_model_results']
              and not manifest['sampling']['trajectory_edits']
              and not manifest['selected_overlap_with_training']
              and not manifest['selected_overlap_with_excluded_validation']
              and all(row['reference_route_length_m']>=2 for row in rows), 'Sampling')
        runs, hashes = {}, None
        for method in METHODS:
            data = read(p.parent / (method+'.json'), ps['per_arm_report_sha256'][method])
            check(data['method']==method and data['deterministic'] and data['device']=='cpu'
                  and data['metadrive']=='0.4.3' and data['manifest_sha256']==mh, method)
            if hashes is None:
                hashes = data['input_hashes']
            check(hashes == data['input_hashes'], 'Inputs across methods')
            controls = {k:v for k,v in hashes.items() if Path(k).name in (
                'seed_0_final.zip','rta_fsm_hocbf_geometric_guard.json','rta_rss_baseline.json')}
            settings = {k:v for k,v in data['environment_config'].items() if k!='data_directory'}
            if common is None:
                common, config = controls, settings
            check(len(controls)==3 and controls==common and config==settings,
                  'Settings across batches')
            eps = data['episodes']
            for j, (e, row) in enumerate(zip(eps, rows, strict=True)):
                check(e['scenario_index']==row['scenario_index']==j and e['scenario_id']==row['scenario_id']
                      and e['control_step_seconds']==0.1 and e['events']==contact_events(e['contact_audit'])
                      and math.isclose(e['reference_route_length'],row['reference_route_length_m'],rel_tol=1e-6),
                      f'Index {i}:{j}')
            check(summarize(eps).items()<=ps['metrics'][method].items(), 'Batch metrics')
            runs[method] = eps
            all_runs[method].extend(eps)
        qp = next(h for k,h in hashes.items() if k.endswith('qp.py') and Path(k).name=='qp.py')
        if i==5:
            check(qp==QPHASH, 'Batch 5 solver')
        batch = dict(batch=i,manifest=ps['manifest'],manifest_sha256=mh,
                     paired_report=str(p.relative_to(ROOT)),paired_sha256=digest(p),
                     parallel_qp_sha256=qp, candidates=manifest['verification']['candidates_screened'],
                     **summarize_run(runs))
        for j,row in enumerate(rows):
            scene = dict(batch=i, index=j, scenario_id=row['scenario_id'], source=row['source_shard'])
            for method, eps in runs.items():
                e = eps[j]
                hit = e['contact_audit']['first_rear_contact']
                scene[method]=dict(**e['events'], steps=e['episode_length'], clean=clean(e),
                    collision=e['collision'], out=e['out_of_road'], arrive=e['arrive_dest'],
                    completion=e['route_completion'], speed=e['avg_speed_mps'], reward=e['reward'],
                    first_rear_step=hit['step'] if hit else None)
            scenes.append(scene)
        batches.append(batch)
        if i==4:
            for arm, refstats in archive['metrics'].items():
                m = stats(arm, all_runs[arm])
                for k,val in refstats.items():
                    check(m[k]==val or (val is not None and math.isclose(m[k],val)), f'{arm} {k}')
        if preview:
            continue
        folder = OLD if i<5 else HERE/'serial05'
        f = folder/f'batch{i:02d}_full.json'
        t = folder/f'batch{i:02d}_latency_trace.json'
        full = read(f, checks[f.relative_to(ROOT).as_posix()] if i<5 else last['report_sha256'])
        trace = read(t, checks[t.relative_to(ROOT).as_posix()] if i<5 else last['trace_sha256'])
        check(trace['batch']==i and trace['deadline_ms']==PERIOD and full['manifest_sha256']==mh,
              'Serial metadata')
        local = []
        for j,(a,b,r) in enumerate(zip(runs[FULL],full['episodes'],trace['episodes'],strict=True)):
            check(stable(a)==stable(b), f'Non-timing difference {i}:{j}')
            times = r['samples_ms']
            check(r['scenario_index']==j and r['scenario_id']==a['scenario_id']
                  and len(times)==a['episode_length'] and all(math.isfinite(x) and x>=0 for x in times),
                  f'Trace {i}:{j}')
            local.extend(times)
            for step, ms in enumerate(times,1):
                if ms > PERIOD:
                    misses.append(dict(batch=i,index=j,scenario_id=a['scenario_id'],step=step,latency_ms=ms))
        batch.update(serial=timing_stats(local), report_sha256=digest(f),trace_sha256=digest(t),
                     serial_report=str(f.relative_to(ROOT)),trace=str(t.relative_to(ROOT)))
        samples.extend(local)
        if i==4:
            check(timing_stats(samples)==prev['serial'],'Timing 400')
    check(len(set(s['scenario_id'] for s in scenes))==500, 'Repeated scene ID')
    total = summarize_run(all_runs)
    print('All arms:',total['metrics'])
    for arm in ('none','fsm_hocbf_qp_no_rear'):
        print(arm,total['pairs_vs_full'][arm])
        print('Additional front/side:',[(s['batch'],s['index'],s['scenario_id']) for s in scenes
              if s[FULL]['front_or_side'] and not s[arm]['front_or_side']])
        print('Batch 05',batches[-1]['pairs_vs_full'][arm])
    if preview:
        return
    timing = timing_stats(samples)
    check(len(samples)==total['metrics'][FULL]['total_steps']
          and len(misses)==timing['rta_deadline_misses'], 'Timing counts')
    timing.update(scenes_over_deadline=len(set(r['scenario_id'] for r in misses)))
    print('Serial:',timing)
    result = dict(n=500, cohort=archive['cohort'], **total, batches=batches, serial=timing,
                  conditions=prev['measurement'], cpu=prev['cpu_identifier'], torch_threads=1,
                  meta_version='0.4.3', shared_inputs=common, horizon=config['horizon'],
                  crash_vehicle_done=config['crash_vehicle_done'], serial_qp_sha256=QPHASH,
                  first400_sha256=ARCHIVE, timing400_sha256=TIMING,
                  timing05_sha256=digest(HERE/'serial05/summary.json'),
                  non_timing_differences=0, timing_sources=[str(OLD),str(HERE/'serial05')],
                  late_steps=misses)
    save_new(HERE/'scenes.json',scenes)
    result['scenes_sha256'] = digest(HERE/'scenes.json')
    save_new(HERE/'summary.json',result)


if __name__=='__main__':
    main('--preview' in sys.argv)
