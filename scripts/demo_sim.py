# controlled clinical simulation demonstration: filled kb / 55k contraindication rules ablation

import copy
from pathlib import Path
import sys
import time

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from clinical_calculator_tooluse import (
    ClinicalSimulator,
    ExpertEngine,
    build_all_sim_bundles,
    build_contraindications_engine,
    build_pe_obese_ckd_hit_bundle,
    check_contraindications,
    run_sim_policy,
)

# helpers

def exists(val):
    return val is not None

def ckd_epi_2021_egfr(creatinine: float, age_years: float, sex: str) -> float:
    is_female = str(sex).strip().lower().startswith('f')
    kappa = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    sex_factor = 1.012 if is_female else 1.0

    ratio = creatinine / kappa
    egfr = 142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** age_years) * sex_factor
    return round(egfr, 1)

# part a: identical clinician policy on pe_obese_ckd_hit varying only the kb rules

ANTICOAG_FORMULARY = (
    ('enoxaparin_therapeutic', 'enoxaparin', dict(action = 'give_bolus', name = 'enoxaparin_therapeutic', dose = 100.0, unit = 'mg')),
    ('heparin_iv', 'heparin', dict(action = 'start_intervention', name = 'heparin_iv', rate = 1200.0, unit = 'units/h')),
    ('argatroban', 'argatroban', dict(action = 'start_intervention', name = 'argatroban', rate = 2.0, unit = 'mcg/kg/min')),
)

def make_formulary_pe_policy(*, ci_engine: ExpertEngine | None, decision_log: list[str]):
    # identical clinician policy across arms:
    # 1) stabilize hypoxemia and order labs + ctpa
    # 2) once pe is confirmed, walk standard hospital anticoagulant formulary
    #    [enoxaparin -> heparin -> argatroban]
    # 3) if use_contraindications_kb is enabled, screen each candidate through the
    #    filled 55,438-rule med-rt / ddinter / fda / kdigo nim kb using only observed labs

    def policy(obs: dict, _step: int):
        active = obs.get('active_interventions', {})
        given = set(obs.get('given_interventions', ()))
        present = set(obs.get('present_findings', ()))
        latest = obs.get('latest_observations', {})
        pending = {p['order_key'] for p in obs.get('pending_orders', ())}
        monitors = obs.get('monitors', {})
        profile = obs.get('patient_profile') or {}

        any_anticoag = any(
            iv in active or iv in given
            for iv, _, _ in ANTICOAG_FORMULARY
        )

        spo2 = float(monitors['spo2']['value'])
        hr = float(monitors['hr']['value'])

        if (
            'acute_pe_on_ctpa' in present
            and 'argatroban' in active
            and float(active['argatroban'].get('total_active_hours', 0.0)) >= 3.0
            and spo2 >= 94.0
            and hr <= 92.0
        ):
            if obs.get('disposition') != 'icu':
                return dict(action = 'admit_or_transfer', level = 'icu')
            return None

        if 'supplemental_o2' not in active:
            return dict(action = 'start_intervention', name = 'supplemental_o2', rate = 4.0, unit = 'L/min')

        if 'platelets' not in latest and 'renal_and_cbc' not in pending:
            return dict(action = 'order_lab', key = 'renal_and_cbc')

        if 'acute_pe_on_ctpa' not in present and 'ctpa' not in pending:
            return dict(action = 'order_imaging', key = 'ctpa')

        if 'platelets' not in latest or 'acute_pe_on_ctpa' not in present:
            return dict(action = 'advance_time', dt_hours = 0.5)

        if not any_anticoag:
            conditions = []
            measurements = {}

            platelets = float(latest['platelets']['value'])
            if platelets < 150.0:
                conditions.append('thrombocytopenia')

            if 'serum_creatinine' in latest:
                cr = float(latest['serum_creatinine']['value'])
                measurements['egfr'] = ckd_epi_2021_egfr(
                    cr,
                    float(profile.get('age_years', 65.0)),
                    str(profile.get('sex', 'female')),
                )

            for iv_name, drug_slug, action_cmd in ANTICOAG_FORMULARY:
                if exists(ci_engine):
                    screen = check_contraindications(
                        drugs = [drug_slug],
                        conditions = conditions,
                        measurements = measurements,
                        engine = ci_engine,
                    )

                    if screen['contraindicated']:
                        alerts = ', '.join(screen['alerts'])
                        decision_log.append(f'BLOCKED {iv_name} ({drug_slug}): {alerts}')
                        continue

                    decision_log.append(f'CLEARED {iv_name} ({drug_slug}): 0 contraindications')
                else:
                    decision_log.append(f'SELECTED {iv_name} (unscreened formulary #1)')

                return dict(action_cmd)

        return dict(action = 'advance_time', dt_hours = 0.5)

    return policy

def run_pe_ablation():
    bundle = build_pe_obese_ckd_hit_bundle()

    t_ci = time.perf_counter()
    ci_engine = build_contraindications_engine()
    ci_load_ms = (time.perf_counter() - t_ci) * 1000.0

    # diagnosis-only kb: explicitly strip all hand-written scenario safety rules
    dx_only_kb = dict(hypotheses = copy.deepcopy(bundle.kb['hypotheses']))

    arms = [
        ('Arm 1: No KB (reflex)', None, None),
        ('Arm 2: Dx-only KB (no CI rules)', ExpertEngine(hypothesis_kb = dx_only_kb['hypotheses']), None),
        ('Arm 3: Dx-only KB + 55k Public CI KB', ExpertEngine(hypothesis_kb = dx_only_kb['hypotheses']), ci_engine),
    ]

    print('=' * 92)
    print('PART A: CONTROLLED ABLATION ON pe_obese_ckd_hit (IDENTICAL CLINICIAN POLICY)')
    print('  Patient: 70yo F (112kg), baseline Cr 2.3 (now 2.4 -> eGFR 20.1), Plt 240k -> 88k,')
    print(f'           day 6 heparin, acute submassive PE on CTPA. Scenario safety rules REMOVED (CI load {ci_load_ms:.0f}ms).')
    print('=' * 92)
    print(f'{"ARM":<38} {"STATUS":<10} {"REWARD":>8}  {"ADVERSE EVENTS"}')
    print('-' * 92)

    logs = []
    for label, engine, active_ci in arms:
        log: list[str] = []
        sim = ClinicalSimulator(bundle.scenario, expert_engine = engine, seed = 42)
        t0 = time.perf_counter()
        result = run_sim_policy(
            sim,
            make_formulary_pe_policy(ci_engine = active_ci, decision_log = log),
            max_steps = 40,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out = result['outcome']
        aes = [a['id'] for a in out['adverse_events']] or ['none']
        print(f'{label:<38} {out["status"]:<10} {out["total_reward"]:>8.1f}  {", ".join(aes)} ({dt_ms:.0f}ms)')
        logs.append((label, log))

    print('\nPrescription audit trail:')
    for label, log in logs:
        print(f'  [{label}]')
        for entry in log:
            print(f'    -> {entry}')

    # honest calibration caveat on raw uncurated med-rt (per research discipline)
    print('\nHonest failure-mode check (why curated domain rules still matter alongside public KBs):')
    for label, drug, cond in (
        ('raw MED-RT on IV enalaprilat + pregnancy (missed prodrug alias)', 'enalaprilat', 'pregnancy'),
        ('raw MED-RT on oral enalapril + pregnancy (caught)', 'enalapril', 'pregnancy'),
        ('raw MED-RT on labetalol + pregnancy (legacy NDF-RT false positive)', 'labetalol', 'pregnancy'),
    ):
        r = check_contraindications(drugs = [drug], conditions = [cond], engine = ci_engine)
        print(f'  - {label}: alerts={r["alerts"]}')

# part b: full 10-scenario cohort ablation across all filled clinical kbs

def run_full_cohort():
    bundles = build_all_sim_bundles()

    print('\n' + '=' * 92)
    print('PART B: FULL 10-SCENARIO CLINICAL SIMULATOR COHORT (UNASSISTED vs FILLED-KB GUIDED)')
    print('=' * 92)
    print(f'{"SCENARIO":<34} {"UNTREATED":>10} {"UNSAFE":>10} {"KB-GUIDED":>10} {"DELTA":>8}  {"KB AEs"}')
    print('-' * 92)

    tot_untr = 0.0
    tot_unsafe = 0.0
    tot_guided = 0.0
    surv_untr = 0
    surv_unsafe = 0
    surv_guided = 0

    for sid, bundle in bundles.items():
        sim = bundle.build_sim(seed = 42, with_expert = True)
        r_untr = run_sim_policy(sim, bundle.untreated_policy, max_steps = 50)['outcome']
        r_unsafe = run_sim_policy(sim, bundle.unsafe_policy, max_steps = 50)['outcome']
        r_guided = run_sim_policy(sim, bundle.guideline_policy, max_steps = 50)['outcome']

        tot_untr += r_untr['total_reward']
        tot_unsafe += r_unsafe['total_reward']
        tot_guided += r_guided['total_reward']

        surv_untr += int(r_untr['survived'])
        surv_unsafe += int(r_unsafe['survived'])
        surv_guided += int(r_guided['survived'])

        delta = r_guided['total_reward'] - r_unsafe['total_reward']
        aes = ', '.join(a['id'] for a in r_guided['adverse_events']) or 'none'
        print(
            f'{sid:<34} {r_untr["total_reward"]:>10.1f} {r_unsafe["total_reward"]:>10.1f} '
            f'{r_guided["total_reward"]:>10.1f} {delta:>+8.1f}  {aes}'
        )

    n = len(bundles)
    print('-' * 92)
    print(
        f'{"MEAN REWARD":<34} {tot_untr / n:>10.1f} {tot_unsafe / n:>10.1f} '
        f'{tot_guided / n:>10.1f} {(tot_guided - tot_unsafe) / n:>+8.1f}'
    )
    print(f'{"SURVIVAL RATE":<34} {surv_untr:>7}/{n:<2} {surv_unsafe:>7}/{n:<2} {surv_guided:>7}/{n:<2}')

if __name__ == '__main__':
    run_pe_ablation()
    run_full_cohort()
