"""Tests for the 4-tier Clinical CDS UX: triage, consolidation, causal exposure guard,
latency ranking, longitudinal TMS diff, LLM brief, Nim/PostgreSQL parity, and Nim CLI --summary."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from clinical_calculator_tooluse import (
    ExpertEngine,
    build_clinical_triage,
    compose_expert_kbs,
    diff_clinical_triage,
    format_llm_clinical_brief,
    render_clinical_report,
    screen_clinical_medications,
)
from clinical_calculator_tooluse.derm_kb import load_derm_kb
from clinical_calculator_tooluse.gastro_kb import load_gastro_kb
from clinical_calculator_tooluse.head_and_neck_kb import load_head_and_neck_kb
from clinical_calculator_tooluse.id_kb import load_id_kb
from clinical_calculator_tooluse.nephro_kb import load_nephro_kb
from clinical_calculator_tooluse.ophthy_kb import load_ophthy_kb
from clinical_calculator_tooluse.pulm_kb import load_pulm_kb
from clinical_calculator_tooluse.rdbms_engine import PostgreSQLAdapter


REPO_ROOT = Path(__file__).resolve().parent.parent


def _pg_available() -> bool:
    try:
        ad = PostgreSQLAdapter(ephemeral = True)
        ad.close()
        return True
    except Exception:
        return False


def _backends() -> list[str]:
    return ['nim', 'postgresql'] if _pg_available() else ['nim']


@pytest.fixture(scope = 'module')
def unified_7kb_spec() -> dict:
    return compose_expert_kbs(
        load_nephro_kb(),
        load_pulm_kb(),
        load_derm_kb(),
        load_id_kb(),
        load_gastro_kb(),
        load_ophthy_kb(),
        load_head_and_neck_kb(),
        name = 'Unified 7-Specialty Clinical Expert System',
        merge_hypotheses = True,
        merge_backward = True,
        merge_reactive = True,
    )


def _icu_case_payload():
    profile = dict(
        age_years = 64, sex = 'female', weight_kg = 60.0, height_cm = 165.0,
        baselines = dict(serum_creatinine = 1.0),
    )
    meas = dict(
        serum_creatinine = 3.6, cystatin_c = 2.9, potassium = 5.9, uacr = 650.0,
        bilirubin = 6.8, inr = 2.2, sodium = 126.0, albumin = 2.4, ascitic_albumin = 0.8,
        bun = 44.0, hemoglobin = 7.4, sbp = 84.0, heart_rate = 124.0, resp_rate = 28.0,
        alt = 540.0, alp = 110.0, pt_seconds = 22.0, pt_control_seconds = 12.0,
        pao2 = 62.0, fio2 = 0.70, fev1_l = 1.30, fvc_l = 2.60,
        bsa_detached_pct = 22.0, glucose = 285.0, bicarbonate = 16.0,
        cd4_count = 42.0, platelets = 38.0,
        hcq_daily_mg = 400.0, iop_mmhg = 46.0,
        air_500_hz = 65.0, air_1000_hz = 70.0, air_2000_hz = 70.0, air_4000_hz = 75.0,
        bone_500_hz = 60.0, bone_1000_hz = 65.0, bone_2000_hz = 65.0, bone_4000_hz = 70.0,
        bmi = 36.5, neck_cm = 42.5, thyroid_nodule_cm = 1.5,
    )
    rf = [
        'condition:alcoholic_liver_cirrhosis', 'condition:upper_gi_bleed',
        'condition:spontaneous_bacterial_peritonitis', 'condition:hepatic_encephalopathy',
        'condition:acute_pancreatitis', 'condition:asthma',
        'condition:birdshot_chorioretinopathy', 'condition:herpes_simplex_virus_keratitis',
        'condition:cataract', 'condition:tm_perforation',
        'condition:prior_acei_angioedema', 'condition:toxic_diffuse_goiter',
        'condition:osteoradionecrosis', 'condition:hiv', 'condition:sjs_ten', 'condition:psoriasis',
        'patient_state:current_smoker', 'patient_state:altered_mental_status',
        'gastro_state:hbsag_positive', 'hnc_state:acute_vestibular_syndrome', 'hints_flag:skew_deviation',
        'gbs_flag:melena', 'gbs_flag:syncope', 'gbs_flag:hepatic_disease',
        'bisap_flag:impaired_mental_status', 'bisap_flag:sirs_gte_2', 'bisap_flag:pleural_effusion',
        'areds_flag:od_large_drusen', 'areds_flag:od_pigment', 'areds_flag:os_large_drusen',
        'stop_bang_flag:snoring', 'stop_bang_flag:tired', 'stop_bang_flag:observed_apnea', 'stop_bang_flag:hypertension',
        'tirads_flag:solid', 'tirads_flag:hypoechoic', 'tirads_flag:taller_than_wide', 'tirads_flag:punctate_echogenic_foci',
        'gene:mt_rnr1', 'gene:abca4', 'gene:rpe65', 'gene:slc26a4',
        'allergy:penicillin_anaphylaxis',
        'home_med:lamictal', 'home_med:voltaren', 'home_med:vancomycin', 'home_med:plaquenil',
        'home_med:linezolid', 'home_med:plavix', 'home_med:flomax', 'home_med:furosemide', 'home_med:sertraline',
        'drug:gentamicin', 'drug:rituxan', 'drug:apixaban', 'drug:bleomycin',
        'drug:morphine', 'drug:cordarone', 'drug:zometa', 'drug:spironolactone',
        'drug:zosyn', 'drug:vitamin_a',
    ]
    start_days = dict(lamictal = 14, voltaren = 10, vancomycin = 5, plaquenil = 2200, sertraline = 730)
    return profile, meas, rf, start_days


def test_4tier_triage_consolidation_exposure_guard_latency_and_deadlock(unified_7kb_spec):
    eng = ExpertEngine.from_dict(unified_7kb_spec, backend = 'nim')
    profile, meas, rf, start_days = _icu_case_payload()

    res = eng.run(patient_profile = profile, measurements = meas, reactive_facts = rf)
    gout_bt = eng.run(
        patient_profile = profile, measurements = meas, reactive_facts = rf,
        backward_goals = ('therapy.regimen',), backward_facts = {'patient.ckd_gout_flare': True},
    )
    htn_bt = eng.run(
        patient_profile = profile, measurements = meas, reactive_facts = rf,
        backward_goals = ('therapy.regimen',), backward_facts = {'patient.htn_airway_safe_tx': True},
    )
    glauc_bt = eng.run(
        patient_profile = profile, measurements = meas, reactive_facts = rf,
        backward_goals = ('therapy.regimen',), backward_facts = {'patient.glaucoma_first_line_tx': True},
    )

    triage = eng.summarize(
        res,
        drug_start_days = start_days,
        therapy_backtracks = {
            'Gout Flare (Nephro x Derm)': gout_bt['safety_backtrack'],
            'HTN Airway-Safe (H&N x Nephro)': htn_bt['safety_backtrack'],
            'Glaucoma 1st-Line': glauc_bt['safety_backtrack'],
        },
        title = 'ICU Stress Consult',
    )

    # 1. Deadlock detection & overall status
    assert triage['has_deadlock'] is True
    assert triage['overall_status'] == 'CRITICAL_DEADLOCK'
    td_map = {d['problem']: d for d in triage['therapy_decisions']}
    assert td_map['Gout Flare (Nephro x Derm)']['deadlock'] is True
    assert td_map['HTN Airway-Safe (H&N x Nephro)']['deadlock'] is True
    assert td_map['Glaucoma 1st-Line']['selected_regimen'] == 'dorzolamide'

    # 2. Per-drug veto consolidation & STOP_IMMEDIATELY vs DO_NOT_ORDER action split (with brand expansion!)
    veto_map = {c['drug']: c for c in triage['hard_vetoes']}
    assert veto_map['diclofenac']['action'] == 'STOP_IMMEDIATELY'   # resolved from home_med:voltaren
    assert set(veto_map['diclofenac']['specialties']) >= {'GASTRO', 'NEPHRO'}
    assert veto_map['hydroxychloroquine']['action'] == 'STOP_IMMEDIATELY'  # from home_med:plaquenil
    assert veto_map['gentamicin']['action'] == 'DO_NOT_ORDER'       # unstarted drug:gentamicin
    assert set(veto_map['gentamicin']['specialties']) == {'H&N', 'ID', 'NEPHRO'}
    assert len(veto_map['gentamicin']['reasons']) == 3
    assert veto_map['amiodarone']['action'] == 'DO_NOT_ORDER'       # resolved from drug:cordarone
    assert veto_map['zoledronic_acid']['action'] == 'DO_NOT_ORDER'  # resolved from drug:zometa
    # STOP_IMMEDIATELY cards always precede DO_NOT_ORDER cards
    actions = [c['action'] for c in triage['hard_vetoes']]
    assert actions.index('STOP_IMMEDIATELY') < actions.index('DO_NOT_ORDER')

    # 3. Causal exposure guard: unstarted candidate orders must NEVER be blamed as active culprits
    blamed_drugs = {c['drug'] for c in triage['primary_culprits'] + triage['background_culprits']}
    for unstarted in ('gentamicin', 'bleomycin', 'amiodarone', 'spironolactone', 'rituximab'):
        assert unstarted not in blamed_drugs
    filtered_drugs = {u['drug'] for u in triage['unstarted_candidate_warnings']}
    assert {'gentamicin', 'bleomycin'} <= filtered_drugs

    # 4. Evidence-tier + latency ranking (lamotrigine ALDEN day 14 & diclofenac BW day 10 -> PRIMARY; UniTox -> collapsed BACKGROUND)
    primary_pairs = {(c['syndrome'], c['drug']): c for c in triage['primary_culprits']}
    assert ('SCAR / SJS-TEN', 'lamotrigine') in primary_pairs
    assert ('GI Bleed', 'diclofenac') in primary_pairs
    assert 'peak window' in primary_pairs[('SCAR / SJS-TEN', 'lamotrigine')]['latency_note']  # brand lamictal -> lamotrigine!
    assert 'peak window' in primary_pairs[('GI Bleed', 'diclofenac')]['latency_note']         # brand voltaren -> diclofenac!
    assert len(triage['background_culprits']) >= 4
    assert triage['metrics']['raw_alerts'] > triage['metrics']['visible_actionable_items']
    assert triage['metrics']['alert_compression_pct'] > 10.0

    # 5. Terminal render (collapsed vs expanded background, plain no-ANSI mode, ANSI mode)
    plain = eng.render(triage, color = False, show_background_suspects = False)
    assert '\033[' not in plain
    assert 'CRITICAL_DEADLOCK' in plain
    assert '[STOP_IMMEDIATELY] DICLOFENAC [GASTRO + NEPHRO]' in plain
    assert '[DO_NOT_ORDER] GENTAMICIN [H&N + ID + NEPHRO]' in plain
    assert '[COLLAPSED]' in plain
    assert '[FILTERED]' in plain
    assert 'DEADLOCK: ALL CANDIDATES VETOED' in plain

    expanded = eng.render(triage, color = False, show_background_suspects = True, show_citations = True)
    assert '[BG-SPL]' in expanded
    assert '[COLLAPSED]' not in expanded

    colored = eng.render(triage, color = True)
    assert '\033[' in colored

    # 6. Compact LLM tool-use brief preserves key facts with massive token reduction
    brief = eng.llm_brief(triage)
    raw_json_len = len(json.dumps(res['reactive']))
    assert len(brief) < raw_json_len * 0.15
    assert 'CRITICAL_DEADLOCK' in brief
    assert '**gentamicin** (`DO_NOT_ORDER`)' in brief
    assert '**lamotrigine** -> SCAR / SJS-TEN' in brief
    assert 'DEADLOCK_ESCALATE' in brief


def test_longitudinal_tms_diff_and_expert_session_ux(unified_7kb_spec):
    eng = ExpertEngine.from_dict(unified_7kb_spec, backend = 'nim')
    profile, meas, rf, start_days = _icu_case_payload()

    sess = eng.start_session(patient_profile = profile)
    res_t1 = sess.update(reactive_facts = rf, measurements = meas)
    t1 = sess.summarize(drug_start_days = start_days)
    assert sess.render(color = False).startswith('=')

    res_t2 = sess.update(
        reactive_facts = ['gastro_state:hbv_antiviral_prophylaxis', 'home_med:tmp_smx', 'home_med:azithromycin'],
        retract_reactive_facts = [
            'condition:upper_gi_bleed', 'gbs_flag:melena', 'gbs_flag:syncope', 'condition:sjs_ten',
            'hnc_state:acute_vestibular_syndrome', 'hints_flag:skew_deviation',
            'home_med:lamictal', 'home_med:voltaren', 'home_med:vancomycin', 'home_med:plaquenil',
            'drug:gentamicin', 'drug:apixaban', 'drug:bleomycin', 'drug:morphine',
            'drug:cordarone', 'drug:zometa', 'drug:spironolactone', 'drug:zosyn', 'drug:vitamin_a',
        ],
        measurements = dict(
            serum_creatinine = 1.05, cystatin_c = 1.0, potassium = 4.2,
            bilirubin = 1.8, inr = 1.2, sodium = 136.0, bun = 18.0, hemoglobin = 11.4,
            sbp = 118.0, heart_rate = 80.0, resp_rate = 16.0, pao2 = 96.0, fio2 = 0.28,
            iop_mmhg = 18.0, hcq_daily_mg = 0.0, bsa_detached_pct = 0.0, alt = 48.0,
        ),
    )
    t2 = sess.summarize()
    assert t2['metrics']['raw_alerts'] < t1['metrics']['raw_alerts']
    assert len(t2['hard_vetoes']) < len(t1['hard_vetoes'])

    diff_txt = eng.diff(t1, t2, color = False)
    assert 'LONGITUDINAL TMS CLINICAL DIFF' in diff_txt
    assert '- VETO CLEARED: gentamicin' in diff_txt
    assert '- VETO CLEARED: diclofenac' in diff_txt
    assert '- CULPRIT RESOLVED: lamotrigine (SCAR / SJS-TEN)' in diff_txt
    assert '- CULPRIT RESOLVED: diclofenac (GI Bleed)' in diff_txt
    assert '- CAUTION CLEARED: rituximab' in diff_txt
    assert 'KDIGO AKI Stage' in diff_txt
    assert 'MELD 3.0' in diff_txt

    # Direct diff_clinical_triage on raw results also works
    diff_raw = diff_clinical_triage(res_t1, res_t2, color = False)
    assert '- VETO CLEARED: gentamicin' in diff_raw


def test_triage_nim_postgresql_parity_and_screen_medications(unified_7kb_spec):
    profile, meas, rf, start_days = _icu_case_payload()
    by_backend = {}
    for bname in _backends():
        eng = ExpertEngine.from_dict(unified_7kb_spec, backend = bname)
        try:
            res = eng.run(patient_profile = profile, measurements = meas, reactive_facts = rf)
            by_backend[bname] = eng.summarize(res, drug_start_days = start_days, title = 'Parity Check')
        finally:
            if hasattr(eng, 'rdbms') and eng.rdbms is not None:
                eng.rdbms.close()

    if 'postgresql' in by_backend:
        assert by_backend['nim'] == by_backend['postgresql']

    # screen_clinical_medications includes deterministic 4-tier triage out of the box
    scr = screen_clinical_medications(
        drugs = ['omeprazole', 'prednisolone_acetate_ophthalmic', 'gentamicin', 'vitamin_a'],
        home_medications = ['clopidogrel'],
        conditions = ['hsv_epithelial_keratitis', 'tm_perforation'],
        genes = ['ABCA4', 'MT_RNR1'],
        include_gastro = True,
        include_ophthy = True,
        include_head_and_neck = True,
    )
    assert 'triage' in scr
    t = scr['triage']
    assert t['overall_status'] == 'CRITICAL'
    cand_set = {'omeprazole', 'prednisolone_acetate_ophthalmic', 'gentamicin', 'vitamin_a'}
    vetoed = {c['drug'] for c in t['hard_vetoes']}
    assert cand_set <= vetoed
    assert all(c['action'] == 'DO_NOT_ORDER' for c in t['hard_vetoes'] if c['drug'] in cand_set)
    for c in t['hard_vetoes']:
        if c['drug'] == 'clopidogrel':
            assert c['action'] == 'STOP_IMMEDIATELY'
    brief = format_llm_clinical_brief(t)
    assert '**gentamicin**' in brief
    # Standalone build_clinical_triage and render_clinical_report accept screen_clinical_medications directly
    rendered = render_clinical_report(scr, color = False)
    assert 'TIER 1: HARD MEDICATION VETOES' in rendered


def test_nim_cli_consult_summary_and_json_compat():
    kb_cli = REPO_ROOT / 'build' / 'kb_cli'
    gastro_kb = REPO_ROOT / 'clinical_calculator_tooluse' / 'kbs' / 'gastro_clinical.json.gz'
    if not kb_cli.exists() or not gastro_kb.exists():
        pytest.skip('build/kb_cli or compiled gastro_clinical.json.gz not present')

    case_json = json.dumps(dict(
        reactive_facts = [
            'condition:alcoholic_liver_cirrhosis', 'condition:upper_gi_bleed',
            'gbs_flag:melena', 'gbs_flag:syncope', 'gastro_state:hbsag_positive',
            'home_med:voltaren', 'drug:apixaban', 'drug:rituxan',
        ],
        measurements = dict(
            bilirubin = 6.5, inr = 2.0, serum_creatinine = 2.2,
            sodium = 126.0, albumin = 2.6, bun = 36.0, hemoglobin = 7.8, sbp = 86.0, heart_rate = 116.0,
        ),
    ))

    # 1. --summary mode renders clean tiered consult brief with no internal meld3_ln_* clutter
    p_sum = subprocess.run(
        [str(kb_cli), 'consult', str(gastro_kb), f'--case={case_json}', '--summary'],
        capture_output = True, text = True, check = True,
    )
    out = p_sum.stdout
    assert 'NIM CONSULT BRIEF' in out
    assert '[TIER 1: HARD MEDICATION VETOES' in out
    assert '[AVOID] APIXABAN' in out
    assert '[AVOID] DICLOFENAC' in out
    assert '[STAT]' in out
    assert 'meld3_ln_bili' not in out
    assert 'gbs_score=19.00' in out

    # 2. Default mode without --summary preserves pure JSON backward compatibility
    p_json = subprocess.run(
        [str(kb_cli), 'consult', str(gastro_kb), f'--case={case_json}'],
        capture_output = True, text = True, check = True,
    )
    parsed = json.loads(p_json.stdout)
    assert 'reactive' in parsed and 'timing_ms' in parsed
    assert len(parsed['reactive']['alerts']) >= 5
