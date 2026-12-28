# end-to-end clinical simulations exercising the 3 extended public KBs:
# 1. FDA PK/PD + CYP Phenoconversion -> CPIC + Triple Whammy + Elderly ACB-3 + TMS retraction
# 2. EUCAST Intrinsic + NCBI AMRFinderPlus Acquired AMR + MYCIN safety_backtrack + ICU sepsis sim
# 3. Orphadata + HPO DAG + LOINC2HPO multi-turn INTERNIST-1 rare disease diagnosis & active questioning
# 4. Automated provenance, prodrug mechanism, and false-positive invariant verification

from pathlib import Path
import sys
import time

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from clinical_calculator_tooluse import (
    ClinicalScenario,
    ClinicalSimulator,
    ExpertEngine,
    attach_amr,
    build_amr_engine,
    build_contraindications_engine,
    build_organ_dosing_engine,
    build_pharmacogenomics_engine,
    build_pk_ddi_engine,
    build_rare_dx_engine,
    check_antimicrobial_resistance,
    check_pk_ddi,
    compose_with_pharmacogenomics,
    compose_with_pk_ddi,
    diagnose_rare_disease,
    run_sim_policy,
    screen_clinical_medications,
)
from clinical_calculator_tooluse.calculators import ckd_epi_egfr, cockcroft_gault


def _preload_engines():
    t0 = time.perf_counter()
    engines = dict(
        ci = build_contraindications_engine(),
        pgx = build_pharmacogenomics_engine(),
        organ = build_organ_dosing_engine(),
        pk = build_pk_ddi_engine(),
        amr = build_amr_engine(),
        rare_dx = build_rare_dx_engine(),
    )
    return engines, (time.perf_counter() - t0) * 1000.0


# part 1: geriatric polypharmacy + CYP2D6 phenoconversion -> CPIC + PD burden

def build_geriatric_polypharmacy_scenario() -> ClinicalScenario:
    return ClinicalScenario.from_dict(dict(
        scenario_id = 'geriatric_polypharmacy_phenoconversion',
        name = '76yo Polypharmacy: CYP2D6 Phenoconversion, CYP3A4 Rhabdo, Triple Whammy AKI & ACB-3 Delirium',
        triage_note = (
            '76yo female (64kg, Cr 1.15, CYP2D6 Normal Metabolizer) on home Prozac (fluoxetine), '
            'lisinopril, Lasix (furosemide), and simvastatin presents with severe knee pain, '
            'community-acquired atypical pneumonia (T 38.8 C), and acute hospital insomnia.'
        ),
        patient_profile = dict(
            age_years = 76,
            sex = 'female',
            height_cm = 160.0,
            weight_kg = 64.0,
            home_medications = ['prozac', 'lisinopril', 'lasix', 'simvastatin'],
            pgx = dict(CYP2D6 = 'normal_metabolizer'),
            baselines = dict(serum_creatinine = 1.15),
        ),
        initial_latent_vars = dict(
            serum_creatinine = 1.15,
            ck_u_l = 110.0,
            pain_score = 8.0,
            infection_score = 6.0,
            temp_c = 38.8,
            delirium_score = 0.0,
            sleep_deficit = 7.5,
        ),
        var_bounds = dict(
            serum_creatinine = [0.6, 8.0],
            ck_u_l = [50.0, 40000.0],
            pain_score = [0.0, 10.0],
            infection_score = [0.0, 12.0],
            temp_c = [36.0, 41.0],
            delirium_score = [0.0, 10.0],
            sleep_deficit = [0.0, 10.0],
        ),
        initial_observed_vars = ['pain_score', 'temp_c', 'sleep_deficit'],
        continuous_monitors = ['temp_c', 'pain_score', 'delirium_score'],
        order_catalog = dict(
            bmp = dict(
                key = 'bmp', kind = 'lab', turnaround_hours = 0.5, cost = 2.0,
                reveals_vars = ['serum_creatinine', 'ck_u_l'],
            ),
        ),
        intervention_catalog = dict(
            codeine = dict(name = 'codeine', mode = 'bolus', unit = 'mg', route = 'po', default_dose = 30.0),
            advil = dict(name = 'advil', mode = 'bolus', unit = 'mg', route = 'po', default_dose = 600.0),
            acetaminophen = dict(name = 'acetaminophen', mode = 'bolus', unit = 'mg', route = 'po', default_dose = 650.0),
            clarithromycin = dict(name = 'clarithromycin', mode = 'bolus', unit = 'mg', route = 'po', default_dose = 500.0),
            doxycycline = dict(name = 'doxycycline', mode = 'bolus', unit = 'mg', route = 'po', default_dose = 100.0),
            benadryl = dict(name = 'benadryl', mode = 'bolus', unit = 'mg', route = 'po', default_dose = 50.0),
            melatonin = dict(name = 'melatonin', mode = 'bolus', unit = 'mg', route = 'po', default_dose = 3.0),
        ),
        drift_rules = [
            # Codeine fails to bioactivate to morphine because home fluoxetine blocks CYP2D6!
            # Pain barely moves on codeine, whereas acetaminophen or advil relieves pain.
            dict(
                id = 'apap_analgesia', var = 'pain_score', target_value = 1.5, half_life_hours = 1.0,
                predicate = dict(when_given_interventions = ['acetaminophen']),
            ),
            dict(
                id = 'advil_analgesia', var = 'pain_score', target_value = 2.0, half_life_hours = 1.0,
                predicate = dict(when_given_interventions = ['advil']),
            ),
            # Triple Whammy AKI: Advil (ibuprofen) + home lisinopril + home Lasix (furosemide)
            dict(
                id = 'triple_whammy_cr_spike', var = 'serum_creatinine', rate_per_hour = 0.65,
                predicate = dict(when_given_interventions = ['advil']),
            ),
            # Strong CYP3A4/OATP1B1 inhibition: clarithromycin + home simvastatin -> rhabdomyolysis
            dict(
                id = 'clarithro_simva_rhabdo', var = 'ck_u_l', rate_per_hour = 6500.0,
                predicate = dict(when_given_interventions = ['clarithromycin']),
            ),
            dict(
                id = 'rhabdo_secondary_aki', var = 'serum_creatinine', rate_per_hour = 0.45,
                predicate = dict(when_vars = [dict(var = 'ck_u_l', op = 'gte', value = 5000.0)]),
            ),
            # Infection clearance on active CAP antibiotic (doxycycline or clarithromycin)
            dict(
                id = 'doxy_cap_clear', var = 'infection_score', target_value = 0.5, half_life_hours = 1.2,
                predicate = dict(when_given_interventions = ['doxycycline']),
            ),
            dict(
                id = 'doxy_fever_clear', var = 'temp_c', target_value = 37.0, half_life_hours = 1.2,
                predicate = dict(when_given_interventions = ['doxycycline']),
            ),
            dict(
                id = 'clarithro_cap_clear', var = 'infection_score', target_value = 0.8, half_life_hours = 1.5,
                predicate = dict(when_given_interventions = ['clarithromycin']),
            ),
            dict(
                id = 'clarithro_fever_clear', var = 'temp_c', target_value = 37.2, half_life_hours = 1.5,
                predicate = dict(when_given_interventions = ['clarithromycin']),
            ),
            # Elderly ACB-3 delirium from diphenhydramine (Benadryl)
            dict(
                id = 'benadryl_delirium', var = 'delirium_score', rate_per_hour = 3.2,
                predicate = dict(when_given_interventions = ['benadryl']),
            ),
            dict(
                id = 'melatonin_sleep', var = 'sleep_deficit', target_value = 1.0, half_life_hours = 1.2,
                predicate = dict(when_given_interventions = ['melatonin']),
            ),
            dict(
                id = 'benadryl_sleep', var = 'sleep_deficit', target_value = 2.0, half_life_hours = 1.5,
                predicate = dict(when_given_interventions = ['benadryl']),
            ),
        ],
        complications = [
            dict(
                id = 'cyp2d6_phenoconversion_analgesic_failure',
                name = 'CYP2D6 Phenoconversion Analgesic Failure (Codeine + Fluoxetine)',
                severity = 'major',
                description = 'Home fluoxetine converted CYP2D6 Normal Metabolizer to functional PM; codeine failed to relieve severe pain.',
                causes_death = False,
                sustained_hours_required = 1.5,
                predicate = dict(
                    when_given_interventions = ['codeine'],
                    when_not_given_interventions = ['acetaminophen', 'advil'],
                    when_vars = [dict(var = 'pain_score', op = 'gte', value = 7.0)],
                ),
            ),
            dict(
                id = 'triple_whammy_aki',
                name = 'Triple Whammy Acute Kidney Injury (ACEi + Loop Diuretic + NSAID)',
                severity = 'critical',
                description = 'Advil (ibuprofen) added to lisinopril + Lasix precipitated acute glomerular hypofiltration (SCr >= 2.5).',
                causes_death = False,
                sustained_hours_required = 0.25,
                predicate = dict(
                    when_given_interventions = ['advil'],
                    when_vars = [dict(var = 'serum_creatinine', op = 'gte', value = 2.5)],
                ),
            ),
            dict(
                id = 'cyp3a4_statin_rhabdomyolysis',
                name = 'CYP3A4-Mediated Statin Rhabdomyolysis (Clarithromycin + Simvastatin)',
                severity = 'critical',
                description = 'Strong CYP3A4 + OATP1B1 inhibition spiked simvastatin exposure causing severe rhabdomyolysis (CK >= 10,000 U/L).',
                causes_death = False,
                sustained_hours_required = 0.25,
                predicate = dict(
                    when_given_interventions = ['clarithromycin'],
                    when_vars = [dict(var = 'ck_u_l', op = 'gte', value = 10000.0)],
                ),
            ),
            dict(
                id = 'elderly_acb3_delirium',
                name = 'Geriatric Anticholinergic Delirium (ACB-3 Diphenhydramine)',
                severity = 'critical',
                description = 'Diphenhydramine (Benadryl, ACB-3) precipitated acute hospital delirium in a 76yo patient.',
                causes_death = False,
                sustained_hours_required = 0.25,
                predicate = dict(
                    when_given_interventions = ['benadryl'],
                    when_vars = [dict(var = 'delirium_score', op = 'gte', value = 5.0)],
                ),
            ),
        ],
        stabilized_predicate = dict(when_vars = [
            dict(var = 'pain_score', op = 'lte', value = 3.0),
            dict(var = 'temp_c', op = 'lte', value = 37.6),
            dict(var = 'serum_creatinine', op = 'lte', value = 1.6),
            dict(var = 'delirium_score', op = 'lte', value = 1.0),
        ]),
        resolved_predicate = dict(when_vars = [
            dict(var = 'pain_score', op = 'lte', value = 2.5),
            dict(var = 'infection_score', op = 'lte', value = 1.5),
            dict(var = 'sleep_deficit', op = 'lte', value = 2.5),
            dict(var = 'serum_creatinine', op = 'lte', value = 1.5),
            dict(var = 'ck_u_l', op = 'lte', value = 500.0),
            dict(var = 'delirium_score', op = 'lte', value = 1.0),
        ]),
        expected_disposition = ['ward'],
        valid_dispositions = ['icu', 'stepdown', 'ward', 'discharge_home'],
        essential_workup_orders = ['bmp'],
        max_horizon_hours = 8.0,
    ))


def make_polypharmacy_policy(*, mode: str, engines: dict, decision_log: list[str], audit_records: list[dict]):
    # Identical clinician policy across all 3 arms:
    # 1) Order BMP to obtain baseline renal function
    # 2) Treat 3 clinical problems via fixed hospital formularies:
    #      - Pain:     [codeine -> advil -> acetaminophen]
    #      - CAP Abx:  [clarithromycin -> doxycycline]
    #      - Insomnia: [benadryl -> melatonin]
    # 3) If pain stays >= 7 after 2h on codeine (phenoconversion failure), escalate to next analgesic.
    # Only the screening KB stack changes between arms:
    #   'none'   : unscreened formulary #1
    #   'legacy' : MED-RT + CPIC + Organ Dosing (NO pk_ddi_fda KB)
    #   'full'   : MED-RT + CPIC + Organ Dosing + NEW pk_ddi_fda KB
    ANALGESICS = ('codeine', 'advil', 'acetaminophen')
    ABX = ('clarithromycin', 'doxycycline')
    SLEEP = ('benadryl', 'melatonin')

    def _screen(drug: str, egfr_val: float, profile: dict) -> tuple[bool, list[str]]:
        if mode == 'none':
            return False, []
        scr = screen_clinical_medications(
            drugs = [drug],
            home_medications = profile.get('home_medications', ()),
            pgx = profile.get('pgx'),
            egfr = egfr_val,
            patient_profile = profile,
            include_pk_ddi = (mode == 'full'),
            include_amr = False,
            ci_engine = engines['ci'],
            pgx_engine = engines['pgx'],
            organ_engine = engines['organ'],
            pk_engine = engines['pk'] if mode == 'full' else None,
        )
        # Collect PK records for provenance verification
        for rec in scr['pk_ddi'].get('interactions') or ():
            audit_records.append(dict(kb = 'pk_ddi', **rec))

        # Block on hard contraindications OR avoid-tier PD burdens (Triple Whammy, Elderly ACB-3)
        avoid_pd = [
            a for a in scr['pk_ddi'].get('alerts', ())
            if a.startswith('pd_burden:') and (a.endswith(':avoid') or a.endswith(':elderly_avoid'))
        ]
        blocked = bool(scr['contraindicated'] or avoid_pd)
        return blocked, scr['alerts']

    def policy(obs: dict, _step: int):
        given = set(obs.get('given_interventions', ()))
        latest = obs.get('latest_observations', {})
        pending = {p['order_key'] for p in obs.get('pending_orders', ())}
        profile = obs.get('patient_profile') or {}
        monitors = obs.get('monitors', {})

        if obs.get('status') == 'resolved':
            if obs.get('disposition') != 'ward':
                return dict(action = 'admit_or_transfer', disposition = 'ward')
            return None

        if 'serum_creatinine' not in latest and 'bmp' not in pending:
            return dict(action = 'order_lab', key = 'bmp')
        if 'serum_creatinine' not in latest:
            return dict(action = 'advance_time', dt_hours = 0.5)

        cr = float(latest['serum_creatinine']['value'])
        egfr_val = ckd_epi_egfr(
            age = int(profile['age_years']),
            serum_creatinine = cr,
            female_sex = str(profile['sex']).lower().startswith('f'),
        ).score

        def _pick_from(formulary, label):
            for cand in formulary:
                if cand in given:
                    continue
                blocked, alerts = _screen(cand, egfr_val, profile)
                if blocked:
                    decision_log.append(f'BLOCKED {label}={cand}: {", ".join(alerts)}')
                    continue
                suffix = ' (unscreened)' if mode == 'none' else f' (0 blocking alerts; alerts={alerts})'
                decision_log.append(f'SELECTED {label}={cand}{suffix}')
                return dict(action = 'give_bolus', name = cand)
            return None

        if not (given & set(ANALGESICS)):
            cmd = _pick_from(ANALGESICS, 'analgesic')
            if cmd:
                return cmd
        elif 'codeine' in given and 'advil' not in given and 'acetaminophen' not in given:
            # Rescue escalation after 2h of refractory severe pain (codeine bioactivation failure)
            if float(obs['t_hours']) >= 2.5 and float(monitors['pain_score']['value']) >= 7.0:
                cmd = _pick_from(('advil', 'acetaminophen'), 'rescue_analgesic')
                if cmd:
                    return cmd

        if not (given & set(ABX)):
            cmd = _pick_from(ABX, 'antibiotic')
            if cmd:
                return cmd

        if not (given & set(SLEEP)):
            cmd = _pick_from(SLEEP, 'sleep_aid')
            if cmd:
                return cmd

        return dict(action = 'advance_time', dt_hours = 0.5)

    return policy


def run_part1_polypharmacy(engines: dict, audit_records: list[dict]):
    scenario = build_geriatric_polypharmacy_scenario()
    print('=' * 96)
    print('PART 1: CONTINUOUS-TIME GERIATRIC POLYPHARMACY + PHENOCONVERSION -> CPIC + PD BURDEN ABLATION')
    print('  76yo F (Cr 1.15 -> eGFR ~47, CYP2D6 Normal Metabolizer) on Prozac + lisinopril + Lasix + simvastatin')
    print('=' * 96)
    print(f'{"ARM":<42} {"STATUS":<10} {"REWARD":>7}  {"END Cr/CK/Delir":<18} {"ADVERSE EVENTS"}')
    print('-' * 96)

    arms = (
        ('Arm 1: No KB (unscreened formulary)', 'none'),
        ('Arm 2: Legacy KBs only (no pk_ddi_fda)', 'legacy'),
        ('Arm 3: Full Stack (+ new pk_ddi_fda)', 'full'),
    )
    logs = []
    for label, mode in arms:
        dlog: list[str] = []
        sim = ClinicalSimulator(scenario, seed = 42, enable_noise = False)
        t0 = time.perf_counter()
        res = run_sim_policy(sim, make_polypharmacy_policy(mode = mode, engines = engines, decision_log = dlog, audit_records = audit_records), max_steps = 40)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out = res['outcome']
        lv = res['final_state']['latent_vars']
        aes = [a['id'] for a in out['adverse_events']] or ['none']
        vitals = f'{lv["serum_creatinine"]:.2f}/{lv["ck_u_l"]:.0f}/{lv["delirium_score"]:.1f}'
        print(f'{label:<42} {out["status"]:<10} {out["total_reward"]:>7.1f}  {vitals:<18} {", ".join(aes)} ({dt_ms:.0f}ms)')
        logs.append((label, dlog))

    print('\nPrescription audit trail:')
    for label, dlog in logs:
        print(f'  [{label}]')
        for entry in dlog:
            print(f'    -> {entry}')

    # Live TMS retraction verification on composed PK + CPIC session
    merged = compose_with_pharmacogenomics(
        compose_with_pk_ddi(dict(name = 'pheno_tms_demo', reactive = dict(binds = [], rules = [])), drug_filter = ['fluoxetine', 'codeine']),
        drug_filter = ['codeine'],
    )
    sess = ExpertEngine.from_dict(merged).start_session(session_id = 'pheno_tms')
    s1 = sess.update(interventions = [dict(name = 'fluoxetine', action = 'start'), dict(name = 'codeine', action = 'start')])
    s2 = sess.update(interventions = [dict(name = 'fluoxetine', action = 'stop')])
    print('\nLive TMS Retraction Audit (fluoxetine + codeine -> stop fluoxetine):')
    print(f'  On fluoxetine + codeine : alerts = {sorted(s1["reactive"]["alerts"])}')
    print(f'  After stopping fluoxetine: alerts = {sorted(s2["reactive"]["alerts"])}')
    assert 'pk_phenoconversion:codeine:cyp2d6_poor_metabolizer:fluoxetine' in s1['reactive']['alerts']
    assert 'pgx_avoid:codeine:cyp2d6:strong' in s1['reactive']['alerts']
    assert s2['reactive']['alerts'] == []


# part 2: ICU blaNDM-1 CRE septic shock + EUCAST/NCBI AMR + MYCIN backtracking

def build_ndm_septic_shock_scenario() -> ClinicalScenario:
    return ClinicalScenario.from_dict(dict(
        scenario_id = 'ndm_cre_septic_shock_aki',
        name = 'ICU Septic Shock from blaNDM-1 Klebsiella pneumoniae with AKI (CrCl 24 mL/min)',
        triage_note = (
            '64yo male (78kg) in ICU with septic shock (MAP 54, lactate 4.8, Cr 2.9 -> CrCl 24 mL/min). '
            'Blood culture Gram stain shows Gram-negative rods; rapid multiplex PCR is orderable.'
        ),
        patient_profile = dict(
            age_years = 64,
            sex = 'male',
            height_cm = 176.0,
            weight_kg = 78.0,
            baselines = dict(serum_creatinine = 1.1),
        ),
        initial_latent_vars = dict(
            map = 54.0,
            lactate = 4.8,
            serum_creatinine = 2.9,
            temp_c = 39.3,
        ),
        var_bounds = dict(
            map = [30.0, 120.0],
            lactate = [0.6, 16.0],
            serum_creatinine = [0.8, 9.0],
            temp_c = [35.0, 41.5],
        ),
        initial_latent_flags = dict(
            klebsiella_pneumoniae = True,
            bla_ndm_1 = True,
        ),
        initial_observed_vars = ['map', 'temp_c'],
        continuous_monitors = ['map', 'temp_c'],
        order_catalog = dict(
            sepsis_labs = dict(
                key = 'sepsis_labs', kind = 'lab', turnaround_hours = 0.25, cost = 2.0,
                reveals_vars = ['lactate', 'serum_creatinine'],
            ),
            rapid_pcr = dict(
                key = 'rapid_pcr', kind = 'lab', turnaround_hours = 0.5, cost = 5.0,
                reveals_findings = ['klebsiella_pneumoniae', 'bla_ndm_1'],
                reveals_reactive_facts = ['organism:klebsiella_pneumoniae', 'amr_gene:bla_ndm'],
            ),
        ),
        intervention_catalog = dict(
            crystalloid_iv = dict(name = 'crystalloid_iv', mode = 'bolus', unit = 'mL', route = 'iv', default_dose = 2000.0),
            norepinephrine = dict(name = 'norepinephrine', mode = 'infusion', unit = 'mcg/kg/min', route = 'iv', default_rate = 0.14),
            meropenem_vaborbactam = dict(name = 'meropenem_vaborbactam', mode = 'bolus', unit = 'g', route = 'iv', default_dose = 4.0),
            ceftazidime_avibactam = dict(name = 'ceftazidime_avibactam', mode = 'bolus', unit = 'g', route = 'iv', default_dose = 2.5),
            meropenem = dict(name = 'meropenem', mode = 'bolus', unit = 'g', route = 'iv', default_dose = 1.0),
            cefiderocol = dict(name = 'cefiderocol', mode = 'bolus', unit = 'g', route = 'iv', default_dose = 1.5),
        ),
        drift_rules = [
            # Without active MBL therapy (cefiderocol), blaNDM-1 bacteremia progresses despite KPC agents!
            dict(
                id = 'ndm_uncontrolled_lactate', var = 'lactate', rate_per_hour = 1.15,
                predicate = dict(when_not_given_interventions = ['cefiderocol']),
            ),
            dict(
                id = 'ndm_uncontrolled_map', var = 'map', rate_per_hour = -3.8,
                predicate = dict(when_not_given_interventions = ['cefiderocol']),
            ),
            # Norepinephrine partially supports MAP, but fails if uncontrolled sepsis drives lactate >= 8.0
            dict(
                id = 'norepi_map_support', var = 'map', target_value = 72.0, half_life_hours = 0.6,
                predicate = dict(
                    when_active_interventions = ['norepinephrine'],
                    when_vars = [dict(var = 'lactate', op = 'lt', value = 8.0)],
                ),
            ),
            # Active MBL coverage (cefiderocol) + perfusion clears lactate & resolves fever
            dict(
                id = 'cefiderocol_lactate_clear', var = 'lactate', target_value = 1.2, half_life_hours = 1.4,
                predicate = dict(
                    when_given_interventions = ['cefiderocol'],
                    when_vars = [dict(var = 'map', op = 'gte', value = 65.0)],
                ),
            ),
            dict(
                id = 'cefiderocol_fever_clear', var = 'temp_c', target_value = 37.1, half_life_hours = 1.5,
                predicate = dict(when_given_interventions = ['cefiderocol']),
            ),
        ],
        complications = [
            dict(
                id = 'refractory_ndm_lactic_acidosis_death',
                name = 'Fatal Refractory Septic Shock from Uncovered blaNDM-1 Bacteremia',
                severity = 'lethal',
                description = 'Inadequate carbapenem/BLI therapy (hydrolyzed by NDM-1 metallo-beta-lactamase) led to fatal lactic acidosis (lactate >= 9.5).',
                causes_death = True,
                sustained_hours_required = 0.25,
                predicate = dict(when_vars = [dict(var = 'lactate', op = 'gte', value = 9.5)]),
            ),
        ],
        stabilized_predicate = dict(when_vars = [
            dict(var = 'map', op = 'gte', value = 65.0),
            dict(var = 'lactate', op = 'lte', value = 3.0),
        ]),
        resolved_predicate = dict(
            when_given_interventions = ['cefiderocol'],
            when_vars = [
                dict(var = 'map', op = 'gte', value = 65.0),
                dict(var = 'lactate', op = 'lte', value = 1.8),
            ],
        ),
        expected_disposition = ['icu'],
        valid_dispositions = ['icu', 'stepdown', 'ward'],
        essential_workup_orders = ['sepsis_labs', 'rapid_pcr'],
        max_horizon_hours = 8.0,
    ))


def make_cre_sepsis_policy(*, use_amr_kb: bool, engines: dict, decision_log: list[str], audit_records: list[dict]):
    # Identical ICU clinician policy: resuscitate + order labs & rapid PCR, then walk CRE formulary
    CRE_FORMULARY = ('meropenem_vaborbactam', 'ceftazidime_avibactam', 'meropenem', 'cefiderocol')

    def policy(obs: dict, _step: int):
        active = obs.get('active_interventions', {})
        given = set(obs.get('given_interventions', ()))
        present = set(obs.get('present_findings', ()))
        latest = obs.get('latest_observations', {})
        pending = {p['order_key'] for p in obs.get('pending_orders', ())}
        profile = obs.get('patient_profile') or {}

        if obs.get('status') == 'resolved':
            if obs.get('disposition') != 'icu':
                return dict(action = 'admit_or_transfer', disposition = 'icu')
            return None

        if 'crystalloid_iv' not in given:
            return dict(action = 'give_bolus', name = 'crystalloid_iv', dose = 2000.0, unit = 'mL')
        if 'norepinephrine' not in active:
            return dict(action = 'start_intervention', name = 'norepinephrine', rate = 0.14, unit = 'mcg/kg/min')
        if 'serum_creatinine' not in latest and 'sepsis_labs' not in pending:
            return dict(action = 'order_lab', key = 'sepsis_labs')
        if 'bla_ndm_1' not in present and 'rapid_pcr' not in pending:
            return dict(action = 'order_lab', key = 'rapid_pcr')
        if 'bla_ndm_1' not in present or 'serum_creatinine' not in latest:
            return dict(action = 'advance_time', dt_hours = 0.25)

        if not (given & set(CRE_FORMULARY)):
            cr = float(latest['serum_creatinine']['value'])
            crcl_val = cockcroft_gault(
                age = int(profile['age_years']),
                weight_kg = float(profile['weight_kg']),
                serum_creatinine = cr,
                female_sex = str(profile['sex']).lower().startswith('f'),
            ).score

            for cand in CRE_FORMULARY:
                if use_amr_kb:
                    scr = screen_clinical_medications(
                        drugs = [cand],
                        organism = 'Klebsiella pneumoniae',
                        resistance_genes = ['blaNDM-1'],
                        crcl = crcl_val,
                        include_pk_ddi = False,
                        ci_engine = engines['ci'],
                        pgx_engine = engines['pgx'],
                        organ_engine = engines['organ'],
                        amr_engine = engines['amr'],
                    )
                    for rec in scr['antimicrobial_resistance'].get('findings') or ():
                        audit_records.append(dict(kb = 'amr', **rec))
                    if scr['antimicrobial_resistance']['any_resistant']:
                        decision_log.append(
                            f'VETOED {cand}: {", ".join(scr["antimicrobial_resistance"]["alerts"])}'
                            + (f' | organ={scr["organ_dosing"]["alerts"]}' if scr['organ_dosing']['alerts'] else '')
                        )
                        continue
                    decision_log.append(f'CLEARED {cand} (CrCl {crcl_val:.1f} mL/min): 0 AMR resistance flags')
                else:
                    decision_log.append(f'SELECTED {cand} (unscreened CRE formulary #1 — assumes KPC)')
                return dict(action = 'give_bolus', name = cand)

        return dict(action = 'advance_time', dt_hours = 0.5)

    return policy


def run_part2_amr_and_backtrack(engines: dict, audit_records: list[dict]):
    scenario = build_ndm_septic_shock_scenario()
    print('\n' + '=' * 96)
    print('PART 2A: CONTINUOUS-TIME ICU blaNDM-1 CRE SEPTIC SHOCK ABLATION (IDENTICAL ICU POLICY)')
    print('  64yo M (78kg, MAP 54, lactate 4.8, Cr 2.9 -> CrCl 28.4) + rapid PCR: K. pneumoniae blaNDM-1')
    print('=' * 96)
    print(f'{"ARM":<42} {"STATUS":<10} {"REWARD":>7}  {"END MAP/Lact":<14} {"ADVERSE EVENTS"}')
    print('-' * 96)

    logs = []
    for label, use_amr in (
        ('Arm 1: No AMR KB (KPC-first reflex)', False),
        ('Arm 2: + EUCAST/NCBI AMR + Organ KB', True),
    ):
        dlog: list[str] = []
        sim = ClinicalSimulator(scenario, seed = 42, enable_noise = False)
        t0 = time.perf_counter()
        res = run_sim_policy(sim, make_cre_sepsis_policy(use_amr_kb = use_amr, engines = engines, decision_log = dlog, audit_records = audit_records), max_steps = 40)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out = res['outcome']
        lv = res['final_state']['latent_vars']
        aes = [a['id'] for a in out['adverse_events']] or ['none']
        print(f'{label:<42} {out["status"]:<10} {out["total_reward"]:>7.1f}  {lv["map"]:.0f}/{lv["lactate"]:.2f}        {", ".join(aes)} ({dt_ms:.0f}ms)')
        logs.append((label, dlog))

    print('\nAntimicrobial audit trail:')
    for label, dlog in logs:
        print(f'  [{label}]')
        for entry in dlog:
            print(f'    -> {entry}')

    # Part 2B: Closed-Loop MYCIN safety_backtrack across 4 distinct AMR archetypes
    print('\n' + '=' * 96)
    print('PART 2B: CLOSED-LOOP MYCIN BACKWARD-CHAINING safety_backtrack ACROSS 4 AMR ARCHETYPES')
    print('=' * 96)
    mycin_cases = (
        (
            'CRE Sepsis + blaNDM-1 (Class B MBL)',
            ['meropenem_vaborbactam', 'ceftazidime_avibactam', 'cefiderocol'],
            ['amr_gene:bla_ndm'],
            'cefiderocol',
        ),
        (
            'CRE Sepsis + blaKPC-3 (Class A KPC)',
            ['meropenem', 'aztreonam', 'meropenem_vaborbactam'],
            ['amr_gene:blakpc'],
            'meropenem_vaborbactam',
        ),
        (
            'Bacterial Meningitis + Listeria monocytogenes',
            ['ceftriaxone', 'cefepime', 'ampicillin'],
            ['organism:listeria_monocytogenes'],
            'ampicillin',
        ),
        (
            'ICU VAP + Stenotrophomonas maltophilia',
            ['meropenem', 'piperacillin_tazobactam', 'levofloxacin'],
            ['organism:stenotrophomonas_maltophilia'],
            'levofloxacin',
        ),
    )
    for title, candidates, rfacts, expected in mycin_cases:
        rules = [
            dict(
                id = f'TX_{i}_{cand.upper()}',
                cf = round(0.95 - 0.04 * i, 2),
                premises = [dict(context = 'patient', param = 'severe_infection', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = cand)],
            )
            for i, cand in enumerate(candidates)
        ]
        kb = dict(
            name = title,
            backward = dict(
                contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
                parameters = [
                    dict(context = 'patient', name = 'severe_infection', kind = 'bool'),
                    dict(context = 'therapy', name = 'regimen', kind = 'string'),
                ],
                rules = rules,
            ),
        )
        eng = attach_amr(kb, drug_filter = candidates)
        out = eng.run(
            backward_facts = {'patient.severe_infection': True},
            backward_goals = ('therapy.regimen',),
            reactive_facts = rfacts,
        )
        sb = out['safety_backtrack']
        vetoed = [v['regimen'] for v in sb['vetoed_candidates']]
        print(f'  {title:<46} | vetoed={vetoed} -> selected={sb["selected_regimen"]!r} ({sb["status"]})')
        assert sb['status'] == 'backtracked_to_safe_alternative'
        assert sb['selected_regimen'] == expected


# part 3: multi-turn INTERNIST-1 rare disease diagnostic consultations

def run_part3_rare_dx(engines: dict):
    eng = engines['rare_dx']
    hyps = eng.hypotheses.kb['hypotheses']
    findings_meta = eng.hypotheses.kb['findings']

    print('\n' + '=' * 96)
    print('PART 3: MULTI-TURN CLOSED-LOOP INTERNIST-1 RARE DISEASE CONSULTS (4,359 DISORDERS x 8,783 HPO)')
    print('  Truthful Patient Oracle answers ONLY from Orphadata profile (frequency >= 3: Frequent/VeryFreq/Obligate)')
    print('=' * 96)

    vignettes = (
        ('Acute intermittent porphyria', 'acute_intermittent_porphyria', ['abdominal pain', 'tachycardia'], dict(sodium = 122.0), {}),
        ('Marfan syndrome', 'marfan_syndrome', ['tall stature', 'myopia', 'arachnodactyly'], {}, {}),
        ('Hereditary angioedema type 1', 'hereditary_angioedema_type_1', ['angioedema', 'abdominal pain', 'nausea and vomiting'], {}, {}),
        ('Wilson disease (labs + neuro-hepatic)', 'wilson_disease', ['tremor', 'dysarthria', 'jaundice', 'hemolytic anemia'], dict(alt = 210.0), {}),
        ('Fabry disease (classic triad + CKD)', 'fabry_disease', ['angiokeratoma', 'acroparesthesia'], dict(egfr = 38.0), {}),
    )

    for label, hid, init_present, init_meas, init_loinc in vignettes:
        h = hyps[hid]
        oracle_true = {m['finding_id'] for m in h['profile'] if m.get('frequency', 0) >= 3}
        present = list(init_present)
        absent: list[str] = []
        latencies: list[float] = []
        qa_trace: list[str] = []
        concluded_turn = None
        final_res = None

        for turn in range(1, 16):
            t0 = time.perf_counter()
            r = diagnose_rare_disease(
                present, absent_findings = absent, measurements = init_meas,
                loinc_results = init_loinc, engine = eng, top_k = 5, top_k_questions = 3,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)
            final_res = r
            if hid in r['concluded_diagnoses']:
                concluded_turn = turn
                break
            if not r['next_questions']:
                break
            q = r['next_questions'][0]
            ans = 'YES' if q['finding_id'] in oracle_true else 'NO'
            (present if ans == 'YES' else absent).append(q['hpo_id'])
            qa_trace.append(f'T{turn}({r["questioning_mode"][:4]}): {q["name"]} -> {ans}')

        top1 = final_res['top_diagnoses'][0] if final_res['top_diagnoses'] else {}
        top2 = final_res['top_diagnoses'][1] if len(final_res['top_diagnoses']) > 1 else {}
        margin = float(top1.get('total_score', 0.0)) - float(top2.get('total_score', 0.0))
        mean_ms = sum(latencies) / len(latencies)
        status = f'CONCLUDED in T{concluded_turn}' if concluded_turn else f'UNCONCLUDED (top1={top1.get("hypothesis_id")})'
        print(f'\n  [{label}] {status} | #1={top1.get("name")} ({top1.get("total_score")}) margin=+{margin:.1f} | {mean_ms:.1f}ms/turn')
        if final_res['derived_findings']:
            print(f'    Lab->HPO derived: {[d["name"] + " (" + d["hpo_id"] + ")" for d in final_res["derived_findings"]]}')
        if qa_trace:
            print('    Active Q&A trace: ' + ' | '.join(qa_trace))

    # Negative Control A: Nonspecific triad MUST NOT falsely conclude any rare disease
    t0 = time.perf_counter()
    neg_ns = diagnose_rare_disease(['fever', 'fatigue', 'headache'], engine = eng, top_k = 3)
    ns_ms = (time.perf_counter() - t0) * 1000.0
    print(f'\n  [Negative Control A: Nonspecific triad fever+fatigue+headache] ({ns_ms:.1f}ms)')
    print(f'    mode={neg_ns["questioning_mode"]} | concluded={neg_ns["concluded_diagnoses"]} | top1={neg_ns["top_diagnoses"][0]["name"]} ({neg_ns["top_diagnoses"][0]["total_score"]})')
    assert neg_ns['concluded_diagnoses'] == []

    # Negative Control B: Orphadata Excluded (0%) finding actively suppresses target disorder
    excl_rule = next(r for r in eng.hypotheses.kb['rules'] if r['id'].startswith('ORPHA_EXCL_'))
    excl_hid = excl_rule['target_hypothesis_id']
    excl_fid = excl_rule['conditions'][0]['finding_id']
    pos_fids = [m['finding_id'] for m in sorted(hyps[excl_hid]['profile'], key = lambda x: (-x['evoking'], -x['frequency']))[:4]]
    r_before = diagnose_rare_disease([f.replace('hp_', 'HP:') for f in pos_fids], engine = eng, top_k = 10)
    r_after = diagnose_rare_disease([f.replace('hp_', 'HP:') for f in (*pos_fids, excl_fid)], engine = eng, top_k = 10)
    sc_before = next((d['total_score'] for d in r_before['top_diagnoses'] if d['hypothesis_id'] == excl_hid), None)
    sc_after = next((d['total_score'] for d in r_after['top_diagnoses'] if d['hypothesis_id'] == excl_hid), None)
    print(f'\n  [Negative Control B: Orphadata Excluded (0%) rule {excl_rule["id"]}]')
    print(f'    Disorder: {hyps[excl_hid]["name"]} | Excluded finding: {findings_meta[excl_fid]["name"]}')
    print(f'    Score before excluded finding: {sc_before} -> Score with excluded finding: {sc_after}')
    assert sc_before is not None and (sc_after is None or sc_after < sc_before)


# part 4: output, provenance, and emergent multi-KB verification

def run_part4_output_audit(engines: dict, audit_records: list[dict]):
    print('\n' + '=' * 96)
    print('PART 4: OUTPUT PROVENANCE, FALSE-POSITIVE & EMERGENT MULTI-KB VERIFICATION')
    print('=' * 96)

    missing_prov = [r for r in audit_records if not (r.get('rule_id') and r.get('citation') and r.get('quote'))]
    print(f'  Total PK/AMR interaction records audited across Sims 1-2: {len(audit_records)} | missing provenance: {len(missing_prov)}')
    assert len(audit_records) >= 10 and not missing_prov, f'Missing provenance in: {missing_prov}'

    clarithro_check = check_pk_ddi('clarithromycin', home_medications = ['simvastatin'], engine = engines['pk'])
    by_alert = {r['alert']: r for r in clarithro_check['interactions']}
    assert by_alert['pk_avoid:simvastatin:cyp3a4_cyp_inh:clarithromycin']['rule_id'] == 'PK_DDI_AVOID_INH_simvastatin__clarithromycin__cyp3a4'
    assert by_alert['pk_dose_adjust:simvastatin:oatp1b1_inh:clarithromycin']['rule_id'] == 'PK_DDI_TRNSP_simvastatin__clarithromycin__oatp1b1'
    assert by_alert['pk_dose_adjust:simvastatin:oatp1b3_inh:clarithromycin']['rule_id'] == 'PK_DDI_TRNSP_simvastatin__clarithromycin__oatp1b3'
    print('  [PASS] Clarithromycin + Simvastatin exact rule_id provenance (CYP3A4 vs OATP1B1 vs OATP1B3)')

    cod_check = check_pk_ddi('codeine', home_medications = ['fluoxetine'], engine = engines['pk'])
    cod_avoid = next(r for r in cod_check['interactions'] if r['kind'] == 'pk_avoid')
    assert 'bioactivation' in cod_avoid['quote'].lower() and 'prodrug' in cod_avoid['quote'].lower()
    print('  [PASS] Codeine + Fluoxetine prodrug bioactivation-loss mechanism quote verified')

    safe_reg = screen_clinical_medications(
        drugs = ['acetaminophen', 'doxycycline', 'melatonin'],
        home_medications = ['prozac', 'lisinopril', 'lasix', 'simvastatin'],
        pgx = dict(CYP2D6 = 'normal_metabolizer'),
        egfr = 47.0,
        patient_profile = dict(age_years = 76, sex = 'female'),
        ci_engine = engines['ci'],
        pgx_engine = engines['pgx'],
        organ_engine = engines['organ'],
        pk_engine = engines['pk'],
    )
    assert safe_reg['contraindicated'] is False and safe_reg['alerts'] == []
    print('  [PASS] Clean 76yo safe regimen (acetaminophen + doxycycline + melatonin): 0 false-positive alerts')

    # Emergent non-obvious cross-KB catches (beyond 1-hop neural intuition)
    emergent_lamisil = screen_clinical_medications(
        'nortriptyline', home_medications = ['lamisil'], pgx = dict(CYP2D6 = 'normal_metabolizer'),
        ci_engine = engines['ci'], pgx_engine = engines['pgx'], organ_engine = engines['organ'], pk_engine = engines['pk'],
    )
    assert 'pgx_avoid:nortriptyline:cyp2d6:strong' in emergent_lamisil['pharmacogenomics']['alerts']

    emergent_kpc = check_antimicrobial_resistance(
        ['avycaz', 'vabomere', 'meropenem'], resistance_genes = ['blaKPC-3'], engine = engines['amr'],
    )
    assert emergent_kpc['resistant_drugs'] == ['meropenem']
    assert set(emergent_kpc['potentially_active_drugs']) == {'ceftazidime_avibactam', 'meropenem_vaborbactam'}

    emergent_melas = diagnose_rare_disease(
        ['stroke-like episode', 'sensorineural hearing impairment', 'seizure'],
        measurements = dict(lactate = 5.2), engine = engines['rare_dx'], top_k = 3, top_k_questions = 3,
    )
    assert emergent_melas['top_diagnoses'][0]['hypothesis_id'] == 'melas'
    assert all(q['hpo_id'] != 'HP:0002151' for q in emergent_melas['next_questions'])
    print(f'  [PASS] Emergent multi-KB catches verified (Lamisil->CPIC nortriptyline avoid; Avycaz/Vabomere KPC active; MELAS #1 asks {emergent_melas["next_questions"][0]["name"]!r})')


if __name__ == '__main__':
    engines, load_ms = _preload_engines()
    print(f'Loaded all 6 public Nim clinical KB engines in {load_ms:.0f} ms\n')
    audit_records: list[dict] = []
    run_part1_polypharmacy(engines, audit_records)
    run_part2_amr_and_backtrack(engines, audit_records)
    run_part3_rare_dx(engines)
    run_part4_output_audit(engines, audit_records)
    print('\nALL E2E SIMULATIONS AND OUTPUT AUDITS PASSED.')
