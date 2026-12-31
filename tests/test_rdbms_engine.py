import time
import uuid

import psycopg
import pytest

from clinical_calculator_tooluse import (
    POSTGRES_DIALECT,
    BackwardEngine,
    DBAPIAdapter,
    ExpertEngine,
    HypothesisEngine,
    PostgreSQLAdapter,
    RDBMSCore,
    ReactiveEngine,
    SQLDialect,
    attach_clinical_safety,
    build_acid_base_aki_kb,
    build_ades_engine,
    build_amr_engine,
    build_antimicrobial_kb,
    build_contraindications_engine,
    build_icu_multiorgan_engine,
    build_organ_dosing_engine,
    build_pharmacogenomics_engine,
    build_pk_ddi_engine,
    build_rare_dx_engine,
    build_reasoning_trace,
    check_pharmacogenomics,
    diagnose_rare_disease,
    format_reasoning_trace,
    get_default_engine_backend,
    register_engine_backend,
    screen_clinical_medications,
    use_engine_backend,
)
from clinical_calculator_tooluse.expert_engine import reactive_cond, reactive_rule
from clinical_calculator_tooluse.rdbms_engine import _schema_ddl, _translate_qmark_sql


def _regimen_choice_kb(name: str, flag: str, regimens: tuple[str, ...]) -> dict:
    return dict(
        name = name,
        backward = dict(
            contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
            parameters = [
                dict(context = 'patient', name = flag, kind = 'bool'),
                dict(context = 'therapy', name = 'regimen', kind = 'string'),
            ],
            rules = [
                dict(
                    id = f'TX_{i}_{reg.upper()}',
                    cf = round(0.95 - 0.04 * i, 2),
                    premises = [dict(context = 'patient', param = flag, op = '==', value = True)],
                    conclusions = [dict(context = 'therapy', param = 'regimen', value = reg)],
                )
                for i, reg in enumerate(regimens)
            ],
        ),
    )


def test_rdbms_dialect_translation_custom_adapter_and_persistence():
    # Dialect placeholder translation preserves literals, escapes %, and converts ? -> %s
    sql = "SELECT * FROM r_rules WHERE rule_id = ? AND quote != 'why?' AND rule_id LIKE 'R_%' AND salience >= ?"
    assert _translate_qmark_sql(sql, 'qmark') == sql
    assert _translate_qmark_sql(sql, POSTGRES_DIALECT.paramstyle) == (
        "SELECT * FROM r_rules WHERE rule_id = %s AND quote != 'why?' AND rule_id LIKE 'R_%%' AND salience >= %s"
    )

    # Generic DBAPIAdapter works with any PEP 249 PostgreSQL connection + custom SQLDialect
    custom_schema = f'es_custom_{uuid.uuid4().hex[:10]}'
    raw_conn = psycopg.connect('dbname=postgres')
    try:
        with raw_conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{custom_schema}"')
            cur.execute(f'SET search_path TO "{custom_schema}", public')
        raw_conn.commit()
        custom_adapter = DBAPIAdapter(
            raw_conn,
            dialect = SQLDialect(name = 'custom_dbapi_pg', paramstyle = 'format', float_type = 'DOUBLE PRECISION'),
            owns_connection = False,
            identifier = custom_schema,
        )
        custom_core = RDBMSCore(custom_adapter)
        register_engine_backend('custom_dbapi_test', lambda: custom_core)

        eng_custom = ExpertEngine(
            backward_kb = build_antimicrobial_kb(),
            hypothesis_kb = build_acid_base_aki_kb(),
            reactive_spec = dict(rules = [
                reactive_rule('R_ALERT', salience = 20, conditions = [reactive_cond('hypothesis:diabetic_ketoacidosis')], alerts = ['dka_protocol']),
            ]),
            backend = 'custom_dbapi_test',
        )
        assert eng_custom.backend_name == 'custom_dbapi_pg'
        assert eng_custom.rdbms is custom_core
        out = eng_custom.run(
            present = ['polyuria_polydipsia', 'kussmaul_respirations', 'serum_ketones_positive'],
            measurements = dict(serum_sodium = 130., serum_chloride = 92., serum_bicarbonate = 10., serum_glucose = 450.),
        )
        assert 'dka_protocol' in out['reactive']['alerts']
        counts = custom_core.table_counts()
        assert counts['b_rules'] == 23 and counts['h_hypotheses'] == 4 and counts['r_rules'] == 1
        assert counts['es_trace_runs'] >= 2 and counts['es_trace_steps'] > 0
    finally:
        raw_conn.rollback()
        with raw_conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{custom_schema}" CASCADE')
        raw_conn.commit()
        raw_conn.close()

    # Persistent schema-scoped PostgreSQL URI deduplicates compiled KBs across reconnects & isolates sessions
    persist_schema = f'es_persist_{uuid.uuid4().hex[:10]}'
    uri = f'postgresql:///postgres?schema={persist_schema}'
    eng1 = build_icu_multiorgan_engine(backend = uri)
    rdbms_reopen = None
    try:
        assert eng1.backend_name == 'postgresql'
        c1 = eng1.rdbms.table_counts()
        assert c1['b_kbs'] == 1 and c1['h_kbs'] == 1 and c1['r_kbs'] == 1
        assert c1['b_rules'] == 27 and c1['h_rules'] == 38 and c1['r_rules'] == 12

        # Reconnect to the same PostgreSQL schema: compiled KBs are deduplicated by kb_fingerprint (zero duplicate rule rows)
        rdbms_reopen = RDBMSCore(PostgreSQLAdapter('dbname=postgres', schema = persist_schema))
        eng2 = build_icu_multiorgan_engine(backend = rdbms_reopen)
        c2 = rdbms_reopen.table_counts()
        assert c2['b_kbs'] == 1 and c2['h_kbs'] == 1 and c2['r_kbs'] == 1
        assert c2['r_sessions'] == 2  # distinct session handles sharing the same compiled r_kbs
        # Session working memories stay isolated
        s_a = eng1.reactive.assert_fact('blood_cultures_drawn')
        s_b = eng2.reactive.state()
        assert 'blood_cultures_drawn' in s_a['facts']
        assert 'blood_cultures_drawn' not in s_b['facts']
    finally:
        if rdbms_reopen is not None:
            rdbms_reopen.close()
        eng1.rdbms.adapter.drop_schema()
        eng1.rdbms.close()


def test_seamless_backend_swapping_and_nim_postgresql_parity():
    assert get_default_engine_backend() == 'nim'

    # 1. Context-manager swap + exception safety + cache separation
    with use_engine_backend('postgresql'):
        assert get_default_engine_backend() == 'postgresql'
        b_sql = BackwardEngine(build_antimicrobial_kb())
        h_sql = HypothesisEngine(build_acid_base_aki_kb())
        r_sql = ReactiveEngine(dict(rules = [
            reactive_rule('R1', salience = 10, conditions = [reactive_cond('a')], assert_facts = ['b'], alerts = ['al_b']),
        ]))
        assert b_sql.backend_name == 'postgresql' and h_sql.backend_name == 'postgresql' and r_sql.backend_name == 'postgresql'
        assert b_sql.rdbms is not None and h_sql.rdbms is not None and r_sql.rdbms is not None

        with pytest.raises(RuntimeError):
            with use_engine_backend('nim'):
                assert get_default_engine_backend() == 'nim'
                raise RuntimeError('rollback test')
        assert get_default_engine_backend() == 'postgresql'
        b_sql.rdbms.close()
        h_sql.rdbms.close()
        r_sql.rdbms.close()

    assert get_default_engine_backend() == 'nim'

    # 2. One-line .with_backend() swap & exact Nim vs PostgreSQL output parity across all 3 sub-engines
    icu_nim = build_icu_multiorgan_engine(backend = 'nim')
    icu_sql = icu_nim.with_backend('postgresql')
    try:
        assert icu_nim.backend_name == 'nim' and icu_nim.rdbms is None
        assert icu_sql.backend_name == 'postgresql' and icu_sql.rdbms is not None

        case_kwargs = dict(
            calculators = dict(fena = dict(serum_sodium = 132, serum_creatinine = 2.6, urine_sodium = 12, urine_creatinine = 190)),
            present = [
                'acute_dyspnea', 'altered_mental_status', 'oliguria', 'suspected_infection',
                'serum_ketones_positive', 'polyuria_polydipsia', 'd_dimer_elevated', 'ascites', 'jaundice', 'asterixis',
            ],
            absent = [
                'schistocytes_smear', 'normal_coags_pt_ptt', 'rv_strain_echo', 'low_ef_echo',
                'jvd_pulm_rales', 'unilateral_leg_swelling', 'toxic_ingestion_hx', 'muddy_brown_casts',
            ],
            measurements = dict(
                temperature_c = 38.9, heart_rate = 124., resp_rate = 28., systolic_bp = 82., diastolic_bp = 48., wbc_k = 18.2,
                platelets_k = 64., inr = 2.3, serum_sodium = 132., serum_chloride = 90., serum_bicarbonate = 10.,
                serum_glucose = 470., bun = 42., measured_osm = 307., pco2 = 29., lactate = 5.2,
                serum_creatinine = 2.6, baseline_creatinine = 1.1, weight_kg = 78., potassium = 2.9,
            ),
            reactive_facts = ['blood_cultures_drawn'],
        )
        out_nim = icu_nim.run(**case_kwargs)
        out_sql = icu_sql.run(**case_kwargs)

        # Exact parity on calculators, hypotheses, derived findings, computed metrics, reactive alerts/outputs/rules
        assert out_sql['calculators'] == out_nim['calculators']
        assert out_sql['hypotheses']['concluded_hypotheses'] == out_nim['hypotheses']['concluded_hypotheses']
        assert out_sql['hypotheses']['derived_findings'] == out_nim['hypotheses']['derived_findings']
        assert out_sql['hypotheses']['computed_metrics'] == out_nim['hypotheses']['computed_metrics']
        assert out_sql['hypotheses']['questioning_mode'] == out_nim['hypotheses']['questioning_mode']
        assert out_sql['hypotheses']['next_questions'] == out_nim['hypotheses']['next_questions']
        assert out_sql['reactive']['alerts'] == out_nim['reactive']['alerts']
        assert out_sql['reactive']['outputs'] == out_nim['reactive']['outputs']
        assert out_sql['reactive']['active_rules'] == out_nim['reactive']['active_rules']
        assert out_sql['reactive']['derived_facts'] == out_nim['reactive']['derived_facts']
        assert out_sql['reactive']['derived_measurements'] == out_nim['reactive']['derived_measurements']

        # Backward consult parity (MRSA + MBL/KPC + blocked_goals)
        gnr_chart = {
            'patient.severe_betalactam_allergy': True, 'patient.age': 68, 'patient.neutropenic': True,
            'patient.icu_stay': True, 'patient.prior_carbapenem': True, 'culture.source': 'ventilator_pneumonia',
            'organism.gram': 'neg', 'organism.morphology': 'rod', 'organism.aerobicity': 'aerobic',
            'labs.egfr': 19., 'labs.qtc_ms': 524, 'culture.kpc_or_mbl_pos': 'mbl',
        }
        b_nim = icu_nim.backward.consult(gnr_chart, goals = ['organism.identity', 'therapy.regimen'])
        b_sql = icu_sql.backward.consult(gnr_chart, goals = ['organism.identity', 'therapy.regimen'])
        assert b_sql == b_nim

        # Live night-float TMS parity
        for upd in (
            dict(assert_facts = ['broad_abx_ordered'], measurements = dict(potassium = 3.6, pco2 = 23.)),
            dict(assert_facts = ['pulmonary_edema'], measurements = dict(platelets_k = 44.)),
            dict(measurements = dict(potassium = 3.1)),
            dict(retract_facts = ['pulmonary_edema'], measurements = dict(potassium = 3.5, platelets_k = 58.)),
        ):
            rn = icu_nim.reactive.update(**upd)
            rs = icu_sql.reactive.update(**upd)
            assert rs['alerts'] == rn['alerts']
            assert rs['outputs'] == rn['outputs']
            assert rs['active_rules'] == rn['active_rules']
            assert rs['derived_facts'] == rn['derived_facts']

        # Reasoning trace on ICU Multi-Organ Consult verifies hypothesis 6-hop chain + bind & NCC SQL lineage
        trace_icu = icu_sql.explain_trace(out_sql, title = 'ICU Multi-Organ Consult', format_text = False)
        assert trace_icu['backend'] == 'postgresql'
        assert set(trace_icu['rdbms_run_ids']) == {'backward', 'hypothesis', 'reactive'}
        assert trace_icu['hypothesis_trace']['max_hop'] == 6
        assert [c['hypothesis_id'] for c in trace_icu['hypothesis_trace']['concluded_hypotheses']] == [
            'septic_shock_dic', 'diabetic_ketoacidosis', 'decompensated_cirrhosis', 'prerenal_aki',
        ]

        # Verify SQL recursive CTE traces reactive bind winters_excess back to pco2 + serum_bicarbonate
        r_run_id = icu_sql.rdbms.list_runs('reactive')[-1]['run_id']
        airway_lineage = icu_sql.rdbms.trace_lineage(r_run_id, 'alert:impending_respiratory_fatigue_prepare_airway')
        airway_srcs = {e['src_fact'] for e in airway_lineage}
        assert {'pco2', 'serum_bicarbonate', 'winters_high', 'winters_excess'} <= airway_srcs

        # Verify NCC missing key appears in sepsis 1-hour bundle causal proof
        bundle_lineage = icu_sql.rdbms.trace_lineage(r_run_id, 'alert:sepsis_1hr_bundle_incomplete')
        assert any(e['src_fact'] == 'ncc_missing:broad_abx_ordered' for e in bundle_lineage)

        trace_text = format_reasoning_trace(trace_icu)
        assert '[Hypothesis Scoring (INTERNIST-1)]' in trace_text
        assert '[Reactive Rete/TMS]' in trace_text
        assert 'DX_SEPSIS_DIC' in trace_text
        assert 'SAF_DKA_HOLD_INSULIN_LOW_K' in trace_text
        assert 'SAF_RESP_FATIGUE' in trace_text
    finally:
        icu_sql.rdbms.close()


def test_complex_multikb_icu_transplant_cirrhosis_case_on_postgresql_with_reasoning_traces():
    """
    End-to-end execution of the complex tertiary-ICU renal-transplant + NASH cirrhosis patient case
    from test_public_kbs.py completely on a PostgreSQL RDBMS engine, verifying all 7 public KBs,
    closed-loop MYCIN safety backtracking, live 3-turn TMS retraction, and full SQL-backed
    expert system reasoning traces (with recursive-CTE causal proof chains).
    """
    shared_rdbms = RDBMSCore(PostgreSQLAdapter(ephemeral = True))

    def _orders(action: str, *meds: str) -> list[dict[str, str]]:
        return [dict(name = m, action = action) for m in meds]

    profile = dict(
        age_years = 69, sex = 'female', weight_kg = 52.0, height_cm = 160.0,
        comorbidities = ['cirrhosis'], ascites = 'moderate', encephalopathy = 'none',
        home_medications = ['prograf', 'plavix', 'prilosec', 'zocor', 'lamisil', 'glucophage', 'lisinopril', 'lasix', 'zoloft'],
        pgx = dict(CYP2D6 = 'ultrarapid_metabolizer', CYP2C19 = 'normal_metabolizer', SLCO1B1 = 'decreased_function'),
    )
    crisis_meas = dict(
        serum_creatinine = 1.65, lactate = 5.4, ck = 4100.0, potassium = 5.9,
        bilirubin = 2.4, albumin = 3.1, inr = 1.8, alt = 135.0,
    )

    try:
        # Stage 1: Unified 6-KB admission reconciliation completely swapped onto PostgreSQL via use_engine_backend
        with use_engine_backend(shared_rdbms):
            engines = dict(
                ci_engine = build_contraindications_engine(),
                ade_engine = build_ades_engine(),
                pgx_engine = build_pharmacogenomics_engine(),
                organ_engine = build_organ_dosing_engine(),
                pk_engine = build_pk_ddi_engine(),
                amr_engine = build_amr_engine(),
            )
            assert all(eng.backend_name == 'postgresql' and eng.rdbms is shared_rdbms for eng in engines.values())

            scr = screen_clinical_medications(
                drugs = ['codeine', 'advil', 'xarelto', 'arixtra', 'benadryl', 'clarithromycin'],
                home_medications = profile['home_medications'],
                pgx = profile['pgx'],
                patient_profile = profile,
                measurements = crisis_meas,
                **engines,
            )
            assert scr['contraindicated'] is True
            assert {
                'hepatic_avoid:rivaroxaban:child_pugh_b_c:avoid',
                'hepatic_avoid:metformin:hepatic_impairment:avoid',
                'renal_avoid:fondaparinux:crcl_lt_30:avoid',
                'renal_dose_adjust:metformin:egfr_30_44:max_dose_cap',
                'iatrogenic_ade:metformin:bw:lactic_acidosis',
                'iatrogenic_ade:simvastatin:wp:rhabdomyolysis',
                'iatrogenic_ade:lisinopril:wp:hyperkalemia',
                'iatrogenic_ade:tacrolimus:wp:acute_kidney_injury',
                'pgx_avoid:simvastatin:slco1b1:strong',
                'pk_phenoconversion:codeine:cyp2d6_poor_metabolizer:terbinafine',
                'pgx_avoid:codeine:cyp2d6:strong',
                'pd_burden:triple_whammy_aki:renal:avoid',
                'pd_burden:ibuprofen:nephrotoxin_stack:tacrolimus',
                'pd_burden:diphenhydramine:anticholinergic_acb3:elderly_avoid',
                'pd_burden:fondaparinux:dup_dual_anticoagulation:rivaroxaban',
                'pk_avoid:tacrolimus:cyp3a4_cyp_inh:clarithromycin',
                'pk_avoid:simvastatin:cyp3a4_cyp_inh:clarithromycin',
                'pk_dose_adjust:simvastatin:oatp1b1_inh:clarithromycin',
            } <= set(scr['alerts'])
            assert [r['rule_id'] for r in scr['pharmacogenomics']['recommendations'] if r['drug'] == 'codeine'] == [
                'CPIC_AVOID_codeine__cyp2d6_poor_metabolizer'
            ]
            assert not check_pharmacogenomics('crestor', pgx = profile['pgx'], engine = engines['pgx_engine'])['actionable']

            # Stage 1 multi-KB reasoning trace
            scr_trace = build_reasoning_trace(scr, title = 'Stage 1: 6-KB Admission Reconciliation')
            scr_text = format_reasoning_trace(scr_trace, max_alerts = 8)
            assert '[Multi-KB Medication Screening]' in scr_text
            assert 'CPIC_AVOID_codeine__cyp2d6_poor_metabolizer' in scr_text

        # Stage 2A: CRE blaNDM-1 + blaCTX-M-15 MYCIN safety backtrack on PostgreSQL
        cre_cands = ('meropenem_vaborbactam', 'ceftazidime_avibactam', 'aztreonam', 'piperacillin_tazobactam', 'cefiderocol')
        cre_eng = attach_clinical_safety(
            _regimen_choice_kb('ICU CRE Bacteremia', 'cre_sepsis', cre_cands),
            drug_filter = list(cre_cands),
            backend = shared_rdbms,
        )
        out_cre = cre_eng.run(
            backward_facts = {'patient.cre_sepsis': True}, backward_goals = ('therapy.regimen',),
            reactive_facts = ['organism:klebsiella_pneumoniae', 'amr_gene:blaNDM-1', 'amr_gene:blaCTX-M-15', 'condition:bacteremia'],
        )
        sb_cre = out_cre['safety_backtrack']
        assert sb_cre['selected_regimen'] == 'cefiderocol'
        assert [v['regimen'] for v in sb_cre['vetoed_candidates']] == list(cre_cands[:-1])
        # Verify Veto #4 (piperacillin_tazobactam) carries BOTH distinct MERINO ESBL + MBL citations
        tzp_veto = sb_cre['vetoed_candidates'][3]
        tzp_cites = {d['citation'] for d in tzp_veto['veto_details']}
        assert len(tzp_cites) == 2
        assert any('MERINO' in c for c in tzp_cites) and any('MBL' in c for c in tzp_cites)

        cre_trace_text = cre_eng.explain_trace(out_cre, title = 'Stage 2A: CRE blaNDM-1 + blaCTX-M-15 Backtrack')
        assert '[Backward Chaining (MYCIN)]' in cre_trace_text
        assert '[Safety Backtracking]' in cre_trace_text
        assert 'AMR_NCBI_FAM_blandm' in cre_trace_text and 'AMR_NCBI_FAM_bla_ctx_m' in cre_trace_text
        assert 'selected=cefiderocol' in cre_trace_text

        # Stage 2B: 3-KB MRSA pneumonia MYCIN safety backtrack on home Zoloft
        mrsa_cands = ('cefazolin', 'daptomycin', 'linezolid', 'ceftaroline')
        mrsa_eng = attach_clinical_safety(
            _regimen_choice_kb('ICU MRSA Pneumonia', 'mrsa_pna', mrsa_cands),
            drug_filter = [*mrsa_cands, 'sertraline'],
            backend = shared_rdbms,
        )
        out_mrsa = mrsa_eng.run(
            backward_facts = {'patient.mrsa_pna': True}, backward_goals = ('therapy.regimen',),
            patient_profile = dict(home_medications = ['zoloft']),
            reactive_facts = ['amr_gene:mecA', 'condition:pneumonia'],
        )
        assert out_mrsa['safety_backtrack']['selected_regimen'] == 'ceftaroline'
        assert [v['regimen'] for v in out_mrsa['safety_backtrack']['vetoed_candidates']] == [
            'cefazolin', 'daptomycin', 'linezolid',
        ]
        mrsa_trace_text = mrsa_eng.explain_trace(out_mrsa, title = 'Stage 2B: MRSA Pneumonia 3-KB Backtrack')
        assert 'selected=ceftaroline' in mrsa_trace_text
        assert 'PD_SEROTONIN_MAOI_sertraline__linezolid' in mrsa_trace_text

        # Stage 3: Single composed 6-KB Live RETE/TMS ExpertSession on PostgreSQL
        session_drugs = [
            'tacrolimus', 'clopidogrel', 'omeprazole', 'pantoprazole', 'simvastatin', 'rosuvastatin', 'pravastatin',
            'terbinafine', 'metformin', 'lisinopril', 'furosemide', 'sertraline', 'codeine', 'ibuprofen',
            'rivaroxaban', 'fondaparinux', 'diphenhydramine', 'linezolid', 'ceftaroline', 'melatonin',
        ]
        sess_eng = attach_clinical_safety(
            dict(name = 'icu_transplant_cirrhosis_tms', reactive = dict(binds = [], rules = [])),
            drug_filter = session_drugs,
            backend = shared_rdbms,
        )
        sess = sess_eng.start_session(
            session_id = 'transplant_cirrhosis_icu',
            patient_profile = dict(
                age_years = 69, sex = 'female', weight_kg = 52.0, height_cm = 160.0,
                comorbidities = ['cirrhosis'], ascites = 'moderate', encephalopathy = 'none',
                home_medications = ['prograf', 'plavix', 'lisinopril', 'lasix', 'zoloft'],
                pgx = dict(CYP2C19 = 'normal_metabolizer', SLCO1B1 = 'decreased_function'),
            ),
        )
        assert sess.reactive.rdbms is shared_rdbms

        # Turn 1 (Admission crisis): >140 rules & >45 alerts + full multi-hop SQL recursive-CTE causal lineages
        t1 = sess.update(
            interventions = _orders(
                'start', 'glucophage', 'zocor', 'prilosec', 'lamisil',
                'codeine', 'advil', 'xarelto', 'arixtra', 'benadryl', 'zyvox',
            ),
            measurements = crisis_meas,
        )
        t1_alerts = set(t1['reactive']['alerts'])
        t1_prov = t1['reactive']['active_rule_provenance']
        assert len(t1['reactive']['active_rules']) >= 140
        assert len(t1_alerts) >= 45
        assert all(t1_prov[rid].get('citation') and t1_prov[rid].get('quote') for rid in t1['reactive']['active_rules'])

        t1_trace = sess.explain_trace(t1, title = 'Stage 3 Turn 1: Admission Crisis', format_text = False)
        proofs_by_alert = {ap['alert']: ap for ap in t1_trace['reactive_trace']['alert_proofs']}

        # Verify multi-hop SQL recursive-CTE proof chains back to raw brand/home-med/profile inputs
        cod_rules = {e['rule_id'] for e in proofs_by_alert['pgx_avoid:codeine:cyp2d6:strong']['lineage']}
        assert {'NDC_BRAND_lamisil', 'PK_PHENO_CYP2D6_codeine__terbinafine', 'CPIC_AVOID_codeine__cyp2d6_poor_metabolizer'} <= cod_rules

        plavix_rules = {e['rule_id'] for e in proofs_by_alert['pgx_avoid:clopidogrel:cyp2c19:strong']['lineage']}
        assert {'NDC_BRAND_prilosec', 'NDC_COMED_plavix', 'PK_PHENO_CYP2C19_clopidogrel__omeprazole', 'CPIC_AVOID_clopidogrel__cyp2c19_poor_metabolizer'} <= plavix_rules

        tw_rules = {e['rule_id'] for e in proofs_by_alert['pd_burden:triple_whammy_aki:renal:avoid']['lineage']}
        assert {'NDC_BRAND_advil', 'NDC_COMED_lasix', 'PK_PRESENT_lisinopril', 'PD_BURDEN_TRIPLE_WHAMMY_AKI'} <= tw_rules

        riv_rules = {e['rule_id'] for e in proofs_by_alert['hepatic_avoid:rivaroxaban:child_pugh_b_c:avoid']['lineage']}
        assert {'NDC_BRAND_xarelto', 'ORGAN_HEPATIC_AVOID_rivaroxaban__child_pugh_b_c'} <= riv_rules

        fonda_rules = {e['rule_id'] for e in proofs_by_alert['renal_avoid:fondaparinux:crcl_lt_30:avoid']['lineage']}
        assert {'NDC_BRAND_arixtra', 'ORGAN_RENAL_AVOID_fondaparinux__crcl_lt_30'} <= fonda_rules

        # Turn 2 (Deprescribing + lab recovery): TMS retracts all acute/phenoconversion alerts
        t2 = sess.update(
            interventions = [
                *_orders('stop', 'prilosec', 'lamisil', 'codeine', 'advil', 'xarelto', 'arixtra', 'benadryl', 'zyvox'),
                *_orders('start', 'protonix', 'ceftaroline', 'melatonin'),
            ],
            measurements = dict(
                serum_creatinine = 0.85, lactate = 1.2, ck = 140.0, potassium = 4.2,
                bilirubin = 2.4, albumin = 3.1, inr = 1.8, alt = 32.0,
            ),
        )
        assert set(t2['reactive']['alerts']) == {
            'contraindication:metformin:ci_with:liver_diseases',
            'hepatic_avoid:metformin:hepatic_impairment:avoid',
            'pgx_avoid:simvastatin:slco1b1:strong',
        }
        t2_trace_text = sess.explain_trace(t2, title = 'Stage 3 Turn 2: Acute Deprescribing & TMS Retraction')
        assert 'TMS Retractions' in t2_trace_text
        assert 'RETRACT CPIC_AVOID_codeine__cyp2d6_poor_metabolizer' in t2_trace_text

        # Turn 3 (Chronic reconciliation): Crestor -> liver CI; Pravastatin -> 0 alerts
        t3_crestor = sess.update(
            interventions = [*_orders('stop', 'glucophage', 'zocor'), *_orders('start', 'crestor')],
        )
        assert t3_crestor['reactive']['alerts'] == ['contraindication:rosuvastatin:ci_with:liver_diseases']

        t3_clean = sess.update(
            interventions = [*_orders('stop', 'crestor'), *_orders('start', 'pravastatin')],
        )
        assert t3_clean['reactive']['alerts'] == []

        # Stage 4: 7th KB (Orphadata/HPO Rare Dx — 4,359 disorders x 8,783 HPO) on PostgreSQL
        rdx_eng = build_rare_dx_engine(backend = shared_rdbms)
        t0 = time.perf_counter()
        rdx_check = diagnose_rare_disease(
            ['Cirrhosis', 'Myalgia'],
            measurements = dict(lactate = 5.4, ck = 4100.0, alt = 135.0),
            engine = rdx_eng,
            top_k = 3,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert dt_ms < 250.0, f'PostgreSQL Rare Dx query too slow: {dt_ms:.1f} ms'
        assert {'HP:0003128', 'HP:0003236', 'HP:0002910'} <= {d['hpo_id'] for d in rdx_check['derived_findings']}
        assert rdx_check['concluded_diagnoses'] == []

        rdx_trace_text = format_reasoning_trace(
            build_reasoning_trace(rdx_check, engine = rdx_eng, title = 'Stage 4: Rare Dx Phenocopy Cross-Check')
        )
        assert '[Rare Disease Consultation (Orphadata/HPO)]' in rdx_trace_text
        assert 'HP:0003128' in rdx_trace_text

        # Verify PostgreSQL recorded the complete multi-KB schema & reasoning audit ledger
        counts = shared_rdbms.table_counts()
        assert counts['b_rules'] >= 9
        assert counts['h_hypotheses'] == 4359 and counts['h_findings'] == 8783 and counts['h_profiles'] > 100_000
        assert counts['h_finding_implies_closure'] > 10_000
        assert counts['r_rules'] > 6_000 and counts['r_alpha_fact'] > 50_000
        assert counts['es_trace_runs'] >= 10 and counts['es_trace_steps'] >= 200 and counts['es_trace_edges'] >= 500
    finally:
        shared_rdbms.close()


def _prule(rid, salience, conds, asserts, alerts = ()):
    return dict(
        id = rid, salience = salience,
        conditions = [dict(key = c) if isinstance(c, str) else c for c in conds],
        assert_facts = list(asserts), alerts = list(alerts),
    )


def test_polymorphic_facts_and_pattern_rules_nim_postgresql_parity():
    # 1. compile-time safety & stratification enforced identically on both Nim and PostgreSQL
    bad_specs = (
        ('unsafe pattern variable', [_prule('UNSAFE_HEAD', 10, ['drug:{d}'], ['bad:{d}:{unbound}'])]),
        ('unsafe pattern variable', [_prule('UNSAFE_NEG', 10, ['drug:{d}', dict(key = 'blocked:{d}:{z}', op = 'not_present')], ['ok:{d}'])]),
        ('unstratifiable negation cycle', [
            _prule('CYC_1', 10, ['seed:{x}', dict(key = 'q:{x}', op = 'not_present')], ['p:{x}']),
            _prule('CYC_2', 10, ['p:{x}'], ['q:{x}']),
        ]),
    )
    for backend in ('nim', 'postgresql'):
        for err_pat, bad_rules in bad_specs:
            with pytest.raises(ValueError, match = err_pat):
                ReactiveEngine(dict(rules = bad_rules), backend = backend)

    # 2. polymorphic static facts + {var} pattern rules + propositional interop
    spec = dict(
        facts = [
            'brand_of:crestor:rosuvastatin', 'brand_of:prograf:tacrolimus',
            'brand_of:zocor:simvastatin', 'brand_of:arixtra:fondaparinux',
            'mesh_isa:nash_cirrhosis:cirrhosis', 'mesh_isa:cirrhosis:chronic_liver_disease',
            'mesh_isa:chronic_liver_disease:liver_diseases',
            'equiv:tok_a:tok_b', 'equiv:tok_b:tok_a',  # deliberate 2-cycle for retraction check
            dict(key = 'ci_with:rosuvastatin:liver_diseases', citation = 'MED-RT CI_with (RxNorm:301542 -> MeSH:M0012622)', quote = 'Rosuvastatin is contraindicated with active Liver Diseases.'),
            dict(key = 'cyp_role:clarithromycin:cyp3a4:strong_inhibitor', citation = 'FDA CYP Table'),
            dict(key = 'cyp_role:tacrolimus:cyp3a4:sensitive_substrate', citation = 'FDA CYP Table'),
            dict(key = 'cyp_role:simvastatin:cyp3a4:sensitive_substrate', citation = 'FDA CYP Table'),
            dict(key = 'renal_avoid_lt30:fondaparinux', citation = 'FDA Fondaparinux Label', quote = 'Contraindicated if eGFR < 30 mL/min.'),
        ],
        rules = [
            _prule('BRAND_EXPAND', 95, ['brand:{b}', 'brand_of:{b}:{d}'], ['drug:{d}']),
            _prule('COND_ISA', 94, ['cond:{c}', 'mesh_isa:{c}:{p}'], ['cond:{p}']),
            _prule('EQUIV_CLOSURE', 90, ['tok:{x}', 'equiv:{x}:{y}'], ['tok:{y}']),
            _prule('CI_WITH', 50, ['drug:{d}', 'cond:{c}', 'ci_with:{d}:{c}'], ['contraindicated:{d}', 'ci_hit:{d}:{c}'], ['contraindication:{d}:ci_with:{c}']),
            _prule('CYP_INH_AVOID', 56, [
                'drug:{inh}', 'drug:{sub}',
                'cyp_role:{inh}:{enz}:strong_inhibitor', 'cyp_role:{sub}:{enz}:sensitive_substrate',
                dict(key = '{inh}', op = '!=', value = '{sub}'),
                dict(key = 'exempt_ddi:{inh}:{sub}', op = 'not_present'),
            ], ['pk_avoid:{sub}:{enz}:{inh}'], ['pk_avoid:{sub}:{enz}:{inh}']),
            _prule('RENAL_AVOID', 55, ['drug:{d}', 'renal_avoid_lt30:{d}', dict(key = 'egfr', op = 'lt', value = 30.0)], ['contraindicated:{d}'], ['renal_avoid:{d}:egfr_lt_30']),
            reactive_rule('HOLD_ROSUVASTATIN', salience = 40, conditions = [reactive_cond('contraindicated:rosuvastatin')], assert_facts = ['order:hold_rosuvastatin'], alerts = ['hold_order:rosuvastatin']),
        ],
    )

    eng_nim = ExpertEngine(reactive_spec = spec, backend = 'nim')
    eng_sql = eng_nim.with_backend('postgresql')
    try:
        r_nim, r_sql = eng_nim.reactive, eng_sql.reactive

        # turn 1: 3-hop closure, 4-way CYP join, measurement gate, cycle, and downstream prop rule
        t1 = dict(
            assert_facts = ['brand:crestor', 'brand:prograf', 'brand:zocor', 'brand:arixtra', 'drug:clarithromycin', 'cond:nash_cirrhosis', 'tok:tok_a'],
            measurements = dict(egfr = 24.0),
        )
        sn1, ss1 = r_nim.update(**t1), r_sql.update(**t1)
        assert ss1 == sn1
        assert {
            'contraindication:rosuvastatin:ci_with:liver_diseases',
            'pk_avoid:tacrolimus:cyp3a4:clarithromycin',
            'pk_avoid:simvastatin:cyp3a4:clarithromycin',
            'renal_avoid:fondaparinux:egfr_lt_30',
            'hold_order:rosuvastatin',
        } <= set(ss1['alerts'])
        assert 'MeSH:M0012622' in ss1['active_rule_provenance']['CI_WITH(c=liver_diseases,d=rosuvastatin)']['citation']

        ci_lineage = eng_sql.rdbms.reactive_session_lineage(r_sql._handle, 'alert:contraindication:rosuvastatin:ci_with:liver_diseases')
        assert {'brand:crestor', 'drug:rosuvastatin', 'cond:nash_cirrhosis', 'cond:cirrhosis', 'cond:chronic_liver_disease', 'cond:liver_diseases', 'ci_with:rosuvastatin:liver_diseases'} <= {e['src_fact'] for e in ci_lineage}

        # turns 2 & 3: stratified negation flip
        sn2, ss2 = r_nim.assert_fact('exempt_ddi:clarithromycin:simvastatin'), r_sql.assert_fact('exempt_ddi:clarithromycin:simvastatin')
        assert ss2 == sn2
        assert 'pk_avoid:simvastatin:cyp3a4:clarithromycin' not in ss2['alerts']
        assert 'pk_avoid:tacrolimus:cyp3a4:clarithromycin' in ss2['alerts']

        sn3, ss3 = r_nim.retract_fact('exempt_ddi:clarithromycin:simvastatin'), r_sql.retract_fact('exempt_ddi:clarithromycin:simvastatin')
        assert ss3 == sn3
        assert 'pk_avoid:simvastatin:cyp3a4:clarithromycin' in ss3['alerts']

        # turn 4: cycle-safe retraction + lab recovery + downstream cascade retraction
        t4 = dict(retract_facts = ['tok:tok_a', 'cond:nash_cirrhosis'], measurements = dict(egfr = 48.0))
        sn4, ss4 = r_nim.update(**t4), r_sql.update(**t4)
        assert ss4 == sn4
        assert 'tok:tok_b' not in ss4['facts']
        assert 'cond:liver_diseases' not in ss4['facts']
        assert set(ss4['alerts']) == {'pk_avoid:tacrolimus:cyp3a4:clarithromycin', 'pk_avoid:simvastatin:cyp3a4:clarithromycin'}

        # cross-backend snapshot / restore parity (Nim -> PostgreSQL)
        snap_nim, r_clone = r_nim.snapshot(), r_sql.clone_session()
        assert r_clone.restore(snap_nim, recompute = False)['alerts'] == ss4['alerts']
        assert r_clone.restore(snap_nim, recompute = True)['alerts'] == ss4['alerts']
        counts = eng_sql.rdbms.table_counts()
        assert counts['r_kb_facts'] == 14
        assert counts['r_rules'] == 7
    finally:
        eng_sql.rdbms.close()


def test_polymorphic_pattern_rules_compress_real_medrt_ddinter_nim_and_postgresql():
    """Compress 47,389 pre-grounded MED-RT/DDInter/NDC/MeSH rules into polymorphic `facts` + 4 pattern rules on Nim & PostgreSQL."""
    import gzip
    import json
    from clinical_calculator_tooluse.expert_clinical import DEFAULT_CONTRAINDICATIONS_KB_PATH

    with gzip.open(DEFAULT_CONTRAINDICATIONS_KB_PATH, 'rt') as fh:
        raw_rules = (json.load(fh).get('reactive') or {})['rules']

    kb_facts, source_rule_count = [], 0
    for r in raw_rules:
        rid, cite, qt, conds = r['id'], r.get('citation', ''), r.get('quote', ''), r.get('conditions') or ()
        if rid.startswith(('MEDRT_CI_WITH_', 'DDINTER_MAJOR_')) and len(conds) == 2:
            pred = 'ci_with' if rid.startswith('MEDRT_CI_WITH_') else 'ddinter_major'
            a, b = conds[0]['key'].split(':', 1)[1], conds[1]['key'].split(':', 1)[1]
            kb_facts.append(dict(key = f'{pred}:{a}:{b}', citation = cite, quote = qt))
            source_rule_count += 1
        elif rid.startswith('NDC_BRAND_') or (rid.startswith('MESH_ISA_') and conds):
            pred, lhs = ('ndc_brand', rid.removeprefix('NDC_BRAND_')) if rid.startswith('NDC_BRAND_') else ('mesh_isa', conds[0]['key'].split(':', 1)[1])
            for af in r.get('assert_facts') or ():
                if isinstance(af, str) and ':' in af:
                    kb_facts.append(dict(key = f"{pred}:{lhs}:{af.split(':', 1)[1]}", citation = cite, quote = qt))
            source_rule_count += 1

    assert source_rule_count >= 47_000
    spec = dict(
        facts = kb_facts,
        rules = [
            _prule('NDC_BRAND', 97, ['drug:{b}', 'ndc_brand:{b}:{ing}'], ['drug:{ing}']),
            _prule('MESH_ISA', 94, ['medrt_cond:{c}', 'mesh_isa:{c}:{p}'], ['medrt_cond:{p}']),
            _prule('MEDRT_CI_WITH', 50, ['drug:{d}', 'medrt_cond:{c}', 'ci_with:{d}:{c}'], ['contraindicated:{d}', 'ci_with_hit:{d}:{c}'], ['contraindication:{d}:ci_with:{c}']),
            _prule('DDINTER_MAJOR', 45, ['drug:{a}', 'drug:{b}', 'ddinter_major:{a}:{b}'], ['major_ddi:{a}:{b}'], ['major_ddi:{a}:ddi:{b}']),
        ],
    )

    r_nim, r_sql = ReactiveEngine(spec, backend = 'nim'), ReactiveEngine(spec, backend = 'postgresql')
    try:
        counts = r_sql.rdbms.table_counts()
        assert counts['r_rules'] == 4
        assert counts['r_kb_facts'] >= 47_000

        patient = ['drug:crestor', 'drug:zocor', 'drug:prograf', 'drug:clarithromycin', 'medrt_cond:cirrhosis']
        t0 = time.perf_counter()
        sn1 = r_nim.update(assert_facts = patient)
        nim_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        ss1 = r_sql.update(assert_facts = patient)
        sql_ms = (time.perf_counter() - t1) * 1000.0

        assert nim_ms < 20.0
        assert sql_ms < 100.0
        assert ss1 == sn1
        assert {'contraindication:rosuvastatin:ci_with:liver_diseases', 'major_ddi:clarithromycin:ddi:simvastatin', 'major_ddi:clarithromycin:ddi:tacrolimus'} <= set(ss1['alerts'])
        assert 'MED-RT' in ss1['active_rule_provenance']['MEDRT_CI_WITH(c=liver_diseases,d=rosuvastatin)']['citation']
        assert 'DDInter 2.0' in ss1['active_rule_provenance']['DDINTER_MAJOR(a=clarithromycin,b=simvastatin)']['citation']

        lineage = r_sql.rdbms.reactive_session_lineage(r_sql._handle, 'alert:contraindication:rosuvastatin:ci_with:liver_diseases')
        assert len(lineage) < 20
        assert {'drug:crestor', 'drug:rosuvastatin', 'medrt_cond:cirrhosis', 'medrt_cond:liver_diseases'} <= {e['src_fact'] for e in lineage}

        retract = ['drug:clarithromycin', 'medrt_cond:cirrhosis']
        sn2, ss2 = r_nim.update(retract_facts = retract), r_sql.update(retract_facts = retract)
        assert ss2 == sn2
        assert ss2['alerts'] == []
        assert 'medrt_cond:liver_cirrhosis' not in ss2['facts']
        assert 'medrt_cond:liver_diseases' not in ss2['facts']
    finally:
        r_sql.rdbms.close()


def test_complex_multikb_icu_pancytopenia_torsades_epilepsy_case_on_postgresql_with_reasoning_traces():
    """
    74M East Asian ICU patient (autoimmune arthritis + gout + AFib + focal epilepsy + severe CKD)
    admitted with febrile pancytopenia (ANC 0.35), QTc 545 ms / hypokalemia, SIADH (Na 124), and
    supratherapeutic INR (4.6). Every medication has a distinct real-world indication (no synthetic
    multi-drug class padding). Exercises all 7 public KBs + live-linked polymorphic {var} ICU rescue
    rules on one PostgreSQL schema: 8 PGx/phenoconverted loci, 4-domain MYCIN backtracking
    (including perpetrator pk_avoid carbapenem-valproate veto), 4-turn TMS reconciliation (206 rules
    / 100 alerts -> 0), 2-turn interactive Orphadata/HPO MAS/HLH consult, and Nim <-> PostgreSQL parity.
    """
    shared_rdbms = RDBMSCore(PostgreSQLAdapter(ephemeral = True))

    def _orders(action: str, *meds: str) -> list[dict[str, str]]:
        return [dict(name = m, action = action) for m in meds]

    pgx = {
        'TPMT': 'poor_metabolizer', 'NUDT15': 'intermediate_metabolizer',
        'HLA-B': '58:01_positive', 'HLA-A': '31:01_positive',
        'MT-RNR1': 'increased_risk_of_aminoglycoside_induced_hearing_loss',
        'CYP2C9': 'normal_metabolizer', 'CYP2C19': 'normal_metabolizer', 'CYP2D6': 'normal_metabolizer',
    }
    home_meds = ['imuran', 'cordarone', 'coumadin', 'valproic_acid', 'lamictal', 'celexa']
    admission_meds = [
        'zyloprim', 'colcrys', 'bupropion_hcl', 'amitriptyline_hcl', 'diflucan',
        'haldol', 'zofran', 'hydroxyzine_hcl', 'eliquis', 'tegretol', 'macrobid',
    ]
    profile = dict(age_years = 74, sex = 'male', weight_kg = 62.0, height_cm = 168.0, home_medications = home_meds, pgx = pgx)
    crisis_meas = dict(serum_creatinine = 2.9, anc = 0.35, qtc_ms = 545.0, potassium = 2.9, sodium = 124.0, inr = 4.6)

    try:
        # Stage 1: Unified 6-KB admission reconciliation on PostgreSQL
        with use_engine_backend(shared_rdbms):
            engines = dict(
                ci_engine = build_contraindications_engine(),
                ade_engine = build_ades_engine(),
                pgx_engine = build_pharmacogenomics_engine(),
                organ_engine = build_organ_dosing_engine(),
                pk_engine = build_pk_ddi_engine(),
                amr_engine = build_amr_engine(),
            )
            scr = screen_clinical_medications(
                drugs = admission_meds,
                home_medications = home_meds,
                pgx = pgx,
                patient_profile = profile,
                measurements = crisis_meas,
                **engines,
            )
            assert scr['contraindicated'] is True
            assert len(scr['alerts']) >= 80
            assert {
                'pgx_avoid:azathioprine:nudt15+tpmt:strong',
                'pgx_avoid:allopurinol:hla_b:strong',
                'pgx_avoid:carbamazepine:hla_a:strong',
                'pgx_avoid:amitriptyline:cyp2d6:strong',
                'pgx_avoid:amitriptyline:cyp2c19:moderate',
                'pgx_dose_adjust:citalopram:cyp2c19:strong',
                'pk_phenoconversion:amitriptyline:cyp2d6_poor_metabolizer:bupropion',
                'pk_phenoconversion:citalopram:cyp2c19_poor_metabolizer:fluconazole',
                'pk_phenoconversion:warfarin:cyp2c9_poor_metabolizer:fluconazole',
                'pk_avoid:azathioprine:xanthine_oxidase_inhibition:allopurinol',
                'pk_avoid:apixaban:cyp3a4_cyp_ind:carbamazepine',
                'pk_avoid:bupropion:cyp2b6_cyp_ind:carbamazepine',
                'pk_avoid:colchicine:cyp3a4_cyp_ind:carbamazepine',
                'pk_dose_adjust:apixaban:p_gp_inh:amiodarone',
                'pk_dose_adjust:colchicine:p_gp_inh:amiodarone',
                'pd_burden:amiodarone:qtc_stack:haloperidol',
                'pd_burden:amitriptyline:anticholinergic_acb3:elderly_avoid',
                'pd_burden:amitriptyline:anticholinergic_stack:hydroxyzine',
                'pd_burden:apixaban:dup_dual_anticoagulation:warfarin',
                'renal_avoid:nitrofurantoin:crcl_lt_60:avoid',
                'lab_contraindication:colchicine:lab:severe_renal_impairment_egfr_lt_30',
                'lab_contraindication:haloperidol:lab:qtc_prolonged_gte_500ms',
                'lab_contraindication:apixaban:lab:severe_coagulopathy_inr_gte_3_5',
                'iatrogenic_ade:warfarin:bw:hemorrhage',
                'iatrogenic_ade:citalopram:wp:hyponatremia_siadh',
                'iatrogenic_ade:citalopram:wp:qt_prolongation_tdp',
            } <= set(scr['alerts'])
            assert not check_pharmacogenomics('lamictal', pgx = pgx, engine = engines['pgx_engine'])['actionable']

            scr_text = format_reasoning_trace(
                build_reasoning_trace(scr, title = 'Stage 1: 6-KB Febrile Pancytopenia & Torsades Reconciliation'),
                max_alerts = 10,
            )
            assert '[Multi-KB Medication Screening]' in scr_text
            assert 'CPIC_AVOID_azathioprine__nudt15_intermediate_metabolizer__tpmt_poor_metabolizer' in scr_text

        # Stage 2A: Cross-domain 4-veto MYCIN backtrack (AMR -> PK Carbapenem-Valproate -> PGx MT-RNR1 + Renal -> QTc/Amiodarone)
        esbl_cands = ('ceftriaxone', 'meropenem', 'amikacin', 'levofloxacin', 'ceftazidime_avibactam')
        esbl_eng = attach_clinical_safety(
            _regimen_choice_kb('ESBL Febrile Neutropenia', 'esbl_fn', esbl_cands),
            drug_filter = [*esbl_cands, 'valproic_acid', 'amiodarone'],
            backend = shared_rdbms,
        )
        out_esbl = esbl_eng.run(
            backward_facts = {'patient.esbl_fn': True}, backward_goals = ('therapy.regimen',),
            patient_profile = dict(
                age_years = 74, sex = 'male', weight_kg = 62.0, height_cm = 168.0,
                home_medications = ['valproic_acid', 'cordarone'],
                pgx = {'MT-RNR1': pgx['MT-RNR1']},
            ),
            reactive_facts = ['organism:escherichia_coli', 'amr_gene:blaCTX-M-15', 'condition:bacteremia'],
            measurements = dict(serum_creatinine = 2.9, qtc_ms = 545.0),
        )
        sb_esbl = out_esbl['safety_backtrack']
        assert sb_esbl['selected_regimen'] == 'ceftazidime_avibactam'
        assert [v['regimen'] for v in sb_esbl['vetoed_candidates']] == list(esbl_cands[:-1])
        assert 'amr_resistant:ceftriaxone:acquired:esbl' in {d['alert'] for d in sb_esbl['vetoed_candidates'][0]['veto_details']}
        mero_veto = sb_esbl['vetoed_candidates'][1]['veto_details']
        assert {
            'major_ddi:meropenem:ddi:valproic_acid',
            'pk_avoid:valproic_acid:carbapenem_valproate_clearance:meropenem',
        } <= {d['alert'] for d in mero_veto}
        assert any('acylpeptide hydrolase' in d['quote'] for d in mero_veto)
        assert {
            'pgx_avoid:amikacin:mt_rnr1:strong', 'renal_avoid:amikacin:crcl_lt_30_or_hd:avoid',
        } <= {d['alert'] for d in sb_esbl['vetoed_candidates'][2]['veto_details']}
        assert {
            'boxed_warning:levofloxacin:condition:long_qt_syndrome',
            'lab_contraindication:levofloxacin:lab:qtc_prolonged_gte_500ms',
            'major_ddi:amiodarone:ddi:levofloxacin',
        } <= {d['alert'] for d in sb_esbl['vetoed_candidates'][3]['veto_details']}

        esbl_trace = esbl_eng.explain_trace(out_esbl, title = 'Stage 2A: Cross-Domain ESBL Backtrack')
        assert '[Safety Backtracking]' in esbl_trace
        assert 'pk_avoid:valproic_acid:carbapenem_valproate_clearance:meropenem' in esbl_trace
        assert 'selected=ceftazidime_avibactam' in esbl_trace

        # Stage 2B: VRE E. faecium (vanA) bacteremia 4-veto backtrack (intrinsic + vanA + SSRI/TCA serotonin -> daptomycin)
        vre_cands = ('ampicillin', 'ceftaroline', 'vancomycin', 'linezolid', 'daptomycin')
        vre_eng = attach_clinical_safety(
            _regimen_choice_kb('VRE Line Bacteremia', 'vre_bsi', vre_cands),
            drug_filter = [*vre_cands, 'citalopram', 'amitriptyline'],
            backend = shared_rdbms,
        )
        out_vre = vre_eng.run(
            backward_facts = {'patient.vre_bsi': True}, backward_goals = ('therapy.regimen',),
            patient_profile = dict(home_medications = ['celexa', 'amitriptyline_hcl']),
            reactive_facts = ['organism:enterococcus_faecium', 'amr_gene:vanA', 'condition:bacteremia'],
            measurements = dict(anc = 0.35),
        )
        sb_vre = out_vre['safety_backtrack']
        assert sb_vre['selected_regimen'] == 'daptomycin'
        assert [v['regimen'] for v in sb_vre['vetoed_candidates']] == list(vre_cands[:-1])
        assert {
            'pk_avoid:linezolid:serotonin_syndrome:citalopram',
            'pk_avoid:linezolid:serotonin_syndrome:amitriptyline',
        } <= {d['alert'] for d in sb_vre['vetoed_candidates'][3]['veto_details']}
        assert 'selected=daptomycin' in vre_eng.explain_trace(out_vre, title = 'Stage 2B: VRE vanA Bacteremia Backtrack')

        # Stage 3: Single composed 6-KB live RETE/TMS ExpertSession on PostgreSQL (4 clinical turns)
        session_drugs = [
            'azathioprine', 'allopurinol', 'colchicine', 'amiodarone', 'warfarin', 'valproic_acid', 'lamotrigine',
            'citalopram', 'bupropion', 'amitriptyline', 'haloperidol', 'ondansetron', 'fluconazole',
            'carbamazepine', 'hydroxyzine', 'apixaban', 'nitrofurantoin', 'phenytoin', 'metoprolol',
            'daptomycin', 'ceftazidime_avibactam',
        ]
        sess_eng = attach_clinical_safety(
            dict(name = 'icu_pancytopenia_torsades_tms', reactive = dict(binds = [], rules = [])),
            drug_filter = session_drugs,
            backend = shared_rdbms,
        )
        sess = sess_eng.start_session(
            session_id = 'pancytopenia_torsades_icu',
            patient_profile = dict(
                age_years = 74, sex = 'male', weight_kg = 62.0, height_cm = 168.0,
                home_medications = ['coumadin', 'lamictal'],
                pgx = pgx,
            ),
        )

        # Turn 1 (ICU crisis): >200 active rules & 100 alerts + 100% provenance + 9 multi-hop SQL CTE proof chains
        t1 = sess.update(
            interventions = _orders('start', 'imuran', 'cordarone', 'valproic_acid', 'celexa', *admission_meds),
            measurements = crisis_meas,
        )
        t1_prov = t1['reactive']['active_rule_provenance']
        assert len(t1['reactive']['active_rules']) >= 200
        assert len(t1['reactive']['alerts']) >= 95
        assert all(t1_prov[rid].get('citation') and t1_prov[rid].get('quote') for rid in t1['reactive']['active_rules'])

        t1_trace = sess.explain_trace(t1, title = 'Stage 3 Turn 1: ICU Crisis', format_text = False)
        proofs = {ap['alert']: {e['rule_id'] for e in ap['lineage']} for ap in t1_trace['reactive_trace']['alert_proofs']}
        expected_proofs = {
            'pgx_avoid:amitriptyline:cyp2d6:strong': {'NDC_BRAND_amitriptyline_hcl', 'NDC_BRAND_bupropion_hcl', 'PK_PHENO_CYP2D6_amitriptyline__bupropion', 'CPIC_AVOID_amitriptyline__cyp2d6_poor_metabolizer'},
            'pgx_dose_adjust:citalopram:cyp2c19:strong': {'NDC_BRAND_celexa', 'NDC_BRAND_diflucan', 'PK_PHENO_CYP2C19_citalopram__fluconazole', 'CPIC_DOSE_citalopram__cyp2c19_poor_metabolizer'},
            'pk_avoid:azathioprine:xanthine_oxidase_inhibition:allopurinol': {'NDC_BRAND_imuran', 'NDC_BRAND_zyloprim', 'PK_DDI_NONCYP_azathioprine__allopurinol'},
            'pk_dose_adjust:lamotrigine:ugt1a4_inhibition:valproic_acid': {'NDC_COMED_lamictal', 'PK_DDI_NONCYP_lamotrigine__valproic_acid'},
            'pk_avoid:apixaban:cyp3a4_cyp_ind:carbamazepine': {'NDC_BRAND_eliquis', 'NDC_BRAND_tegretol', 'PK_DDI_AVOID_IND_MS_apixaban__carbamazepine__cyp3a4'},
            'pk_avoid:bupropion:cyp2b6_cyp_ind:carbamazepine': {'NDC_BRAND_bupropion_hcl', 'NDC_BRAND_tegretol', 'PK_DDI_AVOID_IND_bupropion__carbamazepine__cyp2b6'},
            'pgx_avoid:azathioprine:nudt15+tpmt:strong': {'NDC_BRAND_imuran', 'CPIC_AVOID_azathioprine__nudt15_intermediate_metabolizer__tpmt_poor_metabolizer'},
            'renal_avoid:nitrofurantoin:crcl_lt_60:avoid': {'NDC_BRAND_macrobid', 'ORGAN_RENAL_AVOID_nitrofurantoin__crcl_lt_60'},
            'lab_contraindication:colchicine:lab:severe_renal_impairment_egfr_lt_30': {'NDC_BRAND_colcrys', 'LAB_GATE_SEVERE_RENAL_IMPAIRMENT', 'LAB_CI_colchicine__severe_renal_impairment_egfr_lt_30'},
        }
        for alert, required_rules in expected_proofs.items():
            assert required_rules <= proofs[alert]

        # Turn 2 (Acute rescue + lab recovery): TMS retracts >90 acute alerts, leaving 8 chronic/PGx/UGT1A4/CYP2C9 alerts
        t2 = sess.update(
            interventions = [
                *_orders('stop', 'celexa', *admission_meds),
                *_orders('start', 'ceftazidime_avibactam', 'daptomycin'),
            ],
            measurements = dict(serum_creatinine = 1.0, anc = 2.4, qtc_ms = 430.0, potassium = 4.3, sodium = 138.0, inr = 2.2),
        )
        assert set(t2['reactive']['alerts']) == {
            'major_ddi:amiodarone:ddi:warfarin',
            'major_ddi:lamotrigine:ddi:valproic_acid',
            'pgx_avoid:azathioprine:nudt15+tpmt:strong',
            'pgx_avoid:azathioprine:tpmt:strong',
            'pgx_dose_adjust:azathioprine:nudt15:strong',
            'pk_dose_adjust:lamotrigine:ugt1a4_inhibition:valproic_acid',
            'pk_dose_adjust:warfarin:cyp2c9_cyp_inh:amiodarone',
            'pk_phenoconversion:warfarin:cyp2c9_poor_metabolizer:amiodarone',
        }
        t2_text = sess.explain_trace(t2, title = 'Stage 3 Turn 2: Acute Rescue & TMS Retraction')
        assert 'RETRACT CPIC_AVOID_amitriptyline__cyp2d6_poor_metabolizer' in t2_text

        # Turn 3 (Dynamic AED swap trap): stopping Imuran/Valproate and trying Dilantin while on Cordarone fires CYP2C9 phenoconversion
        t3 = sess.update(interventions = [*_orders('stop', 'imuran', 'valproic_acid'), *_orders('start', 'dilantin')])
        assert {
            'pk_phenoconversion:phenytoin:cyp2c9_poor_metabolizer:amiodarone',
            'pgx_dose_adjust:phenytoin:cyp2c9:strong',
            'major_ddi:amiodarone:ddi:phenytoin',
        } <= set(t3['reactive']['alerts'])
        assert 'pgx_avoid:azathioprine:nudt15+tpmt:strong' not in t3['reactive']['alerts']
        assert 'pk_dose_adjust:lamotrigine:ugt1a4_inhibition:valproic_acid' not in t3['reactive']['alerts']

        # Turn 4 (Outpatient discharge reconciliation): off Dilantin & Cordarone (post-washout), onto Lopressor -> 0 alerts
        t4 = sess.update(interventions = [*_orders('stop', 'dilantin', 'cordarone'), *_orders('start', 'lopressor')])
        assert t4['reactive']['alerts'] == []

        # Stage 4: 7th KB (Orphadata/HPO Rare Dx — acute phenocopy rule-out + 2-turn interactive MAS/HLH workup)
        rdx_eng = build_rare_dx_engine(backend = shared_rdbms)

        # 4A (Day 1 acute crisis labs): 19 derived HPOs via LOINC2HPO + closure, no premature congenital diagnosis
        t0 = time.perf_counter()
        rdx_phenocopy = diagnose_rare_disease(
            ['Fever', 'Syncope'],
            measurements = dict(anc = 0.35, qtc_ms = 545.0, potassium = 2.9, sodium = 124.0, inr = 4.6, wbc_k = 1.2, platelets_k = 48.0, hemoglobin = 8.4),
            engine = rdx_eng, top_k = 5,
        )
        assert (time.perf_counter() - t0) * 1000.0 < 250.0
        assert {'HP:0001875', 'HP:0005184', 'HP:0002900', 'HP:0002902', 'HP:0008151', 'HP:0001882', 'HP:0001873', 'HP:0001903'} <= {
            d['hpo_id'] for d in rdx_phenocopy['derived_findings']
        }
        assert rdx_phenocopy['concluded_diagnoses'] == []

        # 4B-1 (Pre-biopsy heme consult for persistent pancytopenia + hyperferritinemia): ranks MAS/HLH Top-3 & asks for Hemophagocytosis
        hlh_meas = dict(ferritin = 9800.0, triglycerides = 420.0, anc = 0.35, platelets_k = 48.0, hemoglobin = 8.4, wbc_k = 1.2)
        hlh_bedside = ['Fever', 'Splenomegaly', 'Hepatomegaly', 'Lymphadenopathy', 'Hypofibrinogenemia']
        rdx_pre_bx = diagnose_rare_disease(hlh_bedside, measurements = hlh_meas, engine = rdx_eng, top_k = 5)
        expected_hlh_top3 = {
            'familial_hemophagocytic_lymphohistiocytosis',
            'macrophage_activation_syndrome',
            'hemophagocytic_syndrome_associated_with_an_infection',
        }
        assert {d['hypothesis_id'] for d in rdx_pre_bx['top_diagnoses'][:3]} == expected_hlh_top3
        assert 'hp_0012156' in {q['finding_id'] for q in rdx_pre_bx['next_questions'][:5]}

        # 4B-2 (Post-marrow biopsy adding Hemophagocytosis): scores jump +20 pts across all 3 HLH/MAS entities
        rdx_post_bx = diagnose_rare_disease([*hlh_bedside, 'Hemophagocytosis'], measurements = hlh_meas, engine = rdx_eng, top_k = 5)
        assert {'HP:0003281', 'HP:0002155', 'HP:0001875', 'HP:0001873'} <= {d['hpo_id'] for d in rdx_post_bx['derived_findings']}
        assert {d['hypothesis_id'] for d in rdx_post_bx['top_diagnoses'][:3]} == expected_hlh_top3
        assert rdx_post_bx['top_diagnoses'][0]['total_score'] >= rdx_pre_bx['top_diagnoses'][0]['total_score'] + 15.0
        hlh_trace_text = format_reasoning_trace(
            build_reasoning_trace(rdx_post_bx, engine = rdx_eng, title = 'Stage 4B: MAS / HLH Post-Biopsy Workup'),
        )
        assert '[Rare Disease Consultation (Orphadata/HPO)]' in hlh_trace_text
        assert 'HP:0003281' in hlh_trace_text

        # Stage 5: Polymorphic {var} ICU rescue policy driven directly by Stage 3 Turn-1 expanded meds (Nim <-> PostgreSQL parity)
        steward_spec = dict(
            facts = [
                'drug_class:amiodarone:antiarrhythmic_qt', 'drug_class:haloperidol:psychotropic_qt',
                'drug_class:azathioprine:thiopurine', 'drug_class:warfarin:vka',
                'class_isa:antiarrhythmic_qt:qt_prolonger', 'class_isa:psychotropic_qt:qt_prolonger',
                'class_isa:thiopurine:myelosuppressive', 'class_isa:vka:anticoagulant',
                dict(
                    key = 'rescue_policy:qt_prolonger:qtc_crisis:iv_magnesium_2g',
                    citation = 'AHA/ACC TdP Rescue Protocol',
                    quote = 'Administer IV MgSO4 2g for drug-induced QTc >= 500 ms.',
                ),
                dict(
                    key = 'rescue_policy:myelosuppressive:severe_neutropenia:filgrastim_gcsf',
                    citation = 'ASCO/NCCN Febrile Neutropenia Guideline',
                    quote = 'Initiate G-CSF for drug-induced ANC < 0.5 x10^9/L.',
                ),
                dict(
                    key = 'rescue_policy:anticoagulant:supratherapeutic_inr:vitamin_k_4f_pcc',
                    citation = 'CHEST Antithrombotic Reversal Guideline',
                    quote = 'Reverse supratherapeutic VKA (INR >= 4.0) with vitamin K / 4F-PCC.',
                ),
            ],
            rules = [
                _prule('MED_ORDER', 97, ['drug:{d}'], ['active_med:{d}']),
                _prule('MED_HOME', 97, ['co_med:{d}'], ['active_med:{d}']),
                _prule('CLASS_ASSIGN', 96, ['active_med:{d}', 'drug_class:{d}:{c}'], ['has_class:{d}:{c}']),
                _prule('CLASS_ISA', 95, ['has_class:{d}:{c}', 'class_isa:{c}:{p}'], ['has_class:{d}:{p}']),
                _prule(
                    'QTC_RESCUE', 60,
                    ['has_class:{d}:{c}', 'rescue_policy:{c}:qtc_crisis:{act}', dict(key = 'qtc_ms', op = 'gte', value = 500.0), dict(key = 'rescue_done:{act}', op = 'not_present')],
                    ['rescue_order:{act}'], ['icu_rescue:{d}:{act}'],
                ),
                _prule(
                    'ANC_RESCUE', 60,
                    ['has_class:{d}:{c}', 'rescue_policy:{c}:severe_neutropenia:{act}', dict(key = 'anc', op = 'lt', value = 0.5), dict(key = 'rescue_done:{act}', op = 'not_present')],
                    ['rescue_order:{act}'], ['icu_rescue:{d}:{act}'],
                ),
                _prule(
                    'INR_RESCUE', 60,
                    ['has_class:{d}:{c}', 'rescue_policy:{c}:supratherapeutic_inr:{act}', dict(key = 'inr', op = 'gte', value = 4.0), dict(key = 'rescue_done:{act}', op = 'not_present')],
                    ['rescue_order:{act}'], ['icu_rescue:{d}:{act}'],
                ),
                _prule(
                    'QT_PAIR_TELEMETRY', 55,
                    ['has_class:{a}:antiarrhythmic_qt', 'has_class:{b}:psychotropic_qt', dict(key = '{a}', op = '!=', value = '{b}'), dict(key = 'qtc_ms', op = 'gte', value = 500.0)],
                    ['telemetry:continuous_qt'], ['icu_monitor:dual_qt_pair:{a}:{b}'],
                ),
                reactive_rule(
                    'CODE_RESCUE_BUNDLE', salience = 40,
                    conditions = [reactive_cond('rescue_order:iv_magnesium_2g'), reactive_cond('rescue_order:filgrastim_gcsf')],
                    alerts = ['icu_escalation:multi_organ_drug_rescue_bundle'],
                ),
            ],
        )
        st_nim = ReactiveEngine(steward_spec, backend = 'nim')
        st_sql = ReactiveEngine(steward_spec, backend = shared_rdbms)

        # Feed actual Stage-3 Turn-1 expanded drug:* / co_med:* working-memory facts directly into Stage 5
        t1_med_facts = sorted(k for k in t1['reactive']['facts'] if k.startswith(('drug:', 'co_med:')))
        st_t1 = dict(assert_facts = t1_med_facts, measurements = dict(qtc_ms = 545.0, anc = 0.35, inr = 4.6))
        sn1, ss1 = st_nim.update(**st_t1), st_sql.update(**st_t1)
        assert ss1 == sn1
        assert set(ss1['alerts']) == {
            'icu_rescue:amiodarone:iv_magnesium_2g',
            'icu_rescue:haloperidol:iv_magnesium_2g',
            'icu_rescue:azathioprine:filgrastim_gcsf',
            'icu_rescue:warfarin:vitamin_k_4f_pcc',
            'icu_monitor:dual_qt_pair:amiodarone:haloperidol',
            'icu_escalation:multi_organ_drug_rescue_bundle',
        }
        assert 'ASCO/NCCN' in ss1['active_rule_provenance']['ANC_RESCUE(act=filgrastim_gcsf,c=myelosuppressive,d=azathioprine)']['citation']

        anc_srcs = {e['src_fact'] for e in shared_rdbms.reactive_session_lineage(st_sql._handle, 'alert:icu_rescue:azathioprine:filgrastim_gcsf')}
        assert {'drug:azathioprine', 'active_med:azathioprine', 'drug_class:azathioprine:thiopurine', 'has_class:azathioprine:thiopurine', 'class_isa:thiopurine:myelosuppressive', 'has_class:azathioprine:myelosuppressive', 'anc'} <= anc_srcs

        # Stratified override + live non-empty cross-backend snapshot/restore verification (Nim -> PostgreSQL)
        sn2, ss2 = st_nim.assert_fact('rescue_done:iv_magnesium_2g'), st_sql.assert_fact('rescue_done:iv_magnesium_2g')
        assert ss2 == sn2
        assert set(ss2['alerts']) == {
            'icu_rescue:azathioprine:filgrastim_gcsf',
            'icu_rescue:warfarin:vitamin_k_4f_pcc',
            'icu_monitor:dual_qt_pair:amiodarone:haloperidol',
        }
        live_snap = st_nim.snapshot()
        for recompute in (False, True):
            restored = st_sql.clone_session().restore(live_snap, recompute = recompute)
            for field in ('alerts', 'active_rules', 'derived_facts', 'active_rule_provenance'):
                assert restored[field] == ss2[field]

        # Lab recovery retracts all remaining rescue & telemetry alerts to []
        st_t3 = dict(measurements = dict(qtc_ms = 430.0, anc = 2.4, inr = 2.2))
        sn3, ss3 = st_nim.update(**st_t3), st_sql.update(**st_t3)
        assert ss3 == sn3
        assert ss3['alerts'] == []

        # Verify PostgreSQL audit ledger across all 7 KBs + polymorphic tables
        counts = shared_rdbms.table_counts()
        assert counts['b_rules'] >= 10
        assert counts['h_hypotheses'] == 4359 and counts['h_findings'] == 8783 and counts['h_profiles'] > 100_000
        assert counts['r_rules'] > 6_000 and counts['r_kb_facts'] == 11 and counts['r_pattern_rules'] == 8
        assert counts['es_trace_runs'] >= 13 and counts['es_trace_steps'] >= 300 and counts['es_trace_edges'] >= 1000
    finally:
        shared_rdbms.close()


_LAB_CLIFF_EDGE_SQL = """
WITH RECURSIVE
cascade(kb_id, meas_key, current_val, op, threshold, signed_delta, abs_margin, fact_key, depth) AS (
    SELECT g.kb_id, g.meas_key, g.current_val, g.op, g.threshold, g.signed_delta, g.abs_margin, a.fact_key, 1
    FROM v_r_dormant_numeric_gates g
    JOIN r_asserts a ON a.kb_id = g.kb_id AND a.rule_idx = g.gate_rule_idx
    WHERE g.handle_id = ?
    UNION
    SELECT c.kb_id, c.meas_key, c.current_val, c.op, c.threshold, c.signed_delta, c.abs_margin, a2.fact_key, c.depth + 1
    FROM cascade c
    JOIN v_r_ready_rules rr ON rr.handle_id = ? AND rr.kb_id = c.kb_id AND rr.trigger_fact = c.fact_key
    JOIN r_asserts a2 ON a2.kb_id = rr.kb_id AND a2.rule_idx = rr.rule_idx
    WHERE c.depth < 6
),
predicted AS (
    SELECT g.meas_key, g.current_val, g.op, g.threshold, g.signed_delta, g.abs_margin,
           g.gate_rule_id AS alert_rule_id, al.alert, 0 AS hops
    FROM v_r_dormant_numeric_gates g
    JOIN r_alerts al ON al.kb_id = g.kb_id AND al.rule_idx = g.gate_rule_idx
    WHERE g.handle_id = ?
    UNION
    SELECT c.meas_key, c.current_val, c.op, c.threshold, c.signed_delta, c.abs_margin,
           rr.rule_id AS alert_rule_id, al.alert, c.depth AS hops
    FROM cascade c
    JOIN v_r_ready_rules rr ON rr.handle_id = ? AND rr.kb_id = c.kb_id AND rr.trigger_fact = c.fact_key
    JOIN r_alerts al ON al.kb_id = rr.kb_id AND al.rule_idx = rr.rule_idx
    WHERE NOT EXISTS (
        SELECT 1 FROM r_conditions neg
        JOIN cascade c_neg ON c_neg.meas_key = c.meas_key AND c_neg.op = c.op
          AND c_neg.threshold = c.threshold AND c_neg.fact_key = neg.fact_key
        WHERE neg.kb_id = rr.kb_id AND neg.rule_idx = rr.rule_idx AND neg.cond_group = 'all' AND neg.op = 'not_present'
    )
),
nearest AS (SELECT meas_key, MIN(abs_margin) AS min_margin FROM predicted GROUP BY meas_key)
SELECT p.meas_key, p.current_val, p.op, p.threshold, p.signed_delta, p.abs_margin,
       MIN(p.hops) AS min_hops, p.alert, p.alert_rule_id
FROM predicted p
JOIN nearest n ON n.meas_key = p.meas_key AND n.min_margin = p.abs_margin
GROUP BY p.meas_key, p.current_val, p.op, p.threshold, p.signed_delta, p.abs_margin, p.alert, p.alert_rule_id
ORDER BY p.abs_margin, p.meas_key, p.alert
"""


def test_rdbms_meta_query_lab_cliff_edge_sensitivity_and_boundaries():
    """
    Meta-query over rules-as-data joined with live patient working memory via
    built-in read-only views (v_r_live_facts, v_r_live_meas, v_numeric_thresholds,
    v_r_dormant_numeric_gates, v_r_ready_rules): rank dormant lab cliff edges by
    continuous margin-to-flip and predict multi-hop downstream alert cascades
    across composed clinical KBs and all 3 engine paradigms (Reactive, Hypothesis,
    Backward), verified against live Rete perturbations on PostgreSQL and Nim, plus
    explicit boundary controls exposing where static SQL diverges from full Rete.
    """
    db = RDBMSCore(PostgreSQLAdapter(ephemeral = True))
    try:
        # Part 1: Live 7-drug composed 6-KB clinical safety session hovering near 7 lab cliffs
        drugs = ['fondaparinux', 'metformin', 'colchicine', 'haloperidol', 'atorvastatin', 'azathioprine', 'aspirin']
        eng_sql = attach_clinical_safety(
            dict(name = 'cliff_edge_meta', reactive = dict(binds = [], rules = [])),
            drug_filter = drugs,
            backend = db,
        )
        eng_nim = eng_sql.with_backend('nim')
        profile = dict(age_years = 68, sex = 'female', weight_kg = 60.0, height_cm = 162.0)
        meas = dict(
            cockcroft_gault_crcl = 33.0, egfr = 32.5, qtc_ms = 488.0,
            lactate = 3.6, alt = 108.0, anc = 1.2, platelets_k = 58.0,
        )
        orders = [dict(name = d, action = 'start') for d in drugs]

        sess_sql = eng_sql.start_session(session_id = 'cliff_sql', patient_profile = profile)
        sess_nim = eng_nim.start_session(session_id = 'cliff_nim', patient_profile = profile)
        base_sql = sess_sql.update(interventions = orders, measurements = meas)
        base_nim = sess_nim.update(interventions = orders, measurements = meas)
        assert base_sql['reactive']['alerts'] == base_nim['reactive']['alerts']
        base_alerts = set(base_sql['reactive']['alerts'])

        h = sess_sql.reactive._handle
        t0 = time.perf_counter()
        rows = db.adapter.fetchall(_LAB_CLIFF_EDGE_SQL, (h, h, h, h))
        query_ms = (time.perf_counter() - t0) * 1000.0
        assert query_ms < 150.0, f'Cliff-edge meta-query too slow: {query_ms:.2f} ms'
        # Read-only guarantee: live working memory was not mutated
        assert set(sess_sql.reactive.state()['alerts']) == base_alerts

        # Direct 1-line meta-query on v_r_ready_rules, v_r_live_facts, v_r_active_alerts & v_r_dormant_numeric_gates
        direct_kf = db.adapter.fetchall(
            'SELECT rr.rule_id, al.alert FROM v_r_ready_rules rr '
            'JOIN r_alerts al ON al.kb_id = rr.kb_id AND al.rule_idx = rr.rule_idx '
            'WHERE rr.handle_id = ? AND rr.trigger_fact = ?',
            (h, 'medrt_cond:kidney_failure'),
        )
        assert direct_kf == [('MEDRT_CI_WITH_metformin__kidney_failure', 'contraindication:metformin:ci_with:kidney_failure')]
        assert {
            ('active_intervention:metformin', 'user'),
            ('organ_drug:metformin', 'derived'),
        } <= set(db.adapter.fetchall('SELECT fact_key, source FROM v_r_live_facts WHERE handle_id = ?', (h,)))
        view_alerts = {r[0] for r in db.adapter.fetchall('SELECT alert FROM v_r_active_alerts WHERE handle_id = ?', (h,))}
        assert view_alerts == base_alerts
        # Immutable demographics (e.g. age_years = 68 vs lt 65) are excluded from dormant lab cliff gates
        dormant_keys = {r[0] for r in db.adapter.fetchall('SELECT DISTINCT meas_key FROM v_r_dormant_numeric_gates WHERE handle_id = ?', (h,))}
        assert not (dormant_keys & {'age_years', 'age_days', 'age_months', 'sex_female', 'height_cm', 'ibw_kg'})

        by_cliff: dict[tuple[str, float, str, float, float, float], list[tuple[int, str, str]]] = {}
        for mk, cur_v, op, thr, delta, margin, min_hops, alert, rid in rows:
            by_cliff.setdefault((mk, cur_v, op, thr, delta, margin), []).append((min_hops, alert, rid))

        # All 7 lab cliffs ranked by margin: anc(0.2), lactate(0.4), egfr(2.5), crcl(3.0), plt(8.0), alt(12.0), qtc(12.0)
        assert {k[0] for k in by_cliff} == {'anc', 'lactate', 'egfr', 'cockcroft_gault_crcl', 'platelets_k', 'alt', 'qtc_ms'}
        assert len(rows) == 27

        # True 2-hop MeSH ontology closure: platelets_k < 50 -> thrombocytopenia -> MESH_ISA -> blood_platelet_disorders -> aspirin CI
        plt_preds = next(v for k, v in by_cliff.items() if k[0] == 'platelets_k')
        assert any(
            al == 'contraindication:aspirin:ci_with:blood_platelet_disorders' and hops == 2
            for hops, al, _ in plt_preds
        )

        # Intra-cascade not_present suppression: alt >= 120 predicts hepatic_avoid:atorvastatin and suppresses DILIRANK_WP_atorvastatin,
        # while keeping DILIRANK_WP_azathioprine (no hepatic_avoid override)
        alt_alerts = {al for _, al, _ in next(v for k, v in by_cliff.items() if k[0] == 'alt')}
        assert 'hepatic_avoid:atorvastatin:child_pugh_c_or_acute:avoid' in alt_alerts
        assert 'hepatic_dili_risk:azathioprine:warning_precaution:sev5' in alt_alerts
        assert 'hepatic_dili_risk:atorvastatin:warning_precaution:sev5' not in alt_alerts

        # Ground-truth falsification control: perturb each analyte past its SQL threshold on BOTH PostgreSQL and Nim
        snap_sql, snap_nim = sess_sql.reactive.snapshot(), sess_nim.reactive.snapshot()
        observed_retractions: dict[str, set[str]] = {}
        for (mk, _, op, thr, _, _), preds in by_cliff.items():
            probe = thr - 0.1 if op in ('lt', 'lte') else thr + 0.1
            c_sql, c_nim = sess_sql.reactive.clone_session(), sess_nim.reactive.clone_session()
            c_sql.restore(snap_sql, recompute = False)
            c_nim.restore(snap_nim, recompute = False)
            st_sql = c_sql.update(measurements = {mk: probe})
            st_nim = c_nim.update(measurements = {mk: probe})
            assert st_sql['alerts'] == st_nim['alerts']
            actual_new = set(st_sql['alerts']) - base_alerts
            observed_retractions[mk] = base_alerts - set(st_sql['alerts'])
            sql_pred = {al for _, al, _ in preds}
            assert sql_pred == actual_new, f'Mismatch on {mk} ({op} {thr}): FP={sql_pred - actual_new}, FN={actual_new - sql_pred}'

        # Boundary (a): activation-only SQL cliff scan omits non-monotonic band-exit retractions when crossing renal tiers
        assert 'renal_dose_adjust:metformin:egfr_30_44:max_dose_cap' in observed_retractions['egfr']
        assert 'renal_dose_adjust:fondaparinux:crcl_30_49:monitor' in observed_retractions['cockcroft_gault_crcl']

        # Part 2: Unified cross-engine (Reactive + Hypothesis + Backward) threshold cliff scan via v_numeric_thresholds
        icu = build_icu_multiorgan_engine(backend = db)
        icu.run(
            present = ['suspected_infection', 'serum_ketones_positive'],
            measurements = dict(
                platelets_k = 58.0, potassium = 3.5, serum_bicarbonate = 16.5, pco2 = 34.0,
                lactate = 1.8, inr = 1.6, serum_glucose = 235.0, egfr = 32.5, qtc_ms = 488.0,
            ),
        )
        icu_h = icu.reactive._handle
        icu_rkb = db.reactive_kb_id(icu_h)
        icu_hkb = db._get_h_handle_kb(icu.hypotheses._handle)
        icu_bkb = db.adapter.fetchone('SELECT kb_id FROM b_handles WHERE handle_id = ?', (icu.backward._handle,))[0]
        tri_engine_sql = """
        SELECT t.engine, t.rule_id, t.meas_key, CAST(ROUND(CAST(t.threshold - m.val AS NUMERIC), 4) AS DOUBLE PRECISION) AS signed_delta
        FROM v_r_live_meas m
        JOIN v_numeric_thresholds t ON t.meas_key = m.meas_key
        WHERE m.handle_id = ?
          AND (
              (t.engine = 'reactive'   AND t.kb_id = ? AND NOT EXISTS (SELECT 1 FROM r_active_rules ar WHERE ar.handle_id = m.handle_id AND ar.rule_idx = t.rule_idx)) OR
              (t.engine = 'hypothesis' AND t.kb_id = ?) OR
              (t.engine = 'backward'   AND t.kb_id = ?)
          )
          AND (
              (t.op = 'lt' AND m.val >= t.threshold) OR (t.op = 'lte' AND m.val > t.threshold) OR
              (t.op = 'gt' AND m.val <= t.threshold) OR (t.op = 'gte' AND m.val < t.threshold)
          )
        ORDER BY ABS(t.threshold - m.val), t.engine, t.rule_id
        """
        tri_rows = db.adapter.fetchall(tri_engine_sql, (icu_h, icu_rkb, icu_hkb, icu_bkb))
        assert {r[0] for r in tri_rows} == {'reactive', 'hypothesis', 'backward'}
        assert {
            ('hypothesis', 'R_LACT', 'lactate', 0.2),
            ('reactive', 'SAF_DKA_HOLD_INSULIN_LOW_K', 'potassium', -0.2),
            ('backward', 'M_TOX_RENAL', 'egfr', -2.5),
            ('backward', 'M_TOX_QTC', 'qtc_ms', 12.0),
        } <= set(tri_rows)

        # Part 3: Documented empirical boundary controls (false negatives of static 1D SQL vs full Rete)

        # Boundary (b): coupled r_binds expression (Winter's formula) — dropping serum_bicarbonate 16.5 -> 14.5
        # shifts winters_excess (-0.75 -> +2.25) and flips BOTH conditions of SAF_RESP_FATIGUE at once,
        # which 1D independent-analyte SQL filters out because winters_excess is currently <= 2.0
        icu_sql_preds = db.adapter.fetchall(_LAB_CLIFF_EDGE_SQL, (icu_h, icu_h, icu_h, icu_h))
        assert not any(r[7] == 'impending_respiratory_fatigue_prepare_airway' for r in icu_sql_preds)
        icu_clone = icu.reactive.clone_session()
        icu_clone.restore(icu.reactive.snapshot(), recompute = False)
        st_winters = icu_clone.update(measurements = dict(serum_bicarbonate = 14.5))
        assert st_winters['derived_measurements']['winters_excess'] > 2.0
        assert 'impending_respiratory_fatigue_prepare_airway' in st_winters['alerts']

        # Boundary (c): polymorphic {var} pattern rules live in r_pattern_rules.meta_json, invisible to r_alpha_meas / r_conditions
        pat_eng = ReactiveEngine(dict(
            facts = ['drug_class:haloperidol:qt_prolonger'],
            rules = [_prule('PAT_QTC', 60, ['drug:{d}', 'drug_class:{d}:qt_prolonger', dict(key = 'qtc_ms', op = 'gte', value = 500.0)], ['rescue:{d}'], ['pat_rescue:{d}'])],
        ), backend = db)
        pat_eng.update(assert_facts = ['drug:haloperidol'], measurements = dict(qtc_ms = 488.0))
        ph = pat_eng._handle
        assert db.adapter.fetchall(_LAB_CLIFF_EDGE_SQL, (ph, ph, ph, ph)) == []
        assert pat_eng.update(measurements = dict(qtc_ms = 500.1))['alerts'] == ['pat_rescue:haloperidol']
        # v_r_active_alerts surfaces polymorphic pattern alerts natively alongside propositional alerts
        assert db.adapter.fetchall(
            'SELECT alert, rule_id, source FROM v_r_active_alerts WHERE handle_id = ?',
            (ph,),
        ) == [('pat_rescue:haloperidol', 'PAT_QTC', 'pattern')]

        # Boundary (d): conjunctive 2-premise AND-join hyperedge inside a single cascade (both premises newly derived)
        and_eng = ReactiveEngine(dict(rules = [
            reactive_rule('GATE_K', salience = 50, conditions = [reactive_cond('potassium', op = 'lt', value = 3.0)], assert_facts = ['hypo_k_flag', 'ecg_risk_flag']),
            reactive_rule('HYPEREDGE_ALERT', salience = 40, conditions = [reactive_cond('hypo_k_flag'), reactive_cond('ecg_risk_flag')], alerts = ['hyperedge:dual_new_premise']),
        ]), backend = db)
        and_eng.update(measurements = dict(potassium = 3.2))
        ah = and_eng._handle
        assert db.adapter.fetchall(_LAB_CLIFF_EDGE_SQL, (ah, ah, ah, ah)) == []
        assert and_eng.update(measurements = dict(potassium = 2.8))['alerts'] == ['hyperedge:dual_new_premise']
    finally:
        db.close()


def test_rdbms_postgresql_ddl_idempotency_and_views():
    """Verifies idempotent PostgreSQL DDL re-execution and all 7 read-only meta-query views live on PostgreSQL."""
    ddl = _schema_ddl(POSTGRES_DIALECT)
    views = [s for s in ddl if s.startswith('CREATE OR REPLACE VIEW ')]
    assert len(views) == 7
    with RDBMSCore(PostgreSQLAdapter(ephemeral = True)) as db:
        # Re-execute DDL to verify CREATE OR REPLACE VIEW + IF NOT EXISTS idempotency
        db.adapter.execute_ddl(ddl)
        v_names = {
            r[0] for r in db.adapter.fetchall(
                'SELECT table_name FROM information_schema.views WHERE table_schema = ?',
                (db.adapter.schema,),
            )
        }
        assert v_names == {
            'v_kb_catalog',
            'v_r_live_facts', 'v_r_live_meas', 'v_r_active_alerts',
            'v_numeric_thresholds', 'v_r_dormant_numeric_gates', 'v_r_ready_rules',
        }
