import sqlite3
import time

import pytest

from clinical_calculator_tooluse import (
    DUCKDB_DIALECT,
    POSTGRES_DIALECT,
    SQLITE_DIALECT,
    BackwardEngine,
    DBAPIAdapter,
    ExpertEngine,
    HypothesisEngine,
    RDBMSCore,
    ReactiveEngine,
    SQLDialect,
    SQLiteAdapter,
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
from clinical_calculator_tooluse.rdbms_engine import _translate_qmark_sql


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


def test_rdbms_dialect_translation_custom_adapter_and_persistence(tmp_path):
    # Dialect placeholder translation preserves literals while converting parameter markers
    sql = "SELECT * FROM r_rules WHERE rule_id = ? AND quote != 'why?' AND salience >= ?"
    assert _translate_qmark_sql(sql, SQLITE_DIALECT.paramstyle) == sql
    assert _translate_qmark_sql(sql, POSTGRES_DIALECT.paramstyle) == (
        "SELECT * FROM r_rules WHERE rule_id = %s AND quote != 'why?' AND salience >= %s"
    )
    assert _translate_qmark_sql(sql, DUCKDB_DIALECT.paramstyle) == sql

    # Generic DBAPIAdapter works with any PEP 249 connection + SQLDialect
    raw_conn = sqlite3.connect(':memory:')
    custom_adapter = DBAPIAdapter(
        raw_conn,
        dialect = SQLDialect(name = 'custom_dbapi_sqlite', paramstyle = 'qmark'),
        owns_connection = False,
        identifier = 'custom_mem',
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
    assert eng_custom.backend_name == 'custom_dbapi_sqlite'
    assert eng_custom.rdbms is custom_core
    out = eng_custom.run(
        present = ['polyuria_polydipsia', 'kussmaul_respirations', 'serum_ketones_positive'],
        measurements = dict(serum_sodium = 130., serum_chloride = 92., serum_bicarbonate = 10., serum_glucose = 450.),
    )
    assert 'dka_protocol' in out['reactive']['alerts']
    counts = custom_core.table_counts()
    assert counts['b_rules'] == 23 and counts['h_hypotheses'] == 4 and counts['r_rules'] == 1
    assert counts['es_trace_runs'] >= 2 and counts['es_trace_steps'] > 0
    raw_conn.close()

    # Persistent file-backed SQLite database deduplicates compiled KBs across reopens & isolates sessions
    db_file = tmp_path / 'clinical_expert.sqlite'
    uri = f'sqlite:///{db_file}'
    eng1 = build_icu_multiorgan_engine(backend = uri)
    assert db_file.exists() and eng1.backend_name == 'sqlite'
    c1 = eng1.rdbms.table_counts()
    assert c1['b_kbs'] == 1 and c1['h_kbs'] == 1 and c1['r_kbs'] == 1
    assert c1['b_rules'] == 27 and c1['h_rules'] == 38 and c1['r_rules'] == 12

    # Reopen the same file-backed DB: compiled KBs are deduplicated by kb_fingerprint (zero duplicate rule rows)
    rdbms_reopen = RDBMSCore(SQLiteAdapter(db_file))
    eng2 = build_icu_multiorgan_engine(backend = rdbms_reopen)
    c2 = rdbms_reopen.table_counts()
    assert c2['b_kbs'] == 1 and c2['h_kbs'] == 1 and c2['r_kbs'] == 1
    assert c2['r_sessions'] == 2  # distinct session handles sharing the same compiled r_kbs
    # Session working memories stay isolated
    s_a = eng1.reactive.assert_fact('blood_cultures_drawn')
    s_b = eng2.reactive.state()
    assert 'blood_cultures_drawn' in s_a['facts']
    assert 'blood_cultures_drawn' not in s_b['facts']
    eng1.rdbms.close()
    rdbms_reopen.close()


def test_seamless_backend_swapping_and_nim_sqlite_parity():
    assert get_default_engine_backend() == 'nim'

    # 1. Context-manager swap + exception safety + cache separation
    with use_engine_backend('sqlite'):
        assert get_default_engine_backend() == 'sqlite'
        b_sql = BackwardEngine(build_antimicrobial_kb())
        h_sql = HypothesisEngine(build_acid_base_aki_kb())
        r_sql = ReactiveEngine(dict(rules = [
            reactive_rule('R1', salience = 10, conditions = [reactive_cond('a')], assert_facts = ['b'], alerts = ['al_b']),
        ]))
        assert b_sql.backend_name == 'sqlite' and h_sql.backend_name == 'sqlite' and r_sql.backend_name == 'sqlite'
        assert b_sql.rdbms is not None and h_sql.rdbms is not None and r_sql.rdbms is not None

        with pytest.raises(RuntimeError):
            with use_engine_backend('nim'):
                assert get_default_engine_backend() == 'nim'
                raise RuntimeError('rollback test')
        assert get_default_engine_backend() == 'sqlite'

    assert get_default_engine_backend() == 'nim'

    # 2. One-line .with_backend() swap & exact Nim vs SQLite output parity across all 3 sub-engines
    icu_nim = build_icu_multiorgan_engine(backend = 'nim')
    icu_sql = icu_nim.with_backend('sqlite')
    assert icu_nim.backend_name == 'nim' and icu_nim.rdbms is None
    assert icu_sql.backend_name == 'sqlite' and icu_sql.rdbms is not None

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
    assert trace_icu['backend'] == 'sqlite'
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


def test_complex_multikb_icu_transplant_cirrhosis_case_on_sqlite_with_reasoning_traces(tmp_path):
    """
    End-to-end execution of the complex tertiary-ICU renal-transplant + NASH cirrhosis patient case
    from test_public_kbs.py completely on a SQLite3 RDBMS engine, verifying all 7 public KBs,
    closed-loop MYCIN safety backtracking, live 3-turn TMS retraction, and full SQL-backed
    expert system reasoning traces (with recursive-CTE causal proof chains).
    """
    db_path = tmp_path / 'icu_transplant_cirrhosis.sqlite'
    shared_rdbms = RDBMSCore(SQLiteAdapter(db_path))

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
        # Stage 1: Unified 6-KB admission reconciliation completely swapped onto SQLite via use_engine_backend
        with use_engine_backend('sqlite'):
            engines = dict(
                ci_engine = build_contraindications_engine(),
                ade_engine = build_ades_engine(),
                pgx_engine = build_pharmacogenomics_engine(),
                organ_engine = build_organ_dosing_engine(),
                pk_engine = build_pk_ddi_engine(),
                amr_engine = build_amr_engine(),
            )
            assert all(eng.backend_name == 'sqlite' and eng.rdbms is not None for eng in engines.values())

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

        # Stage 2A: CRE blaNDM-1 + blaCTX-M-15 MYCIN safety backtrack on file-backed SQLite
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

        # Stage 3: Single composed 6-KB Live RETE/TMS ExpertSession on persistent SQLite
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

        # Stage 4: 7th KB (Orphadata/HPO Rare Dx — 4,359 disorders x 8,783 HPO) on SQLite
        rdx_eng = build_rare_dx_engine(backend = shared_rdbms)
        t0 = time.perf_counter()
        rdx_check = diagnose_rare_disease(
            ['Cirrhosis', 'Myalgia'],
            measurements = dict(lactate = 5.4, ck = 4100.0, alt = 135.0),
            engine = rdx_eng,
            top_k = 3,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert dt_ms < 150.0, f'SQLite Rare Dx query too slow: {dt_ms:.1f} ms'
        assert {'HP:0003128', 'HP:0003236', 'HP:0002910'} <= {d['hpo_id'] for d in rdx_check['derived_findings']}
        assert rdx_check['concluded_diagnoses'] == []

        rdx_trace_text = format_reasoning_trace(
            build_reasoning_trace(rdx_check, engine = rdx_eng, title = 'Stage 4: Rare Dx Phenocopy Cross-Check')
        )
        assert '[Rare Disease Consultation (Orphadata/HPO)]' in rdx_trace_text
        assert 'HP:0003128' in rdx_trace_text

        # Verify the persistent SQLite database recorded the complete multi-KB schema & reasoning audit ledger
        counts = shared_rdbms.table_counts()
        assert db_path.exists() and db_path.stat().st_size > 0
        assert counts['b_rules'] >= 9
        assert counts['h_hypotheses'] == 4359 and counts['h_findings'] == 8783 and counts['h_profiles'] > 100_000
        assert counts['h_finding_implies_closure'] > 10_000
        assert counts['r_rules'] > 6_000 and counts['r_alpha_fact'] > 50_000
        assert counts['es_trace_runs'] >= 10 and counts['es_trace_steps'] >= 200 and counts['es_trace_edges'] >= 500
    finally:
        shared_rdbms.close()
