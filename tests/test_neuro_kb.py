from clinical_calculator_tooluse import (
    DEFAULT_NEURO_KB_PATH,
    PostgreSQLAdapter,
    RDBMSCore,
    attach_clinical_safety,
    build_ades_engine,
    build_contraindications_engine,
    build_neuro_engine,
    build_organ_dosing_engine,
    build_pharmacogenomics_engine,
    build_pk_ddi_engine,
    load_neuro_kb,
    localize_seizure,
    screen_clinical_medications,
)


def test_semio2brain_localization_and_polymorphic_laterality_nim_postgresql_parity():
    kb = load_neuro_kb(DEFAULT_NEURO_KB_PATH)
    stats = kb['provenance']['stats']
    assert stats['spontaneous_rows'] >= 2300
    assert stats['localizing_datapoints'] >= 10_000
    assert stats['lateralizing_datapoints'] >= 2000
    assert stats['unique_citations'] >= 290
    assert stats['lobes'] == 7
    assert len(kb['provenance']['neuro_safety_supplement']) == 3

    # Verify upstream Olfactory-Gustatory regex fix preserved Somatosensory empirical counts
    sem_meta = kb['provenance']['semiologies']
    assert sem_meta['somatosensory']['total_localizing_n'] >= 200
    assert sem_meta['somatosensory']['lat_counts']['CL'] >= 80
    assert sem_meta['olfactory_gustatory']['lat_counts'] == {}

    # All 7 brain lobes localize #1 on canonical epileptology vignettes + ambiguous case abstains
    vignettes = (
        ('temporal_lobe', ['epigastric rising', 'lip smacking', 'dystonic', 'postictal nose-wiping'], True),
        ('frontal_lobe', ['hypermotor', 'asymmetric tonic', 'tonic'], False),
        ('occipital_lobe', ['phosphene', 'eye deviation'], True),
        ('parietal_lobe', ['somatosensory', 'clonic'], False),
        ('hypothalamus', ['gelastic'], False),
        ('insula', ['ictal pout', 'somatosensory', 'autonomic'], False),
        ('cingulate', ['hypermotor', 'mimetic automatisms', 'fear'], False),
    )
    with RDBMSCore(PostgreSQLAdapter(ephemeral = True)) as db:
        for expected_lobe, terms, expect_concluded in vignettes:
            res_sql = localize_seizure(terms, backend = db)
            res_nim = localize_seizure(terms, backend = 'nim')
            assert res_sql['top_lobes'][0]['hypothesis_id'] == expected_lobe
            assert res_nim['top_lobes'][0]['hypothesis_id'] == expected_lobe
            assert res_sql['top_lobes'][0]['total_score'] == res_nim['top_lobes'][0]['total_score']
            if expect_concluded:
                assert [c['hypothesis_id'] for c in res_sql['concluded_lobes']] == [expected_lobe]

        ambig = localize_seizure(['tonic', 'head version'], backend = db)
        assert ambig['concluded_lobes'] == []
        assert len(ambig['next_questions']) >= 1

        # Polymorphic {var} laterality algebra (CL dystonia + DomH postictal aphasia + IL postictal nose-wiping) -> Nim == PostgreSQL
        l_mtle_sql = localize_seizure(
            ['epigastric rising', 'lip smacking', ('dystonic posturing', 'right'), 'post-ictal aphasia', ('postictal nose-wiping', 'left')],
            dominant_hemisphere = 'left',
            backend = db,
        )
        l_mtle_nim = localize_seizure(
            ['epigastric rising', 'lip smacking', ('dystonic posturing', 'right'), 'post-ictal aphasia', ('postictal nose-wiping', 'left')],
            dominant_hemisphere = 'left',
            backend = 'nim',
        )
        assert l_mtle_sql['epileptogenic_zones'] == ['left:temporal_lobe']
        assert l_mtle_nim['epileptogenic_zones'] == ['left:temporal_lobe']
        assert l_mtle_sql['hemisphere_support'] == dict(left = ['dystonic', 'postictal_aphasia', 'postictal_nose_wiping'], right = [])
        assert l_mtle_nim['hemisphere_support'] == l_mtle_sql['hemisphere_support']
        assert l_mtle_sql['lateralization_discordant'] is False

        # Live TMS Wada dominance flip: right dystonia (-> L) + ictal_speech (NonDom -> R when dom=L) fires discordance;
        # updating dominant_hemisphere left -> right retracts discordance and activates left:temporal_lobe on BOTH backends
        for backend in ('nim', db):
            eng = build_neuro_engine(backend = backend)
            t1 = eng.run(
                present = ['epigastric', 'automatisms_oral', 'dystonic', 'ictal_speech'],
                reactive_facts = ['dominant_hemisphere:left', 'semio_side:dystonic:right'],
            )
            assert 'neuro:lateralization_discordant:left_vs_right' in t1['reactive']['alerts']
            assert 'neuro_ez:left:temporal_lobe' not in t1['reactive']['alerts']

            t2 = eng.reactive.update(
                retract_facts = ['dominant_hemisphere:left'],
                assert_facts = ['dominant_hemisphere:right'],
            )
            assert 'neuro:lateralization_discordant:left_vs_right' not in t2['alerts']
            assert 'neuro_ez:left:temporal_lobe' in t2['alerts']


def test_unified_cross_specialty_neurology_reconciliation_mycin_backtrack_and_sql_meta_queries():
    """
    Unified 6-specialty admission reconciliation on ONE shared PostgreSQL RDBMS (+ Nim parity):
      Neurology (Semio2Brain L-MTLE via include_neuro=True) x Psychiatry (home Wellbutrin, clozapine)
      x Pulmonology (home theophylline) x Oncology (home Xtandi) x Cardiology (home Eliquis, Cordarone)
      x Infectious Disease (meropenem) x CPIC PGx (HLA-B*15:02) x Nephrology (CrCl 38).
    Verifies reconcile_home_meds=True closes the outpatient home_med role-gating blind spot across
    MED-RT, OnSIDES, PK-DDI, and MYCIN ASM backtracking without falsely vetoing safe regimens, plus
    quantitative SQL Bayesian log-odds lateralization and cross-KB seizure coverage auditing.
    """
    db = RDBMSCore(PostgreSQLAdapter(ephemeral = True))
    try:
        neuro_kb = load_neuro_kb(DEFAULT_NEURO_KB_PATH)
        drugs = [
            'carbamazepine', 'phenytoin', 'valproic_acid', 'levetiracetam', 'lacosamide',
            'apixaban', 'amiodarone', 'bupropion', 'clozapine', 'theophylline',
            'enzalutamide', 'meropenem', 'cefepime', 'imipenem',
        ]
        # Attach ALL 7 safety + neuro KBs with unified home-med reconciliation enabled
        eng_sql = attach_clinical_safety(
            neuro_kb, drug_filter = drugs, reconcile_home_meds = True, backend = db,
        )
        eng_nim = eng_sql.with_backend('nim')

        # Outpatient home_medications stay naturally in patient_profile (NOT manually promoted to active_intervention!)
        case_kwargs = dict(
            present = ['epigastric', 'automatisms_oral', 'dystonic', 'postictal_aphasia', 'postictal_nose_wiping'],
            backward_facts = {'patient.focal_epilepsy': True},
            backward_goals = ('therapy.regimen',),
            patient_profile = dict(
                age_years = 71, sex = 'male', weight_kg = 68.0, height_cm = 172.0,
                home_medications = ['eliquis', 'cordarone', 'wellbutrin', 'theophylline', 'xtandi'],
                pgx = {'HLA-B': '15:02_positive', 'CYP2C9': 'normal_metabolizer'},
            ),
            reactive_facts = [
                'dominant_hemisphere:left',
                'semio_side:dystonic:right',
                'semio_side:postictal_nose_wiping:left',
                'drug:clozapine',
                'drug:meropenem',
            ],
            measurements = dict(cockcroft_gault_crcl = 38.0, egfr = 39.0),
        )

        out_sql = eng_sql.run(**case_kwargs)
        out_nim = eng_nim.run(**case_kwargs)
        assert out_sql['reactive']['alerts'] == out_nim['reactive']['alerts']
        assert out_sql['safety_backtrack']['selected_regimen'] == out_nim['safety_backtrack']['selected_regimen']

        # 1. Unified reconciliation fires MED-RT CIs on home meds (bupropion, theophylline), home x home PK-DDI
        #    (apixaban x enzalutamide), AND OnSIDES ADE on ordered drug:meropenem — across 6 specialties!
        alerts = set(out_sql['reactive']['alerts'])
        assert {
            'neuro_ez:left:temporal_lobe',                        # Neurology (Semio2Brain)
            'contraindication:bupropion:ci_with:seizures',        # Psychiatry home med (MED-RT)
            'iatrogenic_ade:bupropion:wp:seizure',                # Psychiatry home med (OnSIDES)
            'contraindication:clozapine:ci_with:epilepsy',        # Psychiatry ordered med (MED-RT)
            'iatrogenic_ade:clozapine:bw:seizure',                # Psychiatry ordered med (OnSIDES BW)
            'contraindication:theophylline:ci_with:seizures',     # Pulmonology home med (MED-RT)
            'iatrogenic_ade:enzalutamide:wp:seizure',             # Oncology home med (OnSIDES)
            'pk_avoid:apixaban:cyp3a4_cyp_ind:enzalutamide',      # Cardiology x Oncology home x home PK-DDI!
            'iatrogenic_ade:meropenem:wp:seizure',                # ID ordered drug:meropenem (OnSIDES)
            'renal_dose_adjust:levetiracetam:crcl_30_49:max_dose_cap',  # Nephrology (FDA Organ Dosing)
        } <= alerts

        # 2. MYCIN closed-loop ASM backtracking STILL isolates vetoes strictly to candidate regimen drugs:
        #    background home-med alerts (bupropion, theophylline, apixaban x enzalutamide) do NOT falsely veto levetiracetam!
        sb = out_sql['safety_backtrack']
        assert sb['selected_regimen'] == 'levetiracetam'
        assert [v['regimen'] for v in sb['vetoed_candidates']] == ['carbamazepine', 'phenytoin', 'valproic_acid']
        veto_by_drug = {v['regimen']: set(v['veto_alerts']) for v in sb['vetoed_candidates']}
        assert {'pgx_avoid:carbamazepine:hla_b:strong', 'pk_avoid:apixaban:cyp3a4_cyp_ind:carbamazepine'} <= veto_by_drug['carbamazepine']
        assert {'pgx_avoid:phenytoin:hla_b:strong', 'pk_avoid:apixaban:cyp3a4_cyp_ind:phenytoin'} <= veto_by_drug['phenytoin']
        assert 'pk_avoid:valproic_acid:carbapenem_valproate_clearance:meropenem' in veto_by_drug['valproic_acid']

        # Zero ghost vetoed-regimen pollution in live reactive state or PostgreSQL working memory!
        for vetoed_asm in ('carbamazepine', 'phenytoin', 'valproic_acid', 'lacosamide'):
            assert not any(vetoed_asm in a for a in alerts), f'Ghost vetoed ASM alert leaked: {vetoed_asm}'
        rh = eng_sql.reactive._handle
        live_regimen_facts = [
            r[0] for r in db.adapter.fetchall(
                "SELECT fact_key FROM v_r_live_facts WHERE handle_id = ? AND fact_key LIKE 'therapy.regimen:%'",
                (rh,),
            )
        ]
        assert live_regimen_facts == ['therapy.regimen:levetiracetam']

        # Unified v_r_active_alerts returns BOTH propositional safety alerts AND polymorphic neuro_ez in 1 SQL query
        view_alert_rows = db.adapter.fetchall(
            'SELECT alert, source FROM v_r_active_alerts WHERE handle_id = ?',
            (rh,),
        )
        assert {a for a, _ in view_alert_rows} == alerts
        assert ('neuro_ez:left:temporal_lobe', 'pattern') in view_alert_rows
        assert ('pk_avoid:apixaban:cyp3a4_cyp_ind:enzalutamide', 'propositional') in view_alert_rows

        # Immutable demographic covariates (age_years=71 vs PK_AGE_ADULT_LT_65) do not pollute v_r_dormant_numeric_gates
        dormant_meas = {
            r[0] for r in db.adapter.fetchall(
                'SELECT DISTINCT meas_key FROM v_r_dormant_numeric_gates WHERE handle_id = ?',
                (rh,),
            )
        }
        assert 'age_years' not in dormant_meas
        assert {'cockcroft_gault_crcl', 'egfr'} <= dormant_meas

        # Verify CYP2C9 phenoconversion still fires when phenytoin is explicitly screened alongside home Cordarone
        pk_eng = build_pk_ddi_engine(backend = db)
        pht_scr = screen_clinical_medications(
            'phenytoin', home_medications = ['cordarone'],
            pgx = {'CYP2C9': 'normal_metabolizer'}, pk_engine = pk_eng,
        )
        assert 'pk_phenoconversion:phenytoin:cyp2c9_poor_metabolizer:amiodarone' in pht_scr['alerts']

        # 3. Verify screen_clinical_medications(reconcile_home_meds=True) vs default False isolation
        ci_eng = build_contraindications_engine(backend = db)
        ade_eng = build_ades_engine(backend = db)
        pgx_eng = build_pharmacogenomics_engine(backend = db)
        org_eng = build_organ_dosing_engine(backend = db)
        scr_iso = screen_clinical_medications(
            'levetiracetam',
            home_medications = ['wellbutrin', 'theophylline', 'eliquis', 'xtandi'],
            conditions = ['seizures'],
            reconcile_home_meds = False,
            ci_engine = ci_eng, ade_engine = ade_eng, pgx_engine = pgx_eng, organ_engine = org_eng, pk_engine = pk_eng,
        )
        assert 'contraindication:bupropion:ci_with:seizures' not in scr_iso['alerts']
        assert 'pk_avoid:apixaban:cyp3a4_cyp_ind:enzalutamide' not in scr_iso['alerts']

        scr_unified = screen_clinical_medications(
            'levetiracetam',
            home_medications = ['wellbutrin', 'theophylline', 'eliquis', 'xtandi'],
            conditions = ['seizures'],
            reconcile_home_meds = True,
            ci_engine = ci_eng, ade_engine = ade_eng, pgx_engine = pgx_eng, organ_engine = org_eng, pk_engine = pk_eng,
        )
        assert {
            'contraindication:bupropion:ci_with:seizures',
            'contraindication:theophylline:ci_with:seizures',
            'pk_avoid:apixaban:cyp3a4_cyp_ind:enzalutamide',
            'iatrogenic_ade:enzalutamide:wp:seizure',
        } <= set(scr_unified['alerts'])

        # 4. SQL Meta-Query A: Quantitative Bayesian log-odds lateralization breaks a boolean Rete discordance tie
        st_disc = eng_sql.reactive.update(assert_facts = ['semio_side:head_version:left'])
        assert 'neuro:lateralization_discordant:left_vs_right' in st_disc['alerts']
        assert 'neuro_ez:left:temporal_lobe' not in st_disc['alerts']

        lat_logodds_sql = """
        SELECT sa.a1 AS hemi,
               COUNT(*) AS n_signs,
               CAST(ROUND(SUM(CAST(kf.fact_val AS NUMERIC)), 3) AS DOUBLE PRECISION) AS total_log_odds
        FROM r_session_atoms sa
        JOIN r_sessions s ON s.handle_id = sa.handle_id
        JOIN r_kb_facts kf ON kf.kb_id = s.kb_id AND kf.pred = 'semio_lat_logodds' AND kf.a1 = sa.a2
        WHERE sa.handle_id = ? AND sa.pred = 'hemi_support'
        GROUP BY sa.a1
        ORDER BY total_log_odds DESC
        """
        lat_rows = db.adapter.fetchall(lat_logodds_sql, (eng_sql.reactive._handle,))
        assert lat_rows[0][0] == 'left' and lat_rows[0][1] == 3 and lat_rows[0][2] > 9.0
        assert lat_rows[1][0] == 'right' and lat_rows[1][1] == 1 and lat_rows[1][2] < 2.0

        # 5. SQL Meta-Query B: Cross-KB seizure coverage audit (OnSIDES seizure ADEs missing from MED-RT CI)
        gap_sql = """
        WITH
        onsides_sz(drug) AS (
            SELECT DISTINCT split_part(alert, ':', 2)
            FROM r_alerts
            WHERE alert LIKE 'iatrogenic_ade:%:seizure'
        ),
        medrt_sz(drug) AS (
            SELECT DISTINCT split_part(alert, ':', 2)
            FROM r_alerts
            WHERE alert LIKE 'contraindication:%:ci_with:seizures'
               OR alert LIKE 'contraindication:%:ci_with:epilepsy'
        )
        SELECT drug FROM onsides_sz WHERE drug NOT IN (SELECT drug FROM medrt_sz) ORDER BY drug
        """
        onsides_only = {r[0] for r in db.adapter.fetchall(gap_sql)}
        assert len(onsides_only) >= 70
        assert {'enzalutamide', 'meropenem', 'ertapenem', 'tramadol', 'citalopram', 'haloperidol'} <= onsides_only
    finally:
        db.close()


def test_neuro_safety_supplement_mycin_vetoes_and_remaining_propagation_gap():
    """
    Verifies the FDA/ILAE neuro-safety supplement (cefepime CKD NCSE, imipenem seizure threshold,
    and myoclonic sodium-channel-blocker aggravation with live MYCIN backtracking on Nim & PostgreSQL),
    plus the remaining documented engine gap (bag-of-findings temporal seizure propagation).
    """
    db = RDBMSCore(PostgreSQLAdapter(ephemeral = True))
    try:
        # Compose via include_neuro=True + reconcile_home_meds=True on an empty base bundle + neuro backward ladder
        neuro_kb = load_neuro_kb(DEFAULT_NEURO_KB_PATH)
        eng_sql = attach_clinical_safety(
            dict(name = 'neuro_safety_test', backward = neuro_kb['backward'], reactive = dict(binds = [], rules = [])),
            include_neuro = True,
            reconcile_home_meds = True,
            drug_filter = ['carbamazepine', 'phenytoin', 'valproic_acid', 'levetiracetam', 'cefepime', 'imipenem', 'meropenem'],
            backend = db,
        )
        eng_nim = eng_sql.with_backend('nim')

        # 1. Cefepime in severe CKD (CrCl 22) + Imipenem in active seizures -> neuro_avoid fires on Nim & PostgreSQL
        ckd_kwargs = dict(
            present = ['epigastric', 'automatisms_oral'],
            reactive_facts = ['drug:cefepime', 'drug:imipenem'],
            measurements = dict(cockcroft_gault_crcl = 22.0, egfr = 22.0),
        )
        out_sql = eng_sql.run(**ckd_kwargs)
        out_nim = eng_nim.run(**ckd_kwargs)
        assert out_sql['reactive']['alerts'] == out_nim['reactive']['alerts']
        assert {
            'neuro_avoid:cefepime:ckd_neurotoxicity_ncse:egfr_lt_30',
            'neuro_avoid:imipenem:seizure_threshold:seizures',
        } <= set(out_sql['reactive']['alerts'])

        # 2. Myoclonic epilepsy (JME / Dravet channelopathy paradox): MYCIN vetoes carbamazepine & phenytoin -> selects valproic_acid
        #    (and when meropenem is co-prescribed, vetoes valproic_acid too -> selects levetiracetam!)
        myo_kwargs = dict(
            present = ['myoclonic'],
            backward_facts = {'patient.focal_epilepsy': True},
            backward_goals = ('therapy.regimen',),
        )
        myo_sql = eng_sql.run(**myo_kwargs)
        myo_nim = eng_nim.run(**myo_kwargs)
        assert myo_sql['safety_backtrack']['selected_regimen'] == 'valproic_acid'
        assert myo_nim['safety_backtrack']['selected_regimen'] == 'valproic_acid'
        assert [v['regimen'] for v in myo_sql['safety_backtrack']['vetoed_candidates']] == ['carbamazepine', 'phenytoin']
        assert 'neuro_avoid:carbamazepine:myoclonic_aggravation:na_channel_blocker' in myo_sql['safety_backtrack']['vetoed_candidates'][0]['veto_alerts']

        myo_mero = eng_sql.run(**myo_kwargs, reactive_facts = ['drug:meropenem'])
        assert myo_mero['safety_backtrack']['selected_regimen'] == 'levetiracetam'
        assert [v['regimen'] for v in myo_mero['safety_backtrack']['vetoed_candidates']] == ['carbamazepine', 'phenytoin', 'valproic_acid']

        # 3. Remaining documented engine gap: bag-of-findings seizure propagation (occipital onset spreading to temporal)
        prop_unweighted = localize_seizure(['visual_elementary', 'automatisms_oral', 'dystonic', 'epigastric'], backend = db)
        assert prop_unweighted['top_lobes'][0]['hypothesis_id'] == 'temporal_lobe'

        prop_weighted = localize_seizure([
            dict(semiology = 'visual_elementary', cf = 1.0),
            dict(semiology = 'automatisms_oral', cf = 0.35),
            dict(semiology = 'dystonic', cf = 0.35),
            dict(semiology = 'epigastric', cf = 0.35),
        ], backend = db)
        assert prop_weighted['top_lobes'][0]['hypothesis_id'] == 'occipital_lobe'
        assert prop_weighted['concluded_lobes'] == []
        assert prop_weighted['top_lobes'][0]['negative_score'] == -34.0
    finally:
        db.close()


def test_longitudinal_expert_session_safety_backtracking_tms_and_recovery():
    """
    Verifies closed-loop MYCIN safety backtracking inside longitudinal ExpertSession.update()
    across PostgreSQL and Nim with zero regimen thrashing, zero scratch-probe bleed in PostgreSQL views,
    full incremental TMS retraction/recovery, and snapshot/restore fidelity:
      Turn 1: Focal L-MTLE, no PGx/DDI yet -> carbamazepine clears
      Turn 2: HLA-B*15:02 + home Eliquis/Cordarone + ordered meropenem + CrCl 38 -> backtracks to levetiracetam
      Turn 3: CrCl drops 38 -> 28 -> stays levetiracetam with ZERO regimen thrashing (only renal tier updates)
      Turn 4: Retract drug:meropenem -> automatically recovers higher-CF valproic_acid cleanly via TMS!
    """
    db = RDBMSCore(PostgreSQLAdapter(ephemeral = True))
    try:
        neuro_kb = load_neuro_kb(DEFAULT_NEURO_KB_PATH)
        drugs = [
            'carbamazepine', 'phenytoin', 'valproic_acid', 'levetiracetam', 'lacosamide',
            'apixaban', 'amiodarone', 'meropenem',
        ]
        eng_sql = attach_clinical_safety(
            neuro_kb, drug_filter = drugs, reconcile_home_meds = True, backend = db,
        )
        eng_nim = eng_sql.with_backend('nim')

        sess_sql = eng_sql.start_session(
            session_id = 'epilepsy_longitudinal_sql',
            backward_goals = ('therapy.regimen',),
            patient_profile = dict(age_years = 71, sex = 'male', weight_kg = 68.0, height_cm = 172.0),
        )
        sess_nim = eng_nim.start_session(
            session_id = 'epilepsy_longitudinal_nim',
            backward_goals = ('therapy.regimen',),
            patient_profile = dict(age_years = 71, sex = 'male', weight_kg = 68.0, height_cm = 172.0),
        )

        # Turn 1: Uncomplicated L-MTLE -> carbamazepine clears immediately
        t1_kwargs = dict(
            present = ['epigastric', 'automatisms_oral', 'dystonic', 'postictal_aphasia', 'postictal_nose_wiping'],
            backward_facts = {'patient.focal_epilepsy': True},
            reactive_facts = ['dominant_hemisphere:left', 'semio_side:dystonic:right', 'semio_side:postictal_nose_wiping:left'],
            measurements = dict(cockcroft_gault_crcl = 38.0, egfr = 39.0),
        )
        r1_sql = sess_sql.update(**t1_kwargs)
        r1_nim = sess_nim.update(**t1_kwargs)
        assert r1_sql['reactive']['alerts'] == r1_nim['reactive']['alerts']
        assert r1_sql['safety_backtrack']['status'] == 'initial_regimen_cleared'
        assert r1_sql['safety_backtrack']['selected_regimen'] == 'carbamazepine'
        assert 'neuro_ez:left:temporal_lobe' in r1_sql['reactive']['alerts']
        sh = sess_sql._reactive._handle
        assert db.adapter.fetchall(
            "SELECT fact_key FROM v_r_live_facts WHERE handle_id = ? AND fact_key LIKE 'therapy.regimen:%'",
            (sh,),
        ) == [('therapy.regimen:carbamazepine',)]

        # Turn 2: HLA-B*15:02 + home Eliquis/Cordarone + meropenem arrive -> atomic backtrack to levetiracetam
        t2_kwargs = dict(
            patient_profile = dict(
                home_medications = ['eliquis', 'cordarone'],
                pgx = {'HLA-B': '15:02_positive', 'CYP2C9': 'normal_metabolizer'},
            ),
            reactive_facts = ['drug:meropenem'],
        )
        r2_sql = sess_sql.update(**t2_kwargs)
        r2_nim = sess_nim.update(**t2_kwargs)
        assert r2_sql['reactive']['alerts'] == r2_nim['reactive']['alerts']
        assert r2_sql['safety_backtrack']['status'] == 'backtracked_to_safe_alternative'
        assert r2_sql['safety_backtrack']['selected_regimen'] == 'levetiracetam'
        assert r2_nim['safety_backtrack']['selected_regimen'] == 'levetiracetam'
        assert [v['regimen'] for v in r2_sql['safety_backtrack']['vetoed_candidates']] == [
            'carbamazepine', 'phenytoin', 'valproic_acid',
        ]
        alerts_t2 = set(r2_sql['reactive']['alerts'])
        assert {
            'neuro_ez:left:temporal_lobe',
            'renal_dose_adjust:levetiracetam:crcl_30_49:max_dose_cap',
            'iatrogenic_ade:meropenem:wp:seizure',
        } <= alerts_t2
        for vetoed_asm in ('carbamazepine', 'phenytoin', 'valproic_acid', 'lacosamide'):
            assert not any(vetoed_asm in a for a in alerts_t2)

        # Scratch probe was reset: ZERO stray alerts or facts from probe handle in PostgreSQL views!
        assert db.adapter.fetchall(
            "SELECT fact_key FROM v_r_live_facts WHERE handle_id = ? AND fact_key LIKE 'therapy.regimen:%'",
            (sh,),
        ) == [('therapy.regimen:levetiracetam',)]
        all_db_alerts = db.adapter.fetchall('SELECT handle_id, alert FROM v_r_active_alerts')
        assert {h for h, _ in all_db_alerts} == {sh}
        assert {a for _, a in all_db_alerts} == alerts_t2

        # Explain trace on longitudinal session renders [Safety Backtracking] with veto rule lineage
        t2_trace = sess_sql.explain_trace(r2_sql, title = 'Turn 2 Longitudinal Backtrack')
        assert '[Safety Backtracking]' in t2_trace
        assert 'selected=levetiracetam' in t2_trace
        assert 'CPIC_AVOID_carbamazepine__hla_b' in t2_trace

        # Turn 3: CrCl drops 38 -> 28 -> stays levetiracetam with ZERO regimen thrashing in TMS events!
        r3_sql = sess_sql.update(measurements = dict(cockcroft_gault_crcl = 28.0, egfr = 28.0))
        r3_nim = sess_nim.update(measurements = dict(cockcroft_gault_crcl = 28.0, egfr = 28.0))
        assert r3_sql['reactive']['alerts'] == r3_nim['reactive']['alerts']
        assert r3_sql['safety_backtrack']['selected_regimen'] == 'levetiracetam'
        assert 'renal_dose_adjust:levetiracetam:crcl_30_49:max_dose_cap' not in r3_sql['reactive']['alerts']
        assert 'renal_dose_adjust:levetiracetam:crcl_lt_30:max_dose_cap' in r3_sql['reactive']['alerts']
        t3_new_tms_rules = {
            ev['rule_id'] for ev in r3_sql['reactive']['tms_events'][len(r2_sql['reactive']['tms_events']):]
        }
        assert len(t3_new_tms_rules) >= 2
        assert not any('carbamazepine' in r or 'phenytoin' in r or 'valproic_acid' in r for r in t3_new_tms_rules)

        # Snapshot/restore preserves safety_backtrack and committed regimen across turns
        snap = sess_sql.snapshot()
        restored = type(sess_sql).from_dict(eng_sql, snap)
        assert restored.last_result['safety_backtrack']['selected_regimen'] == 'levetiracetam'

        # Turn 4: Stop meropenem -> higher-CF valproic_acid is unblocked & cleanly replaces levetiracetam!
        r4_sql = sess_sql.update(retract_reactive_facts = ['drug:meropenem'])
        r4_nim = sess_nim.update(retract_reactive_facts = ['drug:meropenem'])
        r4_restored = restored.update(retract_reactive_facts = ['drug:meropenem'])
        assert r4_sql['reactive']['alerts'] == r4_nim['reactive']['alerts'] == r4_restored['reactive']['alerts']
        assert r4_sql['safety_backtrack']['selected_regimen'] == 'valproic_acid'
        assert r4_nim['safety_backtrack']['selected_regimen'] == 'valproic_acid'
        assert [v['regimen'] for v in r4_sql['safety_backtrack']['vetoed_candidates']] == ['carbamazepine', 'phenytoin']
        assert 'renal_dose_adjust:levetiracetam:crcl_lt_30:max_dose_cap' not in r4_sql['reactive']['alerts']
        assert 'iatrogenic_ade:meropenem:wp:seizure' not in r4_sql['reactive']['alerts']
        assert db.adapter.fetchall(
            "SELECT fact_key FROM v_r_live_facts WHERE handle_id = ? AND fact_key LIKE 'therapy.regimen:%'",
            (sh,),
        ) == [('therapy.regimen:valproic_acid',)]
    finally:
        db.close()
