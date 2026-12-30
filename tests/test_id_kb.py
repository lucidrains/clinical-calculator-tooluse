import pytest

from clinical_calculator_tooluse.calculators import (
    CentorRecommendation,
    DukeISCVIDClass,
    LRINECRisk,
    MASCCRisk,
    PittRisk,
    QSOFARisk,
    SOFASeverity,
    VancomycinAUCTier,
    centor_mcisaac,
    duke_iscvid_2023,
    lrinec_score,
    mascc_febrile_neutropenia,
    pitt_bacteremia_score,
    qsofa,
    sofa_score,
    vancomycin_auc_pk,
)
from clinical_calculator_tooluse.expert_engine import audit_expert_kb
from clinical_calculator_tooluse.id_kb import (
    DEFAULT_ID_KB_PATH,
    build_id_engine,
    check_id_safety,
    load_id_kb,
)
from clinical_calculator_tooluse.rdbms_engine import PostgreSQLAdapter


def _pg_available() -> bool:
    try:
        ad = PostgreSQLAdapter(ephemeral = True)
        ad.close()
        return True
    except Exception:
        return False


def test_id_kb_provenance_and_audit():
    assert DEFAULT_ID_KB_PATH.exists()
    kb = load_id_kb()
    stats = kb['provenance']['stats']
    assert stats['eucast_total'] >= 1000
    assert stats['eucast_mic_systemic'] >= 550
    assert stats['eucast_mic_meningitis'] >= 10
    assert stats['eucast_disk_systemic'] >= 400
    assert stats['who_aware_total'] >= 300
    assert stats['who_aware_access'] >= 70
    assert stats['who_aware_watch'] >= 100
    assert stats['who_aware_reserve'] >= 20
    assert stats['doid_terms'] >= 500
    assert stats['doid_isa_edges'] >= 500

    report = audit_expert_kb(kb, require_provenance = True)
    assert report.ok, report.summary()
    assert not report.warnings, report.summary()


def test_id_calculators_accuracy():
    # 1. Sepsis-3 SOFA
    s_norm = sofa_score(pao2 = 95, fio2 = 0.21, platelets = 240, bilirubin = 0.8, map_mmhg = 82, gcs = 15, serum_creatinine = 0.9)
    assert s_norm.score == 0 and not s_norm.sepsis3_criteria_met and s_norm.classification == SOFASeverity.LOW

    s_crit = sofa_score(
        pao2 = 75, fio2 = 80, fio2_unit = '%', mechanical_ventilation = True,  # P/F=93.75 -> 4
        platelets = 42,             # <50 -> 3
        bilirubin = 3.2,            # 2-5.9 -> 2
        norepinephrine_mcg_kg_min = 0.15,  # >0.1 -> 4
        gcs = 10,                   # 10-12 -> 2
        serum_creatinine = 2.4,     # 2.0-3.4 -> 2
        baseline_sofa = 1,
    )
    assert (s_crit.respiration, s_crit.coagulation, s_crit.liver, s_crit.cardiovascular, s_crit.cns, s_crit.renal) == (4, 3, 2, 4, 2, 2)
    assert s_crit.score == 17 and s_crit.delta_sofa == 16 and s_crit.sepsis3_criteria_met and s_crit.classification == SOFASeverity.CRITICAL

    # 2. qSOFA
    assert qsofa(respiratory_rate = 18, sbp = 122, gcs = 15).score == 0
    q2 = qsofa(respiratory_rate = 26, sbp = 92, gcs = 13)
    assert q2.score == 3 and q2.classification == QSOFARisk.HIGH

    # 3. Modified Centor / McIsaac
    c_adult = centor_mcisaac(age_years = 52, fever_history = True, absence_of_cough = True)
    assert c_adult.score == 1 and c_adult.recommendation == CentorRecommendation.NO_TEST_NO_ABX
    c_child = centor_mcisaac(
        age_years = 9, tonsillar_exudates_or_swelling = True,
        tender_anterior_cervical_adenopathy = True, fever_history = True, absence_of_cough = True,
    )
    assert c_child.score == 5 and c_child.recommendation == CentorRecommendation.RADT_OR_EMPIRIC

    # 4. LRINEC (including mg/dL CRP conversion!)
    lr_hi = lrinec_score(
        crp = 18.0, crp_unit = 'mg/dL',  # 180 mg/L -> +4
        wbc_k = 27.0,                    # >25 -> +2
        hemoglobin_g_dl = 10.4,          # <11 -> +2
        sodium_meq_l = 131.0,            # <135 -> +2
        serum_creatinine = 2.1,          # >1.6 -> +2
        glucose = 210.0,                 # >180 -> +1 => total 13
    )
    assert lr_hi.score == 13 and lr_hi.classification == LRINECRisk.HIGH
    lr_lo = lrinec_score(crp = 20.0, wbc_k = 9.0, hemoglobin_g_dl = 14.0, sodium_meq_l = 140.0, serum_creatinine = 0.9, glucose = 105.0)
    assert lr_lo.score == 0 and lr_lo.classification == LRINECRisk.LOW

    # 5. 2023 Duke-ISCVID Infective Endocarditis
    d_def = duke_iscvid_2023(major_microbiologic = True, major_imaging = True)
    assert d_def.major_count == 2 and d_def.classification == DukeISCVIDClass.DEFINITE
    d_pos = duke_iscvid_2023(major_microbiologic = True, minor_fever_gte_38 = True, minor_predisposition = True)
    assert d_pos.classification == DukeISCVIDClass.POSSIBLE
    d_rej = duke_iscvid_2023(minor_fever_gte_38 = True)
    assert d_rej.classification == DukeISCVIDClass.REJECTED

    # 6. MASCC Febrile Neutropenia
    m_low = mascc_febrile_neutropenia(burden_of_illness = 'none_or_mild', age_lt_60 = True)
    assert m_low.score == 26 and m_low.classification == MASCCRisk.LOW
    m_hi = mascc_febrile_neutropenia(burden_of_illness = 'severe_or_moribund', no_hypotension = False, outpatient_status = False, age_lt_60 = False)
    assert m_hi.score == 11 and m_hi.classification == MASCCRisk.HIGH

    # 7. Pitt Bacteremia Score
    p_crit = pitt_bacteremia_score(temperature_c = 40.2, hypotension = True, mechanical_ventilation = True, mental_status = 'stuporous')
    assert p_crit.score == 8 and p_crit.classification == PittRisk.CRITICAL
    assert pitt_bacteremia_score().score == 0

    # 8. 2020 IDSA/ASHP Vancomycin 2-level Sawchuk-Zaske AUC/MIC PK
    # 1250 mg q12h over 1.5h, C1=32 at t1=2.5h, C2=14 at t2=11.5h -> ke = ln(32/14)/9 = 0.09184/hr, t1/2 ~ 7.55h
    v_opt = vancomycin_auc_pk(
        dose_mg = 1250, interval_hours = 12, infusion_hours = 1.5,
        c1_peak_mg_l = 32.0, t1_hours_post_start = 2.5,
        c2_trough_mg_l = 14.0, t2_hours_post_start = 11.5,
        mic_mg_l = 1.0,
    )
    assert v_opt.ke_per_hr == pytest.approx(0.0918, abs = 1e-3)
    assert v_opt.half_life_hr == pytest.approx(7.55, abs = 0.05)
    assert 400.0 <= v_opt.auc24_mg_h_l <= 600.0
    assert v_opt.classification == VancomycinAUCTier.THERAPEUTIC

    v_mic2 = vancomycin_auc_pk(
        dose_mg = 1250, interval_hours = 12, infusion_hours = 1.5,
        c1_peak_mg_l = 32.0, t1_hours_post_start = 2.5,
        c2_trough_mg_l = 14.0, t2_hours_post_start = 11.5,
        mic_mg_l = 2.0,
    )
    assert v_mic2.classification == VancomycinAUCTier.ALT_AGENT_MIC2


def test_eucast_2026_dynamic_breakpoints_who_aware_hiv_oi_and_backtracking_nim_postgres_parity():
    backends = ['nim']
    if _pg_available():
        backends.append('postgresql')

    results = {}
    for bname in backends:
        eng = build_id_engine(backend = bname)
        try:
            # 1. Simultaneous EUCAST 2026 MIC panel via organism taxonomy inheritance (escherichia_coli -> enterobacterales)
            #    ceftriaxone MIC 4.0 (>2 R), cefepime MIC 2.0 (1<2<=4 I high-dose), meropenem MIC 0.25 (<=2 S)
            r_ast = check_id_safety(
                drugs = ['ceftriaxone', 'cefepime', 'meropenem'],
                organisms = ['escherichia_coli'],
                measurements = dict(mic_ceftriaxone = 4.0, mic_cefepime = 2.0, mic_meropenem = 0.25),
                engine = eng,
            )
            assert 'id_avoid:ceftriaxone:eucast_mic_resistant:enterobacterales_gt_2' in r_ast['avoid_alerts']
            assert 'id_caution:cefepime:eucast_increased_exposure_i:enterobacterales_high_dose_required' in r_ast['caution_alerts']
            assert r_ast['outputs']['eucast_ast_ceftriaxone']['value'] == 'R_mic_gt_2'
            assert r_ast['outputs']['eucast_ast_cefepime']['value'] == 'I_high_dose_gt_1_lte_4'
            assert r_ast['outputs']['eucast_ast_meropenem']['value'] == 'S_mic_lte_2'
            assert r_ast['outputs']['who_aware_ceftriaxone']['value'] == 'Watch_stewardship_monitor'

            # 2. EUCAST 2026 Strict Meningitis Override triggered via DOID closure (streptococcal_meningitis -> bacterial_meningitis)!
            #    S. pneumoniae penicillin MIC 0.5: Category I in pneumonia (<=1), but RESISTANT in meningitis (>0.06)!
            eng.reactive.reset()
            rm1 = eng.reactive.update(
                assert_facts = ['organism:streptococcus_pneumoniae', 'drug:penicillin_g', 'condition:streptococcal_meningitis'],
                measurements = dict(mic_penicillin_g = 0.5),
            )
            assert 'id_cond:bacterial_meningitis' in rm1['facts']
            assert 'id_avoid:penicillin_g:eucast_meningitis_mic_resistant:streptococcus_pneumoniae_gt_0.06' in rm1['alerts']
            assert rm1['outputs']['eucast_ast_penicillin_g']['value'] == 'R_meningitis_mic_gt_0.06'

            # Retract meningitis -> reverts cleanly to systemic Category I via TMS!
            rm2 = eng.reactive.update(retract_facts = ['condition:streptococcal_meningitis'])
            assert not any('meningitis' in a for a in rm2['alerts'])
            assert rm2['outputs']['eucast_ast_penicillin_g']['value'] == 'I_high_dose_gt_0.06_lte_1'

            # 3. EUCAST 2026 Disk Diffusion (opposite direction: zone < R mm -> Resistant) + Antifungal MIC
            r_disk = check_id_safety(
                drugs = ['ceftriaxone'],
                organisms = ['escherichia_coli'],
                measurements = dict(disk_ceftriaxone = 18.0),  # EUCAST 2026 R < 22 mm
                engine = eng,
            )
            assert any(a.startswith('id_avoid:ceftriaxone:eucast_disk_resistant:enterobacterales_lt_') for a in r_disk['avoid_alerts'])

            r_fung = check_id_safety(
                drugs = ['fluconazole', 'micafungin'],
                organisms = ['candida_albicans'],
                measurements = dict(mic_fluconazole = 8.0, mic_micafungin = 0.016),
                engine = eng,
            )
            assert 'id_avoid:fluconazole:eucast_mic_resistant:candida_albicans_gt_4' in r_fung['avoid_alerts']
            assert r_fung['outputs']['eucast_ast_micafungin']['value'] == 'S_mic_lte_0.03'

            # 4. WHO AWaRe 2023 Reserve stratified not_present stewardship guard
            eng.reactive.reset()
            rw1 = eng.reactive.update(assert_facts = ['drug:cefiderocol', 'drug:amoxicillin'])
            assert 'id_stewardship:who_aware_reserve_review:cefiderocol:requires_mdr_or_id_approval' in rw1['alerts']
            assert rw1['outputs']['who_aware_amoxicillin']['value'] == 'Access_first_line_preferred'
            rw2 = eng.reactive.update(assert_facts = ['id_state:stewardship_approved'])
            assert not any('who_aware_reserve_review' in a for a in rw2['alerts'])
            assert rw2['outputs']['who_aware_cefiderocol']['value'] == 'Reserve_mdr_stewardship_approved'

            # 5. NIH/CDC HIV OI CD4 Prophylaxis Gap Engine + TMS retraction upon starting Bactrim & Zithromax
            eng.reactive.reset()
            rh1 = eng.reactive.update(assert_facts = ['condition:hiv'], measurements = dict(cd4_count = 40.0))
            assert {'id_oi_prophylaxis_gap:pjp:cd4_lt_200', 'id_oi_prophylaxis_gap:toxoplasmosis:cd4_lt_100', 'id_oi_prophylaxis_gap:mac:cd4_lt_50'} <= set(rh1['alerts'])
            rh2 = eng.reactive.update(assert_facts = ['home_med:bactrim'])
            assert 'id_oi_prophylaxis_gap:pjp:cd4_lt_200' not in rh2['alerts']
            assert 'id_oi_prophylaxis_gap:toxoplasmosis:cd4_lt_100' not in rh2['alerts']
            assert 'id_oi_prophylaxis_gap:mac:cd4_lt_50' in rh2['alerts']
            rh3 = eng.reactive.update(assert_facts = ['home_med:zithromax'])
            assert not any(a.startswith('id_oi_prophylaxis_gap:') for a in rh3['alerts'])

            # 6. Engine-native qSOFA, LRINEC, and 2023 Duke-ISCVID
            r_scores = check_id_safety(
                conditions = ['suspected_infection', 'suspected_nsti'],
                reactive_facts = ['duke_major:micro', 'duke_major:echo'],
                measurements = dict(
                    respiratory_rate = 26, systolic_bp = 92, gcs = 13,
                    crp_mg_l = 180, wbc_k = 27, hemoglobin_g_dl = 10.5,
                    sodium = 131, serum_creatinine = 2.0, glucose_mg_dl = 210,
                ),
                engine = eng,
            )
            assert r_scores['qsofa_score'] == pytest.approx(3.0)
            assert r_scores['lrinec_score'] == pytest.approx(13.0)
            assert r_scores['duke_major_count'] == pytest.approx(2.0)
            assert r_scores['outputs']['duke_iscvid_class']['value'] == 'definite_infective_endocarditis'

            # 7. MYCIN Backtracking Ladders:
            # 7a. MRSA Pneumonia + SSRI (zoloft -> sertraline) + Vancomycin MIC 4.0 (>2):
            #     Vetoes daptomycin (surfactant) -> linezolid (SSRI) -> vancomycin (EUCAST MIC>2) -> selects ceftaroline!
            bt_mrsa = eng.run(
                backward_goals = ('therapy.regimen',),
                backward_facts = {'patient.mrsa_pneumonia_tx': True},
                reactive_facts = ['condition:klebsiella_pneumonia', 'home_med:zoloft', 'organism:staphylococcus_aureus'],
                measurements = dict(mic_vancomycin = 4.0),
            )['safety_backtrack']
            assert bt_mrsa['selected_regimen'] == 'ceftaroline'
            assert {v['regimen'] for v in bt_mrsa['vetoed_candidates']} == {'daptomycin', 'linezolid', 'vancomycin'}

            # 7b. Bacterial Meningitis (DOID streptococcal_meningitis + S. pneumoniae penicillin MIC 0.5 + ceftriaxone MIC 2.0):
            #     Multi-drug regimen_drug: decomposes ceftriaxone_plus_vancomycin -> vetoes penicillin_g & cro+vanc -> selects meropenem_plus_vancomycin!
            bt_men = eng.run(
                backward_goals = ('therapy.regimen',),
                backward_facts = {'patient.bacterial_meningitis_tx': True},
                reactive_facts = ['condition:streptococcal_meningitis', 'organism:streptococcus_pneumoniae'],
                measurements = dict(mic_penicillin_g = 0.5, mic_ceftriaxone = 2.0),
            )['safety_backtrack']
            assert bt_men['selected_regimen'] == 'meropenem_plus_vancomycin'
            assert {v['regimen'] for v in bt_men['vetoed_candidates']} == {'penicillin_g', 'ceftriaxone_plus_vancomycin'}

            # 7c. Enterobacterales BSI MIC-driven escalation -> ceftazidime_avibactam_plus_aztreonam!
            bt_bsi = eng.run(
                backward_goals = ('therapy.regimen',),
                backward_facts = {'patient.enterobacterales_bsi_tx': True},
                reactive_facts = ['organism:escherichia_coli'],
                measurements = dict(mic_ceftriaxone = 8.0, mic_cefepime = 16.0, mic_meropenem = 16.0),
            )['safety_backtrack']
            assert bt_bsi['selected_regimen'] == 'ceftazidime_avibactam_plus_aztreonam'
            assert {v['regimen'] for v in bt_bsi['vetoed_candidates']} == {'ceftriaxone', 'cefepime', 'meropenem'}

            # 7d. Invasive Candidiasis with endophthalmitis + C. krusei -> vetoes micafungin & fluconazole -> liposomal_amphotericin_b!
            bt_cand = eng.run(
                backward_goals = ('therapy.regimen',),
                backward_facts = {'patient.invasive_candidiasis_tx': True},
                reactive_facts = ['condition:candida_endophthalmitis', 'organism:candida_krusei'],
            )['safety_backtrack']
            assert bt_cand['selected_regimen'] == 'liposomal_amphotericin_b'
            assert {v['regimen'] for v in bt_cand['vetoed_candidates']} == {'micafungin', 'fluconazole'}

            # 8. INTERNIST-1 ID Differential
            h_men = eng.run(present = ['csf_neutrophilic_pleocytosis_low_glucose', 'nuchal_rigidity_meningismus', 'acute_fever_headache_photophobia'])
            assert h_men['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'] == 'bacterial_meningitis'

            results[bname] = dict(
                ast_alerts = sorted(r_ast['alerts']),
                rm1_alerts = sorted(rm1['alerts']),
                rm2_out = rm2['outputs']['eucast_ast_penicillin_g']['value'],
                rw1_alerts = sorted(rw1['alerts']),
                rw2_out = rw2['outputs']['who_aware_cefiderocol']['value'],
                rh1_alerts = sorted(rh1['alerts']),
                rh3_alerts = sorted(rh3['alerts']),
                scores = (r_scores['qsofa_score'], r_scores['lrinec_score'], r_scores['duke_major_count']),
                backtracks = (bt_mrsa['selected_regimen'], bt_men['selected_regimen'], bt_bsi['selected_regimen'], bt_cand['selected_regimen']),
            )
        finally:
            if hasattr(eng, 'rdbms') and eng.rdbms is not None:
                eng.rdbms.close()

    if 'postgresql' in results:
        assert results['nim'] == results['postgresql']


def test_id_postgres_sql_eucast_who_aware_and_doid_recursive_queries():
    if not _pg_available():
        pytest.skip('PostgreSQL unavailable')
    eng = build_id_engine(backend = 'postgresql')
    try:
        kb_id = eng.rdbms.reactive_kb_id(eng.reactive._handle)
        eucast_cnt, aware_reserve_cnt, doid_cnt = eng.rdbms.adapter.fetchall(
            """
            SELECT
                COUNT(*) FILTER (WHERE pred = 'eucast_mic_r') AS eucast_cnt,
                COUNT(*) FILTER (WHERE pred = 'who_aware' AND a2 = 'reserve') AS aware_reserve_cnt,
                COUNT(*) FILTER (WHERE pred = 'id_doid_isa') AS doid_cnt
            FROM r_kb_facts
            WHERE kb_id = ?
            """,
            (kb_id,),
        )[0]
        assert eucast_cnt >= 550
        assert aware_reserve_cnt >= 20
        assert doid_cnt >= 500

        # Direct SQL join across EUCAST 2026 MIC breakpoints AND WHO AWaRe 2023 inside r_kb_facts!
        reserve_entero = {
            r[0] for r in eng.rdbms.adapter.fetchall(
                """
                SELECT e.a2
                FROM r_kb_facts e
                JOIN r_kb_facts w ON w.kb_id = e.kb_id AND w.pred = 'who_aware' AND w.a1 = e.a2 AND w.a2 = 'reserve'
                WHERE e.kb_id = ? AND e.pred = 'eucast_mic_r' AND e.a1 = 'enterobacterales'
                """,
                (kb_id,),
            )
        }
        assert {'ceftazidime_avibactam', 'cefiderocol', 'aztreonam', 'colistin'} <= reserve_entero

        # Native PostgreSQL WITH RECURSIVE over DOID infectious disease ontology
        anc = [
            r[0] for r in eng.rdbms.adapter.fetchall(
                """
                WITH RECURSIVE ancestors(node) AS (
                    SELECT a2 FROM r_kb_facts WHERE kb_id = ? AND pred = 'id_doid_isa' AND a1 = 'streptococcal_meningitis'
                    UNION
                    SELECT f.a2 FROM r_kb_facts f JOIN ancestors a ON f.a1 = a.node
                    WHERE f.kb_id = ? AND f.pred = 'id_doid_isa'
                )
                SELECT node FROM ancestors ORDER BY node
                """,
                (kb_id, kb_id),
            )
        ]
        assert 'bacterial_meningitis' in anc
        assert 'bacterial_infectious_disease' in anc
    finally:
        eng.rdbms.close()
