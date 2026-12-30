from pathlib import Path
import pytest

from clinical_calculator_tooluse.calculators import (
    ALT70Recommendation,
    EASISeverity,
    IHS4Severity,
    PASISeverity,
    RegiSCARDRESSClass,
    SALTSeverity,
    SCORADSeverity,
    SCORTENRisk,
    alt70_cellulitis,
    easi,
    ihs4,
    pasi,
    regiscar_dress,
    salt_alopecia,
    scorad,
    scorten,
)
from clinical_calculator_tooluse.derm_kb import (
    DEFAULT_DERM_KB_PATH,
    UCI_CLASS_MAP,
    UCI_FEATURE_NAMES,
    build_derm_engine,
    check_derm_safety,
    load_derm_kb,
)
from clinical_calculator_tooluse.expert_engine import audit_expert_kb
from clinical_calculator_tooluse.rdbms_engine import PostgreSQLAdapter


def _pg_available() -> bool:
    try:
        ad = PostgreSQLAdapter(ephemeral = True)
        ad.close()
        return True
    except Exception:
        return False


def test_derm_kb_provenance_and_audit():
    assert DEFAULT_DERM_KB_PATH.exists()
    kb = load_derm_kb()
    stats = kb['provenance']['stats']
    assert stats['dermo_terms'] >= 3300
    assert stats['dermo_isa_edges'] >= 3700
    assert stats['uci_derm_cases'] == 366
    assert stats['uci_derm_classes'] == 6
    assert stats['unitox_derm_total'] >= 1500
    assert stats['hypotheses'] == 12
    assert stats['backward_rules'] == 10

    report = audit_expert_kb(kb, require_provenance = True)
    assert report.ok, report.summary()
    assert not report.warnings, report.summary()


def test_derm_calculators_accuracy():
    # 1. SCORTEN (Bastuji-Garin 2000)
    s0 = scorten(age = 28, heart_rate = 95, bun = 16.0, glucose = 110.0, bicarbonate = 24.0, bsa_detached_pct = 5.0)
    assert s0.score == 0 and s0.classification == SCORTENRisk.LOW
    assert s0.predicted_mortality_pct == pytest.approx(1.2, abs = 0.1)

    s4 = scorten(
        age = 58, heart_rate = 128, malignancy = True,
        bsa_detached_pct = 35.0, bun = 14.0, bun_unit = 'mmol/L',  # 14*2.801=39.2 > 28 -> +1 => total 5
        bicarbonate = 22.0, glucose = 140.0,
    )
    assert s4.score == 5 and s4.classification == SCORTENRisk.EXTREME
    assert s4.predicted_mortality_pct == pytest.approx(85.0, abs = 0.2)

    # 2. RegiSCAR DRESS (signed score including -1 penalties)
    r_neg = regiscar_dress(
        fever_gte_38_5 = False, skin_rash_suggestive_dress = False,
        biopsy_suggestive_dress = False, resolution_gte_15_days = False,
    )
    assert r_neg.score == -4 and r_neg.classification == RegiSCARDRESSClass.NO_CASE
    r_def = regiscar_dress(
        fever_gte_38_5 = True, enlarged_lymph_nodes_2_sites = True,
        atypical_lymphocytes = True, eosinophilia_grade = 'severe',
        skin_rash_extent_gt_50pct = True, skin_rash_suggestive_dress = True,
        internal_organ_involvement_count = 2, alt_causes_excluded_gte_3 = True,
    )
    assert r_def.score == 9 and r_def.classification == RegiSCARDRESSClass.DEFINITE

    # 3. ALT-70 cellulitis
    a_low = alt70_cellulitis(asymmetry = False, age = 55, wbc = 8.2, heart_rate = 78)
    assert a_low.score == 0 and a_low.recommendation == ALT70Recommendation.LOW
    a_hi = alt70_cellulitis(asymmetry = True, age = 74, wbc = 13.4, heart_rate = 98)
    assert a_hi.score == 7 and a_hi.recommendation == ALT70Recommendation.HIGH

    # 4. PASI (max = 72.0)
    p_max = pasi(6, 4, 4, 4, 6, 4, 4, 4, 6, 4, 4, 4, 6, 4, 4, 4)
    assert p_max.score == 72.0 and p_max.classification == PASISeverity.SEVERE
    p_mild = pasi(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
    assert p_mild.score == 3.0 and p_mild.classification == PASISeverity.MILD

    # 5. EASI (adult vs child <8y head/lower weights; max = 72.0)
    e_adult = easi(4, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 2, 2, 2, 2, age_lt_8 = False)
    e_child = easi(4, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 2, 2, 2, 2, age_lt_8 = True)
    # adult: 0.1*4*8 + 0.4*4*8 = 3.2 + 12.8 = 16.0; child: 0.2*4*8 + 0.3*4*8 = 6.4 + 9.6 = 16.0
    assert e_adult.score == 16.0 and e_child.score == 16.0 and e_adult.classification == EASISeverity.MODERATE
    e_head_adult = easi(6, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, age_lt_8 = False)
    e_head_child = easi(6, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, age_lt_8 = True)
    assert e_head_adult.score == 7.2 and e_head_child.score == 14.4

    # 6. SCORAD (max = 103)
    sc_max = scorad(100, 3, 3, 3, 3, 3, 3, pruritus_vas = 10, sleep_loss_vas = 10)
    assert sc_max.score == 103.0 and sc_max.classification == SCORADSeverity.SEVERE
    sc_mod = scorad(25, 1, 1, 0, 1, 1, 2, pruritus_vas = 5, sleep_loss_vas = 4)
    assert sc_mod.score == 35.0 and sc_mod.classification == SCORADSeverity.MODERATE

    # 7. IHS4
    i_sev = ihs4(nodules = 2, abscesses = 2, draining_tunnels = 2)
    assert i_sev.score == 14 and i_sev.classification == IHS4Severity.SEVERE
    i_mild = ihs4(nodules = 3, abscesses = 0, draining_tunnels = 0)
    assert i_mild.score == 3 and i_mild.classification == IHS4Severity.MILD

    # 8. SALT alopecia
    sa = salt_alopecia(top_pct = 80, right_pct = 50, left_pct = 50, posterior_pct = 40)
    assert sa.score == 59.6 and sa.classification == SALTSeverity.SEVERE


def test_uci_empirical_and_emergency_differential():
    eng = build_derm_engine()

    # 1. Classic lichen planus vs psoriasis vs acute SJS/TEN vs DRESS vs pemphigus vulgaris
    lp = eng.run(present = ['polygonal_papules', 'oral_mucosal_involvement', 'melanin_incontinence', 'saw_tooth_rete_ridges', 'band_like_infiltrate'])
    assert lp['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'] == 'lichen_planus'

    sjs = eng.run(present = ['epidermal_detachment_nikolsky', 'hemorrhagic_mucosal_erosions', 'dusky_atypical_targetoid_macules', 'painful_skin_tenderness', 'recent_high_risk_drug_exposure'])
    assert sjs['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'] == 'stevens_johnson_syndrome_ten'

    pv = eng.run(present = ['flaccid_intraepidermal_bullae', 'positive_desmoglein_dif_netlike', 'epidermal_detachment_nikolsky', 'oral_mucosal_involvement'])
    assert pv['hypotheses']['concluded_hypotheses'][0]['hypothesis_id'] == 'pemphigus_vulgaris'

    # 2. If UCI raw dataset is cached locally, verify >= 95% top-1 accuracy on all 366 cases!
    uci_cache = Path('/tmp/clinical-kb-cache/derm/uci_dermatology.data')
    if uci_cache.exists():
        kb = load_derm_kb()
        valid_fids = {f['id'] for f in kb['hypotheses']['findings']}
        correct = 0
        total = 0
        for raw_line in uci_cache.read_text().splitlines():
            parts = [p.strip() for p in raw_line.split(',')]
            if len(parts) != 35:
                continue
            feats = [int(p) for p in parts[:33]]
            cls_slug = UCI_CLASS_MAP[int(parts[34])][0]
            pres = [UCI_FEATURE_NAMES[i] for i in range(33) if feats[i] >= 1 and UCI_FEATURE_NAMES[i] in valid_fids]
            absn = [UCI_FEATURE_NAMES[i] for i in range(33) if feats[i] == 0 and UCI_FEATURE_NAMES[i] in valid_fids]
            res = eng.hypotheses.infer(present = pres, absent = absn)
            ranked = [h['hypothesis_id'] for h in res['concluded_hypotheses']] + [h['hypothesis_id'] for h in res['active_hypotheses']]
            if ranked and ranked[0] == cls_slug:
                correct += 1
            total += 1
        assert total == 366
        assert correct / total >= 0.95, f'UCI Dermatology top-1 too low: {correct}/{total}'


def test_dermo_ontology_scorten_regiscar_alt70_and_biologic_ladder_nim_postgres_parity():
    backends = ['nim']
    if _pg_available():
        backends.append('postgresql')

    results_by_backend = {}
    for bname in backends:
        eng = build_derm_engine(backend = bname)
        try:
            # Scenario A: DERMO multi-hop ontology closure + TMS retraction
            # Asserting chronic_plaque_psoriasis derives psoriasis -> papulosquamous_disorder & vetoes prednisone!
            eng.reactive.reset()
            r1 = eng.reactive.update(assert_facts = ['condition:chronic_plaque_psoriasis', 'drug:prednisone'])
            assert 'derm_cond:psoriasis' in r1['facts']
            assert 'derm_cond:papulosquamous_disorder' in r1['facts']
            assert 'derm_cond:inflammatory_dermatoses' in r1['facts']
            assert any(a.startswith('derm_avoid:prednisone:generalized_pustular_psoriasis_rebound:') for a in r1['alerts'])

            r1_ret = eng.reactive.update(retract_facts = ['condition:chronic_plaque_psoriasis'])
            assert 'derm_cond:psoriasis' not in r1_ret['facts']
            assert 'derm_cond:papulosquamous_disorder' not in r1_ret['facts']
            assert not any(a.startswith('derm_avoid:prednisone:') for a in r1_ret['alerts'])

            # Scenario B: Engine-native SCORTEN (5 pts -> 85.0% mortality) + ALDEN SCAR culprit templated output
            r_sjs = check_derm_safety(
                conditions = ['toxic_epidermal_necrolysis', 'active_malignancy'],
                home_medications = ['lamictal'],  # brand -> lamotrigine (ALDEN high-notoriety!)
                measurements = dict(
                    age_years = 62, heart_rate = 126, bun_mg_dl = 36,
                    glucose_mg_dl = 180, bicarbonate_meq_l = 22, bsa_detached_pct = 25,
                ),
                engine = eng,
            )
            assert r_sjs['scorten_score'] == pytest.approx(5.0, abs = 1e-6)
            expected_mort = scorten(age = 62, heart_rate = 126, malignancy = True, bun = 36, bsa_detached_pct = 25).predicted_mortality_pct
            assert r_sjs['scorten_mortality_pct'] == pytest.approx(expected_mort, abs = 0.1)
            assert r_sjs['outputs']['scorten_triage']['value'] == 'critical_burn_icu_emergent'
            assert r_sjs['outputs']['scar_culprit_lamotrigine']['value'] == 'alden_high_notoriety_stop_immediately'
            assert 'derm_suspect_scar_culprit:lamotrigine:alden_high_notoriety:stop_immediately' in r_sjs['scar_culprit_alerts']
            assert 'exanthematous_drug_eruption' in r_sjs['derm_ontology_closure']

            # Scenario C: Signed RegiSCAR DRESS (+6 Definite -> triggers ALDEN SCAR culprit, then -3 penalties -> retracts!)
            eng.reactive.reset()
            rd1 = eng.reactive.update(
                assert_facts = [
                    'condition:suspected_dress',
                    'home_med:allopurinol',
                    'regiscar_flag:lymphadenopathy',
                    'regiscar_flag:rash_gt_50_bsa',
                    'regiscar_flag:rash_suggestive_dress',
                    'regiscar_flag:organ_involvement_1',
                ],
                measurements = dict(blood_eosinophils = 1800.0),  # +2 -> total +6 Definite DRESS
            )
            assert rd1['derived_measurements']['regiscar_dress_score'] == pytest.approx(6.0, abs = 1e-6)
            assert rd1['outputs']['regiscar_dress_class']['value'] == 'definite_dress'
            assert 'derm_suspect_scar_culprit:allopurinol:alden_high_notoriety:stop_immediately' in rd1['alerts']

            # Add 3 negative exclusion points (-1 each): fever absent, fast resolution <15d, negative biopsy -> score 3 (Possible, drops active_scar!)
            rd2 = eng.reactive.update(
                assert_facts = [
                    'regiscar_flag:fever_absent',
                    'regiscar_flag:resolution_lt_15d',
                    'regiscar_flag:biopsy_negative_dress',
                ],
            )
            assert rd2['derived_measurements']['regiscar_dress_score'] == pytest.approx(3.0, abs = 1e-6)
            assert rd2['outputs']['regiscar_dress_class']['value'] == 'possible_dress'
            assert not any(a.startswith('derm_suspect_scar_culprit:') for a in rd2['alerts'])

            # Scenario D: ALT-70 weighted score (bilateral stasis -> 0 Low vs unilateral elderly leukocytosis -> 7 High)
            r_alt_low = check_derm_safety(
                conditions = ['suspected_cellulitis'],
                measurements = dict(age_years = 55, wbc_k = 7.5, heart_rate = 78),
                engine = eng,
            )
            assert r_alt_low['alt70_score'] == pytest.approx(0.0, abs = 1e-6)
            assert r_alt_low['outputs']['alt70_management']['value'] == 'low_probability_pseudocellulitis_avoid_abx'

            r_alt_hi = check_derm_safety(
                conditions = ['suspected_cellulitis'],
                reactive_facts = ['alt70_flag:asymmetry'],
                measurements = dict(age_years = 76, wbc_k = 14.2, heart_rate = 104),
                engine = eng,
            )
            assert r_alt_hi['alt70_score'] == pytest.approx(7.0, abs = 1e-6)
            assert r_alt_hi['outputs']['alt70_management']['value'] == 'high_probability_treat_empiric_cellulitis'

            # Scenario E: MYCIN Psoriasis biologic ladder backtracking (DERMO chronic_plaque_psoriasis + IBD + latent TB + CKD G4)
            # Vetoes: prednisone (DERMO psoriasis rebound) -> methotrexate (eGFR 25) -> adalimumab (untreated TB) -> secukinumab (IBD) -> selects risankizumab!
            pso_out = eng.run(
                backward_goals = ('therapy.regimen',),
                backward_facts = {'patient.psoriasis_systemic': True},
                reactive_facts = [
                    'condition:chronic_plaque_psoriasis',
                    'condition:crohns_disease',
                    'condition:untreated_latent_tb',
                ],
                measurements = dict(egfr = 25.0),
            )
            bt_pso = pso_out['safety_backtrack']
            assert bt_pso['selected_regimen'] == 'risankizumab'
            vetoed_pso = {v['regimen'] for v in bt_pso['vetoed_candidates']}
            assert {'prednisone', 'methotrexate', 'adalimumab', 'secukinumab'}.issubset(vetoed_pso)

            # Scenario F: MYCIN Severe Atopic Dermatitis ladder (CKD eGFR 45 + prior VTE)
            # Vetoes: cyclosporine (CKD) -> upadacitinib (VTE) -> selects dupilumab!
            ad_out = eng.run(
                backward_goals = ('therapy.regimen',),
                backward_facts = {'patient.atopic_dermatitis_systemic': True},
                reactive_facts = ['condition:prior_vte'],
                measurements = dict(egfr = 45.0),
            )
            bt_ad = ad_out['safety_backtrack']
            assert bt_ad['selected_regimen'] == 'dupilumab'
            assert {v['regimen'] for v in bt_ad['vetoed_candidates']} == {'cyclosporine', 'upadacitinib'}

            # Scenario G: Severe acne with concurrent doxycycline (pseudotumor cerebri) -> vetoes isotretinoin -> azelaic_acid_topical
            acne_out = eng.run(
                backward_goals = ('therapy.regimen',),
                backward_facts = {'patient.acne_severe': True},
                reactive_facts = ['home_med:vibramycin'],  # brand -> doxycycline -> tetracycline class!
            )
            assert acne_out['safety_backtrack']['selected_regimen'] == 'azelaic_acid_topical'

            results_by_backend[bname] = dict(
                r1_alerts = sorted(r1['alerts']),
                r1_ret_alerts = sorted(r1_ret['alerts']),
                sjs_scorten = round(r_sjs['scorten_score'], 6),
                sjs_mort = r_sjs['scorten_mortality_pct'],
                sjs_outputs = dict(r_sjs['outputs']),
                dress_s1 = round(rd1['derived_measurements']['regiscar_dress_score'], 6),
                dress_s2 = round(rd2['derived_measurements']['regiscar_dress_score'], 6),
                alt_hi = round(r_alt_hi['alt70_score'], 6),
                pso_sel = bt_pso['selected_regimen'],
                ad_sel = bt_ad['selected_regimen'],
                acne_sel = acne_out['safety_backtrack']['selected_regimen'],
            )
        finally:
            if hasattr(eng, 'rdbms') and eng.rdbms is not None:
                eng.rdbms.close()

    if 'postgresql' in results_by_backend:
        assert results_by_backend['nim'] == results_by_backend['postgresql']


def test_derm_postgres_sql_recursive_ontology_and_unitox_meta_queries():
    if not _pg_available():
        pytest.skip('PostgreSQL unavailable')
    eng = build_derm_engine(backend = 'postgresql')
    try:
        kb_id = eng.rdbms.reactive_kb_id(eng.reactive._handle)
        isa_cnt, unitox_most_cnt = eng.rdbms.adapter.fetchall(
            """
            SELECT
                COUNT(*) FILTER (WHERE pred = 'derm_isa') AS isa_cnt,
                COUNT(*) FILTER (WHERE pred = 'unitox_derm' AND a2 = 'most') AS unitox_most_cnt
            FROM r_kb_facts
            WHERE kb_id = ?
            """,
            (kb_id,),
        )[0]
        assert isa_cnt >= 3700
        assert unitox_most_cnt >= 800

        # Native PostgreSQL WITH RECURSIVE traversal over DERMO is_a edges inside r_kb_facts!
        rows = eng.rdbms.adapter.fetchall(
            """
            WITH RECURSIVE ancestors(node) AS (
                SELECT a2 FROM r_kb_facts
                WHERE kb_id = ? AND pred = 'derm_isa' AND a1 = 'chronic_plaque_psoriasis'
                UNION
                SELECT f.a2 FROM r_kb_facts f
                JOIN ancestors a ON f.a1 = a.node
                WHERE f.kb_id = ? AND f.pred = 'derm_isa'
            )
            SELECT node FROM ancestors ORDER BY node
            """,
            (kb_id, kb_id),
        )
        anc = [r[0] for r in rows]
        assert 'psoriasis' in anc
        assert 'papulosquamous_disorder' in anc
        assert 'inflammatory_dermatoses' in anc
    finally:
        eng.rdbms.close()
