from clinical_calculator_tooluse.tui import ExpertTUI

# mycin backward chaining

def test_tui_mycin_antimicrobial_consult_why_how_and_retract():
    tui = ExpertTUI('antimicrobial', color = False, clear_screen = False)
    assert tui.mode == 'mycin'

    # why explains the active rule-goal chain
    why_out = tui.handle_line('why')
    assert why_out is not None
    assert 'organism.gram' in why_out
    assert 'organism.identity' in why_out

    # invalid answer produces a notice without crashing
    assert tui.handle_line('invalid_choice') is None
    assert 'Invalid choice' in tui.notice

    # pseudomonas vap bacteremia with penicillin allergy
    transcript = tui.run_commands([
        'neg',
        'rod',
        'aerobic',
        '72',
        'yes',
        'yes',
        'ventilator_pneumonia',
        'yes',
    ])
    assert tui.backward_session.has_conclusions

    findings = tui.backward_session.findings()
    assert findings['organism.identity'][0]['value'] == 'pseudomonas'
    assert findings['therapy.regimen'][0]['value'] == 'aztreonam'
    assert 'aztreonam' in transcript

    how_out = tui.handle_line('how therapy.regimen')
    assert how_out is not None
    assert 'ABX-102_tx_pseudo_aztreonam' in how_out

    # retract penicillin allergy and flip to false -> piperacillin_tazobactam
    tui.handle_line('retract patient.penicillin_allergy')
    assert not tui.backward_session.is_concluded
    assert tui.backward_session.next_question()['key'] == 'patient.penicillin_allergy'

    tui.handle_line('no')
    assert tui.backward_session.findings()['therapy.regimen'][0]['value'] == 'piperacillin_tazobactam'

# internist-1 differential diagnosis

def test_tui_internist1_cardiopulm_vte_differential_calc_and_safety_gate():
    tui = ExpertTUI('cardiopulm_vte', color = False, clear_screen = False)
    assert tui.mode == 'internist'

    # presenting findings + vitals + rule out acs/adhf via numbered questions
    tui.run_commands([
        '+acute_dyspnea +pleuritic_chest_pain',
        'lab heart_rate 114',
        '-1',
        '-1',
        '+hypoxia',
    ])
    concluded_ids = [h['hypothesis_id'] for h in tui.last_result['hypotheses']['concluded_hypotheses']]
    assert 'pulmonary_embolism' in concluded_ids
    assert 'urgent_ctpa' in tui.last_result['reactive']['alerts']
    assert 'anticoag:initiate_anticoagulation' in tui.last_result['reactive']['facts']

    # backward-chain explanation and wells pe calculator
    why_pe = tui.handle_line('why pulmonary_embolism')
    assert why_pe is not None
    assert 'wells_pe_likely' in why_pe

    tui.handle_line(
        'calc wells_criteria_pe clinical_signs_dvt=true heart_rate_over_100=true alt_diagnosis_less_likely=true'
    )
    assert tui.last_result['calculators']['wells_criteria_pe']['score'] == 7.5
    assert 'two_tier_risk=PE Likely' in tui.notice

    # thrombocytopenia vetoes anticoagulation; retraction restores it
    tui.handle_line('lab platelets_k 38')
    assert 'anticoagulation_contraindicated' in tui.last_result['reactive']['alerts']
    assert 'anticoag:hold_anticoagulation_bleeding_risk' in tui.last_result['reactive']['facts']

    tui.handle_line('retract platelets_k')
    assert 'anticoagulation_contraindicated' not in tui.last_result['reactive']['alerts']
    assert 'anticoag:initiate_anticoagulation' in tui.last_result['reactive']['facts']

# unified specialty consult (nephrology)

def test_tui_nephrology_full_consult_backtrack_report_and_tms_diff():
    tui = ExpertTUI('nephro', color = False, clear_screen = False)
    assert tui.mode == 'consult'

    tui.run_commands([
        'profile age=72 sex=male baseline.serum_creatinine=1.0',
        'lab serum_creatinine=3.0 cystatin_c=2.5 potassium=5.7 uacr=300',
        'home lisinopril furosemide',
        'drug ketorolac vancomycin zosyn',
        '+aki_present +recent_culprit_drug_exposure +fever_rash_eosinophilia +sterile_pyuria_wbc_casts',
        'therapy ckd_gout_flare',
    ])

    # internist-1 concluded ain + mycin gout safety backtrack + tier 1 vetoes
    concluded_ids = [h['hypothesis_id'] for h in tui.last_result['hypotheses']['concluded_hypotheses']]
    assert concluded_ids == ['acute_interstitial_nephritis']

    sb = tui.last_result['safety_backtrack']
    assert sb['selected_regimen'] == 'prednisone'
    assert [v['regimen'] for v in sb['vetoed_candidates']] == ['indomethacin', 'colchicine']

    report = tui.handle_line('report')
    assert report is not None
    assert 'STOP_IMMEDIATELY' in report
    assert 'LISINOPRIL' in report
    assert 'KETOROLAC' in report
    assert 'prednisone' in report

    # albuminuric ckd ladder at k+ 5.7 vetoes rasi -> dapagliflozin
    tui.handle_line('therapy ckd_albuminuria_tx')
    assert tui.last_result['safety_backtrack']['selected_regimen'] == 'dapagliflozin'

    # de-escalate nephrotoxins + normalize k+/scr -> tms diff clears aki & upgrades therapy
    tui.handle_line('retract ketorolac vancomycin zosyn lisinopril')
    tui.handle_line('lab serum_creatinine=1.15 potassium=4.3')

    diff_out = tui.handle_line('diff')
    assert diff_out is not None
    assert 'LONGITUDINAL TMS CLINICAL DIFF' in diff_out
    assert 'KDIGO AKI Stage' in diff_out
    assert tui.last_result['safety_backtrack']['selected_regimen'] == 'lisinopril_plus_dapagliflozin'

    # kb listing and on-the-fly kb switching
    kbs_out = tui.handle_line('kbs')
    assert kbs_out is not None and 'nephro' in kbs_out and 'antimicrobial' in kbs_out

    tui.handle_line('kb antimicrobial')
    assert tui.mode == 'mycin'
    assert tui.backward_session.next_question()['key'] == 'organism.gram'
