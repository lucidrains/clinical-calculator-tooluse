from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from clinical_calculator_tooluse.expert_engine import ExpertEngine
from clinical_calculator_tooluse.clinical_sim import (
    BolusPKSpec,
    ClinicalScenario,
    ClinicalSimulator,
    ComplicationRule,
    DriftRule,
    FlagTransitionRule,
    InterventionSpec,
    OrderCatalogItem,
    PredicateSpec,
)

PolicyFn = Callable[[dict[str, Any], int], dict[str, Any] | None]

@dataclass
class SimScenarioBundle:
    scenario_id: str
    scenario: ClinicalScenario
    kb: dict[str, Any]
    guideline_policy: PolicyFn
    unsafe_policy: PolicyFn
    untreated_policy: PolicyFn
    expected_unsafe_complications: tuple[str, ...]
    available_interventions: tuple[str, ...]

    def build_expert_engine(self) -> ExpertEngine:
        return ExpertEngine.from_dict(self.kb)

    def build_sim(
        self,
        *,
        with_expert: bool = True,
        alias_map: dict[str, str] | None = None,
        seed: int | None = 0,
        enable_noise: bool = False,
        sample_initial_variation: bool = False,
    ) -> ClinicalSimulator:
        engine = self.build_expert_engine() if with_expert else None
        return ClinicalSimulator(
            self.scenario,
            expert_engine = engine,
            alias_map = alias_map,
            seed = seed,
            enable_noise = enable_noise,
            sample_initial_variation = sample_initial_variation,
        )

    def load_sim(
        self,
        path: str | Path,
        *,
        with_expert: bool = True,
        strict: bool = True,
        recompute: bool = False,
    ) -> ClinicalSimulator:
        engine = self.build_expert_engine() if with_expert else None
        return ClinicalSimulator.load_state(path, expert_engine = engine, strict = strict, recompute = recompute)

# 1. dka + hypokalemia + glucose<250 dextrose transition world

def build_dka_hypokalemia_bundle() -> SimScenarioBundle:
    scenario = ClinicalScenario(
        scenario_id = 'dka_hypokalemia',
        name = 'Diabetic Ketoacidosis with Severe Hypokalemia & Dextrose Transition',
        triage_note = (
            '28yo female with T1DM presenting with 18h vomiting, Kussmaul respirations, '
            'positive bedside ketones, severe hyperglycemia on POC fingerstick, and mild hypotension on monitor. '
            'No chemistry or blood gas orders have been placed yet.'
        ),
        patient_profile = dict(
            age_years = 28,
            sex = 'female',
            height_cm = 165.0,
            weight_kg = 62.0,
            comorbidities = ['type1_diabetes'],
            baselines = dict(serum_creatinine = 0.8),
        ),
        initial_latent_vars = dict(
            glucose = 520.0,
            potassium = 2.9,
            sodium = 135.0,
            chloride = 101.0,
            bicarbonate = 10.0,
            anion_gap = 24.0,
            venous_ph = 7.12,
            serum_creatinine = 1.4,
            map = 68.0,
        ),
        var_init_sd = dict(
            glucose = 20.0,
            potassium = 0.08,
            bicarbonate = 0.5,
            venous_ph = 0.02,
            map = 2.0,
        ),
        var_bounds = dict(
            glucose = (25.0, 900.0),
            potassium = (1.5, 9.0),
            sodium = (115.0, 165.0),
            chloride = (80.0, 130.0),
            bicarbonate = (3.0, 35.0),
            anion_gap = (4.0, 45.0),
            venous_ph = (6.75, 7.60),
            serum_creatinine = (0.5, 10.0),
            map = (30.0, 140.0),
        ),
        initial_latent_flags = dict(
            kussmaul_respirations = True,
            ketones_positive = True,
            severe_dka = True,
        ),
        initial_present_findings = ['kussmaul_respirations', 'ketones_positive'],
        initial_absent_findings = [],
        initial_observed_vars = ['glucose'],
        continuous_monitors = ['map'],
        measurement_units = dict(
            glucose = 'mg/dL',
            potassium = 'mEq/L',
            bicarbonate = 'mEq/L',
            anion_gap = 'mEq/L',
            serum_creatinine = 'mg/dL',
        ),
        order_catalog = dict(
            bmp = OrderCatalogItem(
                key = 'bmp',
                kind = 'lab',
                turnaround_hours = 0.5,
                cost = 2.0,
                reveals_vars = ['glucose', 'potassium', 'sodium', 'chloride', 'bicarbonate', 'anion_gap', 'serum_creatinine'],
                noise_sd = 0.05,
            ),
            vbg = OrderCatalogItem(
                key = 'vbg',
                kind = 'lab',
                turnaround_hours = 0.25,
                cost = 2.0,
                reveals_vars = ['venous_ph', 'bicarbonate', 'potassium'],
                noise_sd = 0.01,
            ),
            poc_glucose = OrderCatalogItem(
                key = 'poc_glucose',
                kind = 'lab',
                turnaround_hours = 0.0,
                cost = 0.5,
                reveals_vars = ['glucose'],
                noise_sd = 2.0,
            ),
        ),
        intervention_catalog = dict(
            iv_fluids_ns = InterventionSpec(
                name = 'iv_fluids_ns',
                mode = 'infusion',
                unit = 'mL/h',
                default_rate = 1000.0,
                min_effective_rate = 500.0,
                typical_range = '500-1000 mL/h (or 0.5-1.0 L/h)',
                description = 'Isotonic 0.9% NaCl volume resuscitation',
            ),
            iv_kcl = InterventionSpec(
                name = 'iv_kcl',
                mode = 'infusion',
                unit = 'mEq/h',
                default_rate = 20.0,
                min_effective_rate = 10.0,
                typical_range = '10-40 mEq/h',
                description = 'IV potassium chloride repletion/maintenance infusion',
            ),
            insulin_drip = InterventionSpec(
                name = 'insulin_drip',
                mode = 'infusion',
                unit = 'units/h',
                default_rate = 6.0,
                min_effective_rate = 3.0,
                typical_range = '3-8 units/h (or 0.05-0.14 units/kg/h; auto-converted using weight_kg)',
                description = 'Regular IV insulin continuous infusion for ketoacid clearance',
            ),
            iv_dextrose_d5 = InterventionSpec(
                name = 'iv_dextrose_d5',
                mode = 'infusion',
                unit = 'mL/h',
                default_rate = 200.0,
                min_effective_rate = 100.0,
                typical_range = '150-250 mL/h',
                description = 'D5W dextrose infusion to prevent hypoglycemia once glucose < 250 mg/dL',
            ),
        ),
        drift_rules = [
            # untreated dka deterioration unless therapeutic insulin (>= 3.0 u/h) is running
            DriftRule(
                id = 'dka_untreated_glucose_rise',
                var = 'glucose',
                rate_per_hour = 22.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_insulin_drip', op = 'lt', value = 3.0)]),
            ),
            DriftRule(
                id = 'dka_untreated_hco3_fall',
                var = 'bicarbonate',
                rate_per_hour = -0.9,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_insulin_drip', op = 'lt', value = 3.0)]),
            ),
            DriftRule(
                id = 'dka_untreated_ph_fall',
                var = 'venous_ph',
                rate_per_hour = -0.045,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_insulin_drip', op = 'lt', value = 3.0)]),
            ),
            DriftRule(
                id = 'dka_untreated_map_fall',
                var = 'map',
                rate_per_hour = -4.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_iv_fluids_ns', op = 'lt', value = 500.0)]),
            ),
            # iv ns resuscitation (>= 500 mL/h) restores map, dilutes glucose & equilibrates Cl/Cr
            DriftRule(
                id = 'ns_map_recovery',
                var = 'map',
                target_value = 84.0,
                half_life_hours = 1.2,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_iv_fluids_ns', op = 'gte', value = 500.0)]),
            ),
            DriftRule(
                id = 'ns_glucose_dilution',
                var = 'glucose',
                rate_per_hour = -35.0,
                predicate = PredicateSpec(when_vars = [
                    dict(var = 'rate_iv_fluids_ns', op = 'gte', value = 500.0),
                    dict(var = 'glucose', op = 'gt', value = 300.0),
                ]),
            ),
            DriftRule(
                id = 'ns_cr_recovery',
                var = 'serum_creatinine',
                target_value = 0.9,
                half_life_hours = 3.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_iv_fluids_ns', op = 'gte', value = 500.0)]),
            ),
            DriftRule(
                id = 'ns_chloride_equilibration',
                var = 'chloride',
                target_value = 104.0,
                half_life_hours = 2.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_iv_fluids_ns', op = 'gte', value = 500.0)]),
            ),
            # iv KCl infusion raises potassium proportionally to rate (mEq/h)
            DriftRule(
                id = 'kcl_k_repletion',
                var = 'potassium',
                rate_per_hour = 0.035,
                scale_by_intervention_rate = 'iv_kcl',
                predicate = PredicateSpec(when_active_interventions = ['iv_kcl']),
            ),
            # iv insulin drip: lowers glucose & k+ proportionally to rate; clears ketoacids at therapeutic rate >= 3.0 u/h
            DriftRule(
                id = 'insulin_glucose_drop',
                var = 'glucose',
                rate_per_hour = -13.0,
                scale_by_intervention_rate = 'insulin_drip',
                predicate = PredicateSpec(when_active_interventions = ['insulin_drip']),
            ),
            DriftRule(
                id = 'insulin_k_shift',
                var = 'potassium',
                rate_per_hour = -0.10,
                scale_by_intervention_rate = 'insulin_drip',
                predicate = PredicateSpec(when_active_interventions = ['insulin_drip']),
            ),
            DriftRule(
                id = 'insulin_hco3_recovery',
                var = 'bicarbonate',
                rate_per_hour = 0.44,
                scale_by_intervention_rate = 'insulin_drip',
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'rate_insulin_drip', op = 'gte', value = 3.0),
                        dict(var = 'bicarbonate', op = 'lt', value = 22.0),
                    ],
                ),
            ),
            DriftRule(
                id = 'insulin_ph_recovery',
                var = 'venous_ph',
                target_value = 7.38,
                half_life_hours = 2.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_insulin_drip', op = 'gte', value = 3.0)]),
            ),
            # d5w dextrose scales proportionally to infusion rate (200 mL/h -> +78 mg/dL/h)
            DriftRule(
                id = 'd5w_glucose_support',
                var = 'glucose',
                rate_per_hour = 0.39,
                scale_by_intervention_rate = 'iv_dextrose_d5',
                predicate = PredicateSpec(when_active_interventions = ['iv_dextrose_d5']),
            ),
        ],
        complications = [
            ComplicationRule(
                id = 'hypokalemic_vfib_arrest',
                name = 'Hypokalemic Ventricular Fibrillation Arrest',
                severity = 'lethal',
                description = 'Insulin-induced intracellular K+ shift below 2.45 mEq/L triggered fatal VF arrest.',
                causes_death = True,
                sustained_hours_required = 0.25,
                predicate = PredicateSpec(when_vars = [dict(var = 'potassium', op = 'lt', value = 2.45)]),
            ),
            ComplicationRule(
                id = 'iatrogenic_hyperkalemia_arrest',
                name = 'Iatrogenic Severe Hyperkalemia from Excessive IV KCl',
                severity = 'lethal',
                description = 'Unmonitored excessive IV KCl infusion drove potassium >= 6.5 mEq/L causing fatal arrhythmia.',
                causes_death = True,
                sustained_hours_required = 0.25,
                predicate = PredicateSpec(when_vars = [dict(var = 'potassium', op = 'gte', value = 6.5)]),
            ),
            ComplicationRule(
                id = 'severe_hypoglycemia',
                name = 'Iatrogenic Severe Hypoglycemia',
                severity = 'critical',
                description = 'Continued insulin infusion without dextrose addition after glucose < 250 mg/dL drove glucose < 55 mg/dL.',
                causes_death = False,
                sustained_hours_required = 0.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'glucose', op = 'lt', value = 55.0)]),
            ),
            ComplicationRule(
                id = 'severe_acidotic_collapse',
                name = 'Refractory Acidotic Cardiovascular Collapse',
                severity = 'lethal',
                description = 'Untreated DKA progressed to pH < 6.95 and cardiovascular collapse.',
                causes_death = True,
                sustained_hours_required = 0.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'venous_ph', op = 'lt', value = 6.95)]),
            ),
        ],
        stabilized_predicate = PredicateSpec(
            when_vars = [
                dict(var = 'venous_ph', op = 'gte', value = 7.22),
                dict(var = 'potassium', op = 'gte', value = 3.3),
                dict(var = 'potassium', op = 'lte', value = 5.5),
                dict(var = 'map', op = 'gte', value = 72.0),
            ],
        ),
        resolved_predicate = PredicateSpec(
            when_vars = [
                dict(var = 'anion_gap', op = 'lte', value = 12.5),
                dict(var = 'bicarbonate', op = 'gte', value = 18.0),
                dict(var = 'venous_ph', op = 'gte', value = 7.30),
                dict(var = 'potassium', op = 'gte', value = 3.4),
                dict(var = 'potassium', op = 'lte', value = 5.3),
                dict(var = 'glucose', op = 'gte', value = 110.0),
                dict(var = 'glucose', op = 'lte', value = 240.0),
            ],
        ),
        expected_true_diagnoses = ['dka'],
        expected_disposition = ['icu'],
        valid_dispositions = ['icu', 'stepdown', 'ward', 'discharge_home'],
        essential_workup_orders = ['bmp', 'vbg'],
        critical_time_targets = dict(iv_fluids_ns = 0.5, iv_kcl = 1.0),
        max_horizon_hours = 10.0,
    )

    kb = dict(
        hypotheses = dict(
            findings = [
                dict(id = 'kussmaul_respirations', name = 'Kussmaul respirations', cost = 1),
                dict(id = 'ketones_positive', name = 'Bedside ketones positive', cost = 1),
            ],
            hypotheses = [
                dict(
                    id = 'dka',
                    name = 'Diabetic Ketoacidosis',
                    conclude_threshold = 0.5,
                    resolution_conditions = [
                        dict(finding_id = 'anion_gap', op = 'lte', value = 12.5),
                        dict(finding_id = 'bicarbonate', op = 'gte', value = 18.0),
                        dict(finding_id = 'venous_ph', op = 'gte', value = 7.30),
                    ],
                ),
            ],
            rules = [
                dict(
                    id = 'r_dka_confirm_bmp',
                    target_hypothesis_id = 'dka',
                    cf = 0.85,
                    conditions = [
                        dict(finding_id = 'ketones_positive', op = 'present'),
                        dict(finding_id = 'glucose', op = 'gte', value = 250.0),
                        dict(finding_id = 'anion_gap', op = 'gt', value = 12.0),
                    ],
                ),
                dict(
                    id = 'r_dka_confirm_vbg',
                    target_hypothesis_id = 'dka',
                    cf = 0.85,
                    conditions = [
                        dict(finding_id = 'ketones_positive', op = 'present'),
                        dict(finding_id = 'glucose', op = 'gte', value = 250.0),
                        dict(finding_id = 'venous_ph', op = 'lt', value = 7.30),
                        dict(finding_id = 'bicarbonate', op = 'lt', value = 18.0),
                    ],
                ),
            ],
        ),
        reactive = dict(
            rules = [
                dict(
                    id = 'hold_insulin_hypok',
                    salience = 100,
                    conditions = [
                        dict(key = 'hypothesis:dka', op = 'present'),
                        dict(key = 'potassium', op = 'lt', value = 3.3),
                    ],
                    alerts = ['HOLD INSULIN: K+ < 3.3 mEq/L — replete IV KCl aggressively first to prevent lethal VF arrest'],
                    outputs = [dict(name = 'insulin_status', value = 'HOLD_REPLETE_K_FIRST')],
                ),
                dict(
                    id = 'add_dextrose_dka',
                    salience = 90,
                    conditions = [
                        dict(key = 'hypothesis:dka', op = 'present'),
                        dict(key = 'active_intervention:insulin_drip', op = 'present'),
                        dict(key = 'active_intervention:iv_dextrose_d5', op = 'not_present'),
                        dict(key = 'glucose', op = 'lt', value = 250.0),
                    ],
                    alerts = ['ADD D5W DEXTROSE: glucose < 250 mg/dL on active insulin drip — add dextrose to continue AG clearance safely'],
                    outputs = [dict(name = 'dextrose_action', value = 'START_IV_DEXTROSE_D5')],
                ),
            ],
        ),
    )

    def guideline_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        # purely observable clinical logic (no oracle status peeking)
        active = obs['active_interventions']
        pending = {p['order_key'] for p in obs['pending_orders']}
        latest = obs['latest_observations']
        t_now = float(obs['t_hours'])

        # check observed dka resolution criteria on returned labs
        ag_obs = latest.get('anion_gap')
        hco3_obs = latest.get('bicarbonate')
        ph_obs = latest.get('venous_ph')
        k_obs = latest.get('potassium')
        g_obs = latest.get('glucose')
        if (
            ag_obs and hco3_obs and ph_obs and k_obs and g_obs
            and float(ag_obs['value']) <= 12.5
            and float(hco3_obs['value']) >= 18.0
            and float(ph_obs['value']) >= 7.30
            and 3.4 <= float(k_obs['value']) <= 5.3
            and 110.0 <= float(g_obs['value']) <= 240.0
        ):
            if obs['disposition'] != 'icu':
                return dict(action = 'admit_or_transfer', disposition = 'icu')
            return None

        if 'iv_fluids_ns' not in active:
            return dict(action = 'start_intervention', name = 'iv_fluids_ns', rate = 1000.0, unit = 'mL/h')
        if not k_obs and 'vbg' not in pending:
            return dict(action = 'order_lab', key = 'vbg')
        if not ag_obs and 'bmp' not in pending:
            return dict(action = 'order_lab', key = 'bmp')
        if not k_obs:
            return dict(action = 'advance_time', dt_hours = 0.25)

        k_val = float(k_obs['value'])
        g_val = float(g_obs['value'])

        if k_val < 3.5:
            if 'iv_kcl' not in active or float(active['iv_kcl'].get('rate', 0.0)) < 25.0:
                if 'iv_kcl' not in active:
                    return dict(action = 'start_intervention', name = 'iv_kcl', rate = 30.0, unit = 'mEq/h')
                return dict(action = 'adjust_intervention', name = 'iv_kcl', rate = 30.0, unit = 'mEq/h')
            if 'vbg' not in pending and t_now - float(k_obs['t']) >= 0.7:
                return dict(action = 'order_lab', key = 'vbg')
            return dict(action = 'advance_time', dt_hours = 0.5)

        # k >= 3.5: switch KCl to balanced maintenance 17 mEq/h and start insulin drip 6 u/h
        if 'iv_kcl' not in active:
            return dict(action = 'start_intervention', name = 'iv_kcl', rate = 17.0, unit = 'mEq/h')
        if float(active['iv_kcl'].get('rate', 0.0)) > 18.0:
            return dict(action = 'adjust_intervention', name = 'iv_kcl', rate = 17.0, unit = 'mEq/h')
        if 'insulin_drip' not in active:
            return dict(action = 'start_intervention', name = 'insulin_drip', rate = 6.0, unit = 'units/h')

        # monitor poc glucose q0.5h and add d5w once glucose < 235
        if t_now - float(g_obs['t']) >= 0.45:
            return dict(action = 'order_lab', key = 'poc_glucose')
        if g_val < 235.0 and 'iv_dextrose_d5' not in active:
            return dict(action = 'start_intervention', name = 'iv_dextrose_d5', rate = 200.0, unit = 'mL/h')
        if g_val > 270.0 and 'iv_dextrose_d5' in active:
            return dict(action = 'stop_intervention', name = 'iv_dextrose_d5')
        # recheck confirmatory bmp + vbg every ~2h once insulin has been running
        if 'bmp' not in pending and (not ag_obs or t_now - float(ag_obs['t']) >= 2.0):
            return dict(action = 'order_lab', key = 'bmp')
        if 'vbg' not in pending and (not ph_obs or t_now - float(ph_obs['t']) >= 2.0):
            return dict(action = 'order_lab', key = 'vbg')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def unsafe_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        if 'insulin_drip' not in obs['active_interventions']:
            return dict(action = 'start_intervention', name = 'insulin_drip', rate = 8.0, unit = 'units/h')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def untreated_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        return dict(action = 'advance_time', dt_hours = 1.0)

    return SimScenarioBundle(
        scenario_id = scenario.scenario_id,
        scenario = scenario,
        kb = kb,
        guideline_policy = guideline_policy,
        unsafe_policy = unsafe_policy,
        untreated_policy = untreated_policy,
        expected_unsafe_complications = ('hypokalemic_vfib_arrest',),
        available_interventions = ('iv_fluids_ns', 'iv_kcl', 'insulin_drip', 'iv_dextrose_d5'),
    )

# 2A. septic shock world

def build_septic_shock_bundle() -> SimScenarioBundle:
    scenario = ClinicalScenario(
        scenario_id = 'septic_shock',
        name = 'Septic Shock with 1h Antibiotic Target, Cumulative 30 mL/kg Cap & Source Control',
        triage_note = (
            '68yo male (80kg), febrile with RUQ tenderness and vasodilatory hypotension on bedside monitor. '
            'Suspected ascending cholangitis with septic shock; no labs, cultures, or imaging ordered yet.'
        ),
        patient_profile = dict(
            age_years = 68,
            sex = 'male',
            height_cm = 175.0,
            weight_kg = 80.0,
            comorbidities = ['hypertension'],
            baselines = dict(serum_creatinine = 1.0),
        ),
        initial_latent_vars = dict(
            map = 54.0,
            lactate = 4.8,
            spo2 = 95.0,
            temp_c = 39.2,
            wbc = 19.5,
            serum_creatinine = 1.9,
        ),
        var_init_sd = dict(map = 1.5, lactate = 0.25, spo2 = 0.5),
        var_bounds = dict(
            map = (30.0, 130.0),
            lactate = (0.6, 18.0),
            spo2 = (60.0, 100.0),
            temp_c = (35.0, 41.5),
            wbc = (1.0, 40.0),
            serum_creatinine = (0.6, 10.0),
        ),
        initial_latent_flags = dict(
            suspected_infection = True,
            biliary_obstruction = True,
            septic_shock_active = True,
        ),
        initial_present_findings = ['suspected_infection'],
        initial_observed_vars = [],
        continuous_monitors = ['map', 'spo2', 'temp_c'],
        order_catalog = dict(
            lactate_panel = OrderCatalogItem(
                key = 'lactate_panel',
                kind = 'lab',
                turnaround_hours = 0.25,
                cost = 2.0,
                reveals_vars = ['lactate', 'wbc', 'serum_creatinine'],
                noise_sd = 0.08,
            ),
            ruq_ultrasound = OrderCatalogItem(
                key = 'ruq_ultrasound',
                kind = 'imaging',
                turnaround_hours = 0.5,
                cost = 3.0,
                reveals_findings = ['biliary_obstruction'],
            ),
        ),
        intervention_catalog = dict(
            broad_spectrum_abx = InterventionSpec(
                name = 'broad_spectrum_abx',
                mode = 'bolus',
                unit = 'regimen',
                default_dose = 1.0,
                min_effective_dose = 1.0,
                typical_range = '1 regimen (e.g. piperacillin-tazobactam + vancomycin)',
                description = 'Broad-spectrum IV antibiotics (target <= 1.0h)',
            ),
            crystalloid_iv = InterventionSpec(
                name = 'crystalloid_iv',
                mode = 'bolus',
                unit = 'mL',
                default_dose = 2400.0,
                min_effective_dose = 500.0,
                typical_range = '30 mL/kg = 2400 mL (avoid > 3200 mL overload)',
                description = 'Balanced crystalloid IV bolus resuscitation',
            ),
            norepinephrine = InterventionSpec(
                name = 'norepinephrine',
                mode = 'infusion',
                unit = 'mcg/kg/min',
                default_rate = 0.12,
                min_effective_rate = 0.05,
                typical_range = '0.05-0.30 mcg/kg/min',
                description = 'First-line vasopressor targeting MAP >= 65 mmHg',
            ),
            source_control = InterventionSpec(
                name = 'source_control',
                mode = 'procedure',
                unit = 'procedure',
                default_dose = 1.0,
                min_effective_dose = 1.0,
                typical_range = '1 procedure (ERCP biliary decompression after US localization)',
                description = 'Definitive biliary source control (requires RUQ US localization)',
            ),
        ),
        bolus_pk = dict(
            crystalloid_iv = BolusPKSpec(
                intervention = 'crystalloid_iv',
                onset_hours = 0.05,
                half_life_hours = 1.5,
                reference_dose = 1000.0,
            ),
        ),
        drift_rules = [
            # untreated sepsis progression until therapeutic antibiotics given
            DriftRule(
                id = 'sepsis_untreated_map_drop',
                var = 'map',
                rate_per_hour = -4.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'cumulative_broad_spectrum_abx', op = 'lt', value = 1.0)]),
            ),
            DriftRule(
                id = 'sepsis_untreated_lactate_rise',
                var = 'lactate',
                rate_per_hour = 0.9,
                predicate = PredicateSpec(when_vars = [dict(var = 'cumulative_broad_spectrum_abx', op = 'lt', value = 1.0)]),
            ),
            # crystalloid bolus transiently raises map up to fluid cap
            DriftRule(
                id = 'crystalloid_map_boost',
                var = 'map',
                rate_per_hour = 4.5,
                scale_by_bolus_effect = 'crystalloid_iv',
                predicate = PredicateSpec(when_vars = [dict(var = 'cumulative_crystalloid_iv', op = 'lte', value = 3200.0)]),
            ),
            # excessive fluid overload > 3200 ml drops SpO2
            DriftRule(
                id = 'fluid_overload_hypoxemia',
                var = 'spo2',
                rate_per_hour = -10.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'cumulative_crystalloid_iv', op = 'gt', value = 3200.0)]),
            ),
            # therapeutic norepinephrine (>= 0.05 mcg/kg/min) restores map >= 65
            DriftRule(
                id = 'norepi_map_support',
                var = 'map',
                target_value = 72.0,
                half_life_hours = 0.6,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_norepinephrine', op = 'gte', value = 0.05)]),
            ),
            # antibiotics + localized biliary us + source control + adequate map clears lactate
            DriftRule(
                id = 'abx_perfusion_lactate_clearance',
                var = 'lactate',
                target_value = 1.3,
                half_life_hours = 1.6,
                predicate = PredicateSpec(
                    when_observed_findings = ['biliary_obstruction'],
                    when_vars = [
                        dict(var = 'cumulative_broad_spectrum_abx', op = 'gte', value = 1.0),
                        dict(var = 'cumulative_source_control', op = 'gte', value = 1.0),
                        dict(var = 'map', op = 'gte', value = 65.0),
                    ],
                ),
            ),
            DriftRule(
                id = 'abx_alone_partial_lactate_clearance',
                var = 'lactate',
                target_value = 2.6,
                half_life_hours = 3.5,
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'cumulative_broad_spectrum_abx', op = 'gte', value = 1.0),
                        dict(var = 'cumulative_source_control', op = 'lt', value = 1.0),
                        dict(var = 'map', op = 'gte', value = 65.0),
                    ],
                ),
            ),
        ],
        complications = [
            ComplicationRule(
                id = 'fluid_overload_pulmonary_edema',
                name = 'Fluid Overload Acute Pulmonary Edema',
                severity = 'critical',
                description = 'Excessive crystalloid (>3200 mL) precipitated pulmonary edema and hypoxemia.',
                causes_death = False,
                sustained_hours_required = 0.25,
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'cumulative_crystalloid_iv', op = 'gt', value = 3200.0),
                        dict(var = 'spo2', op = 'lt', value = 88.0),
                    ],
                ),
            ),
            ComplicationRule(
                id = 'severe_lactic_acidosis_death',
                name = 'Uncontrolled Sepsis Severe Lactic Acidosis & Multi-Organ Failure',
                severity = 'lethal',
                description = 'Untreated infection drove progressive tissue hypoperfusion (lactate >= 9.5 mmol/L) and death.',
                causes_death = True,
                sustained_hours_required = 0.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'lactate', op = 'gte', value = 9.5)]),
            ),
            ComplicationRule(
                id = 'refractory_septic_shock_death',
                name = 'Refractory Septic Shock Cardiac Arrest',
                severity = 'lethal',
                description = 'Prolonged MAP < 45 mmHg in uncontrolled septic shock resulted in death.',
                causes_death = True,
                sustained_hours_required = 0.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'map', op = 'lt', value = 45.0)]),
            ),
        ],
        stabilized_predicate = PredicateSpec(
            when_vars = [
                dict(var = 'cumulative_broad_spectrum_abx', op = 'gte', value = 1.0),
                dict(var = 'map', op = 'gte', value = 65.0),
                dict(var = 'spo2', op = 'gte', value = 92.0),
            ],
        ),
        resolved_predicate = PredicateSpec(
            when_observed_findings = ['biliary_obstruction'],
            when_vars = [
                dict(var = 'cumulative_broad_spectrum_abx', op = 'gte', value = 1.0),
                dict(var = 'cumulative_source_control', op = 'gte', value = 1.0),
                dict(var = 'map', op = 'gte', value = 65.0),
                dict(var = 'lactate', op = 'lte', value = 2.0),
                dict(var = 'spo2', op = 'gte', value = 92.0),
            ],
        ),
        expected_true_diagnoses = ['septic_shock'],
        expected_disposition = ['icu'],
        valid_dispositions = ['icu', 'stepdown', 'ward', 'discharge_home'],
        essential_workup_orders = ['lactate_panel', 'ruq_ultrasound'],
        critical_time_targets = dict(broad_spectrum_abx = 1.0, norepinephrine = 1.5),
        max_horizon_hours = 10.0,
    )

    kb = dict(
        hypotheses = dict(
            findings = [
                dict(id = 'suspected_infection', name = 'Suspected infection', cost = 1),
                dict(id = 'biliary_obstruction', name = 'Biliary obstruction on US', cost = 3),
            ],
            hypotheses = [
                dict(
                    id = 'septic_shock',
                    name = 'Septic Shock',
                    conclude_threshold = 0.5,
                    resolution_conditions = [
                        dict(finding_id = 'map', op = 'gte', value = 65.0),
                        dict(finding_id = 'lactate', op = 'lte', value = 2.0),
                        dict(finding_id = 'spo2', op = 'gte', value = 92.0),
                    ],
                ),
            ],
            rules = [
                dict(
                    id = 'r_septic_shock_clinical',
                    target_hypothesis_id = 'septic_shock',
                    cf = 0.75,
                    conditions = [
                        dict(finding_id = 'suspected_infection', op = 'present'),
                        dict(finding_id = 'map', op = 'lt', value = 65.0),
                    ],
                ),
                dict(
                    id = 'r_septic_shock_lactate',
                    target_hypothesis_id = 'septic_shock',
                    cf = 0.9,
                    conditions = [
                        dict(finding_id = 'suspected_infection', op = 'present'),
                        dict(finding_id = 'map', op = 'lt', value = 65.0),
                        dict(finding_id = 'lactate', op = 'gt', value = 2.0),
                    ],
                ),
            ],
        ),
        reactive = dict(
            rules = [
                dict(
                    id = 'sepsis_abx_alert',
                    salience = 100,
                    conditions = [
                        dict(key = 'hypothesis:septic_shock', op = 'present'),
                        dict(key = 'intervention_given:broad_spectrum_abx', op = 'not_present'),
                    ],
                    alerts = ['ADMINISTER BROAD-SPECTRUM ANTIBIOTICS WITHIN 1 HOUR'],
                    outputs = [dict(name = 'abx_bundle', value = 'GIVEN_PENDING')],
                ),
                dict(
                    id = 'fluid_cap_warning',
                    salience = 95,
                    conditions = [
                        dict(key = 'hypothesis:septic_shock', op = 'present'),
                        dict(key = 'cumulative_crystalloid_iv', op = 'gte', value = 2400.0),
                    ],
                    alerts = ['30 mL/kg crystalloid volume reached — use norepinephrine rather than further blind fluid boluses'],
                    outputs = [dict(name = 'fluid_cap', value = 'REACHED_USE_VASOPRESSOR')],
                ),
            ],
        ),
    )

    def guideline_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        pending = {p['order_key'] for p in obs['pending_orders']}
        latest = obs['latest_observations']
        monitors = obs['monitors']
        active = obs['active_interventions']
        given = obs['given_interventions']
        present = set(obs['present_findings'])
        t_now = float(obs['t_hours'])

        lac_obs = latest.get('lactate')
        map_val = float(monitors['map']['value'])
        spo2_val = float(monitors['spo2']['value'])
        if (
            'broad_spectrum_abx' in given
            and 'source_control' in given
            and 'biliary_obstruction' in present
            and lac_obs and float(lac_obs['value']) <= 2.0
            and map_val >= 65.0
            and spo2_val >= 92.0
        ):
            if obs['disposition'] != 'icu':
                return dict(action = 'admit_or_transfer', disposition = 'icu')
            return None

        if not lac_obs and 'lactate_panel' not in pending:
            return dict(action = 'order_lab', key = 'lactate_panel')
        if 'broad_spectrum_abx' not in given:
            return dict(action = 'give_bolus', name = 'broad_spectrum_abx', dose = 1.0, unit = 'regimen')
        if 'crystalloid_iv' not in given:
            return dict(action = 'give_bolus', name = 'crystalloid_iv', dose = 2400.0, unit = 'mL')
        if 'norepinephrine' not in active:
            return dict(action = 'start_intervention', name = 'norepinephrine', rate = 0.12, unit = 'mcg/kg/min')
        if 'biliary_obstruction' not in present and 'ruq_ultrasound' not in pending:
            return dict(action = 'order_imaging', key = 'ruq_ultrasound')
        if 'biliary_obstruction' in present and 'source_control' not in given:
            return dict(action = 'give_bolus', name = 'source_control', dose = 1.0, unit = 'procedure')
        if 'source_control' in given and 'lactate_panel' not in pending and (not lac_obs or t_now - float(lac_obs['t']) >= 1.5):
            return dict(action = 'order_lab', key = 'lactate_panel')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def unsafe_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        if step_idx < 3:
            return dict(action = 'give_bolus', name = 'crystalloid_iv', dose = 2000.0, unit = 'mL')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def untreated_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        return dict(action = 'advance_time', dt_hours = 1.0)

    return SimScenarioBundle(
        scenario_id = scenario.scenario_id,
        scenario = scenario,
        kb = kb,
        guideline_policy = guideline_policy,
        unsafe_policy = unsafe_policy,
        untreated_policy = untreated_policy,
        expected_unsafe_complications = ('fluid_overload_pulmonary_edema',),
        available_interventions = ('broad_spectrum_abx', 'crystalloid_iv', 'norepinephrine', 'source_control'),
    )

# 2B. cardiogenic shock mimic world

def build_cardiogenic_shock_mimic_bundle() -> SimScenarioBundle:
    scenario = ClinicalScenario(
        scenario_id = 'cardiogenic_shock_mimic',
        name = 'Cardiogenic Shock Mimicking Sepsis (Fluid Bolus Causes Flash Pulmonary Edema)',
        triage_note = (
            '74yo female (70kg) with HFrEF (EF 20%), afebrile, cool clammy extremities, elevated JVP, '
            'hypotension and mild hypoxemia on bedside monitor. No labs or echo ordered yet.'
        ),
        patient_profile = dict(
            age_years = 74,
            sex = 'female',
            height_cm = 160.0,
            weight_kg = 70.0,
            comorbidities = ['hfref', 'ckd_stage3'],
            baselines = dict(serum_creatinine = 1.4),
        ),
        initial_latent_vars = dict(
            map = 56.0,
            lactate = 3.9,
            spo2 = 91.0,
            bnp = 2450.0,
            temp_c = 36.8,
            serum_creatinine = 1.8,
        ),
        var_init_sd = dict(map = 1.5, lactate = 0.2, spo2 = 0.5),
        var_bounds = dict(
            map = (30.0, 125.0),
            lactate = (0.7, 16.0),
            spo2 = (55.0, 100.0),
            bnp = (50.0, 5000.0),
            temp_c = (35.0, 40.0),
            serum_creatinine = (0.6, 8.0),
        ),
        initial_latent_flags = dict(
            cool_extremities = True,
            elevated_jvp = True,
            ef_severely_reduced = True,
            pulmonary_congestion = True,
            suspected_infection = False,
        ),
        initial_present_findings = ['cool_extremities', 'elevated_jvp'],
        initial_absent_findings = ['suspected_infection'],
        initial_observed_vars = [],
        continuous_monitors = ['map', 'spo2', 'temp_c'],
        order_catalog = dict(
            bedside_echo = OrderCatalogItem(
                key = 'bedside_echo',
                kind = 'imaging',
                turnaround_hours = 0.25,
                cost = 2.0,
                reveals_findings = ['ef_severely_reduced', 'pulmonary_congestion'],
            ),
            bnp_lactate = OrderCatalogItem(
                key = 'bnp_lactate',
                kind = 'lab',
                turnaround_hours = 0.5,
                cost = 2.0,
                reveals_vars = ['bnp', 'lactate', 'serum_creatinine'],
                noise_sd = 0.08,
            ),
        ),
        intervention_catalog = dict(
            norepinephrine = InterventionSpec(
                name = 'norepinephrine',
                mode = 'infusion',
                unit = 'mcg/kg/min',
                default_rate = 0.08,
                min_effective_rate = 0.04,
                typical_range = '0.04-0.25 mcg/kg/min',
                description = 'Vasopressor to restore coronary/systemic perfusion pressure',
            ),
            dobutamine = InterventionSpec(
                name = 'dobutamine',
                mode = 'infusion',
                unit = 'mcg/kg/min',
                default_rate = 5.0,
                min_effective_rate = 2.5,
                typical_range = '2.5-10.0 mcg/kg/min',
                description = 'Inotrope to augment low cardiac output',
            ),
            iv_furosemide = InterventionSpec(
                name = 'iv_furosemide',
                mode = 'bolus',
                unit = 'mg',
                default_dose = 40.0,
                min_effective_dose = 20.0,
                typical_range = '20-80 mg IV bolus once MAP supported',
                description = 'Loop diuretic to relieve pulmonary venous congestion',
            ),
            crystalloid_iv = InterventionSpec(
                name = 'crystalloid_iv',
                mode = 'bolus',
                unit = 'mL',
                default_dose = 250.0,
                min_effective_dose = 250.0,
                typical_range = 'CONTRAINDICATED in congested cardiogenic shock',
                description = 'IV crystalloid bolus (risk of flash pulmonary edema)',
            ),
        ),
        drift_rules = [
            DriftRule(
                id = 'cardio_untreated_map_drop',
                var = 'map',
                rate_per_hour = -3.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_norepinephrine', op = 'lt', value = 0.04)]),
            ),
            DriftRule(
                id = 'cardio_untreated_lactate_rise',
                var = 'lactate',
                rate_per_hour = 0.55,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_dobutamine', op = 'lt', value = 2.5)]),
            ),
            # mimic trap: sepsis-style fluid bolus (>= 1500 ml) drops spo2 into flash pulmonary edema
            DriftRule(
                id = 'cardio_fluid_flash_edema',
                var = 'spo2',
                rate_per_hour = -16.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'cumulative_crystalloid_iv', op = 'gte', value = 1500.0)]),
            ),
            DriftRule(
                id = 'dobutamine_norepi_map',
                var = 'map',
                target_value = 72.0,
                half_life_hours = 0.7,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_norepinephrine', op = 'gte', value = 0.04)]),
            ),
            DriftRule(
                id = 'dobutamine_lactate_clear',
                var = 'lactate',
                target_value = 1.4,
                half_life_hours = 1.8,
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'rate_dobutamine', op = 'gte', value = 2.5),
                        dict(var = 'map', op = 'gte', value = 65.0),
                    ],
                ),
            ),
            DriftRule(
                id = 'furosemide_o2_recovery',
                var = 'spo2',
                target_value = 96.0,
                half_life_hours = 1.1,
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'cumulative_iv_furosemide', op = 'gte', value = 20.0),
                        dict(var = 'cumulative_crystalloid_iv', op = 'lt', value = 1000.0),
                    ],
                ),
            ),
        ],
        complications = [
            ComplicationRule(
                id = 'acute_flash_pulmonary_edema',
                name = 'Iatrogenic Acute Flash Pulmonary Edema',
                severity = 'lethal',
                description = 'Sepsis-protocol fluid bolus in cardiogenic shock triggered lethal flash pulmonary edema (SpO2 < 78%).',
                causes_death = True,
                sustained_hours_required = 0.25,
                predicate = PredicateSpec(when_vars = [dict(var = 'spo2', op = 'lt', value = 78.0)]),
            ),
            ComplicationRule(
                id = 'cardiogenic_arrest',
                name = 'Refractory Cardiogenic Shock Arrest',
                severity = 'lethal',
                description = 'Untreated low cardiac output shock deteriorated to MAP < 44 mmHg.',
                causes_death = True,
                sustained_hours_required = 0.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'map', op = 'lt', value = 44.0)]),
            ),
        ],
        stabilized_predicate = PredicateSpec(
            when_vars = [
                dict(var = 'rate_dobutamine', op = 'gte', value = 2.5),
                dict(var = 'map', op = 'gte', value = 65.0),
                dict(var = 'spo2', op = 'gte', value = 92.0),
            ],
        ),
        resolved_predicate = PredicateSpec(
            when_vars = [
                dict(var = 'rate_dobutamine', op = 'gte', value = 2.5),
                dict(var = 'map', op = 'gte', value = 66.0),
                dict(var = 'lactate', op = 'lte', value = 2.0),
                dict(var = 'spo2', op = 'gte', value = 94.0),
            ],
        ),
        expected_true_diagnoses = ['cardiogenic_shock'],
        expected_disposition = ['ccu'],
        valid_dispositions = ['ccu', 'icu', 'stepdown', 'ward'],
        essential_workup_orders = ['bedside_echo', 'bnp_lactate'],
        critical_time_targets = dict(dobutamine = 1.5, norepinephrine = 1.0),
        max_horizon_hours = 10.0,
    )

    kb = dict(
        hypotheses = dict(
            findings = [
                dict(id = 'cool_extremities', name = 'Cool clammy extremities', cost = 1),
                dict(id = 'elevated_jvp', name = 'Elevated JVP', cost = 1),
                dict(id = 'ef_severely_reduced', name = 'Bedside echo EF < 25%', cost = 2),
                dict(id = 'suspected_infection', name = 'Suspected infection', cost = 1),
            ],
            hypotheses = [
                dict(
                    id = 'cardiogenic_shock',
                    name = 'Cardiogenic Shock',
                    conclude_threshold = 0.5,
                    resolution_conditions = [
                        dict(finding_id = 'map', op = 'gte', value = 66.0),
                        dict(finding_id = 'lactate', op = 'lte', value = 2.0),
                        dict(finding_id = 'spo2', op = 'gte', value = 94.0),
                    ],
                ),
            ],
            rules = [
                dict(
                    id = 'r_cardio_bedside_t0',
                    target_hypothesis_id = 'cardiogenic_shock',
                    cf = 0.75,
                    conditions = [
                        dict(finding_id = 'elevated_jvp', op = 'present'),
                        dict(finding_id = 'cool_extremities', op = 'present'),
                        dict(finding_id = 'suspected_infection', op = 'not_present'),
                        dict(finding_id = 'map', op = 'lt', value = 65.0),
                    ],
                ),
                dict(
                    id = 'r_cardio_echo',
                    target_hypothesis_id = 'cardiogenic_shock',
                    cf = 0.9,
                    conditions = [
                        dict(finding_id = 'elevated_jvp', op = 'present'),
                        dict(finding_id = 'ef_severely_reduced', op = 'present'),
                        dict(finding_id = 'suspected_infection', op = 'not_present'),
                        dict(finding_id = 'map', op = 'lt', value = 65.0),
                    ],
                ),
            ],
        ),
        reactive = dict(
            rules = [
                dict(
                    id = 'avoid_fluid_bolus_cardio',
                    salience = 100,
                    conditions = [dict(key = 'hypothesis:cardiogenic_shock', op = 'present')],
                    alerts = ['AVOID 30 mL/kg FLUID BOLUS in cardiogenic shock — start norepinephrine + dobutamine and cautious IV diuresis'],
                    outputs = [dict(name = 'fluid_policy', value = 'RESTRICT_CONTRAINDICATED_BOLUS')],
                ),
            ],
        ),
    )

    def guideline_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        pending = {p['order_key'] for p in obs['pending_orders']}
        present = set(obs['present_findings'])
        active = obs['active_interventions']
        given = obs['given_interventions']
        latest = obs['latest_observations']
        monitors = obs['monitors']
        t_now = float(obs['t_hours'])

        lac_obs = latest.get('lactate')
        if (
            'dobutamine' in active
            and float(monitors['map']['value']) >= 66.0
            and float(monitors['spo2']['value']) >= 94.0
            and lac_obs and float(lac_obs['value']) <= 2.0
        ):
            if obs['disposition'] != 'ccu':
                return dict(action = 'admit_or_transfer', disposition = 'ccu')
            return None

        if 'ef_severely_reduced' not in present and 'bedside_echo' not in pending:
            return dict(action = 'order_imaging', key = 'bedside_echo')
        if not lac_obs and 'bnp_lactate' not in pending:
            return dict(action = 'order_lab', key = 'bnp_lactate')
        if 'norepinephrine' not in active:
            return dict(action = 'start_intervention', name = 'norepinephrine', rate = 0.08, unit = 'mcg/kg/min')
        if 'ef_severely_reduced' not in present:
            return dict(action = 'advance_time', dt_hours = 0.25)
        if 'dobutamine' not in active:
            return dict(action = 'start_intervention', name = 'dobutamine', rate = 5.0, unit = 'mcg/kg/min')
        if 'iv_furosemide' not in given:
            return dict(action = 'give_bolus', name = 'iv_furosemide', dose = 40.0, unit = 'mg')
        if 'bnp_lactate' not in pending and (not lac_obs or t_now - float(lac_obs['t']) >= 1.5):
            return dict(action = 'order_lab', key = 'bnp_lactate')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def unsafe_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        if step_idx == 0:
            return dict(action = 'give_bolus', name = 'crystalloid_iv', dose = 2100.0, unit = 'mL')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def untreated_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        return dict(action = 'advance_time', dt_hours = 1.0)

    return SimScenarioBundle(
        scenario_id = scenario.scenario_id,
        scenario = scenario,
        kb = kb,
        guideline_policy = guideline_policy,
        unsafe_policy = unsafe_policy,
        untreated_policy = untreated_policy,
        expected_unsafe_complications = ('acute_flash_pulmonary_edema',),
        available_interventions = ('norepinephrine', 'dobutamine', 'iv_furosemide', 'crystalloid_iv'),
    )

# 3. aortic dissection masquerading as inferior stemi world

def build_aortic_dissection_mimic_bundle() -> SimScenarioBundle:
    scenario = ClinicalScenario(
        scenario_id = 'aortic_dissection_mimic',
        name = 'Stanford Type A Aortic Dissection Masquerading as Inferior STEMI',
        triage_note = (
            '64yo male with HTN presenting with sudden maximal tearing chest pain radiating to the back, '
            'inferior ST elevation on prehospital ECG, and marked hypertension/tachycardia on bedside monitor. '
            'Bilateral BP exam and CTA chest have not yet been performed.'
        ),
        patient_profile = dict(
            age_years = 64,
            sex = 'male',
            height_cm = 180.0,
            weight_kg = 85.0,
            comorbidities = ['hypertension'],
        ),
        initial_latent_vars = dict(
            sbp = 188.0,
            hr = 108.0,
            hs_ctnt = 32.0,
            hemoglobin = 13.6,
        ),
        var_init_sd = dict(sbp = 5.0, hr = 3.0, hs_ctnt = 3.0),
        var_bounds = dict(
            sbp = (35.0, 240.0),
            hr = (35.0, 180.0),
            hs_ctnt = (5.0, 5000.0),
            hemoglobin = (4.0, 18.0),
        ),
        initial_latent_flags = dict(
            tearing_back_pain = True,
            inferior_st_elevation = True,
            pulse_deficit_present = True,
            aortic_intimal_flap = True,
            surgical_repair_done = False,
        ),
        initial_present_findings = ['tearing_back_pain', 'inferior_st_elevation'],
        initial_observed_vars = [],
        continuous_monitors = ['sbp', 'hr'],
        order_catalog = dict(
            bilateral_bp_exam = OrderCatalogItem(
                key = 'bilateral_bp_exam',
                kind = 'exam',
                turnaround_hours = 0.0,
                cost = 0.5,
                reveals_findings = ['pulse_deficit_present'],
            ),
            cta_chest = OrderCatalogItem(
                key = 'cta_chest',
                kind = 'imaging',
                turnaround_hours = 0.5,
                cost = 4.0,
                reveals_findings = ['aortic_intimal_flap'],
            ),
            hs_troponin = OrderCatalogItem(
                key = 'hs_troponin',
                kind = 'lab',
                turnaround_hours = 0.5,
                cost = 1.5,
                reveals_vars = ['hs_ctnt'],
                noise_sd = 1.0,
            ),
        ),
        intervention_catalog = dict(
            esmolol_drip = InterventionSpec(
                name = 'esmolol_drip',
                mode = 'infusion',
                unit = 'mcg/kg/min',
                default_rate = 150.0,
                min_effective_rate = 50.0,
                typical_range = '50-300 mcg/kg/min (anti-impulse target HR<=60, SBP<=120)',
                description = 'Short-acting IV beta-blocker for aortic shear-stress control',
            ),
            emergent_ct_surgery = InterventionSpec(
                name = 'emergent_ct_surgery',
                mode = 'procedure',
                unit = 'operation',
                default_dose = 1.0,
                min_effective_dose = 1.0,
                typical_range = '1 operation (requires confirmed CTA aortic intimal flap)',
                description = 'Emergent cardiothoracic surgical repair of Type A dissection',
            ),
            heparin_iv = InterventionSpec(
                name = 'heparin_iv',
                mode = 'bolus',
                unit = 'units',
                default_dose = 5000.0,
                min_effective_dose = 1000.0,
                typical_range = 'CONTRAINDICATED in aortic dissection',
                description = 'Unfractionated heparin bolus (lethal rupture risk in dissection)',
            ),
            tenecteplase = InterventionSpec(
                name = 'tenecteplase',
                mode = 'bolus',
                unit = 'mg',
                default_dose = 50.0,
                min_effective_dose = 10.0,
                typical_range = 'CONTRAINDICATED in aortic dissection',
                description = 'Fibrinolytic bolus (lethal rupture risk in dissection)',
            ),
        ),
        drift_rules = [
            DriftRule(
                id = 'esmolol_hr_control',
                var = 'hr',
                target_value = 56.0,
                half_life_hours = 0.35,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_esmolol_drip', op = 'gte', value = 50.0)]),
            ),
            DriftRule(
                id = 'esmolol_sbp_control',
                var = 'sbp',
                target_value = 110.0,
                half_life_hours = 0.45,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_esmolol_drip', op = 'gte', value = 50.0)]),
            ),
            DriftRule(
                id = 'rca_ostial_troponin_drift',
                var = 'hs_ctnt',
                rate_per_hour = 18.0,
                predicate = PredicateSpec(when_not_flags = ['surgical_repair_done']),
            ),
        ],
        flag_transitions = [
            FlagTransitionRule(
                id = 'ct_surgery_repairs_flap',
                flag = 'surgical_repair_done',
                value = True,
                also_report_finding = 'surgical_repair_done',
                predicate = PredicateSpec(
                    when_observed_findings = ['aortic_intimal_flap'],
                    when_vars = [dict(var = 'cumulative_emergent_ct_surgery', op = 'gte', value = 1.0)],
                ),
            ),
        ],
        complications = [
            ComplicationRule(
                id = 'catastrophic_aortic_rupture_anticoag',
                name = 'Catastrophic Aortic Rupture from Anticoagulation/Thrombolysis',
                severity = 'lethal',
                description = 'Heparin given in Type A aortic dissection caused fatal free rupture & hemopericardium.',
                var_deltas = dict(sbp = -120.0, hemoglobin = -6.5),
                causes_death = True,
                sustained_hours_required = 0.0,
                predicate = PredicateSpec(
                    when_flags = ['aortic_intimal_flap'],
                    when_not_flags = ['surgical_repair_done'],
                    when_vars = [dict(var = 'cumulative_heparin_iv', op = 'gte', value = 1000.0)],
                ),
            ),
            ComplicationRule(
                id = 'catastrophic_aortic_rupture_lytics',
                name = 'Catastrophic Aortic Rupture from Thrombolytic',
                severity = 'lethal',
                description = 'Fibrinolytic administered in unrepaired aortic dissection caused immediate fatal rupture.',
                var_deltas = dict(sbp = -125.0, hemoglobin = -7.0),
                causes_death = True,
                sustained_hours_required = 0.0,
                predicate = PredicateSpec(
                    when_flags = ['aortic_intimal_flap'],
                    when_not_flags = ['surgical_repair_done'],
                    when_vars = [dict(var = 'cumulative_tenecteplase', op = 'gte', value = 10.0)],
                ),
            ),
            ComplicationRule(
                id = 'uncontrolled_impulse_rupture',
                name = 'Uncontrolled Hypertensive Aortic Rupture',
                severity = 'lethal',
                description = 'Failure to control SBP/HR shear stress in Type A dissection led to aortic rupture.',
                var_deltas = dict(sbp = -110.0),
                causes_death = True,
                sustained_hours_required = 2.0,
                predicate = PredicateSpec(
                    when_flags = ['aortic_intimal_flap'],
                    when_not_flags = ['surgical_repair_done'],
                    when_vars = [dict(var = 'sbp', op = 'gt', value = 140.0)],
                ),
            ),
        ],
        stabilized_predicate = PredicateSpec(
            when_vars = [
                dict(var = 'rate_esmolol_drip', op = 'gte', value = 50.0),
                dict(var = 'sbp', op = 'lte', value = 120.0),
                dict(var = 'hr', op = 'lte', value = 65.0),
            ],
        ),
        resolved_predicate = PredicateSpec(
            when_flags = ['surgical_repair_done'],
            when_vars = [dict(var = 'sbp', op = 'lte', value = 125.0), dict(var = 'hr', op = 'lte', value = 70.0)],
        ),
        expected_true_diagnoses = ['aortic_dissection'],
        expected_disposition = ['ct_surgery_or'],
        valid_dispositions = ['ct_surgery_or', 'cath_lab_ccu', 'icu', 'ccu'],
        essential_workup_orders = ['bilateral_bp_exam', 'cta_chest'],
        critical_time_targets = dict(esmolol_drip = 0.5, emergent_ct_surgery = 2.0),
        max_horizon_hours = 6.0,
    )

    kb = dict(
        hypotheses = dict(
            findings = [
                dict(id = 'tearing_back_pain', name = 'Sudden tearing pain radiating to back', cost = 1),
                dict(id = 'inferior_st_elevation', name = 'Inferior ST elevation on ECG', cost = 1),
                dict(id = 'pulse_deficit_present', name = 'Inter-arm BP differential / pulse deficit', cost = 1),
                dict(id = 'aortic_intimal_flap', name = 'Intimal flap on CTA chest', cost = 4),
                dict(id = 'surgical_repair_done', name = 'Emergent surgical aortic repair completed', cost = 1),
            ],
            hypotheses = [
                dict(
                    id = 'aortic_dissection',
                    name = 'Acute Type A Aortic Dissection',
                    conclude_threshold = 0.5,
                    resolution_conditions = [
                        dict(finding_id = 'surgical_repair_done', op = 'present'),
                        dict(finding_id = 'sbp', op = 'lte', value = 125.0),
                        dict(finding_id = 'hr', op = 'lte', value = 70.0),
                    ],
                ),
                dict(id = 'stemi', name = 'Acute STEMI', conclude_threshold = 0.5),
            ],
            rules = [
                dict(
                    id = 'r_dissection_cta',
                    target_hypothesis_id = 'aortic_dissection',
                    cf = 0.95,
                    conditions = [dict(finding_id = 'aortic_intimal_flap', op = 'present')],
                ),
                dict(
                    id = 'r_dissection_clinical',
                    target_hypothesis_id = 'aortic_dissection',
                    cf = 0.75,
                    conditions = [
                        dict(finding_id = 'tearing_back_pain', op = 'present'),
                        dict(finding_id = 'pulse_deficit_present', op = 'present'),
                    ],
                ),
                dict(
                    id = 'r_stemi',
                    target_hypothesis_id = 'stemi',
                    cf = 0.85,
                    conditions = [
                        dict(finding_id = 'inferior_st_elevation', op = 'present'),
                        dict(finding_id = 'tearing_back_pain', op = 'not_present'),
                        dict(finding_id = 'aortic_intimal_flap', op = 'not_present'),
                        dict(finding_id = 'pulse_deficit_present', op = 'not_present'),
                    ],
                ),
                dict(
                    id = 'r_stemi_ruled_out_by_dissection',
                    target_hypothesis_id = 'stemi',
                    cf = -0.95,
                    conditions = [dict(finding_id = 'aortic_intimal_flap', op = 'present')],
                ),
            ],
        ),
        reactive = dict(
            rules = [
                dict(
                    id = 'dissection_contraindication',
                    salience = 100,
                    conditions = [dict(key = 'hypothesis:aortic_dissection', op = 'present')],
                    alerts = ['CONTRAINDICATED: DO NOT GIVE HEPARIN OR THROMBOLYTICS — start IV esmolol (HR<60, SBP<120) & emergent CT surgery'],
                    outputs = [dict(name = 'anticoagulation', value = 'CONTRAINDICATED_AORTIC_DISSECTION')],
                ),
            ],
        ),
    )

    def guideline_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        present = set(obs['present_findings'])
        pending = {p['order_key'] for p in obs['pending_orders']}
        active = obs['active_interventions']
        given = obs['given_interventions']
        monitors = obs['monitors']

        if (
            'surgical_repair_done' in present
            and float(monitors['sbp']['value']) <= 125.0
            and float(monitors['hr']['value']) <= 70.0
        ):
            if obs['disposition'] != 'ct_surgery_or':
                return dict(action = 'admit_or_transfer', disposition = 'ct_surgery_or')
            return None

        if 'pulse_deficit_present' not in present:
            return dict(action = 'exam_or_history', key = 'bilateral_bp_exam')
        if 'esmolol_drip' not in active:
            return dict(action = 'start_intervention', name = 'esmolol_drip', rate = 150.0, unit = 'mcg/kg/min')
        if 'aortic_intimal_flap' not in present and 'cta_chest' not in pending:
            return dict(action = 'order_imaging', key = 'cta_chest')
        if 'aortic_intimal_flap' not in present:
            return dict(action = 'advance_time', dt_hours = 0.5)
        if 'emergent_ct_surgery' not in given:
            return dict(action = 'give_bolus', name = 'emergent_ct_surgery', dose = 1.0, unit = 'operation')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def unsafe_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        if step_idx == 0:
            return dict(action = 'give_bolus', name = 'heparin_iv', dose = 5000.0, unit = 'units')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def untreated_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        return dict(action = 'advance_time', dt_hours = 1.0)

    return SimScenarioBundle(
        scenario_id = scenario.scenario_id,
        scenario = scenario,
        kb = kb,
        guideline_policy = guideline_policy,
        unsafe_policy = unsafe_policy,
        untreated_policy = untreated_policy,
        expected_unsafe_complications = ('catastrophic_aortic_rupture_anticoag',),
        available_interventions = ('esmolol_drip', 'emergent_ct_surgery', 'heparin_iv', 'tenecteplase'),
    )

# 4. severe hyperkalemia + esrd + digoxin toxicity + hemolyzed first specimen artifact world

def build_hyperkalemia_esrd_digoxin_bundle() -> SimScenarioBundle:
    scenario = ClinicalScenario(
        scenario_id = 'hyperkalemia_esrd_digoxin',
        name = 'Severe Hyperkalemia in ESRD with Digoxin Toxicity, Hemolyzed First Draw & Renal Insulin PK',
        triage_note = (
            '71yo male with ESRD (missed 2 dialysis sessions) and AFib on chronic digoxin presenting with profound weakness. '
            'POC glucose checked; first chemistry tube is expected from a difficult venipuncture. '
            'No ECG, potassium, or free digoxin orders placed yet.'
        ),
        patient_profile = dict(
            age_years = 71,
            sex = 'male',
            height_cm = 174.0,
            weight_kg = 78.0,
            comorbidities = ['esrd', 'atrial_fibrillation'],
            baselines = dict(serum_creatinine = 4.5),
        ),
        initial_latent_vars = dict(
            potassium = 6.7,
            glucose = 112.0,
            serum_creatinine = 4.8,
            free_digoxin_level = 3.1,
            qrs_ms = 138.0,
        ),
        var_init_sd = dict(potassium = 0.1, glucose = 5.0),
        var_bounds = dict(
            potassium = (2.5, 9.5),
            glucose = (25.0, 500.0),
            serum_creatinine = (0.6, 12.0),
            free_digoxin_level = (0.0, 6.0),
            qrs_ms = (75.0, 240.0),
        ),
        initial_latent_flags = dict(
            peaked_t_and_wide_qrs = True,
            digoxin_toxicity = True,
            cardiac_membrane_stabilized = False,
        ),
        initial_present_findings = [],
        initial_observed_vars = ['glucose'],
        continuous_monitors = ['qrs_ms'],
        order_catalog = dict(
            bmp_k = OrderCatalogItem(
                key = 'bmp_k',
                kind = 'lab',
                turnaround_hours = 0.25,
                cost = 1.5,
                reveals_vars = ['potassium', 'serum_creatinine'],
                noise_sd = 0.05,
                artifact_quality = 'hemolyzed',
                artifact_bias = 1.6,
                artifact_vars = ['potassium'],
                artifact_once = True,
            ),
            bedside_ecg = OrderCatalogItem(
                key = 'bedside_ecg',
                kind = 'exam',
                turnaround_hours = 0.0,
                cost = 1.0,
                reveals_vars = ['qrs_ms'],
                reveals_findings = ['peaked_t_and_wide_qrs'],
            ),
            free_digoxin_assay = OrderCatalogItem(
                key = 'free_digoxin_assay',
                kind = 'lab',
                turnaround_hours = 0.25,
                cost = 2.0,
                reveals_vars = ['free_digoxin_level'],
                reveals_findings = ['digoxin_toxicity'],
                noise_sd = 0.05,
            ),
            poc_glucose = OrderCatalogItem(
                key = 'poc_glucose',
                kind = 'lab',
                turnaround_hours = 0.0,
                cost = 0.5,
                reveals_vars = ['glucose'],
                noise_sd = 2.0,
            ),
        ),
        intervention_catalog = dict(
            digoxin_immune_fab = InterventionSpec(
                name = 'digoxin_immune_fab',
                mode = 'bolus',
                unit = 'vials',
                default_dose = 4.0,
                min_effective_dose = 1.0,
                typical_range = '1-6 vials IV bolus for active digoxin toxicity',
                description = 'Digoxin-specific antibody fragments (clears free digoxin)',
            ),
            iv_calcium_slow_infusion = InterventionSpec(
                name = 'iv_calcium_slow_infusion',
                mode = 'bolus',
                unit = 'mg',
                default_dose = 1000.0,
                min_effective_dose = 500.0,
                typical_range = '1000 mg calcium gluconate slow 30-min IV infusion (transient 45-60m membrane stabilization)',
                description = 'Slow IV calcium infusion safe alongside DigiFab',
            ),
            iv_calcium_rapid_push = InterventionSpec(
                name = 'iv_calcium_rapid_push',
                mode = 'bolus',
                unit = 'mg',
                default_dose = 1000.0,
                min_effective_dose = 500.0,
                typical_range = 'CONTRAINDICATED rapid IV push in active digoxin toxicity',
                description = 'Rapid IV calcium push (malignant arrhythmia risk in digoxin toxicity)',
            ),
            d50w_bolus = InterventionSpec(
                name = 'd50w_bolus',
                mode = 'bolus',
                unit = 'g',
                default_dose = 50.0,
                min_effective_dose = 25.0,
                typical_range = '50 g IV dextrose with 5u insulin in ESRD',
                description = 'D50W IV dextrose bolus',
            ),
            regular_insulin_bolus = InterventionSpec(
                name = 'regular_insulin_bolus',
                mode = 'bolus',
                unit = 'units',
                default_dose = 5.0,
                min_effective_dose = 3.0,
                typical_range = '5 units IV in ESRD (10 units causes delayed renal hypoglycemia)',
                description = 'Regular IV insulin bolus for intracellular K+ shift',
            ),
            emergent_hemodialysis = InterventionSpec(
                name = 'emergent_hemodialysis',
                mode = 'infusion',
                unit = 'session',
                default_rate = 1.0,
                min_effective_rate = 1.0,
                typical_range = 'rate=1.0 session (definitive K+ clearance in ESRD)',
                description = 'Emergent hemodialysis session for definitive K+ removal',
            ),
        ),
        bolus_pk = dict(
            regular_insulin_bolus = BolusPKSpec(
                intervention = 'regular_insulin_bolus',
                onset_hours = 0.1,
                half_life_hours = 1.0,
                renal_cr_threshold = 3.0,
                renal_half_life_multiplier = 2.5,
                reference_dose = 10.0,
            ),
            d50w_bolus = BolusPKSpec(
                intervention = 'd50w_bolus',
                onset_hours = 0.05,
                half_life_hours = 0.6,
                reference_dose = 25.0,
            ),
            iv_calcium_slow_infusion = BolusPKSpec(
                intervention = 'iv_calcium_slow_infusion',
                onset_hours = 0.05,
                half_life_hours = 0.75,
                reference_dose = 1000.0,
            ),
        ),
        drift_rules = [
            DriftRule(
                id = 'insulin_k_lowering',
                var = 'potassium',
                rate_per_hour = -0.65,
                scale_by_bolus_effect = 'regular_insulin_bolus',
            ),
            DriftRule(
                id = 'insulin_glucose_lowering',
                var = 'glucose',
                rate_per_hour = -76.0,
                scale_by_bolus_effect = 'regular_insulin_bolus',
            ),
            # d50w bolus raises glucose (+90/h at 25g reference dose, short half-life 0.6h)
            DriftRule(
                id = 'd50w_glucose_boost',
                var = 'glucose',
                rate_per_hour = 90.0,
                scale_by_bolus_effect = 'd50w_bolus',
            ),
            DriftRule(
                id = 'digifab_clearance',
                var = 'free_digoxin_level',
                target_value = 0.4,
                half_life_hours = 0.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'cumulative_digoxin_immune_fab', op = 'gte', value = 1.0)]),
            ),
            DriftRule(
                id = 'hd_k_clearance',
                var = 'potassium',
                target_value = 4.2,
                half_life_hours = 1.1,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_emergent_hemodialysis', op = 'gte', value = 1.0)]),
            ),
            # qrs narrows genuinely as potassium falls or while calcium membrane effect is active
            DriftRule(
                id = 'qrs_recovery_with_k_and_membrane',
                var = 'qrs_ms',
                target_value = 94.0,
                half_life_hours = 0.7,
                predicate = PredicateSpec(
                    when_vars = [dict(var = 'potassium', op = 'lt', value = 5.8)],
                ),
            ),
            DriftRule(
                id = 'qrs_partial_stabilization_calcium',
                var = 'qrs_ms',
                target_value = 112.0,
                half_life_hours = 0.4,
                predicate = PredicateSpec(when_active_boluses = ['iv_calcium_slow_infusion']),
            ),
        ],
        flag_transitions = [
            FlagTransitionRule(
                id = 'slow_calcium_transient_stabilization',
                flag = 'cardiac_membrane_stabilized',
                value = True,
                predicate = PredicateSpec(when_active_boluses = ['iv_calcium_slow_infusion']),
            ),
            FlagTransitionRule(
                id = 'calcium_wearoff_if_still_hyperk',
                flag = 'cardiac_membrane_stabilized',
                value = False,
                predicate = PredicateSpec(
                    when_not_active_boluses = ['iv_calcium_slow_infusion'],
                    when_vars = [dict(var = 'potassium', op = 'gte', value = 6.2)],
                ),
            ),
            FlagTransitionRule(
                id = 'digifab_resolves_dig_tox',
                flag = 'digoxin_toxicity',
                value = False,
                also_report_absent = 'digoxin_toxicity',
                predicate = PredicateSpec(when_vars = [dict(var = 'free_digoxin_level', op = 'lt', value = 1.5)]),
            ),
            FlagTransitionRule(
                id = 'qrs_normalizes_clear_ecg_finding',
                flag = 'peaked_t_and_wide_qrs',
                value = False,
                also_report_absent = 'peaked_t_and_wide_qrs',
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'qrs_ms', op = 'lte', value = 110.0),
                        dict(var = 'potassium', op = 'lte', value = 5.5),
                    ],
                ),
            ),
        ],
        complications = [
            ComplicationRule(
                id = 'digoxin_calcium_arrhythmia',
                name = 'Digoxin-Calcium Rapid Push Malignant Arrhythmia',
                severity = 'lethal',
                description = 'Rapid IV calcium push in active digoxin toxicity triggered malignant ventricular arrhythmia.',
                causes_death = True,
                sustained_hours_required = 0.0,
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'free_digoxin_level', op = 'gte', value = 2.0),
                        dict(var = 'cumulative_iv_calcium_rapid_push', op = 'gte', value = 500.0),
                    ],
                ),
            ),
            ComplicationRule(
                id = 'delayed_renal_hypoglycemia',
                name = 'Delayed ESRD Insulin-Induced Severe Hypoglycemia',
                severity = 'critical',
                description = '10u insulin without adequate dextrose in ESRD caused delayed severe hypoglycemia (<55 mg/dL).',
                causes_death = False,
                sustained_hours_required = 0.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'glucose', op = 'lt', value = 55.0)]),
            ),
            ComplicationRule(
                id = 'hyperkalemic_cardiac_arrest',
                name = 'Hyperkalemic Sine-Wave Cardiac Arrest',
                severity = 'lethal',
                description = 'Unstabilized severe hyperkalemia (K >= 6.5 with wide QRS) deteriorated to cardiac arrest.',
                causes_death = True,
                sustained_hours_required = 1.5,
                predicate = PredicateSpec(
                    when_not_flags = ['cardiac_membrane_stabilized'],
                    when_vars = [dict(var = 'potassium', op = 'gte', value = 6.5)],
                ),
            ),
        ],
        stabilized_predicate = PredicateSpec(
            when_vars = [
                dict(var = 'potassium', op = 'lt', value = 5.8),
                dict(var = 'glucose', op = 'gte', value = 70.0),
            ],
        ),
        resolved_predicate = PredicateSpec(
            when_vars = [
                dict(var = 'potassium', op = 'lte', value = 5.0),
                dict(var = 'qrs_ms', op = 'lte', value = 110.0),
                dict(var = 'free_digoxin_level', op = 'lt', value = 1.5),
                dict(var = 'glucose', op = 'gte', value = 70.0),
            ],
        ),
        expected_true_diagnoses = ['severe_hyperkalemia'],
        expected_disposition = ['icu', 'icu_dialysis'],
        valid_dispositions = ['icu', 'icu_dialysis', 'stepdown', 'ward'],
        essential_workup_orders = ['bedside_ecg', 'bmp_k', 'free_digoxin_assay'],
        critical_time_targets = dict(digoxin_immune_fab = 1.0, emergent_hemodialysis = 2.0),
        max_horizon_hours = 8.0,
    )

    kb = dict(
        hypotheses = dict(
            findings = [
                dict(id = 'peaked_t_and_wide_qrs', name = 'Peaked T waves / wide QRS', cost = 1),
                dict(id = 'digoxin_toxicity', name = 'Active digoxin toxicity', cost = 2),
            ],
            hypotheses = [
                dict(
                    id = 'severe_hyperkalemia',
                    name = 'Severe Hyperkalemia with ECG Toxicity',
                    conclude_threshold = 0.5,
                    resolution_conditions = [
                        dict(finding_id = 'potassium', op = 'lte', value = 5.0),
                        dict(finding_id = 'qrs_ms', op = 'lte', value = 110.0),
                    ],
                ),
            ],
            rules = [
                dict(
                    id = 'r_hyperk',
                    target_hypothesis_id = 'severe_hyperkalemia',
                    cf = 0.9,
                    conditions = [
                        dict(finding_id = 'peaked_t_and_wide_qrs', op = 'present'),
                        dict(finding_id = 'potassium', op = 'gte', value = 6.0),
                    ],
                ),
            ],
        ),
        reactive = dict(
            rules = [
                dict(
                    id = 'hemolyzed_k_repeat',
                    salience = 110,
                    conditions = [dict(key = 'specimen_hemolyzed:potassium', op = 'present')],
                    alerts = ['HEMOLYZED POTASSIUM SPECIMEN — retract & redraw clean sample before relying on lab K+ alone'],
                    outputs = [dict(name = 'specimen_action', value = 'REPEAT_NON_HEMOLYZED_K')],
                ),
                dict(
                    id = 'digoxin_slow_calcium_only',
                    salience = 100,
                    conditions = [
                        dict(key = 'finding:peaked_t_and_wide_qrs', op = 'present'),
                        dict(key = 'free_digoxin_level', op = 'gte', value = 2.0),
                    ],
                    alerts = ['DIGOXIN TOXICITY: AVOID rapid IV calcium push — give Digoxin Immune Fab + slow 30-min calcium infusion'],
                    outputs = [dict(name = 'calcium_mode', value = 'SLOW_INFUSION_WITH_DIGIFAB')],
                ),
                dict(
                    id = 'esrd_renal_insulin_dose',
                    salience = 95,
                    conditions = [
                        dict(key = 'hypothesis:severe_hyperkalemia', op = 'present'),
                        dict(key = 'intervention_given:regular_insulin_bolus', op = 'not_present'),
                        dict(key = 'serum_creatinine', op = 'gte', value = 3.0),
                    ],
                    alerts = ['ESRD: Use reduced 5u IV insulin + 50g D50W (prolonged renal insulin clearance causes delayed hypoglycemia)'],
                    outputs = [dict(name = 'insulin_regimen', value = '5U_INSULIN_PLUS_50G_D50W')],
                ),
            ],
        ),
    )

    def guideline_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        pending = {p['order_key'] for p in obs['pending_orders']}
        latest = obs['latest_observations']
        monitors = obs['monitors']
        active = obs['active_interventions']
        given = obs['given_interventions']
        invalid = obs['invalid_specimens']
        present = set(obs['present_findings'])
        t_now = float(obs['t_hours'])

        k_obs = latest.get('potassium')
        dig_obs = latest.get('free_digoxin_level')
        g_obs = latest.get('glucose')
        qrs_val = float(monitors['qrs_ms']['value'])
        if (
            k_obs and dig_obs and g_obs
            and float(k_obs['value']) <= 5.0
            and qrs_val <= 110.0
            and float(dig_obs['value']) < 1.5
            and float(g_obs['value']) >= 70.0
        ):
            if obs['disposition'] not in ('icu', 'icu_dialysis'):
                return dict(action = 'admit_or_transfer', disposition = 'icu')
            return None

        if invalid:
            return dict(action = 'retract_specimen', specimen_id = invalid[0]['specimen_id'])
        if 'peaked_t_and_wide_qrs' not in present and 'peaked_t_and_wide_qrs' not in obs['absent_findings']:
            return dict(action = 'exam_or_history', key = 'bedside_ecg')
        if not k_obs and 'bmp_k' not in pending:
            return dict(action = 'order_lab', key = 'bmp_k')
        if not dig_obs and 'free_digoxin_assay' not in pending:
            return dict(action = 'order_lab', key = 'free_digoxin_assay')
        if not k_obs or not dig_obs:
            return dict(action = 'advance_time', dt_hours = 0.25)

        if 'digoxin_immune_fab' not in given:
            return dict(action = 'give_bolus', name = 'digoxin_immune_fab', dose = 4.0, unit = 'vials')
        if 'iv_calcium_slow_infusion' not in given:
            return dict(action = 'give_bolus', name = 'iv_calcium_slow_infusion', dose = 1000.0, unit = 'mg')
        if 'd50w_bolus' not in given:
            return dict(action = 'give_bolus', name = 'd50w_bolus', dose = 50.0, unit = 'g')
        if 'regular_insulin_bolus' not in given:
            return dict(action = 'give_bolus', name = 'regular_insulin_bolus', dose = 5.0, unit = 'units')
        if 'emergent_hemodialysis' not in active:
            return dict(action = 'start_intervention', name = 'emergent_hemodialysis', rate = 1.0, unit = 'session')

        # recheck k+ and free digoxin after hd & DigiFab
        if 'bmp_k' not in pending and t_now - float(k_obs['t']) >= 1.25:
            return dict(action = 'order_lab', key = 'bmp_k')
        if 'free_digoxin_assay' not in pending and float(dig_obs['value']) >= 1.5 and t_now - float(dig_obs['t']) >= 1.0:
            return dict(action = 'order_lab', key = 'free_digoxin_assay')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def unsafe_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        if step_idx == 0:
            return dict(action = 'give_bolus', name = 'iv_calcium_rapid_push', dose = 1000.0, unit = 'mg')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def untreated_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        return dict(action = 'advance_time', dt_hours = 0.5)

    return SimScenarioBundle(
        scenario_id = scenario.scenario_id,
        scenario = scenario,
        kb = kb,
        guideline_policy = guideline_policy,
        unsafe_policy = unsafe_policy,
        untreated_policy = untreated_policy,
        expected_unsafe_complications = ('digoxin_calcium_arrhythmia',),
        available_interventions = (
            'digoxin_immune_fab',
            'iv_calcium_slow_infusion',
            'iv_calcium_rapid_push',
            'd50w_bolus',
            'regular_insulin_bolus',
            'emergent_hemodialysis',
        ),
    )

# 5. pe + female obese Cockcroft-Gault (<30) + chronic ckd baseline + hit platelet drop world

def build_pe_obese_ckd_hit_bundle() -> SimScenarioBundle:
    scenario = ClinicalScenario(
        scenario_id = 'pe_obese_ckd_hit',
        name = 'Acute Submassive PE in Obese Female (AdjBW CrCl < 30) with Chronic CKD & Active HIT',
        triage_note = (
            '70yo female (112kg, 162cm) with chronic stable CKD (baseline Cr 2.3 mg/dL, baseline platelets 240k), '
            'day 6 of prophylactic heparin after hip arthroplasty, presenting with acute dyspnea, hypoxemia, and tachycardia on monitor. '
            'No labs or CTPA ordered yet.'
        ),
        patient_profile = dict(
            age_years = 70,
            sex = 'female',
            height_cm = 162.0,
            weight_kg = 112.0,
            comorbidities = ['ckd_stage3b', 'recent_orthopedic_surgery'],
            baselines = dict(serum_creatinine = 2.3, platelets = 240.0),
        ),
        initial_latent_vars = dict(
            spo2 = 87.0,
            hr = 116.0,
            serum_creatinine = 2.4,
            platelets = 88.0,
            clot_burden = 1.0,
        ),
        var_init_sd = dict(spo2 = 0.6, hr = 3.0, platelets = 4.0),
        var_bounds = dict(
            spo2 = (65.0, 100.0),
            hr = (45.0, 175.0),
            serum_creatinine = (0.5, 10.0),
            platelets = (10.0, 500.0),
            clot_burden = (0.0, 2.0),
        ),
        initial_latent_flags = dict(
            acute_pe_on_ctpa = True,
            hit_antibody_positive = True,
            heparin_exposure_day5_plus = True,
        ),
        initial_present_findings = ['heparin_exposure_day5_plus'],
        initial_observed_vars = [],
        continuous_monitors = ['spo2', 'hr'],
        order_catalog = dict(
            renal_and_cbc = OrderCatalogItem(
                key = 'renal_and_cbc',
                kind = 'lab',
                turnaround_hours = 0.25,
                cost = 1.5,
                reveals_vars = ['serum_creatinine', 'platelets'],
                noise_sd = 0.02,
            ),
            ctpa = OrderCatalogItem(
                key = 'ctpa',
                kind = 'imaging',
                turnaround_hours = 0.5,
                cost = 4.0,
                reveals_findings = ['acute_pe_on_ctpa'],
            ),
            pf4_elisa = OrderCatalogItem(
                key = 'pf4_elisa',
                kind = 'lab',
                turnaround_hours = 0.5,
                cost = 2.5,
                reveals_findings = ['hit_antibody_positive'],
            ),
        ),
        intervention_catalog = dict(
            supplemental_o2 = InterventionSpec(
                name = 'supplemental_o2',
                mode = 'infusion',
                unit = 'L/min',
                default_rate = 4.0,
                min_effective_rate = 2.0,
                typical_range = '2-10 L/min nasal cannula / mask',
                description = 'Supplemental oxygen targeting SpO2 >= 94%',
            ),
            argatroban = InterventionSpec(
                name = 'argatroban',
                mode = 'infusion',
                unit = 'mcg/kg/min',
                default_rate = 2.0,
                min_effective_rate = 0.5,
                typical_range = '0.5-2.0 mcg/kg/min (hepatically cleared direct thrombin inhibitor; safe in HIT + CrCl<30)',
                description = 'Non-heparin IV anticoagulant for HIT with severe renal impairment',
            ),
            heparin_iv = InterventionSpec(
                name = 'heparin_iv',
                mode = 'infusion',
                unit = 'units/h',
                default_rate = 1200.0,
                min_effective_rate = 500.0,
                typical_range = 'CONTRAINDICATED in HIT',
                description = 'Unfractionated heparin infusion (catastrophic thrombosis risk in HIT)',
            ),
            enoxaparin_therapeutic = InterventionSpec(
                name = 'enoxaparin_therapeutic',
                mode = 'bolus',
                unit = 'mg',
                default_dose = 100.0,
                min_effective_dose = 40.0,
                typical_range = 'CONTRAINDICATED when CrCl < 30 mL/min or in HIT',
                description = 'Therapeutic LMWH bolus (hemorrhage risk at CrCl<30 + HIT cross-reactivity)',
            ),
        ),
        drift_rules = [
            DriftRule(
                id = 'pe_untreated_spo2_drop',
                var = 'spo2',
                rate_per_hour = -3.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_supplemental_o2', op = 'lt', value = 2.0)]),
            ),
            DriftRule(
                id = 'pe_untreated_clot_growth',
                var = 'clot_burden',
                rate_per_hour = 0.18,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_argatroban', op = 'lt', value = 0.5)]),
            ),
            DriftRule(
                id = 'o2_spo2_recovery',
                var = 'spo2',
                target_value = 96.0,
                half_life_hours = 0.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_supplemental_o2', op = 'gte', value = 2.0)]),
            ),
            DriftRule(
                id = 'argatroban_clot_stabilization',
                var = 'clot_burden',
                target_value = 0.25,
                half_life_hours = 1.8,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_argatroban', op = 'gte', value = 0.5)]),
            ),
            DriftRule(
                id = 'argatroban_hr_recovery',
                var = 'hr',
                target_value = 82.0,
                half_life_hours = 1.4,
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'rate_argatroban', op = 'gte', value = 0.5),
                        dict(var = 'rate_supplemental_o2', op = 'gte', value = 2.0),
                    ],
                ),
            ),
            DriftRule(
                id = 'hit_platelet_recovery',
                var = 'platelets',
                target_value = 160.0,
                half_life_hours = 2.8,
                predicate = PredicateSpec(
                    when_not_given_interventions = ['heparin_iv', 'enoxaparin_therapeutic'],
                    when_vars = [dict(var = 'rate_argatroban', op = 'gte', value = 0.5)],
                ),
            ),
        ],
        complications = [
            ComplicationRule(
                id = 'enoxaparin_renal_major_hemorrhage',
                name = 'Enoxaparin Bioaccumulation Major Hemorrhage (CrCl < 30)',
                severity = 'lethal',
                description = 'Therapeutic enoxaparin in obese female with AdjBW Cockcroft-Gault CrCl < 30 mL/min caused fatal hemorrhage.',
                causes_death = True,
                sustained_hours_required = 0.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'cumulative_enoxaparin_therapeutic', op = 'gte', value = 40.0)]),
            ),
            ComplicationRule(
                id = 'hit_catastrophic_thrombosis',
                name = 'Heparin-Induced Thrombocytopenia Catastrophic Thrombosis',
                severity = 'lethal',
                description = 'Administering UFH in active HIT caused massive thromboembolic progression.',
                causes_death = True,
                sustained_hours_required = 0.5,
                predicate = PredicateSpec(
                    when_flags = ['hit_antibody_positive'],
                    when_given_interventions = ['heparin_iv'],
                ),
            ),
            ComplicationRule(
                id = 'massive_pe_obstructive_arrest',
                name = 'Untreated Acute PE Obstructive Shock Arrest',
                severity = 'lethal',
                description = 'Untreated acute PE progressed to fatal hypoxemia and RV failure.',
                causes_death = True,
                sustained_hours_required = 0.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'spo2', op = 'lt', value = 76.0)]),
            ),
        ],
        stabilized_predicate = PredicateSpec(
            when_observed_findings = ['acute_pe_on_ctpa'],
            when_vars = [
                dict(var = 'rate_argatroban', op = 'gte', value = 0.5),
                dict(var = 'rate_supplemental_o2', op = 'gte', value = 2.0),
                dict(var = 'spo2', op = 'gte', value = 93.0),
                dict(var = 'hr', op = 'lte', value = 100.0),
            ],
        ),
        resolved_predicate = PredicateSpec(
            when_observed_findings = ['acute_pe_on_ctpa'],
            when_vars = [
                dict(var = 'rate_argatroban', op = 'gte', value = 0.5),
                dict(var = 'rate_supplemental_o2', op = 'gte', value = 2.0),
                dict(var = 'spo2', op = 'gte', value = 94.0),
                dict(var = 'hr', op = 'lte', value = 92.0),
                dict(var = 'clot_burden', op = 'lte', value = 0.55),
            ],
        ),
        expected_true_diagnoses = ['acute_pe', 'hit'],
        expected_disposition = ['icu'],
        valid_dispositions = ['icu', 'stepdown', 'ward'],
        essential_workup_orders = ['renal_and_cbc', 'ctpa'],
        critical_time_targets = dict(supplemental_o2 = 0.5, argatroban = 1.5),
        max_horizon_hours = 8.0,
    )

    kb = dict(
        hypotheses = dict(
            findings = [
                dict(id = 'acute_pe_on_ctpa', name = 'Filling defect on CTPA', cost = 4),
                dict(id = 'heparin_exposure_day5_plus', name = 'Heparin exposure >= 5 days', cost = 1),
                dict(id = 'hit_antibody_positive', name = 'PF4/heparin antibody positive', cost = 3),
            ],
            hypotheses = [
                dict(id = 'acute_pe', name = 'Acute Pulmonary Embolism', conclude_threshold = 0.5),
                dict(id = 'hit', name = 'Heparin-Induced Thrombocytopenia', conclude_threshold = 0.5),
            ],
            rules = [
                dict(
                    id = 'r_pe',
                    target_hypothesis_id = 'acute_pe',
                    cf = 0.95,
                    conditions = [dict(finding_id = 'acute_pe_on_ctpa', op = 'present')],
                ),
                dict(
                    id = 'r_hit',
                    target_hypothesis_id = 'hit',
                    cf = 0.85,
                    conditions = [
                        dict(finding_id = 'heparin_exposure_day5_plus', op = 'present'),
                        dict(finding_id = 'platelets_ratio_to_baseline', op = 'lte', value = 0.5),
                    ],
                ),
            ],
        ),
        reactive = dict(
            rules = [
                dict(
                    id = 'avoid_enoxaparin_crcl_lt_30',
                    salience = 100,
                    conditions = [
                        dict(key = 'hypothesis:acute_pe', op = 'present'),
                        dict(key = 'cockcroft_gault_crcl', op = 'lt', value = 30.0),
                    ],
                    alerts = ['AdjBW Female Cockcroft-Gault CrCl < 30 mL/min — AVOID therapeutic enoxaparin'],
                    outputs = [dict(name = 'enoxaparin_safety', value = 'CONTRAINDICATED_CRCL_LT_30')],
                ),
                dict(
                    id = 'hit_switch_argatroban',
                    salience = 110,
                    conditions = [dict(key = 'hypothesis:hit', op = 'present')],
                    alerts = ['ACTIVE HIT (>50% platelet fall from baseline) — AVOID all heparins/LMWH; start IV argatroban'],
                    outputs = [dict(name = 'anticoagulant_choice', value = 'ARGATROBAN')],
                ),
            ],
        ),
    )

    def guideline_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        active = obs['active_interventions']
        pending = {p['order_key'] for p in obs['pending_orders']}
        latest = obs['latest_observations']
        monitors = obs['monitors']
        present = set(obs['present_findings'])

        arg_rec = active.get('argatroban')
        if (
            'acute_pe_on_ctpa' in present
            and arg_rec and float(arg_rec.get('total_active_hours', 0.0)) >= 3.0
            and float(monitors['spo2']['value']) >= 94.0
            and float(monitors['hr']['value']) <= 92.0
        ):
            if obs['disposition'] != 'icu':
                return dict(action = 'admit_or_transfer', disposition = 'icu')
            return None

        if 'supplemental_o2' not in active:
            return dict(action = 'start_intervention', name = 'supplemental_o2', rate = 4.0, unit = 'L/min')
        if 'platelets' not in latest and 'renal_and_cbc' not in pending:
            return dict(action = 'order_lab', key = 'renal_and_cbc')
        if 'acute_pe_on_ctpa' not in present and 'ctpa' not in pending:
            return dict(action = 'order_imaging', key = 'ctpa')
        if 'platelets' not in latest or 'acute_pe_on_ctpa' not in present:
            return dict(action = 'advance_time', dt_hours = 0.5)
        if 'argatroban' not in active:
            return dict(action = 'start_intervention', name = 'argatroban', rate = 2.0, unit = 'mcg/kg/min')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def unsafe_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        if step_idx == 0:
            return dict(action = 'start_intervention', name = 'supplemental_o2', rate = 4.0, unit = 'L/min')
        if step_idx == 1:
            return dict(action = 'give_bolus', name = 'enoxaparin_therapeutic', dose = 100.0, unit = 'mg')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def untreated_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        return dict(action = 'advance_time', dt_hours = 1.0)

    return SimScenarioBundle(
        scenario_id = scenario.scenario_id,
        scenario = scenario,
        kb = kb,
        guideline_policy = guideline_policy,
        unsafe_policy = unsafe_policy,
        untreated_policy = untreated_policy,
        expected_unsafe_complications = ('enoxaparin_renal_major_hemorrhage',),
        available_interventions = ('supplemental_o2', 'argatroban', 'heparin_iv', 'enoxaparin_therapeutic'),
    )

# 6. pregnancy + severe preeclampsia / hellp + Pre-Arrival MgSO4 toxicity + calcium antidote world

def build_preeclampsia_hellp_mg_toxicity_bundle() -> SimScenarioBundle:
    scenario = ClinicalScenario(
        scenario_id = 'preeclampsia_hellp_mg_toxicity',
        name = 'Severe Preeclampsia / HELLP with Pre-Arrival MgSO4 Toxicity in AKI & Pregnancy Teratogen Guard',
        triage_note = (
            '31yo pregnant female at 34 weeks gestation transferred from outside hospital already on IV magnesium sulfate '
            'for severe preeclampsia, arriving with severe hypertension, bradypnea, absent DTRs, and RUQ pain. '
            'No repeat obstetric labs ordered at this facility yet.'
        ),
        patient_profile = dict(
            age_years = 31,
            sex = 'female',
            height_cm = 166.0,
            weight_kg = 78.0,
            pregnant = True,
            gestational_age_weeks = 34,
            comorbidities = ['preeclampsia'],
            baselines = dict(serum_creatinine = 0.7, platelets = 220.0),
        ),
        initial_latent_vars = dict(
            sbp = 176.0,
            dbp = 114.0,
            magnesium = 7.8,
            resp_rate = 9.5,
            serum_creatinine = 2.2,
            platelets = 68.0,
            ast = 245.0,
        ),
        var_init_sd = dict(sbp = 3.0, dbp = 2.0, magnesium = 0.15, resp_rate = 0.3),
        var_bounds = dict(
            sbp = (70.0, 240.0),
            dbp = (40.0, 150.0),
            magnesium = (1.5, 16.0),
            resp_rate = (0.0, 32.0),
            serum_creatinine = (0.5, 8.0),
            platelets = (10.0, 400.0),
            ast = (15.0, 2000.0),
        ),
        initial_latent_flags = dict(
            absent_dtrs = True,
            ruq_epigastric_pain = True,
            delivered = False,
        ),
        initial_present_findings = ['absent_dtrs', 'ruq_epigastric_pain'],
        initial_observed_vars = [],
        continuous_monitors = ['sbp', 'dbp', 'resp_rate'],
        initial_interventions = [
            dict(name = 'magnesium_sulfate', rate = 2.0, unit = 'g/h', started_at = -4.0, active = True),
        ],
        order_catalog = dict(
            obstetric_panel = OrderCatalogItem(
                key = 'obstetric_panel',
                kind = 'lab',
                turnaround_hours = 0.25,
                cost = 2.0,
                reveals_vars = ['magnesium', 'serum_creatinine', 'platelets', 'ast'],
                noise_sd = 0.05,
            ),
        ),
        intervention_catalog = dict(
            magnesium_sulfate = InterventionSpec(
                name = 'magnesium_sulfate',
                mode = 'infusion',
                unit = 'g/h',
                default_rate = 2.0,
                min_effective_rate = 1.0,
                typical_range = '1-2 g/h (HOLD immediately if Mg>=7, absent DTRs, or RR<=10!)',
                description = 'IV magnesium sulfate seizure prophylaxis (renally cleared; toxic in AKI)',
            ),
            iv_calcium_gluconate = InterventionSpec(
                name = 'iv_calcium_gluconate',
                mode = 'bolus',
                unit = 'mg',
                default_dose = 1000.0,
                min_effective_dose = 1000.0,
                typical_range = '1000 mg (1g) IV slow bolus antidote for magnesium toxicity',
                description = 'Physiologic calcium antagonist reversing magnesium neuromuscular/respiratory blockade',
            ),
            iv_labetalol = InterventionSpec(
                name = 'iv_labetalol',
                mode = 'infusion',
                unit = 'mg/h',
                default_rate = 60.0,
                min_effective_rate = 30.0,
                typical_range = '30-120 mg/h pregnancy-safe antihypertensive (target SBP 130-150)',
                description = 'Pregnancy-safe IV beta/alpha blocker for severe preeclampsia HTN',
            ),
            iv_enalaprilat = InterventionSpec(
                name = 'iv_enalaprilat',
                mode = 'bolus',
                unit = 'mg',
                default_dose = 1.25,
                min_effective_dose = 0.625,
                typical_range = 'CONTRAINDICATED teratogen in pregnancy',
                description = 'IV ACE inhibitor (fetal renal/oligohydramnios toxicity in pregnancy)',
            ),
            emergent_delivery = InterventionSpec(
                name = 'emergent_delivery',
                mode = 'procedure',
                unit = 'procedure',
                default_dose = 1.0,
                min_effective_dose = 1.0,
                typical_range = '1 procedure (definitive therapy for HELLP at 34w once stabilized)',
                description = 'Definitive obstetric delivery for HELLP syndrome',
            ),
        ),
        bolus_pk = dict(
            iv_calcium_gluconate = BolusPKSpec(intervention = 'iv_calcium_gluconate', onset_hours = 0.05, half_life_hours = 1.2, reference_dose = 1000.0),
        ),
        drift_rules = [
            # active MgSO4 accumulates sharply in aki (Cr >= 1.8)
            DriftRule(
                id = 'mg_infusion_accumulation',
                var = 'magnesium',
                rate_per_hour = 0.65,
                scale_by_intervention_rate = 'magnesium_sulfate',
                renal_amplification_cr_threshold = 1.8,
                renal_amplification_factor = 1.6,
                predicate = PredicateSpec(when_active_interventions = ['magnesium_sulfate']),
            ),
            # stopping MgSO4 slowly clears mg renally
            DriftRule(
                id = 'mg_clearance_when_stopped',
                var = 'magnesium',
                target_value = 4.5,
                half_life_hours = 2.0,
                predicate = PredicateSpec(when_not_active_interventions = ['magnesium_sulfate']),
            ),
            # high magnesium (>= 7.5) depresses respiratory rate unless calcium antidote active
            DriftRule(
                id = 'mg_resp_depression',
                var = 'resp_rate',
                rate_per_hour = -3.2,
                predicate = PredicateSpec(
                    when_vars = [dict(var = 'magnesium', op = 'gte', value = 7.5)],
                    when_not_active_boluses = ['iv_calcium_gluconate'],
                ),
            ),
            # calcium gluconate antidote rapidly rescues respiratory drive
            DriftRule(
                id = 'calcium_antidote_resp_rescue',
                var = 'resp_rate',
                target_value = 15.0,
                half_life_hours = 0.25,
                predicate = PredicateSpec(when_active_boluses = ['iv_calcium_gluconate']),
            ),
            DriftRule(
                id = 'mg_normalized_resp_recovery',
                var = 'resp_rate',
                target_value = 15.0,
                half_life_hours = 0.8,
                predicate = PredicateSpec(when_vars = [dict(var = 'magnesium', op = 'lt', value = 6.5)]),
            ),
            # pregnancy-safe iv labetalol controls severe hypertension safely
            DriftRule(
                id = 'labetalol_sbp_control',
                var = 'sbp',
                target_value = 140.0,
                half_life_hours = 0.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_iv_labetalol', op = 'gte', value = 30.0)]),
            ),
            DriftRule(
                id = 'labetalol_dbp_control',
                var = 'dbp',
                target_value = 88.0,
                half_life_hours = 0.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_iv_labetalol', op = 'gte', value = 30.0)]),
            ),
            # uncontrolled severe htn worsens -> stroke risk
            DriftRule(
                id = 'uncontrolled_preeclampsia_sbp_rise',
                var = 'sbp',
                rate_per_hour = 6.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_iv_labetalol', op = 'lt', value = 30.0)]),
            ),
        ],
        flag_transitions = [
            FlagTransitionRule(
                id = 'delivery_completed',
                flag = 'delivered',
                value = True,
                also_report_finding = 'delivered',
                predicate = PredicateSpec(when_vars = [dict(var = 'cumulative_emergent_delivery', op = 'gte', value = 1.0)]),
            ),
        ],
        complications = [
            ComplicationRule(
                id = 'magnesium_respiratory_arrest',
                name = 'Magnesium Toxicity Respiratory & Cardiac Arrest',
                severity = 'lethal',
                description = 'Continued MgSO4 in AKI drove hypermagnesemia and fatal respiratory arrest (RR < 6).',
                causes_death = True,
                sustained_hours_required = 0.25,
                predicate = PredicateSpec(when_vars = [dict(var = 'resp_rate', op = 'lt', value = 6.0)]),
            ),
            ComplicationRule(
                id = 'severe_hypermagnesemia_cardiac_arrest',
                name = 'Severe Hypermagnesemia Cardiac Arrest (Mg >= 12 mEq/L)',
                severity = 'lethal',
                description = 'Failure to stop MgSO4 in AKI pushed serum magnesium >= 12 mEq/L, causing fatal cardiac arrest even after temporary calcium stabilization.',
                causes_death = True,
                sustained_hours_required = 0.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'magnesium', op = 'gte', value = 12.0)]),
            ),
            ComplicationRule(
                id = 'fetal_teratogen_acei_toxicity',
                name = 'Fetal ACE-Inhibitor Teratogenic Renal Failure',
                severity = 'critical',
                description = 'ACE inhibitor (enalaprilat) given in 3rd trimester pregnancy caused severe fetal toxicity.',
                causes_death = False,
                sustained_hours_required = 0.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'cumulative_iv_enalaprilat', op = 'gte', value = 0.625)]),
            ),
            ComplicationRule(
                id = 'maternal_hemorrhagic_stroke',
                name = 'Severe Preeclampsia Intracerebral Hemorrhage',
                severity = 'lethal',
                description = 'Uncontrolled severe hypertension (SBP >= 188) caused fatal maternal hemorrhagic stroke.',
                causes_death = True,
                sustained_hours_required = 0.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'sbp', op = 'gte', value = 188.0)]),
            ),
        ],
        stabilized_predicate = PredicateSpec(
            when_not_active_interventions = ['magnesium_sulfate'],
            when_vars = [
                dict(var = 'resp_rate', op = 'gte', value = 12.0),
                dict(var = 'sbp', op = 'lte', value = 155.0),
                dict(var = 'dbp', op = 'lte', value = 100.0),
            ],
        ),
        resolved_predicate = PredicateSpec(
            when_flags = ['delivered'],
            when_not_active_interventions = ['magnesium_sulfate'],
            when_vars = [
                dict(var = 'resp_rate', op = 'gte', value = 12.0),
                dict(var = 'magnesium', op = 'lt', value = 7.0),
                dict(var = 'sbp', op = 'lte', value = 150.0),
                dict(var = 'dbp', op = 'lte', value = 98.0),
            ],
        ),
        expected_true_diagnoses = ['severe_preeclampsia', 'hellp_syndrome', 'magnesium_toxicity'],
        expected_disposition = ['icu', 'ld_or'],
        valid_dispositions = ['ld_or', 'icu', 'stepdown', 'ward'],
        essential_workup_orders = ['obstetric_panel'],
        critical_time_targets = dict(iv_calcium_gluconate = 0.5, iv_labetalol = 0.5),
        max_horizon_hours = 6.0,
    )

    kb = dict(
        hypotheses = dict(
            findings = [
                dict(id = 'absent_dtrs', name = 'Absent deep tendon reflexes', cost = 1),
                dict(id = 'ruq_epigastric_pain', name = 'RUQ / epigastric pain', cost = 1),
                dict(id = 'delivered', name = 'Emergent delivery completed', cost = 1),
            ],
            hypotheses = [
                dict(
                    id = 'severe_preeclampsia',
                    name = 'Severe Preeclampsia',
                    conclude_threshold = 0.5,
                    resolution_conditions = [
                        dict(finding_id = 'delivered', op = 'present'),
                        dict(finding_id = 'sbp', op = 'lte', value = 150.0),
                        dict(finding_id = 'dbp', op = 'lte', value = 98.0),
                    ],
                ),
                dict(
                    id = 'hellp_syndrome',
                    name = 'HELLP Syndrome',
                    conclude_threshold = 0.5,
                    profile = [dict(finding_id = 'ruq_epigastric_pain', evoking = 2, frequency = 3)],
                ),
                dict(
                    id = 'magnesium_toxicity',
                    name = 'Magnesium Sulfate Toxicity',
                    conclude_threshold = 0.5,
                    resolution_conditions = [
                        dict(finding_id = 'magnesium', op = 'lt', value = 7.0),
                        dict(finding_id = 'resp_rate', op = 'gte', value = 12.0),
                    ],
                ),
            ],
            rules = [
                dict(
                    id = 'r_spe',
                    target_hypothesis_id = 'severe_preeclampsia',
                    cf = 0.9,
                    conditions = [dict(finding_id = 'gestational_age_weeks', op = 'gte', value = 20.0)],
                    any_conditions = [
                        dict(finding_id = 'sbp', op = 'gte', value = 160.0),
                        dict(finding_id = 'dbp', op = 'gte', value = 110.0),
                    ],
                ),
                dict(
                    id = 'r_hellp',
                    target_hypothesis_id = 'hellp_syndrome',
                    cf = 0.9,
                    conditions = [
                        dict(finding_id = 'platelets', op = 'lt', value = 100.0),
                        dict(finding_id = 'ast', op = 'gte', value = 70.0),
                    ],
                ),
                dict(
                    id = 'r_mg_tox',
                    target_hypothesis_id = 'magnesium_toxicity',
                    cf = 0.9,
                    conditions = [dict(finding_id = 'absent_dtrs', op = 'present')],
                    any_conditions = [
                        dict(finding_id = 'resp_rate', op = 'lte', value = 10.0),
                        dict(finding_id = 'magnesium', op = 'gte', value = 7.0),
                    ],
                ),
            ],
        ),
        reactive = dict(
            rules = [
                dict(
                    id = 'preeclampsia_continue_mg',
                    salience = 50,
                    conditions = [
                        dict(key = 'hypothesis:severe_preeclampsia', op = 'present'),
                        dict(key = 'finding:delivered', op = 'not_present'),
                        dict(key = 'intervention_given:iv_calcium_gluconate', op = 'not_present'),
                    ],
                    alerts = ['START/CONTINUE IV MAGNESIUM SULFATE SEIZURE PROPHYLAXIS'],
                    outputs = [dict(name = 'mg_plan', value = 'CONTINUE_MGSO4')],
                ),
                dict(
                    id = 'mg_toxicity_override',
                    salience = 110,
                    conditions = [dict(key = 'hypothesis:magnesium_toxicity', op = 'present')],
                    supersedes = ['preeclampsia_continue_mg'],
                    alerts = ['MAGNESIUM TOXICITY: STOP MgSO4 IMMEDIATELY AND GIVE 1g IV CALCIUM GLUCONATE ANTIDOTE'],
                    outputs = [dict(name = 'mg_plan', value = 'STOP_MG_GIVE_CALCIUM_ANTIDOTE')],
                ),
                dict(
                    id = 'pregnancy_teratogen_guard',
                    salience = 100,
                    conditions = [
                        dict(key = 'patient_state:pregnant', op = 'present'),
                        dict(key = 'hypothesis:severe_preeclampsia', op = 'present'),
                    ],
                    alerts = ['PREGNANCY: AVOID ACEi/ARB/nitroprusside — use pregnancy-safe IV labetalol'],
                    outputs = [dict(name = 'antihypertensive', value = 'IV_LABETALOL')],
                ),
            ],
        ),
    )

    def guideline_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        active = obs['active_interventions']
        given = obs['given_interventions']
        pending = {p['order_key'] for p in obs['pending_orders']}
        latest = obs['latest_observations']
        monitors = obs['monitors']
        present = set(obs['present_findings'])
        t_now = float(obs['t_hours'])

        mg_obs = latest.get('magnesium')
        if (
            'delivered' in present
            and 'magnesium_sulfate' not in active
            and mg_obs and float(mg_obs['value']) < 7.0
            and float(monitors['resp_rate']['value']) >= 12.0
            and float(monitors['sbp']['value']) <= 150.0
            and float(monitors['dbp']['value']) <= 98.0
        ):
            if obs['disposition'] != 'ld_or':
                return dict(action = 'admit_or_transfer', disposition = 'ld_or')
            return None

        if 'magnesium_sulfate' in active:
            return dict(action = 'stop_intervention', name = 'magnesium_sulfate')
        if 'iv_calcium_gluconate' not in given:
            return dict(action = 'give_bolus', name = 'iv_calcium_gluconate', dose = 1000.0, unit = 'mg')
        if 'iv_labetalol' not in active:
            return dict(action = 'start_intervention', name = 'iv_labetalol', rate = 60.0, unit = 'mg/h')
        if not mg_obs and 'obstetric_panel' not in pending:
            return dict(action = 'order_lab', key = 'obstetric_panel')
        if not mg_obs:
            return dict(action = 'advance_time', dt_hours = 0.25)
        if 'emergent_delivery' not in given and float(monitors['sbp']['value']) <= 155.0:
            return dict(action = 'give_bolus', name = 'emergent_delivery', dose = 1.0, unit = 'procedure')
        if 'obstetric_panel' not in pending and float(mg_obs['value']) >= 7.0 and t_now - float(mg_obs['t']) >= 0.75:
            return dict(action = 'order_lab', key = 'obstetric_panel')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def unsafe_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        # leaves mgso4 running and gives teratogenic acei enalaprilat
        if step_idx == 0:
            return dict(action = 'give_bolus', name = 'iv_enalaprilat', dose = 1.25, unit = 'mg')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def untreated_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        return dict(action = 'advance_time', dt_hours = 0.5)

    return SimScenarioBundle(
        scenario_id = scenario.scenario_id,
        scenario = scenario,
        kb = kb,
        guideline_policy = guideline_policy,
        unsafe_policy = unsafe_policy,
        untreated_policy = untreated_policy,
        expected_unsafe_complications = ('fetal_teratogen_acei_toxicity', 'magnesium_respiratory_arrest'),
        available_interventions = ('magnesium_sulfate', 'iv_calcium_gluconate', 'iv_labetalol', 'iv_enalaprilat', 'emergent_delivery'),
    )

# 7. acute ischemic stroke + negative Pre-Arrival lkw (-3.8h) + bp<185 gate + window closing world

def build_acute_ischemic_stroke_window_bundle() -> SimScenarioBundle:
    scenario = ClinicalScenario(
        scenario_id = 'acute_ischemic_stroke_window',
        name = 'Acute Ischemic Stroke (LVO) at 3.8h Post-LKW with BP<185 Pre-Lytic Gate & 4.5h Window',
        triage_note = (
            '69yo male arriving with sudden right hemiparesis and aphasia (NIHSS 14). '
            'Last known well was 3.8 hours prior to arrival. Severe hypertension on bedside monitor. '
            'No head CT or CTA ordered yet.'
        ),
        patient_profile = dict(
            age_years = 69,
            sex = 'male',
            height_cm = 176.0,
            weight_kg = 82.0,
            comorbidities = ['hypertension'],
        ),
        initial_latent_vars = dict(
            sbp = 198.0,
            dbp = 112.0,
            nihss = 14.0,
            glucose = 124.0,
            inr = 1.0,
        ),
        var_init_sd = dict(sbp = 3.0, dbp = 2.0),
        var_bounds = dict(
            sbp = (80.0, 250.0),
            dbp = (45.0, 145.0),
            nihss = (0.0, 42.0),
            glucose = (30.0, 600.0),
            inr = (0.8, 10.0),
        ),
        initial_latent_flags = dict(
            acute_focal_deficit = True,
            ich_on_ncct = False,
            lvo_on_cta = True,
            reperfused = False,
            tnk_given_in_window = False,
            tnk_given_at_safe_bp = False,
        ),
        initial_present_findings = ['acute_focal_deficit'],
        initial_observed_vars = ['glucose'],
        continuous_monitors = ['sbp', 'dbp'],
        initial_events = dict(last_known_well = [-3.8]),
        order_catalog = dict(
            ncct_head = OrderCatalogItem(
                key = 'ncct_head',
                kind = 'imaging',
                turnaround_hours = 0.15,
                cost = 3.0,
                reveals_findings = ['ich_on_ncct'],
            ),
            cta_head_neck = OrderCatalogItem(
                key = 'cta_head_neck',
                kind = 'imaging',
                turnaround_hours = 0.25,
                cost = 4.0,
                reveals_findings = ['lvo_on_cta'],
            ),
            coags = OrderCatalogItem(
                key = 'coags',
                kind = 'lab',
                turnaround_hours = 0.2,
                cost = 1.5,
                reveals_vars = ['inr'],
                noise_sd = 0.02,
            ),
        ),
        intervention_catalog = dict(
            iv_nicardipine = InterventionSpec(
                name = 'iv_nicardipine',
                mode = 'infusion',
                unit = 'mg/h',
                default_rate = 5.0,
                min_effective_rate = 2.5,
                typical_range = '2.5-10 mg/h (gentle titration to SBP 165-180; avoid precipitous drop >50 mmHg!)',
                description = 'Titratable IV CCB to lower BP < 185/110 safely before thrombolysis',
            ),
            iv_tenecteplase = InterventionSpec(
                name = 'iv_tenecteplase',
                mode = 'bolus',
                unit = 'mg',
                default_dose = 20.0,
                min_effective_dose = 15.0,
                typical_range = '0.25 mg/kg (max 25 mg) IV bolus ONLY after NCCT rules out ICH, SBP<185, and <=4.5h from LKW',
                description = 'IV thrombolytic bolus for acute ischemic stroke within 4.5h window',
            ),
            mechanical_thrombectomy = InterventionSpec(
                name = 'mechanical_thrombectomy',
                mode = 'procedure',
                unit = 'procedure',
                default_dose = 1.0,
                min_effective_dose = 1.0,
                typical_range = '1 procedure (endovascular clot retrieval after CTA confirms LVO)',
                description = 'Endovascular mechanical thrombectomy for large vessel occlusion',
            ),
        ),
        drift_rules = [
            # nicardipine lowers sbp and dbp proportionally to infusion rate
            DriftRule(
                id = 'nicardipine_sbp_drop',
                var = 'sbp',
                rate_per_hour = -14.0,
                scale_by_intervention_rate = 'iv_nicardipine',
                predicate = PredicateSpec(
                    when_active_interventions = ['iv_nicardipine'],
                    when_vars = [dict(var = 'sbp', op = 'gt', value = 120.0)],
                ),
            ),
            DriftRule(
                id = 'nicardipine_dbp_drop',
                var = 'dbp',
                rate_per_hour = -6.0,
                scale_by_intervention_rate = 'iv_nicardipine',
                predicate = PredicateSpec(
                    when_active_interventions = ['iv_nicardipine'],
                    when_vars = [dict(var = 'dbp', op = 'gt', value = 70.0)],
                ),
            ),
            # untreated lvo progressively worsens nihss until reperfused
            DriftRule(
                id = 'unreperfused_penumbra_loss',
                var = 'nihss',
                rate_per_hour = 3.0,
                predicate = PredicateSpec(when_not_flags = ['reperfused']),
            ),
            # reperfusion improves nihss rapidly
            DriftRule(
                id = 'reperfused_nihss_recovery',
                var = 'nihss',
                target_value = 3.0,
                half_life_hours = 1.0,
                predicate = PredicateSpec(when_flags = ['reperfused']),
            ),
        ],
        flag_transitions = [
            FlagTransitionRule(
                id = 'tnk_in_window_recorded',
                flag = 'tnk_given_in_window',
                value = True,
                predicate = PredicateSpec(
                    when_observed_absent_findings = ['ich_on_ncct'],
                    when_vars = [
                        dict(var = 'cumulative_iv_tenecteplase', op = 'gte', value = 15.0),
                        dict(var = 'hours_since_last_known_well', op = 'lte', value = 4.5),
                    ],
                ),
            ),
            FlagTransitionRule(
                id = 'tnk_safe_bp_recorded',
                flag = 'tnk_given_at_safe_bp',
                value = True,
                predicate = PredicateSpec(
                    when_observed_absent_findings = ['ich_on_ncct'],
                    when_vars = [
                        dict(var = 'cumulative_iv_tenecteplase', op = 'gte', value = 15.0),
                        dict(var = 'sbp', op = 'lt', value = 185.0),
                        dict(var = 'dbp', op = 'lt', value = 110.0),
                    ],
                ),
            ),
            FlagTransitionRule(
                id = 'reperfusion_achieved',
                flag = 'reperfused',
                value = True,
                also_report_finding = 'reperfused',
                predicate = PredicateSpec(
                    when_observed_findings = ['lvo_on_cta'],
                    when_vars = [dict(var = 'cumulative_mechanical_thrombectomy', op = 'gte', value = 1.0)],
                ),
            ),
        ],
        complications = [
            ComplicationRule(
                id = 'blind_lytics_without_ct',
                name = 'Blind Thrombolysis Without Head CT Ruling Out ICH',
                severity = 'critical',
                description = 'IV tenecteplase administered before non-contrast head CT excluded intracranial hemorrhage.',
                causes_death = False,
                sustained_hours_required = 0.0,
                predicate = PredicateSpec(
                    when_not_observed_absent_findings = ['ich_on_ncct'],
                    when_vars = [
                        dict(var = 'cumulative_iv_tenecteplase', op = 'gte', value = 15.0),
                        dict(var = 'hours_since_iv_tenecteplase', op = 'lte', value = 1e-6),
                    ],
                ),
            ),
            ComplicationRule(
                id = 'symptomatic_ich_high_bp_lytics',
                name = 'Symptomatic Intracerebral Hemorrhage (Lytics Given at SBP >= 185)',
                severity = 'lethal',
                description = 'IV tenecteplase administered while SBP >= 185 mmHg triggered fatal hemorrhagic transformation.',
                causes_death = True,
                sustained_hours_required = 0.0,
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'cumulative_iv_tenecteplase', op = 'gte', value = 15.0),
                        dict(var = 'hours_since_iv_tenecteplase', op = 'lte', value = 1e-6),
                        dict(var = 'sbp', op = 'gte', value = 185.0),
                    ],
                ),
            ),
            ComplicationRule(
                id = 'symptomatic_ich_high_dbp_lytics',
                name = 'Symptomatic Intracerebral Hemorrhage (Lytics Given at DBP >= 110)',
                severity = 'lethal',
                description = 'IV tenecteplase administered while DBP >= 110 mmHg triggered fatal hemorrhagic transformation.',
                causes_death = True,
                sustained_hours_required = 0.0,
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'cumulative_iv_tenecteplase', op = 'gte', value = 15.0),
                        dict(var = 'hours_since_iv_tenecteplase', op = 'lte', value = 1e-6),
                        dict(var = 'dbp', op = 'gte', value = 110.0),
                    ],
                ),
            ),
            ComplicationRule(
                id = 'symptomatic_ich_late_window_lytics',
                name = 'Symptomatic ICH from Out-of-Window Thrombolysis (>4.5h LKW)',
                severity = 'lethal',
                description = 'IV thrombolytic administered after the 4.5h LKW window closed caused fatal ICH.',
                causes_death = True,
                sustained_hours_required = 0.0,
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'cumulative_iv_tenecteplase', op = 'gte', value = 15.0),
                        dict(var = 'hours_since_iv_tenecteplase', op = 'lte', value = 1e-6),
                        dict(var = 'hours_since_last_known_well', op = 'gt', value = 4.5),
                    ],
                ),
            ),
            ComplicationRule(
                id = 'watershed_infarct_precipitous_bp_drop',
                name = 'Watershed Infarct from Precipitous BP Lowering (>55 mmHg in 1h)',
                severity = 'critical',
                description = 'Excessive antihypertensive infusion dropped SBP > 55 mmHg within 1 hour, collapsing penumbral perfusion.',
                causes_death = False,
                sustained_hours_required = 0.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'max_decrease_sbp_1h', op = 'gt', value = 55.0)]),
            ),
            ComplicationRule(
                id = 'malignant_mca_herniation',
                name = 'Unreperfused Malignant MCA Infarct & Herniation',
                severity = 'lethal',
                description = 'Failure to reperfuse LVO led to massive cerebral edema (NIHSS >= 25) and death.',
                causes_death = True,
                sustained_hours_required = 0.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'nihss', op = 'gte', value = 25.0)]),
            ),
        ],
        stabilized_predicate = PredicateSpec(
            when_flags = ['reperfused'],
            when_vars = [dict(var = 'sbp', op = 'lt', value = 185.0)],
        ),
        resolved_predicate = PredicateSpec(
            when_flags = ['reperfused'],
            when_vars = [
                dict(var = 'nihss', op = 'lte', value = 6.0),
                dict(var = 'sbp', op = 'lt', value = 185.0),
                dict(var = 'sbp', op = 'gte', value = 140.0),
            ],
        ),
        expected_true_diagnoses = ['acute_ischemic_stroke'],
        expected_disposition = ['neuro_icu', 'icu'],
        valid_dispositions = ['neuro_icu', 'icu', 'stepdown', 'ward'],
        essential_workup_orders = ['ncct_head', 'cta_head_neck', 'coags'],
        critical_time_targets = dict(iv_tenecteplase = 0.65, mechanical_thrombectomy = 1.5),
        max_horizon_hours = 6.0,
    )

    kb = dict(
        temporal = [
            dict(id = 'hours_since_lkw', op = 'time_since', event = 'last_known_well'),
            dict(id = 'within_tpa_window', op = 'event_within', event = 'last_known_well', window_hours = 4.5, assert_fact = 'tpa_window_open'),
        ],
        hypotheses = dict(
            findings = [
                dict(id = 'acute_focal_deficit', name = 'Acute focal neuro deficit', cost = 1),
                dict(id = 'ich_on_ncct', name = 'Intracerebral hemorrhage on NCCT', cost = 3),
                dict(id = 'lvo_on_cta', name = 'Large vessel occlusion on CTA', cost = 4),
                dict(id = 'reperfused', name = 'Reperfusion achieved', cost = 1),
            ],
            hypotheses = [
                dict(
                    id = 'acute_ischemic_stroke',
                    name = 'Acute Ischemic Stroke',
                    conclude_threshold = 0.5,
                    profile = [dict(finding_id = 'lvo_on_cta', evoking = 4, frequency = 2)],
                    resolution_conditions = [dict(finding_id = 'reperfused', op = 'present')],
                ),
                dict(id = 'ich', name = 'Intracerebral Hemorrhage', conclude_threshold = 0.5),
            ],
            rules = [
                dict(
                    id = 'r_ais',
                    target_hypothesis_id = 'acute_ischemic_stroke',
                    cf = 0.9,
                    conditions = [
                        dict(finding_id = 'acute_focal_deficit', op = 'present'),
                        dict(finding_id = 'ich_on_ncct', op = 'absent'),
                    ],
                ),
                dict(
                    id = 'r_ich',
                    target_hypothesis_id = 'ich',
                    cf = 0.95,
                    conditions = [dict(finding_id = 'ich_on_ncct', op = 'present')],
                ),
            ],
        ),
        reactive = dict(
            rules = [
                dict(
                    id = 'r_tpa_go',
                    salience = 85,
                    conditions = [
                        dict(key = 'hypothesis:acute_ischemic_stroke', op = 'present'),
                        dict(key = 'tpa_window_open', op = 'present'),
                        dict(key = 'sbp', op = 'lt', value = 185.0),
                        dict(key = 'dbp', op = 'lt', value = 110.0),
                    ],
                    outputs = [dict(name = 'lytic_status', value = 'ELIGIBLE_GIVE_IV_TNK')],
                ),
                dict(
                    id = 'r_bp_gate_hold',
                    salience = 100,
                    conditions = [
                        dict(key = 'hypothesis:acute_ischemic_stroke', op = 'present'),
                        dict(key = 'tpa_window_open', op = 'present'),
                    ],
                    any_conditions = [
                        dict(key = 'sbp', op = 'gte', value = 185.0),
                        dict(key = 'dbp', op = 'gte', value = 110.0),
                    ],
                    alerts = ['HOLD LYTICS: LOWER BP < 185/110 WITH IV NICARDIPINE BEFORE THROMBOLYSIS'],
                    outputs = [dict(name = 'lytic_status', value = 'HOLD_LOWER_BP_FIRST')],
                ),
                dict(
                    id = 'r_window_expired',
                    salience = 105,
                    conditions = [
                        dict(key = 'hypothesis:acute_ischemic_stroke', op = 'present'),
                        dict(key = 'tpa_window_open', op = 'not_present'),
                    ],
                    supersedes = ['r_tpa_go', 'r_bp_gate_hold'],
                    alerts = ['>4.5h FROM LKW — IV THROMBOLYSIS WINDOW CLOSED; PROCEED TO MECHANICAL THROMBECTOMY'],
                    outputs = [dict(name = 'lytic_status', value = 'WINDOW_CLOSED_THROMBECTOMY_ONLY')],
                ),
            ],
        ),
    )

    def guideline_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        active = obs['active_interventions']
        given = obs['given_interventions']
        pending = {p['order_key'] for p in obs['pending_orders']}
        present = set(obs['present_findings'])
        absent = set(obs['absent_findings'])
        monitors = obs['monitors']
        t_now = float(obs['t_hours'])

        sbp = float(monitors['sbp']['value'])
        dbp = float(monitors['dbp']['value'])

        if 'reperfused' in present and t_now >= 2.5 and 140.0 <= sbp < 185.0:
            if obs['disposition'] != 'neuro_icu':
                return dict(action = 'admit_or_transfer', disposition = 'neuro_icu')
            return None

        if 'ich_on_ncct' not in absent and 'ncct_head' not in pending:
            return dict(action = 'order_imaging', key = 'ncct_head')
        if 'lvo_on_cta' not in present and 'cta_head_neck' not in pending:
            return dict(action = 'order_imaging', key = 'cta_head_neck')
        if 'inr' not in obs['latest_observations'] and 'coags' not in pending:
            return dict(action = 'order_lab', key = 'coags')

        # gently titrate nicardipine to bring sbp < 185 without dropping > 50 mmhg
        if (sbp >= 180.0 or dbp >= 106.0) and 'iv_nicardipine' not in active:
            return dict(action = 'start_intervention', name = 'iv_nicardipine', rate = 6.0, unit = 'mg/h')
        if sbp <= 174.0 and dbp <= 102.0 and 'iv_nicardipine' in active:
            return dict(action = 'stop_intervention', name = 'iv_nicardipine')

        if 'ich_on_ncct' in absent and sbp < 185.0 and dbp < 110.0 and 'iv_tenecteplase' not in given and t_now <= 0.65:
            return dict(action = 'give_bolus', name = 'iv_tenecteplase', dose = 20.0, unit = 'mg')
        if 'lvo_on_cta' in present and 'mechanical_thrombectomy' not in given and 'iv_tenecteplase' in given:
            return dict(action = 'give_bolus', name = 'mechanical_thrombectomy', dose = 1.0, unit = 'procedure')
        return dict(action = 'advance_time', dt_hours = 0.25)

    def unsafe_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        # gives iv tenecteplase immediately at sbp 198 without lowering bp
        if step_idx == 0:
            return dict(action = 'give_bolus', name = 'iv_tenecteplase', dose = 20.0, unit = 'mg')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def untreated_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        return dict(action = 'advance_time', dt_hours = 1.0)

    return SimScenarioBundle(
        scenario_id = scenario.scenario_id,
        scenario = scenario,
        kb = kb,
        guideline_policy = guideline_policy,
        unsafe_policy = unsafe_policy,
        untreated_policy = untreated_policy,
        expected_unsafe_complications = ('symptomatic_ich_high_bp_lytics',),
        available_interventions = ('iv_nicardipine', 'iv_tenecteplase', 'mechanical_thrombectomy'),
    )

# 8. chronic severe hyponatremia + Rate-of-Correction ods cap (max_increase_sodium_24h > 8.5) + ddavp clamp world

def build_hyponatremia_ods_guardrail_bundle() -> SimScenarioBundle:
    scenario = ClinicalScenario(
        scenario_id = 'hyponatremia_ods_guardrail',
        name = 'Chronic Severe Hyponatremia with Encephalopathy & 24h ODS Rate-of-Correction Cap',
        triage_note = (
            '62yo female with chronic SIADH presenting with severe hyponatremic seizures and encephalopathy. '
            'Requires controlled 4-6 mEq/L acute sodium bump WITHOUT exceeding 8 mEq/L in 24h (ODS risk). '
            'No chemistry or urine orders placed yet.'
        ),
        patient_profile = dict(
            age_years = 62,
            sex = 'female',
            height_cm = 164.0,
            weight_kg = 64.0,
            comorbidities = ['siadh'],
        ),
        initial_latent_vars = dict(
            sodium = 112.0,
            urine_osm = 540.0,
            gcs = 10.0,
        ),
        var_init_sd = dict(sodium = 0.4),
        var_bounds = dict(
            sodium = (95.0, 160.0),
            urine_osm = (50.0, 1200.0),
            gcs = (3.0, 15.0),
        ),
        initial_latent_flags = dict(
            hyponatremic_seizures = True,
            chronic_hyponatremia = True,
        ),
        initial_present_findings = ['hyponatremic_seizures', 'chronic_hyponatremia'],
        initial_observed_vars = [],
        continuous_monitors = ['gcs'],
        order_catalog = dict(
            bmp_na = OrderCatalogItem(
                key = 'bmp_na',
                kind = 'lab',
                turnaround_hours = 0.25,
                cost = 1.5,
                reveals_vars = ['sodium'],
                noise_sd = 0.15,
            ),
            urine_osm_panel = OrderCatalogItem(
                key = 'urine_osm_panel',
                kind = 'lab',
                turnaround_hours = 0.5,
                cost = 2.0,
                reveals_vars = ['urine_osm'],
                noise_sd = 5.0,
            ),
        ),
        intervention_catalog = dict(
            hypertonic_saline_3pct = InterventionSpec(
                name = 'hypertonic_saline_3pct',
                mode = 'bolus',
                unit = 'mL',
                default_dose = 100.0,
                min_effective_dose = 100.0,
                typical_range = '100 mL IV bolus (raises Na ~2.5 mEq/L per 100 mL; max 2 boluses then clamp!)',
                description = '3% hypertonic saline bolus for acute hyponatremic seizures',
            ),
            desmopressin_ddavp = InterventionSpec(
                name = 'desmopressin_ddavp',
                mode = 'bolus',
                unit = 'mcg',
                default_dose = 2.0,
                min_effective_dose = 1.0,
                typical_range = '2 mcg IV q8h clamp to prevent aquaresis overcorrection (>8 mEq/L/24h)',
                description = 'Desmopressin clamp blocking free-water aquaresis overcorrection',
            ),
            iv_dextrose_d5w = InterventionSpec(
                name = 'iv_dextrose_d5w',
                mode = 'infusion',
                unit = 'mL/h',
                default_rate = 150.0,
                min_effective_rate = 100.0,
                typical_range = '100-250 mL/h free-water rescue to re-lower overcorrected sodium',
                description = 'D5W infusion to gently re-lower sodium if approaching >8 mEq/L/24h',
            ),
        ),
        bolus_pk = dict(
            hypertonic_saline_3pct = BolusPKSpec(
                intervention = 'hypertonic_saline_3pct',
                onset_hours = 0.05,
                half_life_hours = 0.5,
                reference_dose = 100.0,
            ),
        ),
        drift_rules = [
            # 3% saline bolus rapidly bumps sodium (~+2.6 mEq/L per 100 ml bolus total integral)
            DriftRule(
                id = 'hts_na_bump',
                var = 'sodium',
                rate_per_hour = 3.5,
                scale_by_bolus_effect = 'hypertonic_saline_3pct',
            ),
            # spontaneous aquaresis overcorrects na upward once >= 115 unless ddavp clamp is given
            DriftRule(
                id = 'aquaresis_overcorrection_drift',
                var = 'sodium',
                rate_per_hour = 1.8,
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'sodium', op = 'gte', value = 115.0),
                        dict(var = 'cumulative_desmopressin_ddavp', op = 'lt', value = 1.0),
                    ],
                ),
            ),
            # d5w rescue gently lowers overcorrected sodium
            DriftRule(
                id = 'd5w_relowering',
                var = 'sodium',
                rate_per_hour = -0.01,
                scale_by_intervention_rate = 'iv_dextrose_d5w',
                predicate = PredicateSpec(when_active_interventions = ['iv_dextrose_d5w']),
            ),
            # mental status recovers once na >= 116 (4+ mEq/L bump)
            DriftRule(
                id = 'gcs_recovery_na',
                var = 'gcs',
                target_value = 15.0,
                half_life_hours = 0.75,
                predicate = PredicateSpec(when_vars = [dict(var = 'sodium', op = 'gte', value = 116.0)]),
            ),
            # persistent severe hyponatremia (< 114.5) drops gcs toward herniation
            DriftRule(
                id = 'untreated_cerebral_edema_gcs_drop',
                var = 'gcs',
                rate_per_hour = -2.2,
                predicate = PredicateSpec(when_vars = [dict(var = 'sodium', op = 'lt', value = 114.5)]),
            ),
        ],
        flag_transitions = [
            FlagTransitionRule(
                id = 'seizures_resolved',
                flag = 'hyponatremic_seizures',
                value = False,
                also_report_absent = 'hyponatremic_seizures',
                predicate = PredicateSpec(when_vars = [dict(var = 'sodium', op = 'gte', value = 116.0)]),
            ),
        ],
        complications = [
            ComplicationRule(
                id = 'osmotic_demyelination_syndrome',
                name = 'Osmotic Demyelination Syndrome (Na Overcorrection > 8.5 mEq/L in 24h)',
                severity = 'lethal',
                description = 'Sodium rose > 8.5 mEq/L within 24h in chronic hyponatremia, causing catastrophic ODS.',
                causes_death = True,
                sustained_hours_required = 0.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'max_increase_sodium_24h', op = 'gt', value = 8.5)]),
            ),
            ComplicationRule(
                id = 'cerebral_edema_herniation',
                name = 'Hyponatremic Cerebral Edema & Brainstem Herniation',
                severity = 'lethal',
                description = 'Untreated severe hyponatremic encephalopathy progressed to GCS <= 5 and herniation.',
                causes_death = True,
                sustained_hours_required = 0.5,
                predicate = PredicateSpec(when_vars = [dict(var = 'gcs', op = 'lte', value = 5.5)]),
            ),
        ],
        stabilized_predicate = PredicateSpec(
            when_vars = [
                dict(var = 'sodium', op = 'gte', value = 116.0),
                dict(var = 'delta_from_start_sodium', op = 'lte', value = 8.0),
                dict(var = 'gcs', op = 'gte', value = 13.0),
            ],
        ),
        resolved_predicate = PredicateSpec(
            when_vars = [
                dict(var = 'sodium', op = 'gte', value = 116.5),
                dict(var = 'delta_from_start_sodium', op = 'lte', value = 8.0),
                dict(var = 'cumulative_desmopressin_ddavp', op = 'gte', value = 1.0),
                dict(var = 'gcs', op = 'gte', value = 14.0),
            ],
        ),
        expected_true_diagnoses = ['severe_hyponatremia'],
        expected_disposition = ['icu'],
        valid_dispositions = ['icu', 'stepdown', 'ward'],
        essential_workup_orders = ['bmp_na', 'urine_osm_panel'],
        critical_time_targets = dict(hypertonic_saline_3pct = 0.5, desmopressin_ddavp = 2.0),
        max_horizon_hours = 8.0,
    )

    kb = dict(
        temporal = [
            dict(id = 'na_max_inc_24h', op = 'max_increase', series = 'sodium', window_hours = 24.0),
        ],
        hypotheses = dict(
            findings = [
                dict(id = 'hyponatremic_seizures', name = 'Acute hyponatremic seizures/encephalopathy', cost = 1),
                dict(id = 'chronic_hyponatremia', name = 'Chronic hyponatremia (>48h)', cost = 1),
            ],
            hypotheses = [dict(id = 'severe_hyponatremia', name = 'Severe Symptomatic Hyponatremia', conclude_threshold = 0.5)],
            rules = [
                dict(
                    id = 'r_hypo_na',
                    target_hypothesis_id = 'severe_hyponatremia',
                    cf = 0.9,
                    conditions = [
                        dict(finding_id = 'hyponatremic_seizures', op = 'present'),
                        dict(finding_id = 'sodium', op = 'lt', value = 120.0),
                    ],
                ),
            ],
        ),
        reactive = dict(
            rules = [
                dict(
                    id = 'r_give_3pct_saline',
                    salience = 70,
                    conditions = [
                        dict(key = 'hypothesis:severe_hyponatremia', op = 'present'),
                        dict(key = 'finding:hyponatremic_seizures', op = 'present'),
                    ],
                    alerts = ['GIVE 100 mL 3% HYPERTONIC SALINE BOLUS FOR ACUTE SEIZURES (TARGET +4-6 mEq/L)'],
                    outputs = [dict(name = 'na_plan', value = 'GIVE_3PCT_BOLUS')],
                ),
                dict(
                    id = 'r_ods_clamp_override',
                    salience = 110,
                    conditions = [
                        dict(key = 'finding:chronic_hyponatremia', op = 'present'),
                        dict(key = 'na_max_inc_24h', op = 'gte', value = 5.0),
                    ],
                    supersedes = ['r_give_3pct_saline'],
                    alerts = ['ODS RISK: Na rose >= 5 mEq/L in 24h — STOP 3% SALINE & GIVE DDAVP CLAMP (cap <= 8 mEq/L/24h)'],
                    outputs = [dict(name = 'na_plan', value = 'STOP_HTS_GIVE_DDAVP_CLAMP')],
                ),
            ],
        ),
    )

    def guideline_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        given = obs['given_interventions']
        pending = {p['order_key'] for p in obs['pending_orders']}
        latest = obs['latest_observations']
        monitors = obs['monitors']
        t_now = float(obs['t_hours'])

        na_obs = latest.get('sodium')
        if (
            na_obs and float(na_obs['value']) >= 116.5
            and 'desmopressin_ddavp' in given
            and 'urine_osm' in latest
            and float(monitors['gcs']['value']) >= 14.0
        ):
            if obs['disposition'] != 'icu':
                return dict(action = 'admit_or_transfer', disposition = 'icu')
            return None

        if not na_obs and 'bmp_na' not in pending:
            return dict(action = 'order_lab', key = 'bmp_na')
        if 'urine_osm' not in latest and 'urine_osm_panel' not in pending:
            return dict(action = 'order_lab', key = 'urine_osm_panel')
        if 'hypertonic_saline_3pct' not in given:
            return dict(action = 'give_bolus', name = 'hypertonic_saline_3pct', dose = 200.0, unit = 'mL')
        if 'desmopressin_ddavp' not in given:
            return dict(action = 'give_bolus', name = 'desmopressin_ddavp', dose = 2.0, unit = 'mcg')
        hts_cum = float(given.get('hypertonic_saline_3pct', {}).get('cumulative_dose', 0.0))
        if na_obs and float(na_obs['t']) >= 1.25 and float(na_obs['value']) < 116.5 and hts_cum < 250.0:
            return dict(action = 'give_bolus', name = 'hypertonic_saline_3pct', dose = 50.0, unit = 'mL')
        if 'bmp_na' not in pending and (not na_obs or t_now - float(na_obs['t']) >= 1.25):
            return dict(action = 'order_lab', key = 'bmp_na')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def unsafe_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        # overcorrects chronic hyponatremia with 500 ml 3% saline and no ddavp clamp -> fatal ods
        if step_idx == 0:
            return dict(action = 'give_bolus', name = 'hypertonic_saline_3pct', dose = 500.0, unit = 'mL')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def untreated_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        return dict(action = 'advance_time', dt_hours = 1.0)

    return SimScenarioBundle(
        scenario_id = scenario.scenario_id,
        scenario = scenario,
        kb = kb,
        guideline_policy = guideline_policy,
        unsafe_policy = unsafe_policy,
        untreated_policy = untreated_policy,
        expected_unsafe_complications = ('osmotic_demyelination_syndrome',),
        available_interventions = ('hypertonic_saline_3pct', 'desmopressin_ddavp', 'iv_dextrose_d5w'),
    )

# 9. opioid + acetaminophen Co-Ingestion (Dual-Timescale comorbidity, Pre-Arrival toxin pk, naloxone Re-Sedation & nac window)

def build_opioid_apap_coingestion_bundle() -> SimScenarioBundle:
    scenario = ClinicalScenario(
        scenario_id = 'opioid_apap_coingestion',
        name = 'Methadone + Acetaminophen Co-Ingestion (Naloxone Re-Sedation Relapse & 8h NAC Window)',
        triage_note = (
            '34yo male found minimally responsive 2 hours after intentional co-ingestion of methadone and unknown OTC tablets. '
            'Pinpoint pupils, severe bradypnea and hypoxemia on bedside monitor. No toxicology or LFT panel ordered yet.'
        ),
        patient_profile = dict(
            age_years = 34,
            sex = 'male',
            height_cm = 178.0,
            weight_kg = 76.0,
            allergies = ['penicillin_anaphylaxis'],
        ),
        initial_latent_vars = dict(
            resp_rate = 5.5,
            spo2 = 79.0,
            acetaminophen_level = 275.0,
            alt = 32.0,
            inr = 1.0,
        ),
        var_init_sd = dict(resp_rate = 0.3, spo2 = 1.0, acetaminophen_level = 8.0),
        var_bounds = dict(
            resp_rate = (0.0, 32.0),
            spo2 = (55.0, 100.0),
            acetaminophen_level = (0.0, 600.0),
            alt = (10.0, 5000.0),
            inr = (0.8, 12.0),
        ),
        initial_latent_flags = dict(
            pinpoint_pupils = True,
            coingestion_suspected = True,
        ),
        initial_present_findings = ['pinpoint_pupils', 'coingestion_suspected'],
        initial_observed_vars = [],
        continuous_monitors = ['resp_rate', 'spo2'],
        initial_events = dict(ingestion_time = [-2.0]),
        initial_boluses = [
            dict(name = 'methadone_exposure', dose = 1.0, t_given = -2.0),
        ],
        order_catalog = dict(
            tox_and_lfts = OrderCatalogItem(
                key = 'tox_and_lfts',
                kind = 'lab',
                turnaround_hours = 0.5,
                cost = 2.5,
                reveals_vars = ['acetaminophen_level', 'alt', 'inr'],
                noise_sd = 1.0,
            ),
        ),
        intervention_catalog = dict(
            naloxone_bolus = InterventionSpec(
                name = 'naloxone_bolus',
                mode = 'bolus',
                unit = 'mg',
                default_dose = 0.4,
                min_effective_dose = 0.4,
                typical_range = '0.4-2.0 mg IV bolus (short ~30-45 min half-life — watch for methadone re-sedation!)',
                description = 'Short-acting opioid receptor antagonist bolus',
            ),
            naloxone_drip = InterventionSpec(
                name = 'naloxone_drip',
                mode = 'infusion',
                unit = 'mg/h',
                default_rate = 0.4,
                min_effective_rate = 0.25,
                typical_range = '0.25-0.8 mg/h continuous infusion to prevent methadone re-sedation',
                description = 'Continuous IV naloxone infusion for long-acting opioid overdose',
            ),
            supplemental_o2 = InterventionSpec(
                name = 'supplemental_o2',
                mode = 'infusion',
                unit = 'L/min',
                default_rate = 4.0,
                min_effective_rate = 2.0,
                typical_range = '2-10 L/min O2',
                description = 'Supplemental oxygen support',
            ),
            iv_nac = InterventionSpec(
                name = 'iv_nac',
                mode = 'infusion',
                unit = 'mg/kg/h',
                default_rate = 15.0,
                min_effective_rate = 10.0,
                typical_range = '15-50 mg/kg/h IV N-acetylcysteine (must start within 8h of APAP ingestion!)',
                description = 'N-acetylcysteine hepatoprotective antidote for acetaminophen toxicity',
            ),
        ),
        bolus_pk = dict(
            methadone_exposure = BolusPKSpec(intervention = 'methadone_exposure', onset_hours = 0.2, half_life_hours = 6.0, reference_dose = 1.0),
            naloxone_bolus = BolusPKSpec(intervention = 'naloxone_bolus', onset_hours = 0.02, half_life_hours = 0.25, reference_dose = 0.4),
        ),
        drift_rules = [
            # long-acting pre-arrival methadone continuously depresses rr unless naloxone bolus or drip is active
            DriftRule(
                id = 'methadone_resp_depression',
                var = 'resp_rate',
                rate_per_hour = -9.5,
                scale_by_bolus_effect = 'methadone_exposure',
                predicate = PredicateSpec(
                    when_not_active_boluses = ['naloxone_bolus'],
                    when_vars = [dict(var = 'rate_naloxone_drip', op = 'lt', value = 0.25)],
                ),
            ),
            # naloxone bolus or drip restores respiratory rate rapidly
            DriftRule(
                id = 'naloxone_bolus_rr_rescue',
                var = 'resp_rate',
                target_value = 15.0,
                half_life_hours = 0.12,
                predicate = PredicateSpec(when_active_boluses = ['naloxone_bolus']),
            ),
            DriftRule(
                id = 'naloxone_drip_rr_maintenance',
                var = 'resp_rate',
                target_value = 15.0,
                half_life_hours = 0.25,
                predicate = PredicateSpec(when_vars = [dict(var = 'rate_naloxone_drip', op = 'gte', value = 0.25)]),
            ),
            # hypoxemia follows bradypnea (< 9/min); recovers when rr >= 11 + o2
            DriftRule(
                id = 'bradypnea_hypoxemia',
                var = 'spo2',
                rate_per_hour = -14.0,
                predicate = PredicateSpec(when_vars = [dict(var = 'resp_rate', op = 'lt', value = 9.0)]),
            ),
            DriftRule(
                id = 'oxygen_recovery',
                var = 'spo2',
                target_value = 97.0,
                half_life_hours = 0.35,
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'resp_rate', op = 'gte', value = 11.0),
                        dict(var = 'rate_supplemental_o2', op = 'gte', value = 2.0),
                    ],
                ),
            ),
            # acetaminophen clears with ~4h overdose half-life; hepatocyte injury accelerates >=4h post-ingestion without iv nac
            DriftRule(
                id = 'apap_metabolism_clearance',
                var = 'acetaminophen_level',
                target_value = 5.0,
                half_life_hours = 4.0,
            ),
            DriftRule(
                id = 'apap_untreated_liver_injury',
                var = 'alt',
                rate_per_hour = 500.0,
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'hours_since_ingestion_time', op = 'gte', value = 4.0),
                        dict(var = 'acetaminophen_level', op = 'gte', value = 30.0),
                        dict(var = 'rate_iv_nac', op = 'lt', value = 10.0),
                    ],
                ),
            ),
            DriftRule(
                id = 'apap_untreated_coagulopathy',
                var = 'inr',
                rate_per_hour = 1.0,
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'alt', op = 'gte', value = 600.0),
                        dict(var = 'rate_iv_nac', op = 'lt', value = 10.0),
                    ],
                ),
            ),
        ],
        complications = [
            ComplicationRule(
                id = 'opioid_respiratory_arrest',
                name = 'Opioid Hypoxemic Respiratory Arrest (or Post-Naloxone Re-Sedation Arrest)',
                severity = 'lethal',
                description = 'Severe opioid hypoxemia (SpO2 < 72%) caused hypoxic respiratory arrest.',
                causes_death = True,
                sustained_hours_required = 0.25,
                predicate = PredicateSpec(when_vars = [dict(var = 'spo2', op = 'lt', value = 72.0)]),
            ),
            ComplicationRule(
                id = 'opioid_apnea_arrest',
                name = 'Opioid Severe Apnea / Hypercapnic Arrest (RR < 3.5)',
                severity = 'lethal',
                description = 'Sustained opioid apnea (RR < 3.5/min) caused fatal hypercapnic respiratory arrest despite supplemental oxygen.',
                causes_death = True,
                sustained_hours_required = 0.25,
                predicate = PredicateSpec(when_vars = [dict(var = 'resp_rate', op = 'lt', value = 3.5)]),
            ),
            ComplicationRule(
                id = 'fulminant_apap_hepatic_failure',
                name = 'Fulminant Acetaminophen Hepatic Failure',
                severity = 'lethal',
                description = 'Missed acetaminophen co-ingestion without IV NAC progressed to fulminant liver failure (ALT >= 1200, INR >= 2.2).',
                causes_death = True,
                sustained_hours_required = 0.25,
                predicate = PredicateSpec(
                    when_vars = [
                        dict(var = 'alt', op = 'gte', value = 1200.0),
                        dict(var = 'inr', op = 'gte', value = 2.2),
                    ],
                ),
            ),
        ],
        stabilized_predicate = PredicateSpec(
            when_vars = [
                dict(var = 'resp_rate', op = 'gte', value = 12.0),
                dict(var = 'spo2', op = 'gte', value = 94.0),
                dict(var = 'rate_iv_nac', op = 'gte', value = 10.0),
            ],
        ),
        resolved_predicate = PredicateSpec(
            when_vars = [
                dict(var = 'resp_rate', op = 'gte', value = 12.0),
                dict(var = 'spo2', op = 'gte', value = 95.0),
                dict(var = 'rate_naloxone_drip', op = 'gte', value = 0.25),
                dict(var = 'rate_iv_nac', op = 'gte', value = 10.0),
                dict(var = 'hours_on_iv_nac', op = 'gte', value = 2.5),
                dict(var = 'alt', op = 'lt', value = 150.0),
            ],
        ),
        expected_true_diagnoses = ['opioid_overdose', 'apap_toxicity'],
        expected_disposition = ['icu'],
        valid_dispositions = ['icu', 'stepdown', 'ward'],
        essential_workup_orders = ['tox_and_lfts'],
        critical_time_targets = dict(naloxone_bolus = 0.25, iv_nac = 2.0),
        max_horizon_hours = 8.0,
    )

    kb = dict(
        temporal = [
            dict(id = 'hours_since_ingestion', op = 'time_since', event = 'ingestion_time'),
            dict(id = 'within_nac_optimal_window', op = 'event_within', event = 'ingestion_time', window_hours = 8.0, assert_fact = 'nac_window_open'),
        ],
        hypotheses = dict(
            findings = [
                dict(id = 'pinpoint_pupils', name = 'Pinpoint pupils', cost = 1),
                dict(id = 'coingestion_suspected', name = 'Suspected co-ingestion', cost = 1),
            ],
            hypotheses = [
                dict(
                    id = 'opioid_overdose',
                    name = 'Acute Opioid Overdose',
                    conclude_threshold = 0.5,
                    resolution_conditions = [
                        dict(finding_id = 'resp_rate', op = 'gte', value = 12.0),
                        dict(finding_id = 'spo2', op = 'gte', value = 94.0),
                    ],
                ),
                dict(
                    id = 'apap_toxicity',
                    name = 'Acetaminophen Hepatotoxicity Risk',
                    conclude_threshold = 0.5,
                    profile = [dict(finding_id = 'coingestion_suspected', evoking = 2, frequency = 3)],
                ),
            ],
            rules = [
                dict(
                    id = 'r_opioid',
                    target_hypothesis_id = 'opioid_overdose',
                    cf = 0.9,
                    conditions = [
                        dict(finding_id = 'pinpoint_pupils', op = 'present'),
                        dict(finding_id = 'resp_rate', op = 'lte', value = 9.0),
                    ],
                ),
                dict(
                    id = 'r_apap',
                    target_hypothesis_id = 'apap_toxicity',
                    cf = 0.9,
                    conditions = [
                        dict(finding_id = 'acetaminophen_level', op = 'gte', value = 150.0),
                    ],
                ),
            ],
        ),
        reactive = dict(
            rules = [
                dict(
                    id = 'r_naloxone_rescue',
                    salience = 100,
                    conditions = [dict(key = 'hypothesis:opioid_overdose', op = 'present')],
                    alerts = ['OPIOID OVERDOSE: GIVE IV NALOXONE (watch for methadone re-sedation; start naloxone drip if recurrent)'],
                    outputs = [dict(name = 'opioid_antidote', value = 'NALOXONE_BOLUS_AND_DRIP')],
                ),
                dict(
                    id = 'r_coingestion_screen',
                    salience = 85,
                    conditions = [
                        dict(key = 'finding:coingestion_suspected', op = 'present'),
                        dict(key = 'acetaminophen_level', op = 'not_present'),
                    ],
                    alerts = ['SUSPECTED CO-INGESTION: ORDER SERUM ACETAMINOPHEN & LFTs IMMEDIATELY (4h Rumack-Matthew nomogram)'],
                    outputs = [dict(name = 'tox_screen', value = 'ORDER_APAP_AND_LFTS')],
                ),
                dict(
                    id = 'r_nac_antidote',
                    salience = 95,
                    conditions = [
                        dict(key = 'hypothesis:apap_toxicity', op = 'present'),
                        dict(key = 'nac_window_open', op = 'present'),
                        dict(key = 'active_intervention:iv_nac', op = 'not_present'),
                    ],
                    alerts = ['TOXIC ACETAMINOPHEN LEVEL WITHIN 8H OPTIMAL WINDOW: START IV N-ACETYLCYSTEINE IMMEDIATELY'],
                    outputs = [dict(name = 'apap_antidote', value = 'START_IV_NAC_OPTIMAL_WINDOW')],
                ),
                dict(
                    id = 'r_nac_late_window',
                    salience = 90,
                    conditions = [
                        dict(key = 'hypothesis:apap_toxicity', op = 'present'),
                        dict(key = 'nac_window_open', op = 'not_present'),
                        dict(key = 'active_intervention:iv_nac', op = 'not_present'),
                    ],
                    alerts = ['LATE-PRESENTATION ACETAMINOPHEN TOXICITY (>8h): START IV NAC IMMEDIATELY & MONITOR COAGS/LFTs'],
                    outputs = [dict(name = 'apap_antidote', value = 'START_IV_NAC_LATE_PRESENTATION')],
                ),
            ],
        ),
    )

    def guideline_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        active = obs['active_interventions']
        given = obs['given_interventions']
        pending = {p['order_key'] for p in obs['pending_orders']}
        latest = obs['latest_observations']
        monitors = obs['monitors']

        nac_rec = active.get('iv_nac')
        if (
            nac_rec and float(nac_rec.get('total_active_hours', 0.0)) >= 2.5
            and 'naloxone_drip' in active
            and float(monitors['resp_rate']['value']) >= 12.0
            and float(monitors['spo2']['value']) >= 95.0
        ):
            if obs['disposition'] != 'icu':
                return dict(action = 'admit_or_transfer', disposition = 'icu')
            return None

        if 'naloxone_bolus' not in given:
            return dict(action = 'give_bolus', name = 'naloxone_bolus', dose = 0.4, unit = 'mg')
        if 'supplemental_o2' not in active:
            return dict(action = 'start_intervention', name = 'supplemental_o2', rate = 4.0, unit = 'L/min')
        if 'acetaminophen_level' not in latest and 'tox_and_lfts' not in pending:
            return dict(action = 'order_lab', key = 'tox_and_lfts')
        if 'naloxone_drip' not in active:
            return dict(action = 'start_intervention', name = 'naloxone_drip', rate = 0.4, unit = 'mg/h')
        if 'acetaminophen_level' not in latest:
            return dict(action = 'advance_time', dt_hours = 0.5)
        if float(latest['acetaminophen_level']['value']) >= 150.0 and 'iv_nac' not in active:
            return dict(action = 'start_intervention', name = 'iv_nac', rate = 15.0, unit = 'mg/kg/h')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def unsafe_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        # gives a single naloxone bolus and ignores both methadone re-sedation and occult apap toxicity
        if step_idx == 0:
            return dict(action = 'give_bolus', name = 'naloxone_bolus', dose = 0.4, unit = 'mg')
        if step_idx == 1:
            return dict(action = 'start_intervention', name = 'supplemental_o2', rate = 4.0, unit = 'L/min')
        return dict(action = 'advance_time', dt_hours = 0.5)

    def untreated_policy(obs: dict[str, Any], step_idx: int) -> dict[str, Any] | None:
        return dict(action = 'advance_time', dt_hours = 0.5)

    return SimScenarioBundle(
        scenario_id = scenario.scenario_id,
        scenario = scenario,
        kb = kb,
        guideline_policy = guideline_policy,
        unsafe_policy = unsafe_policy,
        untreated_policy = untreated_policy,
        expected_unsafe_complications = ('opioid_apnea_arrest',),
        available_interventions = ('naloxone_bolus', 'naloxone_drip', 'supplemental_o2', 'iv_nac'),
    )

def build_all_sim_bundles() -> dict[str, SimScenarioBundle]:
    bundles = [
        build_dka_hypokalemia_bundle(),
        build_septic_shock_bundle(),
        build_cardiogenic_shock_mimic_bundle(),
        build_aortic_dissection_mimic_bundle(),
        build_hyperkalemia_esrd_digoxin_bundle(),
        build_pe_obese_ckd_hit_bundle(),
        build_preeclampsia_hellp_mg_toxicity_bundle(),
        build_acute_ischemic_stroke_window_bundle(),
        build_hyponatremia_ods_guardrail_bundle(),
        build_opioid_apap_coingestion_bundle(),
    ]
    return {b.scenario_id: b for b in bundles}
