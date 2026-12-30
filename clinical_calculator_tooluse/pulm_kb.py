import copy
import csv
from dataclasses import dataclass, field
import io
import math
from pathlib import Path
from typing import Any, Iterable

from clinical_calculator_tooluse.expert_engine import (
    ExpertEngine, compose_expert_kbs, default, engine_backend_cache_key, exists,
    load_kb, save_kb, slugify_label,
)
from clinical_calculator_tooluse.nephro_kb import (
    UniToxRecord,
    _cmp,
    _not_present,
    _present,
    _rule,
    download_unitox_csv,
    parse_unitox_csv,
)
from clinical_calculator_tooluse.public_kbs import (
    KB_DIR,
    OpenFDANDCData,
    _download_file,
    parse_openfda_ndc_json,
)

# constants

DEFAULT_PULM_KB_PATH = KB_DIR / 'pulm_clinical.json.gz'
PULM_SPECS_PATH = KB_DIR / 'pulm_specs.yml'

PYSPIRO_DATA_BASE = 'https://raw.githubusercontent.com/OnlineArts/PySpiro/main/pyspiro/data'
GLI_2022_COEF_URL = f'{PYSPIRO_DATA_BASE}/bowerman_2022_coefficients.csv'
GLI_2022_SPLINE_URL = f'{PYSPIRO_DATA_BASE}/bowerman_2022_splines.csv'
GLI_2017_COEF_URL = f'{PYSPIRO_DATA_BASE}/gli_2017_coefficients.csv'
GLI_2017_SPLINE_URL = f'{PYSPIRO_DATA_BASE}/gli_2017_splines.csv'
GLI_2021_COEF_URL = f'{PYSPIRO_DATA_BASE}/gli_2021_coefficients.csv'
GLI_2021_SPLINE_URL = f'{PYSPIRO_DATA_BASE}/gli_2021_splines.csv'
UNITOX_PULM_CSV_URL = (
    'https://raw.githubusercontent.com/jsilbergDS/UniTox/main/Data/IndividualToxDatasets/PulmonaryToxicity_Upload.csv'
)

GLI_2022_CITATION = 'Bowerman C et al., AJRCCM 2023;207(6):768-774 (GLI-Global 2022 Race-Neutral Spirometry Equations)'
GLI_2017_CITATION = 'Stanojevic S et al., ERJ 2017;50(3):1700010 (GLI-2017 Carbon Monoxide Transfer / DLCO Equations)'
GLI_2021_CITATION = 'Hall GL et al., ERJ 2021;57(2):2000289 (GLI-2021 Static Lung Volumes Equations)'
ERS_ATS_2022_CITATION = 'Stanojevic S et al., ERJ 2022;60(1):2101499 (ERS/ATS 2022 Technical Standard on PFT Interpretation)'
GOLD_CITATION = 'GOLD 2024/2025 Global Strategy for the Diagnosis, Management, and Prevention of COPD'
GINA_CITATION = 'GINA 2024 Global Strategy for Asthma Management and Prevention'
CURB65_CITATION = 'Lim WS et al., Thorax 2003;58(5):377-382 (CURB-65 Community-Acquired Pneumonia Severity)'
BODE_CITATION = 'Celli BR et al., NEJM 2004;350(10):1005-1012 (BODE Index for COPD)'
BERLIN_ARDS_CITATION = 'ARDS Definition Task Force, JAMA 2012;307(23):2526-2533 & ARDSNet NEJM 2000'
UNITOX_PULM_CITATION = 'Silberg J et al., Stanford UniTox Pulmonary Toxicity Dataset (FDA DailyMed SPL-derived)'

Z_LLN_5PCT = -1.6448536269514722
Z_ULN_95PCT = 1.6448536269514722
DEFAULT_HTTP_TIMEOUT = 45.

PULM_REGIMEN_COMPONENTS: dict[str, tuple[str, ...]] = {
    'albuterol_monotherapy': ('albuterol',),
    'salmeterol_monotherapy': ('salmeterol',),
    'budesonide_formoterol': ('budesonide_formoterol', 'budesonide', 'formoterol'),
    'fluticasone_salmeterol': ('fluticasone_salmeterol', 'fluticasone', 'salmeterol'),
    'tiotropium_olodaterol': ('tiotropium', 'olodaterol'),
    'ceftriaxone_plus_azithromycin': ('ceftriaxone', 'azithromycin'),
    'amoxicillin_plus_doxycycline': ('amoxicillin', 'doxycycline'),
}

# data containers

@dataclass
class GLITableSet:
    # coefs[metric][sex_key] = {a0, a1, a2, p0, p1, q0, q1}
    coefs: dict[str, dict[str, dict[str, float]]] = field(default_factory = dict)
    # splines[metric][sex_key] = {'ages': [...], 'ms': [...], 'ss': [...]}
    splines: dict[str, dict[str, dict[str, list[float]]]] = field(default_factory = dict)
    min_age: float = 3.0
    max_age: float = 95.0

    def to_dict(self) -> dict[str, Any]:
        return dict(coefs = self.coefs, splines = self.splines, min_age = self.min_age, max_age = self.max_age)

@dataclass
class PulmReferenceData:
    version: str = 'pulm-gli-2022-gold-gina-unitox'
    gli_2022: GLITableSet = field(default_factory = GLITableSet)
    gli_2017: GLITableSet = field(default_factory = GLITableSet)
    gli_2021: GLITableSet = field(default_factory = GLITableSet)
    unitox_pulm: dict[str, UniToxRecord] = field(default_factory = dict)
    ndc_brand_to_generics: dict[str, list[str]] = field(default_factory = dict)

    def stats(self) -> dict[str, int]:
        return dict(
            gli_2022_metrics = len(self.gli_2022.coefs),
            gli_2017_metrics = len(self.gli_2017.coefs),
            gli_2021_metrics = len(self.gli_2021.coefs),
            unitox_pulm_total = len(self.unitox_pulm),
            unitox_pulm_most = sum(r.tier == 'most' for r in self.unitox_pulm.values()),
            unitox_pulm_less = sum(r.tier == 'less' for r in self.unitox_pulm.values()),
            unitox_pulm_no = sum(r.tier == 'no' for r in self.unitox_pulm.values()),
            ndc_brands = len(self.ndc_brand_to_generics),
        )

# GLI parsers & exact reference equation evaluators

def _read_semicolon_csv(source: str | Path | bytes) -> list[dict[str, str]]:
    text = source.decode('utf-8-sig', errors = 'replace') if isinstance(source, bytes) else Path(source).read_text(encoding = 'utf-8-sig', errors = 'replace')
    return list(csv.DictReader(io.StringIO(text), delimiter = ';'))

def _fopt(val: Any, fallback: float = 0.0) -> float:
    s = str(val or '').strip()
    return float(s) if s else fallback

def parse_gli_tables(
    coef_source: str | Path | bytes,
    spline_source: str | Path | bytes,
    metrics: Iterable[str],
    *,
    spline_alias: dict[str, str] | None = None,
) -> GLITableSet:
    c_rows = {r['var'].strip(): r for r in _read_semicolon_csv(coef_source) if r.get('var')}
    s_rows = _read_semicolon_csv(spline_source)
    ages = [float(r['age']) for r in s_rows if r.get('age')]
    sp_alias = default(spline_alias, {})

    coefs: dict[str, dict[str, dict[str, float]]] = {}
    splines: dict[str, dict[str, dict[str, list[float]]]] = {}

    for metric in metrics:
        coefs[metric] = {}
        splines[metric] = {}
        sp_metric = sp_alias.get(metric, metric)
        for sex_key in ('males', 'females'):
            col = f'{metric}_{sex_key}'
            coefs[metric][sex_key] = {
                k: _fopt(c_rows[k].get(col), 0.0)
                for k in ('a0', 'a1', 'a2', 'p0', 'p1', 'q0', 'q1')
                if k in c_rows
            }
            coefs[metric][sex_key].setdefault('q1', 0.0)

            ms_col = f'{sp_metric}_{sex_key}_Mspline'
            ss_col = f'{sp_metric}_{sex_key}_Sspline'
            ms_vals = [_fopt(r.get(ms_col), 0.0) for r in s_rows if r.get('age')]
            ss_vals = [_fopt(r.get(ss_col), 0.0) for r in s_rows if r.get('age')]
            splines[metric][sex_key] = dict(ages = ages, ms = ms_vals, ss = ss_vals)

    return GLITableSet(
        coefs = coefs,
        splines = splines,
        min_age = ages[0] if ages else 3.0,
        max_age = ages[-1] if ages else 95.0,
    )

def _interp_1d(xs: list[float], ys: list[float], x: float) -> float:
    if len(xs) == 1 or x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    frac = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + frac * (ys[hi] - ys[lo])

def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

def compute_gli_lms(
    table_dict: dict[str, Any],
    family: str,  # 'gli_2022' | 'gli_2017' | 'gli_2021'
    metric: str,
    sex: str,
    age_years: float,
    height_cm: float,
) -> tuple[float, float, float]:
    """Compute exact (L, M, S) for GLI-Global 2022 spirometry, GLI-2017 DLCO, or GLI-2021 lung volumes."""
    s = str(sex).strip().lower()
    if s in ('m', 'male', 'males'):
        sk = 'males'
    elif s in ('f', 'female', 'females'):
        sk = 'females'
    else:
        raise ValueError(f'unsupported sex: {sex!r}; expected male/female')

    age = float(age_years)
    ht = float(height_cm)
    if age <= 0 or ht <= 0:
        raise ValueError('age_years and height_cm must be positive')

    c = table_dict['coefs'][metric][sk]
    sp = table_dict['splines'][metric][sk]
    ms = _interp_1d(sp['ages'], sp['ms'], age)
    ss = _interp_1d(sp['ages'], sp['ss'], age)
    ln_age = math.log(age)
    ln_ht = math.log(ht)
    a0, a1, a2, p0, p1, q0, q1 = c['a0'], c['a1'], c['a2'], c['p0'], c['p1'], c['q0'], c.get('q1', 0.0)

    if family in ('gli_2022', 'gli_2017'):
        m_val = math.exp(a0 + a1 * ln_ht + a2 * ln_age + ms)
        s_val = math.exp(p0 + p1 * ln_age + ss)
        l_val = q0 + q1 * ln_age
    elif family == 'gli_2021':
        if metric == 'FRC':
            m_val = math.exp(a0 + a1 * ln_age + a2 * ln_ht + ms)
            s_val = math.exp(p0 + p1 * ln_age + ss)
        elif metric == 'TLC':
            m_val = math.exp(a0 + a1 * ln_age + a2 * ln_ht + ms)
            s_val = math.exp(p0 + p1 * age + ss)
        elif metric in ('RV', 'RV_TLC'):
            m_val = math.exp(a0 + a1 * age + a2 * ht + ms)
            s_val = math.exp(p0 + p1 * age + ss)
        else:  # ERV, IC, VC
            m_val = math.exp(a0 + a1 * age + a2 * ln_ht + ms)
            s_val = math.exp(p0 + p1 * age + ss)
        l_val = q0
    else:
        raise ValueError(f'unknown GLI family: {family!r}')
    return l_val, m_val, s_val

def evaluate_gli_metric(
    L: float, M: float, S: float, observed: float | None = None,
) -> dict[str, Any]:
    lln_inner = max(1e-9, 1.0 + Z_LLN_5PCT * L * S)
    uln_inner = max(1e-9, 1.0 + Z_ULN_95PCT * L * S)
    lln = M * (lln_inner ** (1.0 / L))
    uln = M * (uln_inner ** (1.0 / L))
    out: dict[str, Any] = dict(
        L = round(L, 5), M = round(M, 4), S = round(S, 5),
        predicted = round(M, 3), lln = round(lln, 3), uln = round(uln, 3),
    )
    if exists(observed):
        obs = float(observed)
        if obs <= 0:
            raise ValueError('observed PFT metric must be positive')
        z = (((obs / M) ** L) - 1.0) / (L * S)
        out.update(
            observed = round(obs, 3),
            z_score = round(z, 3),
            pct_predicted = round(100.0 * obs / M, 2),
            percentile = round(100.0 * _norm_cdf(z), 2),
            below_lln = bool(z < Z_LLN_5PCT),
            above_uln = bool(z > Z_ULN_95PCT),
        )
    return out

def _ers_ats_z_severity(z: float) -> str:
    if z >= Z_LLN_5PCT:
        return 'Normal'
    if z >= -2.5:
        return 'Mild'
    if z >= -4.0:
        return 'Moderate'
    return 'Severe'

# engine-native GLI-Global 2022 binds & pulmonology rule compilers

def _compile_gli_2022_engine_binds_and_rules(gli_2022: GLITableSet) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compile GLI-Global 2022 FEV1, FVC, FEV1/FVC directly into Nim/PostgreSQL interp1d + norm_cdf binds."""
    binds: list[dict[str, Any]] = [
        dict(name = 'gli_ln_age', op = 'ln', var = 'age_years'),
        dict(name = 'gli_ln_ht', op = 'ln', var = 'height_cm'),
        dict(name = 'gli_fev1_fvc_calc', op = 'div', numerator = 'fev1_l', denominator = 'fvc_l'),
        dict(name = 'gli_fev1fvc_obs', op = 'coalesce', vars = ['fev1_fvc_ratio', 'gli_fev1_fvc_calc']),
    ]

    metric_specs = (
        ('FEV1', 'fev1', 'fev1_l'),
        ('FVC', 'fvc', 'fvc_l'),
        ('FEV1FVC', 'fev1fvc', 'gli_fev1fvc_obs'),
    )

    for raw_m, slug_m, obs_var in metric_specs:
        cm = gli_2022.coefs[raw_m]['males']
        cf = gli_2022.coefs[raw_m]['females']
        sp_m = gli_2022.splines[raw_m]['males']
        sp_f = gli_2022.splines[raw_m]['females']

        # Keep every 0.5-year spline knot (185 knots across ages 3-95 -> <0.0001 max interpolation error, compact JSON)
        def _knots(ages: list[float], ys: list[float]) -> list[list[float]]:
            out = [[round(a, 2), round(y, 7)] for i, (a, y) in enumerate(zip(ages, ys)) if i % 2 == 0 or i == len(ages) - 1]
            return out

        binds.extend([
            dict(name = f'gli_{slug_m}_ms_m', op = 'interp1d', var = 'age_years', knots = _knots(sp_m['ages'], sp_m['ms'])),
            dict(name = f'gli_{slug_m}_ms_f', op = 'interp1d', var = 'age_years', knots = _knots(sp_f['ages'], sp_f['ms'])),
            dict(name = f'gli_{slug_m}_ss_m', op = 'interp1d', var = 'age_years', knots = _knots(sp_m['ages'], sp_m['ss'])),
            dict(name = f'gli_{slug_m}_ss_f', op = 'interp1d', var = 'age_years', knots = _knots(sp_f['ages'], sp_f['ss'])),
            dict(
                name = f'gli_{slug_m}_logm_m', op = 'linear', offset = cm['a0'],
                terms = [
                    dict(var = 'gli_ln_ht', coef = cm['a1']),
                    dict(var = 'gli_ln_age', coef = cm['a2']),
                    dict(var = f'gli_{slug_m}_ms_m', coef = 1.0),
                ],
            ),
            dict(
                name = f'gli_{slug_m}_logm_f', op = 'linear', offset = cf['a0'],
                terms = [
                    dict(var = 'gli_ln_ht', coef = cf['a1']),
                    dict(var = 'gli_ln_age', coef = cf['a2']),
                    dict(var = f'gli_{slug_m}_ms_f', coef = 1.0),
                ],
            ),
            dict(
                name = f'gli_{slug_m}_logm', op = 'piecewise', var = 'sex_female',
                cases = [
                    dict(op = 'gte', value = 0.5, result = f'gli_{slug_m}_logm_f'),
                    dict(op = 'else', result = f'gli_{slug_m}_logm_m'),
                ],
            ),
            dict(name = f'gli_{slug_m}_pred', op = 'exp', var = f'gli_{slug_m}_logm'),
            dict(
                name = f'gli_{slug_m}_logs_m', op = 'linear', offset = cm['p0'],
                terms = [dict(var = 'gli_ln_age', coef = cm['p1']), dict(var = f'gli_{slug_m}_ss_m', coef = 1.0)],
            ),
            dict(
                name = f'gli_{slug_m}_logs_f', op = 'linear', offset = cf['p0'],
                terms = [dict(var = 'gli_ln_age', coef = cf['p1']), dict(var = f'gli_{slug_m}_ss_f', coef = 1.0)],
            ),
            dict(
                name = f'gli_{slug_m}_logs', op = 'piecewise', var = 'sex_female',
                cases = [
                    dict(op = 'gte', value = 0.5, result = f'gli_{slug_m}_logs_f'),
                    dict(op = 'else', result = f'gli_{slug_m}_logs_m'),
                ],
            ),
            dict(name = f'gli_{slug_m}_s', op = 'exp', var = f'gli_{slug_m}_logs'),
        ])

        if abs(cm.get('q1', 0.0)) > 1e-12 or abs(cf.get('q1', 0.0)) > 1e-12:
            binds.extend([
                dict(name = f'gli_{slug_m}_l_m', op = 'linear', offset = cm['q0'], terms = [dict(var = 'gli_ln_age', coef = cm['q1'])]),
                dict(name = f'gli_{slug_m}_l_f', op = 'linear', offset = cf['q0'], terms = [dict(var = 'gli_ln_age', coef = cf['q1'])]),
                dict(
                    name = f'gli_{slug_m}_l', op = 'piecewise', var = 'sex_female',
                    cases = [
                        dict(op = 'gte', value = 0.5, result = f'gli_{slug_m}_l_f'),
                        dict(op = 'else', result = f'gli_{slug_m}_l_m'),
                    ],
                ),
            ])
        else:
            binds.append(dict(
                name = f'gli_{slug_m}_l', op = 'piecewise', var = 'sex_female',
                cases = [
                    dict(op = 'gte', value = 0.5, result = cf['q0']),
                    dict(op = 'else', result = cm['q0']),
                ],
            ))

        binds.extend([
            dict(name = f'gli_{slug_m}_ls', op = 'mul', left = f'gli_{slug_m}_l', right = f'gli_{slug_m}_s'),
            dict(name = f'gli_{slug_m}_inv_l', op = 'div', numerator = 1.0, denominator = f'gli_{slug_m}_l'),
            dict(
                name = f'gli_{slug_m}_lln_base', op = 'linear', offset = 1.0,
                terms = [dict(var = f'gli_{slug_m}_ls', coef = Z_LLN_5PCT)],
            ),
            dict(name = f'gli_{slug_m}_lln_pow', op = 'pow', base = f'gli_{slug_m}_lln_base', exponent = f'gli_{slug_m}_inv_l'),
            dict(name = f'gli_{slug_m}_lln', op = 'mul', left = f'gli_{slug_m}_pred', right = f'gli_{slug_m}_lln_pow'),
            dict(name = f'gli_{slug_m}_ratio', op = 'div', numerator = obs_var, denominator = f'gli_{slug_m}_pred'),
            dict(name = f'gli_{slug_m}_ratio_pow', op = 'pow', base = f'gli_{slug_m}_ratio', exponent = f'gli_{slug_m}_l'),
            dict(name = f'gli_{slug_m}_z_num', op = 'linear', offset = -1.0, terms = [dict(var = f'gli_{slug_m}_ratio_pow', coef = 1.0)]),
            dict(name = f'gli_{slug_m}_z', op = 'div', numerator = f'gli_{slug_m}_z_num', denominator = f'gli_{slug_m}_ls'),
            dict(name = f'gli_{slug_m}_pct_pred', op = 'mul', left = f'gli_{slug_m}_ratio', right = 100.0),
            dict(name = f'gli_{slug_m}_pctile', op = 'norm_cdf', var = f'gli_{slug_m}_z', scale = 100.0),
        ])

    # Engine-native CURB-65, BODE, and Berlin ARDS P/F ratio binds
    binds.extend([
        dict(name = 'curb65_score', op = 'fact_agg', prefix = 'curb65_pt:', agg = 'sum', default = 0.0),
        dict(name = 'bode_score', op = 'fact_agg', prefix = 'bode_pt:', agg = 'sum', omit_if_empty = True),
        dict(name = 'pf_ratio', op = 'div', numerator = 'pao2', denominator = 'fio2'),
    ])

    rules: list[dict[str, Any]] = [
        # ERS/ATS 2022 Spirometry Pattern Rules (driven directly by Nim/Postgres GLI-Global 2022 z-scores!)
        _rule(
            'GLI_SPIRO_OBSTRUCTION', 72,
            [_cmp('gli_fev1fvc_z', 'lt', -1.6449)],
            assert_facts = ['pulm_pft:obstruction'],
            outputs = [
                dict(name = 'spirometry_pattern', value = 'Airflow Obstruction (FEV1/FVC < LLN)'),
                dict(name = 'gli_fev1fvc_z', from_bind = 'gli_fev1fvc_z', unit = 'z'),
                dict(name = 'gli_fev1_z', from_bind = 'gli_fev1_z', unit = 'z'),
                dict(name = 'gli_fev1_pctile', from_bind = 'gli_fev1_pctile', unit = '%'),
            ],
            alerts = ['pulm_alert:pft:airflow_obstruction:fev1fvc_below_lln'],
            citation = f'{GLI_2022_CITATION} & {ERS_ATS_2022_CITATION}',
            quote = 'ERS/ATS 2022: Airflow obstruction is defined by FEV1/FVC below the 5th percentile (GLI-Global 2022 z-score < -1.645).',
        ),
        _rule(
            'GLI_SPIRO_PRISM', 70,
            [_cmp('gli_fev1fvc_z', 'gte', -1.6449), _cmp('gli_fev1_z', 'lt', -1.6449)],
            assert_facts = ['pulm_pft:prism_or_possible_restriction'],
            outputs = [
                dict(name = 'spirometry_pattern', value = 'Preserved Ratio Impaired Spirometry (PRISm) / Possible Restriction'),
                dict(name = 'gli_fev1_z', from_bind = 'gli_fev1_z', unit = 'z'),
                dict(name = 'gli_fev1_pctile', from_bind = 'gli_fev1_pctile', unit = '%'),
            ],
            alerts = ['pulm_alert:pft:prism_or_possible_restriction:confirm_tlc'],
            citation = f'{GLI_2022_CITATION} & {ERS_ATS_2022_CITATION}',
            quote = 'Normal FEV1/FVC (>= LLN) with reduced FEV1 (< LLN) represents PRISm or possible restriction; confirm with static lung volumes (TLC).',
        ),
        _rule(
            'GLI_SPIRO_NORMAL', 60,
            [_cmp('gli_fev1fvc_z', 'gte', -1.6449), _cmp('gli_fev1_z', 'gte', -1.6449), _cmp('gli_fvc_z', 'gte', -1.6449)],
            assert_facts = ['pulm_pft:normal_spirometry'],
            outputs = [
                dict(name = 'spirometry_pattern', value = 'Normal Spirometry'),
                dict(name = 'gli_fev1_pctile', from_bind = 'gli_fev1_pctile', unit = '%'),
            ],
            citation = f'{GLI_2022_CITATION} & {ERS_ATS_2022_CITATION}',
            quote = 'FEV1, FVC, and FEV1/FVC are all >= LLN (z >= -1.645) on GLI-Global 2022 reference equations.',
        ),
        # ERS/ATS 2022 Z-Score Impairment Severity Grading (non-overlapping intervals)
        _rule(
            'ERS_ATS_SEVERITY_MILD', 65,
            [_cmp('gli_fev1_z', 'lt', -1.6449), _cmp('gli_fev1_z', 'gte', -2.5)],
            outputs = [dict(name = 'pft_severity_grade', value = 'Mild (-2.5 <= z < -1.645)')],
            citation = ERS_ATS_2022_CITATION,
            quote = 'ERS/ATS 2022 severity grading: Mild ventilatory impairment corresponds to z-score -1.65 to -2.5.',
        ),
        _rule(
            'ERS_ATS_SEVERITY_MODERATE', 65,
            [_cmp('gli_fev1_z', 'lt', -2.5), _cmp('gli_fev1_z', 'gte', -4.0)],
            outputs = [dict(name = 'pft_severity_grade', value = 'Moderate (-4.0 <= z < -2.5)')],
            citation = ERS_ATS_2022_CITATION,
            quote = 'ERS/ATS 2022 severity grading: Moderate ventilatory impairment corresponds to z-score -2.51 to -4.0.',
        ),
        _rule(
            'ERS_ATS_SEVERITY_SEVERE', 65,
            [_cmp('gli_fev1_z', 'lt', -4.0)],
            outputs = [dict(name = 'pft_severity_grade', value = 'Severe (z < -4.0)')],
            alerts = ['pulm_alert:pft:severe_ventilatory_impairment:fev1_z_lt_neg4'],
            citation = ERS_ATS_2022_CITATION,
            quote = 'ERS/ATS 2022 severity grading: Severe ventilatory impairment corresponds to z-score < -4.0.',
        ),
        # CURB-65 Criteria Feeders (fact_agg sum -> curb65_score)
        _rule('CURB65_CONFUSION', 82, ['finding:acute_confusion'], assert_facts = [dict(key = 'curb65_pt:c', value = 1)], citation = CURB65_CITATION, quote = 'CURB-65 +1: new confusion.'),
        _rule('CURB65_UREA', 82, [_cmp('bun', 'gt', 19.0)], assert_facts = [dict(key = 'curb65_pt:u', value = 1)], citation = CURB65_CITATION, quote = 'CURB-65 +1: BUN > 19 mg/dL (7 mmol/L).'),
        _rule('CURB65_RR', 82, [_cmp('respiratory_rate', 'gte', 30.0)], assert_facts = [dict(key = 'curb65_pt:r', value = 1)], citation = CURB65_CITATION, quote = 'CURB-65 +1: respiratory rate >= 30/min.'),
        _rule('CURB65_BP', 82, [], any_conditions = [_cmp('sbp', 'lt', 90.0), _cmp('dbp', 'lte', 60.0)], assert_facts = [dict(key = 'curb65_pt:b', value = 1)], citation = CURB65_CITATION, quote = 'CURB-65 +1: SBP < 90 or DBP <= 60 mmHg.'),
        _rule('CURB65_AGE', 82, [_cmp('age_years', 'gte', 65.0)], assert_facts = [dict(key = 'curb65_pt:a', value = 1)], citation = CURB65_CITATION, quote = 'CURB-65 +1: age >= 65 years.'),
        _rule(
            'CURB65_MODERATE_ALERT', 66,
            ['condition:cap', _cmp('curb65_score', 'gte', 2.0), _cmp('curb65_score', 'lt', 3.0)],
            outputs = [dict(name = 'curb65_disposition', value = 'Moderate CAP (CURB-65=2): Inpatient/Supervised Care')],
            alerts = ['pulm_alert:curb65:moderate_cap_inpatient:score_2'],
            citation = CURB65_CITATION,
            quote = 'CURB-65 score 2 (30-day mortality ~6.8%): consider short inpatient stay or closely supervised outpatient management.',
        ),
        _rule(
            'CURB65_SEVERE_ALERT', 70,
            ['condition:cap', _cmp('curb65_score', 'gte', 3.0)],
            outputs = [dict(name = 'curb65_disposition', value = 'Severe CAP (CURB-65>=3): Hospitalize / Evaluate ICU')],
            alerts = ['pulm_alert:curb65:severe_cap_hospitalize_icu:score_gte_3'],
            citation = CURB65_CITATION,
            quote = 'CURB-65 score >= 3 (30-day mortality 14-28%): urgent hospitalization; consider ICU admission if score 4-5.',
        ),
        # GOLD 2024/2025 COPD ABE Classification & Blood Eosinophil ICS Stratification
        _rule(
            'GOLD_COPD_GROUP_E', 70,
            [], any_conditions = [_cmp('copd_exacerbations_12m', 'gte', 2.0), _cmp('copd_hospitalizations_12m', 'gte', 1.0)],
            assert_facts = ['gold_group:e'],
            outputs = [dict(name = 'gold_copd_group', value = 'GOLD Group E (High Exacerbation Risk)')],
            alerts = ['pulm_alert:gold:copd_group_e:lama_laba_consider_ics'],
            citation = GOLD_CITATION,
            quote = 'GOLD 2024/2025 Group E: >= 2 moderate exacerbations or >= 1 exacerbation leading to hospitalization; start LABA+LAMA (consider LABA+LAMA+ICS if blood eos >= 300).',
        ),
        _rule(
            'GOLD_COPD_EOS_INTERMEDIATE', 66,
            ['gold_group:e', _cmp('blood_eosinophils', 'gte', 100.0), _cmp('blood_eosinophils', 'lt', 300.0)],
            outputs = [dict(name = 'gold_ics_guidance', value = 'Consider Adding ICS if Exacerbations Persist (Eos 100-299)')],
            citation = GOLD_CITATION,
            quote = 'GOLD 2024/2025: Blood eosinophils 100-299 cells/uL in Group E supports considering ICS addition if exacerbations persist on LABA+LAMA.',
        ),
        _rule(
            'GOLD_COPD_EOS_HIGH_ICS_FAVORED', 68,
            ['gold_group:e', _cmp('blood_eosinophils', 'gte', 300.0)],
            outputs = [dict(name = 'gold_ics_guidance', value = 'Strongly Favors Adding ICS (Triple Therapy LABA+LAMA+ICS, Eos >= 300)')],
            alerts = ['pulm_alert:gold:copd_eos_gte_300:triple_therapy_indicated'],
            citation = GOLD_CITATION,
            quote = 'GOLD 2024/2025: Blood eosinophils >= 300 cells/uL in Group E strongly supports initial LABA+LAMA+ICS triple therapy.',
        ),
        # Berlin ARDS Severity Grading (P/F ratio)
        _rule(
            'ARDS_BERLIN_MILD', 66,
            ['pulm_state:bilateral_opacities_ards', _cmp('pf_ratio', 'gt', 200.0), _cmp('pf_ratio', 'lte', 300.0)],
            outputs = [dict(name = 'ards_severity', value = 'Mild ARDS (200 < P/F <= 300)'), dict(name = 'pf_ratio', from_bind = 'pf_ratio', unit = 'mmHg')],
            alerts = ['pulm_alert:ards:mild_berlin:lung_protective_ventilation_6ml_kg'],
            citation = BERLIN_ARDS_CITATION,
            quote = 'Mild ARDS (200 < PaO2/FiO2 <= 300): use ARDSNet lung-protective ventilation (4-8 mL/kg PBW, Pplat <= 30 cmH2O).',
        ),
        _rule(
            'ARDS_BERLIN_MODERATE', 68,
            ['pulm_state:bilateral_opacities_ards', _cmp('pf_ratio', 'gt', 100.0), _cmp('pf_ratio', 'lte', 200.0)],
            outputs = [dict(name = 'ards_severity', value = 'Moderate ARDS (100 < P/F <= 200)'), dict(name = 'pf_ratio', from_bind = 'pf_ratio', unit = 'mmHg')],
            alerts = ['pulm_alert:ards:moderate_berlin:lung_protective_and_prone_eval'],
            citation = BERLIN_ARDS_CITATION,
            quote = 'Moderate ARDS (100 < PaO2/FiO2 <= 200): lung-protective ventilation 6 mL/kg PBW, higher PEEP strategy, consider proning if P/F < 150.',
        ),
        _rule(
            'ARDS_BERLIN_SEVERE', 72,
            ['pulm_state:bilateral_opacities_ards', _cmp('pf_ratio', 'lte', 100.0)],
            outputs = [dict(name = 'ards_severity', value = 'Severe ARDS (P/F <= 100)'), dict(name = 'pf_ratio', from_bind = 'pf_ratio', unit = 'mmHg')],
            alerts = ['pulm_alert:ards:severe_berlin:proning_and_ecmo_eval'],
            citation = BERLIN_ARDS_CITATION,
            quote = 'Severe ARDS (PaO2/FiO2 <= 100): mandatory prone positioning >= 16h/day, 6 mL/kg PBW ventilation, consider neuromuscular blockade and VV-ECMO referral.',
        ),
    ]
    return binds, rules

def compile_pulm_kb(
    data: PulmReferenceData,
    *,
    specs_path: str | Path = PULM_SPECS_PATH,
) -> dict[str, Any]:
    specs = load_kb(specs_path)
    drug_classes: dict[str, list[str]] = specs.get('drug_classes') or {}
    drug_aliases: dict[str, list[str]] = specs.get('drug_aliases') or {}
    safety_specs: list[dict[str, Any]] = specs.get('safety_rules') or []

    binds, reactive_rules = _compile_gli_2022_engine_binds_and_rules(data.gli_2022)
    kb_facts: list[dict[str, Any]] = []
    seen_facts: set[str] = set()

    def _add_fact(key: str, value: str = 'true', citation: str = '', quote: str = ''):
        if key in seen_facts:
            return
        seen_facts.add(key)
        f: dict[str, Any] = dict(key = key, value = value)
        if citation:
            f['citation'] = citation
        if quote:
            f['quote'] = quote
        kb_facts.append(f)

    # 1. Polymorphic static facts: Stanford UniTox Pulmonary (cleaned canonical single ingredients)
    for slug, rec in sorted(data.unitox_pulm.items()):
        cite = f'{UNITOX_PULM_CITATION} (FDA SPL:{rec.spl_id or "NA"})'
        qt = rec.reasoning or f'{rec.raw_name}: UniTox pulmonary toxicity tier = {rec.tier}.'
        _add_fact(f'unitox_pulm:{slug}:{rec.tier}', rec.tier, cite, qt)

    # 2. Drug classes & brands
    known_pulm_drugs: set[str] = set(data.unitox_pulm)
    for cls_name, members in sorted(drug_classes.items()):
        cslug = slugify_label(cls_name)
        for m in members:
            dslug = slugify_label(m)
            if dslug:
                known_pulm_drugs.add(dslug)
                _add_fact(f'pulm_class:{dslug}:{cslug}', 'true', f'{GOLD_CITATION} & {GINA_CITATION}')

    for canon, aliases in sorted(drug_aliases.items()):
        cslug = slugify_label(canon)
        known_pulm_drugs.add(cslug)
        for al in aliases:
            aslug = slugify_label(al)
            if aslug and aslug != cslug:
                _add_fact(f'pulm_brand:{aslug}:{cslug}', 'true', 'Pulmonology Brand/Generic Alias Bridge')

    for brand, generics in sorted(data.ndc_brand_to_generics.items()):
        bslug = slugify_label(brand)
        if not bslug:
            continue
        for g in generics:
            gslug = slugify_label(g)
            if gslug and gslug != bslug and gslug in known_pulm_drugs:
                _add_fact(f'pulm_brand:{bslug}:{gslug}', 'true', 'OpenFDA NDC Directory')

    # 3. Polymorphic pattern rules for drug normalization, class expansion, and syndrome-gated ILD attribution
    reactive_rules.extend([
        _rule('PULM_NORM_DRUG', 96, ['drug:{d}'], assert_facts = ['pulm_drug:{d}'], citation = GINA_CITATION, quote = 'Normalize ordered medication into pulmonology safety namespace.'),
        _rule('PULM_NORM_HOME_MED', 96, ['home_med:{d}'], assert_facts = ['pulm_drug:{d}'], citation = GINA_CITATION, quote = 'Normalize home medication into pulmonology safety namespace.'),
        _rule('PULM_NORM_ACTIVE_IV', 96, ['active_intervention:{d}'], assert_facts = ['pulm_drug:{d}'], citation = GINA_CITATION, quote = 'Normalize active intervention into pulmonology safety namespace.'),
        _rule('PULM_BRAND_EXPAND', 95, ['pulm_drug:{b}', 'pulm_brand:{b}:{g}'], assert_facts = ['pulm_drug:{g}'], citation = 'OpenFDA NDC / Brand Bridge', quote = 'Expand brand medication into canonical pulmonary generic ingredient.'),
        _rule('PULM_CLASS_EXPAND', 94, ['pulm_drug:{d}', 'pulm_class:{d}:{cls}'], assert_facts = ['pulm_class_active:{cls}'], citation = f'{GINA_CITATION} & {GOLD_CITATION}', quote = 'Derive active respiratory pharmacologic class (ICS, SABA, LABA, non-selective BB, etc.).'),
        _rule(
            'PULM_ILD_ACTIVE_GATE', 86,
            [], any_conditions = [
                'condition:interstitial_lung_disease', 'chronic:interstitial_lung_disease',
                'condition:pneumonitis', 'hypothesis:drug_induced_ild_pneumonitis',
            ],
            assert_facts = ['pulm_state:active_ild_or_pneumonitis'],
            citation = 'ATS/ERS Drug-Induced ILD Clinical Statement',
            quote = 'Gate active ILD/pneumonitis presentation for reverse drug-culprit attribution.',
        ),
        _rule(
            'PULM_ILD_CULPRIT_HIGH_NOTORIETY', 68,
            ['pulm_drug:{d}', 'pulm_class:{d}:high_notoriety_ild_culprit', 'pulm_state:active_ild_or_pneumonitis'],
            assert_facts = ['pulm_ild_culprit:{d}'],
            outputs = [dict(name = 'ild_culprit_{d}', value = 'high_notoriety_pneumonitis_agent')],
            alerts = ['pulm_suspect_ild_culprit:{d}:high_notoriety_ild:hold_and_evaluate'],
            citation = 'ATS/ERS & Fleischner Society Drug-Related Pneumonitis Statement',
            quote = 'Active exposure to a high-notoriety pneumonitis agent during ILD/pneumonitis presentation; evaluate immediate withdrawal and corticosteroid therapy.',
        ),
        _rule(
            'PULM_ILD_CULPRIT_UNITOX', 58,
            ['pulm_drug:{d}', 'unitox_pulm:{d}:most', 'pulm_state:active_ild_or_pneumonitis'],
            assert_facts = ['pulm_ild_culprit_unitox:{d}'],
            outputs = [dict(name = 'ild_unitox_{d}', value = 'unitox_most_pulmonary_toxicity')],
            alerts = ['pulm_suspect_ild_culprit:{d}:unitox_pulmonary:most'],
            citation = UNITOX_PULM_CITATION,
            quote = 'During active ILD/pneumonitis, flag concomitant medications rated Most-Pulmonary-Toxicity in Stanford UniTox (FDA SPL) for culprit review.',
        ),
    ])

    # 4. Regimen bridges for MYCIN backward ladders
    for reg, comps in sorted(PULM_REGIMEN_COMPONENTS.items()):
        reactive_rules.append(_rule(
            f'PULM_BRIDGE_REGIMEN_{slugify_label(reg)}', 95,
            [f'therapy.regimen:{reg}'],
            assert_facts = [f'pulm_drug:{c}' for c in comps],
            citation = f'{GINA_CITATION} & {GOLD_CITATION}',
            quote = f'Bridge pulmonary regimen {reg} into drugs: {", ".join(comps)}.',
        ))
    for single_reg in ('propranolol', 'amlodipine', 'ibuprofen', 'aspirin', 'acetaminophen', 'albuterol', 'salmeterol'):
        reactive_rules.append(_rule(
            f'PULM_BRIDGE_REG_{single_reg}', 95,
            [f'therapy.regimen:{single_reg}'],
            assert_facts = [f'pulm_drug:{single_reg}'],
            citation = GINA_CITATION,
            quote = f'Bridge backward pulmonary therapy candidate {single_reg} into safety screening.',
        ))

    # 5. Declarative safety rules from pulm_specs.yml
    for rspec in safety_specs:
        rid = str(rspec['id'])
        sev = str(rspec.get('severity', 'avoid')).lower()
        apfx = 'pulm_avoid' if sev == 'avoid' else 'pulm_caution'
        hazard = slugify_label(rspec['hazard'])
        gate = slugify_label(rspec['gate'])
        sal = 74 if sev == 'avoid' else 62
        cite = str(rspec.get('citation') or GINA_CITATION)
        qt = str(rspec.get('quote') or '')

        base_conds: list[str | dict[str, Any]] = []
        for f in rspec.get('require_facts') or ():
            base_conds.append(str(f))
        for nf in rspec.get('require_not_facts') or ():
            base_conds.append(_not_present(str(nf)))
        for mc in rspec.get('require_meas') or ():
            base_conds.append(dict(mc))
        any_c = list(rspec.get('any_conditions') or ())

        if 'class' in rspec:
            cslug = slugify_label(rspec['class'])
            if any_c:
                gate_fact = f'pulm_gate:{slugify_label(rid)}'
                reactive_rules.append(_rule(
                    f'{rid}_GATE', 84,
                    base_conds,
                    any_conditions = any_c,
                    assert_facts = [gate_fact],
                    citation = cite, quote = qt,
                ))
                pat_conds: list[str | dict[str, Any]] = ['pulm_drug:{d}', f'pulm_class:{{d}}:{cslug}', gate_fact]
            else:
                pat_conds = ['pulm_drug:{d}', f'pulm_class:{{d}}:{cslug}', *base_conds]
            reactive_rules.append(_rule(
                rid, sal, pat_conds,
                assert_facts = [f'{apfx}_hit:{{d}}:{hazard}'],
                alerts = [f'{apfx}:{{d}}:{hazard}:{gate}'],
                citation = cite, quote = qt,
            ))
        else:
            for d in rspec.get('drugs') or ():
                dslug = slugify_label(d)
                d_rid = rid if len(rspec['drugs']) == 1 else f'{rid}_{dslug}'
                reactive_rules.append(_rule(
                    d_rid, sal, [f'pulm_drug:{dslug}', *base_conds],
                    any_conditions = any_c or None,
                    assert_facts = [f'{apfx}_hit:{dslug}:{hazard}'],
                    alerts = [f'{apfx}:{dslug}:{hazard}:{gate}'],
                    citation = cite, quote = qt,
                ))

    # 6. INTERNIST-1 Pulmonology Differential (7 syndromes)
    hyp_findings = [
        dict(id = 'acute_dyspnea', name = 'Acute or worsening dyspnea', category = 'symptom', import_level = 2, cost = 1),
        dict(id = 'acute_confusion', name = 'Acute confusion / altered mental status', category = 'neuro', import_level = 4, cost = 1),
        dict(id = 'chronic_smoking_or_copd', name = 'Heavy smoking history or established COPD', category = 'history', import_level = 3, cost = 1),
        dict(id = 'purulent_sputum_increase', name = 'Increased sputum volume and purulence (Anthonisen criteria)', category = 'symptom', import_level = 4, cost = 1),
        dict(id = 'hypercapnia_respiratory_acidosis', name = 'Hypercapnia (PaCO2 >= 45) / acute-on-chronic respiratory acidosis', category = 'abg', import_level = 5, cost = 2),
        dict(id = 'diffuse_expiratory_wheezing', name = 'Diffuse expiratory wheezing / prolonged expiratory phase', category = 'exam', import_level = 3, cost = 1),
        dict(id = 'atopy_or_bronchodilator_reversibility', name = 'History of atopy/asthma or >=10% post-BD FEV1 reversibility', category = 'history', import_level = 5, cost = 1),
        dict(id = 'nocturnal_trigger_cough', name = 'Episodic trigger-induced cough/wheeze (allergen/cold/exercise)', category = 'symptom', import_level = 4, cost = 1),
        dict(id = 'fever_chills_leukocytosis', name = 'Fever, rigors, and leukocytosis/elevated procalcitonin', category = 'infectious', import_level = 4, cost = 1),
        dict(id = 'focal_lobar_infiltrate_cxr', name = 'Focal lobar consolidation or air bronchograms on chest radiograph', category = 'imaging', import_level = 5, cost = 2),
        dict(id = 'egophony_focal_crackles', name = 'Focal bronchial breath sounds, crackles, or egophony', category = 'exam', import_level = 4, cost = 1),
        dict(id = 'bilateral_pulmonary_opacities_noncardiogenic', name = 'Bilateral alveolar infiltrates not fully explained by cardiac failure', category = 'imaging', import_level = 5, cost = 2),
        dict(id = 'severe_refractory_hypoxemia_pf_lt_300', name = 'Refractory hypoxemia (PaO2/FiO2 <= 300 on PEEP >= 5 cmH2O)', category = 'abg', import_level = 5, cost = 2),
        dict(id = 'acute_insult_within_7d', name = 'Known pulmonary/sepsis/trauma insult within 7 days', category = 'history', import_level = 4, cost = 1),
        dict(id = 'pneumotoxic_drug_exposure', name = 'Exposure to amiodarone, bleomycin, checkpoint inhibitor, MTX, or nitrofurantoin', category = 'history', import_level = 5, cost = 1),
        dict(id = 'subacute_dry_cough_velcro_crackles', name = 'Subacute non-productive cough with bibasilar Velcro crackles', category = 'exam', import_level = 4, cost = 1),
        dict(id = 'hrct_ground_glass_or_uip_nsip', name = 'HRCT bilateral ground-glass opacities, NSIP/OP, or reduced DLCO', category = 'imaging', import_level = 5, cost = 3),
        dict(id = 'pleural_effusion_blunted_costophrenic', name = 'Pleural effusion with dullness to percussion and blunted costophrenic angle', category = 'imaging', import_level = 4, cost = 2),
        dict(id = 'lights_exudate_positive', name = "Light's criteria positive (protein ratio >0.5 or LDH ratio >0.6 or >2/3 ULN)", category = 'labs', import_level = 5, cost = 2),
        dict(id = 'sudden_unilateral_pleuritic_pain', name = 'Sudden-onset unilateral pleuritic chest pain', category = 'symptom', import_level = 4, cost = 1),
        dict(id = 'absent_breath_sounds_hyperresonance', name = 'Unilateral absent breath sounds with hyperresonance', category = 'exam', import_level = 5, cost = 1),
        dict(id = 'visceral_pleural_line_cxr', name = 'Visceral pleural line without peripheral lung markings on CXR/US', category = 'imaging', import_level = 5, cost = 2),
    ]
    hyp_profiles = [
        dict(
            id = 'copd_exacerbation', name = 'Acute Exacerbation of COPD (AECOPD)', category = 'airways', critical = True,
            profile = [
                dict(finding_id = 'acute_dyspnea', evoking = 2, frequency = 5),
                dict(finding_id = 'chronic_smoking_or_copd', evoking = 4, frequency = 5),
                dict(finding_id = 'purulent_sputum_increase', evoking = 4, frequency = 4),
                dict(finding_id = 'hypercapnia_respiratory_acidosis', evoking = 5, frequency = 4),
                dict(finding_id = 'diffuse_expiratory_wheezing', evoking = 2, frequency = 4),
            ],
        ),
        dict(
            id = 'asthma_exacerbation', name = 'Acute Asthma Exacerbation', category = 'airways', critical = True,
            profile = [
                dict(finding_id = 'acute_dyspnea', evoking = 2, frequency = 5),
                dict(finding_id = 'diffuse_expiratory_wheezing', evoking = 3, frequency = 5),
                dict(finding_id = 'atopy_or_bronchodilator_reversibility', evoking = 5, frequency = 5),
                dict(finding_id = 'nocturnal_trigger_cough', evoking = 4, frequency = 4),
            ],
        ),
        dict(
            id = 'community_acquired_pneumonia', name = 'Community-Acquired Pneumonia (CAP)', category = 'infectious', critical = True,
            profile = [
                dict(finding_id = 'acute_dyspnea', evoking = 2, frequency = 4),
                dict(finding_id = 'fever_chills_leukocytosis', evoking = 4, frequency = 5),
                dict(finding_id = 'focal_lobar_infiltrate_cxr', evoking = 5, frequency = 5),
                dict(finding_id = 'egophony_focal_crackles', evoking = 4, frequency = 4),
                dict(finding_id = 'acute_confusion', evoking = 2, frequency = 2),
            ],
        ),
        dict(
            id = 'ards', name = 'Acute Respiratory Distress Syndrome (ARDS)', category = 'critical_care', critical = True,
            profile = [
                dict(finding_id = 'acute_dyspnea', evoking = 2, frequency = 5),
                dict(finding_id = 'bilateral_pulmonary_opacities_noncardiogenic', evoking = 5, frequency = 5),
                dict(finding_id = 'severe_refractory_hypoxemia_pf_lt_300', evoking = 5, frequency = 5),
                dict(finding_id = 'acute_insult_within_7d', evoking = 4, frequency = 5),
            ],
        ),
        dict(
            id = 'drug_induced_ild_pneumonitis', name = 'Drug-Induced Interstitial Lung Disease / Pneumonitis', category = 'parenchymal', critical = True,
            profile = [
                dict(finding_id = 'acute_dyspnea', evoking = 2, frequency = 4),
                dict(finding_id = 'pneumotoxic_drug_exposure', evoking = 5, frequency = 5),
                dict(finding_id = 'subacute_dry_cough_velcro_crackles', evoking = 4, frequency = 4),
                dict(finding_id = 'hrct_ground_glass_or_uip_nsip', evoking = 5, frequency = 5),
            ],
        ),
        dict(
            id = 'exudative_pleural_effusion', name = 'Exudative Pleural Effusion (Parapneumonic / Malignant / Empyema)', category = 'pleural',
            profile = [
                dict(finding_id = 'acute_dyspnea', evoking = 2, frequency = 4),
                dict(finding_id = 'pleural_effusion_blunted_costophrenic', evoking = 4, frequency = 5),
                dict(finding_id = 'lights_exudate_positive', evoking = 5, frequency = 5),
            ],
        ),
        dict(
            id = 'pneumothorax', name = 'Pneumothorax', category = 'pleural', critical = True,
            profile = [
                dict(finding_id = 'acute_dyspnea', evoking = 2, frequency = 5),
                dict(finding_id = 'sudden_unilateral_pleuritic_pain', evoking = 4, frequency = 5),
                dict(finding_id = 'absent_breath_sounds_hyperresonance', evoking = 5, frequency = 4),
                dict(finding_id = 'visceral_pleural_line_cxr', evoking = 5, frequency = 5),
            ],
        ),
    ]

    # 7. MYCIN Backward Pulmonology Ladders
    backward_kb = dict(
        name = 'Pulmonology Pharmacotherapy Ladders',
        contexts = [dict(name = 'patient', goals = []), dict(name = 'therapy', goals = ['regimen'])],
        parameters = [
            dict(context = 'patient', name = 'asthma_controller', kind = 'bool'),
            dict(context = 'patient', name = 'asthma_antihypertensive', kind = 'bool'),
            dict(context = 'patient', name = 'copd_maintenance', kind = 'bool'),
            dict(context = 'patient', name = 'aerd_analgesia', kind = 'bool'),
            dict(context = 'therapy', name = 'regimen', kind = 'string'),
        ],
        rules = [
            # Asthma controller ladder: SABA-only (GINA veto) -> LABA-only (FDA Boxed veto) -> ICS-formoterol MART (cleared!)
            dict(
                id = 'PULM_ASTHMA_SABA_MONO', cf = 0.92,
                premises = [dict(context = 'patient', param = 'asthma_controller', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'albuterol_monotherapy')],
                citation = GINA_CITATION,
                quote = 'Legacy SABA-only therapy is now vetoed by GINA 2024 due to excess exacerbations and mortality.',
            ),
            dict(
                id = 'PULM_ASTHMA_LABA_MONO', cf = 0.86,
                premises = [dict(context = 'patient', param = 'asthma_controller', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'salmeterol_monotherapy')],
                citation = 'FDA LABA Boxed Warning & GINA 2024',
                quote = 'LABA monotherapy without ICS is contraindicated in asthma.',
            ),
            dict(
                id = 'PULM_ASTHMA_ICS_FORMOTEROL', cf = 0.82,
                premises = [dict(context = 'patient', param = 'asthma_controller', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'budesonide_formoterol')],
                citation = GINA_CITATION,
                quote = 'GINA 2024 Track 1 preferred controller & reliever: low-dose ICS-formoterol (budesonide-formoterol MART).',
            ),
            # Asthma antihypertensive ladder: propranolol (vetoed) -> amlodipine (cleared)
            dict(
                id = 'PULM_HTN_PROPRANOLOL', cf = 0.90,
                premises = [dict(context = 'patient', param = 'asthma_antihypertensive', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'propranolol')],
                citation = GINA_CITATION,
                quote = 'Non-selective beta-blockers precipitate bronchospasm in asthma.',
            ),
            dict(
                id = 'PULM_HTN_AMLODIPINE', cf = 0.82,
                premises = [dict(context = 'patient', param = 'asthma_antihypertensive', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'amlodipine')],
                citation = 'ACC/AHA Hypertension Guideline & GINA 2024',
                quote = 'Dihydropyridine CCB (amlodipine) is airway-neutral and safe in asthma.',
            ),
            # COPD maintenance ladder: ICS-LABA (vetoed if eos < 100 + recurrent pneumonia) -> LAMA-LABA (cleared)
            dict(
                id = 'PULM_COPD_ICS_LABA', cf = 0.90,
                premises = [dict(context = 'patient', param = 'copd_maintenance', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'fluticasone_salmeterol')],
                citation = GOLD_CITATION,
                quote = 'ICS-containing COPD regimens are avoided when blood eosinophils < 100 and recurrent pneumonia is present.',
            ),
            dict(
                id = 'PULM_COPD_LAMA_LABA', cf = 0.84,
                premises = [dict(context = 'patient', param = 'copd_maintenance', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'tiotropium_olodaterol')],
                citation = GOLD_CITATION,
                quote = 'GOLD 2024/2025: Dual bronchodilation (LAMA + LABA) is preferred maintenance therapy in low-eosinophil COPD.',
            ),
            # AERD analgesia ladder: ibuprofen (vetoed) -> aspirin (vetoed) -> acetaminophen (cleared)
            dict(
                id = 'PULM_AERD_IBUPROFEN', cf = 0.90,
                premises = [dict(context = 'patient', param = 'aerd_analgesia', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'ibuprofen')],
                citation = GINA_CITATION,
                quote = 'COX-1 NSAIDs trigger severe bronchospasm in AERD.',
            ),
            dict(
                id = 'PULM_AERD_ASPIRIN', cf = 0.86,
                premises = [dict(context = 'patient', param = 'aerd_analgesia', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'aspirin')],
                citation = GINA_CITATION,
                quote = 'Aspirin triggers acute bronchospasm in non-desensitized AERD.',
            ),
            dict(
                id = 'PULM_AERD_ACETAMINOPHEN', cf = 0.80,
                premises = [dict(context = 'patient', param = 'aerd_analgesia', op = '==', value = True)],
                conclusions = [dict(context = 'therapy', param = 'regimen', value = 'acetaminophen')],
                citation = 'GINA 2024 & AAAAI AERD Practice Parameter',
                quote = 'Acetaminophen (typically <= 650 mg/dose) is generally well tolerated in AERD.',
            ),
        ],
    )

    units = dict(
        fev1_l = dict(canonical = 'L', analyte = 'volume'),
        fvc_l = dict(canonical = 'L', analyte = 'volume'),
        tlc_l = dict(canonical = 'L', analyte = 'volume'),
        dlco = dict(canonical = 'mL/min/mmHg', analyte = 'dlco'),
        fio2 = dict(canonical = 'fraction', analyte = 'fio2'),
        pao2 = dict(canonical = 'mmHg', analyte = 'pressure'),
        paco2 = dict(canonical = 'mmHg', analyte = 'pressure'),
        bun = dict(canonical = 'mg/dL', analyte = 'bun'),
        blood_eosinophils = dict(canonical = 'cells/uL', analyte = 'eosinophils'),
        height_cm = dict(canonical = 'cm', analyte = 'height'),
    )

    return dict(
        name = 'Pulmonology GLI-2022/2017/2021 PFT, GOLD/GINA, CURB-65/ARDS & UniTox Pulmonary KB',
        version = data.version,
        units = units,
        backward = backward_kb,
        hypotheses = dict(
            name = 'Pulmonology Acute & Parenchymal Syndromic Differential',
            version = data.version,
            findings = hyp_findings,
            hypotheses = hyp_profiles,
            rules = [],
        ),
        reactive = dict(
            binds = binds,
            facts = kb_facts,
            rules = reactive_rules,
        ),
        provenance = dict(
            sources = dict(
                gli_2022 = GLI_2022_CITATION,
                gli_2017 = GLI_2017_CITATION,
                gli_2021 = GLI_2021_CITATION,
                ers_ats_2022 = ERS_ATS_2022_CITATION,
                gold = GOLD_CITATION,
                gina = GINA_CITATION,
                curb65 = CURB65_CITATION,
                bode = BODE_CITATION,
                berlin_ards = BERLIN_ARDS_CITATION,
                unitox_pulmonary = UNITOX_PULM_CITATION,
            ),
            urls = dict(
                gli_2022_coef = GLI_2022_COEF_URL,
                gli_2022_spline = GLI_2022_SPLINE_URL,
                gli_2017_coef = GLI_2017_COEF_URL,
                gli_2017_spline = GLI_2017_SPLINE_URL,
                gli_2021_coef = GLI_2021_COEF_URL,
                gli_2021_spline = GLI_2021_SPLINE_URL,
                unitox_pulmonary = UNITOX_PULM_CSV_URL,
            ),
            gli_tables = dict(
                gli_2022 = data.gli_2022.to_dict(),
                gli_2017 = data.gli_2017.to_dict(),
                gli_2021 = data.gli_2021.to_dict(),
            ),
            stats = dict(
                **data.stats(),
                reactive_binds = len(binds),
                reactive_facts = len(kb_facts),
                reactive_rules = len(reactive_rules),
                hypotheses = len(hyp_profiles),
                backward_rules = len(backward_kb['rules']),
            ),
        ),
    )

# build / load / cache / high-level PFT & safety consultation helpers

_PULM_KB_CACHE: dict[str, dict[str, Any]] = {}
_PULM_ENGINE_CACHE: dict[tuple[Any, ...], ExpertEngine] = {}

def build_and_save_pulm_kb(
    output_path: str | Path = DEFAULT_PULM_KB_PATH,
    *,
    cache_dir: str | Path = '/tmp/clinical-kb-cache/pulm',
    ndc_path: str | Path | None = None,
    specs_path: str | Path = PULM_SPECS_PATH,
) -> dict[str, Any]:
    cdir = Path(cache_dir)
    cdir.mkdir(parents = True, exist_ok = True)

    files = {
        'b22_c': (cdir / 'bowerman_2022_coefficients.csv', GLI_2022_COEF_URL),
        'b22_s': (cdir / 'bowerman_2022_splines.csv', GLI_2022_SPLINE_URL),
        'g17_c': (cdir / 'gli_2017_coefficients.csv', GLI_2017_COEF_URL),
        'g17_s': (cdir / 'gli_2017_splines.csv', GLI_2017_SPLINE_URL),
        'g21_c': (cdir / 'gli_2021_coefficients.csv', GLI_2021_COEF_URL),
        'g21_s': (cdir / 'gli_2021_splines.csv', GLI_2021_SPLINE_URL),
        'unitox': (cdir / 'unitox_pulmonary.csv', UNITOX_PULM_CSV_URL),
    }
    for path, url in files.values():
        if not path.exists():
            _download_file(path, url, DEFAULT_HTTP_TIMEOUT)

    ndc_map: dict[str, list[str]] = {}
    cand_ndc = Path(ndc_path) if exists(ndc_path) else Path('/tmp/clinical-kb-cache/drug-ndc-0001-of-0001.json.zip')
    if cand_ndc.exists():
        ndc_data: OpenFDANDCData = parse_openfda_ndc_json(cand_ndc)
        ndc_map = {b: sorted(ings) for b, ings in ndc_data.brand_to_ingredients.items()}

    ref = PulmReferenceData(
        gli_2022 = parse_gli_tables(files['b22_c'][0], files['b22_s'][0], ('FEV1', 'FVC', 'FEV1FVC')),
        gli_2017 = parse_gli_tables(
            files['g17_c'][0], files['g17_s'][0],
            ('TLCO', 'DLCO', 'KCO_SI', 'KCO_trad', 'VA'),
            spline_alias = dict(DLCO = 'TLCO', KCO_trad = 'KCO_SI'),
        ),
        gli_2021 = parse_gli_tables(
            files['g21_c'][0], files['g21_s'][0],
            ('FRC', 'TLC', 'RV', 'RV_TLC', 'ERV', 'IC', 'VC'),
        ),
        unitox_pulm = parse_unitox_csv(files['unitox'][0]),
        ndc_brand_to_generics = ndc_map,
    )
    kb = compile_pulm_kb(ref, specs_path = specs_path)
    save_kb(kb, output_path, json_indent = None)
    _PULM_KB_CACHE.clear()
    _PULM_ENGINE_CACHE.clear()
    return kb

def load_pulm_kb(path: str | Path = DEFAULT_PULM_KB_PATH) -> dict[str, Any]:
    key = str(Path(path).resolve())
    if key not in _PULM_KB_CACHE:
        _PULM_KB_CACHE[key] = load_kb(path)
    return copy.deepcopy(_PULM_KB_CACHE[key])

def build_pulm_engine(
    *, kb: dict[str, Any] | None = None, path: str | Path = DEFAULT_PULM_KB_PATH, backend: Any = None,
) -> ExpertEngine:
    if exists(kb):
        return ExpertEngine.from_dict(kb, backend = backend)
    bkey = engine_backend_cache_key(backend)
    if bkey == ('postgresql', 'ephemeral'):
        return ExpertEngine.from_dict(load_pulm_kb(path), backend = backend)
    ckey = (str(Path(path).resolve()), bkey)
    if ckey not in _PULM_ENGINE_CACHE:
        _PULM_ENGINE_CACHE[ckey] = ExpertEngine.from_dict(load_pulm_kb(path), backend = backend)
    return _PULM_ENGINE_CACHE[ckey]

def compose_with_pulm(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    pulm_kb: dict[str, Any] | None = None,
    merge_hypotheses: bool = False,
    merge_backward: bool = False,
) -> dict[str, Any]:
    pkb = pulm_kb if exists(pulm_kb) else load_pulm_kb()
    return compose_expert_kbs(
        base_kb, pkb,
        merge_hypotheses = merge_hypotheses,
        merge_backward = merge_backward,
        merge_reactive = True,
    )

def attach_pulm(
    base_kb: dict[str, Any] | str | Path | ExpertEngine,
    *,
    pulm_kb: dict[str, Any] | None = None,
    merge_hypotheses: bool = False,
    merge_backward: bool = False,
    backend: Any = None,
) -> ExpertEngine:
    merged = compose_with_pulm(
        base_kb, pulm_kb = pulm_kb,
        merge_hypotheses = merge_hypotheses,
        merge_backward = merge_backward,
    )
    if isinstance(base_kb, ExpertEngine):
        backend = default(backend, base_kb.backend)
    return ExpertEngine.from_dict(merged, backend = backend)

def assess_pulmonary_function(
    age_years: float,
    sex: str,
    height_cm: float,
    *,
    fev1_l: float | None = None,
    fvc_l: float | None = None,
    post_bd_fev1_l: float | None = None,
    post_bd_fvc_l: float | None = None,
    dlco: float | None = None,
    tlco_si: float | None = None,
    kco_trad: float | None = None,
    kco_si: float | None = None,
    va_l: float | None = None,
    tlc_l: float | None = None,
    frc_l: float | None = None,
    rv_l: float | None = None,
    rv_tlc_pct: float | None = None,
    erv_l: float | None = None,
    ic_l: float | None = None,
    vc_l: float | None = None,
    kb: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full ERS/ATS 2022 + GLI-Global 2022 / GLI-2017 / GLI-2021 PFT evaluation (spirometry, DLCO, static lung volumes)."""
    pkb = kb if exists(kb) else load_pulm_kb()
    tables = pkb['provenance']['gli_tables']

    metrics: dict[str, dict[str, Any]] = {}
    age_f, ht_f = float(age_years), float(height_cm)
    fev1_fvc_obs = (float(fev1_l) / float(fvc_l)) if (exists(fev1_l) and exists(fvc_l) and float(fvc_l) > 0) else None

    for m, obs in (('FEV1', fev1_l), ('FVC', fvc_l), ('FEV1FVC', fev1_fvc_obs)):
        L, M, S = compute_gli_lms(tables['gli_2022'], 'gli_2022', m, sex, age_f, ht_f)
        metrics[m] = evaluate_gli_metric(L, M, S, obs)

    if 5.0 <= age_f <= 85.0:
        for m, obs in (('DLCO', dlco), ('TLCO', tlco_si), ('KCO_trad', kco_trad), ('KCO_SI', kco_si), ('VA', va_l)):
            if exists(obs):
                L, M, S = compute_gli_lms(tables['gli_2017'], 'gli_2017', m, sex, age_f, ht_f)
                metrics[m] = evaluate_gli_metric(L, M, S, obs)

    if 5.0 <= age_f <= 80.0:
        for m, obs in (
            ('TLC', tlc_l), ('FRC', frc_l), ('RV', rv_l), ('RV_TLC', rv_tlc_pct),
            ('ERV', erv_l), ('IC', ic_l), ('VC', vc_l),
        ):
            if exists(obs):
                L, M, S = compute_gli_lms(tables['gli_2021'], 'gli_2021', m, sex, age_f, ht_f)
                metrics[m] = evaluate_gli_metric(L, M, S, obs)

    # ERS/ATS 2022 ventilatory pattern classification
    pattern = 'Reference Values Only'
    severity = 'Not Applicable'
    if 'z_score' in metrics['FEV1FVC'] and 'z_score' in metrics['FEV1'] and 'z_score' in metrics['FVC']:
        obs_low = metrics['FEV1FVC']['below_lln']
        fvc_low = metrics['FVC']['below_lln']
        fev1_low = metrics['FEV1']['below_lln']
        tlc_low = bool(metrics.get('TLC', {}).get('below_lln'))
        if obs_low and tlc_low:
            pattern = 'Mixed Obstructive and Restrictive Defect (FEV1/FVC < LLN and TLC < LLN)'
        elif obs_low:
            pattern = 'Airflow Obstruction (FEV1/FVC < LLN)'
        elif tlc_low:
            pattern = 'Restrictive Ventilatory Defect (TLC < LLN)'
        elif fvc_low or fev1_low:
            pattern = 'Preserved Ratio Impaired Spirometry (PRISm) / Possible Restriction'
        else:
            pattern = 'Normal Spirometry'
        severity = _ers_ats_z_severity(metrics['FEV1']['z_score'])

    # ERS/ATS 2022 Bronchodilator Responsiveness (> 10% of predicted value for FEV1 or FVC)
    bdr: dict[str, Any] | None = None
    if exists(post_bd_fev1_l) and exists(fev1_l):
        d_fev1_pct_pred = 100.0 * (float(post_bd_fev1_l) - float(fev1_l)) / metrics['FEV1']['M']
        d_fvc_pct_pred = (
            100.0 * (float(post_bd_fvc_l) - float(fvc_l)) / metrics['FVC']['M']
            if (exists(post_bd_fvc_l) and exists(fvc_l)) else None
        )
        pos = (d_fev1_pct_pred > 10.0) or (exists(d_fvc_pct_pred) and d_fvc_pct_pred > 10.0)
        bdr = dict(
            positive = pos,
            fev1_change_pct_predicted = round(d_fev1_pct_pred, 2),
            fvc_change_pct_predicted = round(d_fvc_pct_pred, 2) if exists(d_fvc_pct_pred) else None,
            criterion = 'ERS/ATS 2022 (>10% increase relative to predicted value)',
        )

    diffusion_status = None
    if 'DLCO' in metrics:
        diffusion_status = f"Impaired Gas Transfer ({_ers_ats_z_severity(metrics['DLCO']['z_score'])})" if metrics['DLCO']['below_lln'] else 'Normal Gas Transfer'
    elif 'TLCO' in metrics:
        diffusion_status = f"Impaired Gas Transfer ({_ers_ats_z_severity(metrics['TLCO']['z_score'])})" if metrics['TLCO']['below_lln'] else 'Normal Gas Transfer'

    return dict(
        age_years = age_f,
        sex = sex,
        height_cm = ht_f,
        pattern = pattern,
        severity_grade = severity,
        bronchodilator_response = bdr,
        diffusion_status = diffusion_status,
        metrics = metrics,
        citations = [GLI_2022_CITATION, GLI_2017_CITATION, GLI_2021_CITATION, ERS_ATS_2022_CITATION],
    )

def gli_spirometry(
    age_years: float,
    sex: str,
    height_cm: float,
    fev1_l: float,
    fvc_l: float,
    post_bd_fev1_l: float | None = None,
    post_bd_fvc_l: float | None = None,
) -> dict[str, Any]:
    """Tool-ready GLI-Global 2022 race-neutral spirometry calculator (returns dict with score = FEV1 z-score)."""
    res = assess_pulmonary_function(
        age_years, sex, height_cm,
        fev1_l = fev1_l, fvc_l = fvc_l,
        post_bd_fev1_l = post_bd_fev1_l, post_bd_fvc_l = post_bd_fvc_l,
    )
    fev1, fvc, ratio = res['metrics']['FEV1'], res['metrics']['FVC'], res['metrics']['FEV1FVC']
    out: dict[str, Any] = dict(
        score = fev1['z_score'],
        unit = 'z-score (FEV1)',
        interpretation = f"{res['pattern']} — {res['severity_grade']}",
        fev1_predicted_l = fev1['predicted'],
        fev1_lln_l = fev1['lln'],
        fev1_pct_pred = fev1['pct_predicted'],
        fev1_z_score = fev1['z_score'],
        fev1_percentile = fev1['percentile'],
        fvc_predicted_l = fvc['predicted'],
        fvc_lln_l = fvc['lln'],
        fvc_pct_pred = fvc['pct_predicted'],
        fvc_z_score = fvc['z_score'],
        fev1_fvc_ratio = ratio['observed'],
        fev1_fvc_lln = ratio['lln'],
        fev1_fvc_z_score = ratio['z_score'],
    )
    if exists(res['bronchodilator_response']):
        out['bronchodilator_response'] = res['bronchodilator_response']
    return out

def check_pulm_safety(
    drugs: str | Iterable[str] = (),
    *,
    conditions: Iterable[str] = (),
    home_medications: Iterable[str] = (),
    patient_profile: dict[str, Any] | None = None,
    measurements: dict[str, Any] | None = None,
    present: Iterable[str] = (),
    engine: ExpertEngine | None = None,
    backend: Any = None,
) -> dict[str, Any]:
    eng = engine if exists(engine) else build_pulm_engine(backend = backend)
    drug_list = [drugs] if isinstance(drugs, str) else list(drugs)
    rf: list[str] = []
    for d in drug_list:
        sl = slugify_label(d)
        if sl:
            rf.append(f'drug:{sl}')
    for m in home_medications:
        sl = slugify_label(m)
        if sl:
            rf.append(f'home_med:{sl}')
    for c in conditions:
        sl = slugify_label(c)
        if sl:
            rf.append(f'condition:{sl}')

    out = eng.run(
        patient_profile = patient_profile,
        measurements = measurements,
        present = list(present),
        reactive_facts = rf,
    )
    r_out = out.get('reactive') or {}
    alerts = list(r_out.get('alerts') or ())
    dm = r_out.get('derived_measurements') or {}
    avoid = [a for a in alerts if a.startswith('pulm_avoid:')]
    caution = [a for a in alerts if a.startswith('pulm_caution:')]
    ild_suspects = [a for a in alerts if a.startswith('pulm_suspect_ild_culprit:')]
    return dict(
        queried_drugs = [slugify_label(d) for d in drug_list if slugify_label(d)],
        contraindicated = bool(avoid),
        avoid_alerts = avoid,
        caution_alerts = caution,
        ild_suspect_alerts = ild_suspects,
        alerts = alerts,
        gli_fev1_z = dm.get('gli_fev1_z'),
        gli_fvc_z = dm.get('gli_fvc_z'),
        gli_fev1fvc_z = dm.get('gli_fev1fvc_z'),
        gli_fev1_pctile = dm.get('gli_fev1_pctile'),
        curb65_score = int(round(dm.get('curb65_score', 0.0))),
        pf_ratio = dm.get('pf_ratio'),
        outputs = r_out.get('outputs') or {},
        active_rule_provenance = r_out.get('active_rule_provenance') or {},
        hypotheses = out.get('hypotheses'),
    )
