from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
import re
from typing import Any, Callable, Iterable, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import uuid
import weakref

# constants (aligned 1:1 with nim/expert_engine.nim)

CF_CUTOFF = 0.2
CF_REJECT = -0.2
CF_MIN = -1.0
CF_MAX = 1.0
MAX_FORWARD_PASSES = 128
MAX_BACKWARD_DEPTH = 64
MAX_BIND_PASSES = 64
MAX_TMS_STEPS = 256
DIV_EPS = 1e-12
CF_EPS = 1e-6

WORD_BITS = 64
WORD_MASK = 63
DEFAULT_CONTEXT = 'root'
COST_INF = 99
MIN_COST_TIER = 1
MAX_COST_TIER = 5
MIN_WEIGHT_TIER = 0
MAX_WEIGHT_TIER = 5
DEFAULT_PARAM_COST = 1
DEFAULT_FINDING_IMPORT = 2
DEFAULT_FINDING_COST = 1
DEFAULT_PROFILE_EVOKING = 1
DEFAULT_PROFILE_FREQ = 1

DEFAULT_BONUS_CAUSES = 20.0
DEFAULT_BONUS_PREDISPOSES = 10.0
DEFAULT_BONUS_ASSOCIATED = 5.0
DEFAULT_REVERSE_CAUSAL_SCALE = 0.5

DEFAULT_CONCLUDE_MARGIN = 45.0
DEFAULT_MIN_POSITIVE_SCORE = 20.0
DEFAULT_RULE_SCORE_SCALE = 60.0
DEFAULT_MAX_CONCLUSIONS = 6
DEFAULT_OVERLAP_THRESHOLD = 0.6
DEFAULT_COMPETITOR_WINDOW = 45.0

RULE_OUT_MIN_COMPETITORS = 3
MAX_QUESTION_TARGETS = 4
MAX_MEAS_TARGETS = 5
MIN_MEAS_PROFILE_EVOKING = 3
MIN_BACKWARD_EVOKING = 4
DISCRIMINATE_SPLIT_BONUS = 1.5
DISCRIMINATE_SHARED_SCALE = 0.7
DEFAULT_RULE_OUT_EVOKING_WEIGHT = 0.35
COST_PENALTY_SLOPE = 0.35
RULE_COND_BONUS = 45.0
RULE_ANY_COND_BONUS = 35.0
MEAS_RULE_WEIGHT = 30.0

SCORE_ROUND_DIGITS = 2
OUTPUT_ROUND_DIGITS = 3
CF_ROUND_DIGITS = 4

EVOKING_WEIGHTS = (0.0, 1.0, 4.0, 10.0, 20.0, 40.0)
FREQ_ABSENT_PENALTIES = (0.0, -1.0, -4.0, -7.0, -15.0, -30.0)
IMPORT_UNEXPLAINED_PENALTIES = (0.0, -2.0, -6.0, -14.0, -28.0, -46.0)

_IN_CHUNK_SIZE = 450

_BACKWARD_VALID_OPS = frozenset({
    '==', 'eq', '!=', 'ne', '>', 'gt', '>=', 'gte', '<', 'lt', '<=', 'lte', 'in', 'not_in',
})
_HYP_OP_MAP = {
    'present': 'present', 'absent': 'absent', 'not_present': 'not_present', 'neg': 'not_present',
    'gt': 'gt', '>': 'gt', 'gte': 'gte', '>=': 'gte', 'lt': 'lt', '<': 'lt', 'lte': 'lte', '<=': 'lte',
}
_REACTIVE_OP_MAP = {
    **_HYP_OP_MAP, 'absent': 'not_present', 'ncc': 'ncc', 'eq': 'eq', '==': 'eq', 'ne': 'ne', '!=': 'ne',
}
_NUM_OPS = frozenset({'gt', 'gte', 'lt', 'lte'})
_MATH_OP_MAP = {
    'linear': 'linear', 'add': 'add', '+': 'add', 'sub': 'sub', '-': 'sub',
    'mul': 'mul', '*': 'mul', 'div': 'div', '/': 'div', 'ratio': 'div',
    'pow': 'pow', '**': 'pow', '^': 'pow', 'min': 'min', 'max': 'max', 'clamp': 'clamp',
    'coalesce': 'coalesce', 'first': 'coalesce',
    'ln': 'ln', 'log': 'ln', 'log10': 'log10', 'exp': 'exp', 'sqrt': 'sqrt', 'abs': 'abs',
    'floor': 'floor', 'ceil': 'ceil', 'round': 'round',
    'norm_cdf': 'norm_cdf', 'normal_cdf': 'norm_cdf', 'phi': 'norm_cdf',
    'interp1d': 'interp1d', 'interp': 'interp1d', 'spline': 'interp1d',
    'fact_agg': 'fact_agg', 'agg': 'fact_agg',
    'piecewise': 'piecewise', 'step': 'piecewise',
}
_PIECEWISE_OP_MAP = {
    'lt': 'lt', '<': 'lt', 'lte': 'lte', '<=': 'lte', 'gt': 'gt', '>': 'gt',
    'gte': 'gte', '>=': 'gte', 'eq': 'eq', '==': 'eq', 'else': 'else', 'default': 'else',
}

# helpers

def exists(val: Any) -> bool:
    return val is not None

def default(val: Any, d: Any) -> Any:
    return val if exists(val) else d

def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))

def is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))

def finite_float(val: Any, label: str) -> float:
    if not is_finite(val):
        raise ValueError(f'expected finite numeric value for {label}, got {val!r}')
    return float(val)

def opt_float(node: dict[str, Any], key: str, fallback: float, label: str) -> float:
    val = node.get(key)
    return finite_float(val, label) if exists(val) else fallback

def opt_first_float(node: dict[str, Any], keys: Sequence[str], fallback: float, label: str) -> float:
    for k in keys:
        if exists(node.get(k)):
            return finite_float(node[k], f'{label}.{k}')
    return fallback

def opt_clamped_int(node: dict[str, Any], key: str, fallback: int, lo: int, hi: int) -> int:
    val = node.get(key)
    iv = int(val) if exists(val) and not isinstance(val, bool) else fallback
    return max(lo, min(hi, iv))

def combine_cf(cf1: float, cf2: float) -> float:
    if not (math.isfinite(cf1) and math.isfinite(cf2)):
        raise ValueError('non-finite certainty factor')
    if cf1 == 0.0:
        return clamp(cf2, CF_MIN, CF_MAX)
    if cf2 == 0.0:
        return clamp(cf1, CF_MIN, CF_MAX)
    if cf1 > 0.0 and cf2 > 0.0:
        out = cf1 + cf2 * (1.0 - cf1)
    elif cf1 < 0.0 and cf2 < 0.0:
        out = cf1 + cf2 * (1.0 + cf1)
    else:
        denom = 1.0 - min(abs(cf1), abs(cf2))
        out = 0.0 if denom <= DIV_EPS else (cf1 + cf2) / denom
    return clamp(out, CF_MIN, CF_MAX)

def round_half_away(x: float) -> float:
    return float(math.floor(x + 0.5) if x >= 0.0 else math.ceil(x - 0.5))

def num_cmp(op: str, a: float, b: float) -> bool:
    if op in ('gt', '>'):
        return a > b
    if op in ('gte', '>='):
        return a >= b
    if op in ('lt', '<'):
        return a < b
    if op in ('lte', '<='):
        return a <= b
    if op in ('eq', '=='):
        return abs(a - b) <= DIV_EPS
    return False

def json_as_str(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, bool):
        return 'true' if val else 'false'
    return json.dumps(val)

def iter_keyed(container: Any):
    if isinstance(container, dict):
        for k, v in container.items():
            yield (str(v.get('id', k)), v) if isinstance(v, dict) else (str(k), {})
    elif isinstance(container, list):
        for v in container:
            yield str(v['id']), v

def parse_provenance(node: dict[str, Any]) -> tuple[str, str]:
    citation, quote = str(node.get('citation') or ''), str(node.get('quote') or '')
    src = node.get('source')
    if isinstance(src, dict):
        quote = quote or str(src.get('quote') or '')
        if not citation:
            g, s = str(src.get('guideline') or ''), str(src.get('section') or '')
            citation = str(src.get('citation') or '') or (f'{g} {s}'.strip() if (g or s) else '')
    return citation, quote

def canonical_fingerprint(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys = True, separators = (',', ':')).encode('utf-8')).hexdigest()

# polymorphic static fact & pattern-rule helpers (aligned 1:1 with nim/expert_engine.nim)

_TPL_VAR_RE = re.compile(r'\{([A-Za-z_][A-Za-z0-9_]*)\}')
_VAR_SLOT_RE = re.compile(r'^\{([A-Za-z_][A-Za-z0-9_]*)\}$')

def _split_atom(key: str) -> tuple[str, str, str, str]:
    p = str(key).split(':', 3)
    return (p[0], p[1] if len(p) > 1 else '', p[2] if len(p) > 2 else '', p[3] if len(p) > 3 else '')

def _var_slot(s: str) -> str | None:
    m = _VAR_SLOT_RE.match(s)
    return m.group(1) if exists(m) else None

def _has_vars(s: str) -> bool:
    return '{' in s and exists(_TPL_VAR_RE.search(s))

def _tpl_vars(s: str) -> list[str]:
    return _TPL_VAR_RE.findall(s) if '{' in s else []

def _render_tpl(s: str, env: dict[str, str]) -> str:
    return _TPL_VAR_RE.sub(lambda m: env.get(m.group(1), m.group(0)), s) if '{' in s else s

def _pack_ground_active(handle: int, rec: dict[str, Any], rule_idx: int | None = None) -> tuple[Any, ...]:
    ri = rec['rule_idx'] if not exists(rule_idx) else rule_idx
    return (
        handle, str(rec['ground_id']), int(ri), str(rec.get('rule_id') or ''),
        int(rec.get('salience', 0)), json.dumps(rec.get('asserted') or {}),
        json.dumps(rec.get('alerts') or []), json.dumps(rec.get('outputs') or []),
        str(rec.get('citation') or ''), str(rec.get('quote') or ''),
    )

def _reconcile_fact_winner(
    fk: str,
    just_map: dict[str, list[tuple[int, int, str]]],
    ground_just: dict[str, list[tuple[str, int, str]]],
) -> tuple[bool, str, int, int]:
    cands = [((-sal, 0, ri, ''), fv, ri, sal) for ri, sal, fv in just_map.get(fk, ())]
    cands.extend(((-sal, 1, 0, gid), fv, -1, sal) for gid, sal, fv in ground_just.get(fk, ()))
    if not cands:
        return False, '', -1, 0
    _, fv, ri, sal = min(cands, key = lambda c: c[0])
    return True, fv, ri, sal

def _parse_kb_facts(raw_facts: Iterable[Any]) -> list[tuple[str, str, str, str, str, str, str, str]]:
    dedup: dict[str, tuple[str, str, str, str, str, str, str, str]] = {}
    for item in raw_facts:
        if isinstance(item, str):
            fact_key, fact_val, citation, quote = item, 'true', '', ''
        elif isinstance(item, dict):
            fact_key = str(item['key'])
            fact_val = json_as_str(item['value']) if exists(item.get('value')) else 'true'
            citation, quote = parse_provenance(item)
        else:
            raise ValueError('reactive static fact entry must be a string or object')
        prev = dedup.get(fact_key)
        if exists(prev):
            citation, quote = citation or prev[6], quote or prev[7]
        dedup[fact_key] = (*_split_atom(fact_key), fact_key, fact_val, citation, quote)
    return list(dedup.values())

def _build_pattern_meta(
    ri: int, rid: str, rname: str, sal: int, cite: str, qt: str,
    parsed_all: Sequence[tuple[str, str, str, float | None, list[str]]],
    parsed_any: Sequence[Any], r_asserts: Sequence[tuple[str, str]], r_alerts: list[str],
    r_outputs: Sequence[tuple[str, str, str, str]] = (),
) -> dict[str, Any]:
    if parsed_any or any(op == 'ncc' for op, *_ in parsed_all):
        raise ValueError(f"pattern rule '{rid}' does not support any_conditions or ncc")

    pos_c, neg_c, ne_c, meas_c = [], [], [], []
    buckets = dict(present = pos_c, eq = pos_c, not_present = neg_c, ne = ne_c)
    bound: set[str] = set()

    for op, key, sval, nval, _ in parsed_all:
        slots = list(_split_atom(key))
        if op in ('present', 'eq', 'not_present') and _has_vars(slots[0]):
            raise ValueError(f"pattern rule '{rid}' predicate cannot contain variables: {key}")
        if op in ('present', 'eq'):
            for s in slots[1:]:
                vn = _var_slot(s)
                if exists(vn):
                    if vn != '_':
                        bound.add(vn)
                elif _has_vars(s):
                    raise ValueError(f"pattern rule '{rid}' variable must occupy a full ':' segment: {key}")
            vn = _var_slot(sval)
            if exists(vn) and vn != '_':
                bound.add(vn)
        buckets.get(op, meas_c).append(dict(op = op, slots = slots, key = key, str_val = sval, num_val = nval))

    if not pos_c:
        raise ValueError(f"pattern rule '{rid}' requires at least one positive condition")

    def _check_bound(s: str, allow_wild: bool = False):
        for v in _tpl_vars(s):
            if v == '_' and not allow_wild:
                raise ValueError(f"pattern rule '{rid}' wildcard '{{_}}' not allowed in: {s}")
            if v != '_' and v not in bound:
                raise ValueError(f"unsafe pattern variable '{v}' in rule '{rid}'")

    for c in neg_c:
        _check_bound(c['key'], allow_wild = True)
        _check_bound(c['str_val'])
    for s in (
        *(c['key'] for c in (*ne_c, *meas_c)),
        *(c['str_val'] for c in (*ne_c, *meas_c)),
        *(x for pair in r_asserts for x in pair),
        *r_alerts,
        *(x for tup in r_outputs for x in tup),
    ):
        _check_bound(s)

    return dict(
        rule_idx = ri, rule_id = rid, name = rname, salience = sal,
        pos_conds = pos_c, neg_conds = neg_c, ne_conds = ne_c, meas_conds = meas_c,
        asserts = [[fk, fv] for fk, fv in r_asserts], alerts = r_alerts,
        outputs = [dict(name = nm, from_bind = fb, unit = un, value = sv) for nm, fb, un, sv in r_outputs],
        vars = sorted(bound), citation = cite, quote = qt,
    )

def _stratify_pattern_rules(pms: list[dict[str, Any]]) -> list[int]:
    if not pms:
        return []
    preds: set[str] = set()
    edges: list[tuple[str, str, int, str]] = []
    rule_heads: list[list[str]] = []
    for pm in pms:
        rid = pm['rule_id']
        heads = list(dict.fromkeys(_split_atom(fk)[0] for fk, _ in pm['asserts'])) or [f"__rule_{pm['rule_idx']}"]
        rule_heads.append(heads)
        preds.update(heads)
        for h in heads[1:]:
            edges.append((heads[0], h, 0, rid))
            edges.append((h, heads[0], 0, rid))
        for w, clist in ((0, pm['pos_conds']), (1, pm['neg_conds'])):
            for c in clist:
                preds.add(c['slots'][0])
                edges.extend((c['slots'][0], h, w, rid) for h in heads)

    # bellman-ford longest-path stratification (weight 1 on negated edges)
    stratum = {p: 0 for p in preds}
    for _ in range(max(1, len(preds))):
        changed = False
        for src, dst, w, _ in edges:
            if stratum[src] + w > stratum[dst]:
                stratum[dst] = stratum[src] + w
                changed = True
        if not changed:
            break
    for src, dst, w, rid in edges:
        if stratum[src] + w > stratum[dst]:
            raise ValueError(f"unstratifiable negation cycle involving rule '{rid}'")
    return [max((stratum[h] for h in heads), default = 0) for heads in rule_heads]

_QMARK_CACHE: dict[int, str] = {}

def qmarks(n: int) -> str:
    s = _QMARK_CACHE.get(n)
    if not exists(s):
        s = ', '.join(['?'] * n)
        if len(_QMARK_CACHE) < 1024:
            _QMARK_CACHE[n] = s
    return s

# sql dialect & db-api 2.0 adapter layer

@dataclass(frozen = True)
class SQLDialect:
    name: str
    paramstyle: str = 'format'
    supports_on_conflict: bool = True
    supports_recursive_cte: bool = True
    int_type: str = 'INTEGER'
    float_type: str = 'DOUBLE PRECISION'
    text_type: str = 'TEXT'

POSTGRES_DIALECT = SQLDialect(name = 'postgresql', paramstyle = 'format', float_type = 'DOUBLE PRECISION')

_PG_IDENT_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')

def _validate_pg_ident(name: str, label: str = 'schema') -> str:
    s = str(name).strip()
    if not _PG_IDENT_RE.match(s):
        raise ValueError(f'invalid PostgreSQL {label} identifier: {name!r}')
    return s

def _split_pg_dsn_schema(dsn: str, schema: str | None = None) -> tuple[str, str | None]:
    raw = str(dsn).strip()
    if raw.startswith(('postgresql://', 'postgres://')):
        parts = urlsplit(raw)
        qitems = parse_qsl(parts.query, keep_blank_values = True)
        kept: list[tuple[str, str]] = []
        uri_schema: str | None = None
        for k, v in qitems:
            if k.lower() == 'schema' and v:
                uri_schema = v
            else:
                kept.append((k, v))
        if exists(uri_schema):
            q = urlencode(kept)
            raw = f'{parts.scheme}://{parts.netloc}{parts.path}' + (f'?{q}' if q else '') + (f'#{parts.fragment}' if parts.fragment else '')
            if not exists(schema):
                schema = uri_schema
    return raw, schema

def _translate_qmark_sql(sql: str, paramstyle: str) -> str:
    if paramstyle == 'qmark':
        return sql
    is_pct = paramstyle in ('format', 'pyformat')
    token = '%s' if is_pct else '?'
    out, in_single, i, n = [], False, 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            out.append(ch)
            if in_single and i + 1 < n and sql[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            in_single = not in_single
        elif ch == '%' and is_pct:
            out.append('%%')
        elif ch == '?' and not in_single:
            out.append(token)
        else:
            out.append(ch)
        i += 1
    return ''.join(out)

class RDBMSAdapter:
    """Minimal portable SQL adapter interface; subclass or wrap any DB-API 2.0 driver via DBAPIAdapter."""

    def __init__(self, dialect: SQLDialect = POSTGRES_DIALECT):
        self.dialect = dialect
        self._tx_depth = 0
        self._sp_counter = 0
        self._sql_cache: dict[str, str] = {}

    def connect(self) -> Any:
        raise NotImplementedError

    def close(self):
        raise NotImplementedError

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def cache_key(self) -> tuple[Any, ...]:
        return (self.dialect.name, id(self))

    def prepare_sql(self, sql: str) -> str:
        if self.dialect.paramstyle == 'qmark':
            return sql
        cached = self._sql_cache.get(sql)
        if not exists(cached):
            cached = _translate_qmark_sql(sql, self.dialect.paramstyle)
            if len(self._sql_cache) < 4096:
                self._sql_cache[sql] = cached
        return cached

    def execute(self, sql: str, params: Sequence[Any] = ()):
        cur = self.connect().cursor()
        cur.execute(self.prepare_sql(sql), tuple(params))
        return cur

    def executemany(self, sql: str, rows: Iterable[Sequence[Any]]):
        batch = rows if isinstance(rows, (list, tuple)) else list(rows)
        if batch:
            cur = self.connect().cursor()
            try:
                cur.executemany(self.prepare_sql(sql), batch)
            finally:
                cur.close()

    def bulk_insert(self, table: str, cols: str, rows: Iterable[Sequence[Any]]):
        batch = rows if isinstance(rows, (list, tuple)) else list(rows)
        if not batch:
            return
        ncols = cols.count(',') + 1
        self.executemany(f'INSERT INTO {table} ({cols}) VALUES ({qmarks(ncols)})', batch)

    def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        cur = self.execute(sql, params)
        try:
            rows = cur.fetchall()
        finally:
            cur.close()
        return list(rows)

    def fetchone(self, sql: str, params: Sequence[Any] = ()) -> tuple[Any, ...] | None:
        cur = self.execute(sql, params)
        try:
            row = cur.fetchone()
        finally:
            cur.close()
        return row

    def execute_ddl(self, statements: Sequence[str]):
        with self.transaction():
            for stmt in statements:
                if stmt.strip():
                    cur = self.execute(stmt.strip())
                    cur.close()

    def upsert_sql(
        self, table: str, cols: Sequence[str], conflict_cols: Sequence[str], update_cols: Sequence[str],
    ) -> str:
        col_list, ph, conflict = ', '.join(cols), qmarks(len(cols)), ', '.join(conflict_cols)
        if update_cols:
            updates = ', '.join(f'{c} = excluded.{c}' for c in update_cols)
            return f'INSERT INTO {table} ({col_list}) VALUES ({ph}) ON CONFLICT ({conflict}) DO UPDATE SET {updates}'
        return f'INSERT INTO {table} ({col_list}) VALUES ({ph}) ON CONFLICT ({conflict}) DO NOTHING'

    @contextmanager
    def transaction(self):
        conn = self.connect()
        if self._tx_depth == 0:
            self._tx_depth += 1
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                self._tx_depth -= 1
            return

        self._sp_counter += 1
        sp = f'sp_es_{self._sp_counter}'
        self._tx_depth += 1
        cur = conn.cursor()
        cur.execute(f'SAVEPOINT {sp}')
        try:
            yield conn
            cur.execute(f'RELEASE SAVEPOINT {sp}')
        except Exception:
            cur.execute(f'ROLLBACK TO SAVEPOINT {sp}')
            cur.execute(f'RELEASE SAVEPOINT {sp}')
            raise
        finally:
            cur.close()
            self._tx_depth -= 1

class DBAPIAdapter(RDBMSAdapter):
    """Generic PEP 249 DB-API 2.0 adapter supporting PostgreSQL or custom DB-API connections."""

    def __init__(
        self,
        connection_or_factory: Any,
        *,
        dialect: SQLDialect = POSTGRES_DIALECT,
        owns_connection: bool | None = None,
        identifier: str | None = None,
    ):
        super().__init__(dialect = dialect)
        is_conn = hasattr(connection_or_factory, 'cursor') and callable(connection_or_factory.cursor)
        is_factory = (not is_conn) and callable(connection_or_factory)
        self._factory: Callable[[], Any] | None = connection_or_factory if is_factory else None
        self._conn: Any = None if is_factory else connection_or_factory
        self._owns_connection = is_factory if not exists(owns_connection) else bool(owns_connection)
        self._identifier = identifier

    def connect(self) -> Any:
        if not exists(self._conn):
            if not exists(self._factory):
                raise RuntimeError('RDBMS adapter connection is closed and has no factory')
            self._conn = self._factory()
        return self._conn

    def close(self):
        if exists(self._conn) and self._owns_connection:
            self._conn.close()
            self._conn = None

    def cache_key(self) -> tuple[Any, ...]:
        return (self.dialect.name, self._identifier if exists(self._identifier) else id(self))

def _import_pg_driver() -> tuple[Any, str]:
    try:
        import psycopg
        return psycopg, 'psycopg'
    except ImportError:
        try:
            import psycopg2
            return psycopg2, 'psycopg2'
        except ImportError as exc:
            raise ImportError(
                'PostgreSQL backend requires psycopg (v3) or psycopg2. '
                'Install via: pip install "psycopg[binary]>=3.1"'
            ) from exc

def _cleanup_ephemeral_pg_schema(dsn: str, schema: str, state: list[bool]):
    if state[0]:
        return
    state[0] = True
    try:
        drv, name = _import_pg_driver()
        conn = drv.connect(dsn, autocommit = True) if name == 'psycopg' else drv.connect(dsn)
        try:
            if name == 'psycopg2':
                conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        finally:
            conn.close()
    except Exception:
        pass

class PostgreSQLAdapter(DBAPIAdapter):
    """Native PostgreSQL adapter (psycopg 3 / psycopg2) with COPY bulk loading and schema isolation."""

    def __init__(
        self,
        dsn: str | None = None,
        *,
        schema: str | None = None,
        ephemeral: bool = False,
        connection: Any = None,
    ):
        raw_dsn = dsn if exists(dsn) else (
            os.environ.get('CLINICAL_EXPERT_PG_DSN')
            or os.environ.get('DATABASE_URL')
            or 'dbname=postgres'
        )
        clean_dsn, parsed_schema = _split_pg_dsn_schema(raw_dsn, schema)
        self.dsn = clean_dsn
        self.ephemeral = bool(ephemeral)
        if self.ephemeral and not exists(parsed_schema):
            parsed_schema = f'es_tmp_{uuid.uuid4().hex[:12]}'
        self.schema: str | None = _validate_pg_ident(parsed_schema) if exists(parsed_schema) else None
        self._driver: str = ''
        self._cleaned_up: list[bool] = [False]
        ident = f'{self.dsn}#{self.schema or "public"}'

        if exists(connection):
            self._driver = 'psycopg' if type(connection).__module__.startswith('psycopg.') or type(connection).__module__ == 'psycopg' else 'psycopg2'
            super().__init__(connection, dialect = POSTGRES_DIALECT, owns_connection = False, identifier = ident)
            self._configure(connection, own = False)
            return

        def _make_conn():
            drv, name = _import_pg_driver()
            self._driver = name
            conn = drv.connect(self.dsn, autocommit = True) if name == 'psycopg' else drv.connect(self.dsn)
            self._configure(conn, own = True)
            return conn

        super().__init__(_make_conn, dialect = POSTGRES_DIALECT, owns_connection = True, identifier = ident)
        if self.ephemeral and exists(self.schema):
            weakref.finalize(self, _cleanup_ephemeral_pg_schema, self.dsn, self.schema, self._cleaned_up)

    def _configure(self, conn: Any, *, own: bool):
        if own and self._driver == 'psycopg2':
            conn.autocommit = True
        if own and self.ephemeral:
            cur = conn.cursor()
            try:
                cur.execute('SET synchronous_commit = off')
            finally:
                cur.close()
        if exists(self.schema):
            cur = conn.cursor()
            try:
                cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"')
                cur.execute(f'SET search_path TO "{self.schema}", public')
            finally:
                cur.close()
            if not own and not getattr(conn, 'autocommit', False):
                conn.commit()

    def bulk_insert(self, table: str, cols: str, rows: Iterable[Sequence[Any]]):
        batch = rows if isinstance(rows, (list, tuple)) else list(rows)
        if not batch:
            return
        conn = self.connect()
        if len(batch) >= 32 and self._driver == 'psycopg':
            with conn.cursor() as cur:
                with cur.copy(f'COPY {table} ({cols}) FROM STDIN') as copy:
                    for row in batch:
                        copy.write_row(row)
            return
        super().bulk_insert(table, cols, batch)

    def drop_schema(self):
        """Drop this adapter's dedicated PostgreSQL schema (CASCADE)."""
        if not exists(self.schema) or self._cleaned_up[0]:
            return
        self._cleaned_up[0] = True
        if exists(self._conn):
            try:
                if not getattr(self._conn, 'autocommit', False):
                    self._conn.rollback()
                with self._conn.cursor() as cur:
                    cur.execute(f'DROP SCHEMA IF EXISTS "{self.schema}" CASCADE')
                if not getattr(self._conn, 'autocommit', False):
                    self._conn.commit()
                return
            except Exception:
                pass
        _cleanup_ephemeral_pg_schema(self.dsn, self.schema, [False])

    def close(self):
        if self.ephemeral and exists(self.schema):
            self.drop_schema()
        super().close()

    @contextmanager
    def transaction(self):
        conn = self.connect()
        manual = bool(getattr(conn, 'autocommit', False))
        if self._tx_depth == 0:
            self._tx_depth += 1
            if manual:
                cur = conn.cursor()
                cur.execute('BEGIN')
                cur.close()
            try:
                yield conn
                if manual:
                    cur = conn.cursor()
                    cur.execute('COMMIT')
                    cur.close()
                else:
                    conn.commit()
            except Exception:
                if manual:
                    cur = conn.cursor()
                    cur.execute('ROLLBACK')
                    cur.close()
                else:
                    conn.rollback()
                raise
            finally:
                self._tx_depth -= 1
            return

        self._sp_counter += 1
        sp = f'sp_es_{self._sp_counter}'
        self._tx_depth += 1
        cur = conn.cursor()
        cur.execute(f'SAVEPOINT {sp}')
        try:
            yield conn
            cur.execute(f'RELEASE SAVEPOINT {sp}')
        except Exception:
            cur.execute(f'ROLLBACK TO SAVEPOINT {sp}')
            cur.execute(f'RELEASE SAVEPOINT {sp}')
            raise
        finally:
            cur.close()
            self._tx_depth -= 1

    def cache_key(self) -> tuple[Any, ...]:
        return ('postgresql', self.dsn, self.schema or 'public', id(self))

# math expressions (aligned 1:1 with nim/expert_engine.nim)

_UNARY_MATH: dict[str, Callable[[float], float]] = dict(
    ln = math.log, log10 = math.log10, exp = math.exp, sqrt = math.sqrt,
    abs = abs, floor = lambda x: float(math.floor(x)), ceil = lambda x: float(math.ceil(x)),
    round = round_half_away, norm_cdf = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0))),
)

def _parse_operand(raw: Any, label: str) -> dict[str, Any]:
    if is_finite(raw):
        return dict(is_const = True, const_val = float(raw), var_name = '')
    if isinstance(raw, str):
        return dict(is_const = False, const_val = 0.0, var_name = raw)
    if isinstance(raw, dict):
        for k in ('const', 'value', 'var'):
            if exists(raw.get(k)):
                if k == 'var':
                    return dict(is_const = False, const_val = 0.0, var_name = str(raw[k]))
                return dict(is_const = True, const_val = finite_float(raw[k], label), var_name = '')
    raise ValueError(f'invalid math operand for {label}')

def _parse_req_operand(node: dict[str, Any], keys: Sequence[str], label: str) -> dict[str, Any]:
    for k in keys:
        if exists(node.get(k)):
            return _parse_operand(node[k], f'{label}.{k}')
    raise ValueError(f'{label} missing {"/".join(keys)}')

def _parse_math_expr(
    node: dict[str, Any], primary_key: str, fallback_key: str, default_op: str, label: str,
) -> dict[str, Any]:
    op_raw = node.get(primary_key) if isinstance(node.get(primary_key), str) else (
        node.get(fallback_key) if isinstance(node.get(fallback_key), str) else default_op
    )
    op = _MATH_OP_MAP.get(str(op_raw).lower())
    if not exists(op):
        raise ValueError(f'unknown math op {op_raw!r} in {label}')

    expr: dict[str, Any] = dict(
        op = op,
        offset = opt_first_float(node, ('offset', 'intercept', 'bias', 'const'), 0.0, label),
        scale = opt_float(node, 'scale', 1.0, f'{label}.scale'),
        arg_offset = opt_float(node, 'arg_offset', 0.0, f'{label}.arg_offset'),
        terms = [], operands = [], has_lo = False, lo = None, has_hi = False, hi = None, cases = [],
        knots = [], fact_prefix = '', agg_kind = 'sum', has_default = False, default_val = 0.0,
        omit_if_empty = False,
    )
    unary_keys = ('var', 'arg', 'input', 'left')

    if op == 'linear':
        expr['terms'] = [
            dict(var_name = str(t['var']), coef = opt_first_float(t, ('coef', 'weight', 'factor'), 1.0, f"{label}.{t['var']}"))
            for t in (node.get('terms') or ())
        ]
        if not expr['terms']:
            raise ValueError(f'{label} linear expression missing "terms"')
    elif op in ('div', 'sub', 'pow'):
        pairs = dict(div = (('numerator', 'left'), ('denominator', 'right')),
                     sub = (('left',), ('right',)),
                     pow = (('base', 'left'), ('exponent', 'right')))
        lk, rk = pairs[op]
        expr['operands'] = [_parse_req_operand(node, lk, label), _parse_req_operand(node, rk, label)]
    elif op in ('add', 'mul', 'min', 'max', 'coalesce'):
        raw_vars = node.get('vars')
        if isinstance(raw_vars, list) and raw_vars:
            expr['operands'] = [_parse_operand(v, f'{label}.vars[{i}]') for i, v in enumerate(raw_vars)]
        elif 'left' in node and 'right' in node:
            expr['operands'] = [_parse_operand(node['left'], f'{label}.left'), _parse_operand(node['right'], f'{label}.right')]
        else:
            raise ValueError(f'{label} {op_raw} missing "vars" or ("left", "right")')
    elif op == 'clamp':
        expr['operands'] = [_parse_req_operand(node, unary_keys, label)]
        for field, flag, keys in (('lo', 'has_lo', ('lo', 'min')), ('hi', 'has_hi', ('hi', 'max'))):
            for k in keys:
                if exists(node.get(k)):
                    expr[flag], expr[field] = True, _parse_operand(node[k], f'{label}.{k}')
                    break
        if not expr['has_lo'] and not expr['has_hi']:
            raise ValueError(f'{label} clamp requires "lo" or "hi"')
    elif op == 'interp1d':
        expr['operands'] = [_parse_req_operand(node, unary_keys, label)]
        raw_knots = node.get('knots')
        if not isinstance(raw_knots, list) or not raw_knots:
            raise ValueError(f'{label} interp1d missing non-empty "knots"')
        knots: list[list[float]] = []
        for i, pt in enumerate(raw_knots):
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                raise ValueError(f'{label}.knots[{i}] must be [x, y]')
            kx = finite_float(pt[0], f'{label}.knots[{i}][0]')
            ky = finite_float(pt[1], f'{label}.knots[{i}][1]')
            if i > 0 and kx <= knots[-1][0]:
                raise ValueError(f'{label} interp1d knots must have strictly increasing x')
            knots.append([kx, ky])
        expr['knots'] = knots
    elif op == 'fact_agg':
        pfx = node.get('prefix')
        if not isinstance(pfx, str) or not pfx:
            raise ValueError(f'{label} fact_agg missing non-empty "prefix"')
        expr['fact_prefix'] = pfx
        agg_raw = str(node.get('agg', 'sum')).lower()
        if agg_raw not in ('sum', 'count', 'max', 'min'):
            raise ValueError(f"{label} fact_agg unknown agg '{agg_raw}'")
        expr['agg_kind'] = agg_raw
        if exists(node.get('default')):
            expr['has_default'] = True
            expr['default_val'] = finite_float(node['default'], f'{label}.default')
        expr['omit_if_empty'] = bool(node.get('omit_if_empty', False))
    elif op == 'piecewise':
        expr['operands'] = [_parse_req_operand(node, unary_keys, label)]
        raw_cases = node.get('cases')
        if not isinstance(raw_cases, list) or not raw_cases:
            raise ValueError(f'{label} piecewise missing non-empty "cases"')
        for i, c in enumerate(raw_cases):
            cl = f'{label}.cases[{i}]'
            cop_raw = str(c.get('op', 'else')).lower() if isinstance(c.get('op'), str) else 'else'
            cop = _PIECEWISE_OP_MAP.get(cop_raw)
            if not exists(cop):
                raise ValueError(f'unknown piecewise op {cop_raw!r} in {cl}')
            thr = 0.0
            if cop != 'else':
                tk = next((k for k in ('threshold', 'value') if exists(c.get(k))), None)
                if not exists(tk):
                    raise ValueError(f'{cl} missing "value" or "threshold"')
                thr = finite_float(c[tk], f'{cl}.{tk}')
            rkeys = ('result', 'then', 'output', 'default', 'else') if cop == 'else' else ('result', 'then', 'output')
            expr['cases'].append(dict(cmp = cop, threshold = thr, res_op = _parse_req_operand(c, rkeys, cl)))
        if exists(node.get('default')):
            expr['cases'].append(dict(cmp = 'else', threshold = 0.0, res_op = _parse_operand(node['default'], f'{label}.default')))
    else:
        expr['operands'] = [_parse_req_operand(node, unary_keys, label)]
    return expr

def _math_expr_deps(expr: dict[str, Any]) -> list[str]:
    candidates = [
        *(t['var_name'] for t in expr['terms']),
        *(o['var_name'] for o in expr['operands'] if not o['is_const']),
        *([expr['lo']['var_name']] if expr['has_lo'] and not expr['lo']['is_const'] else ()),
        *([expr['hi']['var_name']] if expr['has_hi'] and not expr['hi']['is_const'] else ()),
        *(c['res_op']['var_name'] for c in expr['cases'] if not c['res_op']['is_const']),
    ]
    return list(dict.fromkeys(v for v in candidates if v))

def _eval_math_expr(
    expr: dict[str, Any], lookup: Callable[[str], tuple[bool, float, int]],
) -> tuple[bool, float, int]:
    dep_hop = 0

    def _resolve(opd: dict[str, Any]) -> tuple[bool, float]:
        nonlocal dep_hop
        if opd['is_const']:
            return True, float(opd['const_val'])
        ok, v, h = lookup(opd['var_name'])
        if ok:
            dep_hop = max(dep_hop, h)
        return ok, v

    op, offset, scale = expr['op'], float(expr['offset']), float(expr['scale'])

    if op == 'linear':
        if not expr['terms']:
            return False, 0.0, 0
        total = 0.0
        for t in expr['terms']:
            ok, v, h = lookup(t['var_name'])
            if not ok:
                return False, 0.0, 0
            total += float(t['coef']) * v
            dep_hop = max(dep_hop, h)
        val = scale * total + offset
    elif op in ('add', 'mul', 'min', 'max'):
        vals: list[float] = []
        for opd in expr['operands']:
            ok, v = _resolve(opd)
            if not ok:
                return False, 0.0, 0
            vals.append(v)
        if op == 'add':
            val = offset + sum(vals)
        elif op == 'mul':
            val = scale
            for v in vals:
                val *= v
            val += offset
        else:
            val = min(vals) if op == 'min' else max(vals)
    elif op in ('sub', 'div', 'pow'):
        (ok_a, a), (ok_b, b) = _resolve(expr['operands'][0]), _resolve(expr['operands'][1])
        if not (ok_a and ok_b):
            return False, 0.0, 0
        if op == 'sub':
            val = scale * (a - b) + offset
        elif op == 'div':
            if abs(b) <= DIV_EPS:
                return False, 0.0, 0
            val = scale * (a / b) + offset
        else:
            if (a < 0.0 and abs(b - round_half_away(b)) > DIV_EPS) or (a == 0.0 and b <= 0.0):
                return False, 0.0, 0
            val = scale * math.pow(a, b) + offset
    elif op == 'clamp':
        ok, val = _resolve(expr['operands'][0])
        if not ok:
            return False, 0.0, 0
        if expr['has_lo']:
            ok_lo, lo_v = _resolve(expr['lo'])
            if not ok_lo:
                return False, 0.0, 0
            val = max(val, lo_v)
        if expr['has_hi']:
            ok_hi, hi_v = _resolve(expr['hi'])
            if not ok_hi:
                return False, 0.0, 0
            val = min(val, hi_v)
    elif op == 'coalesce':
        for opd in expr['operands']:
            ok, v = _resolve(opd)
            if ok:
                val = scale * v + offset
                break
        else:
            return False, 0.0, 0
    elif op == 'interp1d':
        ok, raw_x = _resolve(expr['operands'][0])
        if not ok:
            return False, 0.0, 0
        x = raw_x + float(expr['arg_offset'])
        ks = expr['knots']
        if len(ks) == 1 or x <= ks[0][0]:
            raw_y = float(ks[0][1])
        elif x >= ks[-1][0]:
            raw_y = float(ks[-1][1])
        else:
            lo, hi = 0, len(ks) - 1
            while hi - lo > 1:
                mid = (lo + hi) >> 1
                if ks[mid][0] <= x:
                    lo = mid
                else:
                    hi = mid
            frac = (x - ks[lo][0]) / (ks[hi][0] - ks[lo][0])
            raw_y = float(ks[lo][1]) + frac * (float(ks[hi][1]) - float(ks[lo][1]))
        val = scale * raw_y + offset
    elif op == 'fact_agg':
        return False, 0.0, 0
    elif op == 'piecewise':
        ok, x = _resolve(expr['operands'][0])
        if not ok:
            return False, 0.0, 0
        for item in expr['cases']:
            if item['cmp'] == 'else' or num_cmp(item['cmp'], x, float(item['threshold'])):
                ok_r, val = _resolve(item['res_op'])
                if not ok_r:
                    return False, 0.0, 0
                break
        else:
            return False, 0.0, 0
    else:
        fn = _UNARY_MATH.get(op)
        ok, raw_x = _resolve(expr['operands'][0])
        if not (exists(fn) and ok):
            return False, 0.0, 0
        x = raw_x + float(expr['arg_offset'])
        if (op in ('ln', 'log10') and x <= 0.0) or (op == 'sqrt' and x < 0.0):
            return False, 0.0, 0
        val = scale * fn(x) + offset

    return (True, val, dep_hop) if math.isfinite(val) else (False, 0.0, 0)

# typed fact values for backward chaining (aligned with nim FactVal)

@dataclass(frozen = True)
class _FactVal:
    kind: str
    value: Any

    def to_str(self) -> str:
        return ('true' if self.value else 'false') if self.kind == 'bool' else str(self.value)

    def is_numeric(self) -> bool:
        return self.kind in ('int', 'float')

    def as_float(self) -> float:
        return (1.0 if self.value else 0.0) if self.kind == 'bool' else finite_float(float(self.value), 'fact_val')

    def equals(self, other: '_FactVal') -> bool:
        if self.kind == other.kind:
            return self.value == other.value
        if self.is_numeric() and other.is_numeric():
            return float(self.value) == float(other.value)
        return False

def _parse_val_kind(s: str) -> str:
    return {'int': 'int', 'integer': 'int', 'float': 'float', 'number': 'float', 'bool': 'bool', 'boolean': 'bool'}.get(str(s).lower(), 'string')

def _parse_fact_val(raw: Any, hint: str | None = None) -> _FactVal:
    if isinstance(raw, bool):
        return _FactVal('bool', raw)
    if isinstance(raw, int):
        return _FactVal('float', float(raw)) if hint == 'float' else _FactVal('int', raw)
    if isinstance(raw, float):
        fv = finite_float(raw, 'fact_float')
        return _FactVal('int', int(round_half_away(fv))) if hint == 'int' else _FactVal('float', fv)
    if isinstance(raw, str):
        if hint == 'bool':
            low = raw.strip().lower()
            if low in ('true', '1', 'yes'):
                return _FactVal('bool', True)
            if low in ('false', '0', 'no'):
                return _FactVal('bool', False)
            raise ValueError(f'invalid boolean string: {raw}')
        if hint == 'int':
            return _FactVal('int', int(raw.strip()))
        if hint == 'float':
            return _FactVal('float', finite_float(float(raw.strip()), 'fact_float'))
        return _FactVal('string', raw)
    return _FactVal('string', json_as_str(raw))

def _fact_val_to_cols(fv: _FactVal) -> tuple[str, str, float | None]:
    if fv.kind == 'int':
        return 'int', str(fv.value), float(fv.value)
    if fv.kind == 'float':
        return 'float', repr(fv.value), float(fv.value)
    if fv.kind == 'bool':
        return 'bool', 'true' if fv.value else 'false', 1.0 if fv.value else 0.0
    return 'string', str(fv.value), None

def _cols_to_fact_val(vk: str, vt: str, vn: float | None) -> _FactVal:
    if vk == 'bool':
        return _FactVal('bool', vt == 'true')
    if vk == 'int':
        return _FactVal('int', int(vt))
    if vk == 'float':
        return _FactVal('float', float(vn) if exists(vn) else float(vt))
    return _FactVal('string', vt)

# relational schema ddl

def _schema_ddl(dialect: SQLDialect = POSTGRES_DIALECT) -> list[str]:
    I, F, T = dialect.int_type, dialect.float_type, dialect.text_type

    def _view(name: str, body: str) -> list[str]:
        return [f'CREATE OR REPLACE VIEW {name} AS {body}']

    def _round4(expr: str) -> str:
        return f'CAST(ROUND(CAST({expr} AS NUMERIC), 4) AS {F})'

    pattern_alert_join = 'CROSS JOIN LATERAL jsonb_array_elements_text(ga.alerts_json::jsonb) AS je(value)'

    return [
        # backward chaining tables
        f'CREATE TABLE IF NOT EXISTS b_kbs (kb_id {I} PRIMARY KEY, kb_fingerprint {T} UNIQUE, name {T}, version {T}, optimize_premise_order {I}, stop_on_concluded_goal {I})',
        f'CREATE TABLE IF NOT EXISTS b_handles (handle_id {I} PRIMARY KEY, kb_id {I} NOT NULL)',
        f'CREATE TABLE IF NOT EXISTS b_contexts (kb_id {I}, ctx_order {I}, name {T}, PRIMARY KEY (kb_id, ctx_order))',
        f'CREATE TABLE IF NOT EXISTS b_context_items (kb_id {I}, ctx_order {I}, item_kind {T}, item_order {I}, param_name {T}, PRIMARY KEY (kb_id, ctx_order, item_kind, item_order))',
        f'CREATE TABLE IF NOT EXISTS b_parameters (kb_id {I}, param_key {T}, context_name {T}, name {T}, kind {T}, ask_first {I}, askable {I}, cost {I}, question {T}, valid_values_json {T}, PRIMARY KEY (kb_id, param_key))',
        f'CREATE TABLE IF NOT EXISTS b_rules (kb_id {I}, rule_idx {I}, rule_id {T}, name {T}, cf {F}, rationale {T}, citation {T}, quote {T}, PRIMARY KEY (kb_id, rule_idx))',
        f'CREATE TABLE IF NOT EXISTS b_premises (kb_id {I}, rule_idx {I}, prem_idx {I}, context_name {T}, param_name {T}, param_key {T}, op {T}, val_kind {T}, val_text {T}, val_num {F}, in_values_json {T}, PRIMARY KEY (kb_id, rule_idx, prem_idx))',
        f'CREATE TABLE IF NOT EXISTS b_conclusions (kb_id {I}, rule_idx {I}, concl_idx {I}, context_name {T}, param_name {T}, param_key {T}, val_kind {T}, val_text {T}, val_num {F}, PRIMARY KEY (kb_id, rule_idx, concl_idx))',
        'CREATE INDEX IF NOT EXISTS idx_b_conclusions_key ON b_conclusions(kb_id, param_key, rule_idx)',

        # hypothesis scoring tables
        f'CREATE TABLE IF NOT EXISTS h_kbs (kb_id {I} PRIMARY KEY, kb_fingerprint {T} UNIQUE, name {T}, version {T}, num_words {I}, has_evidence_groups {I}, default_config_json {T}, has_metrics {I} DEFAULT 1, has_not_present {I} DEFAULT 1, has_links {I} DEFAULT 1, has_implies {I} DEFAULT 1, has_relations {I} DEFAULT 1)',
        f'CREATE TABLE IF NOT EXISTS h_handles (handle_id {I} PRIMARY KEY, kb_id {I} NOT NULL)',
        f'CREATE TABLE IF NOT EXISTS h_findings (kb_id {I}, finding_idx {I}, finding_id {T}, name {T}, category {T}, import_level {I}, cost {I}, is_numeric {I}, derived_only {I}, predisposing {I}, evidence_group {T}, PRIMARY KEY (kb_id, finding_idx))',
        'CREATE INDEX IF NOT EXISTS idx_h_findings_id ON h_findings(kb_id, finding_id, finding_idx)',
        f'CREATE TABLE IF NOT EXISTS h_finding_relations (kb_id {I}, src_idx {I}, rel_kind {T}, dst_idx {I}, PRIMARY KEY (kb_id, src_idx, rel_kind, dst_idx))',
        'CREATE INDEX IF NOT EXISTS idx_h_frel_dst ON h_finding_relations(kb_id, rel_kind, dst_idx, src_idx)',
        f'CREATE TABLE IF NOT EXISTS h_finding_implies_closure (kb_id {I}, finding_idx {I}, ancestor_idx {I}, PRIMARY KEY (kb_id, finding_idx, ancestor_idx))',
        f'CREATE TABLE IF NOT EXISTS h_computed_metrics (kb_id {I}, metric_order {I}, metric_id {T}, name {T}, expr_json {T}, deps_json {T}, PRIMARY KEY (kb_id, metric_order))',
        f'CREATE TABLE IF NOT EXISTS h_hypotheses (kb_id {I}, hyp_idx {I}, hyp_id {T}, name {T}, category {T}, critical {I}, require_rule {I}, conclude_threshold {F}, suggestions_json {T}, PRIMARY KEY (kb_id, hyp_idx))',
        'CREATE INDEX IF NOT EXISTS idx_h_hyps_id ON h_hypotheses(kb_id, hyp_id, hyp_idx)',
        f'CREATE TABLE IF NOT EXISTS h_profiles (kb_id {I}, hyp_idx {I}, finding_idx {I}, evoking {I}, frequency {I}, PRIMARY KEY (kb_id, hyp_idx, finding_idx))',
        'CREATE INDEX IF NOT EXISTS idx_h_profiles_finding ON h_profiles(kb_id, finding_idx, hyp_idx, evoking, frequency)',
        f'CREATE TABLE IF NOT EXISTS h_links (kb_id {I}, link_seq {I}, src_hyp_idx {I}, dst_hyp_idx {I}, direction {T}, kind {T}, bonus {F}, PRIMARY KEY (kb_id, link_seq))',
        'CREATE INDEX IF NOT EXISTS idx_h_links_src ON h_links(kb_id, src_hyp_idx, direction)',
        f'CREATE TABLE IF NOT EXISTS h_rules (kb_id {I}, rule_idx {I}, rule_id {T}, name {T}, min_match {I}, derive_finding_idx {I}, target_hyp_idx {I}, cf {F}, conclude {I}, evidence_group {T}, alert_level {T}, recommendation {T}, rationale {T}, citation {T}, quote {T}, PRIMARY KEY (kb_id, rule_idx))',
        'CREATE INDEX IF NOT EXISTS idx_h_rules_target ON h_rules(kb_id, target_hyp_idx)',
        'CREATE INDEX IF NOT EXISTS idx_h_rules_derive ON h_rules(kb_id, derive_finding_idx)',
        f'CREATE TABLE IF NOT EXISTS h_rule_conditions (kb_id {I}, rule_idx {I}, cond_group {T}, cond_idx {I}, finding_id {T}, finding_idx {I}, op {T}, is_num_op {I}, threshold {F}, PRIMARY KEY (kb_id, rule_idx, cond_group, cond_idx))',
        'CREATE INDEX IF NOT EXISTS idx_h_rcond_fidx ON h_rule_conditions(kb_id, finding_idx, rule_idx)',
        'CREATE INDEX IF NOT EXISTS idx_h_rcond_num ON h_rule_conditions(kb_id, is_num_op, finding_id, rule_idx)',
        'CREATE INDEX IF NOT EXISTS idx_h_rcond_op ON h_rule_conditions(kb_id, op, rule_idx)',

        # reactive + tms immutable kb tables (deduplicated by kb_fingerprint)
        f'CREATE TABLE IF NOT EXISTS r_kbs (kb_id {I} PRIMARY KEY, kb_fingerprint {T} UNIQUE, num_rules {I}, num_binds {I}, indexed_fact_keys {I}, indexed_meas_keys {I}, has_ncc {I} DEFAULT 1, has_supersedes {I} DEFAULT 1, has_outputs {I} DEFAULT 1, has_alerts {I} DEFAULT 1)',
        f'CREATE TABLE IF NOT EXISTS r_binds (kb_id {I}, bind_idx {I}, name {T}, expr_json {T}, deps_json {T}, PRIMARY KEY (kb_id, bind_idx))',
        f'CREATE TABLE IF NOT EXISTS r_bind_deps (kb_id {I}, dep_key {T}, bind_idx {I}, PRIMARY KEY (kb_id, dep_key, bind_idx))',
        f'CREATE TABLE IF NOT EXISTS r_rules (kb_id {I}, rule_idx {I}, rule_id {T}, name {T}, salience {I}, sup_rank {I}, vacuously_eligible {I}, citation {T}, quote {T}, PRIMARY KEY (kb_id, rule_idx))',
        'CREATE UNIQUE INDEX IF NOT EXISTS idx_r_rules_id ON r_rules(kb_id, rule_id)',
        'CREATE INDEX IF NOT EXISTS idx_r_rules_vacuous ON r_rules(kb_id, vacuously_eligible, rule_idx)',
        f'CREATE TABLE IF NOT EXISTS r_conditions (kb_id {I}, rule_idx {I}, cond_group {T}, cond_idx {I}, op {T}, fact_key {T}, str_val {T}, num_val {F}, PRIMARY KEY (kb_id, rule_idx, cond_group, cond_idx))',
        'CREATE INDEX IF NOT EXISTS idx_r_cond_beta ON r_conditions(kb_id, rule_idx, cond_group, op, fact_key)',
        f'CREATE TABLE IF NOT EXISTS r_ncc_keys (kb_id {I}, rule_idx {I}, cond_group {T}, cond_idx {I}, key_order {I}, fact_key {T}, PRIMARY KEY (kb_id, rule_idx, cond_group, cond_idx, key_order))',
        f'CREATE TABLE IF NOT EXISTS r_alpha_fact (kb_id {I}, fact_key {T}, rule_idx {I}, PRIMARY KEY (kb_id, fact_key, rule_idx))',
        f'CREATE TABLE IF NOT EXISTS r_alpha_meas (kb_id {I}, meas_key {T}, rule_idx {I}, PRIMARY KEY (kb_id, meas_key, rule_idx))',
        f'CREATE TABLE IF NOT EXISTS r_asserts (kb_id {I}, rule_idx {I}, assert_idx {I}, fact_key {T}, fact_val {T}, PRIMARY KEY (kb_id, rule_idx, assert_idx))',
        f'CREATE TABLE IF NOT EXISTS r_alerts (kb_id {I}, rule_idx {I}, alert_idx {I}, alert {T}, PRIMARY KEY (kb_id, rule_idx, alert_idx))',
        f'CREATE TABLE IF NOT EXISTS r_outputs (kb_id {I}, rule_idx {I}, out_idx {I}, name {T}, from_bind {T}, unit {T}, static_val {T}, PRIMARY KEY (kb_id, rule_idx, out_idx))',
        f'CREATE TABLE IF NOT EXISTS r_supersedes (kb_id {I}, higher_rule_idx {I}, lower_rule_idx {I}, PRIMARY KEY (kb_id, higher_rule_idx, lower_rule_idx))',
        'CREATE INDEX IF NOT EXISTS idx_r_sup_lower ON r_supersedes(kb_id, lower_rule_idx, higher_rule_idx)',
        f'CREATE TABLE IF NOT EXISTS r_kb_facts (kb_id {I}, pred {T}, a1 {T}, a2 {T}, a3 {T}, fact_key {T}, fact_val {T}, citation {T}, quote {T}, PRIMARY KEY (kb_id, fact_key))',
        'CREATE INDEX IF NOT EXISTS idx_r_kbf_p12 ON r_kb_facts(kb_id, pred, a1, a2)',
        'CREATE INDEX IF NOT EXISTS idx_r_kbf_p21 ON r_kb_facts(kb_id, pred, a2, a1)',
        f'CREATE TABLE IF NOT EXISTS r_pattern_rules (kb_id {I}, rule_idx {I}, stratum {I}, meta_json {T}, PRIMARY KEY (kb_id, rule_idx))',

        # reactive per-session working memory & tms tables (isolated by handle_id)
        f'CREATE TABLE IF NOT EXISTS r_sessions (handle_id {I} PRIMARY KEY, kb_id {I} NOT NULL, initialized {I}, last_evaluated_rules {I}, last_propagation_steps {I}, next_event_seq {I}, min_trace_run_id {I})',
        f'CREATE TABLE IF NOT EXISTS r_user_facts (handle_id {I}, fact_key {T}, fact_val {T}, PRIMARY KEY (handle_id, fact_key))',
        f'CREATE TABLE IF NOT EXISTS r_derived_facts (handle_id {I}, fact_key {T}, fact_val {T}, winner_rule_idx {I}, winner_salience {I}, PRIMARY KEY (handle_id, fact_key))',
        f'CREATE TABLE IF NOT EXISTS r_measurements (handle_id {I}, meas_key {T}, val {F}, PRIMARY KEY (handle_id, meas_key))',
        f'CREATE TABLE IF NOT EXISTS r_derived_meas (handle_id {I}, meas_key {T}, val {F}, PRIMARY KEY (handle_id, meas_key))',
        f'CREATE TABLE IF NOT EXISTS r_active_rules (handle_id {I}, rule_idx {I}, PRIMARY KEY (handle_id, rule_idx))',
        f'CREATE TABLE IF NOT EXISTS r_justifications (handle_id {I}, fact_key {T}, rule_idx {I}, salience {I}, fact_val {T}, PRIMARY KEY (handle_id, fact_key, rule_idx))',
        'CREATE INDEX IF NOT EXISTS idx_r_just_rule ON r_justifications(handle_id, rule_idx)',
        f'CREATE TABLE IF NOT EXISTS r_tms_events (handle_id {I}, event_seq {I}, propagation_step {I}, rule_idx {I}, rule_id {T}, event {T}, facts_json {T}, matched_evidence_json {T}, PRIMARY KEY (handle_id, event_seq))',
        f'CREATE TABLE IF NOT EXISTS r_session_atoms (handle_id {I}, pred {T}, a1 {T}, a2 {T}, a3 {T}, fact_key {T}, fact_val {T}, PRIMARY KEY (handle_id, fact_key))',
        'CREATE INDEX IF NOT EXISTS idx_r_satoms_p12 ON r_session_atoms(handle_id, pred, a1, a2)',
        'CREATE INDEX IF NOT EXISTS idx_r_satoms_p21 ON r_session_atoms(handle_id, pred, a2, a1)',
        f'CREATE TABLE IF NOT EXISTS r_ground_active (handle_id {I}, ground_id {T}, rule_idx {I}, rule_id {T}, salience {I}, asserted_json {T}, alerts_json {T}, outputs_json {T} DEFAULT \'[]\', citation {T}, quote {T}, PRIMARY KEY (handle_id, ground_id))',
        f"ALTER TABLE r_ground_active ADD COLUMN IF NOT EXISTS outputs_json {T} DEFAULT '[]'",

        # relational reasoning trace ledger
        f'CREATE TABLE IF NOT EXISTS es_trace_runs (run_id {I} PRIMARY KEY, engine_kind {T}, handle_id {I}, kb_id {I}, kb_name {T}, status {T}, summary_json {T})',
        'CREATE INDEX IF NOT EXISTS idx_es_trace_runs_handle ON es_trace_runs(engine_kind, handle_id, run_id)',
        f'CREATE TABLE IF NOT EXISTS es_trace_steps (run_id {I}, step_seq {I}, phase {T}, hop {I}, rule_id {T}, rule_name {T}, action {T}, target {T}, outcome {T}, cf {F}, salience {I}, matched_evidence_json {T}, produced_json {T}, citation {T}, quote {T}, PRIMARY KEY (run_id, step_seq))',
        'CREATE INDEX IF NOT EXISTS idx_es_trace_steps_target ON es_trace_steps(run_id, target)',
        f'CREATE TABLE IF NOT EXISTS es_trace_edges (run_id {I}, edge_seq {I}, src_fact {T}, dst_fact {T}, rule_id {T}, hop {I}, event {T}, PRIMARY KEY (run_id, edge_seq))',
        'CREATE INDEX IF NOT EXISTS idx_es_trace_edges_dst ON es_trace_edges(run_id, dst_fact, src_fact, rule_id, hop, event)',

        # standardized KB catalog & composition manifest (tracks loaded KBs by canonical slug)
        f'CREATE TABLE IF NOT EXISTS kb_registry (slug {T} PRIMARY KEY, name {T}, version {T}, category {T}, tags_json {T}, kb_fingerprint {T}, source_path {T}, b_kb_id {I}, h_kb_id {I}, r_kb_id {I}, num_b_rules {I}, num_h_hyps {I}, num_r_rules {I}, num_r_facts {I}, provenance_json {T}, metadata_json {T})',
        'CREATE INDEX IF NOT EXISTS idx_kb_registry_category ON kb_registry(category, slug)',
        f'CREATE TABLE IF NOT EXISTS kb_bundle_members (bundle_slug {T}, bundle_fingerprint {T}, member_order {I}, member_slug {T}, member_fingerprint {T}, PRIMARY KEY (bundle_fingerprint, member_order))',
        'CREATE INDEX IF NOT EXISTS idx_kb_bundle_members_slug ON kb_bundle_members(bundle_slug, member_order)',
        *_view(
            'v_kb_catalog',
            "SELECT k.slug, k.name, k.version, k.category, k.kb_fingerprint, k.source_path, "
            "  k.b_kb_id, k.h_kb_id, k.r_kb_id, k.num_b_rules, k.num_h_hyps, k.num_r_rules, k.num_r_facts, "
            "  k.tags_json "
            "FROM kb_registry k",
        ),

        # read-only meta-query views (live session state + unified alerts + cross-engine thresholds + 1-step readiness)
        *_view(
            'v_r_live_facts',
            "SELECT handle_id, fact_key, fact_val, 'user' AS source FROM r_user_facts "
            "UNION ALL "
            "SELECT handle_id, fact_key, fact_val, 'derived' AS source FROM r_derived_facts",
        ),
        *_view(
            'v_r_live_meas',
            "SELECT handle_id, meas_key, val, 'user' AS source FROM r_measurements "
            "UNION ALL "
            "SELECT handle_id, meas_key, val, 'derived' AS source FROM r_derived_meas",
        ),
        *_view(
            'v_r_active_alerts',
            "SELECT ar.handle_id, s.kb_id, ar.rule_idx, r.rule_id, r.rule_id AS ground_id, r.salience, "
            "  al.alert, 'propositional' AS source, r.citation, r.quote "
            "FROM r_active_rules ar "
            "JOIN r_sessions s ON s.handle_id = ar.handle_id "
            "JOIN r_rules r ON r.kb_id = s.kb_id AND r.rule_idx = ar.rule_idx "
            "JOIN r_alerts al ON al.kb_id = s.kb_id AND al.rule_idx = ar.rule_idx "
            "UNION ALL "
            "SELECT ga.handle_id, s.kb_id, ga.rule_idx, ga.rule_id, ga.ground_id, ga.salience, "
            "  je.value AS alert, 'pattern' AS source, ga.citation, ga.quote "
            "FROM r_ground_active ga "
            "JOIN r_sessions s ON s.handle_id = ga.handle_id "
            f"{pattern_alert_join}",
        ),
        *_view(
            'v_numeric_thresholds',
            "SELECT 'reactive' AS engine, c.kb_id, c.rule_idx, r.rule_id, c.cond_group, c.cond_idx, "
            "  c.fact_key AS meas_key, c.op, c.num_val AS threshold "
            "FROM r_conditions c JOIN r_rules r ON r.kb_id = c.kb_id AND r.rule_idx = c.rule_idx "
            "WHERE c.op IN ('lt', 'lte', 'gt', 'gte') "
            "UNION ALL "
            "SELECT 'hypothesis' AS engine, hc.kb_id, hc.rule_idx, hr.rule_id, hc.cond_group, hc.cond_idx, "
            "  hc.finding_id AS meas_key, hc.op, hc.threshold "
            "FROM h_rule_conditions hc JOIN h_rules hr ON hr.kb_id = hc.kb_id AND hr.rule_idx = hc.rule_idx "
            "WHERE hc.is_num_op = 1 AND hc.op IN ('lt', 'lte', 'gt', 'gte') "
            "UNION ALL "
            "SELECT 'backward' AS engine, bp.kb_id, bp.rule_idx, br.rule_id, 'all' AS cond_group, bp.prem_idx AS cond_idx, "
            "  bp.param_name AS meas_key, "
            "  CASE bp.op WHEN '<' THEN 'lt' WHEN '<=' THEN 'lte' WHEN '>' THEN 'gt' WHEN '>=' THEN 'gte' ELSE bp.op END AS op, "
            "  bp.val_num AS threshold "
            "FROM b_premises bp JOIN b_rules br ON br.kb_id = bp.kb_id AND br.rule_idx = bp.rule_idx "
            "WHERE bp.val_num IS NOT NULL AND bp.op IN ('<', '<=', '>', '>=', 'lt', 'lte', 'gt', 'gte')",
        ),
        *_view(
            'v_r_dormant_numeric_gates',
            "SELECT s.handle_id, s.kb_id, c.rule_idx AS gate_rule_idx, r.rule_id AS gate_rule_id, "
            "  am.meas_key, m.val AS current_val, c.op, c.num_val AS threshold, "
            f"  {_round4('c.num_val - m.val')} AS signed_delta, {_round4('ABS(c.num_val - m.val)')} AS abs_margin "
            "FROM r_sessions s "
            "JOIN v_r_live_meas m ON m.handle_id = s.handle_id "
            "JOIN r_alpha_meas am ON am.kb_id = s.kb_id AND am.meas_key = m.meas_key "
            "JOIN r_conditions c ON c.kb_id = am.kb_id AND c.rule_idx = am.rule_idx "
            "  AND c.cond_group IN ('all', 'any') AND c.fact_key = am.meas_key AND c.op IN ('lt', 'lte', 'gt', 'gte') "
            "JOIN r_rules r ON r.kb_id = c.kb_id AND r.rule_idx = c.rule_idx "
            "WHERE am.meas_key NOT IN ('age_years', 'age_days', 'age_months', 'birth_gestational_age_weeks', 'postmenstrual_age_weeks', 'sex_female', 'height_cm', 'ibw_kg', 'age_adjusted_ddimer_uln') "
            "  AND NOT EXISTS (SELECT 1 FROM r_active_rules ar WHERE ar.handle_id = s.handle_id AND ar.rule_idx = c.rule_idx) "
            "  AND ((c.op = 'lt' AND m.val >= c.num_val) OR (c.op = 'lte' AND m.val > c.num_val) "
            "    OR (c.op = 'gt' AND m.val <= c.num_val) OR (c.op = 'gte' AND m.val < c.num_val)) "
            "  AND (c.cond_group = 'any' OR NOT EXISTS ("
            "    SELECT 1 FROM r_conditions c2 "
            "    WHERE c2.kb_id = c.kb_id AND c2.rule_idx = c.rule_idx AND c2.cond_idx != c.cond_idx "
            "      AND c2.cond_group = 'all' AND c2.op IN ('lt', 'lte', 'gt', 'gte') AND c2.fact_key = c.fact_key "
            "      AND ((c.op = 'lt' AND c2.op IN ('gte', 'gt') AND c.num_val <= c2.num_val) "
            "        OR (c.op = 'lte' AND ((c2.op = 'gte' AND c.num_val < c2.num_val) OR (c2.op = 'gt' AND c.num_val <= c2.num_val))) "
            "        OR (c.op = 'gt' AND c2.op IN ('lte', 'lt') AND c.num_val >= c2.num_val) "
            "        OR (c.op = 'gte' AND ((c2.op = 'lt' AND c.num_val >= c2.num_val) OR (c2.op = 'lte' AND c.num_val > c2.num_val))))"
            "  )) "
            "  AND NOT EXISTS ("
            "    SELECT 1 FROM r_conditions c2 "
            "    WHERE c2.kb_id = c.kb_id AND c2.rule_idx = c.rule_idx "
            "      AND c2.cond_group = 'all' AND c2.op IN ('lt', 'lte', 'gt', 'gte') AND c2.fact_key != c.fact_key "
            "      AND NOT EXISTS ("
            "        SELECT 1 FROM r_measurements m2 WHERE m2.handle_id = s.handle_id AND m2.meas_key = c2.fact_key "
            "          AND ((c2.op = 'lt' AND m2.val < c2.num_val) OR (c2.op = 'lte' AND m2.val <= c2.num_val) "
            "            OR (c2.op = 'gt' AND m2.val > c2.num_val) OR (c2.op = 'gte' AND m2.val >= c2.num_val)) "
            "        UNION ALL "
            "        SELECT 1 FROM r_derived_meas m2 WHERE m2.handle_id = s.handle_id AND m2.meas_key = c2.fact_key "
            "          AND ((c2.op = 'lt' AND m2.val < c2.num_val) OR (c2.op = 'lte' AND m2.val <= c2.num_val) "
            "            OR (c2.op = 'gt' AND m2.val > c2.num_val) OR (c2.op = 'gte' AND m2.val >= c2.num_val))"
            "      )"
            "  ) "
            "  AND NOT EXISTS ("
            "    SELECT 1 FROM r_conditions c2 "
            "    WHERE c2.kb_id = c.kb_id AND c2.rule_idx = c.rule_idx AND c2.cond_group = 'all' AND c2.op = 'present' "
            "      AND NOT EXISTS (SELECT 1 FROM r_user_facts uf WHERE uf.handle_id = s.handle_id AND uf.fact_key = c2.fact_key) "
            "      AND NOT EXISTS (SELECT 1 FROM r_derived_facts df WHERE df.handle_id = s.handle_id AND df.fact_key = c2.fact_key)"
            "  ) "
            "  AND NOT EXISTS ("
            "    SELECT 1 FROM r_conditions c2 "
            "    WHERE c2.kb_id = c.kb_id AND c2.rule_idx = c.rule_idx AND c2.cond_group = 'all' AND c2.op = 'not_present' "
            "      AND (EXISTS (SELECT 1 FROM r_user_facts uf WHERE uf.handle_id = s.handle_id AND uf.fact_key = c2.fact_key) "
            "        OR EXISTS (SELECT 1 FROM r_derived_facts df WHERE df.handle_id = s.handle_id AND df.fact_key = c2.fact_key))"
            "  )",
        ),
        *_view(
            'v_r_ready_rules',
            "SELECT s.handle_id, af.kb_id, af.fact_key AS trigger_fact, af.rule_idx, r.rule_id "
            "FROM r_alpha_fact af "
            "JOIN r_sessions s ON s.kb_id = af.kb_id "
            "JOIN r_conditions rc ON rc.kb_id = af.kb_id AND rc.rule_idx = af.rule_idx "
            "  AND rc.fact_key = af.fact_key AND rc.op = 'present' "
            "JOIN r_rules r ON r.kb_id = af.kb_id AND r.rule_idx = af.rule_idx "
            "WHERE NOT EXISTS (SELECT 1 FROM r_active_rules ar WHERE ar.handle_id = s.handle_id AND ar.rule_idx = af.rule_idx) "
            "  AND NOT EXISTS ("
            "    SELECT 1 FROM r_conditions sib "
            "    WHERE sib.kb_id = af.kb_id AND sib.rule_idx = af.rule_idx AND sib.cond_group = 'all' AND sib.op = 'present' "
            "      AND sib.fact_key != af.fact_key "
            "      AND NOT EXISTS (SELECT 1 FROM r_user_facts uf WHERE uf.handle_id = s.handle_id AND uf.fact_key = sib.fact_key) "
            "      AND NOT EXISTS (SELECT 1 FROM r_derived_facts df WHERE df.handle_id = s.handle_id AND df.fact_key = sib.fact_key)"
            "  ) "
            "  AND (rc.cond_group = 'any' "
            "    OR NOT EXISTS (SELECT 1 FROM r_conditions anyc WHERE anyc.kb_id = af.kb_id AND anyc.rule_idx = af.rule_idx AND anyc.cond_group = 'any') "
            "    OR EXISTS ("
            "      SELECT 1 FROM r_conditions anyc "
            "      WHERE anyc.kb_id = af.kb_id AND anyc.rule_idx = af.rule_idx AND anyc.cond_group = 'any' AND anyc.op = 'present' "
            "        AND (EXISTS (SELECT 1 FROM r_user_facts uf WHERE uf.handle_id = s.handle_id AND uf.fact_key = anyc.fact_key) "
            "          OR EXISTS (SELECT 1 FROM r_derived_facts df WHERE df.handle_id = s.handle_id AND df.fact_key = anyc.fact_key))"
            "    )) "
            "  AND NOT EXISTS ("
            "    SELECT 1 FROM r_conditions neg "
            "    WHERE neg.kb_id = af.kb_id AND neg.rule_idx = af.rule_idx AND neg.cond_group = 'all' AND neg.op = 'not_present' "
            "      AND (EXISTS (SELECT 1 FROM r_user_facts uf WHERE uf.handle_id = s.handle_id AND uf.fact_key = neg.fact_key) "
            "        OR EXISTS (SELECT 1 FROM r_derived_facts df WHERE df.handle_id = s.handle_id AND df.fact_key = neg.fact_key))"
            "  )",
        ),
    ]

# shared hypothesis condition evaluation helpers

def _h_cond_met(c: dict[str, Any], finding_cf: dict[int, float], all_meas: dict[str, float]) -> bool:
    op, fi = c['op'], c['finding_idx']
    if op == 'present':
        return fi >= 0 and finding_cf.get(fi, 0.0) > CF_CUTOFF
    if op == 'absent':
        return fi >= 0 and finding_cf.get(fi, 0.0) < CF_REJECT
    if op == 'not_present':
        return fi >= 0 and finding_cf.get(fi, 0.0) <= CF_CUTOFF
    fid = c['finding_id']
    return fid in all_meas and num_cmp(op, all_meas[fid], c['value'])

def _h_cond_def_false(c: dict[str, Any], finding_cf: dict[int, float], all_meas: dict[str, float]) -> bool:
    op, fi = c['op'], c['finding_idx']
    if op == 'present':
        return fi >= 0 and finding_cf.get(fi, 0.0) < CF_REJECT
    if op in ('absent', 'not_present'):
        return fi >= 0 and finding_cf.get(fi, 0.0) > CF_CUTOFF
    fid = c['finding_id']
    return fid in all_meas and not num_cmp(op, all_meas[fid], c['value'])

def _h_rule_viable(rule: dict[str, Any], finding_cf: dict[int, float], all_meas: dict[str, float]) -> bool:
    conds = rule['conditions']
    needed = rule['min_match'] if rule['min_match'] > 0 else len(conds)
    v_cnt = sum(not _h_cond_def_false(c, finding_cf, all_meas) for c in conds)
    any_v = (not rule['any_conditions']) or any(not _h_cond_def_false(c, finding_cf, all_meas) for c in rule['any_conditions'])
    return v_cnt >= needed and any_v

# rdbms expert system core (drop-in replacement for nim core)

class RDBMSCore:
    """
    Relational expert system core implementing the exact 14-method backend contract
    (MYCIN backward chaining, INTERNIST-1 hypothesis scoring, alpha/beta-indexed reactive TMS)
    over normalized SQL tables, covering indexes, recursive CTEs, and a relational trace ledger.
    """

    def __init__(self, adapter: RDBMSAdapter | None = None, *, record_traces: bool = True):
        self.adapter = adapter if exists(adapter) else PostgreSQLAdapter(ephemeral = True)
        self.record_traces = bool(record_traces)
        self._last_run_id: dict[tuple[str, int], int] = {}
        self._h_kb_meta: dict[int, tuple[Any, ...]] = {}
        self._h_handle_kb: dict[int, int] = {}
        self._h_metrics_cache: dict[int, list[tuple[str, dict[str, Any]]]] = {}
        self._h_not_present_cache: dict[int, list[int]] = {}
        self._r_kb_meta: dict[int, tuple[Any, ...]] = {}
        self._r_pat_cache: dict[int, tuple[frozenset[str], list[dict[str, Any]]]] = {}
        self._r_agg_cache: dict[int, list[tuple[int, str, dict[str, Any]]]] = {}
        self._r_sess: dict[int, dict[str, Any]] = {}

        u = self.adapter.upsert_sql
        self._sql_up_uf = u('r_user_facts', ('handle_id', 'fact_key', 'fact_val'), ('handle_id', 'fact_key'), ('fact_val',))
        self._sql_up_m = u('r_measurements', ('handle_id', 'meas_key', 'val'), ('handle_id', 'meas_key'), ('val',))
        self._sql_up_dm = u('r_derived_meas', ('handle_id', 'meas_key', 'val'), ('handle_id', 'meas_key'), ('val',))
        self._sql_up_just = u('r_justifications', ('handle_id', 'fact_key', 'rule_idx', 'salience', 'fact_val'), ('handle_id', 'fact_key', 'rule_idx'), ('salience', 'fact_val'))
        self._sql_up_df = u('r_derived_facts', ('handle_id', 'fact_key', 'fact_val', 'winner_rule_idx', 'winner_salience'), ('handle_id', 'fact_key'), ('fact_val', 'winner_rule_idx', 'winner_salience'))
        self._sql_ins_act = u('r_active_rules', ('handle_id', 'rule_idx'), ('handle_id', 'rule_idx'), ())
        self._sql_up_satom = u('r_session_atoms', ('handle_id', 'pred', 'a1', 'a2', 'a3', 'fact_key', 'fact_val'), ('handle_id', 'fact_key'), ('pred', 'a1', 'a2', 'a3', 'fact_val'))
        self._sql_up_gact = u('r_ground_active', ('handle_id', 'ground_id', 'rule_idx', 'rule_id', 'salience', 'asserted_json', 'alerts_json', 'outputs_json', 'citation', 'quote'), ('handle_id', 'ground_id'), ('rule_idx', 'rule_id', 'salience', 'asserted_json', 'alerts_json', 'outputs_json', 'citation', 'quote'))
        self._sql_up_kbreg = u(
            'kb_registry',
            ('slug', 'name', 'version', 'category', 'tags_json', 'kb_fingerprint', 'source_path', 'b_kb_id', 'h_kb_id', 'r_kb_id', 'num_b_rules', 'num_h_hyps', 'num_r_rules', 'num_r_facts', 'provenance_json', 'metadata_json'),
            ('slug',),
            ('name', 'version', 'category', 'tags_json', 'kb_fingerprint', 'source_path', 'b_kb_id', 'h_kb_id', 'r_kb_id', 'num_b_rules', 'num_h_hyps', 'num_r_rules', 'num_r_facts', 'provenance_json', 'metadata_json'),
        )
        self._sql_up_kbmem = u(
            'kb_bundle_members',
            ('bundle_slug', 'bundle_fingerprint', 'member_order', 'member_slug', 'member_fingerprint'),
            ('bundle_fingerprint', 'member_order'),
            ('bundle_slug', 'member_slug', 'member_fingerprint'),
        )
        self.adapter.execute_ddl(_schema_ddl(self.dialect))

    @property
    def dialect(self) -> SQLDialect:
        return self.adapter.dialect

    def close(self):
        self.adapter.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def cache_key(self) -> tuple[Any, ...]:
        return ('rdbms', *self.adapter.cache_key())

    def _next_id(self, table: str, col: str) -> int:
        row = self.adapter.fetchone(f'SELECT COALESCE(MAX({col}), -1) + 1 FROM {table}')
        return int(row[0]) if exists(row) else 0

    def _insert_kb_rows(self, table: str, cols: str, kb_id: int, rows: Sequence[tuple[Any, ...]]):
        if not rows:
            return
        self.adapter.bulk_insert(table, f'kb_id, {cols}', [(kb_id, *row) for row in rows])

    def _query_in(
        self, sql_prefix: str, in_vals: Sequence[Any], sql_suffix: str = '',
        prefix_params: Sequence[Any] = (), suffix_params: Sequence[Any] = (),
    ) -> list[tuple[Any, ...]]:
        vals = in_vals if isinstance(in_vals, (list, tuple)) else list(in_vals)
        n = len(vals)
        if not n:
            return []
        if n <= _IN_CHUNK_SIZE:
            sql = f'{sql_prefix} ({qmarks(n)}) {sql_suffix}' if sql_suffix else f'{sql_prefix} ({qmarks(n)})'
            return self.adapter.fetchall(sql, (*prefix_params, *vals, *suffix_params))
        rows: list[tuple[Any, ...]] = []
        for i in range(0, n, _IN_CHUNK_SIZE):
            chunk = vals[i:i + _IN_CHUNK_SIZE]
            ph = qmarks(len(chunk))
            sql = f'{sql_prefix} ({ph}) {sql_suffix}' if sql_suffix else f'{sql_prefix} ({ph})'
            rows.extend(self.adapter.fetchall(sql, (*prefix_params, *chunk, *suffix_params)))
        return rows

    def _record_trace(
        self, engine_kind: str, handle_id: int, kb_id: int, kb_name: str, status: str,
        summary: dict[str, Any], steps: Sequence[tuple[Any, ...]], edges: Sequence[tuple[Any, ...]],
        *, in_transaction: bool = False,
    ) -> int | None:
        if not self.record_traces:
            return None

        def _write() -> int:
            run_id = self._next_id('es_trace_runs', 'run_id')
            self.adapter.execute(
                'INSERT INTO es_trace_runs (run_id, engine_kind, handle_id, kb_id, kb_name, status, summary_json) VALUES (?, ?, ?, ?, ?, ?, ?)',
                (run_id, engine_kind, handle_id, kb_id, kb_name, status, json.dumps(summary)),
            )
            if steps:
                self.adapter.executemany(
                    'INSERT INTO es_trace_steps (run_id, step_seq, phase, hop, rule_id, rule_name, action, target, outcome, cf, salience, matched_evidence_json, produced_json, citation, quote) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    [(run_id, seq, *row) for seq, row in enumerate(steps, start = 1)],
                )
            if edges:
                self.adapter.executemany(
                    'INSERT INTO es_trace_edges (run_id, edge_seq, src_fact, dst_fact, rule_id, hop, event) VALUES (?, ?, ?, ?, ?, ?, ?)',
                    [(run_id, seq, *row) for seq, row in enumerate(edges, start = 1)],
                )
            return run_id

        if in_transaction:
            run_id = _write()
        else:
            with self.adapter.transaction():
                run_id = _write()
        self._last_run_id[(engine_kind, handle_id)] = run_id
        return run_id

    def last_run_id(self, engine_kind: str, handle_id: int) -> int | None:
        rid = self._last_run_id.get((engine_kind, handle_id))
        if exists(rid):
            return rid
        row = self.adapter.fetchone('SELECT MAX(run_id) FROM es_trace_runs WHERE engine_kind = ? AND handle_id = ?', (engine_kind, handle_id))
        return int(row[0]) if exists(row) and exists(row[0]) else None

    # 1. backward chaining engine (sql-backed mycin)

    def _compile_backward_kb_to_db(self, kb_json: str) -> int:
        root = json.loads(kb_json)
        if not isinstance(root, dict):
            raise ValueError('backward kb must be a json object')

        fp = canonical_fingerprint(root)
        existing = self.adapter.fetchone('SELECT kb_id FROM b_kbs WHERE kb_fingerprint = ?', (fp,))
        if exists(existing):
            return int(existing[0])

        ctx_rows, ctx_item_rows, ctx_refs = [], [], []
        for ci, ctx in enumerate(root.get('contexts') or ()):
            cname = str(ctx['name'])
            ctx_rows.append((ci, cname))
            for item_kind, key_name in (('initial_data', 'initial_data'), ('goal', 'goals')):
                for idx, pn in enumerate(ctx.get(key_name) or ()):
                    ctx_item_rows.append((ci, item_kind, idx, str(pn)))
                    ctx_refs.append((cname, f'{cname}.{pn}'))

        params: dict[str, dict[str, Any]] = {}
        explicit = {k: set() for k in ('ask_first', 'askable', 'question')}
        for p in root.get('parameters') or ():
            ctx = str(p.get('context', p.get('context_name', DEFAULT_CONTEXT)))
            pname = str(p['name'])
            key = f'{ctx}.{pname}'
            for f in explicit:
                if f in p:
                    explicit[f].add(key)
            ask_first = bool(p.get('ask_first', False))
            params[key] = dict(
                param_key = key, context_name = ctx, name = pname,
                kind = _parse_val_kind(str(p.get('kind', 'string'))),
                ask_first = ask_first,
                askable = bool(p['askable']) if 'askable' in p else (ask_first or 'question' in p),
                cost = opt_clamped_int(p, 'cost', DEFAULT_PARAM_COST, MIN_COST_TIER, MAX_COST_TIER),
                question = str(p.get('question') or f'What is {pname} for {ctx}?'),
                valid_values = [json_as_str(v) for v in (p.get('valid') or ())],
            )

        has_params = bool(params)
        if has_params:
            for cname, key in ctx_refs:
                if key not in params:
                    raise ValueError(f"context '{cname}' references undeclared parameter '{key}'")

        def _check_valids(role: str, rule_id: str, key: str, vals: Sequence[_FactVal]):
            valids = params[key]['valid_values'] if key in params else ()
            if valids:
                for cv in vals:
                    if cv.to_str() not in valids:
                        raise ValueError(f"backward rule {rule_id} {role} '{key}' value '{cv.to_str()}' not in valid values {valids}")

        seen_rules, concluded_keys = set(), set()
        rule_rows, prem_rows, concl_rows = [], [], []
        for r_idx, r in enumerate(root.get('rules') or ()):
            rid = str(r['id']) if 'id' in r else f"R-{r.get('num', r_idx)}"
            if rid in seen_rules:
                raise ValueError(f'duplicate backward rule id: {rid}')
            seen_rules.add(rid)
            cf = opt_float(r, 'cf', 1.0, f'{rid}.cf')
            if not (CF_MIN <= cf <= CF_MAX):
                raise ValueError(f'{rid}.cf must be in [{CF_MIN}, {CF_MAX}], got {cf}')
            cite, qt = parse_provenance(r)
            rule_rows.append((r_idx, rid, str(r.get('name') or rid), cf, str(r.get('rationale') or ''), cite, qt))

            for p_idx, prem in enumerate(r.get('premises') or ()):
                ctx, pname = str(prem.get('context', DEFAULT_CONTEXT)), str(prem['param'])
                key = f'{ctx}.{pname}'
                if has_params and key not in params:
                    raise ValueError(f"backward rule {rid} premise references undeclared parameter '{key}'")
                hint = params[key]['kind'] if key in params else None
                op = str(prem.get('op', '=='))
                if op not in _BACKWARD_VALID_OPS:
                    raise ValueError(f'unknown backward premise op: {op}')

                in_vals, fv = [], _FactVal('string', '')
                if op in ('in', 'not_in') and 'values' in prem:
                    in_vals = [_parse_fact_val(x, hint) for x in prem['values']]
                elif 'value' in prem:
                    if isinstance(prem['value'], list):
                        in_vals = [_parse_fact_val(x, hint) for x in prem['value']]
                    else:
                        fv = _parse_fact_val(prem['value'], hint)
                if op in ('in', 'not_in') and not in_vals:
                    raise ValueError(f"backward rule {rid} premise '{key}' with op '{op}' requires non-empty values")
                if op in ('in', 'not_in'):
                    _check_valids('premise', rid, key, in_vals)
                elif op in ('==', 'eq', '!=', 'ne'):
                    _check_valids('premise', rid, key, (fv,))
                vk, vt, vn = _fact_val_to_cols(fv)
                in_json = json.dumps([[*_fact_val_to_cols(iv)] for iv in in_vals]) if in_vals else '[]'
                prem_rows.append((r_idx, p_idx, ctx, pname, key, op, vk, vt, vn, in_json))

            for c_idx, concl in enumerate(r.get('conclusions') or ()):
                ctx, pname = str(concl.get('context', DEFAULT_CONTEXT)), str(concl['param'])
                key = f'{ctx}.{pname}'
                if has_params and key not in params:
                    raise ValueError(f"backward rule {rid} conclusion references undeclared parameter '{key}'")
                cval = _parse_fact_val(concl['value'], params[key]['kind'] if key in params else None)
                _check_valids('conclusion', rid, key, (cval,))
                concluded_keys.add(key)
                concl_rows.append((r_idx, c_idx, ctx, pname, key, *_fact_val_to_cols(cval)))

        for key, p in params.items():
            is_der = key in concluded_keys
            if key not in explicit['ask_first']:
                p['ask_first'] = not is_der
            if key not in explicit['askable']:
                p['askable'] = (not is_der) or p['ask_first'] or (key in explicit['question'])

        with self.adapter.transaction():
            kb_id = self._next_id('b_kbs', 'kb_id')
            self.adapter.execute(
                'INSERT INTO b_kbs VALUES (?, ?, ?, ?, ?, ?)',
                (kb_id, fp, str(root.get('name') or 'unnamed_backward_kb'), str(root.get('version') or '0.1.0'),
                 int(bool(root.get('optimize_premise_order', False))), int(bool(root.get('stop_on_concluded_goal', False)))),
            )
            self._insert_kb_rows('b_contexts', 'ctx_order, name', kb_id, ctx_rows)
            self._insert_kb_rows('b_context_items', 'ctx_order, item_kind, item_order, param_name', kb_id, ctx_item_rows)
            self._insert_kb_rows(
                'b_parameters', 'param_key, context_name, name, kind, ask_first, askable, cost, question, valid_values_json',
                kb_id, [(p['param_key'], p['context_name'], p['name'], p['kind'], int(p['ask_first']), int(p['askable']), p['cost'], p['question'], json.dumps(p['valid_values'])) for p in params.values()],
            )
            self._insert_kb_rows('b_rules', 'rule_idx, rule_id, name, cf, rationale, citation, quote', kb_id, rule_rows)
            self._insert_kb_rows('b_premises', 'rule_idx, prem_idx, context_name, param_name, param_key, op, val_kind, val_text, val_num, in_values_json', kb_id, prem_rows)
            self._insert_kb_rows('b_conclusions', 'rule_idx, concl_idx, context_name, param_name, param_key, val_kind, val_text, val_num', kb_id, concl_rows)
        return kb_id

    def create_backward_engine(self, kb_json: str) -> int:
        kb_id = self._compile_backward_kb_to_db(kb_json)
        with self.adapter.transaction():
            hid = self._next_id('b_handles', 'handle_id')
            self.adapter.execute('INSERT INTO b_handles (handle_id, kb_id) VALUES (?, ?)', (hid, kb_id))
        return hid

    def reload_backward_engine(self, handle: int, kb_json: str) -> bool:
        if not exists(self.adapter.fetchone('SELECT kb_id FROM b_handles WHERE handle_id = ?', (handle,))):
            raise ValueError(f'invalid backward engine handle: {handle}')
        kb_id = self._compile_backward_kb_to_db(kb_json)
        with self.adapter.transaction():
            self.adapter.execute('UPDATE b_handles SET kb_id = ? WHERE handle_id = ?', (kb_id, handle))
        return True

    def _load_backward_kb(self, kb_id: int) -> tuple[str, bool, bool, list[dict[str, Any]], dict[str, dict[str, Any]], dict[int, dict[str, Any]], dict[str, list[int]]]:
        kb_name, opt_order, stop_concl = self.adapter.fetchone(
            'SELECT name, optimize_premise_order, stop_on_concluded_goal FROM b_kbs WHERE kb_id = ?', (kb_id,),
        )
        ctx_rows = self.adapter.fetchall('SELECT ctx_order, name FROM b_contexts WHERE kb_id = ? ORDER BY ctx_order ASC', (kb_id,))
        contexts = [dict(name = cname, initial_data = [], goals = []) for _, cname in ctx_rows]
        ctx_by_ord = {co: contexts[i] for i, (co, _) in enumerate(ctx_rows)}
        for co, kind, pn in self.adapter.fetchall('SELECT ctx_order, item_kind, param_name FROM b_context_items WHERE kb_id = ? ORDER BY ctx_order ASC, item_order ASC', (kb_id,)):
            ctx_by_ord[co]['initial_data' if kind == 'initial_data' else 'goals'].append(pn)

        params = {
            pkey: dict(context_name = cn, name = pn, kind = kind, ask_first = bool(af), askable = bool(ask), cost = cost, question = q, valid_values = json.loads(vj))
            for pkey, cn, pn, kind, af, ask, cost, q, vj in self.adapter.fetchall(
                'SELECT param_key, context_name, name, kind, ask_first, askable, cost, question, valid_values_json FROM b_parameters WHERE kb_id = ?', (kb_id,),
            )
        }
        rules = {
            ri: dict(idx = ri, id = rid, name = rname, cf = float(cf), rationale = rat, citation = cite, quote = qt, premises = [], conclusions = [])
            for ri, rid, rname, cf, rat, cite, qt in self.adapter.fetchall(
                'SELECT rule_idx, rule_id, name, cf, rationale, citation, quote FROM b_rules WHERE kb_id = ? ORDER BY rule_idx ASC', (kb_id,),
            )
        }
        for ri, cn, pn, pk, op, vk, vt, vn, ij in self.adapter.fetchall(
            'SELECT rule_idx, context_name, param_name, param_key, op, val_kind, val_text, val_num, in_values_json FROM b_premises WHERE kb_id = ? ORDER BY rule_idx ASC, prem_idx ASC', (kb_id,),
        ):
            rules[ri]['premises'].append(dict(
                context_name = cn, param_name = pn, key = pk, op = op,
                value = _cols_to_fact_val(vk, vt, vn),
                in_values = [_cols_to_fact_val(*x) for x in json.loads(ij)],
            ))
        concl_rules: dict[str, list[int]] = {}
        for ri, cn, pn, pk, vk, vt, vn in self.adapter.fetchall(
            'SELECT rule_idx, context_name, param_name, param_key, val_kind, val_text, val_num FROM b_conclusions WHERE kb_id = ? ORDER BY rule_idx ASC, concl_idx ASC', (kb_id,),
        ):
            rules[ri]['conclusions'].append(dict(context_name = cn, param_name = pn, key = pk, value = _cols_to_fact_val(vk, vt, vn)))
            bucket = concl_rules.setdefault(pk, [])
            if ri not in bucket:
                bucket.append(ri)
        return kb_name, bool(opt_order), bool(stop_concl), contexts, params, rules, concl_rules

    def backward_consult_json(
        self, handle: int, facts_json: str = '{}', goals_json: str = '[]', interactive: bool = False,
    ) -> str:
        hrow = self.adapter.fetchone('SELECT kb_id FROM b_handles WHERE handle_id = ?', (handle,))
        if not exists(hrow):
            raise ValueError(f'invalid backward engine handle: {handle}')
        kb_id = int(hrow[0])
        kb_name, opt_order, stop_concl, contexts, params, rules, concl_rules = self._load_backward_kb(kb_id)

        known_values: dict[str, list[tuple[_FactVal, float]]] = {}
        param_hops: dict[str, int] = {}
        known_done, asked_unknown, applied_rules, tried_rules, visiting = set(), set(), set(), set(), set()
        how_trace, trace_steps, trace_edges, why_stack = [], [], [], []
        pending_q: dict[str, Any] | None = None

        def _add_known(key: str, fv: _FactVal, cf: float) -> float:
            lst = known_values.setdefault(key, [])
            for i, (cv, ccf) in enumerate(lst):
                if cv.equals(fv):
                    ncf = combine_cf(ccf, cf)
                    lst[i] = (cv, ncf)
                    return ncf
            clamped = clamp(finite_float(cf, f'{key}.cf'), CF_MIN, CF_MAX)
            lst.append((fv, clamped))
            return clamped

        if facts_json:
            for k, v in (json.loads(facts_json) or {}).items():
                if not exists(v) or (isinstance(v, str) and v.strip().lower() == 'unknown'):
                    asked_unknown.add(k)
                    known_done.add(k)
                    continue
                hint = params[k]['kind'] if k in params else None
                fv = _parse_fact_val(v['value'], hint) if (isinstance(v, dict) and 'value' in v) else _parse_fact_val(v, hint)
                cf = opt_float(v, 'cf', 1.0, f'{k}.cf') if (isinstance(v, dict) and 'value' in v) else 1.0
                _add_known(k, fv, cf)
                known_done.add(k)

        goals = [str(g) for g in (json.loads(goals_json) or ())] if goals_json else []

        def _eval_op(lhs: _FactVal, prem: dict[str, Any]) -> bool:
            op = prem['op']
            if op in ('==', 'eq'):
                return lhs.equals(prem['value'])
            if op in ('!=', 'ne'):
                return not lhs.equals(prem['value'])
            if op == 'in':
                return any(lhs.equals(iv) for iv in prem['in_values'])
            if op == 'not_in':
                return not any(lhs.equals(iv) for iv in prem['in_values'])
            return lhs.is_numeric() and prem['value'].is_numeric() and num_cmp(op, lhs.as_float(), prem['value'].as_float())

        def _eval_prem_cf(prem: dict[str, Any]) -> tuple[bool, float, str]:
            items = known_values.get(prem['key'])
            if not items:
                return False, 0.0, ''
            matched, best_cf, best_s, max_opp = False, CF_MIN, '', 0.0
            for fv, cf in items:
                if _eval_op(fv, prem):
                    if not matched or cf > best_cf:
                        matched, best_cf, best_s = True, cf, fv.to_str()
                elif cf > CF_CUTOFF:
                    max_opp = max(max_opp, cf)
            return (True, best_cf, best_s) if matched else (True, -max_opp if max_opp > 0.0 else 0.0, '')

        def _matches_filter(rule: dict[str, Any], key: str, fprem: dict[str, Any] | None) -> bool:
            if not exists(fprem):
                return True
            op = fprem['op']
            if op in ('==', 'eq'):
                return any(c['key'] == key and c['value'].equals(fprem['value']) for c in rule['conclusions'])
            if op == 'in':
                return any(c['key'] == key and any(c['value'].equals(iv) for iv in fprem['in_values']) for c in rule['conclusions'])
            return True

        def _prem_exhausted(prem: dict[str, Any]) -> bool:
            pk = prem['key']
            if pk in known_done:
                return True
            if pk in params and params[pk]['askable']:
                return False
            return not any(ri not in tried_rules and _matches_filter(rules[ri], pk, prem) for ri in concl_rules.get(pk, ()))

        def _rule_rejected(rule: dict[str, Any]) -> bool:
            return any(_prem_exhausted(p) and (not (res := _eval_prem_cf(p))[0] or res[1] <= CF_CUTOFF) for p in rule['premises'])

        def _subtree_cost(key: str, fprem: dict[str, Any] | None, seen: set[str]) -> tuple[int, int]:
            if key in known_done or (exists(fprem) and _prem_exhausted(fprem)):
                return 0, 0
            if key in seen:
                return COST_INF, 1
            if key in params and params[key]['ask_first']:
                return params[key]['cost'], 0
            ridxs = concl_rules.get(key, ())
            if not ridxs:
                return (params[key]['cost'], 0) if (key in params and params[key]['askable']) else (0, 1)
            seen.add(key)
            best, any_live = COST_INF, False
            for ri in ridxs:
                if ri not in tried_rules and _matches_filter(rules[ri], key, fprem) and not _rule_rejected(rules[ri]):
                    any_live = True
                    best = min(best, _rule_cost(rules[ri], seen))
            seen.discard(key)
            if any_live:
                return best, 1
            return (params[key]['cost'], 0) if (key in params and params[key]['askable']) else (0, 1)

        def _rule_cost(rule: dict[str, Any], seen: set[str]) -> int:
            unk = [p for p in rule['premises'] if p['key'] not in known_done and not _prem_exhausted(p)]
            return min((_subtree_cost(p['key'], p, seen)[0] for p in unk), default = 0)

        def _goal_unbeatable(key: str, remaining: Sequence[int]) -> bool:
            pos = [(fv, cf) for fv, cf in known_values.get(key, ()) if cf > CF_CUTOFF]
            if not pos:
                return False
            top_val, top_cf = max(pos, key = lambda x: x[1])
            alt_max = {fv.to_str(): cf for fv, cf in known_values[key] if not fv.equals(top_val) and cf > 0.0}
            for ri in remaining:
                if ri in tried_rules or rules[ri]['cf'] <= CF_CUTOFF or _rule_rejected(rules[ri]):
                    continue
                for c in rules[ri]['conclusions']:
                    if c['key'] == key and not c['value'].equals(top_val):
                        vk = c['value'].to_str()
                        alt_max[vk] = combine_cf(alt_max.get(vk, 0.0), rules[ri]['cf'])
            return all(cf <= top_cf + CF_EPS for cf in alt_max.values())

        def _try_ask(key: str) -> bool:
            nonlocal pending_q
            if known_values.get(key):
                return True
            if key in asked_unknown or not interactive or key not in params or not params[key]['askable']:
                return False
            p = params[key]
            pending_q = dict(
                key = key, context = p['context_name'], param = p['name'],
                question = p['question'], kind = p['kind'], valid_values = list(p['valid_values']),
                why_chain = [dict(wf) for wf in why_stack],
            )
            return True

        def _apply_concluding(key: str, fprem: dict[str, Any] | None = None) -> bool:
            ridxs = list(concl_rules.get(key, ()))
            if not ridxs:
                return False
            if opt_order and len(ridxs) > 1:
                seen_c: set[str] = set()
                costs = [(_rule_cost(rules[ri], seen_c), i) for i, ri in enumerate(ridxs)]
                ridxs = [ridxs[i] for i in sorted(range(len(ridxs)), key = lambda i: costs[i])]

            derived = False
            for pos, ri in enumerate(ridxs):
                if ri in tried_rules:
                    continue
                rule = rules[ri]
                if rule['id'] in applied_rules or not rule['premises'] or _rule_rejected(rule):
                    tried_rules.add(ri)
                    continue
                if not _matches_filter(rule, key, fprem):
                    continue
                if stop_concl and _goal_unbeatable(key, ridxs[pos:]):
                    return True

                prem_cf, max_phop, prem_traces, matched_ev, failed = 1.0, 0, [], [], False
                why_stack.append(dict(goal = key, rule_id = rule['id'], rule_name = rule['name']))

                p_order = list(range(len(rule['premises'])))
                if opt_order and len(p_order) > 1:
                    seen_p: set[str] = set()
                    pcosts = [(*_subtree_cost(rule['premises'][pi]['key'], rule['premises'][pi], seen_p), pi) for pi in p_order]
                    p_order.sort(key = lambda pi: pcosts[pi])

                for pi in p_order:
                    prem = rule['premises'][pi]
                    _find_out(prem['key'], prem)
                    if exists(pending_q):
                        why_stack.pop()
                        return False
                    known, ev_cf, mval = _eval_prem_cf(prem)
                    if not known or (prem_cf := min(prem_cf, ev_cf)) <= CF_CUTOFF:
                        failed = True
                        break
                    max_phop = max(max_phop, param_hops.get(prem['key'], 0))
                    r_cf = round(ev_cf, CF_ROUND_DIGITS)
                    prem_traces.append(dict(key = prem['key'], op = prem['op'], cf = r_cf))
                    matched_ev.append(dict(key = prem['key'], op = prem['op'], matched_value = mval, cf = r_cf))

                why_stack.pop()
                tried_rules.add(ri)
                if failed or abs(eff_cf := prem_cf * rule['cf']) <= CF_CUTOFF:
                    continue

                rule_hop = max_phop + 1
                applied_rules.add(rule['id'])
                for c in rule['conclusions']:
                    ck, cs = c['key'], c['value'].to_str()
                    comb = _add_known(ck, c['value'], eff_cf)
                    param_hops[ck] = max(param_hops.get(ck, 0), rule_hop)
                    step = dict(
                        rule_id = rule['id'], rule_name = rule['name'], target = ck, value = cs,
                        premise_cf = round(prem_cf, CF_ROUND_DIGITS), rule_cf = round(rule['cf'], CF_ROUND_DIGITS),
                        effective_cf = round(eff_cf, CF_ROUND_DIGITS), combined_cf = round(comb, CF_ROUND_DIGITS),
                        hop = rule_hop, premises = prem_traces, rationale = rule['rationale'],
                    )
                    if rule['citation']:
                        step['citation'] = rule['citation']
                    if rule['quote']:
                        step['quote'] = rule['quote']
                    how_trace.append(step)
                    if self.record_traces:
                        dst = f'{ck}={cs}'
                        trace_steps.append((
                            'backward', rule_hop, rule['id'], rule['name'], 'conclude', ck, cs,
                            round(comb, CF_ROUND_DIGITS), 0, json.dumps(matched_ev), json.dumps([dst]),
                            rule['citation'], rule['quote'],
                        ))
                        for me in matched_ev:
                            src = f"{me['key']}={me['matched_value']}" if me['matched_value'] else me['key']
                            trace_edges.append((src, dst, rule['id'], rule_hop, 'conclude'))
                    derived = True
            return derived

        def _find_out(key: str, fprem: dict[str, Any] | None = None):
            if exists(pending_q) or key in known_done or key in visiting:
                return
            if stop_concl and exists(fprem):
                known, ev_cf, _ = _eval_prem_cf(fprem)
                if known and ev_cf > CF_CUTOFF:
                    return
            visiting.add(key)
            pdef = params.get(key)
            ask_first, askable = (pdef['ask_first'], pdef['askable']) if exists(pdef) else (False, False)
            if ask_first:
                resolved = _try_ask(key)
                if not exists(pending_q) and not resolved:
                    resolved = _apply_concluding(key, fprem)
            else:
                resolved = _apply_concluding(key, fprem)
                if not exists(pending_q) and not resolved:
                    resolved = _try_ask(key)
            visiting.discard(key)
            if not exists(pending_q):
                all_tried = all(ri in tried_rules for ri in concl_rules.get(key, ()))
                if (not exists(fprem) or all_tried) and (resolved or not interactive or not askable or key in asked_unknown):
                    known_done.add(key)

        if not goals:
            for ctx in contexts:
                for pn in ctx['initial_data']:
                    _find_out(f"{ctx['name']}.{pn}")
                    if exists(pending_q):
                        break
                if exists(pending_q):
                    break
                for pn in ctx['goals']:
                    gk = f"{ctx['name']}.{pn}"
                    goals.append(gk)
                    _find_out(gk)
                    if exists(pending_q):
                        break
                if exists(pending_q):
                    break
        else:
            for gk in goals:
                _find_out(gk)
                if exists(pending_q):
                    break

        def _val_list(vals: Sequence[tuple[_FactVal, float]], cutoff: float = -1.0) -> list[dict[str, Any]]:
            return [
                dict(value = fv.value, cf = round(cf, CF_ROUND_DIGITS))
                for fv, cf in sorted(vals, key = lambda kv: kv[1], reverse = True)
                if cutoff < 0.0 or abs(cf) > cutoff
            ]

        goal_findings = {gk: _val_list(known_values.get(gk, ()), CF_CUTOFF) for gk in goals}
        max_hop = max((st['hop'] for st in how_trace), default = 0)

        def _inspect_blocked(prem: dict[str, Any], seen: set[str]) -> tuple[bool, set[str]]:
            pk = prem['key']
            known, ev_cf, _ = _eval_prem_cf(prem)
            if known and ev_cf > CF_CUTOFF:
                return False, set()
            if pk in asked_unknown:
                return False, {pk}
            ridxs = concl_rules.get(pk, ())
            if not ridxs:
                if known and ev_cf <= CF_CUTOFF:
                    return True, set()
                return (False, {pk}) if (pk in params and params[pk]['askable']) else (True, set())
            if pk in seen:
                return True, set()
            seen.add(pk)
            any_unblocked, missing = False, set()
            for ri in ridxs:
                if not _matches_filter(rules[ri], pk, prem):
                    continue
                hard_false, rmiss = False, set()
                for sp in rules[ri]['premises']:
                    shf, sm = _inspect_blocked(sp, seen)
                    if shf:
                        hard_false = True
                        break
                    rmiss |= sm
                if not hard_false:
                    any_unblocked, missing = True, missing | rmiss
            seen.discard(pk)
            return (not any_unblocked), missing

        blocked: dict[str, list[dict[str, Any]]] = {}
        if not exists(pending_q):
            for gk in goals:
                if goal_findings[gk]:
                    continue
                entries = []
                for ri in concl_rules.get(gk, ()):
                    rule, hard_false, b_prems, miss = rules[ri], False, [], set()
                    for prem in rule['premises']:
                        shf, sm = _inspect_blocked(prem, set())
                        if shf:
                            hard_false = True
                            break
                        if sm:
                            if prem['key'] not in b_prems:
                                b_prems.append(prem['key'])
                            miss |= sm
                    if not hard_false and miss:
                        cand_val = next((c['value'].to_str() for c in rule['conclusions'] if c['key'] == gk), '')
                        entries.append(dict(
                            rule_id = rule['id'], rule_name = rule['name'], candidate_value = cand_val,
                            blocked_premises = b_prems, missing_inputs = sorted(miss),
                        ))
                if entries:
                    blocked[gk] = entries

        status = 'needs_input' if exists(pending_q) else ('concluded' if any(goal_findings[g] for g in goals) else 'undetermined')
        self._record_trace(
            'backward', handle, kb_id, kb_name, status,
            dict(goals = goals, rules_fired = len(how_trace), max_hop = max_hop, goal_findings = goal_findings),
            trace_steps, trace_edges,
        )
        return json.dumps(dict(
            status = status, next_question = pending_q, goal_findings = goal_findings, blocked_goals = blocked,
            known_values = {k: _val_list(known_values[k]) for k in sorted(known_values)},
            how_trace = how_trace, rules_fired = len(how_trace), max_hop = max_hop,
        ))

    # 2. hypothesis scoring engine (sql-backed internist-1 + forward rules)

    @staticmethod
    def _default_infer_config() -> dict[str, Any]:
        return dict(
            conclude_margin = DEFAULT_CONCLUDE_MARGIN, min_positive_score = DEFAULT_MIN_POSITIVE_SCORE,
            rule_score_scale = DEFAULT_RULE_SCORE_SCALE, max_conclusions = DEFAULT_MAX_CONCLUSIONS,
            max_active_hypotheses = 0, causal_bonus_causes = DEFAULT_BONUS_CAUSES,
            causal_bonus_predisposes = DEFAULT_BONUS_PREDISPOSES, competitor_overlap_threshold = DEFAULT_OVERLAP_THRESHOLD,
            competitor_score_window = DEFAULT_COMPETITOR_WINDOW, penalize_derived_unexplained = False,
            unexplained_penalty_scale = 1.0, rule_conclude_cf = 0.0,
            rule_out_evoking_weight = DEFAULT_RULE_OUT_EVOKING_WEIGHT,
            require_rule_to_conclude = False, deduplicate_subsumed_implies = True,
        )

    @staticmethod
    def _apply_infer_config(cfg: dict[str, Any], raw: dict[str, Any]):
        if not isinstance(raw, dict):
            raise ValueError('infer config must be a json object')
        for k in (
            'conclude_margin', 'min_positive_score', 'rule_score_scale', 'causal_bonus_causes',
            'causal_bonus_predisposes', 'competitor_overlap_threshold', 'competitor_score_window',
            'unexplained_penalty_scale', 'rule_conclude_cf', 'rule_out_evoking_weight',
        ):
            if exists(raw.get(k)):
                cfg[k] = finite_float(raw[k], k)
        cfg['competitor_overlap_threshold'] = clamp(cfg['competitor_overlap_threshold'], 0.0, 1.0)
        cfg['competitor_score_window'] = max(0.0, cfg['competitor_score_window'])
        cfg['unexplained_penalty_scale'] = max(0.0, cfg['unexplained_penalty_scale'])
        cfg['rule_conclude_cf'] = clamp(cfg['rule_conclude_cf'], 0.0, CF_MAX)
        cfg['rule_out_evoking_weight'] = max(0.0, cfg['rule_out_evoking_weight'])
        if exists(raw.get('max_conclusions')):
            cfg['max_conclusions'] = max(1, int(raw['max_conclusions']))
        if exists(raw.get('max_active_hypotheses')):
            cfg['max_active_hypotheses'] = max(0, int(raw['max_active_hypotheses']))
        for bk in ('penalize_derived_unexplained', 'require_rule_to_conclude', 'deduplicate_subsumed_implies'):
            if exists(raw.get(bk)):
                cfg[bk] = bool(raw[bk])

    def _compile_hypothesis_kb_to_db(self, kb_json: str) -> int:
        root = json.loads(kb_json)
        if not isinstance(root, dict):
            raise ValueError('hypothesis kb must be a json object')

        fp = canonical_fingerprint(root)
        existing = self.adapter.fetchone('SELECT kb_id FROM h_kbs WHERE kb_fingerprint = ?', (fp,))
        if exists(existing):
            return int(existing[0])

        def_cfg = self._default_infer_config()
        if exists(root.get('config')):
            self._apply_infer_config(def_cfg, root['config'])

        finding_index: dict[str, int] = {}
        finding_rows, finding_nodes, has_ev_groups = [], [], False
        for fid, v in iter_keyed(root.get('findings') or {}):
            if fid in finding_index:
                raise ValueError(f'duplicate finding id: {fid}')
            fi = len(finding_rows)
            finding_index[fid] = fi
            eg = str(v.get('evidence_group') or '')
            has_ev_groups = has_ev_groups or bool(eg)
            finding_rows.append((
                fi, fid, str(v.get('name') or fid), str(v.get('category') or 'finding'),
                opt_clamped_int(v, 'import_level', DEFAULT_FINDING_IMPORT, MIN_COST_TIER, MAX_COST_TIER),
                opt_clamped_int(v, 'cost', DEFAULT_FINDING_COST, MIN_COST_TIER, MAX_COST_TIER),
                int(str(v.get('value_type') or 'boolean') == 'numeric'),
                int(bool(v.get('derived_only', False))), int(bool(v.get('predisposing', False))), eg,
            ))
            finding_nodes.append(v)

        rel_set: set[tuple[int, str, int]] = set()
        for src_idx, v in enumerate(finding_nodes):
            src_id = finding_rows[src_idx][1]
            for rel in ('implies', 'excludes', 'requires'):
                for tid in v.get(rel) or ():
                    tstr = str(tid)
                    if tstr not in finding_index:
                        raise ValueError(f"finding '{src_id}' {rel} unknown finding '{tstr}'")
                    dst_idx = finding_index[tstr]
                    if dst_idx == src_idx:
                        raise ValueError(f"finding '{src_id}' cannot {rel} itself")
                    rel_set.add((src_idx, rel, dst_idx))
                    if rel == 'excludes':
                        rel_set.add((dst_idx, 'excludes', src_idx))

        metric_rows, seen_metrics = [], set()
        for m_ord, m in enumerate(root.get('computed_metrics') or ()):
            mid = str(m['id'])
            if mid in seen_metrics:
                raise ValueError(f'duplicate computed_metric id: {mid}')
            seen_metrics.add(mid)
            expr = _parse_math_expr(m, 'kind', 'op', 'linear', f'computed_metric.{mid}')
            metric_rows.append((m_ord, mid, str(m.get('name') or mid), json.dumps(expr), json.dumps(_math_expr_deps(expr))))

        hyp_index: dict[str, int] = {}
        hyp_rows, hyp_nodes = [], []
        for hid, v in iter_keyed(root.get('hypotheses') or {}):
            if hid in hyp_index:
                raise ValueError(f'duplicate hypothesis id: {hid}')
            hi = len(hyp_rows)
            hyp_index[hid] = hi
            hyp_rows.append((
                hi, hid, str(v.get('name') or hid), str(v.get('category') or 'general'),
                int(bool(v.get('critical', False))), int(bool(v.get('require_rule', False))),
                opt_float(v, 'conclude_threshold', 0.0, f'{hid}.conclude_threshold'),
                json.dumps([str(s) for s in (v.get('suggestions') or ())]),
            ))
            hyp_nodes.append(v)

        profile_map: dict[tuple[int, int], tuple[int, int]] = {}
        link_rows, link_seq = [], 0
        for hi, v in enumerate(hyp_nodes):
            hid = hyp_rows[hi][1]
            for pe in v.get('profile') or ():
                pfid = str(pe['finding_id'])
                if pfid not in finding_index:
                    raise ValueError(f"hypothesis '{hid}' profile references unknown finding '{pfid}'")
                profile_map[(hi, finding_index[pfid])] = (
                    opt_clamped_int(pe, 'evoking', DEFAULT_PROFILE_EVOKING, MIN_WEIGHT_TIER, MAX_WEIGHT_TIER),
                    opt_clamped_int(pe, 'frequency', DEFAULT_PROFILE_FREQ, MIN_COST_TIER, MAX_WEIGHT_TIER),
                )
            for lnk in v.get('links') or ():
                tid = str(lnk['target_id'])
                if tid not in hyp_index:
                    raise ValueError(f"hypothesis '{hid}' link references unknown target hypothesis '{tid}'")
                ti = hyp_index[tid]
                if ti == hi:
                    raise ValueError(f"hypothesis '{hid}' cannot link to itself")
                kind = str(lnk.get('kind') or 'predisposes')
                def_b = dict(causes = DEFAULT_BONUS_CAUSES, predisposes = DEFAULT_BONUS_PREDISPOSES).get(kind, DEFAULT_BONUS_ASSOCIATED)
                bonus = opt_float(lnk, 'bonus', def_b, f'{tid}.bonus')
                rev_bonus = opt_float(lnk, 'reverse_bonus', bonus * DEFAULT_REVERSE_CAUSAL_SCALE, f'{tid}.reverse_bonus')
                link_rows.append((link_seq, hi, ti, 'forward', kind, bonus))
                link_seq += 1
                if rev_bonus > 0.0:
                    link_rows.append((link_seq, ti, hi, 'reverse', f'caused_by_{kind}', rev_bonus))
                    link_seq += 1

        rule_rows, cond_rows, seen_rules = [], [], set()
        for ri, r in enumerate(root.get('rules') or ()):
            rid = str(r['id'])
            if rid in seen_rules:
                raise ValueError(f'duplicate hypothesis rule id: {rid}')
            seen_rules.add(rid)

            def _parse_conds(field_name: str, grp: str) -> int:
                items = r.get(field_name) or ()
                for ci, c in enumerate(items):
                    fid = str(c['finding_id'])
                    op = _HYP_OP_MAP.get(str(c.get('op', 'present')).lower())
                    if not exists(op):
                        raise ValueError(f"unknown hypothesis condition operator: {c.get('op')}")
                    if op in ('present', 'absent', 'not_present') and fid not in finding_index:
                        raise ValueError(f"hypothesis rule '{rid}' condition references unknown finding '{fid}'")
                    if op in _NUM_OPS:
                        if not exists(c.get('value')):
                            raise ValueError(f"hypothesis rule '{rid}' numeric condition '{fid}' missing 'value'")
                        thr = finite_float(c['value'], f'{rid}.{fid}')
                    else:
                        thr = opt_float(c, 'value', 0.0, f'{rid}.{fid}')
                    cond_rows.append((ri, grp, ci, fid, finding_index.get(fid, -1), op, int(op in _NUM_OPS), thr))
                return len(items)

            if _parse_conds('conditions', 'all') + _parse_conds('any_conditions', 'any') == 0:
                raise ValueError(f"hypothesis rule '{rid}' must define at least one condition or any_condition")

            df_raw, th_raw = r.get('derive_finding'), r.get('target_hypothesis_id')
            if exists(df_raw) and str(df_raw) not in finding_index:
                raise ValueError(f"hypothesis rule '{rid}' derive_finding references unknown finding '{df_raw}'")
            if exists(th_raw) and str(th_raw) not in hyp_index:
                raise ValueError(f"hypothesis rule '{rid}' target_hypothesis_id references unknown hypothesis '{th_raw}'")
            cf_val = opt_float(r, 'cf', 0.0, f'{rid}.cf')
            if not (CF_MIN <= cf_val <= CF_MAX):
                raise ValueError(f"hypothesis rule '{rid}' cf must be in [{CF_MIN}, {CF_MAX}], got {cf_val}")
            cite, qt = parse_provenance(r)
            rule_rows.append((
                ri, rid, str(r.get('name') or rid), max(0, int(r.get('min_match', 0) or 0)),
                finding_index[str(df_raw)] if exists(df_raw) else -1,
                hyp_index[str(th_raw)] if exists(th_raw) else -1,
                cf_val, int(bool(r.get('conclude', False))),
                str(r.get('evidence_group') or ''), str(r.get('alert_level') or 'none'),
                str(r.get('recommendation') or ''), str(r.get('rationale') or ''), cite, qt,
            ))

        num_words = max(1, (len(finding_rows) + WORD_MASK) // WORD_BITS)
        has_implies = int(any(rk == 'implies' for _, rk, _ in rel_set))
        with self.adapter.transaction():
            kb_id = self._next_id('h_kbs', 'kb_id')
            self.adapter.execute(
                'INSERT INTO h_kbs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (kb_id, fp, str(root.get('name') or 'unnamed_hypothesis_kb'), str(root.get('version') or '0.1.0'),
                 num_words, int(has_ev_groups), json.dumps(def_cfg), int(bool(metric_rows)),
                 int(any(row[5] == 'not_present' for row in cond_rows)), int(bool(link_rows)), has_implies, int(bool(rel_set))),
            )
            self._insert_kb_rows('h_findings', 'finding_idx, finding_id, name, category, import_level, cost, is_numeric, derived_only, predisposing, evidence_group', kb_id, finding_rows)
            self._insert_kb_rows('h_finding_relations', 'src_idx, rel_kind, dst_idx', kb_id, sorted(rel_set))
            if has_implies:
                self.adapter.execute(
                    "WITH RECURSIVE tc(f, a) AS ("
                    "  SELECT src_idx, dst_idx FROM h_finding_relations WHERE kb_id = ? AND rel_kind = 'implies'"
                    "  UNION"
                    "  SELECT tc.f, r.dst_idx FROM tc JOIN h_finding_relations r ON r.kb_id = ? AND r.rel_kind = 'implies' AND r.src_idx = tc.a"
                    ") INSERT INTO h_finding_implies_closure (kb_id, finding_idx, ancestor_idx) "
                    "SELECT ?, f, a FROM tc WHERE f != a ON CONFLICT (kb_id, finding_idx, ancestor_idx) DO NOTHING",
                    (kb_id, kb_id, kb_id),
                )
            self._insert_kb_rows('h_computed_metrics', 'metric_order, metric_id, name, expr_json, deps_json', kb_id, metric_rows)
            self._insert_kb_rows('h_hypotheses', 'hyp_idx, hyp_id, name, category, critical, require_rule, conclude_threshold, suggestions_json', kb_id, hyp_rows)
            self._insert_kb_rows('h_profiles', 'hyp_idx, finding_idx, evoking, frequency', kb_id, [(hi, fi, ev, fr) for (hi, fi), (ev, fr) in profile_map.items()])
            self._insert_kb_rows('h_links', 'link_seq, src_hyp_idx, dst_hyp_idx, direction, kind, bonus', kb_id, link_rows)
            self._insert_kb_rows('h_rules', 'rule_idx, rule_id, name, min_match, derive_finding_idx, target_hyp_idx, cf, conclude, evidence_group, alert_level, recommendation, rationale, citation, quote', kb_id, rule_rows)
            self._insert_kb_rows('h_rule_conditions', 'rule_idx, cond_group, cond_idx, finding_id, finding_idx, op, is_num_op, threshold', kb_id, cond_rows)
        if len(profile_map) >= 500 or len(rule_rows) >= 50:
            cur = self.adapter.execute('ANALYZE h_findings, h_profiles, h_rules, h_rule_conditions')
            cur.close()
        return kb_id

    def _get_h_kb_meta(self, kb_id: int) -> tuple[str, bool, dict[str, Any], bool, bool, bool, bool, bool]:
        meta = self._h_kb_meta.get(kb_id)
        if not exists(meta):
            r = self.adapter.fetchone(
                'SELECT name, has_evidence_groups, default_config_json, has_metrics, has_not_present, has_links, has_implies, has_relations FROM h_kbs WHERE kb_id = ?',
                (kb_id,),
            )
            meta = (str(r[0]), bool(r[1]), json.loads(r[2]), bool(r[3]), bool(r[4]), bool(r[5]), bool(r[6]), bool(r[7]))
            self._h_kb_meta[kb_id] = meta
        return meta

    def _get_h_handle_kb(self, handle: int) -> int:
        kb_id = self._h_handle_kb.get(handle)
        if not exists(kb_id):
            row = self.adapter.fetchone('SELECT kb_id FROM h_handles WHERE handle_id = ?', (handle,))
            if not exists(row):
                raise ValueError(f'invalid hypothesis engine handle: {handle}')
            kb_id = int(row[0])
            self._h_handle_kb[handle] = kb_id
        return kb_id

    def create_hypothesis_engine(self, kb_json: str) -> int:
        kb_id = self._compile_hypothesis_kb_to_db(kb_json)
        with self.adapter.transaction():
            hid = self._next_id('h_handles', 'handle_id')
            self.adapter.execute('INSERT INTO h_handles (handle_id, kb_id) VALUES (?, ?)', (hid, kb_id))
        self._h_handle_kb[hid] = kb_id
        return hid

    def reload_hypothesis_engine(self, handle: int, kb_json: str) -> bool:
        self._get_h_handle_kb(handle)
        kb_id = self._compile_hypothesis_kb_to_db(kb_json)
        with self.adapter.transaction():
            self.adapter.execute('UPDATE h_handles SET kb_id = ? WHERE handle_id = ?', (kb_id, handle))
        self._h_handle_kb[handle] = kb_id
        return True

    def hypothesis_stats_json(self, handle: int) -> str:
        kb_id = self._get_h_handle_kb(handle)
        name, version, num_words = self.adapter.fetchone('SELECT name, version, num_words FROM h_kbs WHERE kb_id = ?', (kb_id,))
        cnt = lambda tbl: int(self.adapter.fetchone(f'SELECT COUNT(*) FROM {tbl} WHERE kb_id = ?', (kb_id,))[0])
        return json.dumps(dict(
            name = name, version = version, num_findings = cnt('h_findings'), num_hypotheses = cnt('h_hypotheses'),
            num_rules = cnt('h_rules'), num_computed_metrics = cnt('h_computed_metrics'), bitset_words = int(num_words),
        ))

    def _fetch_h_findings_meta(self, kb_id: int, fidxs: Sequence[int]) -> dict[int, dict[str, Any]]:
        if not fidxs:
            return {}
        return {
            int(fi): dict(id = fid, name = fn, import_level = imp, cost = cost, derived_only = bool(do), predisposing = bool(pr), evidence_group = eg)
            for fi, fid, fn, imp, cost, do, pr, eg in self._query_in(
                'SELECT finding_idx, finding_id, name, import_level, cost, derived_only, predisposing, evidence_group FROM h_findings WHERE kb_id = ? AND finding_idx IN',
                fidxs, prefix_params = (kb_id,),
            )
        }

    def _attach_h_rule_conds(self, kb_id: int, rules_map: dict[int, dict[str, Any]]):
        if not rules_map:
            return
        for ri, grp, fid, fidx, op, thr in self._query_in(
            'SELECT rule_idx, cond_group, finding_id, finding_idx, op, threshold FROM h_rule_conditions WHERE kb_id = ? AND rule_idx IN',
            list(rules_map), 'ORDER BY rule_idx ASC, cond_idx ASC', prefix_params = (kb_id,),
        ):
            rules_map[ri]['conditions' if grp == 'all' else 'any_conditions'].append(
                dict(finding_id = fid, finding_idx = fidx, op = op, value = float(thr)),
            )

    def _run_hypothesis_forward_sql(self, kb_id: int, case_input: str | dict[str, Any]) -> dict[str, Any]:
        node = case_input if isinstance(case_input, dict) else (json.loads(case_input) if case_input else {})
        if not isinstance(node, dict):
            raise ValueError('case input must be a json object')

        present_ids = [str(x) for x in (node.get('present') or ())]
        absent_ids = [str(x) for x in (node.get('absent') or ())]
        present_cfs = {str(k): clamp(finite_float(v, f'present_cfs.{k}'), CF_MIN, CF_MAX) for k, v in (node.get('present_cfs') or {}).items()}
        measurements = {str(k): finite_float(v, f'measurements.{k}') for k, v in (node.get('measurements') or {}).items()}
        ext_hyp_cfs = {str(k): clamp(finite_float(v, f'hypothesis_cfs.{k}'), CF_MIN, CF_MAX) for k, v in (node.get('hypothesis_cfs') or {}).items()}

        _, _, _, has_metrics, has_not_present, _, _, has_relations = self._get_h_kb_meta(kb_id)

        all_meas, computed_values, metric_hop = dict(measurements), {}, {}
        if has_metrics and measurements:
            metrics_parsed = self._h_metrics_cache.get(kb_id)
            if not exists(metrics_parsed):
                rows = self.adapter.fetchall('SELECT metric_id, expr_json FROM h_computed_metrics WHERE kb_id = ? ORDER BY metric_order ASC', (kb_id,))
                metrics_parsed = [(mid, json.loads(ej)) for mid, ej in rows]
                self._h_metrics_cache[kb_id] = metrics_parsed
            computed_set: set[str] = set()
            lookup = lambda n: (True, all_meas[n], metric_hop.get(n, 0)) if n in all_meas else (False, 0.0, 0)
            for _ in range(max(1, len(metrics_parsed))):
                changed = False
                for mid, expr in metrics_parsed:
                    if mid in computed_set:
                        continue
                    ok, val, dhop = _eval_math_expr(expr, lookup)
                    if ok:
                        computed_values[mid] = all_meas[mid] = val
                        metric_hop[mid] = dhop + 1
                        computed_set.add(mid)
                        changed = True
                if not changed:
                    break

        input_fids = list(dict.fromkeys([*present_ids, *absent_ids, *present_cfs]))
        fid_to_idx = dict(self._query_in('SELECT finding_id, finding_idx FROM h_findings WHERE kb_id = ? AND finding_id IN', input_fids, prefix_params = (kb_id,))) if input_fids else {}

        finding_cf: dict[int, float] = {}
        init_present: set[int] = set()
        unknown_findings: list[str] = []
        for pid in present_ids:
            if pid in fid_to_idx:
                fi = fid_to_idx[pid]
                finding_cf[fi] = 1.0
                init_present.add(fi)
            else:
                unknown_findings.append(pid)
        for pid, cf in present_cfs.items():
            if pid in fid_to_idx:
                fi = fid_to_idx[pid]
                finding_cf[fi] = cf
                if cf > CF_CUTOFF:
                    init_present.add(fi)
        for aid in absent_ids:
            if aid in fid_to_idx and finding_cf.get(fid_to_idx[aid], 0.0) <= CF_CUTOFF:
                finding_cf[fid_to_idx[aid]] = -1.0

        hyp_rule_cf: dict[int, float] = {}
        if ext_hyp_cfs:
            for hid, hi in self._query_in('SELECT hyp_id, hyp_idx FROM h_hypotheses WHERE kb_id = ? AND hyp_id IN', list(ext_hyp_cfs), prefix_params = (kb_id,)):
                hyp_rule_cf[hi] = combine_cf(hyp_rule_cf.get(hi, 0.0), ext_hyp_cfs[hid])

        rel_fwd: dict[int, list[tuple[str, int]]] = {}
        rel_rev: dict[int, list[int]] = {}

        def _propagate_relations(f_cf: dict[int, float]):
            if not has_relations:
                return
            queue = [fi for fi, cf in f_cf.items() if cf > CF_CUTOFF or cf < CF_REJECT]
            in_q, head, max_pops = set(queue), 0, max(256, len(f_cf) * 8 + 256)
            while head < len(queue) and head < max_pops:
                if head == 0 or queue[head] not in rel_fwd:
                    missing = [fi for fi in queue[head:] if fi not in rel_fwd]
                    if missing:
                        for fi in missing:
                            rel_fwd[fi], rel_rev[fi] = [], []
                        for src, rk, dst in self._query_in(
                            "SELECT src_idx, rel_kind, dst_idx FROM h_finding_relations WHERE kb_id = ? AND rel_kind IN ('implies', 'excludes') AND src_idx IN",
                            missing, prefix_params = (kb_id,),
                        ):
                            rel_fwd[src].append((rk, dst))
                        for src, dst in self._query_in(
                            "SELECT src_idx, dst_idx FROM h_finding_relations WHERE kb_id = ? AND rel_kind = 'implies' AND dst_idx IN",
                            missing, prefix_params = (kb_id,),
                        ):
                            rel_rev[dst].append(src)
                fi = queue[head]
                head += 1
                in_q.discard(fi)
                cf = f_cf.get(fi, 0.0)
                if cf > CF_CUTOFF:
                    for rk, dst in rel_fwd.get(fi, ()):
                        if rk == 'implies' and f_cf.get(dst, 0.0) < cf - CF_EPS:
                            f_cf[dst] = cf
                            if dst not in in_q:
                                queue.append(dst)
                                in_q.add(dst)
                        elif rk == 'excludes' and f_cf.get(dst, 0.0) <= CF_CUTOFF and f_cf.get(dst, 0.0) > -cf + CF_EPS:
                            f_cf[dst] = -cf
                            if dst not in in_q:
                                queue.append(dst)
                                in_q.add(dst)
                elif cf < CF_REJECT:
                    for sub in rel_rev.get(fi, ()):
                        if f_cf.get(sub, 0.0) <= CF_CUTOFF and f_cf.get(sub, 0.0) > cf + CF_EPS:
                            f_cf[sub] = cf
                            if sub not in in_q:
                                queue.append(sub)
                                in_q.add(sub)

        _propagate_relations(finding_cf)
        base_f_cf, base_h_cf = dict(finding_cf), dict(hyp_rule_cf)

        loaded_rules: dict[int, dict[str, Any]] = {}
        queried_fidxs: set[int] = set()

        def _load_rules(ridxs: Sequence[int]):
            needed = [ri for ri in ridxs if ri not in loaded_rules]
            if not needed:
                return
            fresh: dict[int, dict[str, Any]] = {}
            for ri, rid, rn, mm, dfi, thi, cf, con, eg, al, rec, rat, ci, qt in self._query_in(
                'SELECT rule_idx, rule_id, name, min_match, derive_finding_idx, target_hyp_idx, cf, conclude, evidence_group, alert_level, recommendation, rationale, citation, quote FROM h_rules WHERE kb_id = ? AND rule_idx IN',
                needed, prefix_params = (kb_id,),
            ):
                fresh[ri] = loaded_rules[ri] = dict(
                    idx = ri, id = rid, name = rn, min_match = mm, derive_finding_idx = dfi, target_hyp_idx = thi,
                    cf = float(cf), conclude = bool(con), evidence_group = eg, alert_level = al,
                    recommendation = rec, rationale = rat, citation = ci, quote = qt, conditions = [], any_conditions = [],
                )
            self._attach_h_rule_conds(kb_id, fresh)

        init_ridxs: set[int] = set()
        if has_not_present:
            np_rules = self._h_not_present_cache.get(kb_id)
            if not exists(np_rules):
                np_rules = sorted({ri for (ri,) in self.adapter.fetchall("SELECT rule_idx FROM h_rule_conditions WHERE kb_id = ? AND op = 'not_present'", (kb_id,))})
                self._h_not_present_cache[kb_id] = np_rules
            init_ridxs.update(np_rules)
        if all_meas:
            init_ridxs.update(ri for (ri,) in self._query_in('SELECT rule_idx FROM h_rule_conditions WHERE kb_id = ? AND is_num_op = 1 AND finding_id IN', list(all_meas), prefix_params = (kb_id,)))

        def _expand_rules(f_cf: dict[int, float]):
            new_f = [fi for fi, cf in f_cf.items() if (cf > CF_CUTOFF or cf < CF_REJECT) and fi not in queried_fidxs]
            if not new_f:
                return
            queried_fidxs.update(new_f)
            _load_rules(sorted({ri for (ri,) in self._query_in('SELECT rule_idx FROM h_rule_conditions WHERE kb_id = ? AND finding_idx IN', new_f, prefix_params = (kb_id,))}))

        _load_rules(sorted(init_ridxs))
        _expand_rules(finding_cf)

        finding_hop: dict[int, int] = {}
        rule_fired: dict[int, bool] = {}
        rule_prem_cf: dict[int, float] = {}
        rule_eff_cf: dict[int, float] = {}
        rule_hop: dict[int, int] = {}
        rule_matched: dict[int, list[str]] = {}
        fired_order: list[int] = []

        def _eval_cond(c: dict[str, Any]) -> tuple[bool, float, int]:
            op, fi = c['op'], c['finding_idx']
            if op == 'present':
                cf = finding_cf.get(fi, 0.0)
                return (True, cf, finding_hop.get(fi, 0)) if (fi >= 0 and cf > CF_CUTOFF) else (False, 0.0, 0)
            if op == 'absent':
                cf = finding_cf.get(fi, 0.0)
                return (True, abs(cf), finding_hop.get(fi, 0)) if (fi >= 0 and cf < CF_REJECT) else (False, 0.0, 0)
            if op == 'not_present':
                return (True, 1.0, 0) if (fi >= 0 and finding_cf.get(fi, 0.0) <= CF_CUTOFF) else (False, 0.0, 0)
            fid = c['finding_id']
            if fid in all_meas and num_cmp(op, all_meas[fid], c['value']):
                return True, 1.0, metric_hop.get(fid, 0)
            return False, 0.0, 0

        for _ in range(MAX_FORWARD_PASSES):
            changed = False
            for ri in sorted(loaded_rules):
                rule = loaded_rules[ri]
                conds, any_conds = rule['conditions'], rule['any_conditions']
                if not conds and not any_conds:
                    continue
                matched_cfs, matched_labels, max_h, need_all, all_ok = [], [], 0, rule['min_match'] <= 0, True
                for c in conds:
                    ok, cf, h = _eval_cond(c)
                    if ok:
                        matched_cfs.append(cf)
                        matched_labels.append(c['finding_id'])
                        max_h = max(max_h, h)
                    elif need_all:
                        all_ok = False
                        break

                any_ok, best_any_cf, best_any_hop, best_any_lbl = not any_conds, 0.0, 0, ''
                if all_ok and any_conds:
                    for c in any_conds:
                        ok, cf, h = _eval_cond(c)
                        if ok and (not any_ok or cf > best_any_cf):
                            any_ok, best_any_cf, best_any_hop, best_any_lbl = True, cf, h, c['finding_id']
                    if any_ok:
                        matched_labels.append(best_any_lbl)
                        max_h = max(max_h, best_any_hop)

                conds_ok = (not conds) or (all_ok and len(matched_cfs) == len(conds) if need_all else len(matched_cfs) >= rule['min_match'])
                if not (conds_ok and any_ok):
                    if rule_fired.get(ri):
                        rule_fired[ri], rule_eff_cf[ri], changed = False, 0.0, True
                    continue

                prem_cf = 1.0
                if matched_cfs:
                    matched_cfs.sort(reverse = True)
                    prem_cf = matched_cfs[(len(matched_cfs) if need_all else min(rule['min_match'], len(matched_cfs))) - 1]
                if any_conds:
                    prem_cf = min(prem_cf, best_any_cf) if matched_cfs else best_any_cf

                eff_cf = prem_cf * rule['cf'] if rule['cf'] != 0.0 else prem_cf
                hop = max_h + 1
                if not rule_fired.get(ri) or abs(eff_cf - rule_eff_cf.get(ri, 0.0)) > CF_EPS or hop != rule_hop.get(ri, 0):
                    if not rule_fired.get(ri):
                        rule_fired[ri] = True
                        if ri not in fired_order:
                            fired_order.append(ri)
                    rule_prem_cf[ri], rule_eff_cf[ri], rule_hop[ri], rule_matched[ri], changed = prem_cf, eff_cf, hop, matched_labels, True

            if not changed:
                break

            finding_cf, hyp_rule_cf, finding_hop = dict(base_f_cf), dict(base_h_cf), {}
            f_groups: dict[int, dict[str, float]] = {}
            h_groups: dict[int, dict[str, float]] = {}
            for ri in fired_order:
                if not rule_fired.get(ri):
                    continue
                rule, eff_cf, eg = loaded_rules[ri], rule_eff_cf[ri], loaded_rules[ri]['evidence_group']
                if rule['derive_finding_idx'] >= 0:
                    fi, dcf = rule['derive_finding_idx'], eff_cf if rule['cf'] != 0.0 else rule_prem_cf[ri]
                    if not eg:
                        finding_cf[fi] = combine_cf(finding_cf.get(fi, 0.0), dcf)
                    else:
                        g = f_groups.setdefault(fi, {})
                        if eg not in g or abs(dcf) > abs(g[eg]):
                            g[eg] = dcf
                    finding_hop[fi] = max(finding_hop.get(fi, 0), rule_hop[ri])
                if rule['target_hyp_idx'] >= 0 and abs(eff_cf) > CF_CUTOFF:
                    hi = rule['target_hyp_idx']
                    if not eg:
                        hyp_rule_cf[hi] = combine_cf(hyp_rule_cf.get(hi, 0.0), eff_cf)
                    else:
                        g = h_groups.setdefault(hi, {})
                        if eg not in g or abs(eff_cf) > abs(g[eg]):
                            g[eg] = eff_cf

            for fi, gtbl in f_groups.items():
                for eg in sorted(gtbl):
                    finding_cf[fi] = combine_cf(finding_cf.get(fi, 0.0), gtbl[eg])
            for hi, gtbl in h_groups.items():
                for eg in sorted(gtbl):
                    hyp_rule_cf[hi] = combine_cf(hyp_rule_cf.get(hi, 0.0), gtbl[eg])
            _propagate_relations(finding_cf)
            _expand_rules(finding_cf)

        fired_rules = [
            dict(rule = loaded_rules[ri], premise_cf = rule_prem_cf[ri], effective_cf = rule_eff_cf[ri], hop = rule_hop[ri], matched_conditions = rule_matched[ri])
            for ri in fired_order if rule_fired.get(ri)
        ]
        rule_confirmed = {fr['rule']['target_hyp_idx'] for fr in fired_rules if fr['rule']['conclude'] and fr['rule']['target_hyp_idx'] >= 0 and fr['effective_cf'] > CF_CUTOFF}
        return dict(
            finding_cf = finding_cf, hyp_rule_cf = hyp_rule_cf, rule_confirmed_hyps = rule_confirmed,
            computed_values = computed_values, all_meas = all_meas, fired_rules = fired_rules,
            derived_findings = [(fi, cf) for fi, cf in sorted(finding_cf.items()) if cf > CF_CUTOFF and fi not in init_present],
            initial_present = init_present, unknown_findings = unknown_findings,
            max_hop = max((fr['hop'] for fr in fired_rules), default = 0),
        )

    def hypothesis_infer_dict(
        self, handle: int, case_input: str | dict[str, Any], config_input: str | dict[str, Any] | None = '',
        top_k_questions: int = 5, max_cost: int = MAX_COST_TIER,
    ) -> dict[str, Any]:
        kb_id = self._get_h_handle_kb(handle)
        kb_name, has_ev_groups, def_cfg, _, _, has_links, has_implies, _ = self._get_h_kb_meta(kb_id)
        cfg = dict(def_cfg)
        if config_input:
            self._apply_infer_config(cfg, config_input if isinstance(config_input, dict) else json.loads(config_input))

        fwd = self._run_hypothesis_forward_sql(kb_id, case_input)
        finding_cf, hyp_rule_cf, rule_confirmed, all_meas = fwd['finding_cf'], fwd['hyp_rule_cf'], fwd['rule_confirmed_hyps'], fwd['all_meas']
        unexp_set = {fi for fi, cf in finding_cf.items() if cf > CF_CUTOFF}
        absent_set = {fi for fi, cf in finding_cf.items() if cf < CF_REJECT}
        rule_pos_hyps = sorted(hi for hi, cf in hyp_rule_cf.items() if cf > CF_CUTOFF)

        f_meta = self._fetch_h_findings_meta(kb_id, sorted(unexp_set | absent_set))
        implies_closure: dict[int, list[int]] = {}
        if has_implies and unexp_set and cfg['deduplicate_subsumed_implies']:
            for fi, anc in self._query_in('SELECT finding_idx, ancestor_idx FROM h_finding_implies_closure WHERE kb_id = ? AND finding_idx IN', sorted(unexp_set), prefix_params = (kb_id,)):
                implies_closure.setdefault(fi, []).append(anc)

        prof_fidxs = sorted(unexp_set | {anc for ancs in implies_closure.values() for anc in ancs})
        hyp_profiles_active: dict[int, dict[int, tuple[int, int]]] = {}
        finding_to_hyps: dict[int, list[int]] = {}
        if prof_fidxs:
            for hi, fi, ev, fr in self._query_in('SELECT hyp_idx, finding_idx, evoking, frequency FROM h_profiles WHERE kb_id = ? AND finding_idx IN', prof_fidxs, prefix_params = (kb_id,)):
                hyp_profiles_active.setdefault(hi, {})[fi] = (ev, fr)
                finding_to_hyps.setdefault(fi, []).append(hi)

        h_meta: dict[int, dict[str, Any]] = {}
        h_links: dict[int, tuple[list[tuple[int, str, float]], list[tuple[int, str, float]]]] = {}
        h_rules: dict[int, list[dict[str, Any]]] = {}

        def _ensure_h_meta(hidxs: Sequence[int]):
            missing = [hi for hi in hidxs if hi not in h_meta]
            if not missing:
                return
            for hi, hid, hname, cat, crit, req_r, cthr, sj in self._query_in(
                'SELECT hyp_idx, hyp_id, name, category, critical, require_rule, conclude_threshold, suggestions_json FROM h_hypotheses WHERE kb_id = ? AND hyp_idx IN',
                missing, prefix_params = (kb_id,),
            ):
                h_meta[hi] = dict(id = hid, name = hname, category = cat, critical = bool(crit), require_rule = bool(req_r), conclude_threshold = float(cthr), suggestions = json.loads(sj))

        def _ensure_h_links(hidxs: Sequence[int]):
            missing = [hi for hi in hidxs if hi not in h_links]
            if not missing:
                return
            for hi in missing:
                h_links[hi] = ([], [])
            if has_links:
                for src, dst, direction, kind, bonus in self._query_in(
                    'SELECT src_hyp_idx, dst_hyp_idx, direction, kind, bonus FROM h_links WHERE kb_id = ? AND src_hyp_idx IN',
                    missing, 'ORDER BY link_seq ASC', prefix_params = (kb_id,),
                ):
                    h_links[src][0 if direction == 'forward' else 1].append((dst, kind, float(bonus)))

        def _ensure_h_rules(hidxs: Sequence[int]):
            missing = [hi for hi in hidxs if hi not in h_rules]
            if not missing:
                return
            for hi in missing:
                h_rules[hi] = []
            rmap: dict[int, dict[str, Any]] = {}
            for ri, th, mm, cf in self._query_in('SELECT rule_idx, target_hyp_idx, min_match, cf FROM h_rules WHERE kb_id = ? AND target_hyp_idx IN', missing, 'ORDER BY rule_idx ASC', prefix_params = (kb_id,)):
                rmap[ri] = dict(idx = ri, target_hyp_idx = th, min_match = mm, cf = float(cf), conditions = [], any_conditions = [])
                h_rules[th].append(rmap[ri])
            self._attach_h_rule_conds(kb_id, rmap)

        def _score_all(active_set: set[int], done: set[int]) -> list[dict[str, Any]]:
            active_present = sorted(active_set)
            cand_hyps = list(dict.fromkeys(
                hi for hi in (*(h for fi in active_present for h in finding_to_hyps.get(fi, ())), *rule_pos_hyps)
                if hi not in done
            ))
            if not cand_hyps:
                return []
            cand_seen = set(cand_hyps)
            _ensure_h_meta(cand_hyps)
            if done:
                _ensure_h_links(sorted(done))

            absent_pen: dict[int, float] = {}
            if absent_set:
                abs_np = [fi for fi in absent_set if not f_meta.get(fi, {}).get('predisposing', False)]
                if abs_np:
                    for hi, fr in self._query_in(
                        f'SELECT hyp_idx, frequency FROM h_profiles WHERE kb_id = ? AND finding_idx IN ({qmarks(len(abs_np))}) AND hyp_idx IN',
                        cand_hyps, prefix_params = (kb_id, *abs_np),
                    ):
                        absent_pen[hi] = absent_pen.get(hi, 0.0) + FREQ_ABSENT_PENALTIES[fr]

            causal_by_hyp: dict[int, float] = {}
            for cid in done:
                for dst, _, bonus in (*h_links[cid][0], *h_links[cid][1]):
                    if dst in cand_seen:
                        causal_by_hyp[dst] = causal_by_hyp.get(dst, 0.0) + bonus

            dedup_imp = cfg['deduplicate_subsumed_implies']
            any_imp = dedup_imp and any(implies_closure.get(fi) for fi in active_present)
            scores = []
            for hi in cand_hyps:
                prof = hyp_profiles_active.get(hi, {})
                pos, neg = 0.0, absent_pen.get(hi, 0.0)
                grp_pos: dict[str, float] = {}
                explained: set[int] = set()
                exp_cnt = 0
                unexp_ids: list[str] = []
                suppressed_fi = {
                    (anc if EVOKING_WEIGHTS[prof[fi][0]] * finding_cf[fi] >= EVOKING_WEIGHTS[prof[anc][0]] * finding_cf[anc] else fi)
                    for fi in active_present if any_imp and fi in prof
                    for anc in implies_closure.get(fi, ()) if anc in prof
                } if any_imp else set()

                for fi in active_present:
                    fm = f_meta[fi]
                    if fi in prof:
                        if fi not in suppressed_fi:
                            contrib = EVOKING_WEIGHTS[prof[fi][0]] * finding_cf[fi]
                            eg = fm['evidence_group']
                            if not eg:
                                pos += contrib
                            elif eg not in grp_pos or contrib > grp_pos[eg]:
                                grp_pos[eg] = contrib
                        explained.add(fi)
                        exp_cnt += 1
                    elif not fm['predisposing']:
                        if dedup_imp and any(anc in prof for anc in implies_closure.get(fi, ())):
                            explained.add(fi)
                        else:
                            if cfg['penalize_derived_unexplained'] or (not fm['derived_only'] and fi in fwd['initial_present']):
                                neg += IMPORT_UNEXPLAINED_PENALTIES[fm['import_level']] * cfg['unexplained_penalty_scale']
                            unexp_ids.append(fm['id'])

                if has_ev_groups and grp_pos:
                    pos += sum(grp_pos[eg] for eg in sorted(grp_pos))
                c_bonus, rcf = causal_by_hyp.get(hi, 0.0), hyp_rule_cf.get(hi, 0.0)
                r_score = rcf * cfg['rule_score_scale']
                if exp_cnt > 0 or rcf > CF_CUTOFF:
                    scores.append(dict(
                        hyp_idx = hi, positive_score = pos, negative_score = neg, rule_score = r_score,
                        causal_bonus = c_bonus, total_score = pos + neg + r_score + c_bonus, rule_cf = rcf,
                        explained = explained, explained_count = exp_cnt, unexplained_ids = unexp_ids,
                    ))
            scores.sort(key = lambda s: (-s['total_score'], -s['positive_score'], s['hyp_idx']))
            return scores

        def _is_rule_concludable(s: dict[str, Any]) -> bool:
            hi, rcf = s['hyp_idx'], s['rule_cf']
            thr = h_meta[hi]['conclude_threshold']
            return (hi in rule_confirmed and rcf > CF_CUTOFF) or (thr > 0.0 and rcf >= thr) or (cfg['rule_conclude_cf'] > 0.0 and rcf >= cfg['rule_conclude_cf'])

        def _partition(ranked: list[dict[str, Any]], pick: int):
            leader = ranked[pick]
            comps, compls = [], []
            for i, cand in enumerate(ranked):
                if i == pick:
                    continue
                inter = len(leader['explained'] & cand['explained'])
                denom = float(max(1, min(leader['explained_count'], cand['explained_count'])))
                (comps if (cand['explained_count'] > 0 and inter / denom >= cfg['competitor_overlap_threshold']) else compls).append(i)
            top_id = h_meta[ranked[comps[0]]['hyp_idx']]['id'] if comps else ''
            eff_pos = leader['positive_score'] + max(0.0, leader['rule_score']) + leader['causal_bonus']
            margin = (leader['total_score'] - ranked[comps[0]]['total_score']) if comps else eff_pos
            return comps, compls, top_id, eff_pos, margin

        def _concluded_entry(rnum: int, ranked: list[dict[str, Any]], idx: int, margin: float, top_id: str, by: str, comps: list[int], compls: list[int]) -> dict[str, Any]:
            p, h = ranked[idx], h_meta[ranked[idx]['hyp_idx']]
            return dict(
                round = rnum, hypothesis_id = h['id'], name = h['name'], category = h['category'],
                total_score = round(p['total_score'], SCORE_ROUND_DIGITS), positive_score = round(p['positive_score'], SCORE_ROUND_DIGITS),
                rule_cf = round(p['rule_cf'], CF_ROUND_DIGITS), causal_bonus = round(p['causal_bonus'], SCORE_ROUND_DIGITS),
                margin_over_competitor = round(margin, SCORE_ROUND_DIGITS), top_competitor_id = top_id, concluded_by = by,
                explained_findings = [f_meta[fi]['id'] for fi in sorted(p['explained'])],
                competitor_ids = [h_meta[ranked[i]['hyp_idx']]['id'] for i in comps],
                complementary_ids = [h_meta[ranked[i]['hyp_idx']]['id'] for i in compls],
                suggestions = h['suggestions'],
            )

        concluded: set[int] = set()
        concluded_arr, last_ranked, last_comps = [], [], []
        for rnum in range(1, cfg['max_conclusions'] + 1):
            if not unexp_set:
                rem = _score_all(unexp_set, concluded)
                pick = next((i for i, s in enumerate(rem) if _is_rule_concludable(s)), -1)
                if pick < 0:
                    last_ranked, last_comps = [], []
                    break
                concluded.add(rem[pick]['hyp_idx'])
                concluded_arr.append(_concluded_entry(rnum, rem, pick, rem[pick]['total_score'], '', 'rule', [], []))
                continue

            ranked = last_ranked = _score_all(unexp_set, concluded)
            if not ranked:
                break
            leader_idx = 0
            comps, compls, top_id, eff_pos, margin = _partition(ranked, 0)
            floor = ranked[0]['total_score'] - cfg['competitor_score_window']
            last_comps = [ranked[ci]['hyp_idx'] for ci in comps if ranked[ci]['total_score'] >= floor]

            needs_rule = cfg['require_rule_to_conclude'] or h_meta[ranked[0]['hyp_idx']]['require_rule']
            margin_ok = margin >= cfg['conclude_margin'] if comps else eff_pos >= cfg['conclude_margin']
            by_score = (not needs_rule) and eff_pos >= cfg['min_positive_score'] and margin_ok
            by_rule = _is_rule_concludable(ranked[0])
            if not (by_score or by_rule):
                alt = next((i for i in range(1, len(ranked)) if _is_rule_concludable(ranked[i])), -1)
                if alt < 0:
                    break
                leader_idx, by_score, by_rule = alt, False, True
                comps, compls, top_id, eff_pos, margin = _partition(ranked, alt)

            concluded.add(ranked[leader_idx]['hyp_idx'])
            unexp_set -= ranked[leader_idx]['explained']
            by = 'score_and_rule' if (by_score and by_rule) else ('rule' if by_rule else 'score')
            concluded_arr.append(_concluded_entry(rnum, ranked, leader_idx, margin, top_id, by, comps, compls))

        remaining_unexplained = [f_meta[fi]['id'] for fi in sorted(unexp_set)]
        active_limit = min(len(last_ranked), cfg['max_active_hypotheses']) if cfg['max_active_hypotheses'] > 0 else len(last_ranked)

        active_arr, diag_arr = [], []
        for idx in range(active_limit):
            s, h = last_ranked[idx], h_meta[last_ranked[idx]['hyp_idx']]
            active_arr.append(dict(
                hypothesis_id = h['id'], name = h['name'], category = h['category'], critical = h['critical'],
                total_score = round(s['total_score'], SCORE_ROUND_DIGITS), positive_score = round(s['positive_score'], SCORE_ROUND_DIGITS),
                negative_score = round(s['negative_score'], SCORE_ROUND_DIGITS), rule_cf = round(s['rule_cf'], CF_ROUND_DIGITS),
                causal_bonus = round(s['causal_bonus'], SCORE_ROUND_DIGITS),
                explained_findings = [f_meta[fi]['id'] for fi in sorted(s['explained'])], unexplained_findings = s['unexplained_ids'],
            ))
            if idx < MAX_MEAS_TARGETS:
                _, _, dp_top, dp_eff, dp_margin = _partition(last_ranked, idx)
                min_sf, mar_sf = max(0.0, cfg['min_positive_score'] - dp_eff), max(0.0, cfg['conclude_margin'] - dp_margin)
                reason = (
                    'max_conclusions_reached' if len(concluded_arr) >= cfg['max_conclusions']
                    else 'awaiting_confirming_rule' if (cfg['require_rule_to_conclude'] or h['require_rule']) and not _is_rule_concludable(s)
                    else 'not_leader' if idx > 0
                    else 'below_min_positive' if min_sf > 0.0
                    else 'margin_shortfall' if mar_sf > 0.0 else 'unknown'
                )
                diag_arr.append(dict(
                    hypothesis_id = h['id'], total_score = round(s['total_score'], SCORE_ROUND_DIGITS),
                    effective_pos = round(dp_eff, SCORE_ROUND_DIGITS), margin = round(dp_margin, SCORE_ROUND_DIGITS),
                    needed_margin = round(cfg['conclude_margin'], SCORE_ROUND_DIGITS),
                    margin_shortfall = round(mar_sf, SCORE_ROUND_DIGITS), min_positive_shortfall = round(min_sf, SCORE_ROUND_DIGITS),
                    top_competitor_id = dp_top, rule_cf = round(s['rule_cf'], CF_ROUND_DIGITS), blocking_reason = reason,
                ))

        # falsified check, comorbidity screening, active questioning, recommended measurements
        _ensure_h_links(sorted(concluded))
        linked_targets = [dst for cid in sorted(concluded) for dst, _, _ in h_links[cid][0] if dst not in concluded]
        check_hidxs = sorted({s['hyp_idx'] for s in last_ranked} | set(last_comps) | set(linked_targets))
        _ensure_h_meta(check_hidxs)
        req_hidxs = [hi for hi in check_hidxs if cfg['require_rule_to_conclude'] or h_meta[hi]['require_rule']]
        _ensure_h_rules(req_hidxs)
        hyp_falsified = {
            hi for hi in req_hidxs
            if (pos_r := [r for r in h_rules[hi] if r['cf'] > CF_CUTOFF]) and not any(_h_rule_viable(r, finding_cf, all_meas) for r in pos_r)
        }

        linked_comorbs, comorb_triggers, comorb_bonus, comorb_kind = [], {}, {}, {}
        for cid in sorted(concluded):
            cid_s = h_meta[cid]['id']
            for dst, kind, bonus in h_links[cid][0]:
                if dst not in concluded and dst not in hyp_falsified:
                    if dst not in linked_comorbs:
                        linked_comorbs.append(dst)
                    trigs = comorb_triggers.setdefault(dst, [])
                    if cid_s not in trigs:
                        trigs.append(cid_s)
                    comorb_bonus[dst] = comorb_bonus.get(dst, 0.0) + bonus
                    comorb_kind.setdefault(dst, kind)

        question_mode, next_q_arr, q_targets, meas_targets = 'DONE', [], [], []
        live_idxs = [i for i, s in enumerate(last_ranked) if s['hyp_idx'] not in hyp_falsified]
        if live_idxs and remaining_unexplained:
            live_comps = [ci for ci in last_comps if ci not in hyp_falsified]
            question_mode = 'PURSUE' if not live_comps else ('RULE_OUT' if len(live_comps) >= RULE_OUT_MIN_COMPETITORS else 'DISCRIMINATE')
            q_targets = list(dict.fromkeys([last_ranked[live_idxs[0]]['hyp_idx'], *live_comps]))[:MAX_QUESTION_TARGETS]
            meas_targets = list(q_targets)
            top_floor = last_ranked[live_idxs[0]]['total_score'] - cfg['competitor_score_window']
            for li in live_idxs:
                if len(meas_targets) >= MAX_MEAS_TARGETS:
                    break
                s = last_ranked[li]
                if h_meta[s['hyp_idx']]['critical'] and s['total_score'] >= top_floor and s['hyp_idx'] not in meas_targets:
                    meas_targets.append(s['hyp_idx'])
        elif linked_comorbs:
            question_mode = 'PURSUE'
            q_targets = linked_comorbs[:MAX_QUESTION_TARGETS]
        for tid in linked_comorbs:
            if len(meas_targets) < MAX_MEAS_TARGETS and tid not in meas_targets:
                meas_targets.append(tid)

        detail_hidxs = sorted(set(q_targets) | set(meas_targets) | set(linked_comorbs))
        _ensure_h_meta(detail_hidxs)
        _ensure_h_rules(detail_hidxs)
        full_profiles: dict[int, dict[int, tuple[int, int]]] = {hi: {} for hi in detail_hidxs}
        extra_fidxs: set[int] = set()
        if detail_hidxs:
            for hi, fi, ev, fr in self._query_in('SELECT hyp_idx, finding_idx, evoking, frequency FROM h_profiles WHERE kb_id = ? AND hyp_idx IN', detail_hidxs, prefix_params = (kb_id,)):
                full_profiles[hi][fi] = (ev, fr)
                extra_fidxs.add(fi)
            extra_fidxs.update(c['finding_idx'] for hi in detail_hidxs for r in h_rules[hi] for c in (*r['conditions'], *r['any_conditions']) if c['finding_idx'] >= 0)
        f_meta.update(self._fetch_h_findings_meta(kb_id, sorted(extra_fidxs - set(f_meta))))

        if q_targets:
            rule_bonus, bonus_hyps = {}, {}
            for hi in q_targets:
                hid = h_meta[hi]['id']
                for r in h_rules[hi]:
                    if r['cf'] <= CF_CUTOFF or not _h_rule_viable(r, finding_cf, all_meas):
                        continue
                    def _add_rb(c: dict[str, Any], w: float):
                        fi = c['finding_idx']
                        if c['op'] in ('present', 'absent') and fi >= 0 and not f_meta[fi]['derived_only'] and abs(finding_cf.get(fi, 0.0)) <= CF_CUTOFF:
                            rule_bonus[fi] = max(rule_bonus.get(fi, 0.0), w * r['cf'])
                            bh = bonus_hyps.setdefault(fi, [])
                            if hid not in bh:
                                bh.append(hid)
                    for c in r['conditions']:
                        _add_rb(c, RULE_COND_BONUS)
                    if r['any_conditions'] and not any(_h_cond_met(c, finding_cf, all_meas) for c in r['any_conditions']):
                        for c in r['any_conditions']:
                            _add_rb(c, RULE_ANY_COND_BONUS)

            cand_fidxs = list(dict.fromkeys([*(fi for hi in q_targets for fi in full_profiles[hi]), *rule_bonus]))
            req_map: dict[int, list[int]] = {}
            if cand_fidxs:
                for src, dst in self._query_in("SELECT src_idx, dst_idx FROM h_finding_relations WHERE kb_id = ? AND rel_kind = 'requires' AND src_idx IN", cand_fidxs, prefix_params = (kb_id,)):
                    req_map.setdefault(src, []).append(dst)

            q_cands = []
            for fi in cand_fidxs:
                fm = f_meta[fi]
                if fm['derived_only'] or fm['cost'] > max_cost or abs(finding_cf.get(fi, 0.0)) > CF_CUTOFF:
                    continue
                if not all(finding_cf.get(rfi, 0.0) > CF_CUTOFF for rfi in req_map.get(fi, ())):
                    continue
                ev_sum, fr_sum, t_names = 0.0, 0.0, []
                for hi in q_targets:
                    pe = full_profiles[hi].get(fi)
                    if exists(pe):
                        ev_sum += EVOKING_WEIGHTS[pe[0]]
                        fr_sum += abs(FREQ_ABSENT_PENALTIES[pe[1]])
                        if h_meta[hi]['id'] not in t_names:
                            t_names.append(h_meta[hi]['id'])
                bonus = rule_bonus.get(fi, 0.0)
                if bonus > 0.0:
                    for hid in bonus_hyps.get(fi, ()):
                        if hid not in t_names:
                            t_names.append(hid)
                if not t_names:
                    continue
                split = DISCRIMINATE_SPLIT_BONUS if len(t_names) < len(q_targets) else DISCRIMINATE_SHARED_SCALE
                prof_u = ev_sum if question_mode == 'PURSUE' else ((fr_sum + cfg['rule_out_evoking_weight'] * ev_sum) * split if question_mode == 'RULE_OUT' else (ev_sum + fr_sum) * split)
                q_cands.append(((prof_u + bonus) / (1.0 + COST_PENALTY_SLOPE * float(fm['cost'] - 1)), fm['cost'], fm['id'], fm['name'], t_names))

            if not q_cands and not remaining_unexplained:
                question_mode = 'DONE'
            q_cands.sort(key = lambda q: (-q[0], q[1], q[2]))
            next_q_arr = [dict(finding_id = fid, name = fn, cost = c, utility = round(u, SCORE_ROUND_DIGITS), target_hypotheses = tn) for u, c, fid, fn, tn in q_cands[:max(0, int(top_k_questions))]]

        fired_arr, alerts_arr = [], []
        for fr in fwd['fired_rules']:
            r = fr['rule']
            suppressed = r['target_hyp_idx'] >= 0 and fr['effective_cf'] > CF_CUTOFF and hyp_rule_cf.get(r['target_hyp_idx'], 0.0) <= CF_CUTOFF
            node = dict(
                rule_id = r['id'], name = r['name'], premise_cf = round(fr['premise_cf'], CF_ROUND_DIGITS),
                effective_cf = round(fr['effective_cf'], CF_ROUND_DIGITS), hop = fr['hop'],
                alert_level = r['alert_level'], recommendation = r['recommendation'], rationale = r['rationale'],
                matched_conditions = fr['matched_conditions'],
            )
            if r['citation']:
                node['citation'] = r['citation']
            if r['quote']:
                node['quote'] = r['quote']
            if suppressed:
                node['suppressed'] = True
            fired_arr.append(node)
            if r['alert_level'] != 'none' and not suppressed:
                alerts_arr.append(node)

        # measurement dependency traversal for comorbidity_screening & recommended_measurements
        metric_deps = {mid: json.loads(dj) for mid, dj in self.adapter.fetchall('SELECT metric_id, deps_json FROM h_computed_metrics WHERE kb_id = ?', (kb_id,))} if (linked_comorbs or meas_targets) else {}
        fid_basic: dict[str, tuple[int, bool] | None] = {fm['id']: (fi, fm['derived_only']) for fi, fm in f_meta.items()}
        derive_conds: dict[int, list[dict[str, Any]]] = {}

        def _f_basic(fid: str) -> tuple[int, bool] | None:
            if fid not in fid_basic:
                row = self.adapter.fetchone('SELECT finding_idx, derived_only FROM h_findings WHERE kb_id = ? AND finding_id = ?', (kb_id, fid))
                fid_basic[fid] = (row[0], bool(row[1])) if exists(row) else None
            return fid_basic[fid]

        def _is_meas_or_der(c: dict[str, Any]) -> bool:
            if c['op'] in _NUM_OPS:
                return True
            if c['op'] == 'present' and c['finding_idx'] >= 0:
                if c['finding_idx'] in f_meta:
                    return f_meta[c['finding_idx']]['derived_only']
                info = _f_basic(c['finding_id'])
                return bool(info[1]) if exists(info) else False
            return False

        def _collect_meas_deps(name: str, out_meas: set[str], seen: set[str] | None = None):
            seen = set() if not exists(seen) else seen
            if name in all_meas or name in seen:
                return
            seen.add(name)
            if name in metric_deps:
                for dep in metric_deps[name]:
                    _collect_meas_deps(dep, out_meas, seen)
            else:
                info = _f_basic(name)
                if exists(info):
                    fi = info[0]
                    if abs(finding_cf.get(fi, 0.0)) <= CF_CUTOFF:
                        if fi not in derive_conds:
                            derive_conds[fi] = [
                                dict(finding_id = fid, finding_idx = fidx, op = op)
                                for fid, fidx, op in self.adapter.fetchall(
                                    'SELECT c.finding_id, c.finding_idx, c.op FROM h_rules r JOIN h_rule_conditions c ON c.kb_id = r.kb_id AND c.rule_idx = r.rule_idx WHERE r.kb_id = ? AND r.derive_finding_idx = ?',
                                    (kb_id, fi),
                                )
                            ]
                        for c in derive_conds[fi]:
                            if _is_meas_or_der(c):
                                _collect_meas_deps(c['finding_id'], out_meas, seen)
                else:
                    out_meas.add(name)
            seen.discard(name)

        comorb_arr = []
        for tid in linked_comorbs:
            h, miss_in = h_meta[tid], set()
            for fi in full_profiles[tid]:
                if abs(finding_cf.get(fi, 0.0)) <= CF_CUTOFF:
                    _collect_meas_deps(f_meta[fi]['id'], miss_in) if f_meta[fi]['derived_only'] else miss_in.add(f_meta[fi]['id'])
            for r in h_rules[tid]:
                if r['cf'] <= CF_CUTOFF:
                    continue
                for c in (*r['conditions'], *r['any_conditions']):
                    if _is_meas_or_der(c):
                        _collect_meas_deps(c['finding_id'], miss_in)
                    elif c['op'] in ('present', 'absent') and c['finding_idx'] >= 0 and abs(finding_cf.get(c['finding_idx'], 0.0)) <= CF_CUTOFF:
                        miss_in.add(c['finding_id'])
            comorb_arr.append(dict(
                hypothesis_id = h['id'], name = h['name'], triggered_by = comorb_triggers[tid],
                kind = comorb_kind[tid], bonus = round(comorb_bonus[tid], SCORE_ROUND_DIGITS), missing_inputs = sorted(miss_in),
            ))

        rec_meas_arr = []
        if meas_targets:
            m_score, m_hyps, m_der = {}, {}, {}
            for hi in meas_targets:
                hid, h_meas = h_meta[hi]['id'], {}
                def _rec(ref_id: str, w: float):
                    deps: set[str] = set()
                    _collect_meas_deps(ref_id, deps)
                    for mid in deps:
                        h_meas[mid] = max(h_meas.get(mid, 0.0), w)
                        m_der.setdefault(mid, set()).add(ref_id)
                for fi, (ev, _) in full_profiles[hi].items():
                    if ev >= MIN_MEAS_PROFILE_EVOKING and abs(finding_cf.get(fi, 0.0)) <= CF_CUTOFF and f_meta[fi]['derived_only']:
                        _rec(f_meta[fi]['id'], EVOKING_WEIGHTS[ev])
                for r in h_rules[hi]:
                    for c in (*r['conditions'], *r['any_conditions']):
                        if _is_meas_or_der(c):
                            _rec(c['finding_id'], MEAS_RULE_WEIGHT * abs(r['cf']))
                for mid, w in h_meas.items():
                    m_score[mid] = m_score.get(mid, 0.0) + w
                    m_hyps.setdefault(mid, set()).add(hid)
            rec_meas_arr = [
                dict(measurement_id = mid, utility = round(sc, SCORE_ROUND_DIGITS), target_hypotheses = sorted(m_hyps[mid]), via_derived = sorted(m_der.get(mid, set())))
                for mid, sc in sorted(m_score.items(), key = lambda kv: (-kv[1], kv[0]))[:max(0, int(top_k_questions))]
            ]

        if self.record_traces:
            t_steps, t_edges = [], []
            for fr in fwd['fired_rules']:
                r, prod, tgt = fr['rule'], [], ''
                if r['derive_finding_idx'] >= 0:
                    tgt = f"finding:{f_meta[r['derive_finding_idx']]['id']}"
                    prod.append(tgt)
                if r['target_hyp_idx'] >= 0:
                    _ensure_h_meta((r['target_hyp_idx'],))
                    ht = f"hypothesis:{h_meta[r['target_hyp_idx']]['id']}"
                    tgt = tgt or ht
                    prod.append(ht)
                t_steps.append((
                    'hypothesis_forward', fr['hop'], r['id'], r['name'], 'fire', tgt,
                    r['alert_level'] if r['alert_level'] != 'none' else 'derived',
                    round(fr['effective_cf'], CF_ROUND_DIGITS), 0,
                    json.dumps(fr['matched_conditions']), json.dumps(prod), r['citation'], r['quote'],
                ))
                for dst in prod:
                    for mc in fr['matched_conditions']:
                        t_edges.append((mc, dst, r['id'], fr['hop'], 'fire'))
            for ch in concluded_arr:
                t_steps.append((
                    'hypothesis_conclude', ch['round'], f"INTERNIST1_R{ch['round']}", ch['name'], 'conclude',
                    f"hypothesis:{ch['hypothesis_id']}", ch['concluded_by'], ch['rule_cf'], 0,
                    json.dumps(ch['explained_findings']), json.dumps([f"hypothesis:{ch['hypothesis_id']}"]),
                    '', f"score={ch['total_score']} margin={ch['margin_over_competitor']} causal_bonus={ch['causal_bonus']}",
                ))
            self._record_trace(
                'hypothesis', handle, kb_id, kb_name, question_mode,
                dict(concluded = [c['hypothesis_id'] for c in concluded_arr], questioning_mode = question_mode, rules_fired = len(fired_arr), max_hop = fwd['max_hop']),
                t_steps, t_edges,
            )

        return dict(
            concluded_hypotheses = concluded_arr, active_hypotheses = active_arr, conclusion_diagnostics = diag_arr,
            comorbidity_screening = comorb_arr, questioning_mode = question_mode, next_questions = next_q_arr,
            recommended_measurements = rec_meas_arr,
            derived_findings = [dict(finding_id = f_meta[fi]['id'], name = f_meta[fi]['name'], cf = round(cf, CF_ROUND_DIGITS)) for fi, cf in fwd['derived_findings']],
            computed_metrics = {k: round(v, CF_ROUND_DIGITS) for k, v in sorted(fwd['computed_values'].items())},
            fired_rules = fired_arr, max_hop = fwd['max_hop'], alerts = alerts_arr,
            remaining_unexplained = remaining_unexplained, unknown_findings = fwd['unknown_findings'],
        )

    def hypothesis_infer_json(
        self, handle: int, case_json: str, config_json: str = '',
        top_k_questions: int = 5, max_cost: int = MAX_COST_TIER,
    ) -> str:
        return json.dumps(self.hypothesis_infer_dict(handle, case_json, config_json, top_k_questions, max_cost))

    def hypothesis_backward_chain_json(self, handle: int, goal_id: str, case_json: str) -> str:
        kb_id = self._get_h_handle_kb(handle)
        fwd = self._run_hypothesis_forward_sql(kb_id, case_json)
        finding_cf, all_meas = fwd['finding_cf'], fwd['all_meas']

        def _annotate(node: dict[str, Any], via_rule: str, rule_cf: float):
            if via_rule:
                node['via_rule'] = via_rule
            if rule_cf < 0.0:
                node['rule_out'] = True
                node['rule_cf'] = round(rule_cf, CF_ROUND_DIGITS)

        def _load_rules_where(col: str, target_idx: int) -> list[dict[str, Any]]:
            rows = self.adapter.fetchall(f'SELECT rule_idx, rule_id, cf FROM h_rules WHERE kb_id = ? AND {col} = ? ORDER BY rule_idx ASC', (kb_id, target_idx))
            rmap = {ri: dict(id = rid, cf = float(cf), conditions = [], any_conditions = []) for ri, rid, cf in rows}
            self._attach_h_rule_conds(kb_id, rmap)
            return [rmap[ri] for ri, _, _ in rows]

        visited: set[str] = set()
        memo: dict[str, tuple[list[str], int]] = {}

        def _chain(gid: str, depth: int) -> dict[str, Any]:
            if depth > MAX_BACKWARD_DEPTH or gid in visited:
                return dict(goal = gid, status = 'cycle_or_depth_limit', missing_inputs = [], max_depth = depth)
            visited.add(gid)
            missing, subgoals, goal_kind, max_depth = set(), [], 'unknown', depth

            def _expand_sub(cid: str, via_rule: str = '', rule_cf: float = 0.0):
                nonlocal max_depth
                if cid in memo:
                    c_miss, rel_d = memo[cid]
                    sub = dict(goal = cid, goal_kind = 'ref', missing_inputs = list(c_miss), max_depth = depth + 1 + rel_d, subgoals = [])
                else:
                    sub = _chain(cid, depth + 1)
                _annotate(sub, via_rule, rule_cf)
                subgoals.append(sub)
                max_depth = max(max_depth, int(sub.get('max_depth', depth + 1)))
                missing.update(sub['missing_inputs'])

            def _expand_rule(r: dict[str, Any], expanded: set[str]):
                nonlocal max_depth
                conds = list(r['conditions'])
                if r['any_conditions'] and not any(_h_cond_met(c, finding_cf, all_meas) for c in r['any_conditions']):
                    conds.extend(r['any_conditions'])
                for c in conds:
                    fid, op, fi = c['finding_id'], c['op'], c['finding_idx']
                    if fid in expanded:
                        continue
                    if op == 'present' and fi >= 0 and abs(finding_cf.get(fi, 0.0)) <= CF_CUTOFF:
                        _expand_sub(fid, r['id'], r['cf'])
                        expanded.add(fid)
                    elif op == 'absent' and fi >= 0 and abs(finding_cf.get(fi, 0.0)) <= CF_CUTOFF:
                        missing.add(fid)
                        expanded.add(fid)
                        excl = dict(goal = fid, goal_kind = 'exclusion', missing_inputs = [fid], max_depth = depth + 1, subgoals = [])
                        _annotate(excl, r['id'], r['cf'])
                        subgoals.append(excl)
                        max_depth = max(max_depth, depth + 1)
                    elif op in _NUM_OPS and fid not in all_meas:
                        _expand_sub(fid, r['id'], r['cf'])
                        expanded.add(fid)

            h_row = self.adapter.fetchone('SELECT hyp_idx FROM h_hypotheses WHERE kb_id = ? AND hyp_id = ?', (kb_id, gid))
            if exists(h_row):
                goal_kind, hi, expanded = 'hypothesis', int(h_row[0]), set()
                for r in _load_rules_where('target_hyp_idx', hi):
                    _expand_rule(r, expanded)
                for fi, fid, der_only, ev in self.adapter.fetchall(
                    'SELECT p.finding_idx, f.finding_id, f.derived_only, p.evoking FROM h_profiles p JOIN h_findings f ON f.kb_id = p.kb_id AND f.finding_idx = p.finding_idx WHERE p.kb_id = ? AND p.hyp_idx = ? ORDER BY p.finding_idx ASC',
                    (kb_id, hi),
                ):
                    if ev >= MIN_BACKWARD_EVOKING and abs(finding_cf.get(fi, 0.0)) <= CF_CUTOFF and fid not in expanded:
                        _expand_sub(fid) if der_only else missing.add(fid)
            elif exists(f_row := self.adapter.fetchone('SELECT finding_idx, derived_only FROM h_findings WHERE kb_id = ? AND finding_id = ?', (kb_id, gid))):
                goal_kind, (fi, der_only) = 'finding', (f_row[0], bool(f_row[1]))
                if abs(finding_cf.get(fi, 0.0)) <= CF_CUTOFF:
                    der_rules = _load_rules_where('derive_finding_idx', fi)
                    expanded = set()
                    for r in der_rules:
                        _expand_rule(r, expanded)
                    if not der_rules and not der_only:
                        missing.add(gid)
            elif exists(m_row := self.adapter.fetchone('SELECT deps_json FROM h_computed_metrics WHERE kb_id = ? AND metric_id = ?', (kb_id, gid))):
                goal_kind = 'computed_metric'
                for dep in json.loads(m_row[0]):
                    if dep not in all_meas:
                        _expand_sub(dep)
            else:
                goal_kind = 'measurement'
                if gid not in all_meas:
                    missing.add(gid)

            visited.discard(gid)
            sm = sorted(missing)
            memo[gid] = (sm, max(0, max_depth - depth))
            return dict(goal = gid, goal_kind = goal_kind, missing_inputs = sm, max_depth = max_depth, subgoals = subgoals)

        return json.dumps(_chain(goal_id, 0))

    # 3. alpha/beta-indexed reactive + tms engine

    def _compile_reactive_kb_to_db(self, spec_json: str) -> int:
        root = json.loads(spec_json)
        if not isinstance(root, dict):
            raise ValueError('reactive spec must be a json object')

        fp = canonical_fingerprint(root)
        existing = self.adapter.fetchone('SELECT kb_id FROM r_kbs WHERE kb_fingerprint = ?', (fp,))
        if exists(existing):
            return int(existing[0])

        bind_rows, bind_dep_rows, seen_binds = [], [], set()
        for bi, b in enumerate(root.get('binds') or ()):
            bname = str(b['name'])
            if bname in seen_binds:
                raise ValueError(f'duplicate reactive bind name: {bname}')
            seen_binds.add(bname)
            expr = _parse_math_expr(b, 'op', 'kind', 'div', f'reactive_bind.{bname}')
            deps = _math_expr_deps(expr)
            bind_rows.append((bi, bname, json.dumps(expr), json.dumps(deps)))
            bind_dep_rows.extend((dep, bi) for dep in deps)

        kb_fact_rows = _parse_kb_facts(root.get('facts') or ())

        raw_rules = list(root.get('rules') or ())
        seen_rules: set[str] = set()
        id_to_idx: dict[str, int] = {}
        cond_rows, ncc_rows = [], []
        af_rows, am_rows = [], []
        assert_rows, alert_rows, out_rows = [], [], []
        rule_meta, sup_raw, pat_metas = [], [], []
        af_keys, am_keys = set(), set()

        for ri, r in enumerate(raw_rules):
            rid = str(r['id'])
            if rid in seen_rules:
                raise ValueError(f'duplicate reactive rule id: {rid}')
            seen_rules.add(rid)
            id_to_idx[rid] = ri
            seen_f, seen_m = set(), set()

            def _add_af(k: str):
                if k not in seen_f:
                    seen_f.add(k)
                    af_rows.append((k, ri))
                    af_keys.add(k)

            raw_all, raw_any = list(r.get('conditions') or ()), list(r.get('any_conditions') or ())
            if not raw_all and not raw_any:
                raise ValueError(f"reactive rule '{rid}' must define at least one condition or any_condition")
            r_asserts = [(it, 'true') if isinstance(it, str) else (str(it['key']), json_as_str(it['value']) if exists(it.get('value')) else 'true') for it in (r.get('assert_facts') or ())]
            r_alerts = [str(al) for al in (r.get('alerts') or ())]
            r_outputs: list[tuple[str, str, str, str]] = []
            for o in r.get('outputs') or ():
                if isinstance(o, str):
                    r_outputs.append((o, '', '', 'active'))
                else:
                    raw_v = o.get('value')
                    r_outputs.append((str(o['name']), str(o.get('from_bind') or ''), str(o.get('unit') or ''), '' if not exists(raw_v) else json_as_str(raw_v)))

            def _parse_c(c: dict[str, Any]) -> tuple[str, str, str, float | None, list[str]]:
                op = _REACTIVE_OP_MAP.get(str(c.get('op', 'present')).lower())
                if not exists(op):
                    raise ValueError(f"unknown reactive condition op: {c.get('op')}")
                if op == 'ncc':
                    return 'ncc', '', '', None, [str(x) for x in (c.get('keys') or ())]
                key = str(c['key'])
                if op in ('present', 'not_present', 'eq', 'ne'):
                    sval = str(c['value']) if op in ('eq', 'ne') else str(c.get('value') or '')
                    if not sval and op == 'present' and c.get('val_var'):
                        vv = str(c['val_var'])
                        sval = vv if vv.startswith('{') else f'{{{vv}}}'
                    return op, key, sval, None, []
                if c.get('value_var'):
                    vv = str(c['value_var'])
                    return op, key, (vv if vv.startswith('{') else f'{{{vv}}}'), None, []
                raw_v = c.get('value')
                if isinstance(raw_v, str) and _has_vars(raw_v):
                    return op, key, raw_v, None, []
                return op, key, '', finite_float(raw_v, f'reactive.{op}'), []

            parsed_all, parsed_any = [_parse_c(c) for c in raw_all], [_parse_c(c) for c in raw_any]
            is_pat = (
                any(_has_vars(k) or _has_vars(sv) for _, k, sv, _, _ in (*parsed_all, *parsed_any))
                or any(_has_vars(fk) or _has_vars(fv) for fk, fv in r_asserts)
                or any(_has_vars(al) for al in r_alerts)
                or any(_has_vars(x) for tup in r_outputs for x in tup)
            )

            for grp, plist in (('all', parsed_all), ('any', parsed_any)):
                for ci, (op, key, sval, nval, nkeys) in enumerate(plist):
                    cond_rows.append((ri, grp, ci, op, key, sval, nval))
                    ncc_rows.extend((ri, grp, ci, ko, nk) for ko, nk in enumerate(nkeys))
                    if is_pat:
                        continue
                    if op == 'ncc':
                        for nk in nkeys:
                            _add_af(nk)
                    elif op in ('present', 'not_present', 'eq', 'ne'):
                        _add_af(key)
                    elif key not in seen_m:
                        seen_m.add(key)
                        am_rows.append((key, ri))
                        am_keys.add(key)

            assert_rows.extend((ri, ai, fk, fv) for ai, (fk, fv) in enumerate(r_asserts))
            alert_rows.extend((ri, ali, al) for ali, al in enumerate(r_alerts))
            out_rows.extend((ri, oi, nm, fb, un, sv) for oi, (nm, fb, un, sv) in enumerate(r_outputs))

            cite, qt = parse_provenance(r)
            sal, rname = int(r.get('salience', 0) or 0), str(r.get('name') or rid)
            if is_pat:
                pat_metas.append(_build_pattern_meta(ri, rid, rname, sal, cite, qt, parsed_all, parsed_any, r_asserts, r_alerts, r_outputs))
                vac = 0
            else:
                vac = int(
                    all(op in ('not_present', 'ncc') for op, *_ in parsed_all)
                    and ((not parsed_any) or any(op in ('not_present', 'ncc') for op, *_ in parsed_any))
                )
            rule_meta.append((ri, rid, rname, sal, vac, cite, qt))
            sup_raw.append([str(s) for s in (r.get('supersedes') or ())])

        pat_strata = _stratify_pattern_rules(pat_metas)
        pat_rows = [(pm['rule_idx'], pat_strata[i], json.dumps({**pm, 'stratum': pat_strata[i]})) for i, pm in enumerate(pat_metas)]

        # kahn topological sort on supersedes dag for acyclicity & sup_rank
        num_rules = len(raw_rules)
        sup_adj: list[list[int]] = [[] for _ in range(num_rules)]
        in_deg, sup_rows = [0] * num_rules, []
        for i, sup_ids in enumerate(sup_raw):
            seen_t: set[int] = set()
            for sid in sup_ids:
                if sid not in id_to_idx:
                    raise ValueError(f"reactive rule '{rule_meta[i][1]}' supersedes unknown rule '{sid}'")
                t_idx = id_to_idx[sid]
                if t_idx == i:
                    raise ValueError(f"reactive rule '{rule_meta[i][1]}' cannot supersede itself")
                if t_idx not in seen_t:
                    seen_t.add(t_idx)
                    sup_adj[i].append(t_idx)
                    in_deg[t_idx] += 1
                    sup_rows.append((i, t_idx))

        sup_rank = [0] * num_rules
        topo_q = [i for i in range(num_rules) if in_deg[i] == 0]
        head = 0
        while head < len(topo_q):
            u = topo_q[head]
            head += 1
            for v in sup_adj[u]:
                sup_rank[v] = max(sup_rank[v], sup_rank[u] + 1)
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    topo_q.append(v)
        if head != num_rules:
            raise ValueError(f"cyclic reactive supersedes relation involving rules: {', '.join(rule_meta[i][1] for i in range(num_rules) if in_deg[i] > 0)}")

        with self.adapter.transaction():
            kb_id = self._next_id('r_kbs', 'kb_id')
            self.adapter.execute(
                'INSERT INTO r_kbs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (kb_id, fp, num_rules, len(bind_rows), len(af_keys), len(am_keys),
                 int(bool(ncc_rows)), int(bool(sup_rows)), int(bool(out_rows)), int(bool(alert_rows))),
            )
            self._insert_kb_rows('r_binds', 'bind_idx, name, expr_json, deps_json', kb_id, bind_rows)
            self._insert_kb_rows('r_bind_deps', 'dep_key, bind_idx', kb_id, bind_dep_rows)
            self._insert_kb_rows('r_rules', 'rule_idx, rule_id, name, salience, sup_rank, vacuously_eligible, citation, quote', kb_id, [(ri, rid, rn, sal, sup_rank[ri], vac, ci, qt) for ri, rid, rn, sal, vac, ci, qt in rule_meta])
            self._insert_kb_rows('r_conditions', 'rule_idx, cond_group, cond_idx, op, fact_key, str_val, num_val', kb_id, cond_rows)
            self._insert_kb_rows('r_ncc_keys', 'rule_idx, cond_group, cond_idx, key_order, fact_key', kb_id, ncc_rows)
            self._insert_kb_rows('r_alpha_fact', 'fact_key, rule_idx', kb_id, af_rows)
            self._insert_kb_rows('r_alpha_meas', 'meas_key, rule_idx', kb_id, am_rows)
            self._insert_kb_rows('r_asserts', 'rule_idx, assert_idx, fact_key, fact_val', kb_id, assert_rows)
            self._insert_kb_rows('r_alerts', 'rule_idx, alert_idx, alert', kb_id, alert_rows)
            self._insert_kb_rows('r_outputs', 'rule_idx, out_idx, name, from_bind, unit, static_val', kb_id, out_rows)
            self._insert_kb_rows('r_supersedes', 'higher_rule_idx, lower_rule_idx', kb_id, sup_rows)
            self._insert_kb_rows('r_kb_facts', 'pred, a1, a2, a3, fact_key, fact_val, citation, quote', kb_id, kb_fact_rows)
            self._insert_kb_rows('r_pattern_rules', 'rule_idx, stratum, meta_json', kb_id, pat_rows)
        if len(rule_meta) >= 100 or len(kb_fact_rows) >= 100:
            cur = self.adapter.execute('ANALYZE r_rules, r_conditions, r_alpha_fact, r_alpha_meas, r_asserts, r_alerts, r_kb_facts')
            cur.close()
        return kb_id

    def _get_r_kb_meta(self, kb_id: int) -> tuple[int, int, int, int, bool, bool, bool, bool, bool, bool]:
        meta = self._r_kb_meta.get(kb_id)
        if not exists(meta):
            r = self.adapter.fetchone('SELECT num_rules, num_binds, indexed_fact_keys, indexed_meas_keys, has_ncc, has_supersedes, has_outputs, has_alerts FROM r_kbs WHERE kb_id = ?', (kb_id,))
            has_pat = exists(self.adapter.fetchone('SELECT 1 FROM r_pattern_rules WHERE kb_id = ? LIMIT 1', (kb_id,)))
            has_agg = bool(self._get_r_agg_binds(kb_id))
            meta = (int(r[0]), int(r[1]), int(r[2]), int(r[3]), bool(r[4]), bool(r[5]), bool(r[6]), bool(r[7]), has_pat, has_agg)
            self._r_kb_meta[kb_id] = meta
        return meta

    def _get_r_agg_binds(self, kb_id: int) -> list[tuple[int, str, dict[str, Any]]]:
        cached = self._r_agg_cache.get(kb_id)
        if not exists(cached):
            aggs: list[tuple[int, str, dict[str, Any]]] = []
            for bi, bn, ej in self.adapter.fetchall(
                'SELECT bind_idx, name, expr_json FROM r_binds WHERE kb_id = ? ORDER BY bind_idx ASC',
                (kb_id,),
            ):
                expr = json.loads(ej)
                if expr.get('op') == 'fact_agg':
                    aggs.append((int(bi), str(bn), expr))
            self._r_agg_cache[kb_id] = aggs
            cached = aggs
        return cached

    def _get_r_pat_data(self, kb_id: int) -> tuple[frozenset[str], list[dict[str, Any]]]:
        cached = self._r_pat_cache.get(kb_id)
        if not exists(cached):
            static_preds = frozenset(r[0] for r in self.adapter.fetchall('SELECT DISTINCT pred FROM r_kb_facts WHERE kb_id = ?', (kb_id,)))
            pms = [json.loads(mj) for (mj,) in self.adapter.fetchall('SELECT meta_json FROM r_pattern_rules WHERE kb_id = ?', (kb_id,))]
            pms.sort(key = lambda m: (m['stratum'], -m['salience'], m['rule_idx']))
            cached = (static_preds, pms)
            self._r_pat_cache[kb_id] = cached
        return cached

    def _alpha_beta_rules(self, table: str, key_col: str, kb_id: int, handle: int, keys: Sequence[str]) -> list[int]:
        """SQL-native Rete alpha+beta anti-join: prunes inactive rules missing any required positive fact in C."""
        if not keys:
            return []
        rows = self._query_in(
            f'SELECT a.rule_idx FROM {table} a WHERE a.kb_id = ? AND a.{key_col} IN',
            keys,
            'AND ('
            '  EXISTS (SELECT 1 FROM r_active_rules ar WHERE ar.handle_id = ? AND ar.rule_idx = a.rule_idx)'
            '  OR NOT EXISTS ('
            '    SELECT 1 FROM r_conditions c'
            "    WHERE c.kb_id = a.kb_id AND c.rule_idx = a.rule_idx AND c.cond_group = 'all' AND c.op IN ('present', 'eq')"
            '      AND NOT EXISTS (SELECT 1 FROM r_user_facts uf WHERE uf.handle_id = ? AND uf.fact_key = c.fact_key)'
            '      AND NOT EXISTS (SELECT 1 FROM r_derived_facts df WHERE df.handle_id = ? AND df.fact_key = c.fact_key)'
            '  )'
            ')',
            prefix_params = (kb_id,), suffix_params = (handle, handle, handle),
        )
        return [int(r[0]) for r in rows]

    def open_reactive_session(self, kb_id: int) -> int:
        """Open a fresh isolated reactive/TMS session against an already-compiled KB in this RDBMS."""
        kb_i = int(kb_id)
        if kb_i not in self._r_kb_meta and not exists(self.adapter.fetchone('SELECT kb_id FROM r_kbs WHERE kb_id = ?', (kb_i,))):
            raise ValueError(f'unknown reactive kb_id: {kb_id}')
        with self.adapter.transaction():
            hid = self._next_id('r_sessions', 'handle_id')
            min_run = self._next_id('es_trace_runs', 'run_id')
            self.adapter.execute('INSERT INTO r_sessions VALUES (?, ?, 0, 0, 0, 1, ?)', (hid, kb_i, min_run))
        self._r_sess[hid] = dict(
            kb_id = kb_i, initialized = False, last_eval = 0, last_prop = 0, next_event_seq = 1,
            user_facts = {}, derived_facts = {}, measurements = {}, derived_meas = {},
            active_rules = set(), just_map = {}, ground_active = {}, ground_just = {}, tms_events = [],
        )
        return hid

    def reactive_kb_id(self, handle: int) -> int:
        return int(self._get_r_sess(handle)['kb_id'])

    def create_reactive_engine(self, spec_json: str) -> int:
        return self.open_reactive_session(self._compile_reactive_kb_to_db(spec_json))

    def _get_r_sess(self, handle: int) -> dict[str, Any]:
        sess = self._r_sess.get(handle)
        if exists(sess):
            return sess
        row = self.adapter.fetchone('SELECT kb_id, initialized, last_evaluated_rules, last_propagation_steps, next_event_seq FROM r_sessions WHERE handle_id = ?', (handle,))
        if not exists(row):
            raise ValueError(f'invalid reactive engine handle: {handle}')
        user_facts = dict(self.adapter.fetchall('SELECT fact_key, fact_val FROM r_user_facts WHERE handle_id = ?', (handle,)))
        derived_facts = dict(self.adapter.fetchall('SELECT fact_key, fact_val FROM r_derived_facts WHERE handle_id = ?', (handle,)))
        measurements = {k: float(v) for k, v in self.adapter.fetchall('SELECT meas_key, val FROM r_measurements WHERE handle_id = ?', (handle,))}
        derived_meas = {k: float(v) for k, v in self.adapter.fetchall('SELECT meas_key, val FROM r_derived_meas WHERE handle_id = ?', (handle,))}
        active_rules = {r[0] for r in self.adapter.fetchall('SELECT rule_idx FROM r_active_rules WHERE handle_id = ?', (handle,))}
        just_map: dict[str, list[tuple[int, int, str]]] = {}
        if derived_facts or active_rules:
            for fk, ri, sal, fv in self.adapter.fetchall('SELECT fact_key, rule_idx, salience, fact_val FROM r_justifications WHERE handle_id = ?', (handle,)):
                just_map.setdefault(fk, []).append((ri, sal, fv))
        ground_active, ground_just = {}, {}
        for gid, ri, rid, sal, aj, alj, oj, cite, qt in self.adapter.fetchall(
            'SELECT ground_id, rule_idx, rule_id, salience, asserted_json, alerts_json, outputs_json, citation, quote FROM r_ground_active WHERE handle_id = ?',
            (handle,),
        ):
            asserted = json.loads(aj)
            ground_active[gid] = dict(
                ground_id = gid, rule_idx = int(ri), rule_id = rid, salience = int(sal),
                asserted = asserted, alerts = json.loads(alj), outputs = json.loads(oj or '[]'),
                citation = cite, quote = qt,
            )
            for fk, fv in asserted.items():
                ground_just.setdefault(fk, []).append((gid, int(sal), str(fv)))
        tms_events = [
            dict(rule_id = rid, event = ev, facts = json.loads(fj))
            for rid, ev, fj in self.adapter.fetchall('SELECT rule_id, event, facts_json FROM r_tms_events WHERE handle_id = ? ORDER BY event_seq ASC', (handle,))
        ]
        sess = dict(
            kb_id = int(row[0]), initialized = bool(row[1]), last_eval = int(row[2]), last_prop = int(row[3]),
            next_event_seq = int(row[4]), user_facts = user_facts, derived_facts = derived_facts,
            measurements = measurements, derived_meas = derived_meas, active_rules = active_rules,
            just_map = just_map, ground_active = ground_active, ground_just = ground_just, tms_events = tms_events,
        )
        self._r_sess[handle] = sess
        return sess

    def reactive_reset(self, handle: int) -> bool:
        sess = self._get_r_sess(handle)
        with self.adapter.transaction():
            for tbl in ('r_user_facts', 'r_derived_facts', 'r_measurements', 'r_derived_meas', 'r_active_rules', 'r_justifications', 'r_tms_events', 'r_session_atoms', 'r_ground_active'):
                self.adapter.execute(f'DELETE FROM {tbl} WHERE handle_id = ?', (handle,))
            min_run = self._next_id('es_trace_runs', 'run_id')
            self.adapter.execute('UPDATE r_sessions SET initialized = 0, last_evaluated_rules = 0, last_propagation_steps = 0, next_event_seq = 1, min_trace_run_id = ? WHERE handle_id = ?', (min_run, handle))
        sess.update(initialized = False, last_eval = 0, last_prop = 0, next_event_seq = 1)
        for k in ('user_facts', 'derived_facts', 'measurements', 'derived_meas', 'active_rules', 'just_map', 'ground_active', 'ground_just', 'tms_events'):
            sess[k].clear()
        return True

    @staticmethod
    def _eval_reactive_rule(
        conds: Sequence[tuple[str, str, str, str, float | None, Sequence[str]]],
        user_facts: dict[str, str], derived_facts: dict[str, str],
        measurements: dict[str, float], derived_meas: dict[str, float],
    ) -> tuple[bool, list[dict[str, Any]]]:
        def _has(k: str, exp: str = '') -> tuple[bool, str]:
            v = user_facts.get(k) if k in user_facts else derived_facts.get(k)
            return ((not exp or v == exp), v) if exists(v) else (False, '')

        def _one(op: str, key: str, sval: str, nval: float | None, ncc_keys: Sequence[str]) -> tuple[bool, dict[str, Any]]:
            if op in ('present', 'eq'):
                ok, act = _has(key, sval)
                return ok, dict(op = op, key = key, value = act)
            if op == 'ne':
                ok, act = _has(key)
                return (ok and act != sval), dict(op = op, key = key, value = act)
            if op == 'not_present':
                ok, _ = _has(key, sval)
                return (not ok), dict(op = 'not_present', key = key)
            if op == 'ncc':
                miss = [k for k in ncc_keys if not _has(k)[0]]
                return bool(miss), dict(op = 'ncc', keys = list(ncc_keys), missing_keys = miss)
            mv = measurements.get(key) if key in measurements else derived_meas.get(key)
            if not (exists(mv) and exists(nval)):
                return False, {}
            return num_cmp(op, mv, float(nval)), dict(op = op, key = key, value = round(mv, CF_ROUND_DIGITS), threshold = float(nval))

        all_ev, any_conds = [], []
        for grp, op, key, sval, nval, ncc_keys in conds:
            if grp == 'all':
                ok, ev = _one(op, key, sval, nval, ncc_keys)
                if not ok:
                    return False, []
                all_ev.append(ev)
            else:
                any_conds.append((op, key, sval, nval, ncc_keys))
        if any_conds:
            for op, key, sval, nval, ncc_keys in any_conds:
                ok, ev = _one(op, key, sval, nval, ncc_keys)
                if ok:
                    all_ev.append(ev)
                    return True, all_ev
            return False, []
        return True, all_ev

    def _fetch_reactive_conditions_batch(
        self, kb_id: int, rule_idxs: Sequence[int], *, has_ncc: bool = True,
    ) -> dict[int, list[tuple[str, str, str, str, float | None, Sequence[str]]]]:
        if not rule_idxs:
            return {}
        ncc_map: dict[tuple[int, str, int], list[str]] = {}
        if has_ncc:
            for ri, grp, ci, fk in self._query_in('SELECT rule_idx, cond_group, cond_idx, fact_key FROM r_ncc_keys WHERE kb_id = ? AND rule_idx IN', rule_idxs, 'ORDER BY rule_idx ASC, cond_idx ASC, key_order ASC', prefix_params = (kb_id,)):
                ncc_map.setdefault((ri, grp, ci), []).append(fk)
        by_rule: dict[int, list[tuple[str, str, str, str, float | None, Sequence[str]]]] = {ri: [] for ri in rule_idxs}
        for ri, grp, ci, op, fk, sv, nv in self._query_in('SELECT rule_idx, cond_group, cond_idx, op, fact_key, str_val, num_val FROM r_conditions WHERE kb_id = ? AND rule_idx IN', rule_idxs, 'ORDER BY rule_idx ASC, cond_group ASC, cond_idx ASC', prefix_params = (kb_id,)):
            by_rule[ri].append((grp, op, fk, sv, float(nv) if exists(nv) else None, ncc_map.get((ri, grp, ci), ()) if ncc_map else ()))
        return by_rule

    def _reactive_state_dict(self, handle: int, *, wm: dict[str, Any] | None = None) -> dict[str, Any]:
        sess = wm if exists(wm) else self._get_r_sess(handle)
        kb_id = sess['kb_id']
        user_facts, derived_facts = sess['user_facts'], sess['derived_facts']
        measurements, derived_meas = sess['measurements'], sess['derived_meas']
        active_rules, just_map = sess['active_rules'], sess['just_map']
        ground_active, ground_just = sess['ground_active'], sess['ground_just']
        num_rules, num_binds, idx_fk, idx_mk, has_ncc, has_sup, has_out, has_al, _, _ = self._get_r_kb_meta(kb_id)

        all_facts = {k: (user_facts[k] if k in user_facts else derived_facts[k]) for k in sorted(set(user_facts) | set(derived_facts))}
        active_rows = self.adapter.fetchall(
            'SELECT r.rule_idx, r.rule_id, r.salience, r.citation, r.quote FROM r_active_rules a JOIN r_rules r ON r.kb_id = ? AND r.rule_idx = a.rule_idx WHERE a.handle_id = ? ORDER BY r.salience DESC, r.rule_idx ASC',
            (kb_id, handle),
        ) if active_rules else []
        active_idxs = [r[0] for r in active_rows]

        alerts_by_rule, outputs_by_rule = {}, {}
        if active_idxs:
            if has_al:
                for ri, al in self._query_in('SELECT rule_idx, alert FROM r_alerts WHERE kb_id = ? AND rule_idx IN', active_idxs, 'ORDER BY rule_idx ASC, alert_idx ASC', prefix_params = (kb_id,)):
                    alerts_by_rule.setdefault(ri, []).append(al)
            if has_out:
                for ri, oname, fb, unit, sval in self._query_in('SELECT rule_idx, name, from_bind, unit, static_val FROM r_outputs WHERE kb_id = ? AND rule_idx IN', active_idxs, 'ORDER BY rule_idx ASC, out_idx ASC', prefix_params = (kb_id,)):
                    outputs_by_rule.setdefault(ri, []).append((oname, fb, unit, sval))

        active_ids: list[str] = []
        rule_id_by_idx: dict[int, str] = {}
        alert_set: set[str] = set()
        out_map: dict[str, dict[str, Any]] = {}
        output_conflicts: list[dict[str, Any]] = []
        active_prov: dict[str, dict[str, str]] = {}
        out_sources: list[tuple[int, int, int, str, int, list[tuple[str, str, str, str]]]] = []

        for ri, rid, sal, cite, qt in active_rows:
            active_ids.append(rid)
            rule_id_by_idx[ri] = rid
            if alerts_by_rule:
                alert_set.update(alerts_by_rule.get(ri, ()))
            if cite or qt:
                active_prov[rid] = {k: v for k, v in (('citation', cite), ('quote', qt)) if v}
            routs = outputs_by_rule.get(ri)
            if routs:
                out_sources.append((-sal, 0, ri, rid, sal, routs))

        for gid, rec in sorted(ground_active.items(), key = lambda kv: (-kv[1]['salience'], kv[0])):
            active_ids.append(gid)
            alert_set.update(rec.get('alerts') or ())
            if rec.get('citation') or rec.get('quote'):
                active_prov[gid] = {k: rec[k] for k in ('citation', 'quote') if rec.get(k)}
            gouts = rec.get('outputs') or ()
            if gouts:
                out_sources.append((
                    -int(rec['salience']), 1, int(rec['rule_idx']), gid, int(rec['salience']),
                    [(str(o.get('name') or ''), str(o.get('from_bind') or ''), str(o.get('unit') or ''), str(o.get('value') or '')) for o in gouts],
                ))

        out_sources.sort(key = lambda s: (s[0], s[1], s[2], s[3]))
        for _, _, _, src_id, sal, olist in out_sources:
            for oname, fb, unit, sval in olist:
                mv = (measurements.get(fb) if fb in measurements else derived_meas.get(fb)) if fb else None
                cand = (
                    dict(value = round(mv, OUTPUT_ROUND_DIGITS), unit = unit, rule_id = src_id, salience = sal) if (fb and exists(mv))
                    else (dict(value = sval, unit = unit, rule_id = src_id, salience = sal) if not fb else None)
                )
                if exists(cand):
                    if oname not in out_map:
                        out_map[oname] = cand
                    elif out_map[oname]['value'] != cand['value']:
                        w = out_map[oname]
                        output_conflicts.append(dict(
                            output = oname, winner_rule_id = w['rule_id'], winner_salience = w['salience'], winner_value = w['value'],
                            overridden_rule_id = src_id, overridden_salience = sal, overridden_value = cand['value'], same_salience = (w['salience'] == sal),
                        ))
        active_ids.sort()

        fact_conflicts = []
        multi_keys = [
            fk for fk in (set(just_map) | set(ground_just))
            if len(just_map.get(fk, ())) + len(ground_just.get(fk, ())) > 1
        ]
        if multi_keys:
            missing_rids = sorted({
                s_ri for fk in multi_keys
                for s_ri, _, _ in just_map.get(fk, ())
                if s_ri not in rule_id_by_idx
            })
            if missing_rids:
                rule_id_by_idx.update(self._query_in(
                    'SELECT rule_idx, rule_id FROM r_rules WHERE kb_id = ? AND rule_idx IN',
                    missing_rids, prefix_params = (kb_id,),
                ))
            for fk in sorted(multi_keys):
                sups = sorted(
                    [((-sal, 0, ri, ''), rule_id_by_idx.get(ri, str(ri)), sal, fv) for ri, sal, fv in just_map.get(fk, ())]
                    + [((-sal, 1, 0, gid), gid, sal, fv) for gid, sal, fv in ground_just.get(fk, ())],
                    key = lambda s: s[0],
                )
                _, w_rid, w_sal, w_val = sups[0]
                for _, s_rid, s_sal, s_val in sups[1:]:
                    if s_val != w_val:
                        fact_conflicts.append(dict(
                            fact = fk,
                            winner_rule_id = w_rid, winner_salience = w_sal, winner_value = w_val,
                            overridden_rule_id = s_rid, overridden_salience = s_sal, overridden_value = s_val,
                            same_salience = (w_sal == s_sal),
                        ))

        suppressed_ids: list[str] = []
        if has_sup and active_idxs:
            cand_sup = self.adapter.fetchall(
                'SELECT DISTINCT s.lower_rule_idx, r.rule_id FROM r_supersedes s '
                'JOIN r_active_rules a_hi ON a_hi.handle_id = ? AND a_hi.rule_idx = s.higher_rule_idx '
                'JOIN r_rules r ON r.kb_id = s.kb_id AND r.rule_idx = s.lower_rule_idx '
                'LEFT JOIN r_active_rules a_lo ON a_lo.handle_id = ? AND a_lo.rule_idx = s.lower_rule_idx '
                'WHERE s.kb_id = ? AND a_lo.rule_idx IS NULL',
                (handle, handle, kb_id),
            )
            if cand_sup:
                cmap = self._fetch_reactive_conditions_batch(kb_id, [r[0] for r in cand_sup], has_ncc = has_ncc)
                suppressed_ids = sorted(rid for ri, rid in cand_sup if self._eval_reactive_rule(cmap[ri], user_facts, derived_facts, measurements, derived_meas)[0])

        return dict(
            facts = all_facts, derived_facts = {k: derived_facts[k] for k in sorted(derived_facts)},
            derived_measurements = {k: round(derived_meas[k], CF_ROUND_DIGITS) for k in sorted(derived_meas)},
            active_rules = active_ids, suppressed_rules = suppressed_ids, alerts = sorted(alert_set),
            outputs = {k: out_map[k] for k in sorted(out_map)}, output_conflicts = output_conflicts,
            fact_conflicts = fact_conflicts, active_rule_provenance = active_prov,
            tms_events = [dict(ev) for ev in sess['tms_events']],
            alpha_stats = dict(
                num_rules = num_rules, indexed_fact_keys = idx_fk, indexed_meas_keys = idx_mk, num_binds = num_binds,
                last_evaluated_rules = sess['last_eval'], last_propagation_steps = sess['last_prop'],
            ),
        )

    def reactive_state_dict(self, handle: int) -> dict[str, Any]:
        return self._reactive_state_dict(handle)

    def reactive_state_json(self, handle: int) -> str:
        return json.dumps(self._reactive_state_dict(handle))

    def _recompute_reactive_binds(
        self, kb_id: int, handle: int, dirty_meas: set[str], measurements: dict[str, float],
        derived_meas: dict[str, float], dirty_rules: set[int],
    ) -> list[tuple[Any, ...]]:
        edges, queue = [], set(dirty_meas)
        lookup = lambda n: (True, measurements[n], 0) if n in measurements else ((True, derived_meas[n], 0) if n in derived_meas else (False, 0.0, 0))
        for _ in range(MAX_BIND_PASSES):
            if not queue:
                break
            bidxs = sorted({r[0] for r in self._query_in('SELECT bind_idx FROM r_bind_deps WHERE kb_id = ? AND dep_key IN', sorted(queue), prefix_params = (kb_id,))})
            queue.clear()
            if not bidxs:
                break
            changed, upserts, dels = set(), [], []
            for _, bn, ejson, djson in self._query_in('SELECT bind_idx, name, expr_json, deps_json FROM r_binds WHERE kb_id = ? AND bind_idx IN', bidxs, 'ORDER BY bind_idx ASC', prefix_params = (kb_id,)):
                ok, val, _ = _eval_math_expr(json.loads(ejson), lookup)
                if ok:
                    is_chg = (bn not in derived_meas) or abs(derived_meas[bn] - val) > DIV_EPS
                    derived_meas[bn] = val
                    upserts.append((handle, bn, val))
                    if is_chg:
                        queue.add(bn)
                        changed.add(bn)
                        if self.record_traces:
                            edges.extend((str(dep), bn, f'BIND:{bn}', 0, 'bind') for dep in json.loads(djson))
                elif bn in derived_meas:
                    del derived_meas[bn]
                    dels.append((handle, bn))
                    queue.add(bn)
                    changed.add(bn)
            if upserts:
                self.adapter.executemany(self._sql_up_dm, upserts)
            if dels:
                self.adapter.executemany('DELETE FROM r_derived_meas WHERE handle_id = ? AND meas_key = ?', dels)
            if changed:
                dirty_rules.update(self._alpha_beta_rules('r_alpha_meas', 'meas_key', kb_id, handle, sorted(changed)))
        return edges

    def _recompute_fact_agg_binds(
        self, kb_id: int, handle: int, sess: dict[str, Any], dirty_rules: set[int], prop_step: int,
    ) -> tuple[set[str], list[tuple[Any, ...]]]:
        agg_binds = self._get_r_agg_binds(kb_id)
        if not agg_binds:
            return set(), []
        user_facts, derived_facts, derived_meas = sess['user_facts'], sess['derived_facts'], sess['derived_meas']
        changed: set[str] = set()
        upserts, dels, edges = [], [], []

        for _, bn, e in agg_binds:
            pfx, agg = str(e['fact_prefix']), str(e['agg_kind'])
            scale, offset = float(e['scale']), float(e['offset'])
            cnt, acc, matched_keys = 0, 0.0, []

            def _visit(fk: str, fv: str):
                nonlocal cnt, acc
                if not fk.startswith(pfx):
                    return
                if agg == 'count':
                    cnt += 1
                    matched_keys.append(fk)
                    return
                num = None
                try:
                    parsed = float(fv)
                    if math.isfinite(parsed):
                        num = parsed
                except (TypeError, ValueError):
                    if fv == 'true':
                        num = 1.0
                if exists(num):
                    if cnt == 0:
                        acc = num
                    elif agg == 'sum':
                        acc += num
                    elif agg == 'max':
                        if num > acc:
                            acc = num
                    elif agg == 'min':
                        if num < acc:
                            acc = num
                    cnt += 1
                    matched_keys.append(fk)

            for fk, fv in user_facts.items():
                _visit(fk, fv)
            for fk, fv in derived_facts.items():
                if fk not in user_facts:
                    _visit(fk, fv)

            ok, val = False, 0.0
            if cnt > 0:
                val = scale * (float(cnt) if agg == 'count' else acc) + offset
                ok = math.isfinite(val)
            elif e.get('has_default'):
                val = scale * float(e['default_val']) + offset
                ok = math.isfinite(val)
            elif agg == 'count' and not e.get('omit_if_empty'):
                val = offset
                ok = math.isfinite(val)

            if ok:
                is_chg = (bn not in derived_meas) or abs(derived_meas[bn] - val) > DIV_EPS
                derived_meas[bn] = val
                upserts.append((handle, bn, val))
                if is_chg:
                    changed.add(bn)
                    if self.record_traces:
                        edges.extend((fk, bn, f'BIND:{bn}', prop_step, 'bind') for fk in sorted(matched_keys))
            elif bn in derived_meas:
                del derived_meas[bn]
                dels.append((handle, bn))
                changed.add(bn)

        if upserts:
            self.adapter.executemany(self._sql_up_dm, upserts)
        if dels:
            self.adapter.executemany('DELETE FROM r_derived_meas WHERE handle_id = ? AND meas_key = ?', dels)
        if changed:
            dirty_rules.update(self._alpha_beta_rules('r_alpha_meas', 'meas_key', kb_id, handle, sorted(changed)))
        return changed, edges

    def _match_pattern_rule_sql(
        self, kb_id: int, handle: int, sess: dict[str, Any], meta: dict[str, Any],
        static_preds: frozenset[str], live_preds: set[str],
    ) -> list[tuple[dict[str, str], list[str], str, str]]:
        measurements, derived_meas = sess['measurements'], sess['derived_meas']

        def _meas_ok(cond: dict[str, Any], meas_key: str, env: dict[str, str] | None = None) -> bool:
            val = measurements.get(meas_key) if meas_key in measurements else derived_meas.get(meas_key)
            if not exists(val):
                return False
            sval = cond.get('str_val') or ''
            if sval and _has_vars(sval):
                if not exists(env):
                    return False
                try:
                    target = float(_render_tpl(sval, env))
                except ValueError:
                    return False
                if not math.isfinite(target):
                    return False
            else:
                target = float(cond['num_val'])
            return num_cmp(cond['op'], val, target)

        # short-circuit literal measurement gates before touching SQL
        if any(not _has_vars(c['key']) and not _has_vars(c.get('str_val') or '') and not _meas_ok(c, c['key']) for c in meta['meas_conds']):
            return []

        # order live predicates first so joins anchor on the small session working memory
        ordered = []
        for idx, cond in enumerate(meta['pos_conds']):
            pred = cond['slots'][0]
            in_static, in_live = pred in static_preds, pred in live_preds
            if not (in_static or in_live):
                return []
            mode = 'live' if not in_static else ('static' if not in_live else 'hybrid')
            rank = 0 if mode == 'live' else (1 if mode == 'hybrid' else 2)
            ordered.append((rank, idx, cond, mode))
        ordered.sort(key = lambda x: (x[0], x[1]))

        from_parts, from_params, where_parts, where_params = [], [], [], []
        var_col: dict[str, str] = {}
        src_order: list[int] = []

        def _bind_col(col: str, tok: str, conds: list[str], params: list[Any], *, allow_bind: bool):
            if tok == '{_}':
                return
            name = _var_slot(tok)
            if exists(name):
                if allow_bind and name not in var_col:
                    var_col[name] = col
                else:
                    conds.append(f'{col} = {var_col[name]}')
            else:
                conds.append(f'{col} = ?')
                params.append(tok)

        def _bind_atom(alias: str, cond: dict[str, Any], sql_conds: list[str], sql_params: list[Any], *, allow_bind: bool):
            for pos in range(3):
                _bind_col(f'{alias}.a{pos + 1}', cond['slots'][pos + 1], sql_conds, sql_params, allow_bind = allow_bind)
            str_val = cond['str_val']
            bind_val = (cond['op'] == 'eq' or bool(str_val)) if allow_bind else (
                bool(str_val) and (exists(_var_slot(str_val)) or not _has_vars(str_val))
            )
            if bind_val:
                _bind_col(f'{alias}.fact_val', str_val, sql_conds, sql_params, allow_bind = allow_bind)

        # positive join clauses
        sel_sources: list[str] = []
        for ti, (_, idx, cond, mode) in enumerate(ordered):
            alias, pred = f't{ti}', cond['slots'][0]
            if mode in ('live', 'static'):
                table, scope_col, scope_val = (
                    ('r_session_atoms', 'handle_id', handle) if mode == 'live' else ('r_kb_facts', 'kb_id', kb_id)
                )
                from_parts.append(f'{table} {alias}')
                where_parts.append(f'{alias}.{scope_col} = ? AND {alias}.pred = ?')
                where_params.extend((scope_val, pred))
            else:
                from_parts.append(
                    "(SELECT a1, a2, a3, fact_key, fact_val, '' AS citation, '' AS quote "
                    'FROM r_session_atoms WHERE handle_id = ? AND pred = ? UNION ALL '
                    'SELECT a1, a2, a3, fact_key, fact_val, citation, quote FROM r_kb_facts '
                    'WHERE kb_id = ? AND pred = ? AND NOT EXISTS '
                    f'(SELECT 1 FROM r_session_atoms s WHERE s.handle_id = ? AND s.fact_key = r_kb_facts.fact_key)) {alias}'
                )
                from_params.extend((handle, pred, kb_id, pred, handle))
            sel_sources.extend(
                (f'{alias}.fact_key', "''", "''") if mode == 'live'
                else (f'{alias}.fact_key', f'{alias}.citation', f'{alias}.quote')
            )
            _bind_atom(alias, cond, where_parts, where_params, allow_bind = True)
            src_order.append(idx)

        # stratified negation anti-joins
        for nj, neg_cond in enumerate(meta['neg_conds']):
            neg_pred = neg_cond['slots'][0]
            for table, alias, scope_col, scope_val, active in (
                ('r_session_atoms', f'nl{nj}', 'handle_id', handle, neg_pred in live_preds),
                ('r_kb_facts', f'ns{nj}', 'kb_id', kb_id, neg_pred in static_preds),
            ):
                if not active:
                    continue
                sub_conds, sub_params = [f'{alias}.{scope_col} = ?', f'{alias}.pred = ?'], [scope_val, neg_pred]
                _bind_atom(alias, neg_cond, sub_conds, sub_params, allow_bind = False)
                where_parts.append(f"NOT EXISTS (SELECT 1 FROM {table} {alias} WHERE {' AND '.join(sub_conds)})")
                where_params.extend(sub_params)

        # execute join, then apply inequality & measurement filters
        var_names = meta['vars']
        sel = [*(var_col[v] for v in var_names), *sel_sources]
        sql = f"SELECT DISTINCT {', '.join(sel)} FROM {', '.join(from_parts)} WHERE {' AND '.join(where_parts)}"
        rows = self.adapter.fetchall(sql, (*from_params, *where_params))

        num_vars = len(var_names)
        matches: list[tuple[dict[str, str], list[str], str, str]] = []
        for row in rows:
            env = {var_names[i]: str(row[i]) for i in range(num_vars)}
            if any(_render_tpl(c['key'], env) == _render_tpl(c['str_val'], env) for c in meta['ne_conds']):
                continue
            meas_keys = [_render_tpl(c['key'], env) for c in meta['meas_conds']]
            if not all(_meas_ok(c, mk, env) for c, mk in zip(meta['meas_conds'], meas_keys)):
                continue

            sources, provs = [], []
            for i, orig_pos in enumerate(src_order):
                fact_key, cite, qt = row[num_vars + 3 * i : num_vars + 3 * i + 3]
                if fact_key:
                    sources.append(str(fact_key))
                if cite or qt:
                    provs.append((orig_pos, str(cite), str(qt)))
            sources.extend(meas_keys)
            provs.sort(key = lambda x: x[0])
            citation = ' | '.join(dict.fromkeys(c for _, c, _ in provs if c))
            quote = ' | '.join(dict.fromkeys(q for _, _, q in provs if q))
            matches.append((env, sources, citation, quote))
        return matches

    def _eval_pattern_fixpoint(
        self, kb_id: int, handle: int, sess: dict[str, Any],
        prop_step_base: int, next_seq: int,
        tms_event_rows: list[tuple[Any, ...]], trace_steps: list[tuple[Any, ...]], trace_edges: list[tuple[Any, ...]],
    ) -> tuple[set[str], int, int, int]:
        static_preds, metas = self._get_r_pat_data(kb_id)
        if not metas:
            return set(), 0, 0, next_seq

        user_facts, derived_facts = sess['user_facts'], sess['derived_facts']
        just_map, tms_events = sess['just_map'], sess['tms_events']
        ground_active, ground_just = sess['ground_active'], sess['ground_just']

        # seed live atoms from propositional justifications + user facts
        seed_facts = {fk: min(sups, key = lambda s: (-s[1], s[0]))[2] for fk, sups in just_map.items() if sups}
        seed_facts.update(user_facts)
        self.adapter.execute('DELETE FROM r_session_atoms WHERE handle_id = ?', (handle,))
        live_atoms = dict(seed_facts)
        atom_ord = {fk: 0 for fk in seed_facts}
        live_preds = {_split_atom(fk)[0] for fk in seed_facts}
        if seed_facts:
            self.adapter.executemany(
                self._sql_up_satom,
                [(handle, *_split_atom(fk), fk, fv) for fk, fv in seed_facts.items()],
            )

        # stratified least-fixpoint evaluation
        new_active: dict[str, dict[str, Any]] = {}
        new_meta: dict[str, tuple[int, list[str], str]] = {}
        pat_eval, pat_prop, next_ord = 0, 0, 1

        for stratum in sorted({m['stratum'] for m in metas}):
            stratum_metas = [m for m in metas if m['stratum'] == stratum]
            for _ in range(MAX_TMS_STEPS):
                pat_prop += 1
                cur_hop, added_any = prop_step_base + pat_prop, False
                for meta in stratum_metas:
                    pat_eval += 1
                    rule_id, salience, rule_ins = meta['rule_id'], meta['salience'], []
                    for env, sources, citation, quote in self._match_pattern_rule_sql(kb_id, handle, sess, meta, static_preds, live_preds):
                        bindings = ','.join(f'{v}={env[v]}' for v in meta['vars'])
                        gid = f'{rule_id}({bindings})' if bindings else rule_id
                        asserted = {_render_tpl(k, env): _render_tpl(v, env) for k, v in meta['asserts']}
                        for fk, fv in asserted.items():
                            if fk not in live_atoms:
                                live_atoms[fk], atom_ord[fk] = fv, next_ord
                                next_ord += 1
                                pred, a1, a2, a3 = _split_atom(fk)
                                live_preds.add(pred)
                                rule_ins.append((handle, pred, a1, a2, a3, fk, fv))
                        if gid not in new_active:
                            rendered_outs = [
                                dict(
                                    name = _render_tpl(o['name'], env),
                                    from_bind = _render_tpl(o['from_bind'], env),
                                    unit = _render_tpl(o['unit'], env),
                                    value = _render_tpl(o['value'], env),
                                )
                                for o in (meta.get('outputs') or ())
                            ]
                            new_active[gid] = dict(
                                ground_id = gid, rule_idx = meta['rule_idx'], rule_id = rule_id, salience = salience,
                                asserted = asserted, alerts = [_render_tpl(al, env) for al in meta['alerts']],
                                outputs = rendered_outs,
                                citation = _render_tpl(meta['citation'], env) if meta['citation'] else citation,
                                quote = _render_tpl(meta['quote'], env) if meta['quote'] else quote,
                            )
                            new_meta[gid] = (cur_hop, list(dict.fromkeys(sources)), meta['name'])
                        else:
                            prev_hop, prev_srcs, rule_name = new_meta[gid]
                            new_meta[gid] = (prev_hop, list(dict.fromkeys((*prev_srcs, *sources))), rule_name)
                    if rule_ins:
                        self.adapter.executemany(self._sql_up_satom, rule_ins)
                        added_any = True
                if not added_any:
                    break

        # cycle-safe tms diff, persistence & lineage
        added_ids = sorted(set(new_active) - set(ground_active))
        retracted_ids = sorted(set(ground_active) - set(new_active))
        affected = (
            {fk for g in added_ids for fk in new_active[g]['asserted']}
            | {fk for g in retracted_ids for fk in ground_active[g]['asserted']}
        )
        ground_just.clear()
        for gid, rec in new_active.items():
            for fk, fv in rec['asserted'].items():
                ground_just.setdefault(fk, []).append((gid, rec['salience'], fv))

        changed_fkeys, newly_added, newly_retracted = set(), set(), set()
        df_up, df_del = [], []
        for fk in sorted(affected):
            had = derived_facts.get(fk)
            ok, w_val, w_ri, w_sal = _reconcile_fact_winner(fk, just_map, ground_just)
            if ok:
                if had != w_val:
                    changed_fkeys.add(fk)
                    if not exists(had):
                        newly_added.add(fk)
                derived_facts[fk] = w_val
                df_up.append((handle, fk, w_val, w_ri, w_sal))
            elif fk in derived_facts:
                del derived_facts[fk]
                df_del.append((handle, fk))
                changed_fkeys.add(fk)
                newly_retracted.add(fk)

        for sql, rows in (
            (self._sql_up_df, df_up),
            ('DELETE FROM r_derived_facts WHERE handle_id = ? AND fact_key = ?', df_del),
            ('DELETE FROM r_ground_active WHERE handle_id = ? AND ground_id = ?', [(handle, g) for g in retracted_ids]),
            (self._sql_up_gact, [_pack_ground_active(handle, new_active[g]) for g in added_ids]),
        ):
            if rows:
                self.adapter.executemany(sql, rows)

        for ev_kind, gids, src_map, filter_keys in (
            ('activated', added_ids, new_active, newly_added),
            ('retracted', retracted_ids, ground_active, newly_retracted),
        ):
            is_act = ev_kind == 'activated'
            for gid in gids:
                rec = src_map[gid]
                hop, sources, rule_name = new_meta[gid] if is_act else (prop_step_base + pat_prop, [], rec['rule_id'])
                ev_facts = [fk for fk in rec['asserted'] if fk in filter_keys]
                ev_matched = [dict(op = 'present', key = s, value = 'true') for s in sources]
                tms_events.append(dict(rule_id = gid, event = ev_kind, facts = ev_facts))
                tms_event_rows.append((
                    handle, next_seq, hop, rec['rule_idx'], gid, ev_kind,
                    json.dumps(ev_facts), json.dumps(ev_matched),
                ))
                next_seq += 1
                if not self.record_traces:
                    continue
                alert_dsts = [f'alert:{a}' for a in rec['alerts']]
                out_dsts = [f"output:{o['name']}" for o in (rec.get('outputs') or ()) if o.get('name')]
                fact_dsts = list(rec['asserted']) if is_act else ev_facts
                produced = [*fact_dsts, *alert_dsts, *out_dsts]
                target = (alert_dsts or out_dsts or fact_dsts or [gid])[0]
                trace_steps.append((
                    'reactive_tms', hop, gid, rule_name, ev_kind, target,
                    'active' if is_act else 'retracted', float(is_act), rec['salience'],
                    json.dumps(ev_matched), json.dumps(produced), rec['citation'], rec['quote'],
                ))
                if is_act:
                    dag_dsts = [*(fk for fk in rec['asserted'] if atom_ord.get(fk, 0) > 0), *alert_dsts, *out_dsts]
                    trace_edges.extend(
                        (src, dst, gid, hop, 'activated')
                        for dst in dag_dsts for src in sources
                        if src != dst and (dst.startswith(('alert:', 'output:')) or atom_ord.get(src, 0) < atom_ord[dst])
                    )

        ground_active.clear()
        ground_active.update(new_active)
        return changed_fkeys, pat_eval, pat_prop, next_seq

    def _propagate_reactive(
        self, kb_id: int, handle: int, sess: dict[str, Any], dirty_rules: set[int],
        prop_step_base: int, next_seq: int,
        tms_event_rows: list[tuple[Any, ...]], trace_steps: list[tuple[Any, ...]], trace_edges: list[tuple[Any, ...]],
    ) -> tuple[int, int, int]:
        user_facts, derived_facts = sess['user_facts'], sess['derived_facts']
        measurements, derived_meas = sess['measurements'], sess['derived_meas']
        active_rules, just_map = sess['active_rules'], sess['just_map']
        ground_just, tms_events = sess['ground_just'], sess['tms_events']
        _, _, _, _, has_ncc, has_sup, has_out, has_al, _, _ = self._get_r_kb_meta(kb_id)

        eval_cnt, prop_cnt = 0, 0
        for _ in range(MAX_TMS_STEPS):
            if not dirty_rules:
                break
            prop_cnt += 1
            cur_step = prop_step_base + prop_cnt
            batch_idxs = sorted(dirty_rules)
            dirty_rules.clear()

            batch_meta = self._query_in(
                'SELECT rule_idx, rule_id, name, salience, sup_rank, citation, quote FROM r_rules WHERE kb_id = ? AND rule_idx IN',
                batch_idxs, prefix_params = (kb_id,),
            )
            batch_meta.sort(key = lambda r: (r[4], -r[3], r[0]))
            ordered_idxs = [r[0] for r in batch_meta]

            conds_map = self._fetch_reactive_conditions_batch(kb_id, ordered_idxs, has_ncc = has_ncc)
            sup_by, sup_tgt = {}, {}
            if has_sup:
                for hi, lo in self._query_in('SELECT higher_rule_idx, lower_rule_idx FROM r_supersedes WHERE kb_id = ? AND lower_rule_idx IN', ordered_idxs, prefix_params = (kb_id,)):
                    sup_by.setdefault(lo, []).append(hi)
                for hi, lo in self._query_in('SELECT higher_rule_idx, lower_rule_idx FROM r_supersedes WHERE kb_id = ? AND higher_rule_idx IN', ordered_idxs, prefix_params = (kb_id,)):
                    sup_tgt.setdefault(hi, []).append(lo)
            asserts_map: dict[int, list[tuple[str, str]]] = {}
            for ri, fk, fv in self._query_in('SELECT rule_idx, fact_key, fact_val FROM r_asserts WHERE kb_id = ? AND rule_idx IN', ordered_idxs, 'ORDER BY rule_idx ASC, assert_idx ASC', prefix_params = (kb_id,)):
                asserts_map.setdefault(ri, []).append((fk, fv))
            alerts_map, outs_map = {}, {}
            if self.record_traces:
                if has_al:
                    for ri, al in self._query_in('SELECT rule_idx, alert FROM r_alerts WHERE kb_id = ? AND rule_idx IN', ordered_idxs, 'ORDER BY rule_idx ASC, alert_idx ASC', prefix_params = (kb_id,)):
                        alerts_map.setdefault(ri, []).append(al)
                if has_out:
                    for ri, oname in self._query_in('SELECT rule_idx, name FROM r_outputs WHERE kb_id = ? AND rule_idx IN', ordered_idxs, 'ORDER BY rule_idx ASC, out_idx ASC', prefix_params = (kb_id,)):
                        outs_map.setdefault(ri, []).append(oname)

            changed_fkeys: set[str] = set()
            act_ins, act_del = [], []
            j_up, j_del = [], []
            df_up: dict[str, tuple[Any, ...]] = {}
            df_del: set[str] = set()

            for ri, rid, rname, sal, _, cite, qt in batch_meta:
                eval_cnt += 1
                was_active = ri in active_rules
                is_sup = bool(sup_by) and any(hi in active_rules for hi in sup_by.get(ri, ()))
                is_active, matched_ev = (False, []) if is_sup else self._eval_reactive_rule(conds_map[ri], user_facts, derived_facts, measurements, derived_meas)

                if is_active and not was_active:
                    active_rules.add(ri)
                    act_ins.append((handle, ri))
                    added, all_asserted = [], []
                    for fk, fv in asserts_map.get(ri, ()):
                        all_asserted.append(fk)
                        sups = just_map.setdefault(fk, [])
                        for i, (s_ri, _, _) in enumerate(sups):
                            if s_ri == ri:
                                sups[i] = (ri, sal, fv)
                                break
                        else:
                            sups.append((ri, sal, fv))
                        j_up.append((handle, fk, ri, sal, fv))
                        _, w_val, w_ri, w_sal = _reconcile_fact_winner(fk, just_map, ground_just)
                        if derived_facts.get(fk) != w_val:
                            added.append(fk)
                            changed_fkeys.add(fk)
                        derived_facts[fk] = w_val
                        df_del.discard(fk)
                        df_up[fk] = (handle, fk, w_val, w_ri, w_sal)
                    if sup_tgt:
                        dirty_rules.update(sup_tgt.get(ri, ()))
                    tms_events.append(dict(rule_id = rid, event = 'activated', facts = added))
                    tms_event_rows.append((handle, next_seq, cur_step, ri, rid, 'activated', json.dumps(added), json.dumps(matched_ev)))
                    next_seq += 1
                    if self.record_traces:
                        r_al = [f'alert:{a}' for a in alerts_map.get(ri, ())]
                        r_ou = [f'output:{o}' for o in outs_map.get(ri, ())]
                        prod = [*all_asserted, *r_al, *r_ou]
                        tgt = (r_al or r_ou or all_asserted or [rid])[0]
                        trace_steps.append(('reactive_tms', cur_step, rid, rname, 'activated', tgt, 'active', 1.0, sal, json.dumps(matched_ev), json.dumps(prod), cite, qt))
                        srcs = [ev['key'] for ev in matched_ev if ev.get('key') and ev.get('op') != 'not_present']
                        for ev in matched_ev:
                            if ev.get('op') == 'ncc' and ev.get('missing_keys'):
                                srcs.append(f"ncc_missing:{','.join(ev['missing_keys'])}")
                            elif ev.get('op') == 'not_present' and ev.get('key') and not srcs:
                                srcs.append(f"not_present:{ev['key']}")
                        trace_edges.extend((src, dst, rid, cur_step, 'activated') for dst in prod for src in srcs)

                elif was_active and not is_active:
                    active_rules.discard(ri)
                    act_del.append((handle, ri))
                    retracted = []
                    for fk, _ in asserts_map.get(ri, ()):
                        sups = just_map.get(fk)
                        if not sups:
                            continue
                        kept = [s for s in sups if s[0] != ri]
                        j_del.append((handle, fk, ri))
                        if kept:
                            just_map[fk] = kept
                        else:
                            just_map.pop(fk, None)
                        has_any, w_val, w_ri, w_sal = _reconcile_fact_winner(fk, just_map, ground_just)
                        if not has_any:
                            if fk in derived_facts:
                                del derived_facts[fk]
                                df_up.pop(fk, None)
                                df_del.add(fk)
                                retracted.append(fk)
                                changed_fkeys.add(fk)
                        elif derived_facts.get(fk) != w_val:
                            derived_facts[fk] = w_val
                            df_del.discard(fk)
                            df_up[fk] = (handle, fk, w_val, w_ri, w_sal)
                            changed_fkeys.add(fk)
                    if sup_tgt:
                        dirty_rules.update(sup_tgt.get(ri, ()))
                    tms_events.append(dict(rule_id = rid, event = 'retracted', facts = retracted))
                    tms_event_rows.append((handle, next_seq, cur_step, ri, rid, 'retracted', json.dumps(retracted), '[]'))
                    next_seq += 1
                    if self.record_traces:
                        r_al = [f'alert:{a}' for a in alerts_map.get(ri, ())]
                        r_ou = [f'output:{o}' for o in outs_map.get(ri, ())]
                        ret_items = [*retracted, *r_al, *r_ou]
                        tgt = (r_al or retracted or [rid])[0]
                        trace_steps.append(('reactive_tms', cur_step, rid, rname, 'retracted', tgt, 'retracted', 0.0, sal, '[]', json.dumps(ret_items), cite, qt))

            # flush step working-memory mutations in batched C loops before next SQL beta-filter
            if act_ins:
                self.adapter.executemany(self._sql_ins_act, act_ins)
            if act_del:
                self.adapter.executemany('DELETE FROM r_active_rules WHERE handle_id = ? AND rule_idx = ?', act_del)
            if j_up:
                self.adapter.executemany(self._sql_up_just, j_up)
            if j_del:
                self.adapter.executemany('DELETE FROM r_justifications WHERE handle_id = ? AND fact_key = ? AND rule_idx = ?', j_del)
            if df_up:
                self.adapter.executemany(self._sql_up_df, list(df_up.values()))
            if df_del:
                self.adapter.executemany('DELETE FROM r_derived_facts WHERE handle_id = ? AND fact_key = ?', [(handle, fk) for fk in df_del])
            if changed_fkeys:
                dirty_rules.update(self._alpha_beta_rules('r_alpha_fact', 'fact_key', kb_id, handle, sorted(changed_fkeys)))

        return eval_cnt, prop_cnt, next_seq

    def reactive_update_dict(
        self, handle: int, assert_facts: Any = None, retract_facts: Any = None,
        measurements_in: Any = None, retract_measurements: Any = None,
    ) -> dict[str, Any]:
        sess = self._get_r_sess(handle)
        kb_id, next_seq = sess['kb_id'], sess['next_event_seq']
        user_facts, measurements, derived_meas = sess['user_facts'], sess['measurements'], sess['derived_meas']
        _, num_binds, *_, has_pat, has_agg = self._get_r_kb_meta(kb_id)

        dirty_rules, dirty_meas, dirty_fkeys, dirty_mkeys = set(), set(), set(), set()

        with self.adapter.transaction():
            if not sess['initialized']:
                sess['initialized'] = True
                self.adapter.execute('UPDATE r_sessions SET initialized = 1 WHERE handle_id = ?', (handle,))
                dirty_rules.update(ri for (ri,) in self.adapter.fetchall('SELECT rule_idx FROM r_rules WHERE kb_id = ? AND vacuously_eligible = 1', (kb_id,)))

            if assert_facts:
                an = json.loads(assert_facts) if isinstance(assert_facts, str) else assert_facts
                items = (
                    ((str(k), json_as_str(v)) for k, v in an.items()) if isinstance(an, dict)
                    else ((str(k), 'true') for k in an) if isinstance(an, (list, tuple, set)) else ()
                )
                rows_a = []
                for ks, vs in items:
                    user_facts[ks] = vs
                    rows_a.append((handle, ks, vs))
                    dirty_fkeys.add(ks)
                if rows_a:
                    self.adapter.executemany(self._sql_up_uf, rows_a)

            if retract_facts:
                rn = json.loads(retract_facts) if isinstance(retract_facts, str) else retract_facts
                present_ret = [str(k) for k in rn if str(k) in user_facts] if isinstance(rn, (list, tuple, set)) else []
                if present_ret:
                    for k in present_ret:
                        user_facts.pop(k, None)
                    for i in range(0, len(present_ret), _IN_CHUNK_SIZE):
                        chunk = present_ret[i:i + _IN_CHUNK_SIZE]
                        self.adapter.execute(f'DELETE FROM r_user_facts WHERE handle_id = ? AND fact_key IN ({qmarks(len(chunk))})', (handle, *chunk))
                    dirty_fkeys.update(present_ret)

            if measurements_in:
                mn = json.loads(measurements_in) if isinstance(measurements_in, str) else measurements_in
                if isinstance(mn, dict) and mn:
                    rows_m = []
                    for k, v in mn.items():
                        ks, fv = str(k), finite_float(v, f'reactive.{k}')
                        measurements[ks] = fv
                        rows_m.append((handle, ks, fv))
                        dirty_meas.add(ks)
                        dirty_mkeys.add(ks)
                    self.adapter.executemany(self._sql_up_m, rows_m)

            if retract_measurements:
                rmn = json.loads(retract_measurements) if isinstance(retract_measurements, str) else retract_measurements
                present_rm = [str(k) for k in rmn if str(k) in measurements] if isinstance(rmn, (list, tuple, set)) else []
                if present_rm:
                    for k in present_rm:
                        measurements.pop(k, None)
                    for i in range(0, len(present_rm), _IN_CHUNK_SIZE):
                        chunk = present_rm[i:i + _IN_CHUNK_SIZE]
                        self.adapter.execute(f'DELETE FROM r_measurements WHERE handle_id = ? AND meas_key IN ({qmarks(len(chunk))})', (handle, *chunk))
                    dirty_meas.update(present_rm)
                    dirty_mkeys.update(present_rm)

            if dirty_fkeys:
                dirty_rules.update(self._alpha_beta_rules('r_alpha_fact', 'fact_key', kb_id, handle, sorted(dirty_fkeys)))
            if dirty_mkeys:
                dirty_rules.update(self._alpha_beta_rules('r_alpha_meas', 'meas_key', kb_id, handle, sorted(dirty_mkeys)))

            bind_edges = self._recompute_reactive_binds(kb_id, handle, dirty_meas, measurements, derived_meas, dirty_rules) if (num_binds and dirty_meas) else []

            last_eval, last_prop = 0, 0
            tms_event_rows, trace_steps, trace_edges = [], [], list(bind_edges)

            for _ in range(MAX_TMS_STEPS if (has_pat or has_agg) else 1):
                if dirty_rules:
                    p_eval, p_prop, next_seq = self._propagate_reactive(
                        kb_id, handle, sess, dirty_rules, last_prop, next_seq,
                        tms_event_rows, trace_steps, trace_edges,
                    )
                    last_eval += p_eval
                    last_prop += p_prop

                if not (has_pat or has_agg):
                    break

                pat_changed: set[str] = set()
                if has_pat:
                    pat_changed, p_eval, p_prop, next_seq = self._eval_pattern_fixpoint(
                        kb_id, handle, sess, last_prop, next_seq,
                        tms_event_rows, trace_steps, trace_edges,
                    )
                    last_eval += p_eval
                    last_prop += p_prop
                    if pat_changed:
                        dirty_rules.update(self._alpha_beta_rules('r_alpha_fact', 'fact_key', kb_id, handle, sorted(pat_changed)))

                agg_changed: set[str] = set()
                if has_agg:
                    agg_changed, agg_edges = self._recompute_fact_agg_binds(kb_id, handle, sess, dirty_rules, last_prop)
                    if agg_edges:
                        trace_edges.extend(agg_edges)
                    if agg_changed:
                        dep_edges = self._recompute_reactive_binds(kb_id, handle, agg_changed, measurements, derived_meas, dirty_rules)
                        if dep_edges:
                            trace_edges.extend(dep_edges)

                if not dirty_rules and not pat_changed and not agg_changed:
                    break

            if tms_event_rows:
                self.adapter.executemany('INSERT INTO r_tms_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)', tms_event_rows)
            sess.update(last_eval = last_eval, last_prop = last_prop, next_event_seq = next_seq)
            self.adapter.execute(
                'UPDATE r_sessions SET last_evaluated_rules = ?, last_propagation_steps = ?, next_event_seq = ? WHERE handle_id = ?',
                (last_eval, last_prop, next_seq, handle),
            )
            state = self._reactive_state_dict(handle, wm = sess)
            if trace_steps:
                self._record_trace(
                    'reactive', handle, kb_id, f'reactive_kb_{kb_id}', 'updated',
                    dict(active_rules = len(state['active_rules']), alerts = len(state['alerts']), propagation_steps = last_prop, evaluated_rules = last_eval),
                    trace_steps, trace_edges, in_transaction = True,
                )
        return state

    def reactive_update_json(
        self, handle: int, assert_json: str = '', retract_json: str = '',
        meas_json: str = '', retract_meas_json: str = '',
    ) -> str:
        return json.dumps(self.reactive_update_dict(handle, assert_json, retract_json, meas_json, retract_meas_json))

    def reactive_snapshot_json(self, handle: int) -> str:
        sess = self._get_r_sess(handle)
        kb_id = sess['kb_id']
        active_ids = sorted(
            r[0] for r in self.adapter.fetchall(
                'SELECT r.rule_id FROM r_active_rules a JOIN r_rules r ON r.kb_id = ? AND r.rule_idx = a.rule_idx WHERE a.handle_id = ?',
                (kb_id, handle),
            )
        )
        just_obj: dict[str, list[dict[str, Any]]] = {}
        for fk, rid, sal, fv in self.adapter.fetchall(
            'SELECT j.fact_key, r.rule_id, j.salience, j.fact_val FROM r_justifications j JOIN r_rules r ON r.kb_id = ? AND r.rule_idx = j.rule_idx WHERE j.handle_id = ? ORDER BY j.fact_key ASC, j.rule_idx ASC',
            (kb_id, handle),
        ):
            just_obj.setdefault(fk, []).append(dict(rule_id = rid, salience = sal, value = fv))
        snap_obj = dict(
            schema_version = 1, initialized = sess['initialized'],
            last_evaluated_rules = sess['last_eval'], last_propagation_steps = sess['last_prop'],
            user_facts = {k: sess['user_facts'][k] for k in sorted(sess['user_facts'])},
            derived_facts = {k: sess['derived_facts'][k] for k in sorted(sess['derived_facts'])},
            measurements = {k: sess['measurements'][k] for k in sorted(sess['measurements'])},
            derived_measurements = {k: sess['derived_meas'][k] for k in sorted(sess['derived_meas'])},
            active_rules = active_ids, justifications = just_obj, tms_events = [dict(e) for e in sess['tms_events']],
        )
        if sess['ground_active']:
            ga_fields = ('ground_id', 'rule_id', 'salience', 'asserted', 'alerts', 'citation', 'quote')
            ga_list = []
            for _, rec in sorted(sess['ground_active'].items()):
                item = {k: rec[k] for k in ga_fields}
                if rec.get('outputs'):
                    item['outputs'] = list(rec['outputs'])
                ga_list.append(item)
            snap_obj['ground_active'] = ga_list
        return json.dumps(snap_obj)

    def reactive_restore_json(self, handle: int, state_json: str, recompute: bool = False) -> str:
        kb_id = self.reactive_kb_id(handle)
        snap = json.loads(state_json)
        if not isinstance(snap, dict):
            raise ValueError('reactive snapshot must be a json object')
        if recompute:
            self.reactive_reset(handle)
            uf = snap['user_facts'] if isinstance(snap.get('user_facts'), dict) else {}
            ms = snap['measurements'] if isinstance(snap.get('measurements'), dict) else {}
            return json.dumps(self.reactive_update_dict(handle, uf, None, ms, None))

        ref_rids = {str(r) for r in (snap.get('active_rules') or ())} | {
            str(item['rule_id']) for arr in (snap.get('justifications') or {}).values() for item in arr
        }
        rid_to_meta = {
            rid: (ri, sal) for ri, rid, sal in self._query_in(
                'SELECT rule_idx, rule_id, salience FROM r_rules WHERE kb_id = ? AND rule_id IN',
                sorted(ref_rids), prefix_params = (kb_id,),
            )
        } if ref_rids else {}

        for rid in snap.get('active_rules') or ():
            if str(rid) not in rid_to_meta:
                raise ValueError(f"reactive snapshot references unknown rule_id '{rid}' (pass recompute=true to migrate)")

        restored_just = []
        for fk, arr in (snap.get('justifications') or {}).items():
            for item in arr:
                rid = str(item['rule_id'])
                if rid not in rid_to_meta:
                    raise ValueError(f"reactive snapshot justification references unknown rule_id '{rid}' (pass recompute=true to migrate)")
                ri, def_sal = rid_to_meta[rid]
                restored_just.append((handle, str(fk), ri, int(item.get('salience', def_sal)), str(item.get('value', 'true'))))

        self.reactive_reset(handle)
        with self.adapter.transaction():
            ev_rows = [
                (handle, seq, 0, -1, str(ev.get('rule_id') or ''), str(ev.get('event') or ''), json.dumps([str(x) for x in (ev.get('facts') or ())]), '[]')
                for seq, ev in enumerate(snap.get('tms_events') or (), start = 1)
            ]
            self.adapter.executemany('INSERT INTO r_user_facts VALUES (?, ?, ?)', [(handle, str(k), json_as_str(v)) for k, v in (snap.get('user_facts') or {}).items()])
            self.adapter.executemany('INSERT INTO r_derived_facts VALUES (?, ?, ?, ?, ?)', [(handle, str(k), json_as_str(v), -1, 0) for k, v in (snap.get('derived_facts') or {}).items()])
            self.adapter.executemany('INSERT INTO r_measurements VALUES (?, ?, ?)', [(handle, str(k), finite_float(v, f'snapshot.measurements.{k}')) for k, v in (snap.get('measurements') or {}).items()])
            self.adapter.executemany('INSERT INTO r_derived_meas VALUES (?, ?, ?)', [(handle, str(k), finite_float(v, f'snapshot.derived_measurements.{k}')) for k, v in (snap.get('derived_measurements') or {}).items()])
            self.adapter.executemany('INSERT INTO r_active_rules VALUES (?, ?)', [(handle, rid_to_meta[str(rid)][0]) for rid in (snap.get('active_rules') or ())])
            self.adapter.executemany('INSERT INTO r_justifications VALUES (?, ?, ?, ?, ?)', restored_just)
            self.adapter.executemany('INSERT INTO r_tms_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)', ev_rows)
            ga_snap = snap.get('ground_active') or ()
            if ga_snap:
                r_all = dict(self.adapter.fetchall('SELECT rule_id, rule_idx FROM r_rules WHERE kb_id = ?', (kb_id,)))
                self.adapter.executemany(
                    self._sql_up_gact,
                    [_pack_ground_active(handle, rc, r_all.get(str(rc.get('rule_id', '')), -1)) for rc in ga_snap],
                )
                all_rest = {**(snap.get('derived_facts') or {}), **(snap.get('user_facts') or {})}
                self.adapter.executemany(
                    self._sql_up_satom,
                    [(handle, *_split_atom(str(k)), str(k), json_as_str(v)) for k, v in all_rest.items()],
                )
            self.adapter.execute(
                'UPDATE r_sessions SET initialized = ?, last_evaluated_rules = ?, last_propagation_steps = ?, next_event_seq = ? WHERE handle_id = ?',
                (int(bool(snap.get('initialized', True))), int(snap.get('last_evaluated_rules', 0) or 0), int(snap.get('last_propagation_steps', 0) or 0), len(ev_rows) + 1, handle),
            )
        self._r_sess.pop(handle, None)
        return json.dumps(self._reactive_state_dict(handle))

    # 4. relational reasoning trace queries & introspection

    def list_runs(self, engine_kind: str | None = None, *, limit: int = 100) -> list[dict[str, Any]]:
        if exists(engine_kind):
            rows = self.adapter.fetchall('SELECT run_id, engine_kind, handle_id, kb_id, kb_name, status, summary_json FROM es_trace_runs WHERE engine_kind = ? ORDER BY run_id DESC LIMIT ?', (engine_kind, int(limit)))
        else:
            rows = self.adapter.fetchall('SELECT run_id, engine_kind, handle_id, kb_id, kb_name, status, summary_json FROM es_trace_runs ORDER BY run_id DESC LIMIT ?', (int(limit),))
        return [dict(run_id = r[0], engine_kind = r[1], handle_id = r[2], kb_id = r[3], kb_name = r[4], status = r[5], summary = json.loads(r[6])) for r in rows]

    def get_trace(self, run_id: int) -> dict[str, Any]:
        r = self.adapter.fetchone('SELECT run_id, engine_kind, handle_id, kb_id, kb_name, status, summary_json FROM es_trace_runs WHERE run_id = ?', (int(run_id),))
        if not exists(r):
            raise ValueError(f'unknown trace run_id: {run_id}')
        steps = [
            dict(step_seq = s[0], phase = s[1], hop = s[2], rule_id = s[3], rule_name = s[4], action = s[5],
                 target = s[6], outcome = s[7], cf = float(s[8]), salience = s[9],
                 matched_evidence = json.loads(s[10]), produced = json.loads(s[11]), citation = s[12], quote = s[13])
            for s in self.adapter.fetchall(
                'SELECT step_seq, phase, hop, rule_id, rule_name, action, target, outcome, cf, salience, matched_evidence_json, produced_json, citation, quote FROM es_trace_steps WHERE run_id = ? ORDER BY step_seq ASC',
                (int(run_id),),
            )
        ]
        return dict(run_id = r[0], engine_kind = r[1], handle_id = r[2], kb_id = r[3], kb_name = r[4], status = r[5], summary = json.loads(r[6]), steps = steps)

    def trace_lineage(self, run_id: int, target_fact: str, *, max_depth: int = 32) -> list[dict[str, Any]]:
        """SQL WITH RECURSIVE backward proof-lineage query from target fact/alert back to raw inputs."""
        rows = self.adapter.fetchall(
            'WITH RECURSIVE lineage(dst_fact, src_fact, rule_id, hop, event, depth) AS ('
            '  SELECT dst_fact, src_fact, rule_id, hop, event, 1 FROM es_trace_edges WHERE run_id = ? AND dst_fact = ? '
            '  UNION '
            '  SELECT e.dst_fact, e.src_fact, e.rule_id, e.hop, e.event, l.depth + 1 '
            '  FROM es_trace_edges e JOIN lineage l ON e.dst_fact = l.src_fact WHERE e.run_id = ? AND l.depth < ?'
            ') SELECT DISTINCT dst_fact, src_fact, rule_id, hop, event, depth FROM lineage ORDER BY hop ASC, depth DESC, rule_id ASC, src_fact ASC',
            (int(run_id), str(target_fact), int(run_id), int(max_depth)),
        )
        return [dict(dst_fact = r[0], src_fact = r[1], rule_id = r[2], hop = r[3], event = r[4], depth = r[5]) for r in rows]

    def reactive_session_lineage(self, handle: int, target_fact: str, *, max_depth: int = 32) -> list[dict[str, Any]]:
        """Trace lineage of a reactive fact/alert across the current session epoch using SQL recursive CTE."""
        srow = self.adapter.fetchone('SELECT min_trace_run_id FROM r_sessions WHERE handle_id = ?', (int(handle),))
        min_run = int(srow[0]) if exists(srow) and exists(srow[0]) else 0
        rows = self.adapter.fetchall(
            'WITH RECURSIVE lineage(dst_fact, src_fact, rule_id, hop, event, depth, run_id) AS ('
            "  SELECT e.dst_fact, e.src_fact, e.rule_id, e.hop, e.event, 1, e.run_id FROM es_trace_edges e JOIN es_trace_runs r ON r.run_id = e.run_id "
            "  WHERE r.engine_kind = 'reactive' AND r.handle_id = ? AND r.run_id >= ? AND e.dst_fact = ? "
            '  UNION '
            '  SELECT e.dst_fact, e.src_fact, e.rule_id, e.hop, e.event, l.depth + 1, e.run_id '
            '  FROM es_trace_edges e JOIN es_trace_runs r ON r.run_id = e.run_id JOIN lineage l ON e.dst_fact = l.src_fact '
            "  WHERE r.engine_kind = 'reactive' AND r.handle_id = ? AND r.run_id >= ? AND l.depth < ?"
            ') SELECT DISTINCT dst_fact, src_fact, rule_id, hop, event, depth, run_id FROM lineage ORDER BY run_id ASC, hop ASC, depth DESC, rule_id ASC, src_fact ASC',
            (int(handle), min_run, str(target_fact), int(handle), min_run, int(max_depth)),
        )
        return [dict(dst_fact = r[0], src_fact = r[1], rule_id = r[2], hop = r[3], event = r[4], depth = r[5], run_id = r[6]) for r in rows]

    def backward_kb_id(self, handle: int) -> int:
        row = self.adapter.fetchone('SELECT kb_id FROM b_handles WHERE handle_id = ?', (int(handle),))
        if not exists(row):
            raise ValueError(f'invalid backward engine handle: {handle}')
        return int(row[0])

    def hypothesis_kb_id(self, handle: int) -> int:
        kb_id = self._h_handle_kb.get(int(handle))
        if exists(kb_id):
            return int(kb_id)
        row = self.adapter.fetchone('SELECT kb_id FROM h_handles WHERE handle_id = ?', (int(handle),))
        if not exists(row):
            raise ValueError(f'invalid hypothesis engine handle: {handle}')
        self._h_handle_kb[int(handle)] = int(row[0])
        return int(row[0])

    def register_kb(
        self,
        slug: str,
        kb_bundle: dict[str, Any],
        *,
        category: str = '',
        tags: Sequence[str] = (),
        source_path: str = '',
        metadata: dict[str, Any] | None = None,
        b_kb_id: int | None = None,
        h_kb_id: int | None = None,
        r_kb_id: int | None = None,
        ingest_layers: bool = True,
    ) -> dict[str, Any]:
        """Standardized DB ingestion & catalog registration for a clinical KB bundle keyed by canonical slug."""
        clean_slug = str(slug or '').strip()
        if not clean_slug:
            raise ValueError('register_kb requires a non-empty slug')

        b_spec = kb_bundle.get('backward') if isinstance(kb_bundle.get('backward'), dict) else (
            kb_bundle if ('parameters' in kb_bundle and 'contexts' in kb_bundle and 'reactive' not in kb_bundle) else None
        )
        h_spec = kb_bundle.get('hypotheses') if isinstance(kb_bundle.get('hypotheses'), dict) else (
            kb_bundle if ('findings' in kb_bundle and 'hypotheses' in kb_bundle and 'reactive' not in kb_bundle) else None
        )
        r_spec = kb_bundle.get('reactive') if isinstance(kb_bundle.get('reactive'), dict) else (
            kb_bundle if ('rules' in kb_bundle and not exists(b_spec) and not exists(h_spec)) else None
        )

        if ingest_layers:
            if not exists(b_kb_id) and exists(b_spec):
                b_kb_id = self._compile_backward_kb_to_db(json.dumps(b_spec))
            if not exists(h_kb_id) and exists(h_spec):
                h_kb_id = self._compile_hypothesis_kb_to_db(json.dumps(h_spec))
            if not exists(r_kb_id) and exists(r_spec):
                r_norm = r_spec
                rules = r_spec.get('rules') or ()
                if any(isinstance(r, dict) and r.get('supersedes_if_present') for r in rules):
                    present_ids = {str(r['id']) for r in rules if isinstance(r, dict) and r.get('id')}
                    compiled_rules = []
                    for r in rules:
                        if not isinstance(r, dict) or not r.get('supersedes_if_present'):
                            compiled_rules.append(r)
                            continue
                        cr = {k: v for k, v in r.items() if k != 'supersedes_if_present'}
                        ms = list(dict.fromkeys([
                            *(str(s) for s in (r.get('supersedes') or ())),
                            *(str(s) for s in (r.get('supersedes_if_present') or ()) if str(s) in present_ids),
                        ]))
                        if ms:
                            cr['supersedes'] = ms
                        compiled_rules.append(cr)
                    r_norm = {**r_spec, 'rules': compiled_rules}
                r_kb_id = self._compile_reactive_kb_to_db(json.dumps(r_norm))

        num_b_rules = len((b_spec or {}).get('rules') or ())
        h_hyps = (h_spec or {}).get('hypotheses') or {}
        num_h_hyps = len(h_hyps) if isinstance(h_hyps, (dict, list)) else 0
        num_r_rules = len((r_spec or {}).get('rules') or ())
        num_r_facts = len((r_spec or {}).get('facts') or ())

        fp_payload = dict(backward = b_spec, hypotheses = h_spec, reactive = r_spec)
        kb_fp = canonical_fingerprint(fp_payload)
        kb_name = str(kb_bundle.get('name') or clean_slug)
        kb_ver = str(kb_bundle.get('version') or '1.0.0')
        kb_meta_dict = dict(kb_bundle.get('kb_meta') or {})
        if metadata:
            kb_meta_dict.update(metadata)
        cat = str(category or kb_meta_dict.get('category') or 'custom')
        tag_list = list(dict.fromkeys(str(t) for t in (tags or kb_meta_dict.get('tags') or ())))
        prov = kb_bundle.get('provenance') or {}

        with self.adapter.transaction():
            self.adapter.execute(
                self._sql_up_kbreg,
                (
                    clean_slug, kb_name, kb_ver, cat, json.dumps(tag_list), kb_fp, str(source_path or ''),
                    b_kb_id, h_kb_id, r_kb_id, num_b_rules, num_h_hyps, num_r_rules, num_r_facts,
                    json.dumps(prov), json.dumps(kb_meta_dict),
                ),
            )
            members = kb_bundle.get('kb_manifest')
            if isinstance(members, dict) and members:
                for order_idx, (mslug, minfo) in enumerate(members.items()):
                    mfp = str((minfo or {}).get('fingerprint') or '')
                    self.adapter.execute(
                        self._sql_up_kbmem,
                        (clean_slug, kb_fp, order_idx, str(mslug), mfp),
                    )

        return dict(
            slug = clean_slug, name = kb_name, version = kb_ver, category = cat, tags = tag_list,
            kb_fingerprint = kb_fp, source_path = str(source_path or ''),
            b_kb_id = b_kb_id, h_kb_id = h_kb_id, r_kb_id = r_kb_id,
            num_b_rules = num_b_rules, num_h_hyps = num_h_hyps,
            num_r_rules = num_r_rules, num_r_facts = num_r_facts,
        )

    def get_registered_kb(self, slug: str) -> dict[str, Any] | None:
        row = self.adapter.fetchone(
            'SELECT slug, name, version, category, tags_json, kb_fingerprint, source_path, '
            'b_kb_id, h_kb_id, r_kb_id, num_b_rules, num_h_hyps, num_r_rules, num_r_facts, '
            'provenance_json, metadata_json FROM kb_registry WHERE slug = ?',
            (str(slug),),
        )
        if not exists(row):
            return None
        return dict(
            slug = row[0], name = row[1], version = row[2], category = row[3],
            tags = json.loads(row[4] or '[]'), kb_fingerprint = row[5], source_path = row[6],
            b_kb_id = row[7], h_kb_id = row[8], r_kb_id = row[9],
            num_b_rules = row[10], num_h_hyps = row[11], num_r_rules = row[12], num_r_facts = row[13],
            provenance = json.loads(row[14] or '{}'), metadata = json.loads(row[15] or '{}'),
        )

    def list_registered_kbs(self, *, category: str | None = None) -> list[dict[str, Any]]:
        if exists(category):
            rows = self.adapter.fetchall(
                'SELECT slug, name, version, category, tags_json, kb_fingerprint, source_path, '
                'b_kb_id, h_kb_id, r_kb_id, num_b_rules, num_h_hyps, num_r_rules, num_r_facts '
                'FROM kb_registry WHERE category = ? ORDER BY slug ASC',
                (str(category),),
            )
        else:
            rows = self.adapter.fetchall(
                'SELECT slug, name, version, category, tags_json, kb_fingerprint, source_path, '
                'b_kb_id, h_kb_id, r_kb_id, num_b_rules, num_h_hyps, num_r_rules, num_r_facts '
                'FROM kb_registry ORDER BY category ASC, slug ASC',
            )
        return [
            dict(
                slug = r[0], name = r[1], version = r[2], category = r[3],
                tags = json.loads(r[4] or '[]'), kb_fingerprint = r[5], source_path = r[6],
                b_kb_id = r[7], h_kb_id = r[8], r_kb_id = r[9],
                num_b_rules = r[10], num_h_hyps = r[11], num_r_rules = r[12], num_r_facts = r[13],
            )
            for r in rows
        ]

    def delete_registered_kb(self, slug: str) -> bool:
        existed = exists(self.adapter.fetchone('SELECT 1 FROM kb_registry WHERE slug = ?', (str(slug),)))
        if not existed:
            return False
        with self.adapter.transaction():
            self.adapter.execute('DELETE FROM kb_bundle_members WHERE bundle_slug = ?', (str(slug),))
            self.adapter.execute('DELETE FROM kb_registry WHERE slug = ?', (str(slug),))
        return True

    def table_counts(self) -> dict[str, int]:
        tables = (
            'kb_registry', 'kb_bundle_members',
            'b_kbs', 'b_rules', 'b_premises', 'b_conclusions',
            'h_kbs', 'h_findings', 'h_finding_relations', 'h_finding_implies_closure', 'h_hypotheses', 'h_profiles', 'h_links', 'h_rules',
            'r_kbs', 'r_rules', 'r_conditions', 'r_alpha_fact', 'r_alpha_meas', 'r_asserts', 'r_alerts', 'r_outputs', 'r_supersedes',
            'r_kb_facts', 'r_pattern_rules',
            'r_sessions', 'r_active_rules', 'r_justifications', 'r_tms_events', 'r_session_atoms', 'r_ground_active',
            'es_trace_runs', 'es_trace_steps', 'es_trace_edges',
        )
        return {t: int(self.adapter.fetchone(f'SELECT COUNT(*) FROM {t}')[0]) for t in tables}

# high-level reasoning trace builder & formatter

def _extract_rdbms_core(engine_or_session: Any) -> tuple[RDBMSCore | None, dict[str, int]]:
    if not exists(engine_or_session):
        return None, {}
    if isinstance(engine_or_session, RDBMSCore):
        return engine_or_session, {}
    core, handles, eng = None, {}, getattr(engine_or_session, 'engine', engine_or_session)
    for attr, kind in (('backward', 'backward'), ('hypotheses', 'hypothesis'), ('reactive', 'reactive')):
        sub = (getattr(engine_or_session, '_reactive', None) if attr == 'reactive' else None) or getattr(eng, attr, None)
        sub_core = getattr(sub, '_core', None) if exists(sub) else None
        if isinstance(sub_core, RDBMSCore):
            core = core or sub_core
            handles[kind] = int(getattr(sub, '_handle'))
    return core, handles

def build_reasoning_trace(
    result: dict[str, Any], *, engine: Any = None, title: str = '', max_alert_proofs: int | None = None,
) -> dict[str, Any]:
    """Construct a structured, auditable reasoning trace enriched with SQL recursive-CTE proof chains when backed by RDBMSCore."""
    core, handles = _extract_rdbms_core(engine)
    backend_name = core.dialect.name if exists(core) else getattr(engine, 'backend_name', 'nim')
    run_ids, rdbms_traces = {}, {}
    if exists(core):
        for kind, h in handles.items():
            rid = core.last_run_id(kind, h)
            if exists(rid):
                run_ids[kind] = rid
                rdbms_traces[kind] = core.get_trace(rid)

    trace: dict[str, Any] = dict(
        title = title or 'Expert System Reasoning Trace', backend = backend_name, rdbms_run_ids = run_ids,
        profile_derivations = dict(
            profile_metrics = dict(result.get('profile_metrics') or {}),
            unit_conversions = list(result.get('unit_conversions') or ()),
            temporal_features = dict((result.get('temporal') or {}).get('features') or {}),
            calculators = dict(result.get('calculators') or {}),
            invalid_measurements = list(result.get('invalid_measurements') or ()),
        ),
        backward_trace = None, hypothesis_trace = None, reactive_trace = None, safety_backtrack_trace = None,
    )

    if isinstance(b_out := result.get('backward'), dict):
        how_steps = sorted(b_out.get('how_trace') or (), key = lambda s: (int(s.get('hop', 1)), str(s.get('rule_id', ''))))
        trace['backward_trace'] = dict(
            status = b_out.get('status', ''), max_hop = int(b_out.get('max_hop', 0) or 0),
            rules_fired = int(b_out.get('rules_fired', len(how_steps)) or 0),
            goal_findings = dict(b_out.get('goal_findings') or {}), how_steps = how_steps,
            blocked_goals = dict(b_out.get('blocked_goals') or {}), next_question = b_out.get('next_question'),
        )

    if isinstance(h_out := result.get('hypotheses'), dict):
        trace['hypothesis_trace'] = dict(
            computed_metrics = dict(h_out.get('computed_metrics') or {}),
            derived_findings = list(h_out.get('derived_findings') or ()),
            fired_rules = sorted(h_out.get('fired_rules') or (), key = lambda r: (int(r.get('hop', 1)), str(r.get('rule_id', '')))),
            max_hop = int(h_out.get('max_hop', 0) or 0),
            concluded_hypotheses = list(h_out.get('concluded_hypotheses') or ()),
            active_differential = list(h_out.get('active_hypotheses') or ())[:5],
            conclusion_diagnostics = list(h_out.get('conclusion_diagnostics') or ())[:5],
            comorbidity_screening = list(h_out.get('comorbidity_screening') or ()),
            questioning_mode = h_out.get('questioning_mode', 'DONE'),
            next_questions = list(h_out.get('next_questions') or ()),
            recommended_measurements = list(h_out.get('recommended_measurements') or ()),
        )

    if isinstance(r_out := result.get('reactive'), dict):
        prov = r_out.get('active_rule_provenance') or {}
        rdbms_r = rdbms_traces.get('reactive')
        tms_steps = list(rdbms_r['steps']) if exists(rdbms_r) else [
            dict(
                step_seq = seq, phase = 'reactive_tms', hop = seq, rule_id = (rid := ev.get('rule_id', '')),
                rule_name = rid, action = ev.get('event', ''), target = (ev.get('facts') or [rid])[0],
                outcome = ev.get('event', ''), cf = 1.0 if ev.get('event') == 'activated' else 0.0, salience = 0,
                matched_evidence = [], produced = list(ev.get('facts') or ()),
                citation = prov.get(rid, {}).get('citation', ''), quote = prov.get(rid, {}).get('quote', ''),
            )
            for seq, ev in enumerate(r_out.get('tms_events') or (), start = 1)
        ]
        step_by_prod = {prod: st for st in tms_steps if st.get('action') == 'activated' for prod in (st.get('produced') or ())}
        r_handle = handles.get('reactive')
        alerts_list = list(r_out.get('alerts') or ())[:max_alert_proofs]

        alert_proofs = []
        for al in alerts_list:
            al_key = f'alert:{al}'
            st = step_by_prod.get(al_key)
            lineage = core.reactive_session_lineage(r_handle, al_key) if (exists(core) and exists(r_handle)) else []
            rid = st['rule_id'] if exists(st) else (lineage[-1]['rule_id'] if lineage else '')
            p = prov.get(rid, {})
            alert_proofs.append(dict(
                alert = al, rule_id = rid,
                hop = int(st['hop']) if exists(st) else max((e['hop'] for e in lineage), default = 0),
                salience = int(st['salience']) if exists(st) else 0,
                matched_evidence = list(st.get('matched_evidence') or ()) if exists(st) else [],
                lineage = lineage,
                citation = (st.get('citation') if exists(st) else '') or p.get('citation', ''),
                quote = (st.get('quote') if exists(st) else '') or p.get('quote', ''),
            ))

        output_proofs = [
            dict(
                output = oname, value = orec.get('value'), unit = orec.get('unit', ''),
                rule_id = (rid := orec.get('rule_id', '')), salience = orec.get('salience', 0),
                lineage = core.reactive_session_lineage(r_handle, f'output:{oname}') if (exists(core) and exists(r_handle)) else [],
                citation = prov.get(rid, {}).get('citation', ''), quote = prov.get(rid, {}).get('quote', ''),
            )
            for oname, orec in (r_out.get('outputs') or {}).items()
        ]
        trace['reactive_trace'] = dict(
            alpha_stats = dict(r_out.get('alpha_stats') or {}), active_rules_count = len(r_out.get('active_rules') or ()),
            active_rules = list(r_out.get('active_rules') or ()), suppressed_rules = list(r_out.get('suppressed_rules') or ()),
            alerts = list(r_out.get('alerts') or ()), tms_steps = tms_steps, alert_proofs = alert_proofs,
            output_proofs = output_proofs, output_conflicts = list(r_out.get('output_conflicts') or ()),
            fact_conflicts = list(r_out.get('fact_conflicts') or ()),
        )

    if isinstance(sb := result.get('safety_backtrack'), dict):
        trace['safety_backtrack_trace'] = dict(
            triggered = bool(sb.get('triggered')), status = sb.get('status', ''),
            initial_regimen = sb.get('initial_regimen'), selected_regimen = sb.get('selected_regimen'),
            selected_cf = sb.get('selected_cf'), vetoed_candidates = list(sb.get('vetoed_candidates') or ()),
            injected_constraints = dict(sb.get('injected_constraints') or {}), backtrack_steps = list(sb.get('backtrack_steps') or ()),
        )

    axes_spec = (
        ('contraindications', 'contraindications'), ('pharmacogenomics', 'recommendations'),
        ('drug_induced_ades', 'suspected_ades'), ('organ_dosing', 'recommendations'),
        ('pk_ddi', 'interactions'), ('antimicrobial_resistance', 'findings'),
    )
    if any(isinstance(result.get(sec), dict) for sec, _ in axes_spec):
        axes = {}
        for sec, rkey in axes_spec:
            if isinstance(sub := result.get(sec), dict):
                recs = list(sub.get(rkey) or ())
                if sec == 'pk_ddi':
                    recs.extend([*(sub.get('phenoconversions') or ()), *(sub.get('pd_burdens') or ())])
                axes[sec] = dict(alerts = list(sub.get('alerts') or ()), records = recs)
        trace['multi_kb_screening_trace'] = dict(
            queried_drugs = list(result.get('queried_drugs') or ()), home_medications = list(result.get('home_medications') or ()),
            contraindicated = bool(result.get('contraindicated')), total_alerts = len(result.get('alerts') or ()), axes = axes,
        )

    if 'top_diagnoses' in result and 'matched_findings' in result:
        trace['rare_dx_trace'] = dict(
            matched_findings = list(result.get('matched_findings') or ()),
            loinc_mapped_findings = list(result.get('loinc_mapped_findings') or ()),
            derived_findings = list(result.get('derived_findings') or ()),
            concluded_diagnoses = list(result.get('concluded_diagnoses') or ()),
            top_diagnoses = list(result.get('top_diagnoses') or ()),
            questioning_mode = result.get('questioning_mode', 'DONE'),
            next_questions = list(result.get('next_questions') or ()),
        )
    return trace

def _format_evidence(ev_list: Sequence[dict[str, Any]]) -> str:
    parts = []
    for e in ev_list:
        op = e.get('op', '')
        if op in _NUM_OPS:
            parts.append(f"{e['key']}={e['value']} ({op} {e['threshold']})")
        elif op == 'ncc':
            parts.append(f"missing({', '.join(e.get('missing_keys', ()))})")
        elif op == 'not_present':
            parts.append(f"absent({e.get('key', '')})")
        elif e.get('key'):
            parts.append(f"{e['key']}={e.get('value', 'true')}")
    return ', '.join(parts)

def _format_lineage_lines(lineage: Sequence[dict[str, Any]], *, indent: str = '        ') -> list[str]:
    grouped: dict[tuple[int, str, str], list[str]] = {}
    for e in lineage:
        srcs = grouped.setdefault((e['hop'], e['rule_id'], e['dst_fact']), [])
        if e['src_fact'] not in srcs:
            srcs.append(e['src_fact'])
    ordered = sorted(grouped.items(), key = lambda kv: (kv[0][0], kv[0][2].startswith('alert:'), kv[0][1], kv[0][2]))
    shown = [*ordered[:12], None, *ordered[-3:]] if len(ordered) > 16 else ordered
    out: list[str] = []
    for item in shown:
        if not exists(item):
            out.append(f'{indent}... (+{len(ordered) - 15} intermediate steps)')
        else:
            (hop, rid, dst), srcs = item
            out.append(f"{indent}[h{hop}] {' + '.join(srcs)} --({rid})--> {dst}")
    return out

def format_reasoning_trace(
    trace: dict[str, Any], *, max_alerts: int | None = None, max_tms_steps: int = 40, include_quotes: bool = True,
) -> str:
    """Format a structured reasoning trace into a human-readable clinical audit trace."""
    lines = [f"=== {trace.get('title', 'Expert System Reasoning Trace')} [backend={trace.get('backend', 'unknown')}] ==="]
    if trace.get('rdbms_run_ids'):
        lines.append(f"  RDBMS Trace Run IDs: {trace['rdbms_run_ids']}")

    pd = trace.get('profile_derivations') or {}
    if pd.get('profile_metrics'):
        lines.append(f"\n[Profile Derivations] {', '.join(f'{k}={v}' for k, v in sorted(pd['profile_metrics'].items()))}")
    if pd.get('calculators'):
        lines.append('\n[Clinical Calculators]')
        lines.extend(f'  - {k}: {v}' for k, v in sorted(pd['calculators'].items()))
    if pd.get('temporal_features'):
        lines.append(f"\n[Temporal Features] {', '.join(f'{k}={v}' for k, v in sorted(pd['temporal_features'].items()))}")

    if exists(bt := trace.get('backward_trace')):
        lines.append(f"\n[Backward Chaining (MYCIN)] status={bt['status']} | rules_fired={bt['rules_fired']} | max_hop={bt['max_hop']}")
        for st in bt.get('how_steps') or ():
            prems = ', '.join(f"{p['key']}({p['op']}, cf={p['cf']})" for p in st.get('premises') or ())
            lines.append(f"  [hop {st['hop']}] {st['rule_id']}: {st['target']}={st['value']} (prem_cf={st['premise_cf']} * rule_cf={st['rule_cf']} -> combined_cf={st['combined_cf']}) <- {prems}")
            if st.get('citation'):
                lines.append(f"    citation: {st['citation']}")
            if include_quotes and st.get('quote'):
                lines.append(f"    quote: {st['quote']}")
        for gk, vals in (bt.get('goal_findings') or {}).items():
            vals_s = ', '.join(f"{x['value']} (cf={x['cf']})" for x in vals) if vals else 'NONE'
            lines.append(f'  Goal {gk}: {vals_s}')
        for gk, blks in (bt.get('blocked_goals') or {}).items():
            lines.extend(f"  Blocked {gk} ({b['rule_id']} -> {b['candidate_value']}): waiting on {', '.join(b['missing_inputs'])}" for b in blks)

    if exists(ht := trace.get('hypothesis_trace')):
        lines.append(f"\n[Hypothesis Scoring (INTERNIST-1)] mode={ht['questioning_mode']} | concluded={len(ht['concluded_hypotheses'])} | rules_fired={len(ht['fired_rules'])} | max_hop={ht['max_hop']}")
        if ht.get('computed_metrics'):
            lines.append(f"  Computed metrics: {', '.join(f'{k}={v}' for k, v in sorted(ht['computed_metrics'].items()))}")
        if df := ht.get('derived_findings'):
            extra = f' (+{len(df) - 12} more)' if len(df) > 12 else ''
            df_s = ', '.join(f"{d['finding_id']} (cf={d['cf']})" for d in df[:12])
            lines.append(f'  Derived findings: {df_s}{extra}')
        for fr in ht.get('fired_rules') or ():
            sup = ' [SUPPRESSED]' if fr.get('suppressed') else ''
            lines.append(f"  [hop {fr['hop']}] {fr['rule_id']} (eff_cf={fr['effective_cf']}){sup} <- {', '.join(fr['matched_conditions'])}")
            if fr.get('citation'):
                lines.append(f"    citation: {fr['citation']}")
        for ch in ht.get('concluded_hypotheses') or ():
            lines.append(f"  Concluded [Round {ch['round']}]: {ch['hypothesis_id']} ({ch['name']}) by={ch['concluded_by']} score={ch['total_score']} pos={ch['positive_score']} rule_cf={ch['rule_cf']} causal_bonus={ch['causal_bonus']} margin={ch['margin_over_competitor']} explained={ch['explained_findings']}")
        if not ht.get('concluded_hypotheses') and ht.get('conclusion_diagnostics'):
            lines.append('  Unconcluded differential diagnostics:')
            lines.extend(f"    - {d['hypothesis_id']}: score={d['total_score']}, margin={d['margin']}/{d['needed_margin']}, reason={d['blocking_reason']} (vs {d['top_competitor_id'] or 'none'})" for d in ht['conclusion_diagnostics'][:3])
        if ht.get('next_questions'):
            nq_s = ', '.join(f"{q['finding_id']} (u={q['utility']})" for q in ht['next_questions'][:5])
            lines.append(f'  Next questions: {nq_s}')

    if exists(rt := trace.get('reactive_trace')):
        astats = rt.get('alpha_stats') or {}
        lines.append(f"\n[Reactive Rete/TMS] active_rules={rt['active_rules_count']}/{astats.get('num_rules', '?')} | alerts={len(rt['alerts'])} | propagation_steps={astats.get('last_propagation_steps', 0)} | evaluated_rules={astats.get('last_evaluated_rules', 0)}")
        if rt.get('suppressed_rules'):
            lines.append(f"  Suppressed rules: {', '.join(rt['suppressed_rules'])}")
        for kind, key_f in (('Output', 'output'), ('Fact', 'fact')):
            for cf in rt.get(f'{key_f}_conflicts') or ():
                lines.append(f"  {kind} conflict on {cf[key_f]}: {cf['winner_rule_id']}(sal={cf['winner_salience']})={cf['winner_value']} overrode {cf['overridden_rule_id']}(sal={cf['overridden_salience']})={cf['overridden_value']}")
        if rt.get('output_proofs'):
            lines.append('  Derived outputs:')
            lines.extend(f"    - {o['output']} = {o['value']}{(' ' + o['unit']) if o.get('unit') else ''} (via {o['rule_id']}, sal={o['salience']})" for o in rt['output_proofs'])

        proofs = list(rt.get('alert_proofs') or ())[:max_alerts]
        if proofs:
            lines.append(f"  Alert Causal Proof Chains ({len(proofs)}/{len(rt['alerts'])}):")
            for ap in proofs:
                lines.append(f"    * {ap['alert']}  [rule={ap['rule_id']}, hop={ap['hop']}, sal={ap['salience']}]")
                if ap.get('lineage'):
                    lines.extend(_format_lineage_lines(ap['lineage'], indent = '        '))
                if ev_s := _format_evidence(ap.get('matched_evidence') or ()):
                    lines.append(f'        matched: {ev_s}')
                if ap.get('citation'):
                    lines.append(f"        citation: {ap['citation']}")
                if include_quotes and ap.get('quote'):
                    lines.append(f"        quote: {ap['quote']}")

        retract_steps = [s for s in (rt.get('tms_steps') or ()) if s.get('action') == 'retracted']
        if retract_steps:
            retract_steps.sort(key = lambda s: (
                0 if any(str(p).startswith('alert:') for p in (s.get('produced') or ())) else (1 if any(str(p).startswith('output:') for p in (s.get('produced') or ())) else 2),
                -int(s.get('salience', 0) or 0), int(s.get('hop', 0) or 0), str(s.get('rule_id', '')),
            ))
            lines.append(f'  TMS Retractions ({len(retract_steps)} rules retracted):')
            lines.extend(f"    - [step {st['hop']}] RETRACT {st['rule_id']} -> {st['produced']}" for st in retract_steps[:max_tms_steps])
            if len(retract_steps) > max_tms_steps:
                lines.append(f'    ... (+{len(retract_steps) - max_tms_steps} more retractions)')

    if exists(sbt := trace.get('safety_backtrack_trace')):
        lines.append(f"\n[Safety Backtracking] status={sbt['status']} | initial={sbt['initial_regimen']} -> selected={sbt['selected_regimen']} (cf={sbt['selected_cf']})")
        for idx, vc in enumerate(sbt.get('vetoed_candidates') or (), start = 1):
            lines.append(f"  Veto #{idx}: {vc['regimen']} (cf={vc['cf']}) blocked by {vc['veto_alerts']}")
            seen_p = set()
            for vd in vc.get('veto_details') or ():
                al, rid, cite, qt = vd.get('alert', ''), vd.get('rule_id', ''), vd.get('citation', ''), vd.get('quote', '')
                hdr = f"    [{al}]" + (f" [rule={rid}]" if rid else '')
                if cite:
                    hdr += f' citation: {cite}'
                key = (al, rid, cite, qt)
                if key in seen_p:
                    continue
                seen_p.add(key)
                if rid or cite:
                    lines.append(hdr)
                if vd.get('lineage'):
                    lines.extend(_format_lineage_lines(vd['lineage'], indent = '      '))
                if include_quotes and qt:
                    lines.append(f'    quote: {qt}')
        if sbt.get('injected_constraints'):
            lines.append(f"  Injected constraints: {sbt['injected_constraints']}")

    if exists(mkb := trace.get('multi_kb_screening_trace')):
        lines.append(f"\n[Multi-KB Medication Screening] contraindicated={mkb['contraindicated']} | total_alerts={mkb['total_alerts']} | queried={mkb['queried_drugs']}")
        for sec, data in (mkb.get('axes') or {}).items():
            if not (alerts := data.get('alerts') or ()):
                continue
            lines.append(f'  [{sec}] ({len(alerts)} alerts)')
            if recs := data.get('records') or ():
                for rec in recs[:max_alerts]:
                    lines.append(f"    * {rec.get('alert') or rec.get('phenotype') or ''}  [rule={rec.get('rule_id') or ''}]")
                    if rec.get('citation'):
                        lines.append(f"        citation: {rec['citation']}")
                    if include_quotes and rec.get('quote'):
                        lines.append(f"        quote: {rec['quote']}")
            else:
                lines.extend(f'    * {al}' for al in alerts)

    if exists(rdx := trace.get('rare_dx_trace')):
        lines.append(f"\n[Rare Disease Consultation (Orphadata/HPO)] mode={rdx['questioning_mode']} | concluded={rdx['concluded_diagnoses']}")
        if rdx.get('derived_findings'):
            rdx_df = ', '.join(f"{d['name']} ({d['hpo_id']}, cf={d['cf']})" for d in rdx['derived_findings'])
            lines.append(f'  Lab->HPO derived findings: {rdx_df}')
        for i, d in enumerate(rdx.get('top_diagnoses') or (), start = 1):
            lines.append(f"  #{i} {d['name']} ({d['hypothesis_id']}) | concluded={d['concluded']} | score={d['total_score']} (pos={d['positive_score']}) | explained={d['explained_findings']}")
        if rdx.get('next_questions'):
            rdx_nq = ', '.join(f"{q['name']} ({q['hpo_id']}, u={q['utility']})" for q in rdx['next_questions'][:5])
            lines.append(f'  Next discriminating questions: {rdx_nq}')

    return '\n'.join(lines)
