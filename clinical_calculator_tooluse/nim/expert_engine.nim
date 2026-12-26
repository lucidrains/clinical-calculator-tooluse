# symbolic expert system core (backward chaining + bitset hypothesis scoring + reactive tms)

import std/[algorithm, bitops, json, math, options, sequtils, sets, strformat, strutils, tables]

when appType == "lib":
  import nimpy

# constants

const
  cf_cutoff* = 0.2
  cf_reject* = -0.2
  cf_min = -1.0
  cf_max = 1.0
  max_forward_passes = 128
  max_backward_depth = 64
  max_bind_passes = 64
  max_tms_steps = 256
  div_eps = 1e-12
  cf_eps = 1e-6

  word_bits = 64
  word_mask = 63
  word_shift = 6

  default_context = "root"
  cost_inf = 99
  min_cost_tier = 1
  max_cost_tier = 5
  min_weight_tier = 0
  max_weight_tier = 5
  default_param_cost = 1
  default_finding_import = 2
  default_finding_cost = 1
  default_profile_evoking = 1
  default_profile_freq = 1

  default_bonus_causes = 20.0
  default_bonus_predisposes = 10.0
  default_bonus_associated = 5.0
  default_reverse_causal_scale = 0.5

  default_conclude_margin = 45.0
  default_min_positive_score = 20.0
  default_rule_score_scale = 60.0
  default_max_conclusions = 6
  default_overlap_threshold = 0.6
  default_competitor_window = 45.0

  rule_out_min_competitors = 3
  max_question_targets = 4
  max_meas_targets = 5
  min_meas_profile_evoking = 3
  min_backward_evoking = 4
  discriminate_split_bonus = 1.5
  discriminate_shared_scale = 0.7
  cost_penalty_slope = 0.35
  meas_rule_weight = 30.0

  score_round_digits = 2
  output_round_digits = 3
  cf_round_digits = 4

  # nonlinear scoring tables (tiers 0..5)
  evoking_weights: array[6, float64] = [0.0, 1.0, 4.0, 10.0, 20.0, 40.0]
  freq_absent_penalties: array[6, float64] = [0.0, -1.0, -4.0, -7.0, -15.0, -30.0]
  import_unexplained_penalties: array[6, float64] = [0.0, -2.0, -6.0, -14.0, -28.0, -46.0]

# helpers

func is_finite(x: float64): bool {.inline.} =
  classify(x) notin {fcNan, fcInf, fcNegInf}

func finite_or_raise(x: float64, label: string): float64 {.inline.} =
  if not is_finite(x):
    raise newException(ValueError, "non-finite numeric value for " & label)
  x

func get_finite_float(node: JsonNode, label: string): float64 {.inline.} =
  if node.kind notin {JInt, JFloat}:
    raise newException(ValueError, "expected numeric value for " & label)
  finite_or_raise(node.getFloat(), label)

func opt_float(node: JsonNode, key: string, default_val: float64, label: string): float64 {.inline.} =
  if node.hasKey(key) and node[key].kind != JNull:
    get_finite_float(node[key], label)
  else:
    default_val

func opt_clamped_int(node: JsonNode, key: string, default_val, lo, hi: int): int {.inline.} =
  clamp(node.getOrDefault(key).getInt(default_val), lo, hi)

func combine_cf*(cf1, cf2: float64): float64 {.inline.} =
  if not is_finite(cf1) or not is_finite(cf2):
    raise newException(ValueError, "non-finite certainty factor")
  if cf1 == 0.0:
    return clamp(cf2, cf_min, cf_max)
  if cf2 == 0.0:
    return clamp(cf1, cf_min, cf_max)

  let combined =
    if cf1 > 0.0 and cf2 > 0.0:
      cf1 + cf2 * (1.0 - cf1)
    elif cf1 < 0.0 and cf2 < 0.0:
      cf1 + cf2 * (1.0 + cf1)
    else:
      let denom = 1.0 - min(abs(cf1), abs(cf2))
      if denom <= div_eps: 0.0 else: (cf1 + cf2) / denom

  clamp(combined, cf_min, cf_max)

func sorted_keys[V](tbl: Table[string, V]): seq[string] =
  result = newSeqOfCap[string](tbl.len)
  for k in tbl.keys:
    result.add(k)
  result.sort()

func append_unique[T](s: var seq[T], val: T) {.inline.} =
  if val notin s:
    s.add(val)

proc add_unique_key[V](tbl: var Table[string, seq[V]], key: string, val: V) {.inline.} =
  discard tbl.hasKeyOrPut(key, @[])
  tbl[key].append_unique(val)

proc incl_set(tbl: var Table[string, HashSet[string]], key, val: string) {.inline.} =
  discard tbl.hasKeyOrPut(key, initHashSet[string]())
  tbl[key].incl(val)

iterator keyed_items(node: JsonNode): tuple[id: string, val: JsonNode] =
  if node.kind == JObject:
    for k, v in node.pairs:
      yield (v.getOrDefault("id").getStr(k), v)
  elif node.kind == JArray:
    for v in node.items:
      yield (v["id"].getStr(), v)

# bitset

type
  BitMask = seq[uint64]

func new_bit_mask(num_words: int): BitMask {.inline.} =
  assert num_words >= 1
  newSeq[uint64](num_words)

func set_bit(m: var openArray[uint64], idx: int32) {.inline.} =
  assert idx >= 0 and (idx shr word_shift) < m.len
  m[idx shr word_shift] = m[idx shr word_shift] or (1'u64 shl (idx and word_mask))

func has_bit(m: openArray[uint64], idx: int32): bool {.inline.} =
  assert idx >= 0 and (idx shr word_shift) < m.len
  (m[idx shr word_shift] and (1'u64 shl (idx and word_mask))) != 0'u64

func subtract_in_place(a: var openArray[uint64], b: openArray[uint64]) {.inline.} =
  assert a.len == b.len
  for i in 0 ..< a.len:
    a[i] = a[i] and (not b[i])

func is_empty(m: openArray[uint64]): bool {.inline.} =
  for w in m:
    if w != 0'u64:
      return false
  true

func intersection_count(a, b: openArray[uint64]): int {.inline.} =
  assert a.len == b.len
  for i in 0 ..< a.len:
    result += countSetBits(a[i] and b[i])

# shared math expressions & provenance

type
  LinearTerm = object
    var_name: string
    coef: float64

  ExprOperand = object
    is_const: bool
    const_val: float64
    var_name: string

  PiecewiseCmp = enum
    pw_else, pw_lt, pw_lte, pw_gt, pw_gte, pw_eq

  PiecewiseCase = object
    cmp: PiecewiseCmp
    threshold: float64
    res_op: ExprOperand

  MathOp = enum
    mo_linear, mo_add, mo_sub, mo_mul, mo_div, mo_pow,
    mo_min, mo_max, mo_clamp,
    mo_ln, mo_log10, mo_exp, mo_sqrt, mo_abs, mo_floor, mo_ceil, mo_round,
    mo_piecewise

  MathExpr = object
    op: MathOp
    offset: float64
    scale: float64
    arg_offset: float64
    terms: seq[LinearTerm]
    operands: seq[ExprOperand]
    has_lo: bool
    lo: ExprOperand
    has_hi: bool
    hi: ExprOperand
    cases: seq[PiecewiseCase]

func parse_linear_terms(node: JsonNode, label: string): seq[LinearTerm] =
  if not node.hasKey("terms"):
    return @[]
  for t in node["terms"].items:
    let vn = t["var"].getStr()
    let cval =
      if t.hasKey("coef") and t["coef"].kind != JNull: get_finite_float(t["coef"], label & "." & vn)
      elif t.hasKey("weight") and t["weight"].kind != JNull: get_finite_float(t["weight"], label & "." & vn)
      elif t.hasKey("factor") and t["factor"].kind != JNull: get_finite_float(t["factor"], label & "." & vn)
      else: 1.0
    result.add(LinearTerm(var_name: vn, coef: cval))

func parse_operand(node: JsonNode, label: string): ExprOperand =
  case node.kind
  of JInt, JFloat:
    ExprOperand(is_const: true, const_val: finite_or_raise(node.getFloat(), label))
  of JString:
    ExprOperand(is_const: false, var_name: node.getStr())
  of JObject:
    if node.hasKey("const"):
      ExprOperand(is_const: true, const_val: get_finite_float(node["const"], label))
    elif node.hasKey("value"):
      ExprOperand(is_const: true, const_val: get_finite_float(node["value"], label))
    elif node.hasKey("var"):
      ExprOperand(is_const: false, var_name: node["var"].getStr())
    else:
      raise newException(ValueError, "invalid math operand for " & label)
  else:
    raise newException(ValueError, "invalid math operand for " & label)

func parse_math_op(op_str: string, label: string): MathOp =
  case op_str.toLowerAscii()
  of "linear": mo_linear
  of "add", "+": mo_add
  of "sub", "-": mo_sub
  of "mul", "*": mo_mul
  of "div", "/", "ratio": mo_div
  of "pow", "**", "^": mo_pow
  of "min": mo_min
  of "max": mo_max
  of "clamp": mo_clamp
  of "ln", "log": mo_ln
  of "log10": mo_log10
  of "exp": mo_exp
  of "sqrt": mo_sqrt
  of "abs": mo_abs
  of "floor": mo_floor
  of "ceil": mo_ceil
  of "round": mo_round
  of "piecewise", "step": mo_piecewise
  else: raise newException(ValueError, "unknown math op '" & op_str & "' in " & label)

func parse_piecewise_cmp(op_str: string, label: string): PiecewiseCmp =
  case op_str.toLowerAscii()
  of "lt", "<": pw_lt
  of "lte", "<=": pw_lte
  of "gt", ">": pw_gt
  of "gte", ">=": pw_gte
  of "eq", "==": pw_eq
  of "else", "default": pw_else
  else: raise newException(ValueError, "unknown piecewise op '" & op_str & "' in " & label)

func parse_single_arg(node: JsonNode, label: string): ExprOperand =
  for k in ["var", "arg", "input", "left"]:
    if node.hasKey(k) and node[k].kind != JNull:
      return parse_operand(node[k], label & "." & k)
  raise newException(ValueError, label & " missing argument ('var' / 'arg')")

func parse_math_expr(node: JsonNode, primary_key, fallback_key, default_op, label: string): MathExpr =
  let op_str =
    if node.hasKey(primary_key) and node[primary_key].kind == JString: node[primary_key].getStr()
    elif node.hasKey(fallback_key) and node[fallback_key].kind == JString: node[fallback_key].getStr()
    else: default_op
  let op = parse_math_op(op_str, label)
  let offset_val =
    if node.hasKey("offset") and node["offset"].kind != JNull: get_finite_float(node["offset"], label & ".offset")
    elif node.hasKey("intercept") and node["intercept"].kind != JNull: get_finite_float(node["intercept"], label & ".intercept")
    elif node.hasKey("bias") and node["bias"].kind != JNull: get_finite_float(node["bias"], label & ".bias")
    elif node.hasKey("const") and node["const"].kind != JNull: get_finite_float(node["const"], label & ".const")
    else: 0.0
  result = MathExpr(
    op: op,
    offset: offset_val,
    scale: opt_float(node, "scale", 1.0, label & ".scale"),
    arg_offset: opt_float(node, "arg_offset", 0.0, label & ".arg_offset"),
  )

  case op
  of mo_linear:
    result.terms = parse_linear_terms(node, label)
    if result.terms.len == 0:
      raise newException(ValueError, label & " linear expression missing 'terms'")
  of mo_div:
    let lnode =
      if node.hasKey("numerator"): node["numerator"]
      elif node.hasKey("left"): node["left"]
      else: raise newException(ValueError, label & " division/ratio missing 'numerator' or 'left'")
    let rnode =
      if node.hasKey("denominator"): node["denominator"]
      elif node.hasKey("right"): node["right"]
      else: raise newException(ValueError, label & " division/ratio missing 'denominator' or 'right'")
    result.operands = @[parse_operand(lnode, label & ".left"), parse_operand(rnode, label & ".right")]
  of mo_sub:
    if not (node.hasKey("left") and node.hasKey("right")):
      raise newException(ValueError, label & " sub missing 'left' or 'right'")
    result.operands = @[parse_operand(node["left"], label & ".left"), parse_operand(node["right"], label & ".right")]
  of mo_pow:
    let bnode =
      if node.hasKey("base"): node["base"]
      elif node.hasKey("left"): node["left"]
      else: raise newException(ValueError, label & " pow missing 'base' or 'left'")
    let enode =
      if node.hasKey("exponent"): node["exponent"]
      elif node.hasKey("right"): node["right"]
      else: raise newException(ValueError, label & " pow missing 'exponent' or 'right'")
    result.operands = @[parse_operand(bnode, label & ".base"), parse_operand(enode, label & ".exponent")]
  of mo_add, mo_mul, mo_min, mo_max:
    if node.hasKey("vars") and node["vars"].kind == JArray and node["vars"].len > 0:
      for i, item in toSeq(node["vars"].items):
        result.operands.add(parse_operand(item, label & ".vars[" & $i & "]"))
    elif node.hasKey("left") and node.hasKey("right"):
      result.operands = @[parse_operand(node["left"], label & ".left"), parse_operand(node["right"], label & ".right")]
    else:
      raise newException(ValueError, label & " " & op_str & " missing 'vars' or ('left', 'right')")
  of mo_clamp:
    result.operands = @[parse_single_arg(node, label)]
    if node.hasKey("lo") and node["lo"].kind != JNull:
      result.has_lo = true
      result.lo = parse_operand(node["lo"], label & ".lo")
    elif node.hasKey("min") and node["min"].kind != JNull:
      result.has_lo = true
      result.lo = parse_operand(node["min"], label & ".min")
    if node.hasKey("hi") and node["hi"].kind != JNull:
      result.has_hi = true
      result.hi = parse_operand(node["hi"], label & ".hi")
    elif node.hasKey("max") and node["max"].kind != JNull:
      result.has_hi = true
      result.hi = parse_operand(node["max"], label & ".max")
    if not result.has_lo and not result.has_hi:
      raise newException(ValueError, label & " clamp requires at least one of 'lo' / 'hi'")
  of mo_ln, mo_log10, mo_exp, mo_sqrt, mo_abs, mo_floor, mo_ceil, mo_round:
    result.operands = @[parse_single_arg(node, label)]
  of mo_piecewise:
    result.operands = @[parse_single_arg(node, label)]
    if not node.hasKey("cases") or node["cases"].kind != JArray or node["cases"].len == 0:
      raise newException(ValueError, label & " piecewise missing non-empty 'cases'")
    for i, c in toSeq(node["cases"].items):
      let clabel = label & ".cases[" & $i & "]"
      let cmp =
        if c.hasKey("op") and c["op"].kind == JString: parse_piecewise_cmp(c["op"].getStr(), clabel)
        else: pw_else
      let thresh =
        if cmp == pw_else: 0.0
        elif c.hasKey("threshold"): get_finite_float(c["threshold"], clabel & ".threshold")
        elif c.hasKey("value"): get_finite_float(c["value"], clabel & ".value")
        else: raise newException(ValueError, clabel & " missing 'value' or 'threshold'")
      let rnode =
        if c.hasKey("result"): c["result"]
        elif c.hasKey("then"): c["then"]
        elif c.hasKey("output"): c["output"]
        elif cmp == pw_else and c.hasKey("default"): c["default"]
        elif cmp == pw_else and c.hasKey("else"): c["else"]
        else: raise newException(ValueError, clabel & " missing 'result' / 'then' / 'output'")
      result.cases.add(PiecewiseCase(cmp: cmp, threshold: thresh, res_op: parse_operand(rnode, clabel & ".result")))
    if node.hasKey("default") and node["default"].kind != JNull:
      result.cases.add(PiecewiseCase(cmp: pw_else, threshold: 0.0, res_op: parse_operand(node["default"], label & ".default")))

func math_expr_deps(expr: MathExpr): seq[string] =
  for t in expr.terms:
    result.append_unique(t.var_name)
  for opd in expr.operands:
    if not opd.is_const:
      result.append_unique(opd.var_name)
  if expr.has_lo and not expr.lo.is_const:
    result.append_unique(expr.lo.var_name)
  if expr.has_hi and not expr.hi.is_const:
    result.append_unique(expr.hi.var_name)
  for c in expr.cases:
    if not c.res_op.is_const:
      result.append_unique(c.res_op.var_name)

proc eval_math_expr(
    expr: MathExpr,
    lookup: proc(name: string): tuple[ok: bool, val: float64, hop: int] {.closure.},
): tuple[ok: bool, val: float64, dep_hop: int] =
  var dep_hop = 0

  proc resolve(opd: ExprOperand): tuple[ok: bool, val: float64] =
    if opd.is_const:
      return (true, opd.const_val)
    let r = lookup(opd.var_name)
    if r.ok:
      dep_hop = max(dep_hop, r.hop)
    (r.ok, r.val)

  var val = 0.0
  case expr.op
  of mo_linear:
    if expr.terms.len == 0:
      return (false, 0.0, 0)
    var s_lin = 0.0
    for t in expr.terms:
      let r = lookup(t.var_name)
      if not r.ok:
        return (false, 0.0, 0)
      s_lin += t.coef * r.val
      dep_hop = max(dep_hop, r.hop)
    val = expr.scale * s_lin + expr.offset
  of mo_add:
    val = expr.offset
    for opd in expr.operands:
      let r = resolve(opd)
      if not r.ok: return (false, 0.0, 0)
      val += r.val
  of mo_sub:
    let a = resolve(expr.operands[0])
    let b = resolve(expr.operands[1])
    if not (a.ok and b.ok): return (false, 0.0, 0)
    val = expr.scale * (a.val - b.val) + expr.offset
  of mo_mul:
    val = expr.scale
    for opd in expr.operands:
      let r = resolve(opd)
      if not r.ok: return (false, 0.0, 0)
      val *= r.val
    val += expr.offset
  of mo_div:
    let a = resolve(expr.operands[0])
    let b = resolve(expr.operands[1])
    if not (a.ok and b.ok) or abs(b.val) <= div_eps:
      return (false, 0.0, 0)
    val = expr.scale * (a.val / b.val) + expr.offset
  of mo_pow:
    let a = resolve(expr.operands[0])
    let b = resolve(expr.operands[1])
    if not (a.ok and b.ok): return (false, 0.0, 0)
    if a.val < 0.0 and abs(b.val - round(b.val)) > div_eps:
      return (false, 0.0, 0)
    if a.val == 0.0 and b.val <= 0.0:
      return (false, 0.0, 0)
    val = expr.scale * pow(a.val, b.val) + expr.offset
  of mo_min:
    var first = true
    for opd in expr.operands:
      let r = resolve(opd)
      if not r.ok: return (false, 0.0, 0)
      if first or r.val < val:
        val = r.val
        first = false
  of mo_max:
    var first = true
    for opd in expr.operands:
      let r = resolve(opd)
      if not r.ok: return (false, 0.0, 0)
      if first or r.val > val:
        val = r.val
        first = false
  of mo_clamp:
    let a = resolve(expr.operands[0])
    if not a.ok: return (false, 0.0, 0)
    val = a.val
    if expr.has_lo:
      let lo = resolve(expr.lo)
      if not lo.ok: return (false, 0.0, 0)
      val = max(val, lo.val)
    if expr.has_hi:
      let hi = resolve(expr.hi)
      if not hi.ok: return (false, 0.0, 0)
      val = min(val, hi.val)
  of mo_ln:
    let a = resolve(expr.operands[0])
    if not a.ok or (a.val + expr.arg_offset) <= 0.0: return (false, 0.0, 0)
    val = expr.scale * ln(a.val + expr.arg_offset) + expr.offset
  of mo_log10:
    let a = resolve(expr.operands[0])
    if not a.ok or (a.val + expr.arg_offset) <= 0.0: return (false, 0.0, 0)
    val = expr.scale * log10(a.val + expr.arg_offset) + expr.offset
  of mo_exp:
    let a = resolve(expr.operands[0])
    if not a.ok: return (false, 0.0, 0)
    val = expr.scale * exp(a.val + expr.arg_offset) + expr.offset
  of mo_sqrt:
    let a = resolve(expr.operands[0])
    if not a.ok or (a.val + expr.arg_offset) < 0.0: return (false, 0.0, 0)
    val = expr.scale * sqrt(a.val + expr.arg_offset) + expr.offset
  of mo_abs:
    let a = resolve(expr.operands[0])
    if not a.ok: return (false, 0.0, 0)
    val = expr.scale * abs(a.val + expr.arg_offset) + expr.offset
  of mo_floor:
    let a = resolve(expr.operands[0])
    if not a.ok: return (false, 0.0, 0)
    val = expr.scale * floor(a.val + expr.arg_offset) + expr.offset
  of mo_ceil:
    let a = resolve(expr.operands[0])
    if not a.ok: return (false, 0.0, 0)
    val = expr.scale * ceil(a.val + expr.arg_offset) + expr.offset
  of mo_round:
    let a = resolve(expr.operands[0])
    if not a.ok: return (false, 0.0, 0)
    val = expr.scale * round(a.val + expr.arg_offset) + expr.offset
  of mo_piecewise:
    let a = resolve(expr.operands[0])
    if not a.ok: return (false, 0.0, 0)
    var matched = false
    for c in expr.cases:
      let hit =
        case c.cmp
        of pw_else: true
        of pw_lt: a.val < c.threshold
        of pw_lte: a.val <= c.threshold
        of pw_gt: a.val > c.threshold
        of pw_gte: a.val >= c.threshold
        of pw_eq: abs(a.val - c.threshold) <= div_eps
      if hit:
        let rv = resolve(c.res_op)
        if not rv.ok: return (false, 0.0, 0)
        val = rv.val
        matched = true
        break
    if not matched:
      return (false, 0.0, 0)

  if not is_finite(val):
    return (false, 0.0, 0)
  (true, val, dep_hop)

func parse_provenance(node: JsonNode): tuple[citation, quote: string] =
  result.citation = node.getOrDefault("citation").getStr("")
  result.quote = node.getOrDefault("quote").getStr("")
  if node.hasKey("source") and node["source"].kind == JObject:
    let src = node["source"]
    if result.quote.len == 0:
      result.quote = src.getOrDefault("quote").getStr("")
    if result.citation.len == 0:
      if src.hasKey("citation") and src["citation"].kind == JString:
        result.citation = src["citation"].getStr()
      else:
        let g = src.getOrDefault("guideline").getStr("")
        let sec = src.getOrDefault("section").getStr("")
        if g.len > 0 and sec.len > 0: result.citation = g & " " & sec
        elif g.len > 0: result.citation = g
        elif sec.len > 0: result.citation = sec

# backward chaining engine

type
  ValKind = enum
    vk_string, vk_int, vk_float, vk_bool

  FactVal = object
    case kind: ValKind
    of vk_string: str_val: string
    of vk_int: int_val: int
    of vk_float: float_val: float64
    of vk_bool: bool_val: bool

  ParamDef = object
    name: string
    context_name: string
    kind: ValKind
    ask_first: bool
    askable: bool
    cost: int
    question: string
    valid_values: seq[string]

  ContextDef = object
    name: string
    initial_data: seq[string]
    goals: seq[string]

  Premise = object
    context_name: string
    param_name: string
    op: string
    value: FactVal
    in_values: seq[FactVal]

  Conclusion = object
    context_name: string
    param_name: string
    value: FactVal

  BackwardRule = object
    id: string
    name: string
    premises: seq[Premise]
    conclusions: seq[Conclusion]
    cf: float64
    rationale: string
    citation: string
    quote: string

  BackwardKB = object
    name: string
    version: string
    optimize_premise_order: bool
    stop_on_concluded_goal: bool
    contexts: seq[ContextDef]
    params: Table[string, ParamDef]
    rules: seq[BackwardRule]
    concluding_rules: Table[string, seq[int]]

  ValCF = object
    value: FactVal
    cf: float64

  PremiseTrace = object
    key: string
    op: string
    cf: float64

  HowStep = object
    rule_id: string
    rule_name: string
    target_key: string
    target_value: string
    premise_cf: float64
    rule_cf: float64
    effective_cf: float64
    combined_cf: float64
    hop: int
    premises: seq[PremiseTrace]
    rationale: string
    citation: string
    quote: string

  WhyFrame = object
    goal_key: string
    rule_id: string
    rule_name: string

  PendingQuestion = object
    has_question: bool
    key: string
    context_name: string
    param_name: string
    question: string
    kind: string
    valid_values: seq[string]
    why_chain: seq[WhyFrame]

  BackwardSession = ref object
    kb: BackwardKB
    known_values: Table[string, seq[ValCF]]
    param_hops: Table[string, int]
    known_done: HashSet[string]
    asked_unknown: HashSet[string]
    how_trace: seq[HowStep]
    applied_rules: HashSet[string]
    tried_rules: HashSet[int]

func `==`(a, b: FactVal): bool =
  if a.kind == b.kind:
    case a.kind
    of vk_string: return a.str_val == b.str_val
    of vk_int: return a.int_val == b.int_val
    of vk_float: return a.float_val == b.float_val
    of vk_bool: return a.bool_val == b.bool_val
  if a.kind == vk_int and b.kind == vk_float:
    return float64(a.int_val) == b.float_val
  if a.kind == vk_float and b.kind == vk_int:
    return a.float_val == float64(b.int_val)
  false

func `$`(v: FactVal): string =
  case v.kind
  of vk_string: v.str_val
  of vk_int: $v.int_val
  of vk_float: $v.float_val
  of vk_bool: $v.bool_val

func as_float(v: FactVal): float64 {.inline.} =
  case v.kind
  of vk_int: float64(v.int_val)
  of vk_float: v.float_val
  of vk_bool: (if v.bool_val: 1.0 else: 0.0)
  of vk_string: finite_or_raise(parseFloat(v.str_val), "fact_val")

func is_numeric(v: FactVal): bool {.inline.} =
  v.kind in {vk_int, vk_float}

func to_json_node(v: FactVal): JsonNode =
  case v.kind
  of vk_string: %v.str_val
  of vk_int: %v.int_val
  of vk_float: %v.float_val
  of vk_bool: %v.bool_val

func parse_val_kind(s: string): ValKind =
  case s.toLowerAscii()
  of "int", "integer": vk_int
  of "float", "number": vk_float
  of "bool", "boolean": vk_bool
  else: vk_string

func val_kind_str(k: ValKind): string =
  case k
  of vk_string: "string"
  of vk_int: "int"
  of vk_float: "float"
  of vk_bool: "bool"

func param_key(ctx, param: string): string {.inline.} =
  ctx & "." & param

func val_cf_array(vals: seq[ValCF], cutoff = -1.0): JsonNode =
  var ordered = vals
  ordered.sort(proc(a, b: ValCF): int = cmp(b.cf, a.cf))
  result = newJArray()
  for item in ordered:
    if cutoff < 0.0 or abs(item.cf) > cutoff:
      result.add(%*{"value": to_json_node(item.value), "cf": round(item.cf, cf_round_digits)})

func parse_fact_val(node: JsonNode, hint_kind: Option[ValKind] = none(ValKind)): FactVal =
  case node.kind
  of JBool:
    FactVal(kind: vk_bool, bool_val: node.getBool())
  of JInt:
    if hint_kind.isSome and hint_kind.get == vk_float:
      FactVal(kind: vk_float, float_val: float64(node.getBiggestInt()))
    else:
      FactVal(kind: vk_int, int_val: int(node.getBiggestInt()))
  of JFloat:
    let f = finite_or_raise(node.getFloat(), "fact_float")
    if hint_kind.isSome and hint_kind.get == vk_int:
      FactVal(kind: vk_int, int_val: int(round(f)))
    else:
      FactVal(kind: vk_float, float_val: f)
  of JString:
    let s = node.getStr()
    if hint_kind.isSome:
      case hint_kind.get
      of vk_bool:
        let low = s.strip().toLowerAscii()
        if low in ["true", "1", "yes"]: return FactVal(kind: vk_bool, bool_val: true)
        if low in ["false", "0", "no"]: return FactVal(kind: vk_bool, bool_val: false)
        raise newException(ValueError, "invalid boolean string: " & s)
      of vk_int:
        return FactVal(kind: vk_int, int_val: parseInt(s.strip()))
      of vk_float:
        return FactVal(kind: vk_float, float_val: finite_or_raise(parseFloat(s.strip()), "fact_float"))
      of vk_string:
        return FactVal(kind: vk_string, str_val: s)
    FactVal(kind: vk_string, str_val: s)
  else:
    FactVal(kind: vk_string, str_val: $node)

proc compile_backward_kb(kb_json: string): BackwardKB =
  let root = parseJson(kb_json)
  if root.kind != JObject:
    raise newException(ValueError, "backward kb must be a json object")

  result.name = root.getOrDefault("name").getStr("unnamed_backward_kb")
  result.version = root.getOrDefault("version").getStr("0.1.0")
  result.optimize_premise_order = root.getOrDefault("optimize_premise_order").getBool(false)
  result.stop_on_concluded_goal = root.getOrDefault("stop_on_concluded_goal").getBool(false)
  result.params = initTable[string, ParamDef]()
  result.concluding_rules = initTable[string, seq[int]]()

  if root.hasKey("contexts"):
    for c in root["contexts"].items:
      var cdef = ContextDef(name: c["name"].getStr())
      if c.hasKey("initial_data"):
        for x in c["initial_data"].items: cdef.initial_data.add(x.getStr())
      if c.hasKey("goals"):
        for x in c["goals"].items: cdef.goals.add(x.getStr())
      result.contexts.add(cdef)

  var explicit_askable, explicit_ask_first, explicit_question = initHashSet[string]()
  if root.hasKey("parameters"):
    for p in root["parameters"].items:
      let ctx = p.getOrDefault("context").getStr(p.getOrDefault("context_name").getStr(default_context))
      let pname = p["name"].getStr()
      let key = param_key(ctx, pname)
      var valids: seq[string] = @[]
      if p.hasKey("valid"):
        for v in p["valid"].items:
          valids.add(if v.kind == JString: v.getStr() else: $v)

      if p.hasKey("ask_first"): explicit_ask_first.incl(key)
      if p.hasKey("askable"): explicit_askable.incl(key)
      if p.hasKey("question"): explicit_question.incl(key)

      let ask_first = p.getOrDefault("ask_first").getBool(false)
      let askable = if p.hasKey("askable"): p["askable"].getBool() else: (ask_first or p.hasKey("question"))

      result.params[key] = ParamDef(
        name: pname,
        context_name: ctx,
        kind: parse_val_kind(p.getOrDefault("kind").getStr("string")),
        ask_first: ask_first,
        askable: askable,
        cost: opt_clamped_int(p, "cost", default_param_cost, min_cost_tier, max_cost_tier),
        question: p.getOrDefault("question").getStr(fmt"What is {pname} for {ctx}?"),
        valid_values: valids,
      )

  let has_declared_params = result.params.len > 0
  if has_declared_params:
    for cdef in result.contexts:
      for pname in cdef.initial_data:
        let key = param_key(cdef.name, pname)
        if key notin result.params:
          raise newException(ValueError, "context '" & cdef.name & "' initial_data references undeclared parameter '" & key & "'")
      for pname in cdef.goals:
        let key = param_key(cdef.name, pname)
        if key notin result.params:
          raise newException(ValueError, "context '" & cdef.name & "' goal references undeclared parameter '" & key & "'")

  var seen_rule_ids = initHashSet[string]()
  if root.hasKey("rules"):
    for idx, r in toSeq(root["rules"].items):
      let rid = if r.hasKey("id"): r["id"].getStr() else: "R-" & $r.getOrDefault("num").getInt(idx)
      if rid in seen_rule_ids:
        raise newException(ValueError, "duplicate backward rule id: " & rid)
      seen_rule_ids.incl(rid)

      let cf_val = opt_float(r, "cf", 1.0, rid & ".cf")
      if cf_val < cf_min or cf_val > cf_max:
        raise newException(ValueError, rid & ".cf must be in [-1.0, 1.0], got " & $cf_val)
      let prov = parse_provenance(r)

      var rdef = BackwardRule(
        id: rid,
        name: r.getOrDefault("name").getStr(rid),
        cf: cf_val,
        rationale: r.getOrDefault("rationale").getStr(""),
        citation: prov.citation,
        quote: prov.quote,
      )

      for pr in r["premises"].items:
        let ctx = pr.getOrDefault("context").getStr(default_context)
        let pname = pr["param"].getStr()
        let key = param_key(ctx, pname)
        if has_declared_params and key notin result.params:
          raise newException(ValueError, "backward rule " & rid & " premise references undeclared parameter '" & key & "'")
        let hint = if key in result.params: some(result.params[key].kind) else: none(ValKind)
        let op = pr.getOrDefault("op").getStr("==")
        if op notin ["==", "eq", "!=", "ne", ">", "gt", ">=", "gte", "<", "lt", "<=", "lte", "in", "not_in"]:
          raise newException(ValueError, "unknown backward premise op: " & op)

        var in_vals: seq[FactVal] = @[]
        var val = FactVal(kind: vk_string, str_val: "")
        if op in ["in", "not_in"] and pr.hasKey("values"):
          for item in pr["values"].items: in_vals.add(parse_fact_val(item, hint))
        elif pr.hasKey("value"):
          if pr["value"].kind == JArray:
            for item in pr["value"].items: in_vals.add(parse_fact_val(item, hint))
          else:
            val = parse_fact_val(pr["value"], hint)
        if op in ["in", "not_in"] and in_vals.len == 0:
          raise newException(ValueError, "backward rule " & rid & " premise '" & key & "' with op '" & op & "' requires non-empty values")

        if key in result.params and result.params[key].valid_values.len > 0:
          let valids = result.params[key].valid_values
          if op in ["==", "eq", "!=", "ne"] and ($val notin valids):
            raise newException(ValueError, "backward rule " & rid & " premise '" & key & "' value '" & $val & "' not in valid values " & $valids)
          if op in ["in", "not_in"]:
            for iv in in_vals:
              if $iv notin valids:
                raise newException(ValueError, "backward rule " & rid & " premise '" & key & "' value '" & $iv & "' not in valid values " & $valids)

        rdef.premises.add(Premise(context_name: ctx, param_name: pname, op: op, value: val, in_values: in_vals))

      let rule_idx = result.rules.len
      for co in r["conclusions"].items:
        let ctx = co.getOrDefault("context").getStr(default_context)
        let pname = co["param"].getStr()
        let key = param_key(ctx, pname)
        if has_declared_params and key notin result.params:
          raise newException(ValueError, "backward rule " & rid & " conclusion references undeclared parameter '" & key & "'")
        let hint = if key in result.params: some(result.params[key].kind) else: none(ValKind)
        let cval = parse_fact_val(co["value"], hint)
        if key in result.params and result.params[key].valid_values.len > 0 and ($cval notin result.params[key].valid_values):
          raise newException(ValueError, "backward rule " & rid & " conclusion '" & key & "' value '" & $cval & "' not in valid values " & $result.params[key].valid_values)
        rdef.conclusions.add(Conclusion(context_name: ctx, param_name: pname, value: cval))
        result.concluding_rules.add_unique_key(key, rule_idx)

      result.rules.add(rdef)

  # infer ask_first / askable from rule topology
  for key, pdef in result.params.mpairs:
    let is_derived = key in result.concluding_rules
    if key notin explicit_ask_first:
      pdef.ask_first = not is_derived
    if key notin explicit_askable:
      pdef.askable = (not is_derived) or pdef.ask_first or (key in explicit_question)

func eval_premise_op(lhs: FactVal, prem: Premise): bool =
  case prem.op
  of "==", "eq": lhs == prem.value
  of "!=", "ne": lhs != prem.value
  of ">", "gt": lhs.is_numeric and prem.value.is_numeric and lhs.as_float > prem.value.as_float
  of ">=", "gte": lhs.is_numeric and prem.value.is_numeric and lhs.as_float >= prem.value.as_float
  of "<", "lt": lhs.is_numeric and prem.value.is_numeric and lhs.as_float < prem.value.as_float
  of "<=", "lte": lhs.is_numeric and prem.value.is_numeric and lhs.as_float <= prem.value.as_float
  of "in": prem.in_values.anyIt(lhs == it)
  of "not_in": not prem.in_values.anyIt(lhs == it)
  else: false

func eval_premise_cf(sess: BackwardSession, prem: Premise): tuple[known: bool, cf: float64] =
  let key = param_key(prem.context_name, prem.param_name)
  if key notin sess.known_values or sess.known_values[key].len == 0:
    return (false, 0.0)

  var matched = false
  var best_cf = cf_min
  var any_opposite = false
  var max_opposite = 0.0

  for item in sess.known_values[key]:
    if eval_premise_op(item.value, prem):
      matched = true
      best_cf = max(best_cf, item.cf)
    elif item.cf > cf_cutoff:
      any_opposite = true
      max_opposite = max(max_opposite, item.cf)

  if matched: return (true, best_cf)
  if any_opposite: return (true, -max_opposite)
  (true, 0.0)

proc add_known_value(sess: BackwardSession, key: string, val: FactVal, cf: float64): float64 =
  discard sess.known_values.hasKeyOrPut(key, @[])
  for i in 0 ..< sess.known_values[key].len:
    if sess.known_values[key][i].value == val:
      let combined = combine_cf(sess.known_values[key][i].cf, cf)
      sess.known_values[key][i].cf = combined
      return combined
  let clamped = clamp(finite_or_raise(cf, key & ".cf"), cf_min, cf_max)
  sess.known_values[key].add(ValCF(value: val, cf: clamped))
  clamped

proc new_backward_session(kb: BackwardKB): BackwardSession =
  BackwardSession(
    kb: kb,
    known_values: initTable[string, seq[ValCF]](),
    param_hops: initTable[string, int](),
    known_done: initHashSet[string](),
    asked_unknown: initHashSet[string](),
    applied_rules: initHashSet[string](),
    tried_rules: initHashSet[int](),
  )

proc apply_facts_json(sess: BackwardSession, facts_node: JsonNode) =
  if facts_node.kind != JObject:
    return
  for k, v in facts_node.pairs:
    let is_unk = v.kind == JNull or (v.kind == JString and v.getStr().strip().toLowerAscii() == "unknown")
    if is_unk:
      sess.asked_unknown.incl(k)
      sess.known_done.incl(k)
      continue
    let hint = if k in sess.kb.params: some(sess.kb.params[k].kind) else: none(ValKind)
    let (fv, cf) =
      if v.kind == JObject and v.hasKey("value"):
        (parse_fact_val(v["value"], hint), opt_float(v, "cf", 1.0, k & ".cf"))
      else:
        (parse_fact_val(v, hint), 1.0)
    discard sess.add_known_value(k, fv, cf)
    sess.known_done.incl(k)

func rule_matches_filter(rule: BackwardRule, key: string, fp: Option[Premise]): bool =
  if fp.isNone:
    return true
  let prem = fp.get()
  if prem.op in ["==", "eq"]:
    for co in rule.conclusions:
      if param_key(co.context_name, co.param_name) == key and co.value == prem.value:
        return true
    return false
  if prem.op == "in":
    for co in rule.conclusions:
      if param_key(co.context_name, co.param_name) == key:
        for v in prem.in_values:
          if co.value == v: return true
    return false
  true

func is_prem_exhausted(sess: BackwardSession, prem: Premise): bool =
  let pk = param_key(prem.context_name, prem.param_name)
  if pk in sess.known_done: return true
  if pk in sess.kb.params and sess.kb.params[pk].askable: return false
  let r_idxs = sess.kb.concluding_rules.getOrDefault(pk, @[])
  if r_idxs.len == 0: return true
  let fp = some(prem)
  for r_idx in r_idxs:
    if r_idx notin sess.tried_rules and rule_matches_filter(sess.kb.rules[r_idx], pk, fp):
      return false
  true

func is_rule_rejected(sess: BackwardSession, rule: BackwardRule): bool =
  for prem in rule.premises:
    if sess.is_prem_exhausted(prem):
      let ev = sess.eval_premise_cf(prem)
      if (not ev.known) or ev.cf <= cf_cutoff:
        return true
  false

proc subtree_min_cost(
    sess: BackwardSession,
    key: string,
    fp: Option[Premise],
    seen: var HashSet[string],
): tuple[cost: int, is_derived: int] =
  if key in sess.known_done or (fp.isSome and sess.is_prem_exhausted(fp.get())):
    return (0, 0)
  if key in seen:
    return (cost_inf, 1)
  if key in sess.kb.params and sess.kb.params[key].ask_first:
    return (sess.kb.params[key].cost, 0)

  let r_idxs = sess.kb.concluding_rules.getOrDefault(key, @[])
  if r_idxs.len == 0:
    return if key in sess.kb.params and sess.kb.params[key].askable: (sess.kb.params[key].cost, 0) else: (0, 1)

  seen.incl(key)
  var best = cost_inf
  var any_live = false
  for r_idx in r_idxs:
    if r_idx in sess.tried_rules:
      continue
    let rule = sess.kb.rules[r_idx]
    if (not rule_matches_filter(rule, key, fp)) or sess.is_rule_rejected(rule):
      continue
    any_live = true
    var rule_min = cost_inf
    var any_unknown = false
    for pr in rule.premises:
      let pk = param_key(pr.context_name, pr.param_name)
      if pk in sess.known_done or sess.is_prem_exhausted(pr):
        continue
      any_unknown = true
      rule_min = min(rule_min, sess.subtree_min_cost(pk, some(pr), seen).cost)
    best = min(best, if any_unknown: rule_min else: 0)
  seen.excl(key)
  if any_live: (best, 1)
  elif key in sess.kb.params and sess.kb.params[key].askable: (sess.kb.params[key].cost, 0)
  else: (0, 1)

proc find_out(
    sess: BackwardSession,
    key: string,
    interactive: bool,
    why_stack: var seq[WhyFrame],
    pending: var PendingQuestion,
    visiting: var HashSet[string],
    filter_prem: Option[Premise] = none(Premise),
)

proc try_ask_param(
    sess: BackwardSession,
    key: string,
    interactive: bool,
    why_stack: seq[WhyFrame],
    pending: var PendingQuestion,
): bool =
  if key in sess.known_values and sess.known_values[key].len > 0:
    return true
  if key in sess.asked_unknown or not interactive or key notin sess.kb.params:
    return false
  let p = sess.kb.params[key]
  if not p.askable:
    return false
  pending = PendingQuestion(
    has_question: true,
    key: key,
    context_name: p.context_name,
    param_name: p.name,
    question: p.question,
    kind: val_kind_str(p.kind),
    valid_values: p.valid_values,
    why_chain: why_stack,
  )
  true

proc apply_concluding_rules(
    sess: BackwardSession,
    key: string,
    interactive: bool,
    why_stack: var seq[WhyFrame],
    pending: var PendingQuestion,
    visiting: var HashSet[string],
    filter_prem: Option[Premise] = none(Premise),
): bool =
  var rule_idxs = sess.kb.concluding_rules.getOrDefault(key, @[])
  if rule_idxs.len == 0:
    return false

  # when optimize_premise_order is enabled, order candidate rules by ascending subtree cost
  if sess.kb.optimize_premise_order and rule_idxs.len > 1:
    var r_costs = newSeq[tuple[cost, orig: int]](rule_idxs.len)
    for idx, r_idx in rule_idxs:
      let r = sess.kb.rules[r_idx]
      var rmin = cost_inf
      var any_unk = false
      for pr in r.premises:
        let pk = param_key(pr.context_name, pr.param_name)
        if pk in sess.known_done or sess.is_prem_exhausted(pr):
          continue
        any_unk = true
        var seen_c = initHashSet[string]()
        rmin = min(rmin, sess.subtree_min_cost(pk, some(pr), seen_c).cost)
      r_costs[idx] = ((if any_unk: rmin else: 0), idx)
    var order = toSeq(0 ..< rule_idxs.len)
    order.sort(proc(a, b: int): int = cmp(r_costs[a], r_costs[b]))
    var sorted_idxs = newSeqOfCap[int](rule_idxs.len)
    for o in order: sorted_idxs.add(rule_idxs[o])
    rule_idxs = sorted_idxs

  var derived_any = false
  for pos, r_idx in rule_idxs:
    if r_idx in sess.tried_rules:
      continue
    let rule = sess.kb.rules[r_idx]
    if rule.id in sess.applied_rules or rule.premises.len == 0:
      sess.tried_rules.incl(r_idx)
      continue
    if not rule_matches_filter(rule, key, filter_prem):
      continue
    if sess.is_rule_rejected(rule):
      sess.tried_rules.incl(r_idx)
      continue

    # optional short-circuit once a positive conclusion is established and no alternative value can beat top_cf
    if sess.kb.stop_on_concluded_goal and key in sess.known_values:
      var has_pos = false
      var top_val: FactVal
      var top_cf = -1.0
      for kv in sess.known_values[key]:
        if kv.cf > cf_cutoff and ((not has_pos) or kv.cf > top_cf):
          has_pos = true
          top_val = kv.value
          top_cf = kv.cf
      if has_pos:
        var alt_max_cf = initTable[string, float64]()
        for kv in sess.known_values[key]:
          if kv.value != top_val and kv.cf > 0.0:
            alt_max_cf[$kv.value] = kv.cf
        for j in pos ..< rule_idxs.len:
          let cand_idx = rule_idxs[j]
          if cand_idx in sess.tried_rules: continue
          let cand = sess.kb.rules[cand_idx]
          if cand.cf <= cf_cutoff or sess.is_rule_rejected(cand): continue
          for co in cand.conclusions:
            if param_key(co.context_name, co.param_name) == key and co.value != top_val:
              let vs = $co.value
              alt_max_cf[vs] = combine_cf(alt_max_cf.getOrDefault(vs, 0.0), cand.cf)
        var any_alt_can_beat = false
        for _, mcf in alt_max_cf.pairs:
          if mcf > top_cf + cf_eps:
            any_alt_can_beat = true
            break
        if not any_alt_can_beat:
          derived_any = true
          break

    var prem_cf = 1.0
    var max_prem_hop = 0
    var prem_traces: seq[PremiseTrace] = @[]
    var failed = false
    why_stack.add(WhyFrame(goal_key: key, rule_id: rule.id, rule_name: rule.name))

    var prem_order = toSeq(0 ..< rule.premises.len)
    if sess.kb.optimize_premise_order and prem_order.len > 1:
      var costs = newSeq[tuple[cost, is_derived, orig: int]](rule.premises.len)
      for idx, pr in rule.premises:
        var seen_cost = initHashSet[string]()
        let sc = sess.subtree_min_cost(param_key(pr.context_name, pr.param_name), some(pr), seen_cost)
        costs[idx] = (sc.cost, sc.is_derived, idx)
      prem_order.sort(proc(a, b: int): int = cmp(costs[a], costs[b]))

    for p_idx in prem_order:
      let prem = rule.premises[p_idx]
      let p_key = param_key(prem.context_name, prem.param_name)
      sess.find_out(p_key, interactive, why_stack, pending, visiting, some(prem))
      if pending.has_question:
        discard why_stack.pop()
        return false

      let ev = sess.eval_premise_cf(prem)
      if not ev.known:
        failed = true
        break
      prem_cf = min(prem_cf, ev.cf)
      if prem_cf <= cf_cutoff:
        failed = true
        break
      max_prem_hop = max(max_prem_hop, sess.param_hops.getOrDefault(p_key, 0))
      prem_traces.add(PremiseTrace(key: p_key, op: prem.op, cf: ev.cf))

    discard why_stack.pop()
    sess.tried_rules.incl(r_idx)
    if failed:
      continue

    let eff_cf = prem_cf * rule.cf
    if abs(eff_cf) <= cf_cutoff:
      continue

    let rule_hop = max_prem_hop + 1
    sess.applied_rules.incl(rule.id)
    for concl in rule.conclusions:
      let c_key = param_key(concl.context_name, concl.param_name)
      let combined = sess.add_known_value(c_key, concl.value, eff_cf)
      sess.param_hops[c_key] = max(sess.param_hops.getOrDefault(c_key, 0), rule_hop)
      sess.how_trace.add(HowStep(
        rule_id: rule.id,
        rule_name: rule.name,
        target_key: c_key,
        target_value: $concl.value,
        premise_cf: prem_cf,
        rule_cf: rule.cf,
        effective_cf: eff_cf,
        combined_cf: combined,
        hop: rule_hop,
        premises: prem_traces,
        rationale: rule.rationale,
        citation: rule.citation,
        quote: rule.quote,
      ))
      derived_any = true

  derived_any

proc find_out(
    sess: BackwardSession,
    key: string,
    interactive: bool,
    why_stack: var seq[WhyFrame],
    pending: var PendingQuestion,
    visiting: var HashSet[string],
    filter_prem: Option[Premise] = none(Premise),
) =
  if pending.has_question or key in sess.known_done or key in visiting:
    return
  if sess.kb.stop_on_concluded_goal and filter_prem.isSome:
    let ev = sess.eval_premise_cf(filter_prem.get())
    if ev.known and ev.cf > cf_cutoff:
      return

  visiting.incl(key)
  let has_param = key in sess.kb.params
  let ask_first = has_param and sess.kb.params[key].ask_first
  let askable = has_param and sess.kb.params[key].askable

  var resolved = false
  if ask_first:
    resolved = sess.try_ask_param(key, interactive, why_stack, pending)
    if not pending.has_question and not resolved:
      resolved = sess.apply_concluding_rules(key, interactive, why_stack, pending, visiting, filter_prem)
  else:
    resolved = sess.apply_concluding_rules(key, interactive, why_stack, pending, visiting, filter_prem)
    if not pending.has_question and not resolved:
      resolved = sess.try_ask_param(key, interactive, why_stack, pending)

  visiting.excl(key)
  if not pending.has_question:
    let all_rules_tried = sess.kb.concluding_rules.getOrDefault(key, @[]).allIt(it in sess.tried_rules)
    if (filter_prem.isNone or all_rules_tried) and (resolved or not interactive or not askable or key in sess.asked_unknown):
      sess.known_done.incl(key)

proc inspect_blocked_prem(
    sess: BackwardSession,
    prem: Premise,
    seen: var HashSet[string],
): tuple[hard_false: bool, missing: HashSet[string]] =
  result.missing = initHashSet[string]()
  let pk = param_key(prem.context_name, prem.param_name)
  let ev = sess.eval_premise_cf(prem)
  if ev.known and ev.cf > cf_cutoff:
    return (false, result.missing)
  if pk in sess.asked_unknown:
    result.missing.incl(pk)
    return (false, result.missing)

  let r_idxs = sess.kb.concluding_rules.getOrDefault(pk, @[])
  if r_idxs.len == 0:
    if ev.known and ev.cf <= cf_cutoff:
      return (true, result.missing)
    if pk in sess.kb.params and sess.kb.params[pk].askable:
      result.missing.incl(pk)
      return (false, result.missing)
    return (true, result.missing)

  if pk in seen:
    return (true, result.missing)
  seen.incl(pk)
  var any_unblocked = false
  let fp = some(prem)
  for r_idx in r_idxs:
    let rule = sess.kb.rules[r_idx]
    if not rule_matches_filter(rule, pk, fp):
      continue
    var rule_hard_false = false
    var rule_missing = initHashSet[string]()
    for sub_pr in rule.premises:
      let sub = sess.inspect_blocked_prem(sub_pr, seen)
      if sub.hard_false:
        rule_hard_false = true
        break
      for m in sub.missing: rule_missing.incl(m)
    if not rule_hard_false:
      any_unblocked = true
      for m in rule_missing: result.missing.incl(m)
  seen.excl(pk)
  result.hard_false = not any_unblocked

proc backward_consult_impl(
    kb: BackwardKB,
    facts_json: string,
    goals_json: string,
    interactive: bool,
): JsonNode =
  let sess = new_backward_session(kb)
  if facts_json.len > 0:
    sess.apply_facts_json(parseJson(facts_json))

  var target_goals: seq[string] = @[]
  if goals_json.len > 0:
    let gn = parseJson(goals_json)
    if gn.kind == JArray:
      for g in gn.items: target_goals.add(g.getStr())

  var why_stack: seq[WhyFrame] = @[]
  var pending = PendingQuestion(has_question: false)
  var visiting = initHashSet[string]()

  if target_goals.len == 0:
    for ctx in kb.contexts:
      for pname in ctx.initial_data:
        sess.find_out(param_key(ctx.name, pname), interactive, why_stack, pending, visiting)
        if pending.has_question: break
      if pending.has_question: break
      for pname in ctx.goals:
        let key = param_key(ctx.name, pname)
        target_goals.add(key)
        sess.find_out(key, interactive, why_stack, pending, visiting)
        if pending.has_question: break
      if pending.has_question: break
  else:
    for g_key in target_goals:
      sess.find_out(g_key, interactive, why_stack, pending, visiting)
      if pending.has_question: break

  var findings_obj = newJObject()
  for g_key in target_goals:
    findings_obj[g_key] = val_cf_array(sess.known_values.getOrDefault(g_key, @[]), cf_cutoff)

  var all_known_obj = newJObject()
  for k in sorted_keys(sess.known_values):
    all_known_obj[k] = val_cf_array(sess.known_values[k])

  var how_arr = newJArray()
  var max_hop = 0
  for h in sess.how_trace:
    max_hop = max(max_hop, h.hop)
    var p_arr = newJArray()
    for pt in h.premises:
      p_arr.add(%*{"key": pt.key, "op": pt.op, "cf": round(pt.cf, cf_round_digits)})
    var step_node = %*{
      "rule_id": h.rule_id,
      "rule_name": h.rule_name,
      "target": h.target_key,
      "value": h.target_value,
      "premise_cf": round(h.premise_cf, cf_round_digits),
      "rule_cf": round(h.rule_cf, cf_round_digits),
      "effective_cf": round(h.effective_cf, cf_round_digits),
      "combined_cf": round(h.combined_cf, cf_round_digits),
      "hop": h.hop,
      "premises": p_arr,
      "rationale": h.rationale,
    }
    if h.citation.len > 0: step_node["citation"] = %h.citation
    if h.quote.len > 0: step_node["quote"] = %h.quote
    how_arr.add(step_node)

  var next_q = newJNull()
  if pending.has_question:
    var why_arr = newJArray()
    for wf in pending.why_chain:
      why_arr.add(%*{"goal": wf.goal_key, "rule_id": wf.rule_id, "rule_name": wf.rule_name})
    next_q = %*{
      "key": pending.key,
      "context": pending.context_name,
      "param": pending.param_name,
      "question": pending.question,
      "kind": pending.kind,
      "valid_values": pending.valid_values,
      "why_chain": why_arr,
    }

  var blocked_obj = newJObject()
  if not pending.has_question:
    for g_key in target_goals:
      if findings_obj[g_key].len > 0:
        continue
      var b_arr = newJArray()
      for r_idx in kb.concluding_rules.getOrDefault(g_key, @[]):
        let rule = kb.rules[r_idx]
        var rule_hard_false = false
        var blocked_prems: seq[string] = @[]
        var missing_set = initHashSet[string]()
        for pr in rule.premises:
          var seen_b = initHashSet[string]()
          let info = sess.inspect_blocked_prem(pr, seen_b)
          if info.hard_false:
            rule_hard_false = true
            break
          if info.missing.len > 0:
            blocked_prems.append_unique(param_key(pr.context_name, pr.param_name))
            for m in info.missing: missing_set.incl(m)
        if not rule_hard_false and missing_set.len > 0:
          var cand_val = ""
          for co in rule.conclusions:
            if param_key(co.context_name, co.param_name) == g_key:
              cand_val = $co.value
              break
          b_arr.add(%*{
            "rule_id": rule.id,
            "rule_name": rule.name,
            "candidate_value": cand_val,
            "blocked_premises": blocked_prems,
            "missing_inputs": toSeq(missing_set).sorted(),
          })
      if b_arr.len > 0:
        blocked_obj[g_key] = b_arr

  var any_goal_found = false
  for g_key in target_goals:
    if findings_obj[g_key].len > 0:
      any_goal_found = true
      break
  let b_status =
    if pending.has_question: "needs_input"
    elif any_goal_found: "concluded"
    else: "undetermined"

  %*{
    "status": b_status,
    "next_question": next_q,
    "goal_findings": findings_obj,
    "blocked_goals": blocked_obj,
    "known_values": all_known_obj,
    "how_trace": how_arr,
    "rules_fired": sess.how_trace.len,
    "max_hop": max_hop,
  }

# bitset hypothesis engine

type
  CondOp = enum
    co_present, co_absent, co_not_present, co_gt, co_gte, co_lt, co_lte

  ComputedMetric = object
    id: string
    name: string
    expr: MathExpr
    deps: seq[string]

  Finding = object
    id: string
    name: string
    category: string
    import_level: int
    cost: int
    is_numeric: bool
    derived_only: bool
    predisposing: bool
    evidence_group: string
    implies: seq[int32]
    implied_by: seq[int32]
    excludes: seq[int32]
    requires: seq[int32]

  ProfileEntry = object
    finding_idx: int32
    evoking: int
    frequency: int

  HypothesisLink = object
    target_idx: int32
    kind: string
    bonus: float64

  Hypothesis = object
    id: string
    name: string
    category: string
    critical: bool
    require_rule: bool
    conclude_threshold: float64
    profile: seq[ProfileEntry]
    profile_mask: BitMask
    profile_lookup: Table[int32, ProfileEntry]
    links: seq[HypothesisLink]
    reverse_links: seq[HypothesisLink]
    suggestions: seq[string]

  RuleCond = object
    finding_id: string
    finding_idx: int32
    op: CondOp
    value: float64

  ForwardRule = object
    id: string
    name: string
    conditions: seq[RuleCond]
    any_conditions: seq[RuleCond]
    min_match: int
    derive_finding_idx: int32
    target_hyp_idx: int32
    cf: float64
    conclude: bool
    evidence_group: string
    alert_level: string
    recommendation: string
    rationale: string
    citation: string
    quote: string

  InferConfig = object
    conclude_margin: float64
    min_positive_score: float64
    rule_score_scale: float64
    max_conclusions: int
    causal_bonus_causes: float64
    causal_bonus_predisposes: float64
    competitor_overlap_threshold: float64
    competitor_score_window: float64
    penalize_derived_unexplained: bool
    unexplained_penalty_scale: float64
    rule_conclude_cf: float64
    require_rule_to_conclude: bool

  HypothesisKB = object
    name: string
    version: string
    num_words: int
    default_config: InferConfig
    findings: seq[Finding]
    finding_index: Table[string, int32]
    hypotheses: seq[Hypothesis]
    hyp_index: Table[string, int32]
    computed_metrics: seq[ComputedMetric]
    rules: seq[ForwardRule]
    finding_to_hyps: seq[seq[int32]]

  CaseInput = object
    present_ids: seq[string]
    absent_ids: seq[string]
    present_cfs: Table[string, float64]
    measurements: Table[string, float64]
    ext_hyp_cfs: Table[string, float64]

  FiredRuleRec = object
    rule_idx: int32
    premise_cf: float64
    effective_cf: float64
    hop: int
    matched_conditions: seq[string]

  ForwardResult = object
    finding_cf: seq[float64]
    hyp_rule_cf: seq[float64]
    rule_confirmed_hyps: seq[bool]
    computed_values: Table[string, float64]
    fired_rules: seq[FiredRuleRec]
    derived_findings: seq[tuple[idx: int32, cf: float64]]
    initial_present: HashSet[int32]
    unknown_findings: seq[string]
    max_hop: int

  HypothesisScore = object
    hyp_idx: int32
    positive_score: float64
    negative_score: float64
    rule_score: float64
    causal_bonus: float64
    total_score: float64
    rule_cf: float64
    explained_mask: BitMask
    explained_count: int
    unexplained_ids: seq[string]

func parse_cond_op(op_str: string): CondOp =
  case op_str.toLowerAscii()
  of "present": co_present
  of "absent": co_absent
  of "not_present", "neg": co_not_present
  of "gt", ">": co_gt
  of "gte", ">=": co_gte
  of "lt", "<": co_lt
  of "lte", "<=": co_lte
  else: raise newException(ValueError, "unknown hypothesis condition operator: " & op_str)

func eval_cmp_op(op: CondOp, lhs, rhs: float64): bool {.inline.} =
  case op
  of co_gt: lhs > rhs
  of co_gte: lhs >= rhs
  of co_lt: lhs < rhs
  of co_lte: lhs <= rhs
  else: false

func mask_to_ids(kb: HypothesisKB, mask: openArray[uint64]): seq[string] =
  for f_idx in 0 ..< kb.findings.len:
    if mask.has_bit(int32(f_idx)):
      result.add(kb.findings[f_idx].id)

proc apply_grouped_cf(target: var float64, groups: var Table[string, float64], group: string, cf: float64) {.inline.} =
  if group.len == 0:
    target = combine_cf(target, cf)
  elif group notin groups or abs(cf) > abs(groups[group]):
    groups[group] = cf

proc parse_case_input(case_json: string): CaseInput =
  result.present_cfs = initTable[string, float64]()
  result.measurements = initTable[string, float64]()
  result.ext_hyp_cfs = initTable[string, float64]()
  if case_json.len == 0:
    return

  let p = parseJson(case_json)
  if p.kind != JObject:
    raise newException(ValueError, "case input must be a json object")

  if p.hasKey("present"):
    for x in p["present"].items: result.present_ids.add(x.getStr())
  if p.hasKey("absent"):
    for x in p["absent"].items: result.absent_ids.add(x.getStr())
  if p.hasKey("present_cfs"):
    for k, v in p["present_cfs"].pairs:
      result.present_cfs[k] = clamp(get_finite_float(v, "present_cfs." & k), cf_min, cf_max)
  if p.hasKey("measurements"):
    for k, v in p["measurements"].pairs:
      result.measurements[k] = get_finite_float(v, "measurements." & k)
  if p.hasKey("hypothesis_cfs"):
    for k, v in p["hypothesis_cfs"].pairs:
      result.ext_hyp_cfs[k] = clamp(get_finite_float(v, "hypothesis_cfs." & k), cf_min, cf_max)

func default_infer_config(): InferConfig =
  InferConfig(
    conclude_margin: default_conclude_margin,
    min_positive_score: default_min_positive_score,
    rule_score_scale: default_rule_score_scale,
    max_conclusions: default_max_conclusions,
    causal_bonus_causes: default_bonus_causes,
    causal_bonus_predisposes: default_bonus_predisposes,
    competitor_overlap_threshold: default_overlap_threshold,
    competitor_score_window: default_competitor_window,
    penalize_derived_unexplained: false,
    unexplained_penalty_scale: 1.0,
    rule_conclude_cf: 0.0,
    require_rule_to_conclude: false,
  )

proc apply_infer_config_node(cfg: var InferConfig, c: JsonNode) =
  if c.kind != JObject:
    raise newException(ValueError, "infer config must be a json object")
  cfg.conclude_margin = opt_float(c, "conclude_margin", cfg.conclude_margin, "conclude_margin")
  cfg.min_positive_score = opt_float(c, "min_positive_score", cfg.min_positive_score, "min_positive_score")
  cfg.rule_score_scale = opt_float(c, "rule_score_scale", cfg.rule_score_scale, "rule_score_scale")
  if c.hasKey("max_conclusions"): cfg.max_conclusions = max(1, c["max_conclusions"].getInt())
  cfg.causal_bonus_causes = opt_float(c, "causal_bonus_causes", cfg.causal_bonus_causes, "causal_bonus_causes")
  cfg.causal_bonus_predisposes = opt_float(c, "causal_bonus_predisposes", cfg.causal_bonus_predisposes, "causal_bonus_predisposes")
  cfg.competitor_overlap_threshold = clamp(opt_float(c, "competitor_overlap_threshold", cfg.competitor_overlap_threshold, "competitor_overlap_threshold"), 0.0, 1.0)
  cfg.competitor_score_window = max(0.0, opt_float(c, "competitor_score_window", cfg.competitor_score_window, "competitor_score_window"))
  if c.hasKey("penalize_derived_unexplained"): cfg.penalize_derived_unexplained = c["penalize_derived_unexplained"].getBool()
  cfg.unexplained_penalty_scale = max(0.0, opt_float(c, "unexplained_penalty_scale", cfg.unexplained_penalty_scale, "unexplained_penalty_scale"))
  cfg.rule_conclude_cf = clamp(opt_float(c, "rule_conclude_cf", cfg.rule_conclude_cf, "rule_conclude_cf"), 0.0, cf_max)
  if c.hasKey("require_rule_to_conclude"): cfg.require_rule_to_conclude = c["require_rule_to_conclude"].getBool()

proc compile_hypothesis_kb(kb_json: string): HypothesisKB =
  let root = parseJson(kb_json)
  if root.kind != JObject:
    raise newException(ValueError, "hypothesis kb must be a json object")

  result.name = root.getOrDefault("name").getStr("unnamed_hypothesis_kb")
  result.version = root.getOrDefault("version").getStr("0.1.0")
  result.default_config = default_infer_config()
  if root.hasKey("config") and root["config"].kind != JNull:
    apply_infer_config_node(result.default_config, root["config"])
  result.finding_index = initTable[string, int32]()
  result.hyp_index = initTable[string, int32]()

  var finding_nodes: seq[JsonNode] = @[]
  if root.hasKey("findings"):
    for id, v in keyed_items(root["findings"]):
      if id in result.finding_index:
        raise newException(ValueError, "duplicate finding id: " & id)
      result.finding_index[id] = int32(result.findings.len)
      result.findings.add(Finding(
        id: id,
        name: v.getOrDefault("name").getStr(id),
        category: v.getOrDefault("category").getStr("finding"),
        import_level: opt_clamped_int(v, "import_level", default_finding_import, min_cost_tier, max_cost_tier),
        cost: opt_clamped_int(v, "cost", default_finding_cost, min_cost_tier, max_cost_tier),
        is_numeric: v.getOrDefault("value_type").getStr("boolean") == "numeric",
        derived_only: v.getOrDefault("derived_only").getBool(false),
        predisposing: v.getOrDefault("predisposing").getBool(false),
        evidence_group: v.getOrDefault("evidence_group").getStr(""),
      ))
      finding_nodes.add(v)

  # inter-finding relations (strict referential integrity)
  for f_idx, v in finding_nodes:
    let f32 = int32(f_idx)
    let src_id = result.findings[f_idx].id
    if v.hasKey("implies"):
      for x in v["implies"].items:
        let tid = x.getStr()
        if tid notin result.finding_index:
          raise newException(ValueError, "finding '" & src_id & "' implies unknown finding '" & tid & "'")
        if result.finding_index[tid] == f32:
          raise newException(ValueError, "finding '" & src_id & "' cannot imply itself")
        let t32 = result.finding_index[tid]
        result.findings[f_idx].implies.append_unique(t32)
        result.findings[t32].implied_by.append_unique(f32)
    if v.hasKey("excludes"):
      for x in v["excludes"].items:
        let tid = x.getStr()
        if tid notin result.finding_index:
          raise newException(ValueError, "finding '" & src_id & "' excludes unknown finding '" & tid & "'")
        if result.finding_index[tid] == f32:
          raise newException(ValueError, "finding '" & src_id & "' cannot exclude itself")
        let t32 = result.finding_index[tid]
        result.findings[f_idx].excludes.append_unique(t32)
        result.findings[t32].excludes.append_unique(f32)
    if v.hasKey("requires"):
      for x in v["requires"].items:
        let tid = x.getStr()
        if tid notin result.finding_index:
          raise newException(ValueError, "finding '" & src_id & "' requires unknown finding '" & tid & "'")
        if result.finding_index[tid] == f32:
          raise newException(ValueError, "finding '" & src_id & "' cannot require itself")
        result.findings[f_idx].requires.append_unique(result.finding_index[tid])

  result.num_words = max(1, (result.findings.len + word_mask) div word_bits)
  result.finding_to_hyps = newSeq[seq[int32]](result.findings.len)

  var seen_metrics = initHashSet[string]()
  if root.hasKey("computed_metrics"):
    for v in root["computed_metrics"].items:
      let mid = v["id"].getStr()
      if mid in seen_metrics:
        raise newException(ValueError, "duplicate computed_metric id: " & mid)
      seen_metrics.incl(mid)
      let expr = parse_math_expr(v, "kind", "op", "linear", "computed_metric." & mid)
      result.computed_metrics.add(ComputedMetric(
        id: mid,
        name: v.getOrDefault("name").getStr(mid),
        expr: expr,
        deps: math_expr_deps(expr),
      ))

  var hyp_nodes: seq[JsonNode] = @[]
  if root.hasKey("hypotheses"):
    for id, v in keyed_items(root["hypotheses"]):
      if id in result.hyp_index:
        raise newException(ValueError, "duplicate hypothesis id: " & id)
      result.hyp_index[id] = int32(result.hypotheses.len)
      var suggs: seq[string] = @[]
      if v.hasKey("suggestions"):
        for s in v["suggestions"].items: suggs.add(s.getStr())
      result.hypotheses.add(Hypothesis(
        id: id,
        name: v.getOrDefault("name").getStr(id),
        category: v.getOrDefault("category").getStr("general"),
        critical: v.getOrDefault("critical").getBool(false),
        require_rule: v.getOrDefault("require_rule").getBool(false),
        conclude_threshold: v.getOrDefault("conclude_threshold").getFloat(0.0),
        profile_mask: new_bit_mask(result.num_words),
        profile_lookup: initTable[int32, ProfileEntry](),
        suggestions: suggs,
      ))
      hyp_nodes.add(v)

  for h_idx, v in hyp_nodes:
    let hid = result.hypotheses[h_idx].id
    if v.hasKey("profile"):
      for p in v["profile"].items:
        let fid = p["finding_id"].getStr()
        if fid notin result.finding_index:
          raise newException(ValueError, "hypothesis '" & hid & "' profile references unknown finding '" & fid & "'")
        let f_idx = result.finding_index[fid]
        let entry = ProfileEntry(
          finding_idx: f_idx,
          evoking: opt_clamped_int(p, "evoking", default_profile_evoking, min_weight_tier, max_weight_tier),
          frequency: opt_clamped_int(p, "frequency", default_profile_freq, min_cost_tier, max_weight_tier),
        )
        result.hypotheses[h_idx].profile.add(entry)
        result.hypotheses[h_idx].profile_mask.set_bit(f_idx)
        result.hypotheses[h_idx].profile_lookup[f_idx] = entry
        result.finding_to_hyps[f_idx].add(int32(h_idx))
    if v.hasKey("links"):
      for l in v["links"].items:
        let tid = l["target_id"].getStr()
        if tid notin result.hyp_index:
          raise newException(ValueError, "hypothesis '" & hid & "' link references unknown target hypothesis '" & tid & "'")
        let t_idx = result.hyp_index[tid]
        if t_idx == int32(h_idx):
          raise newException(ValueError, "hypothesis '" & hid & "' cannot link to itself")
        let kind = l.getOrDefault("kind").getStr("predisposes")
        let def_b = if kind == "causes": default_bonus_causes elif kind == "predisposes": default_bonus_predisposes else: default_bonus_associated
        let bonus = opt_float(l, "bonus", def_b, tid & ".bonus")
        let rev_bonus = opt_float(l, "reverse_bonus", bonus * default_reverse_causal_scale, tid & ".reverse_bonus")
        result.hypotheses[h_idx].links.add(HypothesisLink(target_idx: t_idx, kind: kind, bonus: bonus))
        if rev_bonus > 0.0:
          result.hypotheses[t_idx].reverse_links.add(HypothesisLink(target_idx: int32(h_idx), kind: "caused_by_" & kind, bonus: rev_bonus))

  var seen_rules = initHashSet[string]()
  if root.hasKey("rules"):
    for r in root["rules"].items:
      let rid = r["id"].getStr()
      if rid in seen_rules:
        raise newException(ValueError, "duplicate hypothesis rule id: " & rid)
      seen_rules.incl(rid)

      proc parse_hyp_cond_list(arr: JsonNode, rid: string, f_idx_map: Table[string, int32]): seq[RuleCond] =
        for c in arr.items:
          let fid = c["finding_id"].getStr()
          let op = parse_cond_op(c.getOrDefault("op").getStr("present"))
          if op in {co_present, co_absent, co_not_present} and fid notin f_idx_map:
            raise newException(ValueError, "hypothesis rule '" & rid & "' condition references unknown finding '" & fid & "'")
          let v_num =
            if op in {co_gt, co_gte, co_lt, co_lte}:
              if not c.hasKey("value") or c["value"].kind == JNull:
                raise newException(ValueError, "hypothesis rule '" & rid & "' numeric condition '" & fid & "' missing 'value'")
              get_finite_float(c["value"], rid & "." & fid)
            else:
              opt_float(c, "value", 0.0, rid & "." & fid)
          result.add(RuleCond(
            finding_id: fid,
            finding_idx: if fid in f_idx_map: f_idx_map[fid] else: -1'i32,
            op: op,
            value: v_num,
          ))

      let conds = if r.hasKey("conditions") and r["conditions"].kind == JArray: parse_hyp_cond_list(r["conditions"], rid, result.finding_index) else: @[]
      let any_conds = if r.hasKey("any_conditions") and r["any_conditions"].kind == JArray: parse_hyp_cond_list(r["any_conditions"], rid, result.finding_index) else: @[]
      if conds.len == 0 and any_conds.len == 0:
        raise newException(ValueError, "hypothesis rule '" & rid & "' must define at least one condition or any_condition")

      let d_fid =
        if r.hasKey("derive_finding") and r["derive_finding"].kind == JString:
          let s = r["derive_finding"].getStr()
          if s notin result.finding_index:
            raise newException(ValueError, "hypothesis rule '" & rid & "' derive_finding references unknown finding '" & s & "'")
          result.finding_index[s]
        else: -1'i32

      let t_hid =
        if r.hasKey("target_hypothesis_id") and r["target_hypothesis_id"].kind == JString:
          let s = r["target_hypothesis_id"].getStr()
          if s notin result.hyp_index:
            raise newException(ValueError, "hypothesis rule '" & rid & "' target_hypothesis_id references unknown hypothesis '" & s & "'")
          result.hyp_index[s]
        else: -1'i32

      let cf_val = opt_float(r, "cf", 0.0, rid & ".cf")
      if cf_val < cf_min or cf_val > cf_max:
        raise newException(ValueError, "hypothesis rule '" & rid & "' cf must be in [-1.0, 1.0], got " & $cf_val)
      let prov = parse_provenance(r)

      result.rules.add(ForwardRule(
        id: rid,
        name: r.getOrDefault("name").getStr(rid),
        conditions: conds,
        any_conditions: any_conds,
        min_match: max(0, r.getOrDefault("min_match").getInt(0)),
        derive_finding_idx: d_fid,
        target_hyp_idx: t_hid,
        cf: cf_val,
        conclude: r.getOrDefault("conclude").getBool(false),
        evidence_group: r.getOrDefault("evidence_group").getStr(""),
        alert_level: r.getOrDefault("alert_level").getStr("none"),
        recommendation: r.getOrDefault("recommendation").getStr(""),
        rationale: r.getOrDefault("rationale").getStr(""),
        citation: prov.citation,
        quote: prov.quote,
      ))

proc propagate_finding_relations(kb: HypothesisKB, finding_cf: var seq[float64]) =
  for _ in 0 ..< max_forward_passes:
    var changed = false
    for f_idx, f in kb.findings:
      let cf = finding_cf[f_idx]
      if cf > cf_cutoff:
        for imp in f.implies:
          if finding_cf[imp] < cf - cf_eps:
            finding_cf[imp] = cf
            changed = true
        for exc in f.excludes:
          if finding_cf[exc] <= cf_cutoff and finding_cf[exc] > -cf + cf_eps:
            finding_cf[exc] = -cf
            changed = true
      elif cf < cf_reject:
        for sub_idx in f.implied_by:
          if finding_cf[sub_idx] <= cf_cutoff and finding_cf[sub_idx] > cf + cf_eps:
            finding_cf[sub_idx] = cf
            changed = true
    if not changed:
      break

proc run_hypothesis_forward(kb: HypothesisKB, inp: CaseInput): ForwardResult =
  let n_f = kb.findings.len
  let n_h = kb.hypotheses.len
  result.finding_cf = newSeq[float64](n_f)
  result.hyp_rule_cf = newSeq[float64](n_h)
  result.rule_confirmed_hyps = newSeq[bool](n_h)
  result.computed_values = initTable[string, float64]()

  # chained computed metrics (linear + nonlinear math)
  var all_meas = inp.measurements
  var metric_hop = initTable[string, int]()
  var computed_set = initHashSet[string]()
  for _ in 0 ..< max(1, kb.computed_metrics.len):
    var metric_changed = false
    for cm in kb.computed_metrics:
      if cm.id in computed_set:
        continue
      let ev = eval_math_expr(cm.expr, proc(name: string): tuple[ok: bool, val: float64, hop: int] =
        if name in all_meas: (true, all_meas[name], metric_hop.getOrDefault(name, 0))
        else: (false, 0.0, 0)
      )
      if ev.ok:
        result.computed_values[cm.id] = ev.val
        all_meas[cm.id] = ev.val
        metric_hop[cm.id] = ev.dep_hop + 1
        computed_set.incl(cm.id)
        metric_changed = true
    if not metric_changed:
      break

  var initial_present = initHashSet[int32]()
  for pid in inp.present_ids:
    if pid in kb.finding_index:
      let idx = kb.finding_index[pid]
      result.finding_cf[idx] = 1.0
      initial_present.incl(idx)
    else:
      result.unknown_findings.add(pid)

  for pid, cf in inp.present_cfs.pairs:
    if pid in kb.finding_index:
      let idx = kb.finding_index[pid]
      result.finding_cf[idx] = clamp(cf, cf_min, cf_max)
      if cf > cf_cutoff:
        initial_present.incl(idx)

  for aid in inp.absent_ids:
    if aid in kb.finding_index:
      let idx = kb.finding_index[aid]
      if result.finding_cf[idx] <= cf_cutoff:
        result.finding_cf[idx] = -1.0

  for hid, cf in inp.ext_hyp_cfs.pairs:
    if hid in kb.hyp_index:
      let h_idx = kb.hyp_index[hid]
      result.hyp_rule_cf[h_idx] = combine_cf(result.hyp_rule_cf[h_idx], cf)

  result.initial_present = initial_present
  propagate_finding_relations(kb, result.finding_cf)

  # forward-chaining fixpoint
  let base_finding_cf = result.finding_cf
  let base_hyp_cf = result.hyp_rule_cf
  var finding_hop = newSeq[int](n_f)
  var rule_fired = newSeq[bool](kb.rules.len)
  var rule_prem_cf = newSeq[float64](kb.rules.len)
  var rule_eff_cf = newSeq[float64](kb.rules.len)
  var rule_hop = newSeq[int](kb.rules.len)
  var rule_matched = newSeq[seq[string]](kb.rules.len)
  var fired_order: seq[int32] = @[]

  for _ in 0 ..< max_forward_passes:
    var changed = false
    for r_idx, rule in kb.rules:
      if rule.conditions.len == 0 and rule.any_conditions.len == 0:
        continue

      proc eval_cond(c: RuleCond, f_cfs: openArray[float64]): tuple[ok: bool, cf: float64, hop: int] =
        case c.op
        of co_present:
          if c.finding_idx >= 0 and f_cfs[c.finding_idx] > cf_cutoff:
            return (true, f_cfs[c.finding_idx], finding_hop[c.finding_idx])
        of co_absent:
          if c.finding_idx >= 0 and f_cfs[c.finding_idx] < cf_reject:
            return (true, abs(f_cfs[c.finding_idx]), finding_hop[c.finding_idx])
        of co_not_present:
          if c.finding_idx >= 0 and f_cfs[c.finding_idx] <= cf_cutoff:
            return (true, 1.0, 0)
        of co_gt, co_gte, co_lt, co_lte:
          if c.finding_id in all_meas and eval_cmp_op(c.op, all_meas[c.finding_id], c.value):
            return (true, 1.0, metric_hop.getOrDefault(c.finding_id, 0))
        (false, 0.0, 0)

      var matched_cfs: seq[float64] = @[]
      var matched_labels: seq[string] = @[]
      var max_cond_hop = 0
      let need_all = rule.min_match <= 0
      var all_ok = true

      for c in rule.conditions:
        let ev = eval_cond(c, result.finding_cf)
        if ev.ok:
          matched_cfs.add(ev.cf)
          matched_labels.add(c.finding_id)
          max_cond_hop = max(max_cond_hop, ev.hop)
        elif need_all:
          all_ok = false
          break

      var any_ok = (rule.any_conditions.len == 0)
      var best_any_cf = 0.0
      var best_any_hop = 0
      var best_any_label = ""
      if all_ok and rule.any_conditions.len > 0:
        for c in rule.any_conditions:
          let ev = eval_cond(c, result.finding_cf)
          if ev.ok:
            if (not any_ok) or ev.cf > best_any_cf:
              any_ok = true
              best_any_cf = ev.cf
              best_any_hop = ev.hop
              best_any_label = c.finding_id
        if any_ok:
          matched_labels.add(best_any_label)
          max_cond_hop = max(max_cond_hop, best_any_hop)

      let conds_triggered =
        if rule.conditions.len == 0: true
        elif need_all: all_ok and matched_cfs.len == rule.conditions.len
        else: matched_cfs.len >= rule.min_match
      let triggered = conds_triggered and any_ok

      if not triggered:
        if rule_fired[r_idx]:
          rule_fired[r_idx] = false
          rule_eff_cf[r_idx] = 0.0
          changed = true
        continue

      var prem_cf = 1.0
      if matched_cfs.len > 0:
        matched_cfs.sort(Descending)
        let k_use = if need_all: matched_cfs.len else: min(rule.min_match, matched_cfs.len)
        prem_cf = matched_cfs[k_use - 1]
      if rule.any_conditions.len > 0:
        prem_cf = if matched_cfs.len > 0: min(prem_cf, best_any_cf) else: best_any_cf
      let eff_cf = if rule.cf != 0.0: prem_cf * rule.cf else: prem_cf
      let hop = max_cond_hop + 1

      if (not rule_fired[r_idx]) or abs(eff_cf - rule_eff_cf[r_idx]) > cf_eps or hop != rule_hop[r_idx]:
        if not rule_fired[r_idx]:
          rule_fired[r_idx] = true
          fired_order.append_unique(int32(r_idx))
        rule_prem_cf[r_idx] = prem_cf
        rule_eff_cf[r_idx] = eff_cf
        rule_hop[r_idx] = hop
        rule_matched[r_idx] = matched_labels
        changed = true

    if not changed:
      break

    # fold active rules by evidence_group
    result.finding_cf = base_finding_cf
    result.hyp_rule_cf = base_hyp_cf
    finding_hop = newSeq[int](n_f)
    var finding_groups = newSeq[Table[string, float64]](n_f)
    var hyp_groups = newSeq[Table[string, float64]](n_h)
    for r_idx32 in fired_order:
      let r_idx = int(r_idx32)
      if not rule_fired[r_idx]:
        continue
      let rule = kb.rules[r_idx]
      let eff_cf = rule_eff_cf[r_idx]
      if rule.derive_finding_idx >= 0:
        let f_idx = rule.derive_finding_idx
        let derive_cf = if rule.cf != 0.0: eff_cf else: rule_prem_cf[r_idx]
        apply_grouped_cf(result.finding_cf[f_idx], finding_groups[f_idx], rule.evidence_group, derive_cf)
        finding_hop[f_idx] = max(finding_hop[f_idx], rule_hop[r_idx])
      if rule.target_hyp_idx >= 0 and abs(eff_cf) > cf_cutoff:
        apply_grouped_cf(result.hyp_rule_cf[rule.target_hyp_idx], hyp_groups[rule.target_hyp_idx], rule.evidence_group, eff_cf)

    for f_idx in 0 ..< n_f:
      for eg in sorted_keys(finding_groups[f_idx]):
        result.finding_cf[f_idx] = combine_cf(result.finding_cf[f_idx], finding_groups[f_idx][eg])
    for h_idx in 0 ..< n_h:
      for eg in sorted_keys(hyp_groups[h_idx]):
        result.hyp_rule_cf[h_idx] = combine_cf(result.hyp_rule_cf[h_idx], hyp_groups[h_idx][eg])
    propagate_finding_relations(kb, result.finding_cf)

  result.max_hop = 0
  for r_idx32 in fired_order:
    let r_idx = int(r_idx32)
    if not rule_fired[r_idx]:
      continue
    let rule = kb.rules[r_idx]
    if rule.conclude and rule.target_hyp_idx >= 0 and rule_eff_cf[r_idx] > cf_cutoff:
      result.rule_confirmed_hyps[rule.target_hyp_idx] = true
    result.max_hop = max(result.max_hop, rule_hop[r_idx])
    result.fired_rules.add(FiredRuleRec(
      rule_idx: r_idx32,
      premise_cf: rule_prem_cf[r_idx],
      effective_cf: rule_eff_cf[r_idx],
      hop: rule_hop[r_idx],
      matched_conditions: rule_matched[r_idx],
    ))

  for f_idx in 0 ..< n_f:
    if result.finding_cf[f_idx] > cf_cutoff and int32(f_idx) notin initial_present:
      result.derived_findings.add((idx: int32(f_idx), cf: result.finding_cf[f_idx]))

proc infer_hypothesis_impl(
    kb: HypothesisKB,
    case_json: string,
    config_json: string,
    top_k_questions: int,
    max_cost: int,
): JsonNode =
  let inp = parse_case_input(case_json)
  var cfg = kb.default_config
  if config_json.len > 0:
    apply_infer_config_node(cfg, parseJson(config_json))

  let fwd = run_hypothesis_forward(kb, inp)

  var unexplained_mask = new_bit_mask(kb.num_words)
  var absent_mask = new_bit_mask(kb.num_words)
  for f_idx in 0 ..< kb.findings.len:
    if fwd.finding_cf[f_idx] > cf_cutoff:
      unexplained_mask.set_bit(int32(f_idx))
    elif fwd.finding_cf[f_idx] < cf_reject:
      absent_mask.set_bit(int32(f_idx))

  var concluded = initHashSet[int32]()
  var concluded_arr = newJArray()
  var last_ranked: seq[HypothesisScore] = @[]
  var last_competitors: seq[int32] = @[]

  proc score_all(unexp_mask: openArray[uint64], done_set: HashSet[int32]): seq[HypothesisScore] =
    var active_present: seq[int32] = @[]
    for f_idx in 0 ..< kb.findings.len:
      if unexp_mask.has_bit(int32(f_idx)):
        active_present.add(int32(f_idx))

    for h_idx, h in kb.hypotheses:
      let h32 = int32(h_idx)
      if h32 in done_set:
        continue
      var s = HypothesisScore(hyp_idx: h32, explained_mask: new_bit_mask(kb.num_words))
      var group_pos = initTable[string, float64]()

      for f_idx in active_present:
        let f = kb.findings[f_idx]
        if h.profile_mask.has_bit(f_idx):
          let contrib = evoking_weights[h.profile_lookup[f_idx].evoking] * fwd.finding_cf[f_idx]
          if f.evidence_group.len == 0:
            s.positive_score += contrib
          elif f.evidence_group notin group_pos or contrib > group_pos[f.evidence_group]:
            group_pos[f.evidence_group] = contrib
          s.explained_mask.set_bit(f_idx)
          inc s.explained_count
        elif not f.predisposing:
          if cfg.penalize_derived_unexplained or (not f.derived_only and f_idx in fwd.initial_present):
            s.negative_score += import_unexplained_penalties[f.import_level] * cfg.unexplained_penalty_scale
          s.unexplained_ids.add(f.id)

      for eg in sorted_keys(group_pos):
        s.positive_score += group_pos[eg]

      for pe in h.profile:
        if absent_mask.has_bit(pe.finding_idx) and not kb.findings[pe.finding_idx].predisposing:
          s.negative_score += freq_absent_penalties[pe.frequency]

      for cid in done_set:
        for lnk in kb.hypotheses[cid].links:
          if lnk.target_idx == h32: s.causal_bonus += lnk.bonus
        for rlnk in kb.hypotheses[cid].reverse_links:
          if rlnk.target_idx == h32: s.causal_bonus += rlnk.bonus

      s.rule_cf = fwd.hyp_rule_cf[h_idx]
      s.rule_score = s.rule_cf * cfg.rule_score_scale
      s.total_score = s.positive_score + s.negative_score + s.rule_score + s.causal_bonus

      if s.explained_count > 0 or s.rule_cf > cf_cutoff:
        result.add(s)

    result.sort(proc(a, b: HypothesisScore): int =
      result = cmp(b.total_score, a.total_score)
      if result != 0: return
      result = cmp(b.positive_score, a.positive_score)
      if result != 0: return
      result = cmp(a.hyp_idx, b.hyp_idx)
    )

  proc is_rule_concludable(s: HypothesisScore): bool =
    let h_thr = kb.hypotheses[s.hyp_idx].conclude_threshold
    (fwd.rule_confirmed_hyps[s.hyp_idx] and s.rule_cf > cf_cutoff) or
      (h_thr > 0.0 and s.rule_cf >= h_thr) or
      (cfg.rule_conclude_cf > 0.0 and s.rule_cf >= cfg.rule_conclude_cf)

  for round_num in 1 .. cfg.max_conclusions:
    if unexplained_mask.is_empty():
      # still allow rule-confirmed hypotheses whose findings were already explained in a comorbid round
      let rem_ranked = score_all(unexplained_mask, concluded)
      var found_rc = -1
      for idx, cand in rem_ranked:
        if is_rule_concludable(cand):
          found_rc = idx
          break
      if found_rc < 0:
        last_ranked = @[]
        last_competitors = @[]
        break
      let pick = rem_ranked[found_rc]
      let h = kb.hypotheses[pick.hyp_idx]
      concluded.incl(pick.hyp_idx)
      concluded_arr.add(%*{
        "round": round_num,
        "hypothesis_id": h.id,
        "name": h.name,
        "category": h.category,
        "total_score": round(pick.total_score, score_round_digits),
        "positive_score": round(pick.positive_score, score_round_digits),
        "rule_cf": round(pick.rule_cf, cf_round_digits),
        "causal_bonus": round(pick.causal_bonus, score_round_digits),
        "margin_over_competitor": round(pick.total_score, score_round_digits),
        "top_competitor_id": "",
        "concluded_by": "rule",
        "explained_findings": kb.mask_to_ids(pick.explained_mask),
        "competitor_ids": newJArray(),
        "complementary_ids": newJArray(),
        "suggestions": h.suggestions,
      })
      continue

    let ranked = score_all(unexplained_mask, concluded)
    last_ranked = ranked
    if ranked.len == 0:
      break

    var pick_idx = 0
    var leader = ranked[0]
    var comps, compls: seq[HypothesisScore] = @[]
    for i in 1 ..< ranked.len:
      let cand = ranked[i]
      let inter = intersection_count(leader.explained_mask, cand.explained_mask)
      let denom = max(1, min(leader.explained_count, cand.explained_count))
      if cand.explained_count > 0 and (float64(inter) / float64(denom)) >= cfg.competitor_overlap_threshold:
        comps.add(cand)
      else:
        compls.add(cand)

    # score-windowed competitors
    let score_floor = leader.total_score - cfg.competitor_score_window
    last_competitors = comps.filterIt(it.total_score >= score_floor).mapIt(it.hyp_idx)

    var top_comp_score = if comps.len > 0: comps[0].total_score else: 0.0
    var top_comp_id = if comps.len > 0: kb.hypotheses[comps[0].hyp_idx].id else: ""
    var effective_pos = leader.positive_score + max(0.0, leader.rule_score) + leader.causal_bonus
    var margin = if comps.len > 0: leader.total_score - top_comp_score else: effective_pos

    let leader_needs_rule = cfg.require_rule_to_conclude or kb.hypotheses[leader.hyp_idx].require_rule
    var by_score =
      (not leader_needs_rule) and
      effective_pos >= cfg.min_positive_score and (
        (comps.len > 0 and margin >= cfg.conclude_margin) or
        (comps.len == 0 and effective_pos >= cfg.conclude_margin)
      )
    var by_rule = is_rule_concludable(leader)

    if not (by_score or by_rule):
      # check if any lower-ranked hypothesis is explicitly rule-confirmed
      var alt_idx = -1
      for i in 1 ..< ranked.len:
        if is_rule_concludable(ranked[i]):
          alt_idx = i
          break
      if alt_idx < 0:
        break
      pick_idx = alt_idx
      leader = ranked[pick_idx]
      by_score = false
      by_rule = true
      comps.setLen(0)
      compls.setLen(0)
      for i in 0 ..< ranked.len:
        if i == pick_idx: continue
        let cand = ranked[i]
        let inter = intersection_count(leader.explained_mask, cand.explained_mask)
        let denom = max(1, min(leader.explained_count, cand.explained_count))
        if cand.explained_count > 0 and (float64(inter) / float64(denom)) >= cfg.competitor_overlap_threshold:
          comps.add(cand)
        else:
          compls.add(cand)
      top_comp_score = if comps.len > 0: comps[0].total_score else: 0.0
      top_comp_id = if comps.len > 0: kb.hypotheses[comps[0].hyp_idx].id else: ""
      effective_pos = leader.positive_score + max(0.0, leader.rule_score) + leader.causal_bonus
      margin = if comps.len > 0: leader.total_score - top_comp_score else: effective_pos

    let h = kb.hypotheses[leader.hyp_idx]
    concluded.incl(leader.hyp_idx)
    unexplained_mask.subtract_in_place(leader.explained_mask)
    let concluded_by =
      if by_score and by_rule: "score_and_rule"
      elif by_rule: "rule"
      else: "score"

    concluded_arr.add(%*{
      "round": round_num,
      "hypothesis_id": h.id,
      "name": h.name,
      "category": h.category,
      "total_score": round(leader.total_score, score_round_digits),
      "positive_score": round(leader.positive_score, score_round_digits),
      "rule_cf": round(leader.rule_cf, cf_round_digits),
      "causal_bonus": round(leader.causal_bonus, score_round_digits),
      "margin_over_competitor": round(margin, score_round_digits),
      "top_competitor_id": top_comp_id,
      "concluded_by": concluded_by,
      "explained_findings": kb.mask_to_ids(leader.explained_mask),
      "competitor_ids": comps.mapIt(kb.hypotheses[it.hyp_idx].id),
      "complementary_ids": compls.mapIt(kb.hypotheses[it.hyp_idx].id),
      "suggestions": h.suggestions,
    })

  let rem_unexplained = kb.mask_to_ids(unexplained_mask)

  var active_hyps_arr = newJArray()
  var diag_arr = newJArray()
  for idx, s in last_ranked:
    let h = kb.hypotheses[s.hyp_idx]
    active_hyps_arr.add(%*{
      "hypothesis_id": h.id,
      "name": h.name,
      "category": h.category,
      "critical": h.critical,
      "total_score": round(s.total_score, score_round_digits),
      "positive_score": round(s.positive_score, score_round_digits),
      "negative_score": round(s.negative_score, score_round_digits),
      "rule_cf": round(s.rule_cf, cf_round_digits),
      "causal_bonus": round(s.causal_bonus, score_round_digits),
      "explained_findings": kb.mask_to_ids(s.explained_mask),
      "unexplained_findings": s.unexplained_ids,
    })
    if idx < max_meas_targets:
      var d_comp_score = 0.0
      var d_comp_id = ""
      var has_comp = false
      for j, cand in last_ranked:
        if j == idx: continue
        let inter = intersection_count(s.explained_mask, cand.explained_mask)
        let denom = max(1, min(s.explained_count, cand.explained_count))
        if cand.explained_count > 0 and (float64(inter) / float64(denom)) >= cfg.competitor_overlap_threshold:
          if (not has_comp) or cand.total_score > d_comp_score:
            has_comp = true
            d_comp_score = cand.total_score
            d_comp_id = kb.hypotheses[cand.hyp_idx].id
      let d_eff_pos = s.positive_score + max(0.0, s.rule_score) + s.causal_bonus
      let d_margin = if has_comp: s.total_score - d_comp_score else: d_eff_pos
      let min_pos_shortfall = max(0.0, cfg.min_positive_score - d_eff_pos)
      let margin_shortfall = max(0.0, cfg.conclude_margin - d_margin)
      let needs_rule_d = cfg.require_rule_to_conclude or h.require_rule
      let reason =
        if concluded_arr.len >= cfg.max_conclusions: "max_conclusions_reached"
        elif needs_rule_d and not is_rule_concludable(s): "awaiting_confirming_rule"
        elif idx > 0: "not_leader"
        elif min_pos_shortfall > 0.0: "below_min_positive"
        elif margin_shortfall > 0.0: "margin_shortfall"
        else: "unknown"
      diag_arr.add(%*{
        "hypothesis_id": h.id,
        "total_score": round(s.total_score, score_round_digits),
        "effective_pos": round(d_eff_pos, score_round_digits),
        "margin": round(d_margin, score_round_digits),
        "needed_margin": round(cfg.conclude_margin, score_round_digits),
        "margin_shortfall": round(margin_shortfall, score_round_digits),
        "min_positive_shortfall": round(min_pos_shortfall, score_round_digits),
        "top_competitor_id": d_comp_id,
        "rule_cf": round(s.rule_cf, cf_round_digits),
        "blocking_reason": reason,
      })

  # precompute all known measurements & falsified require_rule hypotheses
  var all_meas = inp.measurements
  for k, v in fwd.computed_values.pairs:
    all_meas[k] = v

  func is_cond_def_false(c: RuleCond): bool =
    case c.op
    of co_present:
      c.finding_idx >= 0 and fwd.finding_cf[c.finding_idx] < cf_reject
    of co_absent:
      c.finding_idx >= 0 and fwd.finding_cf[c.finding_idx] > cf_cutoff
    of co_not_present:
      c.finding_idx >= 0 and fwd.finding_cf[c.finding_idx] > cf_cutoff
    of co_gt, co_gte, co_lt, co_lte:
      (c.finding_id in all_meas) and not eval_cmp_op(c.op, all_meas[c.finding_id], c.value)

  var hyp_falsified = newSeq[bool](kb.hypotheses.len)
  for h_idx, h in kb.hypotheses:
    if not (cfg.require_rule_to_conclude or h.require_rule):
      continue
    var has_pos_rule = false
    var any_rule_viable = false
    for rule in kb.rules:
      if rule.target_hyp_idx != int32(h_idx) or rule.cf <= cf_cutoff:
        continue
      has_pos_rule = true
      let need = if rule.min_match > 0: rule.min_match else: rule.conditions.len
      var viable_conds = 0
      for c in rule.conditions:
        if not is_cond_def_false(c):
          inc viable_conds
      let any_viable = (rule.any_conditions.len == 0) or rule.any_conditions.anyIt(not is_cond_def_false(it))
      if viable_conds >= need and any_viable:
        any_rule_viable = true
        break
    if has_pos_rule and not any_rule_viable:
      hyp_falsified[h_idx] = true

  # discover un-concluded, non-falsified comorbidities linked from concluded hypotheses
  var linked_comorb_hyps: seq[int32] = @[]
  var comorb_triggers = initTable[int32, seq[string]]()
  var comorb_bonus = initTable[int32, float64]()
  var comorb_kind = initTable[int32, string]()
  for cid in toSeq(concluded).sorted():
    for lnk in kb.hypotheses[cid].links:
      let tid = lnk.target_idx
      if tid notin concluded and not hyp_falsified[tid]:
        linked_comorb_hyps.append_unique(tid)
        discard comorb_triggers.hasKeyOrPut(tid, @[])
        comorb_triggers[tid].append_unique(kb.hypotheses[cid].id)
        comorb_bonus[tid] = comorb_bonus.getOrDefault(tid, 0.0) + lnk.bonus
        if tid notin comorb_kind:
          comorb_kind[tid] = lnk.kind

  # active questioning (skip logically falsified require_rule hypotheses; surface confirming-rule blockers & linked comorbidities)
  var q_mode = "DONE"
  var next_q_arr = newJArray()
  var live_ranked: seq[HypothesisScore] = @[]
  for s in last_ranked:
    if not hyp_falsified[s.hyp_idx]:
      live_ranked.add(s)

  var q_targets: seq[int32] = @[]
  if live_ranked.len > 0 and rem_unexplained.len > 0:
    let live_comps = last_competitors.filterIt(not hyp_falsified[it])
    q_mode =
      if live_comps.len == 0: "PURSUE"
      elif live_comps.len >= rule_out_min_competitors: "RULE_OUT"
      else: "DISCRIMINATE"
    q_targets.add(live_ranked[0].hyp_idx)
    for ci in live_comps:
      if q_targets.len < max_question_targets:
        q_targets.append_unique(ci)
  elif linked_comorb_hyps.len > 0:
    q_mode = "PURSUE"
    for tid in linked_comorb_hyps:
      if q_targets.len < max_question_targets:
        q_targets.append_unique(tid)

  if q_targets.len > 0:
    # collect unknown raw findings blocking confirming rules (present or absent premises) on target hypotheses
    var rule_blocker_bonus = initTable[int32, float64]()
    var rule_blocker_hyps = initTable[int32, seq[string]]()
    for h_idx in q_targets:
      let hid = kb.hypotheses[h_idx].id
      for rule in kb.rules:
        if rule.target_hyp_idx != h_idx or rule.cf <= cf_cutoff:
          continue
        let need = if rule.min_match > 0: rule.min_match else: rule.conditions.len
        var viable_cnt = 0
        for c in rule.conditions:
          if not is_cond_def_false(c): inc viable_cnt
        let any_viable = (rule.any_conditions.len == 0) or rule.any_conditions.anyIt(not is_cond_def_false(it))
        if viable_cnt < need or not any_viable:
          continue
        for c in rule.conditions:
          if c.op in {co_present, co_absent} and c.finding_idx >= 0:
            let f = kb.findings[c.finding_idx]
            if not f.derived_only and abs(fwd.finding_cf[c.finding_idx]) <= cf_cutoff:
              rule_blocker_bonus[c.finding_idx] = max(rule_blocker_bonus.getOrDefault(c.finding_idx, 0.0), 45.0 * rule.cf)
              discard rule_blocker_hyps.hasKeyOrPut(c.finding_idx, @[])
              rule_blocker_hyps[c.finding_idx].append_unique(hid)
        # only award blocker bonus to any_conditions findings when no disjunct is already satisfied
        var any_already_met = false
        for c in rule.any_conditions:
          let met =
            case c.op
            of co_present: c.finding_idx >= 0 and fwd.finding_cf[c.finding_idx] > cf_cutoff
            of co_absent: c.finding_idx >= 0 and fwd.finding_cf[c.finding_idx] < cf_reject
            of co_not_present: c.finding_idx >= 0 and fwd.finding_cf[c.finding_idx] <= cf_cutoff
            of co_gt, co_gte, co_lt, co_lte: c.finding_id in all_meas and eval_cmp_op(c.op, all_meas[c.finding_id], c.value)
          if met:
            any_already_met = true
            break
        if not any_already_met:
          for c in rule.any_conditions:
            if c.op in {co_present, co_absent} and c.finding_idx >= 0:
              let f = kb.findings[c.finding_idx]
              if not f.derived_only and abs(fwd.finding_cf[c.finding_idx]) <= cf_cutoff:
                rule_blocker_bonus[c.finding_idx] = max(rule_blocker_bonus.getOrDefault(c.finding_idx, 0.0), 35.0 * rule.cf)
                discard rule_blocker_hyps.hasKeyOrPut(c.finding_idx, @[])
                rule_blocker_hyps[c.finding_idx].append_unique(hid)

    var cands: seq[tuple[score: float64, cost: int, fid, name: string, target_hyps: seq[string]]] = @[]
    for f_idx, f in kb.findings:
      if f.derived_only or f.cost > max_cost or abs(fwd.finding_cf[f_idx]) > cf_cutoff:
        continue
      if not f.requires.allIt(fwd.finding_cf[it] > cf_cutoff):
        continue
      var ev_sum, freq_sum = 0.0
      var t_names: seq[string] = @[]
      for h_idx in q_targets:
        if kb.hypotheses[h_idx].profile_mask.has_bit(int32(f_idx)):
          let pe = kb.hypotheses[h_idx].profile_lookup[int32(f_idx)]
          ev_sum += evoking_weights[pe.evoking]
          freq_sum += abs(freq_absent_penalties[pe.frequency])
          t_names.append_unique(kb.hypotheses[h_idx].id)
      let b_bonus = rule_blocker_bonus.getOrDefault(int32(f_idx), 0.0)
      if b_bonus > 0.0:
        for hid in rule_blocker_hyps.getOrDefault(int32(f_idx), @[]):
          t_names.append_unique(hid)
      if t_names.len == 0:
        continue
      let prof_util =
        if q_mode == "PURSUE": ev_sum
        elif q_mode == "RULE_OUT": freq_sum
        else: (ev_sum + freq_sum) * (if t_names.len < q_targets.len: discriminate_split_bonus else: discriminate_shared_scale)
      let util = prof_util + b_bonus
      cands.add((util / (1.0 + cost_penalty_slope * float64(f.cost - 1)), f.cost, f.id, f.name, t_names))

    if cands.len == 0 and rem_unexplained.len == 0:
      q_mode = "DONE"
    cands.sort(proc(a, b: tuple[score: float64, cost: int, fid, name: string, target_hyps: seq[string]]): int =
      result = cmp(b.score, a.score)
      if result != 0: return
      result = cmp(a.cost, b.cost)
      if result != 0: return
      result = cmp(a.fid, b.fid)
    )
    for i in 0 ..< min(max(0, top_k_questions), cands.len):
      let q = cands[i]
      next_q_arr.add(%*{
        "finding_id": q.fid,
        "name": q.name,
        "cost": q.cost,
        "utility": round(q.score, score_round_digits),
        "target_hypotheses": q.target_hyps,
      })

  var fired_arr = newJArray()
  var alerts_arr = newJArray()
  for fr in fwd.fired_rules:
    let rule = kb.rules[fr.rule_idx]
    var node = %*{
      "rule_id": rule.id,
      "name": rule.name,
      "premise_cf": round(fr.premise_cf, cf_round_digits),
      "effective_cf": round(fr.effective_cf, cf_round_digits),
      "hop": fr.hop,
      "alert_level": rule.alert_level,
      "recommendation": rule.recommendation,
      "rationale": rule.rationale,
      "matched_conditions": fr.matched_conditions,
    }
    if rule.citation.len > 0: node["citation"] = %rule.citation
    if rule.quote.len > 0: node["quote"] = %rule.quote
    let suppressed = rule.target_hyp_idx >= 0 and fr.effective_cf > cf_cutoff and fwd.hyp_rule_cf[rule.target_hyp_idx] <= cf_cutoff
    if suppressed: node["suppressed"] = %true
    fired_arr.add(node)
    if rule.alert_level != "none" and not suppressed:
      alerts_arr.add(node)

  var derived_arr = newJArray()
  for item in fwd.derived_findings:
    derived_arr.add(%*{
      "finding_id": kb.findings[item.idx].id,
      "name": kb.findings[item.idx].name,
      "cf": round(item.cf, cf_round_digits),
    })

  var comp_obj = newJObject()
  for k in sorted_keys(fwd.computed_values):
    comp_obj[k] = %round(fwd.computed_values[k], cf_round_digits)

  # missing numeric measurements + linked comorbidity screening
  var metric_map = initTable[string, int]()
  for i, cm in kb.computed_metrics:
    metric_map[cm.id] = i

  proc collect_meas_deps(name: string, out_meas, seen: var HashSet[string]) =
    if name in all_meas or name in seen:
      return
    seen.incl(name)
    if name in metric_map:
      let cm = kb.computed_metrics[metric_map[name]]
      for dep_name in cm.deps:
        collect_meas_deps(dep_name, out_meas, seen)
    elif name in kb.finding_index:
      let f_idx = kb.finding_index[name]
      if abs(fwd.finding_cf[f_idx]) <= cf_cutoff:
        for rule in kb.rules:
          if rule.derive_finding_idx == f_idx:
            for c in rule.conditions:
              if c.op in {co_gt, co_gte, co_lt, co_lte} or (c.op == co_present and c.finding_idx >= 0 and kb.findings[c.finding_idx].derived_only):
                collect_meas_deps(c.finding_id, out_meas, seen)
            for c in rule.any_conditions:
              if c.op in {co_gt, co_gte, co_lt, co_lte} or (c.op == co_present and c.finding_idx >= 0 and kb.findings[c.finding_idx].derived_only):
                collect_meas_deps(c.finding_id, out_meas, seen)
    else:
      out_meas.incl(name)
    seen.excl(name)

  var comorb_arr = newJArray()
  for tid in linked_comorb_hyps:
    let h = kb.hypotheses[tid]
    var c_missing = initHashSet[string]()
    for pe in h.profile:
      if abs(fwd.finding_cf[pe.finding_idx]) <= cf_cutoff:
        let f = kb.findings[pe.finding_idx]
        if f.derived_only:
          var seen = initHashSet[string]()
          collect_meas_deps(f.id, c_missing, seen)
        else:
          c_missing.incl(f.id)
    for rule in kb.rules:
      if rule.target_hyp_idx != tid or rule.cf <= cf_cutoff:
        continue
      for c in rule.conditions:
        if c.op in {co_gt, co_gte, co_lt, co_lte} or (c.op == co_present and c.finding_idx >= 0 and kb.findings[c.finding_idx].derived_only):
          var seen = initHashSet[string]()
          collect_meas_deps(c.finding_id, c_missing, seen)
        elif c.op in {co_present, co_absent} and c.finding_idx >= 0 and abs(fwd.finding_cf[c.finding_idx]) <= cf_cutoff:
          c_missing.incl(c.finding_id)
      for c in rule.any_conditions:
        if c.op in {co_gt, co_gte, co_lt, co_lte} or (c.op == co_present and c.finding_idx >= 0 and kb.findings[c.finding_idx].derived_only):
          var seen = initHashSet[string]()
          collect_meas_deps(c.finding_id, c_missing, seen)
        elif c.op in {co_present, co_absent} and c.finding_idx >= 0 and abs(fwd.finding_cf[c.finding_idx]) <= cf_cutoff:
          c_missing.incl(c.finding_id)
    comorb_arr.add(%*{
      "hypothesis_id": h.id,
      "name": h.name,
      "triggered_by": comorb_triggers[tid],
      "kind": comorb_kind[tid],
      "bonus": round(comorb_bonus[tid], score_round_digits),
      "missing_inputs": toSeq(c_missing).sorted(),
    })

  var rec_meas_arr = newJArray()
  var meas_targets: seq[int32] = @[]
  if live_ranked.len > 0 and rem_unexplained.len > 0:
    meas_targets.add(live_ranked[0].hyp_idx)
    for ci in last_competitors:
      if not hyp_falsified[ci] and meas_targets.len < max_question_targets:
        meas_targets.append_unique(ci)
    for s in live_ranked:
      if meas_targets.len >= max_meas_targets:
        break
      if kb.hypotheses[s.hyp_idx].critical and s.total_score >= live_ranked[0].total_score - cfg.competitor_score_window:
        meas_targets.append_unique(s.hyp_idx)
  for tid in linked_comorb_hyps:
    if meas_targets.len < max_meas_targets:
      meas_targets.append_unique(tid)

  if meas_targets.len > 0:
    var meas_score = initTable[string, float64]()
    var meas_hyps = initTable[string, HashSet[string]]()
    var meas_derived = initTable[string, HashSet[string]]()

    for h_idx in meas_targets:
      let h = kb.hypotheses[h_idx]
      var h_meas_weight = initTable[string, float64]()

      template record_deps(root_id: string, weight: float64) =
        var deps, seen = initHashSet[string]()
        collect_meas_deps(root_id, deps, seen)
        for meas_id in deps:
          h_meas_weight[meas_id] = max(h_meas_weight.getOrDefault(meas_id, 0.0), weight)
          meas_derived.incl_set(meas_id, root_id)

      for pe in h.profile:
        if pe.evoking >= min_meas_profile_evoking and abs(fwd.finding_cf[pe.finding_idx]) <= cf_cutoff:
          let f = kb.findings[pe.finding_idx]
          if f.derived_only:
            record_deps(f.id, evoking_weights[pe.evoking])
      for rule in kb.rules:
        if rule.target_hyp_idx != h_idx:
          continue
        let w = meas_rule_weight * abs(rule.cf)
        for c in rule.conditions:
          if c.op in {co_gt, co_gte, co_lt, co_lte} or (c.op == co_present and c.finding_idx >= 0 and kb.findings[c.finding_idx].derived_only):
            record_deps(c.finding_id, w)
        for c in rule.any_conditions:
          if c.op in {co_gt, co_gte, co_lt, co_lte} or (c.op == co_present and c.finding_idx >= 0 and kb.findings[c.finding_idx].derived_only):
            record_deps(c.finding_id, w)
      for meas_id, w in h_meas_weight.pairs:
        meas_score[meas_id] = meas_score.getOrDefault(meas_id, 0.0) + w
        meas_hyps.incl_set(meas_id, h.id)

    var meas_cands: seq[tuple[score: float64, mid: string]] = @[]
    for meas_id, sc in meas_score.pairs:
      meas_cands.add((sc, meas_id))
    meas_cands.sort(proc(a, b: tuple[score: float64, mid: string]): int =
      result = cmp(b.score, a.score)
      if result != 0: return
      result = cmp(a.mid, b.mid)
    )
    for i in 0 ..< min(max(0, top_k_questions), meas_cands.len):
      let mc = meas_cands[i]
      rec_meas_arr.add(%*{
        "measurement_id": mc.mid,
        "utility": round(mc.score, score_round_digits),
        "target_hypotheses": toSeq(meas_hyps[mc.mid]).sorted(),
        "via_derived": toSeq(meas_derived.getOrDefault(mc.mid, initHashSet[string]())).sorted(),
      })

  %*{
    "concluded_hypotheses": concluded_arr,
    "active_hypotheses": active_hyps_arr,
    "conclusion_diagnostics": diag_arr,
    "comorbidity_screening": comorb_arr,
    "questioning_mode": q_mode,
    "next_questions": next_q_arr,
    "recommended_measurements": rec_meas_arr,
    "derived_findings": derived_arr,
    "computed_metrics": comp_obj,
    "fired_rules": fired_arr,
    "max_hop": fwd.max_hop,
    "alerts": alerts_arr,
    "remaining_unexplained": rem_unexplained,
    "unknown_findings": fwd.unknown_findings,
  }

type
  BackwardMemo = Table[string, tuple[missing: seq[string], rel_depth: int]]

proc annotate_edge(node: var JsonNode, via_rule: string, rule_cf: float64) {.inline.} =
  if via_rule.len > 0:
    node["via_rule"] = %via_rule
  if rule_cf < 0.0:
    node["rule_out"] = %true
    node["rule_cf"] = %round(rule_cf, cf_round_digits)

proc backward_chain_goal(
    kb: HypothesisKB,
    goal_id: string,
    finding_cf: seq[float64],
    all_meas: Table[string, float64],
    visited: var HashSet[string],
    memo: var BackwardMemo,
    depth: int,
): JsonNode =
  if depth > max_backward_depth or goal_id in visited:
    return %*{"goal": goal_id, "status": "cycle_or_depth_limit", "missing_inputs": [], "max_depth": depth}
  visited.incl(goal_id)

  var missing = initHashSet[string]()
  var subgoals = newJArray()
  var goal_kind = "unknown"
  var max_depth = depth

  template expand_sub(child_id: string, via_rule: string = "", rule_cf: float64 = 0.0) =
    if child_id in memo:
      let cached = memo[child_id]
      var ref_node = %*{
        "goal": child_id,
        "goal_kind": "ref",
        "missing_inputs": cached.missing,
        "max_depth": depth + 1 + cached.rel_depth,
        "subgoals": [],
      }
      annotate_edge(ref_node, via_rule, rule_cf)
      subgoals.add(ref_node)
      max_depth = max(max_depth, depth + 1 + cached.rel_depth)
      for mi in cached.missing: missing.incl(mi)
    else:
      var sub = backward_chain_goal(kb, child_id, finding_cf, all_meas, visited, memo, depth + 1)
      annotate_edge(sub, via_rule, rule_cf)
      subgoals.add(sub)
      max_depth = max(max_depth, sub.getOrDefault("max_depth").getInt(depth + 1))
      for mi in sub["missing_inputs"].items: missing.incl(mi.getStr())

  template expand_one_cond(c: RuleCond, rule: ForwardRule, expanded: var HashSet[string]) =
    if c.finding_id notin expanded:
      if c.op == co_present and c.finding_idx >= 0 and abs(finding_cf[c.finding_idx]) <= cf_cutoff:
        expand_sub(c.finding_id, rule.id, rule.cf)
        expanded.incl(c.finding_id)
      elif c.op == co_absent and c.finding_idx >= 0 and abs(finding_cf[c.finding_idx]) <= cf_cutoff:
        missing.incl(c.finding_id)
        expanded.incl(c.finding_id)
        var ex_node = %*{
          "goal": c.finding_id,
          "goal_kind": "exclusion",
          "missing_inputs": [c.finding_id],
          "max_depth": depth + 1,
          "subgoals": [],
        }
        annotate_edge(ex_node, rule.id, rule.cf)
        subgoals.add(ex_node)
        max_depth = max(max_depth, depth + 1)
      elif c.op in {co_gt, co_gte, co_lt, co_lte} and c.finding_id notin all_meas:
        expand_sub(c.finding_id, rule.id, rule.cf)
        expanded.incl(c.finding_id)

  template expand_rule_conds(rule: ForwardRule, expanded: var HashSet[string]) =
    for c in rule.conditions:
      expand_one_cond(c, rule, expanded)
    if rule.any_conditions.len > 0:
      var any_met = false
      for c in rule.any_conditions:
        let ok =
          case c.op
          of co_present: c.finding_idx >= 0 and finding_cf[c.finding_idx] > cf_cutoff
          of co_absent: c.finding_idx >= 0 and finding_cf[c.finding_idx] < cf_reject
          of co_not_present: c.finding_idx >= 0 and finding_cf[c.finding_idx] <= cf_cutoff
          of co_gt, co_gte, co_lt, co_lte: c.finding_id in all_meas and eval_cmp_op(c.op, all_meas[c.finding_id], c.value)
        if ok:
          any_met = true
          break
      if not any_met:
        for c in rule.any_conditions:
          expand_one_cond(c, rule, expanded)

  if goal_id in kb.hyp_index:
    goal_kind = "hypothesis"
    let h_idx = kb.hyp_index[goal_id]
    var expanded = initHashSet[string]()
    for rule in kb.rules:
      if rule.target_hyp_idx == h_idx:
        expand_rule_conds(rule, expanded)
    for pe in kb.hypotheses[h_idx].profile:
      if pe.evoking >= min_backward_evoking and abs(finding_cf[pe.finding_idx]) <= cf_cutoff:
        let f = kb.findings[pe.finding_idx]
        if f.id notin expanded:
          if f.derived_only: expand_sub(f.id)
          else: missing.incl(f.id)
  elif goal_id in kb.finding_index:
    goal_kind = "finding"
    let f_idx = kb.finding_index[goal_id]
    if abs(finding_cf[f_idx]) <= cf_cutoff:
      var found_rule = false
      var expanded = initHashSet[string]()
      for rule in kb.rules:
        if rule.derive_finding_idx == f_idx:
          found_rule = true
          expand_rule_conds(rule, expanded)
      if not found_rule and not kb.findings[f_idx].derived_only:
        missing.incl(goal_id)
  else:
    var is_metric = false
    for cm in kb.computed_metrics:
      if cm.id == goal_id:
        goal_kind = "computed_metric"
        is_metric = true
        for dep_name in cm.deps:
          if dep_name notin all_meas: expand_sub(dep_name)
        break
    if not is_metric:
      goal_kind = "measurement"
      if goal_id notin all_meas:
        missing.incl(goal_id)

  visited.excl(goal_id)
  let sorted_missing = toSeq(missing).sorted()
  memo[goal_id] = (missing: sorted_missing, rel_depth: max(0, max_depth - depth))
  %*{
    "goal": goal_id,
    "goal_kind": goal_kind,
    "missing_inputs": sorted_missing,
    "max_depth": max_depth,
    "subgoals": subgoals,
  }

proc hypothesis_backward_chain_impl(kb: HypothesisKB, goal_id, case_json: string): JsonNode =
  let inp = parse_case_input(case_json)
  let fwd = run_hypothesis_forward(kb, inp)
  var all_meas = inp.measurements
  for k, v in fwd.computed_values.pairs:
    all_meas[k] = v
  var visited = initHashSet[string]()
  var memo = initTable[string, tuple[missing: seq[string], rel_depth: int]]()
  backward_chain_goal(kb, goal_id, fwd.finding_cf, all_meas, visited, memo, 0)

# alpha-indexed reactive + tms engine

type
  ReactiveCondKind = enum
    rc_present, rc_not_present, rc_ncc, rc_gt, rc_gte, rc_lt, rc_lte, rc_eq

  ReactiveCond = object
    kind: ReactiveCondKind
    key: string
    str_val: string
    num_val: float64
    ncc_keys: seq[string]

  ReactiveBind = object
    name: string
    expr: MathExpr
    deps: seq[string]

  ReactiveOutput = object
    name: string
    from_bind: string
    unit: string
    static_val: string

  ReactiveRule = object
    id: string
    name: string
    salience: int
    conditions: seq[ReactiveCond]
    any_conditions: seq[ReactiveCond]
    assert_facts: seq[tuple[key, val: string]]
    alerts: seq[string]
    outputs: seq[ReactiveOutput]
    supersedes: seq[string]
    supersedes_idxs: seq[int]
    citation: string
    quote: string

  TmsEvent = object
    rule_id: string
    event: string
    facts: seq[string]

  TmsSupport = object
    rule_idx: int
    salience: int
    val: string

  ReactiveSession = ref object
    rules: seq[ReactiveRule]
    superseded_by: seq[seq[int]]
    sup_rank: seq[int]
    binds: seq[ReactiveBind]
    fact_alpha: Table[string, seq[int]]
    meas_alpha: Table[string, seq[int]]
    bind_alpha: Table[string, seq[int]]
    user_facts: Table[string, string]
    derived_facts: Table[string, string]
    measurements: Table[string, float64]
    derived_meas: Table[string, float64]
    justifications: Table[string, seq[TmsSupport]]
    active_rules: HashSet[int]
    events: seq[TmsEvent]
    initialized: bool
    last_evaluated_rules: int
    last_propagation_steps: int

func parse_reactive_cond(node: JsonNode): ReactiveCond =
  let op = node.getOrDefault("op").getStr("present").toLowerAscii()
  case op
  of "present": ReactiveCond(kind: rc_present, key: node["key"].getStr(), str_val: node.getOrDefault("value").getStr(""))
  of "not_present", "absent", "neg": ReactiveCond(kind: rc_not_present, key: node["key"].getStr(), str_val: node.getOrDefault("value").getStr(""))
  of "ncc":
    var ks: seq[string] = @[]
    for item in node["keys"].items: ks.add(item.getStr())
    ReactiveCond(kind: rc_ncc, ncc_keys: ks)
  of "gt", ">": ReactiveCond(kind: rc_gt, key: node["key"].getStr(), num_val: get_finite_float(node["value"], "reactive.gt"))
  of "gte", ">=": ReactiveCond(kind: rc_gte, key: node["key"].getStr(), num_val: get_finite_float(node["value"], "reactive.gte"))
  of "lt", "<": ReactiveCond(kind: rc_lt, key: node["key"].getStr(), num_val: get_finite_float(node["value"], "reactive.lt"))
  of "lte", "<=": ReactiveCond(kind: rc_lte, key: node["key"].getStr(), num_val: get_finite_float(node["value"], "reactive.lte"))
  of "eq", "==": ReactiveCond(kind: rc_eq, key: node["key"].getStr(), str_val: node["value"].getStr())
  else: raise newException(ValueError, "unknown reactive condition op: " & op)

proc index_reactive_cond(sess: ReactiveSession, r_idx: int, c: ReactiveCond) =
  case c.kind
  of rc_present, rc_not_present, rc_eq:
    sess.fact_alpha.add_unique_key(c.key, r_idx)
  of rc_ncc:
    for k in c.ncc_keys:
      sess.fact_alpha.add_unique_key(k, r_idx)
  of rc_gt, rc_gte, rc_lt, rc_lte:
    sess.meas_alpha.add_unique_key(c.key, r_idx)

proc compile_reactive_session(spec_json: string): ReactiveSession =
  let root = parseJson(spec_json)
  if root.kind != JObject:
    raise newException(ValueError, "reactive spec must be a json object")

  result = ReactiveSession(
    fact_alpha: initTable[string, seq[int]](),
    meas_alpha: initTable[string, seq[int]](),
    bind_alpha: initTable[string, seq[int]](),
    user_facts: initTable[string, string](),
    derived_facts: initTable[string, string](),
    measurements: initTable[string, float64](),
    derived_meas: initTable[string, float64](),
    justifications: initTable[string, seq[TmsSupport]](),
    active_rules: initHashSet[int](),
  )

  var seen_binds = initHashSet[string]()
  if root.hasKey("binds"):
    for b in root["binds"].items:
      let b_idx = result.binds.len
      let bname = b["name"].getStr()
      if bname in seen_binds:
        raise newException(ValueError, "duplicate reactive bind name: " & bname)
      seen_binds.incl(bname)
      let expr = parse_math_expr(b, "op", "kind", "div", "reactive_bind." & bname)
      let deps = math_expr_deps(expr)
      for dep in deps:
        result.bind_alpha.add_unique_key(dep, b_idx)
      result.binds.add(ReactiveBind(name: bname, expr: expr, deps: deps))

  var seen_rules = initHashSet[string]()
  if root.hasKey("rules"):
    for r in root["rules"].items:
      let r_idx = result.rules.len
      let rid = r["id"].getStr()
      if rid in seen_rules:
        raise newException(ValueError, "duplicate reactive rule id: " & rid)
      seen_rules.incl(rid)

      var conds, any_conds: seq[ReactiveCond] = @[]
      if r.hasKey("conditions"):
        for c in r["conditions"].items:
          let rc = parse_reactive_cond(c)
          conds.add(rc)
          result.index_reactive_cond(r_idx, rc)
      if r.hasKey("any_conditions"):
        for c in r["any_conditions"].items:
          let rc = parse_reactive_cond(c)
          any_conds.add(rc)
          result.index_reactive_cond(r_idx, rc)
      if conds.len == 0 and any_conds.len == 0:
        raise newException(ValueError, "reactive rule '" & rid & "' must define at least one condition or any_condition")

      var asserts: seq[tuple[key, val: string]] = @[]
      if r.hasKey("assert_facts"):
        for a in r["assert_facts"].items:
          asserts.add(if a.kind == JString: (a.getStr(), "true") else: (a["key"].getStr(), a.getOrDefault("value").getStr("true")))

      var alerts: seq[string] = @[]
      if r.hasKey("alerts"):
        for al in r["alerts"].items: alerts.add(al.getStr())

      var outputs: seq[ReactiveOutput] = @[]
      if r.hasKey("outputs"):
        for o in r["outputs"].items:
          outputs.add(
            if o.kind == JString:
              ReactiveOutput(name: o.getStr(), static_val: "active")
            else:
              ReactiveOutput(
                name: o["name"].getStr(),
                from_bind: o.getOrDefault("from_bind").getStr(""),
                unit: o.getOrDefault("unit").getStr(""),
                static_val: (if not o.hasKey("value") or o["value"].kind == JNull: "" elif o["value"].kind == JString: o["value"].getStr() else: $o["value"]),
              )
          )

      var sups: seq[string] = @[]
      if r.hasKey("supersedes") and r["supersedes"].kind == JArray:
        for s in r["supersedes"].items: sups.add(s.getStr())

      let prov = parse_provenance(r)
      result.rules.add(ReactiveRule(
        id: rid,
        name: r.getOrDefault("name").getStr(rid),
        salience: r.getOrDefault("salience").getInt(0),
        conditions: conds,
        any_conditions: any_conds,
        assert_facts: asserts,
        alerts: alerts,
        outputs: outputs,
        supersedes: sups,
        supersedes_idxs: @[],
        citation: prov.citation,
        quote: prov.quote,
      ))

  # wire reactive supersedes DAG, reject ANY multi-node cycle, and compute topological sup_rank (superseder < superseded)
  var rule_id_to_idx = initTable[string, int]()
  for i, r in result.rules:
    rule_id_to_idx[r.id] = i
  let n_rules = result.rules.len
  result.superseded_by = newSeq[seq[int]](n_rules)
  var in_deg = newSeq[int](n_rules)
  for i in 0 ..< n_rules:
    for sid in result.rules[i].supersedes:
      if sid notin rule_id_to_idx:
        raise newException(ValueError, "reactive rule '" & result.rules[i].id & "' supersedes unknown rule '" & sid & "'")
      let tidx = rule_id_to_idx[sid]
      if tidx == i:
        raise newException(ValueError, "reactive rule '" & result.rules[i].id & "' cannot supersede itself")
      if tidx notin result.rules[i].supersedes_idxs:
        result.rules[i].supersedes_idxs.add(tidx)
        result.superseded_by[tidx].add(i)
        inc in_deg[tidx]

  # kahn topological sort: guarantees acyclicity and assigns sup_rank so superseders evaluate before superseded rules
  result.sup_rank = newSeq[int](n_rules)
  var topo_q: seq[int] = @[]
  for i in 0 ..< n_rules:
    if in_deg[i] == 0:
      topo_q.add(i)
  var visited_cnt = 0
  var q_head = 0
  while q_head < topo_q.len:
    let u = topo_q[q_head]
    inc q_head
    inc visited_cnt
    for v in result.rules[u].supersedes_idxs:
      result.sup_rank[v] = max(result.sup_rank[v], result.sup_rank[u] + 1)
      dec in_deg[v]
      if in_deg[v] == 0:
        topo_q.add(v)
  if visited_cnt != n_rules:
    var cyc_ids: seq[string] = @[]
    for i in 0 ..< n_rules:
      if in_deg[i] > 0:
        cyc_ids.add(result.rules[i].id)
    raise newException(ValueError, "cyclic reactive supersedes relation involving rules: " & cyc_ids.join(", "))

func has_fact(sess: ReactiveSession, key: string, expected_val: string = ""): bool {.inline.} =
  if key in sess.user_facts:
    return expected_val.len == 0 or sess.user_facts[key] == expected_val
  if key in sess.derived_facts:
    return expected_val.len == 0 or sess.derived_facts[key] == expected_val
  false

func get_meas(sess: ReactiveSession, key: string): tuple[ok: bool, val: float64] {.inline.} =
  if key in sess.measurements: return (true, sess.measurements[key])
  if key in sess.derived_meas: return (true, sess.derived_meas[key])
  (false, 0.0)

func eval_reactive_cond(sess: ReactiveSession, c: ReactiveCond): bool =
  case c.kind
  of rc_present, rc_eq: sess.has_fact(c.key, c.str_val)
  of rc_not_present: not sess.has_fact(c.key, c.str_val)
  of rc_ncc: not c.ncc_keys.allIt(sess.has_fact(it))
  of rc_gt: (let m = sess.get_meas(c.key); m.ok and m.val > c.num_val)
  of rc_gte: (let m = sess.get_meas(c.key); m.ok and m.val >= c.num_val)
  of rc_lt: (let m = sess.get_meas(c.key); m.ok and m.val < c.num_val)
  of rc_lte: (let m = sess.get_meas(c.key); m.ok and m.val <= c.num_val)

func eval_reactive_conditions(sess: ReactiveSession, rule: ReactiveRule): bool =
  rule.conditions.allIt(sess.eval_reactive_cond(it)) and
    (rule.any_conditions.len == 0 or rule.any_conditions.anyIt(sess.eval_reactive_cond(it)))

func is_rule_superseded(sess: ReactiveSession, r_idx: int): bool {.inline.} =
  for s_idx in sess.superseded_by[r_idx]:
    if s_idx in sess.active_rules:
      return true
  false

func eval_reactive_rule(sess: ReactiveSession, r_idx: int): bool =
  (not sess.is_rule_superseded(r_idx)) and sess.eval_reactive_conditions(sess.rules[r_idx])

proc recompute_binds(sess: ReactiveSession, dirty_meas: HashSet[string], dirty_rules: var HashSet[int]) =
  var queue = dirty_meas
  var guard = 0
  while queue.len > 0 and guard < max_bind_passes:
    inc guard
    var b_idxs: seq[int] = @[]
    for mk in queue:
      for bi in sess.bind_alpha.getOrDefault(mk, @[]):
        b_idxs.append_unique(bi)
    b_idxs.sort()
    queue.clear()

    for bi in b_idxs:
      let b = sess.binds[bi]
      let ev = eval_math_expr(b.expr, proc(name: string): tuple[ok: bool, val: float64, hop: int] =
        let m = sess.get_meas(name)
        (m.ok, m.val, 0)
      )
      if ev.ok:
        let changed = (b.name notin sess.derived_meas) or abs(sess.derived_meas[b.name] - ev.val) > div_eps
        sess.derived_meas[b.name] = ev.val
        if changed:
          queue.incl(b.name)
          for r_idx in sess.meas_alpha.getOrDefault(b.name, @[]): dirty_rules.incl(r_idx)
      elif b.name in sess.derived_meas:
        sess.derived_meas.del(b.name)
        queue.incl(b.name)
        for r_idx in sess.meas_alpha.getOrDefault(b.name, @[]): dirty_rules.incl(r_idx)

func pick_winning_support(supports: seq[TmsSupport]): TmsSupport =
  result = supports[0]
  for i in 1 ..< supports.len:
    let s = supports[i]
    if s.salience > result.salience or (s.salience == result.salience and s.rule_idx < result.rule_idx):
      result = s

proc add_tms_support(sess: ReactiveSession, key: string, r_idx, salience: int, val: string): bool =
  discard sess.justifications.hasKeyOrPut(key, @[])
  var found = false
  for i in 0 ..< sess.justifications[key].len:
    if sess.justifications[key][i].rule_idx == r_idx:
      sess.justifications[key][i].val = val
      sess.justifications[key][i].salience = salience
      found = true
      break
  if not found:
    sess.justifications[key].add(TmsSupport(rule_idx: r_idx, salience: salience, val: val))

  let winner = pick_winning_support(sess.justifications[key])
  let changed = (key notin sess.derived_facts) or (sess.derived_facts[key] != winner.val)
  sess.derived_facts[key] = winner.val
  changed

proc remove_tms_support(sess: ReactiveSession, key: string, r_idx: int): bool =
  if key notin sess.justifications:
    return false
  let kept = sess.justifications[key].filterIt(it.rule_idx != r_idx)
  if kept.len == 0:
    sess.justifications.del(key)
    if key in sess.derived_facts:
      sess.derived_facts.del(key)
      return true
    return false

  sess.justifications[key] = kept
  let winner = pick_winning_support(kept)
  if key notin sess.derived_facts or sess.derived_facts[key] != winner.val:
    sess.derived_facts[key] = winner.val
    return true
  false

proc propagate_reactive(sess: ReactiveSession, initial_dirty: HashSet[int]) =
  var dirty = initial_dirty
  var guard_steps = 0
  while dirty.len > 0 and guard_steps < max_tms_steps:
    inc guard_steps
    inc sess.last_propagation_steps
    var batch = toSeq(dirty)
    dirty.clear()
    batch.sort(proc(a, b: int): int =
      result = cmp(sess.sup_rank[a], sess.sup_rank[b])
      if result != 0: return
      result = cmp(sess.rules[b].salience, sess.rules[a].salience)
      if result != 0: return
      result = cmp(a, b)
    )

    for r_idx in batch:
      inc sess.last_evaluated_rules
      let rule = sess.rules[r_idx]
      let was_active = r_idx in sess.active_rules
      let is_active = sess.eval_reactive_rule(r_idx)

      if is_active and not was_active:
        sess.active_rules.incl(r_idx)
        var added_facts: seq[string] = @[]
        for af in rule.assert_facts:
          if sess.add_tms_support(af.key, r_idx, rule.salience, af.val):
            added_facts.add(af.key)
            for dep_idx in sess.fact_alpha.getOrDefault(af.key, @[]): dirty.incl(dep_idx)
        for sup_tgt in rule.supersedes_idxs:
          dirty.incl(sup_tgt)
        sess.events.add(TmsEvent(rule_id: rule.id, event: "activated", facts: added_facts))
      elif was_active and not is_active:
        sess.active_rules.excl(r_idx)
        var retracted_facts: seq[string] = @[]
        for af in rule.assert_facts:
          if sess.remove_tms_support(af.key, r_idx):
            if af.key notin sess.derived_facts:
              retracted_facts.add(af.key)
            for dep_idx in sess.fact_alpha.getOrDefault(af.key, @[]): dirty.incl(dep_idx)
        for sup_tgt in rule.supersedes_idxs:
          dirty.incl(sup_tgt)
        sess.events.add(TmsEvent(rule_id: rule.id, event: "retracted", facts: retracted_facts))

proc reset_reactive_session(sess: ReactiveSession) =
  sess.user_facts.clear()
  sess.derived_facts.clear()
  sess.measurements.clear()
  sess.derived_meas.clear()
  sess.justifications.clear()
  sess.active_rules.clear()
  sess.events.setLen(0)
  sess.initialized = false
  sess.last_evaluated_rules = 0
  sess.last_propagation_steps = 0

proc reactive_state_json_impl(sess: ReactiveSession): JsonNode =
  var fact_keys = initHashSet[string]()
  for k in sess.user_facts.keys: fact_keys.incl(k)
  for k in sess.derived_facts.keys: fact_keys.incl(k)

  var all_facts = newJObject()
  for k in toSeq(fact_keys).sorted():
    all_facts[k] = %(if k in sess.user_facts: sess.user_facts[k] else: sess.derived_facts[k])

  var derived_obj = newJObject()
  for k in sorted_keys(sess.derived_facts):
    derived_obj[k] = %sess.derived_facts[k]

  var derived_meas_obj = newJObject()
  for k in sorted_keys(sess.derived_meas):
    derived_meas_obj[k] = %round(sess.derived_meas[k], cf_round_digits)

  var active_ids: seq[string] = @[]
  var alert_set = initHashSet[string]()
  var outputs_map = initTable[string, JsonNode]()
  var output_conflicts = newJArray()
  var active_prov = newJObject()

  # resolve outputs in strict (salience DESC, rule_idx ASC) priority order
  var ordered_active = toSeq(sess.active_rules)
  ordered_active.sort(proc(a, b: int): int =
    result = cmp(sess.rules[b].salience, sess.rules[a].salience)
    if result != 0: return
    result = cmp(a, b)
  )

  for r_idx in ordered_active:
    let rule = sess.rules[r_idx]
    active_ids.add(rule.id)
    for al in rule.alerts: alert_set.incl(al)
    if rule.citation.len > 0 or rule.quote.len > 0:
      var pnode = newJObject()
      if rule.citation.len > 0: pnode["citation"] = %rule.citation
      if rule.quote.len > 0: pnode["quote"] = %rule.quote
      active_prov[rule.id] = pnode
    for out_item in rule.outputs:
      var cand_node: JsonNode = nil
      if out_item.from_bind.len > 0:
        let m = sess.get_meas(out_item.from_bind)
        if m.ok:
          cand_node = %*{"value": round(m.val, output_round_digits), "unit": out_item.unit, "rule_id": rule.id, "salience": rule.salience}
      else:
        cand_node = %*{"value": out_item.static_val, "unit": out_item.unit, "rule_id": rule.id, "salience": rule.salience}
      if cand_node != nil:
        if out_item.name notin outputs_map:
          outputs_map[out_item.name] = cand_node
        else:
          let winner = outputs_map[out_item.name]
          if winner["value"] != cand_node["value"]:
            output_conflicts.add(%*{
              "output": out_item.name,
              "winner_rule_id": winner["rule_id"],
              "winner_salience": winner["salience"],
              "winner_value": winner["value"],
              "overridden_rule_id": rule.id,
              "overridden_salience": rule.salience,
              "overridden_value": cand_node["value"],
              "same_salience": winner["salience"].getInt() == rule.salience,
            })
  active_ids.sort()

  var fact_conflicts = newJArray()
  for k in sorted_keys(sess.justifications):
    let sups = sess.justifications[k]
    if sups.len > 1:
      let winner = pick_winning_support(sups)
      for s in sups:
        if s.rule_idx != winner.rule_idx and s.val != winner.val:
          fact_conflicts.add(%*{
            "fact": k,
            "winner_rule_id": sess.rules[winner.rule_idx].id,
            "winner_salience": winner.salience,
            "winner_value": winner.val,
            "overridden_rule_id": sess.rules[s.rule_idx].id,
            "overridden_salience": s.salience,
            "overridden_value": s.val,
            "same_salience": winner.salience == s.salience,
          })

  var outputs_obj = newJObject()
  for k in sorted_keys(outputs_map):
    outputs_obj[k] = outputs_map[k]

  var ev_arr = newJArray()
  for ev in sess.events:
    ev_arr.add(%*{"rule_id": ev.rule_id, "event": ev.event, "facts": ev.facts})

  var suppressed_ids: seq[string] = @[]
  for r_idx, rule in sess.rules:
    if r_idx notin sess.active_rules and sess.is_rule_superseded(r_idx) and sess.eval_reactive_conditions(rule):
      suppressed_ids.add(rule.id)
  suppressed_ids.sort()

  %*{
    "facts": all_facts,
    "derived_facts": derived_obj,
    "derived_measurements": derived_meas_obj,
    "active_rules": active_ids,
    "suppressed_rules": suppressed_ids,
    "alerts": toSeq(alert_set).sorted(),
    "outputs": outputs_obj,
    "output_conflicts": output_conflicts,
    "fact_conflicts": fact_conflicts,
    "active_rule_provenance": active_prov,
    "tms_events": ev_arr,
    "alpha_stats": {
      "num_rules": sess.rules.len,
      "indexed_fact_keys": sess.fact_alpha.len,
      "indexed_meas_keys": sess.meas_alpha.len,
      "num_binds": sess.binds.len,
      "last_evaluated_rules": sess.last_evaluated_rules,
      "last_propagation_steps": sess.last_propagation_steps,
    },
  }

proc reactive_update_impl(
    sess: ReactiveSession,
    assert_json, retract_json, meas_json: string,
    retract_meas_json: string = "",
): JsonNode =
  sess.last_evaluated_rules = 0
  sess.last_propagation_steps = 0
  var dirty_rules = initHashSet[int]()
  var dirty_meas = initHashSet[string]()

  # initialize negation / ncc once
  if not sess.initialized:
    sess.initialized = true
    for r_idx in 0 ..< sess.rules.len:
      dirty_rules.incl(r_idx)

  if assert_json.len > 0:
    let a_node = parseJson(assert_json)
    if a_node.kind == JObject:
      for k, v in a_node.pairs:
        sess.user_facts[k] = if v.kind == JString: v.getStr() else: $v
        for r_idx in sess.fact_alpha.getOrDefault(k, @[]): dirty_rules.incl(r_idx)
    elif a_node.kind == JArray:
      for item in a_node.items:
        let k = item.getStr()
        sess.user_facts[k] = "true"
        for r_idx in sess.fact_alpha.getOrDefault(k, @[]): dirty_rules.incl(r_idx)

  if retract_json.len > 0:
    let r_node = parseJson(retract_json)
    if r_node.kind == JArray:
      for item in r_node.items:
        let k = item.getStr()
        if k in sess.user_facts:
          sess.user_facts.del(k)
          for r_idx in sess.fact_alpha.getOrDefault(k, @[]): dirty_rules.incl(r_idx)

  if meas_json.len > 0:
    let m_node = parseJson(meas_json)
    if m_node.kind == JObject:
      for k, v in m_node.pairs:
        sess.measurements[k] = get_finite_float(v, "reactive." & k)
        dirty_meas.incl(k)
        for r_idx in sess.meas_alpha.getOrDefault(k, @[]): dirty_rules.incl(r_idx)

  if retract_meas_json.len > 0:
    let rm_node = parseJson(retract_meas_json)
    if rm_node.kind == JArray:
      for item in rm_node.items:
        let k = item.getStr()
        if k in sess.measurements:
          sess.measurements.del(k)
          dirty_meas.incl(k)
          for r_idx in sess.meas_alpha.getOrDefault(k, @[]): dirty_rules.incl(r_idx)

  if dirty_meas.len > 0:
    sess.recompute_binds(dirty_meas, dirty_rules)

  sess.propagate_reactive(dirty_rules)
  reactive_state_json_impl(sess)

proc reactive_snapshot_impl(sess: ReactiveSession): JsonNode =
  var uf_obj = newJObject()
  for k in sorted_keys(sess.user_facts):
    uf_obj[k] = %sess.user_facts[k]

  var df_obj = newJObject()
  for k in sorted_keys(sess.derived_facts):
    df_obj[k] = %sess.derived_facts[k]

  var m_obj = newJObject()
  for k in sorted_keys(sess.measurements):
    m_obj[k] = %sess.measurements[k]

  var dm_obj = newJObject()
  for k in sorted_keys(sess.derived_meas):
    dm_obj[k] = %sess.derived_meas[k]

  var active_ids: seq[string] = @[]
  for r_idx in sess.active_rules:
    active_ids.add(sess.rules[r_idx].id)
  active_ids.sort()

  var just_obj = newJObject()
  for k in sorted_keys(sess.justifications):
    var s_arr = newJArray()
    for sup in sess.justifications[k]:
      s_arr.add(%*{
        "rule_id": sess.rules[sup.rule_idx].id,
        "salience": sup.salience,
        "value": sup.val,
      })
    just_obj[k] = s_arr

  var ev_arr = newJArray()
  for ev in sess.events:
    ev_arr.add(%*{"rule_id": ev.rule_id, "event": ev.event, "facts": ev.facts})

  %*{
    "schema_version": 1,
    "initialized": sess.initialized,
    "last_evaluated_rules": sess.last_evaluated_rules,
    "last_propagation_steps": sess.last_propagation_steps,
    "user_facts": uf_obj,
    "derived_facts": df_obj,
    "measurements": m_obj,
    "derived_measurements": dm_obj,
    "active_rules": active_ids,
    "justifications": just_obj,
    "tms_events": ev_arr,
  }

proc reactive_restore_impl(sess: ReactiveSession, snap_json: string, recompute: bool = false): JsonNode =
  let snap = parseJson(snap_json)
  if snap.kind != JObject:
    raise newException(ValueError, "reactive snapshot must be a json object")

  var rule_id_to_idx = initTable[string, int]()
  for i, r in sess.rules:
    rule_id_to_idx[r.id] = i

  if recompute:
    sess.reset_reactive_session()
    let a_str = if snap.hasKey("user_facts") and snap["user_facts"].kind == JObject: $snap["user_facts"] else: "{}"
    let m_str = if snap.hasKey("measurements") and snap["measurements"].kind == JObject: $snap["measurements"] else: "{}"
    return reactive_update_impl(sess, a_str, "", m_str)

  # validate all rule ids before mutating session so a bad snapshot never wipes a live session
  var restored_active = initHashSet[int]()
  if snap.hasKey("active_rules"):
    for item in snap["active_rules"].items:
      let rid = item.getStr()
      if rid notin rule_id_to_idx:
        raise newException(ValueError, "reactive snapshot references unknown rule_id '" & rid & "' (pass recompute=true to migrate)")
      restored_active.incl(rule_id_to_idx[rid])

  var restored_just = initTable[string, seq[TmsSupport]]()
  if snap.hasKey("justifications") and snap["justifications"].kind == JObject:
    for k, arr in snap["justifications"].pairs:
      var sups: seq[TmsSupport] = @[]
      for item in arr.items:
        let rid = item["rule_id"].getStr()
        if rid notin rule_id_to_idx:
          raise newException(ValueError, "reactive snapshot justification references unknown rule_id '" & rid & "' (pass recompute=true to migrate)")
        let r_idx = rule_id_to_idx[rid]
        sups.add(TmsSupport(
          rule_idx: r_idx,
          salience: item.getOrDefault("salience").getInt(sess.rules[r_idx].salience),
          val: item.getOrDefault("value").getStr("true"),
        ))
      if sups.len > 0:
        restored_just[k] = sups

  sess.reset_reactive_session()
  sess.initialized = snap.getOrDefault("initialized").getBool(true)
  sess.last_evaluated_rules = snap.getOrDefault("last_evaluated_rules").getInt(0)
  sess.last_propagation_steps = snap.getOrDefault("last_propagation_steps").getInt(0)
  if snap.hasKey("user_facts") and snap["user_facts"].kind == JObject:
    for k, v in snap["user_facts"].pairs:
      sess.user_facts[k] = if v.kind == JString: v.getStr() else: $v
  if snap.hasKey("derived_facts") and snap["derived_facts"].kind == JObject:
    for k, v in snap["derived_facts"].pairs:
      sess.derived_facts[k] = if v.kind == JString: v.getStr() else: $v
  if snap.hasKey("measurements") and snap["measurements"].kind == JObject:
    for k, v in snap["measurements"].pairs:
      sess.measurements[k] = get_finite_float(v, "snapshot.measurements." & k)
  if snap.hasKey("derived_measurements") and snap["derived_measurements"].kind == JObject:
    for k, v in snap["derived_measurements"].pairs:
      sess.derived_meas[k] = get_finite_float(v, "snapshot.derived_measurements." & k)

  sess.active_rules = restored_active
  sess.justifications = restored_just

  if snap.hasKey("tms_events") and snap["tms_events"].kind == JArray:
    for item in snap["tms_events"].items:
      var fks: seq[string] = @[]
      if item.hasKey("facts"):
        for f in item["facts"].items: fks.add(f.getStr())
      sess.events.add(TmsEvent(
        rule_id: item.getOrDefault("rule_id").getStr(""),
        event: item.getOrDefault("event").getStr(""),
        facts: fks,
      ))

  reactive_state_json_impl(sess)

# nimpy exports

when appType == "lib":
  const default_top_k_questions = 5
  var g_backward_kbs: seq[BackwardKB] = @[]
  var g_hypothesis_kbs: seq[HypothesisKB] = @[]
  var g_reactive_sessions: seq[ReactiveSession] = @[]

  proc check_handle[T](store: seq[T], handle: int, label: string) {.inline.} =
    if handle < 0 or handle >= store.len:
      raise newException(ValueError, "invalid " & label & " engine handle: " & $handle)

  proc create_backward_engine(kb_json: string): int {.exportpy.} =
    result = g_backward_kbs.len
    g_backward_kbs.add(compile_backward_kb(kb_json))

  proc reload_backward_engine(handle: int, kb_json: string): bool {.exportpy.} =
    check_handle(g_backward_kbs, handle, "backward")
    g_backward_kbs[handle] = compile_backward_kb(kb_json)
    true

  proc backward_consult_json(
      handle: int,
      facts_json: string = "{}",
      goals_json: string = "[]",
      interactive: bool = false,
  ): string {.exportpy.} =
    check_handle(g_backward_kbs, handle, "backward")
    $backward_consult_impl(g_backward_kbs[handle], facts_json, goals_json, interactive)

  proc create_hypothesis_engine(kb_json: string): int {.exportpy.} =
    result = g_hypothesis_kbs.len
    g_hypothesis_kbs.add(compile_hypothesis_kb(kb_json))

  proc reload_hypothesis_engine(handle: int, kb_json: string): bool {.exportpy.} =
    check_handle(g_hypothesis_kbs, handle, "hypothesis")
    g_hypothesis_kbs[handle] = compile_hypothesis_kb(kb_json)
    true

  proc hypothesis_stats_json(handle: int): string {.exportpy.} =
    check_handle(g_hypothesis_kbs, handle, "hypothesis")
    let kb = g_hypothesis_kbs[handle]
    $(%*{
      "name": kb.name,
      "version": kb.version,
      "num_findings": kb.findings.len,
      "num_hypotheses": kb.hypotheses.len,
      "num_rules": kb.rules.len,
      "num_computed_metrics": kb.computed_metrics.len,
      "bitset_words": kb.num_words,
    })

  proc hypothesis_infer_json(
      handle: int,
      case_json: string,
      config_json: string = "",
      top_k_questions: int = default_top_k_questions,
      max_cost: int = max_cost_tier,
  ): string {.exportpy.} =
    check_handle(g_hypothesis_kbs, handle, "hypothesis")
    $infer_hypothesis_impl(g_hypothesis_kbs[handle], case_json, config_json, top_k_questions, max_cost)

  proc hypothesis_backward_chain_json(
      handle: int,
      goal_id: string,
      case_json: string,
  ): string {.exportpy.} =
    check_handle(g_hypothesis_kbs, handle, "hypothesis")
    $hypothesis_backward_chain_impl(g_hypothesis_kbs[handle], goal_id, case_json)

  proc create_reactive_engine(spec_json: string): int {.exportpy.} =
    result = g_reactive_sessions.len
    g_reactive_sessions.add(compile_reactive_session(spec_json))

  proc reactive_reset(handle: int): bool {.exportpy.} =
    check_handle(g_reactive_sessions, handle, "reactive")
    g_reactive_sessions[handle].reset_reactive_session()
    true

  proc reactive_update_json(
      handle: int,
      assert_json: string = "",
      retract_json: string = "",
      meas_json: string = "",
      retract_meas_json: string = "",
  ): string {.exportpy.} =
    check_handle(g_reactive_sessions, handle, "reactive")
    $reactive_update_impl(g_reactive_sessions[handle], assert_json, retract_json, meas_json, retract_meas_json)

  proc reactive_state_json(handle: int): string {.exportpy.} =
    check_handle(g_reactive_sessions, handle, "reactive")
    $reactive_state_json_impl(g_reactive_sessions[handle])

  proc reactive_snapshot_json(handle: int): string {.exportpy.} =
    check_handle(g_reactive_sessions, handle, "reactive")
    $reactive_snapshot_impl(g_reactive_sessions[handle])

  proc reactive_restore_json(handle: int, state_json: string, recompute: bool = false): string {.exportpy.} =
    check_handle(g_reactive_sessions, handle, "reactive")
    $reactive_restore_impl(g_reactive_sessions[handle], state_json, recompute)

# self-tests

when isMainModule and appType != "lib":
  echo "running expert_engine.nim self-tests..."

  block test_backward_core:
    let kb = compile_backward_kb($(%*{
      "name": "mini_backward",
      "contexts": [{"name": "node", "goals": ["action"]}],
      "parameters": [
        {"name": "tier", "context": "node", "kind": "string", "ask_first": true},
        {"name": "mode", "context": "node", "kind": "string", "ask_first": true},
        {"name": "gate", "context": "node", "kind": "bool", "ask_first": false},
        {"name": "action", "context": "node", "kind": "string", "ask_first": false},
      ],
      "rules": [
        {"id": "R1", "cf": 0.8, "premises": [{"context": "node", "param": "mode", "op": "==", "value": "standby"}], "conclusions": [{"context": "node", "param": "gate", "value": true}]},
        {"id": "R2", "cf": 0.9, "premises": [{"context": "node", "param": "gate", "op": "==", "value": true}], "conclusions": [{"context": "node", "param": "action", "value": "drain"}]},
        {"id": "R3", "cf": 0.7, "premises": [{"context": "node", "param": "tier", "op": "==", "value": "edge"}, {"context": "node", "param": "mode", "op": "==", "value": "active"}], "conclusions": [{"context": "node", "param": "action", "value": "reroute"}]},
      ],
    }))

    let s1 = backward_consult_impl(kb, """{"node.mode":"active"}""", """["node.action"]""", interactive = true)
    assert s1["status"].getStr() == "needs_input"
    assert s1["next_question"]["key"].getStr() == "node.tier"
    assert s1["next_question"]["why_chain"][0]["rule_id"].getStr() == "R3"

    let s2 = backward_consult_impl(kb, """{"node.mode":"active","node.tier":"edge"}""", """["node.action"]""", interactive = true)
    assert s2["status"].getStr() == "concluded"
    assert s2["goal_findings"]["node.action"][0]["value"].getStr() == "reroute"
    assert abs(s2["goal_findings"]["node.action"][0]["cf"].getFloat() - 0.7) < 1e-4

  block test_hypothesis_core:
    let kb = compile_hypothesis_kb($(%*{
      "name": "mini_hypothesis",
      "findings": {
        "queue_saturation": {"import_level": 5, "cost": 3, "derived_only": true},
        "lock_contention": {"import_level": 5, "cost": 3, "implies": ["latency_spike"]},
        "latency_spike": {"import_level": 4, "cost": 2},
        "error_burst": {"import_level": 4, "cost": 3, "derived_only": true},
      },
      "computed_metrics": [
        {"id": "excess_util", "kind": "linear", "offset": -0.8, "terms": [{"var": "util_ratio", "coef": 1.0}]},
        {"id": "util_ratio", "kind": "ratio", "numerator": "active_conns", "denominator": "max_conns"},
      ],
      "hypotheses": {
        "pool_exhaustion": {
          "name": "Connection Pool Exhaustion",
          "critical": true,
          "profile": [
            {"finding_id": "queue_saturation", "evoking": 5, "frequency": 5},
            {"finding_id": "lock_contention", "evoking": 5, "frequency": 5},
            {"finding_id": "latency_spike", "evoking": 3, "frequency": 5},
            {"finding_id": "error_burst", "evoking": 4, "frequency": 5},
          ],
        }
      },
      "rules": [
        {"id": "r_sat", "conditions": [{"finding_id": "excess_util", "op": "gt", "value": 0.1}], "derive_finding": "queue_saturation", "cf": 1.0},
        {"id": "r_err", "conditions": [{"finding_id": "err_rate", "op": "gte", "value": 5.0}], "derive_finding": "error_burst", "cf": 1.0},
        {"id": "r_pool", "conditions": [{"finding_id": "queue_saturation", "op": "present"}, {"finding_id": "lock_contention", "op": "present"}, {"finding_id": "error_burst", "op": "present"}], "target_hypothesis_id": "pool_exhaustion", "cf": 0.92},
      ],
    }))

    let res = infer_hypothesis_impl(kb, """{"present":["lock_contention"],"measurements":{"active_conns":96,"max_conns":100,"err_rate":8.5}}""", "", 3, 5)
    assert res["concluded_hypotheses"].len == 1
    assert abs(res["computed_metrics"]["excess_util"].getFloat() - 0.16) < 1e-6
    assert res["derived_findings"].anyIt(it["finding_id"].getStr() == "latency_spike")

    let bc = hypothesis_backward_chain_impl(kb, "pool_exhaustion", """{"present":["lock_contention"],"measurements":{"err_rate":8.5}}""")
    let missing = bc["missing_inputs"].mapIt(it.getStr())
    assert "active_conns" in missing and "max_conns" in missing

  block test_reactive_tms:
    let sess = compile_reactive_session($(%*{
      "binds": [
        {"name": "load_ratio", "op": "div", "left": "rps", "right": "cap"},
        {"name": "target_cap", "op": "mul", "left": "load_ratio", "right": "scale"},
      ],
      "rules": [
        {"id": "r_load", "salience": 20, "conditions": [{"key": "target_cap", "op": "gte", "value": 9.0}], "assert_facts": ["flag:overload"], "outputs": [{"name": "throttle_pct", "from_bind": "target_cap", "unit": "%"}]},
        {"id": "r_primary", "salience": 10, "conditions": [{"key": "svc:api", "op": "present"}, {"key": "gate:freeze", "op": "not_present"}], "assert_facts": ["act:autoscale"]},
        {"id": "r_fallback", "salience": 10, "conditions": [{"key": "svc:api", "op": "present"}, {"key": "gate:freeze", "op": "present"}], "assert_facts": ["act:shed_load"]},
      ],
    }))

    discard reactive_update_impl(sess, """["unrelated:a"]""", "", "")
    let s_noop = reactive_update_impl(sess, """["unrelated:b"]""", "", "")
    assert s_noop["alpha_stats"]["last_evaluated_rules"].getInt() == 0

    let s1 = reactive_update_impl(sess, """["svc:api","act:autoscale"]""", "", """{"rps":120,"cap":80,"scale":10}""")
    assert s1["derived_facts"].hasKey("flag:overload") and s1["derived_facts"].hasKey("act:autoscale")
    assert abs(s1["outputs"]["throttle_pct"]["value"].getFloat() - 15.0) < 1e-3

    let s2 = reactive_update_impl(sess, "", """["act:autoscale"]""", "")
    assert s2["facts"].hasKey("act:autoscale") and s2["derived_facts"].hasKey("act:autoscale")

    let s3 = reactive_update_impl(sess, """["gate:freeze"]""", "", "")
    assert not s3["derived_facts"].hasKey("act:autoscale") and s3["derived_facts"].hasKey("act:shed_load")

    reset_reactive_session(sess)
    assert reactive_state_json_impl(sess)["active_rules"].len == 0

  block test_salience_nonlinear_and_strict_refs:
    # salience-ordered outputs + TMS derived facts + conflict reporting
    let r_sal = compile_reactive_session($(%*{
      "binds": [
        {"name": "capped_dose", "op": "min", "vars": ["raw_dose", 1000.0]},
        {"name": "qtc_bazett", "op": "div", "left": "qt_ms", "right": "sqrt_rr"},
        {"name": "sqrt_rr", "op": "sqrt", "var": "rr_sec"},
      ],
      "rules": [
        {"id": "HIGH_OVERRIDE", "salience": 50, "conditions": [{"key": "override", "op": "present"}], "assert_facts": [{"key": "tier", "value": "emergency"}], "outputs": [{"name": "plan", "value": "hold_drug"}]},
        {"id": "LOW_DEFAULT", "salience": 10, "conditions": [{"key": "base", "op": "present"}], "assert_facts": [{"key": "tier", "value": "routine"}], "outputs": [{"name": "plan", "value": "give_drug"}]},
      ],
    }))
    let st1 = reactive_update_impl(r_sal, """["base","override"]""", "", """{"raw_dose":1350.0,"qt_ms":420.0,"rr_sec":0.64}""")
    assert st1["outputs"]["plan"]["value"].getStr() == "hold_drug"
    assert st1["outputs"]["plan"]["salience"].getInt() == 50
    assert st1["derived_facts"]["tier"].getStr() == "emergency"
    assert st1["output_conflicts"].len == 1 and not st1["output_conflicts"][0]["same_salience"].getBool()
    assert abs(st1["derived_measurements"]["capped_dose"].getFloat() - 1000.0) < 1e-4
    assert abs(st1["derived_measurements"]["qtc_bazett"].getFloat() - 525.0) < 1e-3

    let st2 = reactive_update_impl(r_sal, "", """["override"]""", "")
    assert st2["outputs"]["plan"]["value"].getStr() == "give_drug"
    assert st2["derived_facts"]["tier"].getStr() == "routine"

    # strict reference check raises instead of silently dropping typo
    var caught = false
    try:
      discard compile_hypothesis_kb($(%*{
        "findings": {"a": {}},
        "hypotheses": {"h1": {"profile": [{"finding_id": "typo_finding", "evoking": 5, "frequency": 5}]}},
        "rules": [],
      }))
    except ValueError:
      caught = true
    assert caught

  block test_reactive_snapshot_restore:
    let spec_str = $(%*{
      "binds": [{"name": "dose", "op": "linear", "terms": [{"var": "wt", "coef": 0.1}]}],
      "rules": [
        {"id": "R_HOLD", "salience": 40, "conditions": [{"key": "dka", "op": "present"}, {"key": "k", "op": "lt", "value": 3.3}], "assert_facts": [{"key": "status", "value": "held"}], "alerts": ["hold_insulin"]},
        {"id": "R_GIVE", "salience": 10, "conditions": [{"key": "dka", "op": "present"}, {"key": "k", "op": "gte", "value": 3.3}], "assert_facts": [{"key": "status", "value": "active"}], "outputs": [{"name": "insulin", "from_bind": "dose", "unit": "u/hr"}]},
      ],
    })
    let s_orig = compile_reactive_session(spec_str)
    discard reactive_update_impl(s_orig, """["dka"]""", "", """{"wt":80.0,"k":3.1}""")
    let snap_str = $reactive_snapshot_impl(s_orig)

    let s_rest = compile_reactive_session(spec_str)
    let st_rest = reactive_restore_impl(s_rest, snap_str, recompute = false)
    assert st_rest["derived_facts"]["status"].getStr() == "held"
    assert st_rest["alerts"].len == 1 and st_rest["alerts"][0].getStr() == "hold_insulin"
    # unrelated fact touches 0 rules -> initialized flag & alpha indexing preserved
    let st_noop = reactive_update_impl(s_rest, """["unrelated"]""", "", "")
    assert st_noop["alpha_stats"]["last_evaluated_rules"].getInt() == 0
    # updating k >= 3.3 retracts R_HOLD via restored justifications and activates R_GIVE
    let st_rec = reactive_update_impl(s_rest, "", "", """{"k":3.6}""")
    assert st_rec["derived_facts"]["status"].getStr() == "active"
    assert abs(st_rec["outputs"]["insulin"]["value"].getFloat() - 8.0) < 1e-4
    # incremental measurement retraction clears dependent binds, outputs, and rules without reset
    let st_rm_wt = reactive_update_impl(s_rest, "", "", "", """["wt"]""")
    assert not st_rm_wt["derived_measurements"].hasKey("dose")
    assert not st_rm_wt["outputs"].hasKey("insulin")
    assert st_rm_wt["derived_facts"]["status"].getStr() == "active"
    let st_rm_k = reactive_update_impl(s_rest, "", "", "", """["k"]""")
    assert not st_rm_k["derived_facts"].hasKey("status")
    assert st_rm_k["active_rules"].len == 0
    # retracting unknown measurement touches 0 rules
    let st_rm_noop = reactive_update_impl(s_rest, "", "", "", """["unknown_lab"]""")
    assert st_rm_noop["alpha_stats"]["last_evaluated_rules"].getInt() == 0

  block test_not_present_suppressed_alerts_and_undetermined:
    let hkb = compile_hypothesis_kb($(%*{
      "name": "sim_core",
      "config": {"require_rule_to_conclude": true},
      "findings": {"a": {}, "blocker": {}, "override": {}},
      "hypotheses": {"h1": {"critical": true, "profile": [{"finding_id": "a", "evoking": 5, "frequency": 5}]}},
      "rules": [
        {"id": "R_H1", "conditions": [{"finding_id": "a", "op": "present"}, {"finding_id": "blocker", "op": "not_present"}], "target_hypothesis_id": "h1", "cf": 0.9, "conclude": true, "alert_level": "critical"},
        {"id": "R_CANCEL", "conditions": [{"finding_id": "override", "op": "present"}], "target_hypothesis_id": "h1", "cf": -0.98},
      ],
    }))
    let r_ok = infer_hypothesis_impl(hkb, """{"present":["a"]}""", "", 3, 5)
    assert r_ok["concluded_hypotheses"].len == 1 and r_ok["alerts"].len == 1
    let r_blk = infer_hypothesis_impl(hkb, """{"present":["a","blocker"]}""", "", 3, 5)
    assert r_blk["concluded_hypotheses"].len == 0 and r_blk["alerts"].len == 0
    let r_sup = infer_hypothesis_impl(hkb, """{"present":["a","override"]}""", "", 3, 5)
    assert r_sup["concluded_hypotheses"].len == 0 and r_sup["alerts"].len == 0
    assert r_sup["fired_rules"].anyIt(it["rule_id"].getStr() == "R_H1" and it.getOrDefault("suppressed").getBool(false))

    let bkb = compile_backward_kb($(%*{
      "name": "undetermined_check",
      "contexts": [{"name": "p", "goals": []}, {"name": "g", "goals": ["out"]}],
      "parameters": [{"context": "p", "name": "x", "kind": "bool", "ask_first": true}, {"context": "g", "name": "out", "kind": "string", "ask_first": false}],
      "rules": [{"id": "B1", "cf": 0.9, "premises": [{"context": "p", "param": "x", "op": "==", "value": true}], "conclusions": [{"context": "g", "param": "out", "value": "ok"}]}],
    }))
    let b_u = backward_consult_impl(bkb, """{"p.x":false}""", """["g.out"]""", interactive = true)
    assert b_u["status"].getStr() == "undetermined"

  block test_intercept_any_conditions_and_reactive_supersedes:
    let hkb = compile_hypothesis_kb($(%*{
      "name": "intercept_any_check",
      "findings": {"preg": {}},
      "computed_metrics": [
        {"id": "winters", "op": "linear", "intercept": 8.0, "terms": [{"var": "hco3", "coef": 1.5}]},
      ],
      "hypotheses": {"spe": {"conclude_threshold": 0.5}},
      "rules": [
        {
          "id": "R_SPE",
          "conditions": [{"finding_id": "preg", "op": "present"}],
          "any_conditions": [{"finding_id": "sbp", "op": "gte", "value": 160.0}, {"finding_id": "dbp", "op": "gte", "value": 110.0}],
          "target_hypothesis_id": "spe",
          "cf": 0.9,
        },
      ],
    }))
    let r_normo = infer_hypothesis_impl(hkb, """{"present":["preg"],"measurements":{"sbp":110,"dbp":70,"hco3":10}}""", "", 3, 5)
    assert r_normo["concluded_hypotheses"].len == 0
    assert abs(r_normo["computed_metrics"]["winters"].getFloat() - 23.0) < 1e-4
    let r_htn = infer_hypothesis_impl(hkb, """{"present":["preg"],"measurements":{"sbp":148,"dbp":114}}""", "", 3, 5)
    assert r_htn["concluded_hypotheses"].len == 1

    let rs = compile_reactive_session($(%*{
      "rules": [
        {"id": "R_HEP", "salience": 50, "conditions": [{"key": "pe", "op": "present"}], "assert_facts": ["on_heparin"], "alerts": ["GIVE_HEPARIN"], "outputs": [{"name": "tx", "value": "HEP"}]},
        {"id": "R_ICH", "salience": 100, "conditions": [{"key": "ich", "op": "present"}], "supersedes": ["R_HEP"], "alerts": ["NO_ANTICOAG"], "outputs": [{"name": "tx", "value": "IVC_FILTER"}]},
      ],
    }))
    let s1 = reactive_update_impl(rs, """["pe"]""", "", "")
    assert s1["alerts"].len == 1 and s1["alerts"][0].getStr() == "GIVE_HEPARIN"
    assert s1["derived_facts"].hasKey("on_heparin")
    let s2 = reactive_update_impl(rs, """["ich"]""", "", "")
    assert s2["alerts"].len == 1 and s2["alerts"][0].getStr() == "NO_ANTICOAG"
    assert s2["outputs"]["tx"]["value"].getStr() == "IVC_FILTER"
    assert not s2["derived_facts"].hasKey("on_heparin")
    assert s2["suppressed_rules"].len == 1 and s2["suppressed_rules"][0].getStr() == "R_HEP"
    let s3 = reactive_update_impl(rs, "", """["ich"]""", "")
    assert s3["alerts"].len == 1 and s3["alerts"][0].getStr() == "GIVE_HEPARIN"
    assert s3["derived_facts"].hasKey("on_heparin")

  echo "all expert_engine.nim self-tests passed!"
