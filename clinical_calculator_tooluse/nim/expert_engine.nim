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
  default_rule_out_evoking_weight = 0.35
  cost_penalty_slope = 0.35
  rule_cond_bonus = 45.0
  rule_any_cond_bonus = 35.0
  meas_rule_weight = 30.0

  score_round_digits = 2
  output_round_digits = 3
  cf_round_digits = 4

  evoking_weights: array[6, float64] = [0.0, 1.0, 4.0, 10.0, 20.0, 40.0]
  freq_absent_penalties: array[6, float64] = [0.0, -1.0, -4.0, -7.0, -15.0, -30.0]
  import_unexplained_penalties: array[6, float64] = [0.0, -2.0, -6.0, -14.0, -28.0, -46.0]

# helpers & bitset

func fail(msg: string) {.noReturn.} =
  raise newException(ValueError, msg)

func is_finite(x: float64): bool {.inline.} =
  classify(x) notin {fcNan, fcInf, fcNegInf}

func finite_or_raise(x: float64, label: string): float64 {.inline.} =
  if not is_finite(x):
    fail("non-finite numeric value for " & label)
  x

func get_finite_float(node: JsonNode, label: string): float64 {.inline.} =
  if node.kind notin {JInt, JFloat}:
    fail("expected numeric value for " & label)
  finite_or_raise(node.getFloat(), label)

func opt_float(node: JsonNode, key: string, default_val: float64, label: string): float64 {.inline.} =
  if node.hasKey(key) and node[key].kind != JNull:
    get_finite_float(node[key], label)
  else:
    default_val

func opt_first_float(node: JsonNode, keys: openArray[string], default_val: float64, label: string): float64 =
  for k in keys:
    if node.hasKey(k) and node[k].kind != JNull:
      return get_finite_float(node[k], label & "." & k)
  default_val

func first_non_null(node: JsonNode, keys: openArray[string]): tuple[found: bool, key: string, val: JsonNode] =
  for k in keys:
    if node.hasKey(k) and node[k].kind != JNull:
      return (true, k, node[k])
  (false, "", nil)

func opt_clamped_int(node: JsonNode, key: string, default_val, lo, hi: int): int {.inline.} =
  clamp(node.getOrDefault(key).getInt(default_val), lo, hi)

func json_as_str(node: JsonNode): string {.inline.} =
  result = if node.kind == JString: node.getStr() else: $node

func opt_str_seq(node: JsonNode, key: string): seq[string] =
  if node.hasKey(key) and node[key].kind == JArray:
    for item in node[key].items:
      result.add(item.getStr())

func opt_json_obj_str(node: JsonNode, key: string): string {.inline.} =
  result = if node.hasKey(key) and node[key].kind == JObject: $node[key] else: "{}"

func combine_cf*(cf1, cf2: float64): float64 {.inline.} =
  if not is_finite(cf1) or not is_finite(cf2):
    fail("non-finite certainty factor")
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
      if denom <= div_eps:
        0.0
      else:
        (cf1 + cf2) / denom
  clamp(combined, cf_min, cf_max)

func sorted_keys[V](tbl: Table[string, V]): seq[string] =
  result = newSeqOfCap[string](tbl.len)
  for k in tbl.keys:
    result.add(k)
  result.sort()

func append_unique[T](s: var seq[T], val: T) {.inline.} =
  if val notin s:
    s.add(val)

proc add_unique_key[K, V](tbl: var Table[K, seq[V]], key: K, val: V) {.inline.} =
  discard tbl.hasKeyOrPut(key, @[])
  tbl[key].append_unique(val)

proc incl_set(tbl: var Table[string, HashSet[string]], key, val: string) {.inline.} =
  discard tbl.hasKeyOrPut(key, initHashSet[string]())
  tbl[key].incl(val)

func tbl_to_json[V](tbl: Table[string, V]): JsonNode =
  result = newJObject()
  for k in sorted_keys(tbl):
    result[k] = %tbl[k]

func float_tbl_to_json(tbl: Table[string, float64], digits: int = -1): JsonNode =
  result = newJObject()
  for k in sorted_keys(tbl):
    result[k] = if digits >= 0: %round(tbl[k], digits) else: %tbl[k]

iterator keyed_items(node: JsonNode): tuple[id: string, val: JsonNode] =
  if node.kind == JObject:
    for k, v in node.pairs:
      yield (v.getOrDefault("id").getStr(k), v)
  elif node.kind == JArray:
    for v in node.items:
      yield (v["id"].getStr(), v)

type BitMask = seq[uint64]

func new_bit_mask(num_words: int): BitMask {.inline.} =
  newSeq[uint64](max(1, num_words))

func set_bit(mask: var openArray[uint64], idx: int32) {.inline.} =
  let word = idx shr word_shift
  mask[word] = mask[word] or (1'u64 shl (idx and word_mask))

func has_bit(mask: openArray[uint64], idx: int32): bool {.inline.} =
  let word = idx shr word_shift
  (mask[word] and (1'u64 shl (idx and word_mask))) != 0'u64

func subtract_in_place(a: var openArray[uint64], b: openArray[uint64]) {.inline.} =
  for i in 0 ..< a.len:
    a[i] = a[i] and (not b[i])

func is_empty(mask: openArray[uint64]): bool {.inline.} =
  mask.allIt(it == 0'u64)

func intersection_count(a, b: openArray[uint64]): int {.inline.} =
  for i in 0 ..< a.len:
    result += countSetBits(a[i] and b[i])

iterator set_bits(mask: openArray[uint64]): int32 =
  for w_idx, raw_word in mask:
    var w = raw_word
    while w != 0'u64:
      let bit = countTrailingZeroBits(w)
      yield int32((w_idx shl word_shift) or bit)
      w = w and (w - 1'u64)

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
    mo_linear, mo_add, mo_sub, mo_mul, mo_div, mo_pow, mo_min, mo_max, mo_clamp,
    mo_coalesce, mo_ln, mo_log10, mo_exp, mo_sqrt, mo_abs, mo_floor, mo_ceil, mo_round,
    mo_norm_cdf, mo_interp1d, mo_piecewise, mo_fact_agg
  MathExpr = object
    op: MathOp
    offset, scale, arg_offset: float64
    terms: seq[LinearTerm]
    operands: seq[ExprOperand]
    has_lo, has_hi: bool
    lo, hi: ExprOperand
    cases: seq[PiecewiseCase]
    knots: seq[tuple[x, y: float64]]
    agg_kind, fact_prefix: string
    has_default, omit_if_empty: bool
    default_val: float64

func parse_operand(node: JsonNode, label: string): ExprOperand =
  case node.kind
  of JInt, JFloat:
    ExprOperand(is_const: true, const_val: finite_or_raise(node.getFloat(), label))
  of JString:
    ExprOperand(is_const: false, var_name: node.getStr())
  of JObject:
    let field = first_non_null(node, ["const", "value", "var"])
    if not field.found:
      fail("invalid math operand for " & label)
    if field.key == "var":
      ExprOperand(is_const: false, var_name: field.val.getStr())
    else:
      ExprOperand(is_const: true, const_val: get_finite_float(field.val, label))
  else:
    fail("invalid math operand for " & label)

func parse_math_op(op_str, label: string): MathOp =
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
  of "coalesce": mo_coalesce
  of "ln", "log": mo_ln
  of "log10": mo_log10
  of "exp": mo_exp
  of "sqrt": mo_sqrt
  of "abs": mo_abs
  of "floor": mo_floor
  of "ceil": mo_ceil
  of "round": mo_round
  of "norm_cdf", "phi": mo_norm_cdf
  of "interp1d", "interp", "lookup_linear": mo_interp1d
  of "piecewise", "step": mo_piecewise
  of "fact_agg", "aggregate_facts": mo_fact_agg
  else:
    fail("unknown math op '" & op_str & "' in " & label)

func parse_piecewise_cmp(op_str, label: string): PiecewiseCmp =
  case op_str.toLowerAscii()
  of "lt", "<": pw_lt
  of "lte", "<=": pw_lte
  of "gt", ">": pw_gt
  of "gte", ">=": pw_gte
  of "eq", "==": pw_eq
  of "else", "default": pw_else
  else:
    fail("unknown piecewise op '" & op_str & "' in " & label)

func parse_req_operand(node: JsonNode, keys: openArray[string], label: string): ExprOperand =
  let field = first_non_null(node, keys)
  if not field.found:
    fail(label & " missing " & keys.join("/"))
  parse_operand(field.val, label & "." & field.key)

func parse_math_expr(node: JsonNode, primary_key, fallback_key, default_op, label: string): MathExpr =
  let op_str =
    if node.hasKey(primary_key) and node[primary_key].kind == JString:
      node[primary_key].getStr()
    elif node.hasKey(fallback_key) and node[fallback_key].kind == JString:
      node[fallback_key].getStr()
    else:
      default_op

  let op = parse_math_op(op_str, label)
  result = MathExpr(
    op: op,
    offset: opt_first_float(node, ["offset", "intercept", "bias", "const"], 0.0, label),
    scale: opt_float(node, "scale", 1.0, label & ".scale"),
    arg_offset: opt_float(node, "arg_offset", 0.0, label & ".arg_offset"),
  )

  template req(keys: openArray[string]): ExprOperand =
    parse_req_operand(node, keys, label)

  case op
  of mo_linear:
    if node.hasKey("terms"):
      for term in node["terms"].items:
        let vn = term["var"].getStr()
        let coef = opt_first_float(term, ["coef", "weight", "factor"], 1.0, label & "." & vn)
        result.terms.add(LinearTerm(var_name: vn, coef: coef))
    if result.terms.len == 0:
      fail(label & " linear expression missing 'terms'")
  of mo_div:
    result.operands = @[req(["numerator", "left"]), req(["denominator", "right"])]
  of mo_sub:
    result.operands = @[req(["left"]), req(["right"])]
  of mo_pow:
    result.operands = @[req(["base", "left"]), req(["exponent", "right"])]
  of mo_add, mo_mul, mo_min, mo_max, mo_coalesce:
    if node.hasKey("vars") and node["vars"].kind == JArray and node["vars"].len > 0:
      let vars_arr = node["vars"]
      for i in 0 ..< vars_arr.len:
        result.operands.add(parse_operand(vars_arr[i], label & ".vars[" & $i & "]"))
    elif node.hasKey("left") and node.hasKey("right"):
      result.operands = @[
        parse_operand(node["left"], label & ".left"),
        parse_operand(node["right"], label & ".right"),
      ]
    else:
      fail(label & " " & op_str & " missing 'vars' or ('left', 'right')")
  of mo_clamp:
    result.operands = @[req(["var", "arg", "input", "left"])]
    let lo_f = first_non_null(node, ["lo", "min"])
    if lo_f.found:
      result.has_lo = true
      result.lo = parse_operand(lo_f.val, label & "." & lo_f.key)
    let hi_f = first_non_null(node, ["hi", "max"])
    if hi_f.found:
      result.has_hi = true
      result.hi = parse_operand(hi_f.val, label & "." & hi_f.key)
    if not result.has_lo and not result.has_hi:
      fail(label & " clamp requires 'lo' or 'hi'")
  of mo_ln .. mo_norm_cdf:
    result.operands = @[req(["var", "arg", "input", "left"])]
  of mo_interp1d:
    result.operands = @[req(["var", "arg", "input", "left"])]
    if not node.hasKey("knots") or node["knots"].kind != JArray or node["knots"].len == 0:
      fail(label & " interp1d missing non-empty 'knots'")
    let knots_arr = node["knots"]
    for i in 0 ..< knots_arr.len:
      let pt = knots_arr[i]
      if pt.kind != JArray or pt.len < 2:
        fail(label & ".knots[" & $i & "] must be [x, y]")
      let kx = get_finite_float(pt[0], label & ".knots[" & $i & "][0]")
      let ky = get_finite_float(pt[1], label & ".knots[" & $i & "][1]")
      if i > 0 and kx <= result.knots[^1].x:
        fail(label & " interp1d knots must have strictly increasing x")
      result.knots.add((kx, ky))
  of mo_fact_agg:
    let pfx_node = node.getOrDefault("prefix")
    if pfx_node == nil or pfx_node.kind != JString or pfx_node.getStr().len == 0:
      fail(label & " fact_agg missing non-empty 'prefix'")
    result.fact_prefix = pfx_node.getStr()
    let agg_raw = node.getOrDefault("agg").getStr("sum").toLowerAscii()
    if agg_raw notin ["sum", "count", "max", "min"]:
      fail(label & " fact_agg unknown agg '" & agg_raw & "'")
    result.agg_kind = agg_raw
    if node.hasKey("default") and node["default"].kind != JNull:
      result.has_default = true
      result.default_val = get_finite_float(node["default"], label & ".default")
    result.omit_if_empty = node.getOrDefault("omit_if_empty").getBool(false)
  of mo_piecewise:
    result.operands = @[req(["var", "arg", "input", "left"])]
    if not node.hasKey("cases") or node["cases"].kind != JArray or node["cases"].len == 0:
      fail(label & " piecewise missing non-empty 'cases'")

    let cases_arr = node["cases"]
    for i in 0 ..< cases_arr.len:
      let c = cases_arr[i]
      let cl = label & ".cases[" & $i & "]"
      let cmp_op =
        if c.hasKey("op") and c["op"].kind == JString:
          parse_piecewise_cmp(c["op"].getStr(), cl)
        else:
          pw_else

      var threshold = 0.0
      if cmp_op != pw_else:
        let tf = first_non_null(c, ["threshold", "value"])
        if not tf.found:
          fail(cl & " missing 'value' or 'threshold'")
        threshold = get_finite_float(tf.val, cl & "." & tf.key)

      var res_keys = @["result", "then", "output"]
      if cmp_op == pw_else:
        res_keys.add(["default", "else"])
      let rf = first_non_null(c, res_keys)
      if not rf.found:
        fail(cl & " missing 'result'/'then'/'output'")
      let res_op = parse_operand(rf.val, cl & ".result")
      result.cases.add(PiecewiseCase(cmp: cmp_op, threshold: threshold, res_op: res_op))

    if node.hasKey("default") and node["default"].kind != JNull:
      let def_op = parse_operand(node["default"], label & ".default")
      result.cases.add(PiecewiseCase(cmp: pw_else, threshold: 0.0, res_op: def_op))

func math_expr_deps(expr: MathExpr): seq[string] =
  for term in expr.terms:
    result.append_unique(term.var_name)
  for opd in expr.operands:
    if not opd.is_const:
      result.append_unique(opd.var_name)
  if expr.has_lo and not expr.lo.is_const:
    result.append_unique(expr.lo.var_name)
  if expr.has_hi and not expr.hi.is_const:
    result.append_unique(expr.hi.var_name)
  for item in expr.cases:
    if not item.res_op.is_const:
      result.append_unique(item.res_op.var_name)

proc eval_math_expr(
  expr: MathExpr,
  lookup: proc(name: string): tuple[ok: bool, val: float64, hop: int] {.closure.},
): tuple[ok: bool, val: float64, dep_hop: int] =
  var dep_hop = 0

  proc resolve(opd: ExprOperand): tuple[ok: bool, val: float64] =
    if opd.is_const:
      return (true, opd.const_val)
    let found = lookup(opd.var_name)
    if found.ok:
      dep_hop = max(dep_hop, found.hop)
    (found.ok, found.val)

  template need(opd: ExprOperand): float64 =
    let item = resolve(opd)
    if not item.ok:
      return (false, 0.0, 0)
    item.val

  var val = 0.0
  case expr.op
  of mo_linear:
    if expr.terms.len == 0:
      return (false, 0.0, 0)
    var total = 0.0
    for term in expr.terms:
      let found = lookup(term.var_name)
      if not found.ok:
        return (false, 0.0, 0)
      total += term.coef * found.val
      dep_hop = max(dep_hop, found.hop)
    val = expr.scale * total + expr.offset
  of mo_add:
    val = expr.offset
    for opd in expr.operands:
      val += need(opd)
  of mo_mul:
    val = expr.scale
    for opd in expr.operands:
      val *= need(opd)
    val += expr.offset
  of mo_sub, mo_div, mo_pow:
    let a = need(expr.operands[0])
    let b = need(expr.operands[1])
    if expr.op == mo_sub:
      val = expr.scale * (a - b) + expr.offset
    elif expr.op == mo_div:
      if abs(b) <= div_eps:
        return (false, 0.0, 0)
      val = expr.scale * (a / b) + expr.offset
    else:
      let bad_neg = a < 0.0 and abs(b - round(b)) > div_eps
      if bad_neg or (a == 0.0 and b <= 0.0):
        return (false, 0.0, 0)
      val = expr.scale * pow(a, b) + expr.offset
  of mo_min, mo_max:
    var first = true
    for opd in expr.operands:
      let cur = need(opd)
      let better = if expr.op == mo_min: cur < val else: cur > val
      if first or better:
        val = cur
        first = false
  of mo_clamp:
    val = need(expr.operands[0])
    if expr.has_lo:
      val = max(val, need(expr.lo))
    if expr.has_hi:
      val = min(val, need(expr.hi))
  of mo_coalesce:
    var found = false
    for opd in expr.operands:
      let item = resolve(opd)
      if item.ok:
        val = expr.scale * item.val + expr.offset
        found = true
        break
    if not found:
      return (false, 0.0, 0)
  of mo_ln .. mo_norm_cdf:
    let x = need(expr.operands[0]) + expr.arg_offset
    if (expr.op in {mo_ln, mo_log10} and x <= 0.0) or (expr.op == mo_sqrt and x < 0.0):
      return (false, 0.0, 0)
    let mapped =
      case expr.op
      of mo_ln: ln(x)
      of mo_log10: log10(x)
      of mo_exp: exp(x)
      of mo_sqrt: sqrt(x)
      of mo_abs: abs(x)
      of mo_floor: floor(x)
      of mo_ceil: ceil(x)
      of mo_round: round(x)
      of mo_norm_cdf: 0.5 * (1.0 + erf(x / sqrt(2.0)))
      else:
        0.0
    val = expr.scale * mapped + expr.offset
  of mo_interp1d:
    let x = need(expr.operands[0]) + expr.arg_offset
    let ks = expr.knots
    let raw_y =
      if ks.len == 1 or x <= ks[0].x:
        ks[0].y
      elif x >= ks[^1].x:
        ks[^1].y
      else:
        var lo = 0
        var hi = ks.len - 1
        while hi - lo > 1:
          let mid = (lo + hi) shr 1
          if ks[mid].x <= x:
            lo = mid
          else:
            hi = mid
        let frac = (x - ks[lo].x) / (ks[hi].x - ks[lo].x)
        ks[lo].y + frac * (ks[hi].y - ks[lo].y)
    val = expr.scale * raw_y + expr.offset
  of mo_fact_agg:
    return (false, 0.0, 0)
  of mo_piecewise:
    let x = need(expr.operands[0])
    var matched = false
    for item in expr.cases:
      let hit =
        case item.cmp
        of pw_else: true
        of pw_lt: x < item.threshold
        of pw_lte: x <= item.threshold
        of pw_gt: x > item.threshold
        of pw_gte: x >= item.threshold
        of pw_eq: abs(x - item.threshold) <= div_eps
      if hit:
        val = need(item.res_op)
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
        let guideline = src.getOrDefault("guideline").getStr("")
        let section = src.getOrDefault("section").getStr("")
        if guideline.len > 0 and section.len > 0:
          result.citation = guideline & " " & section
        elif guideline.len > 0:
          result.citation = guideline
        else:
          result.citation = section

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
    name, context_name, question: string
    kind: ValKind
    ask_first, askable: bool
    cost: int
    valid_values: seq[string]
  ContextDef = object
    name: string
    initial_data, goals: seq[string]
  Premise = object
    context_name, param_name, op: string
    value: FactVal
    in_values: seq[FactVal]
  Conclusion = object
    context_name, param_name: string
    value: FactVal
  BackwardRule = object
    id, name, rationale, citation, quote: string
    premises: seq[Premise]
    conclusions: seq[Conclusion]
    cf: float64
  BackwardKB* = object
    name, version: string
    optimize_premise_order, stop_on_concluded_goal: bool
    contexts: seq[ContextDef]
    params: Table[string, ParamDef]
    rules: seq[BackwardRule]
    concluding_rules: Table[string, seq[int]]
  ValCF = object
    value: FactVal
    cf: float64
  PremiseTrace = object
    key, op: string
    cf: float64
  HowStep = object
    rule_id, rule_name, target_key, target_value, rationale, citation, quote: string
    premise_cf, rule_cf, effective_cf, combined_cf: float64
    hop: int
    premises: seq[PremiseTrace]
  WhyFrame = object
    goal_key, rule_id, rule_name: string
  PendingQuestion = object
    has_question: bool
    key, context_name, param_name, question, kind: string
    valid_values: seq[string]
    why_chain: seq[WhyFrame]
  BackwardSession = ref object
    kb: BackwardKB
    known_values: Table[string, seq[ValCF]]
    param_hops: Table[string, int]
    known_done, asked_unknown, applied_rules: HashSet[string]
    how_trace: seq[HowStep]
    tried_rules: HashSet[int]

func `==`(a, b: FactVal): bool =
  if a.kind == b.kind:
    case a.kind
    of vk_string: a.str_val == b.str_val
    of vk_int: a.int_val == b.int_val
    of vk_float: a.float_val == b.float_val
    of vk_bool: a.bool_val == b.bool_val
  elif a.kind == vk_int and b.kind == vk_float:
    float64(a.int_val) == b.float_val
  elif a.kind == vk_float and b.kind == vk_int:
    a.float_val == float64(b.int_val)
  else:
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
  of vk_bool: float64(ord(v.bool_val))
  of vk_string: finite_or_raise(parseFloat(v.str_val), "fact_val")

func is_numeric(v: FactVal): bool {.inline.} =
  v.kind in {vk_int, vk_float}

func param_key(ctx, param: string): string {.inline.} =
  ctx & "." & param

func param_kind_hint(kb: BackwardKB, key: string): Option[ValKind] {.inline.} =
  result = if key in kb.params: some(kb.params[key].kind) else: none(ValKind)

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
  else:
    vk_string

func val_kind_str(k: ValKind): string =
  ["string", "int", "float", "bool"][ord(k)]

func val_cf_array(vals: seq[ValCF], cutoff = -1.0): JsonNode =
  var ordered = vals
  ordered.sort(proc(a, b: ValCF): int =
    result = cmp(b.cf, a.cf))
  result = newJArray()
  for item in ordered:
    if cutoff < 0.0 or abs(item.cf) > cutoff:
      result.add(%*{"value": to_json_node(item.value), "cf": round(item.cf, cf_round_digits)})

func parse_fact_val(node: JsonNode, hint: Option[ValKind] = none(ValKind)): FactVal =
  case node.kind
  of JBool:
    FactVal(kind: vk_bool, bool_val: node.getBool())
  of JInt:
    if hint.isSome and hint.get == vk_float:
      FactVal(kind: vk_float, float_val: float64(node.getBiggestInt()))
    else:
      FactVal(kind: vk_int, int_val: int(node.getBiggestInt()))
  of JFloat:
    let f = finite_or_raise(node.getFloat(), "fact_float")
    if hint.isSome and hint.get == vk_int:
      FactVal(kind: vk_int, int_val: int(round(f)))
    else:
      FactVal(kind: vk_float, float_val: f)
  of JString:
    let s = node.getStr()
    if hint.isSome:
      case hint.get
      of vk_bool:
        let low = s.strip().toLowerAscii()
        if low in ["true", "1", "yes"]:
          return FactVal(kind: vk_bool, bool_val: true)
        if low in ["false", "0", "no"]:
          return FactVal(kind: vk_bool, bool_val: false)
        fail("invalid boolean string: " & s)
      of vk_int:
        return FactVal(kind: vk_int, int_val: parseInt(s.strip()))
      of vk_float:
        return FactVal(kind: vk_float, float_val: finite_or_raise(parseFloat(s.strip()), "fact_float"))
      of vk_string:
        return FactVal(kind: vk_string, str_val: s)
    FactVal(kind: vk_string, str_val: s)
  else:
    FactVal(kind: vk_string, str_val: $node)

proc compile_backward_kb*(kb_json: string): BackwardKB =
  let root = parseJson(kb_json)
  if root.kind != JObject:
    fail("backward kb must be a json object")

  result.name = root.getOrDefault("name").getStr("unnamed_backward_kb")
  result.version = root.getOrDefault("version").getStr("0.1.0")
  result.optimize_premise_order = root.getOrDefault("optimize_premise_order").getBool(false)
  result.stop_on_concluded_goal = root.getOrDefault("stop_on_concluded_goal").getBool(false)
  result.params = initTable[string, ParamDef]()
  result.concluding_rules = initTable[string, seq[int]]()

  if root.hasKey("contexts"):
    for ctx_node in root["contexts"].items:
      result.contexts.add(ContextDef(
        name: ctx_node["name"].getStr(),
        initial_data: opt_str_seq(ctx_node, "initial_data"),
        goals: opt_str_seq(ctx_node, "goals"),
      ))

  var explicit_askable, explicit_ask_first, explicit_question = initHashSet[string]()
  if root.hasKey("parameters"):
    for p in root["parameters"].items:
      let fallback_ctx = p.getOrDefault("context_name").getStr(default_context)
      let ctx = p.getOrDefault("context").getStr(fallback_ctx)
      let pname = p["name"].getStr()
      let key = param_key(ctx, pname)
      var valid_values: seq[string] = @[]
      if p.hasKey("valid"):
        for v in p["valid"].items:
          valid_values.add(json_as_str(v))

      if p.hasKey("ask_first"):
        explicit_ask_first.incl(key)
      if p.hasKey("askable"):
        explicit_askable.incl(key)
      if p.hasKey("question"):
        explicit_question.incl(key)

      let ask_first = p.getOrDefault("ask_first").getBool(false)
      let askable = if p.hasKey("askable"): p["askable"].getBool() else: ask_first or p.hasKey("question")
      result.params[key] = ParamDef(
        name: pname, context_name: ctx,
        kind: parse_val_kind(p.getOrDefault("kind").getStr("string")),
        ask_first: ask_first, askable: askable,
        cost: opt_clamped_int(p, "cost", default_param_cost, min_cost_tier, max_cost_tier),
        question: p.getOrDefault("question").getStr(fmt"What is {pname} for {ctx}?"),
        valid_values: valid_values,
      )

  let has_params = result.params.len > 0
  if has_params:
    for ctx in result.contexts:
      for pname in ctx.initial_data & ctx.goals:
        let key = param_key(ctx.name, pname)
        if key notin result.params:
          fail("context '" & ctx.name & "' references undeclared parameter '" & key & "'")

  proc check_valid_vals(
    params: Table[string, ParamDef], role, rule_id, key: string, vals: openArray[FactVal]
  ) =
    if key in params and params[key].valid_values.len > 0:
      let valids = params[key].valid_values
      for cv in vals:
        if $cv notin valids:
          fail(
            "backward rule " & rule_id & " " & role & " '" & key &
              "' value '" & $cv & "' not in valid values " & $valids
          )

  var seen_rules = initHashSet[string]()
  if root.hasKey("rules"):
    let rules_arr = root["rules"]
    for idx in 0 ..< rules_arr.len:
      let r = rules_arr[idx]
      let rule_id = if r.hasKey("id"): r["id"].getStr() else: "R-" & $r.getOrDefault("num").getInt(idx)
      if rule_id in seen_rules:
        fail("duplicate backward rule id: " & rule_id)
      seen_rules.incl(rule_id)

      let cf_val = opt_float(r, "cf", 1.0, rule_id & ".cf")
      if cf_val < cf_min or cf_val > cf_max:
        fail(rule_id & ".cf must be in [-1.0, 1.0], got " & $cf_val)

      let prov = parse_provenance(r)
      var rule_def = BackwardRule(
        id: rule_id, name: r.getOrDefault("name").getStr(rule_id), cf: cf_val,
        rationale: r.getOrDefault("rationale").getStr(""),
        citation: prov.citation, quote: prov.quote,
      )

      for prem in r["premises"].items:
        let ctx = prem.getOrDefault("context").getStr(default_context)
        let pname = prem["param"].getStr()
        let key = param_key(ctx, pname)
        if has_params and key notin result.params:
          fail("backward rule " & rule_id & " premise references undeclared parameter '" & key & "'")

        let hint = result.param_kind_hint(key)
        let op = prem.getOrDefault("op").getStr("==")
        if op notin [
            "==", "eq", "!=", "ne", ">", "gt", ">=", "gte", "<", "lt", "<=", "lte", "in", "not_in"
        ]:
          fail("unknown backward premise op: " & op)

        var in_vals: seq[FactVal] = @[]
        var val = FactVal(kind: vk_string, str_val: "")
        if op in ["in", "not_in"] and prem.hasKey("values"):
          for item in prem["values"].items:
            in_vals.add(parse_fact_val(item, hint))
        elif prem.hasKey("value"):
          if prem["value"].kind == JArray:
            for item in prem["value"].items:
              in_vals.add(parse_fact_val(item, hint))
          else:
            val = parse_fact_val(prem["value"], hint)

        if op in ["in", "not_in"] and in_vals.len == 0:
          fail(
            "backward rule " & rule_id & " premise '" & key &
              "' with op '" & op & "' requires non-empty values"
          )

        if op in ["in", "not_in"]:
          check_valid_vals(result.params, "premise", rule_id, key, in_vals)
        elif op in ["==", "eq", "!=", "ne"]:
          check_valid_vals(result.params, "premise", rule_id, key, [val])

        rule_def.premises.add(
          Premise(context_name: ctx, param_name: pname, op: op, value: val, in_values: in_vals)
        )

      let rule_idx = result.rules.len
      for concl in r["conclusions"].items:
        let ctx = concl.getOrDefault("context").getStr(default_context)
        let pname = concl["param"].getStr()
        let key = param_key(ctx, pname)
        if has_params and key notin result.params:
          fail("backward rule " & rule_id & " conclusion references undeclared parameter '" & key & "'")

        let cval = parse_fact_val(concl["value"], result.param_kind_hint(key))
        check_valid_vals(result.params, "conclusion", rule_id, key, [cval])
        rule_def.conclusions.add(Conclusion(context_name: ctx, param_name: pname, value: cval))
        result.concluding_rules.add_unique_key(key, rule_idx)

      result.rules.add(rule_def)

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
  of "in": prem.in_values.anyIt(lhs == it)
  of "not_in": not prem.in_values.anyIt(lhs == it)
  of ">", "gt", ">=", "gte", "<", "lt", "<=", "lte":
    if not (lhs.is_numeric and prem.value.is_numeric):
      return false
    let (a, b) = (lhs.as_float, prem.value.as_float)
    case prem.op
    of ">", "gt": a > b
    of ">=", "gte": a >= b
    of "<", "lt": a < b
    else:
      a <= b
  else:
    false

func eval_premise_cf(sess: BackwardSession, prem: Premise): tuple[known: bool, cf: float64] =
  let key = param_key(prem.context_name, prem.param_name)
  if key notin sess.known_values or sess.known_values[key].len == 0:
    return (false, 0.0)

  var matched, any_opposite = false
  var best_cf = cf_min
  var max_opposite = 0.0
  for item in sess.known_values[key]:
    if eval_premise_op(item.value, prem):
      matched = true
      best_cf = max(best_cf, item.cf)
    elif item.cf > cf_cutoff:
      any_opposite = true
      max_opposite = max(max_opposite, item.cf)

  if matched:
    (true, best_cf)
  elif any_opposite:
    (true, -max_opposite)
  else:
    (true, 0.0)

proc add_known_value(sess: BackwardSession, key: string, val: FactVal, cf: float64): float64 =
  discard sess.known_values.hasKeyOrPut(key, @[])
  for i in 0 ..< sess.known_values[key].len:
    if sess.known_values[key][i].value == val:
      sess.known_values[key][i].cf = combine_cf(sess.known_values[key][i].cf, cf)
      return sess.known_values[key][i].cf
  let clamped = clamp(finite_or_raise(cf, key & ".cf"), cf_min, cf_max)
  sess.known_values[key].add(ValCF(value: val, cf: clamped))
  clamped

func rule_matches_filter(rule: BackwardRule, key: string, filter_prem: Option[Premise]): bool =
  if filter_prem.isNone:
    return true
  let prem = filter_prem.get()
  if prem.op in ["==", "eq"]:
    return rule.conclusions.anyIt(
      param_key(it.context_name, it.param_name) == key and it.value == prem.value
    )
  if prem.op == "in":
    for concl in rule.conclusions:
      if param_key(concl.context_name, concl.param_name) == key and
          prem.in_values.anyIt(concl.value == it):
        return true
    return false
  true

func is_prem_exhausted(sess: BackwardSession, prem: Premise): bool =
  let prem_key = param_key(prem.context_name, prem.param_name)
  if prem_key in sess.known_done:
    return true
  if prem_key in sess.kb.params and sess.kb.params[prem_key].askable:
    return false
  let rule_idxs = sess.kb.concluding_rules.getOrDefault(prem_key, @[])
  let filter_prem = some(prem)
  not rule_idxs.anyIt(
    it notin sess.tried_rules and rule_matches_filter(sess.kb.rules[it], prem_key, filter_prem)
  )

func is_rule_rejected(sess: BackwardSession, rule: BackwardRule): bool =
  for prem in rule.premises:
    if sess.is_prem_exhausted(prem):
      let ev = sess.eval_premise_cf(prem)
      if (not ev.known) or ev.cf <= cf_cutoff:
        return true
  false

proc subtree_min_cost(
  sess: BackwardSession, key: string, filter_prem: Option[Premise], seen: var HashSet[string]
): tuple[cost, is_derived: int]

proc rule_min_cost(sess: BackwardSession, rule: BackwardRule, seen: var HashSet[string]): int =
  var min_cost = cost_inf
  var any_unknown = false
  for prem in rule.premises:
    let prem_key = param_key(prem.context_name, prem.param_name)
    if prem_key in sess.known_done or sess.is_prem_exhausted(prem):
      continue
    any_unknown = true
    min_cost = min(min_cost, sess.subtree_min_cost(prem_key, some(prem), seen).cost)
  result = if any_unknown: min_cost else: 0

proc subtree_min_cost(
  sess: BackwardSession, key: string, filter_prem: Option[Premise], seen: var HashSet[string]
): tuple[cost, is_derived: int] =
  if key in sess.known_done or (filter_prem.isSome and sess.is_prem_exhausted(filter_prem.get())):
    return (0, 0)
  if key in seen:
    return (cost_inf, 1)
  if key in sess.kb.params and sess.kb.params[key].ask_first:
    return (sess.kb.params[key].cost, 0)

  let rule_idxs = sess.kb.concluding_rules.getOrDefault(key, @[])
  if rule_idxs.len == 0:
    if key in sess.kb.params and sess.kb.params[key].askable:
      return (sess.kb.params[key].cost, 0)
    return (0, 1)

  seen.incl(key)
  var best_cost = cost_inf
  var any_live = false
  for rule_idx in rule_idxs:
    if rule_idx in sess.tried_rules:
      continue
    let rule = sess.kb.rules[rule_idx]
    if (not rule_matches_filter(rule, key, filter_prem)) or sess.is_rule_rejected(rule):
      continue
    any_live = true
    best_cost = min(best_cost, sess.rule_min_cost(rule, seen))
  seen.excl(key)

  if any_live:
    (best_cost, 1)
  elif key in sess.kb.params and sess.kb.params[key].askable:
    (sess.kb.params[key].cost, 0)
  else:
    (0, 1)

proc is_goal_unbeatable(sess: BackwardSession, key: string, remaining_rules: openArray[int]): bool =
  if key notin sess.known_values:
    return false

  var has_pos = false
  var top_val: FactVal
  var top_cf = -1.0
  for kv in sess.known_values[key]:
    if kv.cf > cf_cutoff and ((not has_pos) or kv.cf > top_cf):
      has_pos = true
      top_val = kv.value
      top_cf = kv.cf
  if not has_pos:
    return false

  var alt_max = initTable[string, float64]()
  for kv in sess.known_values[key]:
    if kv.value != top_val and kv.cf > 0.0:
      alt_max[$kv.value] = kv.cf

  for rule_idx in remaining_rules:
    if rule_idx in sess.tried_rules:
      continue
    let cand = sess.kb.rules[rule_idx]
    if cand.cf <= cf_cutoff or sess.is_rule_rejected(cand):
      continue
    for concl in cand.conclusions:
      if param_key(concl.context_name, concl.param_name) == key and concl.value != top_val:
        let val_key = $concl.value
        alt_max[val_key] = combine_cf(alt_max.getOrDefault(val_key, 0.0), cand.cf)

  for cf in alt_max.values:
    if cf > top_cf + cf_eps:
      return false
  true

proc find_out(
  sess: BackwardSession, key: string, interactive: bool, why_stack: var seq[WhyFrame],
  pending: var PendingQuestion, visiting: var HashSet[string],
  filter_prem: Option[Premise] = none(Premise),
)

proc try_ask_param(
  sess: BackwardSession, key: string, interactive: bool,
  why_stack: seq[WhyFrame], pending: var PendingQuestion,
): bool =
  if key in sess.known_values and sess.known_values[key].len > 0:
    return true
  if key in sess.asked_unknown or not interactive or
      key notin sess.kb.params or not sess.kb.params[key].askable:
    return false
  let p = sess.kb.params[key]
  pending = PendingQuestion(
    has_question: true, key: key, context_name: p.context_name, param_name: p.name,
    question: p.question, kind: val_kind_str(p.kind), valid_values: p.valid_values,
    why_chain: why_stack,
  )
  true

proc apply_concluding_rules(
  sess: BackwardSession, key: string, interactive: bool, why_stack: var seq[WhyFrame],
  pending: var PendingQuestion, visiting: var HashSet[string],
  filter_prem: Option[Premise] = none(Premise),
): bool =
  var rule_idxs = sess.kb.concluding_rules.getOrDefault(key, @[])
  if rule_idxs.len == 0:
    return false

  if sess.kb.optimize_premise_order and rule_idxs.len > 1:
    var rule_costs = newSeq[tuple[cost, orig: int]](rule_idxs.len)
    var seen = initHashSet[string]()
    for idx, rule_idx in rule_idxs:
      rule_costs[idx] = (sess.rule_min_cost(sess.kb.rules[rule_idx], seen), idx)
    var order = toSeq(0 ..< rule_idxs.len)
    order.sort(proc(a, b: int): int =
      result = cmp(rule_costs[a], rule_costs[b]))
    rule_idxs = order.mapIt(rule_idxs[it])

  var derived_any = false
  for pos, rule_idx in rule_idxs:
    if rule_idx in sess.tried_rules:
      continue
    let rule = sess.kb.rules[rule_idx]
    if rule.id in sess.applied_rules or rule.premises.len == 0:
      sess.tried_rules.incl(rule_idx)
      continue
    if not rule_matches_filter(rule, key, filter_prem):
      continue
    if sess.is_rule_rejected(rule):
      sess.tried_rules.incl(rule_idx)
      continue
    if sess.kb.stop_on_concluded_goal and
        sess.is_goal_unbeatable(key, rule_idxs.toOpenArray(pos, rule_idxs.high)):
      derived_any = true
      break

    var prem_cf = 1.0
    var max_prem_hop = 0
    var prem_traces: seq[PremiseTrace] = @[]
    var failed = false
    why_stack.add(WhyFrame(goal_key: key, rule_id: rule.id, rule_name: rule.name))

    var prem_order = toSeq(0 ..< rule.premises.len)
    if sess.kb.optimize_premise_order and prem_order.len > 1:
      var prem_costs = newSeq[tuple[cost, is_derived, orig: int]](rule.premises.len)
      var seen = initHashSet[string]()
      for idx, prem in rule.premises:
        let c = sess.subtree_min_cost(param_key(prem.context_name, prem.param_name), some(prem), seen)
        prem_costs[idx] = (c.cost, c.is_derived, idx)
      prem_order.sort(proc(a, b: int): int =
        result = cmp(prem_costs[a], prem_costs[b]))

    for prem_idx in prem_order:
      let prem = rule.premises[prem_idx]
      let prem_key = param_key(prem.context_name, prem.param_name)
      sess.find_out(prem_key, interactive, why_stack, pending, visiting, some(prem))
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
      max_prem_hop = max(max_prem_hop, sess.param_hops.getOrDefault(prem_key, 0))
      prem_traces.add(PremiseTrace(key: prem_key, op: prem.op, cf: ev.cf))

    discard why_stack.pop()
    sess.tried_rules.incl(rule_idx)
    if failed:
      continue
    let eff_cf = prem_cf * rule.cf
    if abs(eff_cf) <= cf_cutoff:
      continue

    let rule_hop = max_prem_hop + 1
    sess.applied_rules.incl(rule.id)
    for concl in rule.conclusions:
      let concl_key = param_key(concl.context_name, concl.param_name)
      let combined = sess.add_known_value(concl_key, concl.value, eff_cf)
      sess.param_hops[concl_key] = max(sess.param_hops.getOrDefault(concl_key, 0), rule_hop)
      sess.how_trace.add(HowStep(
        rule_id: rule.id, rule_name: rule.name, target_key: concl_key, target_value: $concl.value,
        premise_cf: prem_cf, rule_cf: rule.cf, effective_cf: eff_cf, combined_cf: combined,
        hop: rule_hop, premises: prem_traces, rationale: rule.rationale,
        citation: rule.citation, quote: rule.quote,
      ))
      derived_any = true

  derived_any

proc find_out(
  sess: BackwardSession, key: string, interactive: bool, why_stack: var seq[WhyFrame],
  pending: var PendingQuestion, visiting: var HashSet[string],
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
      resolved = sess.apply_concluding_rules(
        key, interactive, why_stack, pending, visiting, filter_prem
      )
  else:
    resolved = sess.apply_concluding_rules(
      key, interactive, why_stack, pending, visiting, filter_prem
    )
    if not pending.has_question and not resolved:
      resolved = sess.try_ask_param(key, interactive, why_stack, pending)

  visiting.excl(key)
  if not pending.has_question:
    let all_tried = sess.kb.concluding_rules.getOrDefault(key, @[]).allIt(it in sess.tried_rules)
    let can_finish = resolved or not interactive or not askable or key in sess.asked_unknown
    if (filter_prem.isNone or all_tried) and can_finish:
      sess.known_done.incl(key)

proc inspect_blocked_prem(
  sess: BackwardSession, prem: Premise, seen: var HashSet[string]
): tuple[hard_false: bool, missing: HashSet[string]] =
  result.missing = initHashSet[string]()
  let prem_key = param_key(prem.context_name, prem.param_name)
  let ev = sess.eval_premise_cf(prem)

  if ev.known and ev.cf > cf_cutoff:
    return (false, result.missing)
  if prem_key in sess.asked_unknown:
    result.missing.incl(prem_key)
    return (false, result.missing)

  let rule_idxs = sess.kb.concluding_rules.getOrDefault(prem_key, @[])
  if rule_idxs.len == 0:
    if ev.known and ev.cf <= cf_cutoff:
      return (true, result.missing)
    if prem_key in sess.kb.params and sess.kb.params[prem_key].askable:
      result.missing.incl(prem_key)
      return (false, result.missing)
    return (true, result.missing)
  if prem_key in seen:
    return (true, result.missing)

  seen.incl(prem_key)
  var any_unblocked = false
  let filter_prem = some(prem)
  for rule_idx in rule_idxs:
    let rule = sess.kb.rules[rule_idx]
    if not rule_matches_filter(rule, prem_key, filter_prem):
      continue
    var rule_hard_false = false
    var rule_missing = initHashSet[string]()
    for sub_prem in rule.premises:
      let sub = sess.inspect_blocked_prem(sub_prem, seen)
      if sub.hard_false:
        rule_hard_false = true
        break
      for m in sub.missing:
        rule_missing.incl(m)
    if not rule_hard_false:
      any_unblocked = true
      for m in rule_missing:
        result.missing.incl(m)

  seen.excl(prem_key)
  result.hard_false = not any_unblocked

proc backward_consult_impl*(kb: BackwardKB, facts_json, goals_json: string, interactive: bool): JsonNode =
  let sess = BackwardSession(
    kb: kb,
    known_values: initTable[string, seq[ValCF]](), param_hops: initTable[string, int](),
    known_done: initHashSet[string](), asked_unknown: initHashSet[string](),
    applied_rules: initHashSet[string](), tried_rules: initHashSet[int](),
  )

  if facts_json.len > 0:
    let facts_node = parseJson(facts_json)
    if facts_node.kind == JObject:
      for k, v in facts_node.pairs:
        if v.kind == JNull or (v.kind == JString and v.getStr().strip().toLowerAscii() == "unknown"):
          sess.asked_unknown.incl(k)
          sess.known_done.incl(k)
          continue
        let hint = kb.param_kind_hint(k)
        let (fact_val, cf) =
          if v.kind == JObject and v.hasKey("value"):
            (parse_fact_val(v["value"], hint), opt_float(v, "cf", 1.0, k & ".cf"))
          else:
            (parse_fact_val(v, hint), 1.0)
        discard sess.add_known_value(k, fact_val, cf)
        sess.known_done.incl(k)

  var goals: seq[string] = @[]
  if goals_json.len > 0:
    let goals_node = parseJson(goals_json)
    if goals_node.kind == JArray:
      for g in goals_node.items:
        goals.add(g.getStr())

  var why_stack: seq[WhyFrame] = @[]
  var pending = PendingQuestion(has_question: false)
  var visiting = initHashSet[string]()
  block search:
    if goals.len == 0:
      for ctx in kb.contexts:
        for pname in ctx.initial_data:
          sess.find_out(param_key(ctx.name, pname), interactive, why_stack, pending, visiting)
          if pending.has_question:
            break search
        for pname in ctx.goals:
          let goal_key = param_key(ctx.name, pname)
          goals.add(goal_key)
          sess.find_out(goal_key, interactive, why_stack, pending, visiting)
          if pending.has_question:
            break search
    else:
      for goal_key in goals:
        sess.find_out(goal_key, interactive, why_stack, pending, visiting)
        if pending.has_question:
          break search

  var findings_obj = newJObject()
  var all_known = newJObject()
  for goal_key in goals:
    findings_obj[goal_key] = val_cf_array(sess.known_values.getOrDefault(goal_key, @[]), cf_cutoff)
  for k in sorted_keys(sess.known_values):
    all_known[k] = val_cf_array(sess.known_values[k])

  var how_arr = newJArray()
  var max_hop = 0
  for step in sess.how_trace:
    max_hop = max(max_hop, step.hop)
    var prem_arr = newJArray()
    for pt in step.premises:
      prem_arr.add(%*{"key": pt.key, "op": pt.op, "cf": round(pt.cf, cf_round_digits)})
    var step_node = %*{
      "rule_id": step.rule_id, "rule_name": step.rule_name,
      "target": step.target_key, "value": step.target_value,
      "premise_cf": round(step.premise_cf, cf_round_digits),
      "rule_cf": round(step.rule_cf, cf_round_digits),
      "effective_cf": round(step.effective_cf, cf_round_digits),
      "combined_cf": round(step.combined_cf, cf_round_digits),
      "hop": step.hop, "premises": prem_arr, "rationale": step.rationale,
    }
    if step.citation.len > 0:
      step_node["citation"] = %step.citation
    if step.quote.len > 0:
      step_node["quote"] = %step.quote
    how_arr.add(step_node)

  var next_q = newJNull()
  if pending.has_question:
    var why_arr = newJArray()
    for wf in pending.why_chain:
      why_arr.add(%*{"goal": wf.goal_key, "rule_id": wf.rule_id, "rule_name": wf.rule_name})
    next_q = %*{
      "key": pending.key, "context": pending.context_name, "param": pending.param_name,
      "question": pending.question, "kind": pending.kind,
      "valid_values": pending.valid_values, "why_chain": why_arr,
    }

  var blocked = newJObject()
  if not pending.has_question:
    for goal_key in goals:
      if findings_obj[goal_key].len > 0:
        continue
      var blocked_arr = newJArray()
      for rule_idx in kb.concluding_rules.getOrDefault(goal_key, @[]):
        template rule: untyped = kb.rules[rule_idx]
        var rule_hard_false = false
        var blocked_prems: seq[string] = @[]
        var missing_set = initHashSet[string]()
        for prem in rule.premises:
          var seen_blocked = initHashSet[string]()
          let info = sess.inspect_blocked_prem(prem, seen_blocked)
          if info.hard_false:
            rule_hard_false = true
            break
          if info.missing.len > 0:
            blocked_prems.append_unique(param_key(prem.context_name, prem.param_name))
            for m in info.missing:
              missing_set.incl(m)
        if not rule_hard_false and missing_set.len > 0:
          var cand_val = ""
          for concl in rule.conclusions:
            if param_key(concl.context_name, concl.param_name) == goal_key:
              cand_val = $concl.value
              break
          blocked_arr.add(%*{
            "rule_id": rule.id, "rule_name": rule.name, "candidate_value": cand_val,
            "blocked_premises": blocked_prems, "missing_inputs": toSeq(missing_set).sorted(),
          })
      if blocked_arr.len > 0:
        blocked[goal_key] = blocked_arr

  let status =
    if pending.has_question:
      "needs_input"
    elif goals.anyIt(findings_obj[it].len > 0):
      "concluded"
    else:
      "undetermined"

  %*{
    "status": status, "next_question": next_q, "goal_findings": findings_obj,
    "blocked_goals": blocked, "known_values": all_known, "how_trace": how_arr,
    "rules_fired": sess.how_trace.len, "max_hop": max_hop,
  }

# bitset hypothesis engine

type
  CondOp = enum
    co_present, co_absent, co_not_present, co_gt, co_gte, co_lt, co_lte
  ComputedMetric = object
    id, name: string
    expr: MathExpr
    deps: seq[string]
  Finding = object
    id, name, category, evidence_group: string
    import_level, cost: int
    is_numeric, derived_only, predisposing: bool
    implies, implies_closure, implied_by, excludes, requires: seq[int32]
  ProfileEntry = object
    finding_idx: int32
    evoking, frequency: int
  HypothesisLink = object
    target_idx: int32
    kind: string
    bonus: float64
  Hypothesis = object
    id, name, category: string
    critical, require_rule: bool
    conclude_threshold: float64
    profile: seq[ProfileEntry]
    profile_mask: BitMask
    profile_lookup: Table[int32, ProfileEntry]
    links, reverse_links: seq[HypothesisLink]
    suggestions: seq[string]
  RuleCond = object
    finding_id: string
    finding_idx: int32
    op: CondOp
    value: float64
  ForwardRule = object
    id, name, evidence_group, alert_level, recommendation, rationale, citation, quote: string
    conditions, any_conditions: seq[RuleCond]
    min_match: int
    derive_finding_idx, target_hyp_idx: int32
    cf: float64
    conclude: bool
  InferConfig = object
    conclude_margin, min_positive_score, rule_score_scale: float64
    causal_bonus_causes, causal_bonus_predisposes: float64
    competitor_overlap_threshold, competitor_score_window: float64
    unexplained_penalty_scale, rule_conclude_cf, rule_out_evoking_weight: float64
    max_conclusions, max_active_hypotheses: int
    penalize_derived_unexplained, require_rule_to_conclude, deduplicate_subsumed_implies: bool
  QuestionMode = enum
    qm_done = "DONE"
    qm_pursue = "PURSUE"
    qm_rule_out = "RULE_OUT"
    qm_discriminate = "DISCRIMINATE"
  HypothesisKB* = object
    name, version: string
    num_words: int
    has_evidence_groups: bool
    default_config: InferConfig
    findings: seq[Finding]
    finding_index: Table[string, int32]
    hypotheses: seq[Hypothesis]
    hyp_index: Table[string, int32]
    computed_metrics: seq[ComputedMetric]
    rules: seq[ForwardRule]
    finding_to_hyps: seq[seq[int32]]
    hyp_to_rules: seq[seq[int32]]
  CaseInput = object
    present_ids, absent_ids: seq[string]
    present_cfs, measurements, ext_hyp_cfs: Table[string, float64]
  FiredRuleRec = object
    rule_idx: int32
    premise_cf, effective_cf: float64
    hop: int
    matched_conditions: seq[string]
  ForwardResult = object
    finding_cf, hyp_rule_cf: seq[float64]
    rule_confirmed_hyps: seq[bool]
    computed_values: Table[string, float64]
    fired_rules: seq[FiredRuleRec]
    derived_findings: seq[tuple[idx: int32, cf: float64]]
    initial_present: HashSet[int32]
    unknown_findings: seq[string]
    max_hop: int
  HypothesisScore = object
    hyp_idx: int32
    positive_score, negative_score, rule_score, causal_bonus, total_score, rule_cf: float64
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
  else:
    fail("unknown hypothesis condition operator: " & op_str)

func eval_cmp_op(op: CondOp, lhs, rhs: float64): bool {.inline.} =
  case op
  of co_gt: lhs > rhs
  of co_gte: lhs >= rhs
  of co_lt: lhs < rhs
  of co_lte: lhs <= rhs
  else:
    false

func is_cond_met(
  c: RuleCond, finding_cf: openArray[float64], all_meas: Table[string, float64]
): bool {.inline.} =
  case c.op
  of co_present:
    c.finding_idx >= 0 and finding_cf[c.finding_idx] > cf_cutoff
  of co_absent:
    c.finding_idx >= 0 and finding_cf[c.finding_idx] < cf_reject
  of co_not_present:
    c.finding_idx >= 0 and finding_cf[c.finding_idx] <= cf_cutoff
  of co_gt, co_gte, co_lt, co_lte:
    c.finding_id in all_meas and eval_cmp_op(c.op, all_meas[c.finding_id], c.value)

func is_cond_def_false(
  c: RuleCond, finding_cf: openArray[float64], all_meas: Table[string, float64]
): bool {.inline.} =
  case c.op
  of co_present:
    c.finding_idx >= 0 and finding_cf[c.finding_idx] < cf_reject
  of co_absent, co_not_present:
    c.finding_idx >= 0 and finding_cf[c.finding_idx] > cf_cutoff
  of co_gt, co_gte, co_lt, co_lte:
    c.finding_id in all_meas and not eval_cmp_op(c.op, all_meas[c.finding_id], c.value)

func is_rule_viable(
  rule: ForwardRule, finding_cf: openArray[float64], all_meas: Table[string, float64]
): bool =
  let needed = if rule.min_match > 0: rule.min_match else: rule.conditions.len
  var viable_count = 0
  for c in rule.conditions:
    if not is_cond_def_false(c, finding_cf, all_meas):
      inc viable_count
  let any_viable =
    rule.any_conditions.len == 0 or
    rule.any_conditions.anyIt(not is_cond_def_false(it, finding_cf, all_meas))
  viable_count >= needed and any_viable

func mask_to_ids(kb: HypothesisKB, mask: openArray[uint64]): seq[string] =
  for fi in mask.set_bits:
    result.add(kb.findings[fi].id)

proc apply_grouped_cf(
  target: var float64, groups: var Table[string, float64], group: string, cf: float64
) {.inline.} =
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

  let node = parseJson(case_json)
  if node.kind != JObject:
    fail("case input must be a json object")

  result.present_ids = opt_str_seq(node, "present")
  result.absent_ids = opt_str_seq(node, "absent")
  if node.hasKey("present_cfs"):
    for k, v in node["present_cfs"].pairs:
      result.present_cfs[k] = clamp(get_finite_float(v, "present_cfs." & k), cf_min, cf_max)
  if node.hasKey("measurements"):
    for k, v in node["measurements"].pairs:
      result.measurements[k] = get_finite_float(v, "measurements." & k)
  if node.hasKey("hypothesis_cfs"):
    for k, v in node["hypothesis_cfs"].pairs:
      result.ext_hyp_cfs[k] = clamp(get_finite_float(v, "hypothesis_cfs." & k), cf_min, cf_max)

func default_infer_config(): InferConfig =
  InferConfig(
    conclude_margin: default_conclude_margin, min_positive_score: default_min_positive_score,
    rule_score_scale: default_rule_score_scale, max_conclusions: default_max_conclusions,
    max_active_hypotheses: 0,
    causal_bonus_causes: default_bonus_causes, causal_bonus_predisposes: default_bonus_predisposes,
    competitor_overlap_threshold: default_overlap_threshold,
    competitor_score_window: default_competitor_window,
    penalize_derived_unexplained: false, unexplained_penalty_scale: 1.0,
    rule_conclude_cf: 0.0, rule_out_evoking_weight: default_rule_out_evoking_weight,
    require_rule_to_conclude: false, deduplicate_subsumed_implies: true,
  )

proc apply_infer_config_node(cfg: var InferConfig, c: JsonNode) =
  if c.kind != JObject:
    fail("infer config must be a json object")

  template read_f(field: untyped, key: string) =
    field = opt_float(c, key, field, key)

  read_f(cfg.conclude_margin, "conclude_margin")
  read_f(cfg.min_positive_score, "min_positive_score")
  read_f(cfg.rule_score_scale, "rule_score_scale")
  read_f(cfg.causal_bonus_causes, "causal_bonus_causes")
  read_f(cfg.causal_bonus_predisposes, "causal_bonus_predisposes")
  read_f(cfg.competitor_overlap_threshold, "competitor_overlap_threshold")
  read_f(cfg.competitor_score_window, "competitor_score_window")
  read_f(cfg.unexplained_penalty_scale, "unexplained_penalty_scale")
  read_f(cfg.rule_conclude_cf, "rule_conclude_cf")
  read_f(cfg.rule_out_evoking_weight, "rule_out_evoking_weight")

  cfg.competitor_overlap_threshold = clamp(cfg.competitor_overlap_threshold, 0.0, 1.0)
  cfg.competitor_score_window = max(0.0, cfg.competitor_score_window)
  cfg.unexplained_penalty_scale = max(0.0, cfg.unexplained_penalty_scale)
  cfg.rule_conclude_cf = clamp(cfg.rule_conclude_cf, 0.0, cf_max)
  cfg.rule_out_evoking_weight = max(0.0, cfg.rule_out_evoking_weight)
  if c.hasKey("max_conclusions"):
    cfg.max_conclusions = max(1, c["max_conclusions"].getInt())
  if c.hasKey("max_active_hypotheses"):
    cfg.max_active_hypotheses = max(0, c["max_active_hypotheses"].getInt())
  if c.hasKey("penalize_derived_unexplained"):
    cfg.penalize_derived_unexplained = c["penalize_derived_unexplained"].getBool()
  if c.hasKey("require_rule_to_conclude"):
    cfg.require_rule_to_conclude = c["require_rule_to_conclude"].getBool()
  if c.hasKey("deduplicate_subsumed_implies"):
    cfg.deduplicate_subsumed_implies = c["deduplicate_subsumed_implies"].getBool()

func parse_rule_conds(
  node: JsonNode, field, rule_id: string, finding_index: Table[string, int32]
): seq[RuleCond] =
  if not node.hasKey(field) or node[field].kind != JArray:
    return @[]
  for c in node[field].items:
    let fid = c["finding_id"].getStr()
    let op = parse_cond_op(c.getOrDefault("op").getStr("present"))
    if op in {co_present, co_absent, co_not_present} and fid notin finding_index:
      fail("hypothesis rule '" & rule_id & "' condition references unknown finding '" & fid & "'")

    let val =
      if op in {co_gt, co_gte, co_lt, co_lte}:
        if not c.hasKey("value") or c["value"].kind == JNull:
          fail("hypothesis rule '" & rule_id & "' numeric condition '" & fid & "' missing 'value'")
        get_finite_float(c["value"], rule_id & "." & fid)
      else:
        opt_float(c, "value", 0.0, rule_id & "." & fid)

    let finding_idx = if fid in finding_index: finding_index[fid] else: -1'i32
    result.add(RuleCond(finding_id: fid, finding_idx: finding_idx, op: op, value: val))

func opt_ref_idx(
  node: JsonNode, field, rule_id, target_kind: string, idx_map: Table[string, int32]
): int32 =
  if not node.hasKey(field) or node[field].kind != JString:
    return -1'i32
  let s = node[field].getStr()
  if s notin idx_map:
    fail(
      "hypothesis rule '" & rule_id & "' " & field &
        " references unknown " & target_kind & " '" & s & "'"
    )
  idx_map[s]

proc compile_hypothesis_kb*(kb_json: string): HypothesisKB =
  let root = parseJson(kb_json)
  if root.kind != JObject:
    fail("hypothesis kb must be a json object")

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
        fail("duplicate finding id: " & id)
      result.finding_index[id] = int32(result.findings.len)
      let imp = opt_clamped_int(v, "import_level", default_finding_import, min_cost_tier, max_cost_tier)
      let cost = opt_clamped_int(v, "cost", default_finding_cost, min_cost_tier, max_cost_tier)
      let ev_group = v.getOrDefault("evidence_group").getStr("")
      if ev_group.len > 0:
        result.has_evidence_groups = true
      result.findings.add(Finding(
        id: id, name: v.getOrDefault("name").getStr(id),
        category: v.getOrDefault("category").getStr("finding"),
        import_level: imp, cost: cost,
        is_numeric: v.getOrDefault("value_type").getStr("boolean") == "numeric",
        derived_only: v.getOrDefault("derived_only").getBool(false),
        predisposing: v.getOrDefault("predisposing").getBool(false),
        evidence_group: ev_group,
      ))
      finding_nodes.add(v)

  for f_idx, v in finding_nodes:
    let src_idx = int32(f_idx)
    let src_id = result.findings[f_idx].id
    for rel in ["implies", "excludes", "requires"]:
      if not v.hasKey(rel):
        continue
      for x in v[rel].items:
        let tid = x.getStr()
        if tid notin result.finding_index:
          fail("finding '" & src_id & "' " & rel & " unknown finding '" & tid & "'")
        let target_idx = result.finding_index[tid]
        if target_idx == src_idx:
          fail("finding '" & src_id & "' cannot " & rel & " itself")
        if rel == "implies":
          result.findings[f_idx].implies.append_unique(target_idx)
          result.findings[target_idx].implied_by.append_unique(src_idx)
        elif rel == "excludes":
          result.findings[f_idx].excludes.append_unique(target_idx)
          result.findings[target_idx].excludes.append_unique(src_idx)
        else:
          result.findings[f_idx].requires.append_unique(target_idx)

  result.num_words = max(1, (result.findings.len + word_mask) div word_bits)
  result.finding_to_hyps = newSeq[seq[int32]](result.findings.len)

  # precompute transitive implies closure per finding (cycle-safe, generational stamp, zero HashSet allocs)
  var visit_stamp = newSeq[uint32](result.findings.len)
  var visit_gen = 0'u32
  var stack: seq[int32] = @[]
  for f_idx in 0 ..< result.findings.len:
    if result.findings[f_idx].implies.len == 0:
      continue
    inc visit_gen
    visit_stamp[f_idx] = visit_gen
    stack.setLen(0)
    for anc in result.findings[f_idx].implies:
      stack.add(anc)
    while stack.len > 0:
      let anc = stack.pop()
      if visit_stamp[anc] != visit_gen:
        visit_stamp[anc] = visit_gen
        result.findings[f_idx].implies_closure.add(anc)
        for next_anc in result.findings[anc].implies:
          if visit_stamp[next_anc] != visit_gen:
            stack.add(next_anc)

  var seen_metrics = initHashSet[string]()
  if root.hasKey("computed_metrics"):
    for v in root["computed_metrics"].items:
      let mid = v["id"].getStr()
      if mid in seen_metrics:
        fail("duplicate computed_metric id: " & mid)
      seen_metrics.incl(mid)
      let expr = parse_math_expr(v, "kind", "op", "linear", "computed_metric." & mid)
      result.computed_metrics.add(ComputedMetric(
        id: mid, name: v.getOrDefault("name").getStr(mid), expr: expr, deps: math_expr_deps(expr),
      ))

  var hyp_nodes: seq[JsonNode] = @[]
  if root.hasKey("hypotheses"):
    for id, v in keyed_items(root["hypotheses"]):
      if id in result.hyp_index:
        fail("duplicate hypothesis id: " & id)
      result.hyp_index[id] = int32(result.hypotheses.len)
      result.hypotheses.add(Hypothesis(
        id: id, name: v.getOrDefault("name").getStr(id),
        category: v.getOrDefault("category").getStr("general"),
        critical: v.getOrDefault("critical").getBool(false),
        require_rule: v.getOrDefault("require_rule").getBool(false),
        conclude_threshold: v.getOrDefault("conclude_threshold").getFloat(0.0),
        profile_mask: new_bit_mask(result.num_words),
        profile_lookup: initTable[int32, ProfileEntry](),
        suggestions: opt_str_seq(v, "suggestions"),
      ))
      hyp_nodes.add(v)

  for h_idx, v in hyp_nodes:
    let hid = result.hypotheses[h_idx].id
    if v.hasKey("profile"):
      for p in v["profile"].items:
        let fid = p["finding_id"].getStr()
        if fid notin result.finding_index:
          fail("hypothesis '" & hid & "' profile references unknown finding '" & fid & "'")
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
      for link in v["links"].items:
        let tid = link["target_id"].getStr()
        if tid notin result.hyp_index:
          fail("hypothesis '" & hid & "' link references unknown target hypothesis '" & tid & "'")
        let target_idx = result.hyp_index[tid]
        if target_idx == int32(h_idx):
          fail("hypothesis '" & hid & "' cannot link to itself")
        let kind = link.getOrDefault("kind").getStr("predisposes")
        let def_bonus =
          case kind
          of "causes": default_bonus_causes
          of "predisposes": default_bonus_predisposes
          else:
            default_bonus_associated
        let bonus = opt_float(link, "bonus", def_bonus, tid & ".bonus")
        let rev_bonus = opt_float(
          link, "reverse_bonus", bonus * default_reverse_causal_scale, tid & ".reverse_bonus"
        )
        result.hypotheses[h_idx].links.add(
          HypothesisLink(target_idx: target_idx, kind: kind, bonus: bonus)
        )
        if rev_bonus > 0.0:
          result.hypotheses[target_idx].reverse_links.add(
            HypothesisLink(target_idx: int32(h_idx), kind: "caused_by_" & kind, bonus: rev_bonus)
          )

  var seen_rules = initHashSet[string]()
  result.hyp_to_rules = newSeq[seq[int32]](result.hypotheses.len)
  if root.hasKey("rules"):
    for r in root["rules"].items:
      let rule_id = r["id"].getStr()
      if rule_id in seen_rules:
        fail("duplicate hypothesis rule id: " & rule_id)
      seen_rules.incl(rule_id)

      let conds = parse_rule_conds(r, "conditions", rule_id, result.finding_index)
      let any_conds = parse_rule_conds(r, "any_conditions", rule_id, result.finding_index)
      if conds.len == 0 and any_conds.len == 0:
        fail("hypothesis rule '" & rule_id & "' must define at least one condition or any_condition")

      let derive_idx = opt_ref_idx(r, "derive_finding", rule_id, "finding", result.finding_index)
      let target_hyp_idx =
        opt_ref_idx(r, "target_hypothesis_id", rule_id, "hypothesis", result.hyp_index)
      let cf_val = opt_float(r, "cf", 0.0, rule_id & ".cf")
      if cf_val < cf_min or cf_val > cf_max:
        fail("hypothesis rule '" & rule_id & "' cf must be in [-1.0, 1.0], got " & $cf_val)

      let prov = parse_provenance(r)
      let r_idx = int32(result.rules.len)
      result.rules.add(ForwardRule(
        id: rule_id, name: r.getOrDefault("name").getStr(rule_id),
        conditions: conds, any_conditions: any_conds,
        min_match: max(0, r.getOrDefault("min_match").getInt(0)),
        derive_finding_idx: derive_idx, target_hyp_idx: target_hyp_idx, cf: cf_val,
        conclude: r.getOrDefault("conclude").getBool(false),
        evidence_group: r.getOrDefault("evidence_group").getStr(""),
        alert_level: r.getOrDefault("alert_level").getStr("none"),
        recommendation: r.getOrDefault("recommendation").getStr(""),
        rationale: r.getOrDefault("rationale").getStr(""),
        citation: prov.citation, quote: prov.quote,
      ))
      if target_hyp_idx >= 0:
        result.hyp_to_rules[target_hyp_idx].add(r_idx)

proc propagate_finding_relations(kb: HypothesisKB, finding_cf: var seq[float64]) =
  var queue: seq[int32] = @[]
  var in_queue = initHashSet[int32]()
  for f_idx in 0 ..< kb.findings.len:
    let cf = finding_cf[f_idx]
    if cf > cf_cutoff or cf < cf_reject:
      let fi = int32(f_idx)
      queue.add(fi)
      in_queue.incl(fi)

  var head = 0
  let max_pops = max(256, kb.findings.len * 4)
  while head < queue.len and head < max_pops:
    let fi = queue[head]
    inc head
    in_queue.excl(fi)
    let cf = finding_cf[fi]
    template f: untyped = kb.findings[fi]
    if cf > cf_cutoff:
      for imp in f.implies:
        if finding_cf[imp] < cf - cf_eps:
          finding_cf[imp] = cf
          if imp notin in_queue:
            queue.add(imp)
            in_queue.incl(imp)
      for exc in f.excludes:
        if finding_cf[exc] <= cf_cutoff and finding_cf[exc] > -cf + cf_eps:
          finding_cf[exc] = -cf
          if exc notin in_queue:
            queue.add(exc)
            in_queue.incl(exc)
    elif cf < cf_reject:
      for sub in f.implied_by:
        if finding_cf[sub] <= cf_cutoff and finding_cf[sub] > cf + cf_eps:
          finding_cf[sub] = cf
          if sub notin in_queue:
            queue.add(sub)
            in_queue.incl(sub)

proc run_hypothesis_forward(kb: HypothesisKB, inp: CaseInput): ForwardResult =
  let num_findings = kb.findings.len
  let num_hyps = kb.hypotheses.len
  result.finding_cf = newSeq[float64](num_findings)
  result.hyp_rule_cf = newSeq[float64](num_hyps)
  result.rule_confirmed_hyps = newSeq[bool](num_hyps)
  result.computed_values = initTable[string, float64]()

  var all_meas = inp.measurements
  var metric_hop = initTable[string, int]()
  var computed_set = initHashSet[string]()
  for _ in 0 ..< max(1, kb.computed_metrics.len):
    var changed = false
    for cm in kb.computed_metrics:
      if cm.id in computed_set:
        continue
      let ev = eval_math_expr(cm.expr, proc(n: string): tuple[ok: bool, val: float64, hop: int] =
        if n in all_meas:
          (true, all_meas[n], metric_hop.getOrDefault(n, 0))
        else:
          (false, 0.0, 0))
      if ev.ok:
        result.computed_values[cm.id] = ev.val
        all_meas[cm.id] = ev.val
        metric_hop[cm.id] = ev.dep_hop + 1
        computed_set.incl(cm.id)
        changed = true
    if not changed:
      break

  var init_present = initHashSet[int32]()
  for pid in inp.present_ids:
    if pid in kb.finding_index:
      let idx = kb.finding_index[pid]
      result.finding_cf[idx] = 1.0
      init_present.incl(idx)
    else:
      result.unknown_findings.add(pid)
  for pid, cf in inp.present_cfs.pairs:
    if pid in kb.finding_index:
      let idx = kb.finding_index[pid]
      result.finding_cf[idx] = clamp(cf, cf_min, cf_max)
      if cf > cf_cutoff:
        init_present.incl(idx)
  for aid in inp.absent_ids:
    if aid in kb.finding_index:
      let idx = kb.finding_index[aid]
      if result.finding_cf[idx] <= cf_cutoff:
        result.finding_cf[idx] = -1.0
  for hid, cf in inp.ext_hyp_cfs.pairs:
    if hid in kb.hyp_index:
      let h_idx = kb.hyp_index[hid]
      result.hyp_rule_cf[h_idx] = combine_cf(result.hyp_rule_cf[h_idx], cf)

  result.initial_present = init_present
  propagate_finding_relations(kb, result.finding_cf)

  let base_finding_cf = result.finding_cf
  let base_hyp_cf = result.hyp_rule_cf
  var finding_hop = newSeq[int](num_findings)
  var rule_fired = newSeq[bool](kb.rules.len)
  var rule_prem_cf, rule_eff_cf = newSeq[float64](kb.rules.len)
  var rule_hop = newSeq[int](kb.rules.len)
  var rule_matched = newSeq[seq[string]](kb.rules.len)
  var fired_order: seq[int32] = @[]

  proc eval_cond(
    c: RuleCond, f_cfs: openArray[float64], f_hops: openArray[int]
  ): tuple[ok: bool, cf: float64, hop: int] =
    case c.op
    of co_present:
      if c.finding_idx >= 0 and f_cfs[c.finding_idx] > cf_cutoff:
        return (true, f_cfs[c.finding_idx], f_hops[c.finding_idx])
    of co_absent:
      if c.finding_idx >= 0 and f_cfs[c.finding_idx] < cf_reject:
        return (true, abs(f_cfs[c.finding_idx]), f_hops[c.finding_idx])
    of co_not_present:
      if c.finding_idx >= 0 and f_cfs[c.finding_idx] <= cf_cutoff:
        return (true, 1.0, 0)
    of co_gt, co_gte, co_lt, co_lte:
      if c.finding_id in all_meas and eval_cmp_op(c.op, all_meas[c.finding_id], c.value):
        return (true, 1.0, metric_hop.getOrDefault(c.finding_id, 0))
    (false, 0.0, 0)

  for _ in 0 ..< max_forward_passes:
    var changed = false
    for rule_idx in 0 ..< kb.rules.len:
      template rule: untyped = kb.rules[rule_idx]
      if rule.conditions.len == 0 and rule.any_conditions.len == 0:
        continue

      var matched_cfs: seq[float64] = @[]
      var matched_labels: seq[string] = @[]
      var max_hop = 0
      let need_all = rule.min_match <= 0
      var all_ok = true
      for c in rule.conditions:
        let ev = eval_cond(c, result.finding_cf, finding_hop)
        if ev.ok:
          matched_cfs.add(ev.cf)
          matched_labels.add(c.finding_id)
          max_hop = max(max_hop, ev.hop)
        elif need_all:
          all_ok = false
          break

      var any_ok = rule.any_conditions.len == 0
      var best_any_cf = 0.0
      var best_any_hop = 0
      var best_any_label = ""
      if all_ok and rule.any_conditions.len > 0:
        for c in rule.any_conditions:
          let ev = eval_cond(c, result.finding_cf, finding_hop)
          if ev.ok and ((not any_ok) or ev.cf > best_any_cf):
            any_ok = true
            best_any_cf = ev.cf
            best_any_hop = ev.hop
            best_any_label = c.finding_id
        if any_ok:
          matched_labels.add(best_any_label)
          max_hop = max(max_hop, best_any_hop)

      let conds_ok =
        if rule.conditions.len == 0:
          true
        elif need_all:
          all_ok and matched_cfs.len == rule.conditions.len
        else:
          matched_cfs.len >= rule.min_match
      if not (conds_ok and any_ok):
        if rule_fired[rule_idx]:
          rule_fired[rule_idx] = false
          rule_eff_cf[rule_idx] = 0.0
          changed = true
        continue

      var prem_cf = 1.0
      if matched_cfs.len > 0:
        matched_cfs.sort(Descending)
        let req_count = if need_all: matched_cfs.len else: min(rule.min_match, matched_cfs.len)
        prem_cf = matched_cfs[req_count - 1]
      if rule.any_conditions.len > 0:
        prem_cf = if matched_cfs.len > 0: min(prem_cf, best_any_cf) else: best_any_cf

      let eff_cf = if rule.cf != 0.0: prem_cf * rule.cf else: prem_cf
      let hop = max_hop + 1
      if (not rule_fired[rule_idx]) or
          abs(eff_cf - rule_eff_cf[rule_idx]) > cf_eps or
          hop != rule_hop[rule_idx]:
        if not rule_fired[rule_idx]:
          rule_fired[rule_idx] = true
          fired_order.append_unique(int32(rule_idx))
        rule_prem_cf[rule_idx] = prem_cf
        rule_eff_cf[rule_idx] = eff_cf
        rule_hop[rule_idx] = hop
        rule_matched[rule_idx] = matched_labels
        changed = true

    if not changed:
      break

    result.finding_cf = base_finding_cf
    result.hyp_rule_cf = base_hyp_cf
    finding_hop = newSeq[int](num_findings)
    var finding_groups = initTable[int32, Table[string, float64]]()
    var hyp_groups = initTable[int32, Table[string, float64]]()

    for r32 in fired_order:
      let ri = int(r32)
      if not rule_fired[ri]:
        continue
      template rule: untyped = kb.rules[ri]
      let eff_cf = rule_eff_cf[ri]
      if rule.derive_finding_idx >= 0:
        let fi = rule.derive_finding_idx
        let derived_cf = if rule.cf != 0.0: eff_cf else: rule_prem_cf[ri]
        if rule.evidence_group.len == 0:
          result.finding_cf[fi] = combine_cf(result.finding_cf[fi], derived_cf)
        else:
          discard finding_groups.hasKeyOrPut(fi, initTable[string, float64]())
          apply_grouped_cf(result.finding_cf[fi], finding_groups[fi], rule.evidence_group, derived_cf)
        finding_hop[fi] = max(finding_hop[fi], rule_hop[ri])
      if rule.target_hyp_idx >= 0 and abs(eff_cf) > cf_cutoff:
        let hi = rule.target_hyp_idx
        if rule.evidence_group.len == 0:
          result.hyp_rule_cf[hi] = combine_cf(result.hyp_rule_cf[hi], eff_cf)
        else:
          discard hyp_groups.hasKeyOrPut(hi, initTable[string, float64]())
          apply_grouped_cf(result.hyp_rule_cf[hi], hyp_groups[hi], rule.evidence_group, eff_cf)

    for fi, gtbl in finding_groups.pairs:
      for eg in sorted_keys(gtbl):
        result.finding_cf[fi] = combine_cf(result.finding_cf[fi], gtbl[eg])
    for hi, gtbl in hyp_groups.pairs:
      for eg in sorted_keys(gtbl):
        result.hyp_rule_cf[hi] = combine_cf(result.hyp_rule_cf[hi], gtbl[eg])
    propagate_finding_relations(kb, result.finding_cf)

  for r32 in fired_order:
    let ri = int(r32)
    if not rule_fired[ri]:
      continue
    template rule: untyped = kb.rules[ri]
    if rule.conclude and rule.target_hyp_idx >= 0 and rule_eff_cf[ri] > cf_cutoff:
      result.rule_confirmed_hyps[rule.target_hyp_idx] = true
    result.max_hop = max(result.max_hop, rule_hop[ri])
    result.fired_rules.add(FiredRuleRec(
      rule_idx: r32, premise_cf: rule_prem_cf[ri], effective_cf: rule_eff_cf[ri],
      hop: rule_hop[ri], matched_conditions: rule_matched[ri],
    ))

  for i in 0 ..< num_findings:
    if result.finding_cf[i] > cf_cutoff and int32(i) notin init_present:
      result.derived_findings.add((idx: int32(i), cf: result.finding_cf[i]))

proc infer_hypothesis_impl*(
  kb: HypothesisKB, case_json, config_json: string, top_k_questions, max_cost: int
): JsonNode =
  let inp = parse_case_input(case_json)
  var cfg = kb.default_config
  if config_json.len > 0:
    apply_infer_config_node(cfg, parseJson(config_json))
  let fwd = run_hypothesis_forward(kb, inp)

  var unexp_mask, absent_mask = new_bit_mask(kb.num_words)
  var has_absent = false
  for i in 0 ..< kb.findings.len:
    if fwd.finding_cf[i] > cf_cutoff:
      unexp_mask.set_bit(int32(i))
    elif fwd.finding_cf[i] < cf_reject:
      absent_mask.set_bit(int32(i))
      has_absent = true

  var rule_pos_hyps: seq[int32] = @[]
  for h_idx in 0 ..< kb.hypotheses.len:
    if fwd.hyp_rule_cf[h_idx] > cf_cutoff:
      rule_pos_hyps.add(int32(h_idx))

  proc score_all(mask: openArray[uint64], done: HashSet[int32]): seq[HypothesisScore] =
    var active_present: seq[int32] = @[]
    for fi in mask.set_bits:
      active_present.add(fi)

    var cand_seen = newSeq[bool](kb.hypotheses.len)
    var cand_hyps: seq[int32] = @[]
    for fi in active_present:
      for h32 in kb.finding_to_hyps[fi]:
        if not cand_seen[h32] and h32 notin done:
          cand_seen[h32] = true
          cand_hyps.add(h32)
    for h32 in rule_pos_hyps:
      if not cand_seen[h32] and h32 notin done:
        cand_seen[h32] = true
        cand_hyps.add(h32)

    var any_implies = false
    if cfg.deduplicate_subsumed_implies:
      for fi in active_present:
        if kb.findings[fi].implies_closure.len > 0:
          any_implies = true
          break

    # generational stamp array & hoisted evidence-group scratch: zero inner-loop heap churn
    var sub_stamp = if any_implies: newSeq[uint32](kb.findings.len) else: @[]
    var sub_gen = 0'u32
    var group_pos = initTable[string, float64]()

    for h32 in cand_hyps:
      let h_idx = int(h32)
      template h: untyped = kb.hypotheses[h_idx]
      var s = HypothesisScore(hyp_idx: h32, explained_mask: new_bit_mask(kb.num_words))
      if kb.has_evidence_groups:
        group_pos.clear()

      if any_implies:
        inc sub_gen
        for fi in active_present:
          if not h.profile_mask.has_bit(fi) or kb.findings[fi].implies_closure.len == 0:
            continue
          let fi_contrib = evoking_weights[h.profile_lookup[fi].evoking] * fwd.finding_cf[fi]
          for anc in kb.findings[fi].implies_closure:
            if h.profile_mask.has_bit(anc):
              let anc_contrib = evoking_weights[h.profile_lookup[anc].evoking] * fwd.finding_cf[anc]
              sub_stamp[if fi_contrib >= anc_contrib: anc else: fi] = sub_gen

      for fi in active_present:
        template f: untyped = kb.findings[fi]
        if h.profile_mask.has_bit(fi):
          if not any_implies or sub_stamp[fi] != sub_gen:
            let contrib = evoking_weights[h.profile_lookup[fi].evoking] * fwd.finding_cf[fi]
            if f.evidence_group.len == 0:
              s.positive_score += contrib
            elif f.evidence_group notin group_pos or contrib > group_pos[f.evidence_group]:
              group_pos[f.evidence_group] = contrib
          s.explained_mask.set_bit(fi)
          inc s.explained_count
        elif not f.predisposing:
          var covered_by_anc = false
          if cfg.deduplicate_subsumed_implies and f.implies_closure.len > 0:
            for anc in f.implies_closure:
              if h.profile_mask.has_bit(anc):
                covered_by_anc = true
                break
          if covered_by_anc:
            s.explained_mask.set_bit(fi)
          else:
            if cfg.penalize_derived_unexplained or (not f.derived_only and fi in fwd.initial_present):
              s.negative_score +=
                import_unexplained_penalties[f.import_level] * cfg.unexplained_penalty_scale
            s.unexplained_ids.add(f.id)

      if kb.has_evidence_groups and group_pos.len > 0:
        for eg in sorted_keys(group_pos):
          s.positive_score += group_pos[eg]
      if has_absent:
        for pe in h.profile:
          if absent_mask.has_bit(pe.finding_idx) and not kb.findings[pe.finding_idx].predisposing:
            s.negative_score += freq_absent_penalties[pe.frequency]
      for cid in done:
        for link in kb.hypotheses[cid].links:
          if link.target_idx == h32:
            s.causal_bonus += link.bonus
        for link in kb.hypotheses[cid].reverse_links:
          if link.target_idx == h32:
            s.causal_bonus += link.bonus

      s.rule_cf = fwd.hyp_rule_cf[h_idx]
      s.rule_score = s.rule_cf * cfg.rule_score_scale
      s.total_score = s.positive_score + s.negative_score + s.rule_score + s.causal_bonus
      if s.explained_count > 0 or s.rule_cf > cf_cutoff:
        result.add(s)

    result.sort(proc(a, b: HypothesisScore): int =
      result = cmp(
        (b.total_score, b.positive_score, a.hyp_idx),
        (a.total_score, a.positive_score, b.hyp_idx),
      ))

  proc is_rule_concludable(s: HypothesisScore): bool =
    let threshold = kb.hypotheses[s.hyp_idx].conclude_threshold
    (fwd.rule_confirmed_hyps[s.hyp_idx] and s.rule_cf > cf_cutoff) or
      (threshold > 0.0 and s.rule_cf >= threshold) or
      (cfg.rule_conclude_cf > 0.0 and s.rule_cf >= cfg.rule_conclude_cf)

  proc partition_competitors(
    ranked: openArray[HypothesisScore], pick: int
  ): tuple[comps, compls: seq[int], top_id: string, eff_pos, margin: float64] =
    template leader: untyped = ranked[pick]
    for i in 0 ..< ranked.len:
      if i == pick:
        continue
      template cand: untyped = ranked[i]
      let inter = intersection_count(leader.explained_mask, cand.explained_mask)
      let denom = float64(max(1, min(leader.explained_count, cand.explained_count)))
      if cand.explained_count > 0 and float64(inter) / denom >= cfg.competitor_overlap_threshold:
        result.comps.add(i)
      else:
        result.compls.add(i)

    result.top_id = if result.comps.len > 0: kb.hypotheses[ranked[result.comps[0]].hyp_idx].id else: ""
    result.eff_pos = leader.positive_score + max(0.0, leader.rule_score) + leader.causal_bonus
    result.margin =
      if result.comps.len > 0:
        leader.total_score - ranked[result.comps[0]].total_score
      else:
        result.eff_pos

  proc concluded_to_json(
    round_num: int, ranked: openArray[HypothesisScore], pick_idx: int, margin: float64,
    top_id, concluded_by: string, comps, compls: openArray[int],
  ): JsonNode =
    template pick: untyped = ranked[pick_idx]
    template h: untyped = kb.hypotheses[pick.hyp_idx]
    %*{
      "round": round_num, "hypothesis_id": h.id, "name": h.name, "category": h.category,
      "total_score": round(pick.total_score, score_round_digits),
      "positive_score": round(pick.positive_score, score_round_digits),
      "rule_cf": round(pick.rule_cf, cf_round_digits),
      "causal_bonus": round(pick.causal_bonus, score_round_digits),
      "margin_over_competitor": round(margin, score_round_digits),
      "top_competitor_id": top_id, "concluded_by": concluded_by,
      "explained_findings": kb.mask_to_ids(pick.explained_mask),
      "competitor_ids": comps.mapIt(kb.hypotheses[ranked[it].hyp_idx].id),
      "complementary_ids": compls.mapIt(kb.hypotheses[ranked[it].hyp_idx].id),
      "suggestions": h.suggestions,
    }

  var concluded = initHashSet[int32]()
  var concluded_arr = newJArray()
  var last_ranked: seq[HypothesisScore] = @[]
  var last_comps: seq[int32] = @[]

  for round_num in 1 .. cfg.max_conclusions:
    if unexp_mask.is_empty():
      let remaining = score_all(unexp_mask, concluded)
      var pick_idx = -1
      for i in 0 ..< remaining.len:
        if is_rule_concludable(remaining[i]):
          pick_idx = i
          break
      if pick_idx < 0:
        last_ranked = @[]
        last_comps = @[]
        break
      concluded.incl(remaining[pick_idx].hyp_idx)
      concluded_arr.add(concluded_to_json(
        round_num, remaining, pick_idx, remaining[pick_idx].total_score, "", "rule", @[], @[],
      ))
      continue

    let ranked = score_all(unexp_mask, concluded)
    last_ranked = ranked
    if ranked.len == 0:
      break

    var leader_idx = 0
    var part = partition_competitors(ranked, 0)
    last_comps.setLen(0)
    let comp_floor = ranked[0].total_score - cfg.competitor_score_window
    for ci in part.comps:
      if ranked[ci].total_score >= comp_floor:
        last_comps.add(ranked[ci].hyp_idx)

    let needs_rule = cfg.require_rule_to_conclude or kb.hypotheses[ranked[0].hyp_idx].require_rule
    let margin_ok =
      (part.comps.len > 0 and part.margin >= cfg.conclude_margin) or
      (part.comps.len == 0 and part.eff_pos >= cfg.conclude_margin)
    var by_score = (not needs_rule) and part.eff_pos >= cfg.min_positive_score and margin_ok
    var by_rule = is_rule_concludable(ranked[0])

    if not (by_score or by_rule):
      var alt_idx = -1
      for i in 1 ..< ranked.len:
        if is_rule_concludable(ranked[i]):
          alt_idx = i
          break
      if alt_idx < 0:
        break
      leader_idx = alt_idx
      part = partition_competitors(ranked, alt_idx)
      by_score = false
      by_rule = true

    concluded.incl(ranked[leader_idx].hyp_idx)
    unexp_mask.subtract_in_place(ranked[leader_idx].explained_mask)
    let concluded_by =
      if by_score and by_rule:
        "score_and_rule"
      elif by_rule:
        "rule"
      else:
        "score"
    concluded_arr.add(concluded_to_json(
      round_num, ranked, leader_idx, part.margin, part.top_id, concluded_by, part.comps, part.compls
    ))

  let remaining_unexplained = kb.mask_to_ids(unexp_mask)
  var active_arr = newJArray()
  var diag_arr = newJArray()
  let active_limit =
    if cfg.max_active_hypotheses > 0: min(last_ranked.len, cfg.max_active_hypotheses)
    else: last_ranked.len
  for idx in 0 ..< active_limit:
    template s: untyped = last_ranked[idx]
    template h: untyped = kb.hypotheses[s.hyp_idx]
    active_arr.add(%*{
      "hypothesis_id": h.id, "name": h.name, "category": h.category, "critical": h.critical,
      "total_score": round(s.total_score, score_round_digits),
      "positive_score": round(s.positive_score, score_round_digits),
      "negative_score": round(s.negative_score, score_round_digits),
      "rule_cf": round(s.rule_cf, cf_round_digits),
      "causal_bonus": round(s.causal_bonus, score_round_digits),
      "explained_findings": kb.mask_to_ids(s.explained_mask),
      "unexplained_findings": s.unexplained_ids,
    })
    if idx < max_meas_targets:
      let dp = partition_competitors(last_ranked, idx)
      let min_pos_shortfall = max(0.0, cfg.min_positive_score - dp.eff_pos)
      let margin_shortfall = max(0.0, cfg.conclude_margin - dp.margin)
      let reason =
        if concluded_arr.len >= cfg.max_conclusions:
          "max_conclusions_reached"
        elif (cfg.require_rule_to_conclude or h.require_rule) and not is_rule_concludable(s):
          "awaiting_confirming_rule"
        elif idx > 0:
          "not_leader"
        elif min_pos_shortfall > 0.0:
          "below_min_positive"
        elif margin_shortfall > 0.0:
          "margin_shortfall"
        else:
          "unknown"
      diag_arr.add(%*{
        "hypothesis_id": h.id, "total_score": round(s.total_score, score_round_digits),
        "effective_pos": round(dp.eff_pos, score_round_digits),
        "margin": round(dp.margin, score_round_digits),
        "needed_margin": round(cfg.conclude_margin, score_round_digits),
        "margin_shortfall": round(margin_shortfall, score_round_digits),
        "min_positive_shortfall": round(min_pos_shortfall, score_round_digits),
        "top_competitor_id": dp.top_id, "rule_cf": round(s.rule_cf, cf_round_digits),
        "blocking_reason": reason,
      })

  var all_meas = inp.measurements
  for k, v in fwd.computed_values.pairs:
    all_meas[k] = v

  var hyp_falsified = newSeq[bool](kb.hypotheses.len)
  for h_idx in 0 ..< kb.hypotheses.len:
    if not (cfg.require_rule_to_conclude or kb.hypotheses[h_idx].require_rule):
      continue
    var has_pos_rule, any_viable = false
    for r_idx in kb.hyp_to_rules[h_idx]:
      template r: untyped = kb.rules[r_idx]
      if r.cf > cf_cutoff:
        has_pos_rule = true
        if is_rule_viable(r, fwd.finding_cf, all_meas):
          any_viable = true
          break
    if has_pos_rule and not any_viable:
      hyp_falsified[h_idx] = true

  var linked_comorbs: seq[int32] = @[]
  var comorb_triggers = initTable[int32, seq[string]]()
  var comorb_bonus = initTable[int32, float64]()
  var comorb_kind = initTable[int32, string]()
  for cid in toSeq(concluded).sorted():
    for link in kb.hypotheses[cid].links:
      if link.target_idx notin concluded and not hyp_falsified[link.target_idx]:
        linked_comorbs.append_unique(link.target_idx)
        comorb_triggers.add_unique_key(link.target_idx, kb.hypotheses[cid].id)
        comorb_bonus[link.target_idx] = comorb_bonus.getOrDefault(link.target_idx, 0.0) + link.bonus
        if link.target_idx notin comorb_kind:
          comorb_kind[link.target_idx] = link.kind

  var question_mode = qm_done
  var next_q_arr = newJArray()
  var live_ranked_idxs: seq[int] = @[]
  for i in 0 ..< last_ranked.len:
    if not hyp_falsified[last_ranked[i].hyp_idx]:
      live_ranked_idxs.add(i)
  var q_targets: seq[int32] = @[]

  if live_ranked_idxs.len > 0 and remaining_unexplained.len > 0:
    let live_comps = last_comps.filterIt(not hyp_falsified[it])
    question_mode =
      if live_comps.len == 0: qm_pursue
      elif live_comps.len >= rule_out_min_competitors: qm_rule_out
      else: qm_discriminate
    q_targets.add(last_ranked[live_ranked_idxs[0]].hyp_idx)
    for ci in live_comps:
      if q_targets.len < max_question_targets:
        q_targets.append_unique(ci)
  elif linked_comorbs.len > 0:
    question_mode = qm_pursue
    for tid in linked_comorbs:
      if q_targets.len < max_question_targets:
        q_targets.append_unique(tid)

  if q_targets.len > 0:
    var rule_bonus = initTable[int32, float64]()
    var bonus_hyps = initTable[int32, seq[string]]()
    for hi in q_targets:
      let hid = kb.hypotheses[hi].id
      for r_idx in kb.hyp_to_rules[hi]:
        template rule: untyped = kb.rules[r_idx]
        if rule.cf <= cf_cutoff or not is_rule_viable(rule, fwd.finding_cf, all_meas):
          continue

        template add_rule_bonus(cond: RuleCond, weight: float64) =
          if cond.op in {co_present, co_absent} and cond.finding_idx >= 0 and
              not kb.findings[cond.finding_idx].derived_only and
              abs(fwd.finding_cf[cond.finding_idx]) <= cf_cutoff:
            let prev = rule_bonus.getOrDefault(cond.finding_idx, 0.0)
            rule_bonus[cond.finding_idx] = max(prev, weight * rule.cf)
            bonus_hyps.add_unique_key(cond.finding_idx, hid)

        for c in rule.conditions:
          add_rule_bonus(c, rule_cond_bonus)
        if rule.any_conditions.len > 0 and
            not rule.any_conditions.anyIt(is_cond_met(it, fwd.finding_cf, all_meas)):
          for c in rule.any_conditions:
            add_rule_bonus(c, rule_any_cond_bonus)

    var cand_finding_seen = newSeq[bool](kb.findings.len)
    var cand_finding_idxs: seq[int32] = @[]
    for hi in q_targets:
      for pe in kb.hypotheses[hi].profile:
        if not cand_finding_seen[pe.finding_idx]:
          cand_finding_seen[pe.finding_idx] = true
          cand_finding_idxs.add(pe.finding_idx)
    for fi in rule_bonus.keys:
      if not cand_finding_seen[fi]:
        cand_finding_seen[fi] = true
        cand_finding_idxs.add(fi)

    var cands: seq[tuple[score: float64, cost: int, fid, name: string, target_hyps: seq[string]]] = @[]
    for fi32 in cand_finding_idxs:
      let fi = int(fi32)
      template f: untyped = kb.findings[fi]
      if f.derived_only or f.cost > max_cost or abs(fwd.finding_cf[fi]) > cf_cutoff:
        continue
      if not f.requires.allIt(fwd.finding_cf[it] > cf_cutoff):
        continue

      var evoking_sum, freq_sum = 0.0
      var target_names: seq[string] = @[]
      for hi in q_targets:
        if kb.hypotheses[hi].profile_mask.has_bit(fi32):
          let pe = kb.hypotheses[hi].profile_lookup[fi32]
          evoking_sum += evoking_weights[pe.evoking]
          freq_sum += abs(freq_absent_penalties[pe.frequency])
          target_names.append_unique(kb.hypotheses[hi].id)

      let bonus = rule_bonus.getOrDefault(fi32, 0.0)
      if bonus > 0.0:
        for hid in bonus_hyps.getOrDefault(fi32, @[]):
          target_names.append_unique(hid)
      if target_names.len == 0:
        continue

      let split_scale =
        if target_names.len < q_targets.len:
          discriminate_split_bonus
        else:
          discriminate_shared_scale
      let profile_util =
        case question_mode
        of qm_pursue: evoking_sum
        of qm_rule_out: (freq_sum + cfg.rule_out_evoking_weight * evoking_sum) * split_scale
        of qm_discriminate, qm_done: (evoking_sum + freq_sum) * split_scale
      let utility = (profile_util + bonus) / (1.0 + cost_penalty_slope * float64(f.cost - 1))
      cands.add((utility, f.cost, f.id, f.name, target_names))

    if cands.len == 0 and remaining_unexplained.len == 0:
      question_mode = qm_done
    cands.sort(proc(a, b: auto): int =
      result = cmp((b.score, a.cost, a.fid), (a.score, b.cost, b.fid)))
    for i in 0 ..< min(max(0, top_k_questions), cands.len):
      let q = cands[i]
      next_q_arr.add(%*{
        "finding_id": q.fid, "name": q.name, "cost": q.cost,
        "utility": round(q.score, score_round_digits), "target_hypotheses": q.target_hyps,
      })

  var fired_arr = newJArray()
  var alerts_arr = newJArray()
  for fr in fwd.fired_rules:
    template r: untyped = kb.rules[fr.rule_idx]
    var node = %*{
      "rule_id": r.id, "name": r.name,
      "premise_cf": round(fr.premise_cf, cf_round_digits),
      "effective_cf": round(fr.effective_cf, cf_round_digits),
      "hop": fr.hop, "alert_level": r.alert_level, "recommendation": r.recommendation,
      "rationale": r.rationale, "matched_conditions": fr.matched_conditions,
    }
    if r.citation.len > 0:
      node["citation"] = %r.citation
    if r.quote.len > 0:
      node["quote"] = %r.quote
    let suppressed =
      r.target_hyp_idx >= 0 and fr.effective_cf > cf_cutoff and
      fwd.hyp_rule_cf[r.target_hyp_idx] <= cf_cutoff
    if suppressed:
      node["suppressed"] = %true
    fired_arr.add(node)
    if r.alert_level != "none" and not suppressed:
      alerts_arr.add(node)

  var derived_arr = newJArray()
  for item in fwd.derived_findings:
    derived_arr.add(%*{
      "finding_id": kb.findings[item.idx].id,
      "name": kb.findings[item.idx].name,
      "cf": round(item.cf, cf_round_digits),
    })

  var metric_map = initTable[string, int]()
  for i, cm in kb.computed_metrics:
    metric_map[cm.id] = i

  func is_meas_or_derived(c: RuleCond): bool =
    c.op in {co_gt, co_gte, co_lt, co_lte} or
      (c.op == co_present and c.finding_idx >= 0 and kb.findings[c.finding_idx].derived_only)

  proc collect_meas_deps_rec(name: string, out_meas, seen: var HashSet[string]) =
    if name in all_meas or name in seen:
      return
    seen.incl(name)
    if name in metric_map:
      for dep in kb.computed_metrics[metric_map[name]].deps:
        collect_meas_deps_rec(dep, out_meas, seen)
    elif name in kb.finding_index:
      let fi = kb.finding_index[name]
      if abs(fwd.finding_cf[fi]) <= cf_cutoff:
        for r_idx in 0 ..< kb.rules.len:
          template r: untyped = kb.rules[r_idx]
          if r.derive_finding_idx == fi:
            for c in r.conditions:
              if is_meas_or_derived(c):
                collect_meas_deps_rec(c.finding_id, out_meas, seen)
            for c in r.any_conditions:
              if is_meas_or_derived(c):
                collect_meas_deps_rec(c.finding_id, out_meas, seen)
    else:
      out_meas.incl(name)
    seen.excl(name)

  proc collect_meas_deps(name: string, out_meas: var HashSet[string]) =
    var seen = initHashSet[string]()
    collect_meas_deps_rec(name, out_meas, seen)

  var comorb_arr = newJArray()
  for tid in linked_comorbs:
    template h: untyped = kb.hypotheses[tid]
    var missing_inputs = initHashSet[string]()
    for pe in h.profile:
      if abs(fwd.finding_cf[pe.finding_idx]) <= cf_cutoff:
        template f: untyped = kb.findings[pe.finding_idx]
        if f.derived_only:
          collect_meas_deps(f.id, missing_inputs)
        else:
          missing_inputs.incl(f.id)
    for r_idx in kb.hyp_to_rules[tid]:
      template r: untyped = kb.rules[r_idx]
      if r.cf <= cf_cutoff:
        continue
      template collect_cond_input(c: RuleCond) =
        if is_meas_or_derived(c):
          collect_meas_deps(c.finding_id, missing_inputs)
        elif c.op in {co_present, co_absent} and c.finding_idx >= 0 and
            abs(fwd.finding_cf[c.finding_idx]) <= cf_cutoff:
          missing_inputs.incl(c.finding_id)
      for c in r.conditions:
        collect_cond_input(c)
      for c in r.any_conditions:
        collect_cond_input(c)
    comorb_arr.add(%*{
      "hypothesis_id": h.id, "name": h.name, "triggered_by": comorb_triggers[tid],
      "kind": comorb_kind[tid], "bonus": round(comorb_bonus[tid], score_round_digits),
      "missing_inputs": toSeq(missing_inputs).sorted(),
    })

  var rec_meas_arr = newJArray()
  var meas_targets: seq[int32] = @[]
  if live_ranked_idxs.len > 0 and remaining_unexplained.len > 0:
    let top_idx = live_ranked_idxs[0]
    meas_targets.add(last_ranked[top_idx].hyp_idx)
    for ci in last_comps:
      if not hyp_falsified[ci] and meas_targets.len < max_question_targets:
        meas_targets.append_unique(ci)
    let top_score_floor = last_ranked[top_idx].total_score - cfg.competitor_score_window
    for li in live_ranked_idxs:
      if meas_targets.len >= max_meas_targets:
        break
      template s: untyped = last_ranked[li]
      if kb.hypotheses[s.hyp_idx].critical and s.total_score >= top_score_floor:
        meas_targets.append_unique(s.hyp_idx)
  for tid in linked_comorbs:
    if meas_targets.len < max_meas_targets:
      meas_targets.append_unique(tid)

  if meas_targets.len > 0:
    var meas_score = initTable[string, float64]()
    var meas_hyps, meas_derived = initTable[string, HashSet[string]]()
    for hi in meas_targets:
      template h: untyped = kb.hypotheses[hi]
      var hyp_meas = initTable[string, float64]()
      template record_deps(ref_id: string, weight: float64) =
        var deps = initHashSet[string]()
        collect_meas_deps(ref_id, deps)
        for mid in deps:
          hyp_meas[mid] = max(hyp_meas.getOrDefault(mid, 0.0), weight)
          meas_derived.incl_set(mid, ref_id)

      for pe in h.profile:
        if pe.evoking >= min_meas_profile_evoking and
            abs(fwd.finding_cf[pe.finding_idx]) <= cf_cutoff and
            kb.findings[pe.finding_idx].derived_only:
          record_deps(kb.findings[pe.finding_idx].id, evoking_weights[pe.evoking])
      for r_idx in kb.hyp_to_rules[hi]:
        template r: untyped = kb.rules[r_idx]
        for c in r.conditions:
          if is_meas_or_derived(c):
            record_deps(c.finding_id, meas_rule_weight * abs(r.cf))
        for c in r.any_conditions:
          if is_meas_or_derived(c):
            record_deps(c.finding_id, meas_rule_weight * abs(r.cf))
      for mid, weight in hyp_meas.pairs:
        meas_score[mid] = meas_score.getOrDefault(mid, 0.0) + weight
        meas_hyps.incl_set(mid, h.id)

    var meas_cands: seq[tuple[score: float64, mid: string]] = @[]
    for mid, sc in meas_score.pairs:
      meas_cands.add((sc, mid))
    meas_cands.sort(proc(a, b: auto): int =
      result = cmp((b.score, a.mid), (a.score, b.mid)))
    for i in 0 ..< min(max(0, top_k_questions), meas_cands.len):
      let mc = meas_cands[i]
      rec_meas_arr.add(%*{
        "measurement_id": mc.mid, "utility": round(mc.score, score_round_digits),
        "target_hypotheses": toSeq(meas_hyps[mc.mid]).sorted(),
        "via_derived": toSeq(meas_derived.getOrDefault(mc.mid, initHashSet[string]())).sorted(),
      })

  %*{
    "concluded_hypotheses": concluded_arr, "active_hypotheses": active_arr,
    "conclusion_diagnostics": diag_arr, "comorbidity_screening": comorb_arr,
    "questioning_mode": $question_mode, "next_questions": next_q_arr,
    "recommended_measurements": rec_meas_arr, "derived_findings": derived_arr,
    "computed_metrics": float_tbl_to_json(fwd.computed_values, cf_round_digits),
    "fired_rules": fired_arr, "max_hop": fwd.max_hop, "alerts": alerts_arr,
    "remaining_unexplained": remaining_unexplained, "unknown_findings": fwd.unknown_findings,
  }

type BackwardMemo = Table[string, tuple[missing: seq[string], rel_depth: int]]

proc annotate_edge(node: var JsonNode, via_rule: string, rule_cf: float64) {.inline.} =
  if via_rule.len > 0:
    node["via_rule"] = %via_rule
  if rule_cf < 0.0:
    node["rule_out"] = %true
    node["rule_cf"] = %round(rule_cf, cf_round_digits)

proc backward_chain_goal(
  kb: HypothesisKB, goal_id: string, finding_cf: seq[float64], all_meas: Table[string, float64],
  visited: var HashSet[string], memo: var BackwardMemo, depth: int,
): JsonNode =
  if depth > max_backward_depth or goal_id in visited:
    return %*{
      "goal": goal_id, "status": "cycle_or_depth_limit", "missing_inputs": [], "max_depth": depth,
    }

  visited.incl(goal_id)
  var missing = initHashSet[string]()
  var subgoals = newJArray()
  var goal_kind = "unknown"
  var max_depth = depth

  template expand_sub(child_id: string, via_rule: string = "", rule_cf: float64 = 0.0) =
    if child_id in memo:
      let cached = memo[child_id]
      let child_depth = depth + 1 + cached.rel_depth
      var ref_node = %*{
        "goal": child_id, "goal_kind": "ref", "missing_inputs": cached.missing,
        "max_depth": child_depth, "subgoals": [],
      }
      annotate_edge(ref_node, via_rule, rule_cf)
      subgoals.add(ref_node)
      max_depth = max(max_depth, child_depth)
      for mi in cached.missing:
        missing.incl(mi)
    else:
      var sub = backward_chain_goal(kb, child_id, finding_cf, all_meas, visited, memo, depth + 1)
      annotate_edge(sub, via_rule, rule_cf)
      subgoals.add(sub)
      max_depth = max(max_depth, sub.getOrDefault("max_depth").getInt(depth + 1))
      for mi in sub["missing_inputs"].items:
        missing.incl(mi.getStr())

  template expand_cond(c: RuleCond, r: ForwardRule, expanded: var HashSet[string]) =
    if c.finding_id notin expanded:
      if c.op == co_present and c.finding_idx >= 0 and abs(finding_cf[c.finding_idx]) <= cf_cutoff:
        expand_sub(c.finding_id, r.id, r.cf)
        expanded.incl(c.finding_id)
      elif c.op == co_absent and c.finding_idx >= 0 and abs(finding_cf[c.finding_idx]) <= cf_cutoff:
        missing.incl(c.finding_id)
        expanded.incl(c.finding_id)
        var excl_node = %*{
          "goal": c.finding_id, "goal_kind": "exclusion", "missing_inputs": [c.finding_id],
          "max_depth": depth + 1, "subgoals": [],
        }
        annotate_edge(excl_node, r.id, r.cf)
        subgoals.add(excl_node)
        max_depth = max(max_depth, depth + 1)
      elif c.op in {co_gt, co_gte, co_lt, co_lte} and c.finding_id notin all_meas:
        expand_sub(c.finding_id, r.id, r.cf)
        expanded.incl(c.finding_id)

  template expand_rule(r: ForwardRule, expanded: var HashSet[string]) =
    for c in r.conditions:
      expand_cond(c, r, expanded)
    if r.any_conditions.len > 0 and
        not r.any_conditions.anyIt(is_cond_met(it, finding_cf, all_meas)):
      for c in r.any_conditions:
        expand_cond(c, r, expanded)

  if goal_id in kb.hyp_index:
    goal_kind = "hypothesis"
    let hi = kb.hyp_index[goal_id]
    var expanded = initHashSet[string]()
    for r_idx in kb.hyp_to_rules[hi]:
      expand_rule(kb.rules[r_idx], expanded)
    for pe in kb.hypotheses[hi].profile:
      if pe.evoking >= min_backward_evoking and abs(finding_cf[pe.finding_idx]) <= cf_cutoff:
        template f: untyped = kb.findings[pe.finding_idx]
        if f.id notin expanded:
          if f.derived_only:
            expand_sub(f.id)
          else:
            missing.incl(f.id)
  elif goal_id in kb.finding_index:
    goal_kind = "finding"
    let fi = kb.finding_index[goal_id]
    if abs(finding_cf[fi]) <= cf_cutoff:
      var found_rule = false
      var expanded = initHashSet[string]()
      for r_idx in 0 ..< kb.rules.len:
        if kb.rules[r_idx].derive_finding_idx == fi:
          found_rule = true
          expand_rule(kb.rules[r_idx], expanded)
      if not found_rule and not kb.findings[fi].derived_only:
        missing.incl(goal_id)
  else:
    var is_metric = false
    for cm in kb.computed_metrics:
      if cm.id == goal_id:
        goal_kind = "computed_metric"
        is_metric = true
        for dep in cm.deps:
          if dep notin all_meas:
            expand_sub(dep)
        break
    if not is_metric:
      goal_kind = "measurement"
      if goal_id notin all_meas:
        missing.incl(goal_id)

  visited.excl(goal_id)
  let sorted_missing = toSeq(missing).sorted()
  memo[goal_id] = (missing: sorted_missing, rel_depth: max(0, max_depth - depth))
  %*{
    "goal": goal_id, "goal_kind": goal_kind, "missing_inputs": sorted_missing,
    "max_depth": max_depth, "subgoals": subgoals,
  }

proc hypothesis_backward_chain_impl*(kb: HypothesisKB, goal_id, case_json: string): JsonNode =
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
    rc_present, rc_not_present, rc_ncc, rc_gt, rc_gte, rc_lt, rc_lte, rc_eq, rc_ne
  ReactiveCond = object
    kind: ReactiveCondKind
    key, str_val: string
    num_val: float64
    ncc_keys: seq[string]
  AtomEntry = object
    key, val, citation, quote: string
    slots: array[4, string]
  PatternCond = object
    cond: ReactiveCond
    slots: array[4, string]
  PatternRuleMeta = object
    rule_idx, stratum: int
    pos_conds, neg_conds, ne_conds, meas_conds: seq[PatternCond]
    vars: seq[string]
  GroundAct = object
    ground_id, rule_id, citation, quote: string
    rule_idx, salience: int
    asserted: seq[tuple[key, val: string]]
    alerts: seq[string]
    outputs: seq[ReactiveOutput]
  GroundSupport = tuple[ground_id: string, salience: int, val: string]
  ReactiveBind = object
    name: string
    expr: MathExpr
    deps: seq[string]
  ReactiveOutput = object
    name, from_bind, unit, static_val: string
  ReactiveRule = object
    id, name, citation, quote: string
    salience: int
    conditions, any_conditions: seq[ReactiveCond]
    assert_facts: seq[tuple[key, val: string]]
    alerts, supersedes: seq[string]
    outputs: seq[ReactiveOutput]
    supersedes_idxs: seq[int]
    is_pattern: bool
  TmsEvent = object
    rule_id, event: string
    facts: seq[string]
  TmsSupport = object
    rule_idx, salience: int
    val: string
  ReactiveSession* = ref object
    rules: seq[ReactiveRule]
    vacuously_eligible, sup_rank: seq[int]
    superseded_by: seq[seq[int]]
    binds: seq[ReactiveBind]
    fact_agg_binds: seq[int]
    fact_alpha, meas_alpha, bind_alpha: Table[string, seq[int]]
    static_facts: seq[AtomEntry]
    static_by_key: Table[string, int]
    static_by_pred, static_by_p1, static_by_p2: Table[string, seq[int]]
    pattern_rules: seq[PatternRuleMeta]
    user_facts, derived_facts: Table[string, string]
    measurements, derived_meas: Table[string, float64]
    justifications: Table[string, seq[TmsSupport]]
    ground_active: Table[string, GroundAct]
    ground_just: Table[string, seq[GroundSupport]]
    active_rules: HashSet[int]
    events: seq[TmsEvent]
    initialized: bool
    last_evaluated_rules, last_propagation_steps: int

const
  ident_head = {'A'..'Z', 'a'..'z', '_'}
  ident_body = ident_head + {'0'..'9'}

func slot_idx_key(pred, arg: string): string {.inline.} =
  pred & "\0" & arg

func cmp_meas(kind: ReactiveCondKind, actual, target: float64): bool {.inline.} =
  case kind
  of rc_gt: actual > target
  of rc_gte: actual >= target
  of rc_lt: actual < target
  else: actual <= target

func split_atom(key: string): array[4, string] =
  var start, slot = 0
  for i, ch in key:
    if ch == ':' and slot < 3:
      result[slot] = key[start ..< i]
      inc slot
      start = i + 1
  result[slot] = key[start .. ^1]

func is_ident(s: string): bool {.inline.} =
  s.len > 0 and s[0] in ident_head and s.allIt(it in ident_body)

func var_slot(s: string): string {.inline.} =
  if s.len >= 3 and s[0] == '{' and s[^1] == '}' and is_ident(s[1 .. ^2]):
    s[1 .. ^2]
  else:
    ""

iterator tpl_var_spans(s: string): tuple[lo, hi: int, name: string] =
  var i = 0
  while i < s.len:
    if s[i] == '{':
      let j = s.find('}', i + 1)
      if j > i + 1 and is_ident(s[i + 1 ..< j]):
        yield (i, j, s[i + 1 ..< j])
        i = j + 1
        continue
    inc i

func tpl_vars(s: string): seq[string] =
  if '{' in s:
    for _, _, name in tpl_var_spans(s):
      result.add(name)

func has_vars(s: string): bool {.inline.} =
  tpl_vars(s).len > 0

func render_tpl(s: string, env: Table[string, string]): string =
  if '{' notin s:
    return s
  var cursor = 0
  for lo, hi, name in tpl_var_spans(s):
    if name in env:
      result.add(s[cursor ..< lo])
      result.add(env[name])
      cursor = hi + 1
  result.add(s[cursor .. ^1])

func build_pattern_meta(
  rule_idx: int, rule_id: string, conds, any_conds: seq[ReactiveCond],
  asserts: seq[tuple[key, val: string]], alerts: seq[string], outputs: seq[ReactiveOutput],
): PatternRuleMeta =
  if any_conds.len > 0 or conds.anyIt(it.kind == rc_ncc):
    fail("pattern rule '" & rule_id & "' does not support any_conditions or ncc")

  result = PatternRuleMeta(rule_idx: rule_idx)
  var bound = initHashSet[string]()

  for cond in conds:
    let slots = split_atom(cond.key)
    let pat_cond = PatternCond(cond: cond, slots: slots)
    if cond.kind in {rc_present, rc_eq, rc_not_present} and has_vars(slots[0]):
      fail("pattern rule '" & rule_id & "' predicate cannot contain variables: " & cond.key)

    case cond.kind
    of rc_present, rc_eq:
      for seg in slots[1 .. 3]:
        let name = var_slot(seg)
        if name.len > 0:
          if name != "_":
            bound.incl(name)
        elif has_vars(seg):
          fail("pattern rule '" & rule_id & "' variable must occupy a full ':' segment: " & cond.key)
      let val_var = var_slot(cond.str_val)
      if val_var.len > 0 and val_var != "_":
        bound.incl(val_var)
      result.pos_conds.add(pat_cond)
    of rc_not_present: result.neg_conds.add(pat_cond)
    of rc_ne: result.ne_conds.add(pat_cond)
    of rc_gt, rc_gte, rc_lt, rc_lte: result.meas_conds.add(pat_cond)
    else: discard

  if result.pos_conds.len == 0:
    fail("pattern rule '" & rule_id & "' requires at least one positive condition")

  template check_bound(s: string, allow_wild: bool = false) =
    for name in tpl_vars(s):
      if name == "_":
        if not allow_wild:
          fail("pattern rule '" & rule_id & "' wildcard '{_}' not allowed in: " & s)
      elif name notin bound:
        fail("unsafe pattern variable '" & name & "' in rule '" & rule_id & "'")

  for pat_cond in result.neg_conds:
    check_bound(pat_cond.cond.key, allow_wild = true)
    check_bound(pat_cond.cond.str_val)
  for pat_cond in result.ne_conds & result.meas_conds:
    check_bound(pat_cond.cond.key)
    check_bound(pat_cond.cond.str_val)
  for fact in asserts:
    check_bound(fact.key)
    check_bound(fact.val)
  for alert in alerts:
    check_bound(alert)
  for o in outputs:
    check_bound(o.name)
    check_bound(o.from_bind)
    check_bound(o.unit)
    check_bound(o.static_val)
  result.vars = toSeq(bound).sorted()

proc stratify_patterns(rules: seq[ReactiveRule], pms: var seq[PatternRuleMeta]) =
  if pms.len == 0:
    return
  var preds = initHashSet[string]()
  var edges: seq[tuple[src, dst: string, w: int, rid: string]] = @[]
  var rule_heads = newSeq[seq[string]](pms.len)

  template add_dep_edges(conds: seq[PatternCond], heads: seq[string], weight: int, rid: string) =
    for c in conds:
      preds.incl(c.slots[0])
      for h in heads:
        edges.add((c.slots[0], h, weight, rid))

  for pi, pm in pms:
    let r = rules[pm.rule_idx]
    var heads: seq[string] = @[]
    for af in r.assert_facts:
      heads.append_unique(split_atom(af.key)[0])
    if heads.len == 0:
      heads.add("__rule_" & $pm.rule_idx)
    rule_heads[pi] = heads
    for h in heads:
      preds.incl(h)
    for h in heads[1 .. ^1]:
      edges.add((heads[0], h, 0, r.id))
      edges.add((h, heads[0], 0, r.id))
    add_dep_edges(pm.pos_conds, heads, 0, r.id)
    add_dep_edges(pm.neg_conds, heads, 1, r.id)

  # bellman-ford longest-path stratification (weight 1 on negated edges)
  var stratum = initTable[string, int]()
  for p in preds:
    stratum[p] = 0
  for _ in 0 ..< max(1, preds.len):
    var changed = false
    for e in edges:
      if stratum[e.src] + e.w > stratum[e.dst]:
        stratum[e.dst] = stratum[e.src] + e.w
        changed = true
    if not changed:
      break
  for e in edges:
    if stratum[e.src] + e.w > stratum[e.dst]:
      fail("unstratifiable negation cycle involving rule '" & e.rid & "'")
  for pi in 0 ..< pms.len:
    pms[pi].stratum = rule_heads[pi].mapIt(stratum[it]).max
  pms.sort(proc(a, b: PatternRuleMeta): int =
    cmp(
      (a.stratum, -rules[a.rule_idx].salience, a.rule_idx),
      (b.stratum, -rules[b.rule_idx].salience, b.rule_idx),
    ))

func parse_reactive_cond(node: JsonNode): ReactiveCond =
  let op = node.getOrDefault("op").getStr("present").toLowerAscii()
  if op == "ncc":
    return ReactiveCond(kind: rc_ncc, ncc_keys: opt_str_seq(node, "keys"))

  let kind =
    case op
    of "present": rc_present
    of "not_present", "absent", "neg": rc_not_present
    of "gt", ">": rc_gt
    of "gte", ">=": rc_gte
    of "lt", "<": rc_lt
    of "lte", "<=": rc_lte
    of "eq", "==": rc_eq
    of "ne", "!=": rc_ne
    else:
      fail("unknown reactive condition op: " & op)

  let key = node["key"].getStr()
  case kind
  of rc_present, rc_not_present:
    var sv = node.getOrDefault("value").getStr("")
    if sv.len == 0 and kind == rc_present and node.hasKey("val_var") and node["val_var"].kind == JString:
      let vv = node["val_var"].getStr()
      if vv.len > 0:
        sv = if vv[0] == '{': vv else: "{" & vv & "}"
    ReactiveCond(kind: kind, key: key, str_val: sv)
  of rc_eq, rc_ne:
    ReactiveCond(kind: kind, key: key, str_val: node["value"].getStr())
  of rc_gt, rc_gte, rc_lt, rc_lte:
    let lbl = ["", "", "", "reactive.gt", "reactive.gte", "reactive.lt", "reactive.lte", "", ""][ord(kind)]
    if node.hasKey("value_var") and node["value_var"].kind == JString and node["value_var"].getStr().len > 0:
      let vv = node["value_var"].getStr()
      let sv = if vv[0] == '{': vv else: "{" & vv & "}"
      ReactiveCond(kind: kind, key: key, str_val: sv)
    elif node.hasKey("value") and node["value"].kind == JString and has_vars(node["value"].getStr()):
      ReactiveCond(kind: kind, key: key, str_val: node["value"].getStr())
    else:
      ReactiveCond(kind: kind, key: key, num_val: get_finite_float(node["value"], lbl))
  else:
    ReactiveCond(kind: rc_ncc)

proc index_reactive_cond(sess: ReactiveSession, rule_idx: int, c: ReactiveCond) =
  case c.kind
  of rc_present, rc_not_present, rc_eq, rc_ne:
    sess.fact_alpha.add_unique_key(c.key, rule_idx)
  of rc_ncc:
    for k in c.ncc_keys:
      sess.fact_alpha.add_unique_key(k, rule_idx)
  of rc_gt, rc_gte, rc_lt, rc_lte:
    sess.meas_alpha.add_unique_key(c.key, rule_idx)

proc add_static_fact(sess: ReactiveSession, item: JsonNode) =
  let (fact_key, fact_val, citation, quote) =
    if item.kind == JString:
      (item.getStr(), "true", "", "")
    elif item.kind == JObject:
      let prov = parse_provenance(item)
      let val = if item.hasKey("value") and item["value"].kind != JNull: json_as_str(item["value"]) else: "true"
      (item["key"].getStr(), val, prov.citation, prov.quote)
    else:
      fail("reactive static fact entry must be a string or object")

  if fact_key in sess.static_by_key:
    template entry: untyped = sess.static_facts[sess.static_by_key[fact_key]]
    entry.val = fact_val
    if citation.len > 0:
      entry.citation = citation
    if quote.len > 0:
      entry.quote = quote
    return

  let idx = sess.static_facts.len
  let slots = split_atom(fact_key)
  sess.static_facts.add(AtomEntry(key: fact_key, val: fact_val, citation: citation, quote: quote, slots: slots))
  sess.static_by_key[fact_key] = idx
  sess.static_by_pred.mgetOrPut(slots[0], @[]).add(idx)
  sess.static_by_p1.mgetOrPut(slot_idx_key(slots[0], slots[1]), @[]).add(idx)
  sess.static_by_p2.mgetOrPut(slot_idx_key(slots[0], slots[2]), @[]).add(idx)

proc compile_reactive_session*(spec_json: string): ReactiveSession =
  let root = parseJson(spec_json)
  if root.kind != JObject:
    fail("reactive spec must be a json object")

  result = ReactiveSession(
    fact_alpha: initTable[string, seq[int]](), meas_alpha: initTable[string, seq[int]](),
    bind_alpha: initTable[string, seq[int]](),
    static_by_key: initTable[string, int](), static_by_pred: initTable[string, seq[int]](),
    static_by_p1: initTable[string, seq[int]](), static_by_p2: initTable[string, seq[int]](),
    user_facts: initTable[string, string](), derived_facts: initTable[string, string](),
    measurements: initTable[string, float64](), derived_meas: initTable[string, float64](),
    justifications: initTable[string, seq[TmsSupport]](),
    ground_active: initTable[string, GroundAct](),
    ground_just: initTable[string, seq[GroundSupport]](),
    active_rules: initHashSet[int](),
  )

  if root.hasKey("facts"):
    for item in root["facts"].items:
      result.add_static_fact(item)

  var seen_binds = initHashSet[string]()
  if root.hasKey("binds"):
    for b in root["binds"].items:
      let bind_idx = result.binds.len
      let bind_name = b["name"].getStr()
      if bind_name in seen_binds:
        fail("duplicate reactive bind name: " & bind_name)
      seen_binds.incl(bind_name)
      let expr = parse_math_expr(b, "op", "kind", "div", "reactive_bind." & bind_name)
      let deps = math_expr_deps(expr)
      for dep in deps:
        result.bind_alpha.add_unique_key(dep, bind_idx)
      if expr.op == mo_fact_agg:
        result.fact_agg_binds.add(bind_idx)
      result.binds.add(ReactiveBind(name: bind_name, expr: expr, deps: deps))

  var seen_rules = initHashSet[string]()
  if root.hasKey("rules"):
    for r in root["rules"].items:
      let rule_idx = result.rules.len
      let rule_id = r["id"].getStr()
      if rule_id in seen_rules:
        fail("duplicate reactive rule id: " & rule_id)
      seen_rules.incl(rule_id)

      var conds, any_conds: seq[ReactiveCond] = @[]
      if r.hasKey("conditions"):
        for c in r["conditions"].items:
          conds.add(parse_reactive_cond(c))
      if r.hasKey("any_conditions"):
        for c in r["any_conditions"].items:
          any_conds.add(parse_reactive_cond(c))
      if conds.len == 0 and any_conds.len == 0:
        fail("reactive rule '" & rule_id & "' must define at least one condition or any_condition")

      var asserts: seq[tuple[key, val: string]] = @[]
      if r.hasKey("assert_facts"):
        for item in r["assert_facts"].items:
          if item.kind == JString:
            asserts.add((item.getStr(), "true"))
          else:
            let av =
              if item.hasKey("value") and item["value"].kind != JNull:
                json_as_str(item["value"])
              else:
                "true"
            asserts.add((item["key"].getStr(), av))

      var outputs: seq[ReactiveOutput] = @[]
      if r.hasKey("outputs"):
        for o in r["outputs"].items:
          if o.kind == JString:
            outputs.add(ReactiveOutput(name: o.getStr(), static_val: "active"))
          else:
            let static_val =
              if not o.hasKey("value") or o["value"].kind == JNull:
                ""
              else:
                json_as_str(o["value"])
            outputs.add(ReactiveOutput(
              name: o["name"].getStr(), from_bind: o.getOrDefault("from_bind").getStr(""),
              unit: o.getOrDefault("unit").getStr(""), static_val: static_val,
            ))

      let alerts = opt_str_seq(r, "alerts")
      let prov = parse_provenance(r)
      let is_pat =
        conds.anyIt(has_vars(it.key) or has_vars(it.str_val)) or
        any_conds.anyIt(has_vars(it.key) or has_vars(it.str_val)) or
        asserts.anyIt(has_vars(it.key) or has_vars(it.val)) or
        alerts.anyIt(has_vars(it)) or
        outputs.anyIt(has_vars(it.name) or has_vars(it.from_bind) or has_vars(it.unit) or has_vars(it.static_val))

      if is_pat:
        result.pattern_rules.add(build_pattern_meta(rule_idx, rule_id, conds, any_conds, asserts, alerts, outputs))
      else:
        for rc in conds:
          result.index_reactive_cond(rule_idx, rc)
        for rc in any_conds:
          result.index_reactive_cond(rule_idx, rc)
        if conds.allIt(it.kind in {rc_not_present, rc_ncc}) and
            (any_conds.len == 0 or any_conds.anyIt(it.kind in {rc_not_present, rc_ncc})):
          result.vacuously_eligible.add(rule_idx)

      result.rules.add(ReactiveRule(
        id: rule_id, name: r.getOrDefault("name").getStr(rule_id),
        salience: r.getOrDefault("salience").getInt(0),
        conditions: conds, any_conditions: any_conds, assert_facts: asserts,
        alerts: alerts, outputs: outputs,
        supersedes: opt_str_seq(r, "supersedes"), citation: prov.citation, quote: prov.quote,
        is_pattern: is_pat,
      ))

  stratify_patterns(result.rules, result.pattern_rules)

  # supersedes dag + kahn topological sort for acyclicity and sup_rank

  let num_rules = result.rules.len
  var id_to_idx = initTable[string, int]()
  for i, r in result.rules:
    id_to_idx[r.id] = i

  result.superseded_by = newSeq[seq[int]](num_rules)
  var in_deg = newSeq[int](num_rules)
  for i in 0 ..< num_rules:
    for sup_id in result.rules[i].supersedes:
      if sup_id notin id_to_idx:
        fail("reactive rule '" & result.rules[i].id & "' supersedes unknown rule '" & sup_id & "'")
      let target_idx = id_to_idx[sup_id]
      if target_idx == i:
        fail("reactive rule '" & result.rules[i].id & "' cannot supersede itself")
      if target_idx notin result.rules[i].supersedes_idxs:
        result.rules[i].supersedes_idxs.add(target_idx)
        result.superseded_by[target_idx].add(i)
        inc in_deg[target_idx]

  result.sup_rank = newSeq[int](num_rules)
  var topo_queue = toSeq(0 ..< num_rules).filterIt(in_deg[it] == 0)
  var head = 0
  while head < topo_queue.len:
    let u = topo_queue[head]
    inc head
    for v in result.rules[u].supersedes_idxs:
      result.sup_rank[v] = max(result.sup_rank[v], result.sup_rank[u] + 1)
      dec in_deg[v]
      if in_deg[v] == 0:
        topo_queue.add(v)

  if head != num_rules:
    var cyclic_ids: seq[string] = @[]
    for i in 0 ..< num_rules:
      if in_deg[i] > 0:
        cyclic_ids.add(result.rules[i].id)
    fail("cyclic reactive supersedes relation involving rules: " & cyclic_ids.join(", "))

func has_fact(sess: ReactiveSession, key: string, expected: string = ""): bool {.inline.} =
  if key in sess.user_facts:
    return expected.len == 0 or sess.user_facts[key] == expected
  if key in sess.derived_facts:
    return expected.len == 0 or sess.derived_facts[key] == expected
  false

func get_meas(sess: ReactiveSession, key: string): tuple[ok: bool, val: float64] {.inline.} =
  if key in sess.measurements:
    (true, sess.measurements[key])
  elif key in sess.derived_meas:
    (true, sess.derived_meas[key])
  else:
    (false, 0.0)

func eval_reactive_cond(sess: ReactiveSession, c: ReactiveCond): bool =
  case c.kind
  of rc_present, rc_eq:
    sess.has_fact(c.key, c.str_val)
  of rc_ne:
    sess.has_fact(c.key) and not sess.has_fact(c.key, c.str_val)
  of rc_not_present:
    not sess.has_fact(c.key, c.str_val)
  of rc_ncc:
    not c.ncc_keys.allIt(sess.has_fact(it))
  of rc_gt, rc_gte, rc_lt, rc_lte:
    let m = sess.get_meas(c.key)
    m.ok and cmp_meas(c.kind, m.val, c.num_val)

func eval_reactive_conditions(sess: ReactiveSession, r: ReactiveRule): bool =
  r.conditions.allIt(sess.eval_reactive_cond(it)) and
    (r.any_conditions.len == 0 or r.any_conditions.anyIt(sess.eval_reactive_cond(it)))

func is_rule_superseded(sess: ReactiveSession, rule_idx: int): bool {.inline.} =
  sess.superseded_by[rule_idx].anyIt(it in sess.active_rules)

proc recompute_binds(
  sess: ReactiveSession, dirty_meas: HashSet[string], dirty_rules: var HashSet[int]
) =
  var queue = dirty_meas
  var guard = 0
  while queue.len > 0 and guard < max_bind_passes:
    inc guard
    var bind_idxs: seq[int] = @[]
    for mk in queue:
      for bi in sess.bind_alpha.getOrDefault(mk, @[]):
        bind_idxs.append_unique(bi)
    bind_idxs.sort()
    queue.clear()

    for bi in bind_idxs:
      let b = sess.binds[bi]
      let ev = eval_math_expr(b.expr, proc(n: string): tuple[ok: bool, val: float64, hop: int] =
        let m = sess.get_meas(n)
        (m.ok, m.val, 0))
      if ev.ok:
        let changed =
          (b.name notin sess.derived_meas) or abs(sess.derived_meas[b.name] - ev.val) > div_eps
        sess.derived_meas[b.name] = ev.val
        if changed:
          queue.incl(b.name)
          for ri in sess.meas_alpha.getOrDefault(b.name, @[]):
            dirty_rules.incl(ri)
      elif b.name in sess.derived_meas:
        sess.derived_meas.del(b.name)
        queue.incl(b.name)
        for ri in sess.meas_alpha.getOrDefault(b.name, @[]):
          dirty_rules.incl(ri)

proc recompute_fact_agg_binds(
  sess: ReactiveSession, dirty_rules: var HashSet[int]
): HashSet[string] =
  result = initHashSet[string]()
  if sess.fact_agg_binds.len == 0:
    return

  for bi in sess.fact_agg_binds:
    let b = sess.binds[bi]
    let e = b.expr
    let pfx = e.fact_prefix
    let agg = e.agg_kind
    var cnt = 0
    var acc = 0.0

    template visit_fact(fk, fv: string) =
      if fk.startsWith(pfx):
        if agg == "count":
          inc cnt
        else:
          var parsed_ok = false
          var num = 0.0
          try:
            num = parseFloat(fv)
            parsed_ok = is_finite(num)
          except ValueError:
            if fv == "true":
              num = 1.0
              parsed_ok = true
          if parsed_ok:
            if cnt == 0:
              acc = num
            elif agg == "sum":
              acc += num
            elif agg == "max":
              if num > acc:
                acc = num
            elif agg == "min":
              if num < acc:
                acc = num
            inc cnt

    for fk, fv in sess.user_facts.pairs:
      visit_fact(fk, fv)
    for fk, fv in sess.derived_facts.pairs:
      if fk notin sess.user_facts:
        visit_fact(fk, fv)

    var ok = false
    var val = 0.0
    if cnt > 0:
      val = e.scale * (if agg == "count": float64(cnt) else: acc) + e.offset
      ok = is_finite(val)
    elif e.has_default:
      val = e.scale * e.default_val + e.offset
      ok = is_finite(val)
    elif agg == "count" and not e.omit_if_empty:
      val = e.offset
      ok = is_finite(val)

    if ok:
      let changed = (b.name notin sess.derived_meas) or abs(sess.derived_meas[b.name] - val) > div_eps
      sess.derived_meas[b.name] = val
      if changed:
        result.incl(b.name)
        for ri in sess.meas_alpha.getOrDefault(b.name, @[]):
          dirty_rules.incl(ri)
    elif b.name in sess.derived_meas:
      sess.derived_meas.del(b.name)
      result.incl(b.name)
      for ri in sess.meas_alpha.getOrDefault(b.name, @[]):
        dirty_rules.incl(ri)

func pick_winning_support(supports: seq[TmsSupport]): TmsSupport =
  result = supports[0]
  for i in 1 ..< supports.len:
    let s = supports[i]
    if s.salience > result.salience or
        (s.salience == result.salience and s.rule_idx < result.rule_idx):
      result = s

proc reconcile_derived_fact(sess: ReactiveSession, key: string): bool =
  var found = false
  var best = (high(int), 2, high(int), "")
  var best_val = ""

  template consider(cand: tuple[ns, k, ri: int, g: string], v: string) =
    if not found or cand < best:
      found = true
      best = cand
      best_val = v

  for s in sess.justifications.getOrDefault(key, @[]):
    consider((-s.salience, 0, s.rule_idx, ""), s.val)
  for gs in sess.ground_just.getOrDefault(key, @[]):
    consider((-gs.salience, 1, 0, gs.ground_id), gs.val)

  if not found:
    if key in sess.derived_facts:
      sess.derived_facts.del(key)
      return true
    return false

  result = (key notin sess.derived_facts) or (sess.derived_facts[key] != best_val)
  sess.derived_facts[key] = best_val

proc add_tms_support(sess: ReactiveSession, key: string, rule_idx, salience: int, val: string): bool =
  discard sess.justifications.hasKeyOrPut(key, @[])
  var found = false
  for i in 0 ..< sess.justifications[key].len:
    if sess.justifications[key][i].rule_idx == rule_idx:
      sess.justifications[key][i] = TmsSupport(rule_idx: rule_idx, salience: salience, val: val)
      found = true
      break
  if not found:
    sess.justifications[key].add(TmsSupport(rule_idx: rule_idx, salience: salience, val: val))
  sess.reconcile_derived_fact(key)

proc remove_tms_support(sess: ReactiveSession, key: string, rule_idx: int): bool =
  if key notin sess.justifications:
    return false
  let kept = sess.justifications[key].filterIt(it.rule_idx != rule_idx)
  if kept.len == 0:
    sess.justifications.del(key)
  else:
    sess.justifications[key] = kept
  sess.reconcile_derived_fact(key)

func resolve_slot(tok: string, env: Table[string, string]): tuple[ok: bool, val: string] {.inline.} =
  let name = var_slot(tok)
  if name == "_":
    (false, "")
  elif name.len > 0:
    if name in env: (true, env[name]) else: (false, "")
  else:
    (true, tok)

proc static_cands(sess: ReactiveSession, pat_cond: PatternCond, env: Table[string, string]): seq[int] =
  let pred = pat_cond.slots[0]
  if pred notin sess.static_by_pred:
    return @[]
  let s1 = resolve_slot(pat_cond.slots[1], env)
  let s2 = resolve_slot(pat_cond.slots[2], env)
  let s3 = resolve_slot(pat_cond.slots[3], env)
  if s1.ok and s2.ok and s3.ok:
    let ground_key = render_tpl(pat_cond.cond.key, env)
    return if ground_key in sess.static_by_key: @[sess.static_by_key[ground_key]] else: @[]
  if s1.ok:
    return sess.static_by_p1.getOrDefault(slot_idx_key(pred, s1.val), @[])
  if s2.ok:
    return sess.static_by_p2.getOrDefault(slot_idx_key(pred, s2.val), @[])
  sess.static_by_pred[pred]

proc match_pattern_rule(
  sess: ReactiveSession, meta: PatternRuleMeta,
  live_facts: Table[string, string], live_by_pred: Table[string, seq[AtomEntry]],
): seq[tuple[env: Table[string, string], citation, quote: string]] =
  var ordered: seq[tuple[rank, pos: int]] = @[]
  for i, pat_cond in meta.pos_conds:
    let in_live = pat_cond.slots[0] in live_by_pred
    let in_static = pat_cond.slots[0] in sess.static_by_pred
    if not (in_live or in_static):
      return @[]
    let rank = if not in_static: 0 elif in_live: 1 else: 2
    ordered.add((rank, i))
  ordered.sort()

  var matches: seq[tuple[env: Table[string, string], citation, quote: string]] = @[]
  var provs = newSeq[tuple[citation, quote: string]](meta.pos_conds.len)

  proc unify(tok, actual: string, env: var Table[string, string], bound_here: var seq[string]): bool {.inline.} =
    let name = var_slot(tok)
    if name == "_":
      return true
    if name.len == 0:
      return tok == actual
    if name in env:
      return env[name] == actual
    env[name] = actual
    bound_here.add(name)
    true

  proc atom_matches(pat_cond: PatternCond, atom: AtomEntry, env: var Table[string, string], bound_here: var seq[string]): bool =
    for slot_idx in 1 .. 3:
      if not unify(pat_cond.slots[slot_idx], atom.slots[slot_idx], env, bound_here):
        return false
    if pat_cond.cond.kind == rc_eq or pat_cond.cond.str_val.len > 0:
      return unify(pat_cond.cond.str_val, atom.val, env, bound_here)
    true

  proc neg_hit(neg_cond: PatternCond, env: Table[string, string]): bool =
    let expected = render_tpl(neg_cond.cond.str_val, env)
    if "{_}" notin neg_cond.cond.key:
      let ground_key = render_tpl(neg_cond.cond.key, env)
      if ground_key in live_facts and (expected.len == 0 or live_facts[ground_key] == expected):
        return true
      if ground_key in sess.static_by_key:
        let static_val = sess.static_facts[sess.static_by_key[ground_key]].val
        return expected.len == 0 or static_val == expected
      return false

    let want = [
      neg_cond.slots[0], render_tpl(neg_cond.slots[1], env),
      render_tpl(neg_cond.slots[2], env), render_tpl(neg_cond.slots[3], env),
    ]
    template entry_matches(atom: AtomEntry): bool =
      (expected.len == 0 or atom.val == expected) and
        (1 .. 3).allIt(neg_cond.slots[it] == "{_}" or atom.slots[it] == want[it])
    if live_by_pred.getOrDefault(want[0], @[]).anyIt(entry_matches(it)):
      return true
    sess.static_cands(neg_cond, env).anyIt(entry_matches(sess.static_facts[it]))

  proc dfs(depth: int, env: var Table[string, string]) =
    if depth == ordered.len:
      if meta.ne_conds.anyIt(render_tpl(it.cond.key, env) == render_tpl(it.cond.str_val, env)):
        return
      for meas_cond in meta.meas_conds:
        let m = sess.get_meas(render_tpl(meas_cond.cond.key, env))
        if not m.ok:
          return
        var target = meas_cond.cond.num_val
        if meas_cond.cond.str_val.len > 0:
          let rendered = render_tpl(meas_cond.cond.str_val, env)
          try:
            target = parseFloat(rendered)
          except ValueError:
            return
          if classify(target) in {fcNan, fcInf, fcNegInf}:
            return
        if not cmp_meas(meas_cond.cond.kind, m.val, target):
          return
      if meta.neg_conds.anyIt(neg_hit(it, env)):
        return
      var cites, quotes: seq[string] = @[]
      for prov in provs:
        if prov.citation.len > 0:
          cites.append_unique(prov.citation)
        if prov.quote.len > 0:
          quotes.append_unique(prov.quote)
      matches.add((env, cites.join(" | "), quotes.join(" | ")))
      return

    let pos_idx = ordered[depth].pos
    let pat_cond = meta.pos_conds[pos_idx]
    var seen_live = initHashSet[string]()

    template visit(atom: AtomEntry, is_static: bool) =
      var bound_here: seq[string] = @[]
      if atom_matches(pat_cond, atom, env, bound_here):
        if not is_static:
          seen_live.incl(atom.key)
        provs[pos_idx] = if is_static: (atom.citation, atom.quote) else: ("", "")
        dfs(depth + 1, env)
      for name in bound_here:
        env.del(name)

    for live_atom in live_by_pred.getOrDefault(pat_cond.slots[0], @[]):
      visit(live_atom, false)
    for static_idx in sess.static_cands(pat_cond, env):
      if sess.static_facts[static_idx].key notin seen_live:
        visit(sess.static_facts[static_idx], true)

  var env = initTable[string, string]()
  dfs(0, env)
  matches

proc eval_pattern_fixpoint(sess: ReactiveSession): HashSet[string] =
  result = initHashSet[string]()
  if sess.pattern_rules.len == 0:
    return

  # seed live atoms from propositional justifications + user facts
  var live_facts = initTable[string, string]()
  for fact_key, supports in sess.justifications.pairs:
    if supports.len > 0:
      live_facts[fact_key] = pick_winning_support(supports).val
  for fact_key, fact_val in sess.user_facts.pairs:
    live_facts[fact_key] = fact_val

  var live_by_pred = initTable[string, seq[AtomEntry]]()
  template index_live(fact_key, fact_val: string) =
    let slots = split_atom(fact_key)
    live_by_pred.mgetOrPut(slots[0], @[]).add(AtomEntry(key: fact_key, val: fact_val, slots: slots))
  for fact_key, fact_val in live_facts.pairs:
    index_live(fact_key, fact_val)

  # stratified least-fixpoint evaluation
  var new_active = initTable[string, GroundAct]()
  var start_idx = 0
  while start_idx < sess.pattern_rules.len:
    let stratum = sess.pattern_rules[start_idx].stratum
    var end_idx = start_idx
    while end_idx < sess.pattern_rules.len and sess.pattern_rules[end_idx].stratum == stratum:
      inc end_idx

    for _ in 0 ..< max_tms_steps:
      inc sess.last_propagation_steps
      var added_any = false
      for k in start_idx ..< end_idx:
        let meta = sess.pattern_rules[k]
        template rule: untyped = sess.rules[meta.rule_idx]
        inc sess.last_evaluated_rules

        for match in sess.match_pattern_rule(meta, live_facts, live_by_pred):
          let bindings = meta.vars.mapIt(it & "=" & match.env[it]).join(",")
          let ground_id = if bindings.len > 0: rule.id & "(" & bindings & ")" else: rule.id
          let asserted = rule.assert_facts.mapIt(
            (key: render_tpl(it.key, match.env), val: render_tpl(it.val, match.env))
          )
          for fact in asserted:
            if fact.key notin live_facts:
              live_facts[fact.key] = fact.val
              index_live(fact.key, fact.val)
              added_any = true
          if ground_id notin new_active:
            var rendered_outs: seq[ReactiveOutput] = @[]
            for o in rule.outputs:
              rendered_outs.add(ReactiveOutput(
                name: render_tpl(o.name, match.env),
                from_bind: render_tpl(o.from_bind, match.env),
                unit: render_tpl(o.unit, match.env),
                static_val: render_tpl(o.static_val, match.env),
              ))
            new_active[ground_id] = GroundAct(
              ground_id: ground_id, rule_id: rule.id, rule_idx: meta.rule_idx, salience: rule.salience,
              asserted: asserted, alerts: rule.alerts.mapIt(render_tpl(it, match.env)),
              outputs: rendered_outs,
              citation: if rule.citation.len > 0: render_tpl(rule.citation, match.env) else: match.citation,
              quote: if rule.quote.len > 0: render_tpl(rule.quote, match.env) else: match.quote,
            )
      if not added_any:
        break
    start_idx = end_idx

  # cycle-safe tms diff & salience reconciliation
  let added_ids = toSeq(new_active.keys).filterIt(it notin sess.ground_active).sorted()
  let retracted_ids = toSeq(sess.ground_active.keys).filterIt(it notin new_active).sorted()
  var affected = initHashSet[string]()
  for gid in added_ids:
    for fact in new_active[gid].asserted:
      affected.incl(fact.key)
  for gid in retracted_ids:
    for fact in sess.ground_active[gid].asserted:
      affected.incl(fact.key)

  sess.ground_just.clear()
  for gid, act in new_active.pairs:
    for fact in act.asserted:
      sess.ground_just.mgetOrPut(fact.key, @[]).add((gid, act.salience, fact.val))

  var newly_added, newly_retracted = initHashSet[string]()
  for fact_key in toSeq(affected).sorted():
    let had = fact_key in sess.derived_facts
    if sess.reconcile_derived_fact(fact_key):
      result.incl(fact_key)
      if not had and fact_key in sess.derived_facts:
        newly_added.incl(fact_key)
      elif had and fact_key notin sess.derived_facts:
        newly_retracted.incl(fact_key)

  template emit_events(ids: seq[string], source: Table[string, GroundAct], kind: string, filter_keys: HashSet[string]) =
    for gid in ids:
      var facts: seq[string] = @[]
      for fact in source[gid].asserted:
        if fact.key in filter_keys:
          facts.append_unique(fact.key)
      sess.events.add(TmsEvent(rule_id: gid, event: kind, facts: facts))

  emit_events(added_ids, new_active, "activated", newly_added)
  emit_events(retracted_ids, sess.ground_active, "retracted", newly_retracted)
  sess.ground_active = new_active

func has_all_positive_facts(sess: ReactiveSession, r: ReactiveRule): bool {.inline.} =
  for c in r.conditions:
    if c.kind in {rc_present, rc_eq} and not sess.has_fact(c.key, c.str_val):
      return false
  true

proc propagate_reactive(sess: ReactiveSession, initial_dirty: HashSet[int]) =
  var dirty = initial_dirty
  var guard = 0
  while dirty.len > 0 and guard < max_tms_steps:
    inc guard
    var batch: seq[int] = @[]
    for ri in dirty:
      if ri in sess.active_rules or sess.has_all_positive_facts(sess.rules[ri]):
        batch.add(ri)
    dirty.clear()
    if batch.len == 0:
      break
    inc sess.last_propagation_steps
    if batch.len > 1:
      batch.sort(proc(a, b: int): int =
        result = cmp(
          (sess.sup_rank[a], sess.rules[b].salience, a),
          (sess.sup_rank[b], sess.rules[a].salience, b),
        ))

    for ri in batch:
      inc sess.last_evaluated_rules
      template r: untyped = sess.rules[ri]
      let was_active = ri in sess.active_rules
      let is_active = (not sess.is_rule_superseded(ri)) and sess.eval_reactive_conditions(r)

      if is_active and not was_active:
        sess.active_rules.incl(ri)
        var added: seq[string] = @[]
        for af in r.assert_facts:
          if sess.add_tms_support(af.key, ri, r.salience, af.val):
            added.add(af.key)
            for dep in sess.fact_alpha.getOrDefault(af.key, @[]):
              dirty.incl(dep)
        for sup_target in r.supersedes_idxs:
          dirty.incl(sup_target)
        sess.events.add(TmsEvent(rule_id: r.id, event: "activated", facts: added))
      elif was_active and not is_active:
        sess.active_rules.excl(ri)
        var retracted: seq[string] = @[]
        for af in r.assert_facts:
          if sess.remove_tms_support(af.key, ri):
            if af.key notin sess.derived_facts:
              retracted.add(af.key)
            for dep in sess.fact_alpha.getOrDefault(af.key, @[]):
              dirty.incl(dep)
        for sup_target in r.supersedes_idxs:
          dirty.incl(sup_target)
        sess.events.add(TmsEvent(rule_id: r.id, event: "retracted", facts: retracted))

proc reset_reactive_session*(sess: ReactiveSession) =
  sess.user_facts.clear()
  sess.derived_facts.clear()
  sess.measurements.clear()
  sess.derived_meas.clear()
  sess.justifications.clear()
  sess.ground_active.clear()
  sess.ground_just.clear()
  sess.active_rules.clear()
  sess.events.setLen(0)
  sess.initialized = false
  sess.last_evaluated_rules = 0
  sess.last_propagation_steps = 0

func tms_events_json(events: seq[TmsEvent]): JsonNode =
  result = newJArray()
  for ev in events:
    result.add(%*{"rule_id": ev.rule_id, "event": ev.event, "facts": ev.facts})

proc reactive_state_json_impl*(sess: ReactiveSession): JsonNode =
  var fact_keys = initHashSet[string]()
  for k in sess.user_facts.keys:
    fact_keys.incl(k)
  for k in sess.derived_facts.keys:
    fact_keys.incl(k)
  var all_facts = newJObject()
  for k in toSeq(fact_keys).sorted():
    all_facts[k] = if k in sess.user_facts: %sess.user_facts[k] else: %sess.derived_facts[k]

  var ordered = toSeq(sess.active_rules)
  ordered.sort(proc(a, b: int): int =
    result = cmp((sess.rules[b].salience, a), (sess.rules[a].salience, b)))

  var active_ids: seq[string] = @[]
  var alert_set = initHashSet[string]()
  var out_map = initTable[string, JsonNode]()
  var output_conflicts = newJArray()
  var active_prov = newJObject()

  template record_prov(key, cite, quote: string) =
    if cite.len > 0 or quote.len > 0:
      var node = newJObject()
      if cite.len > 0:
        node["citation"] = %cite
      if quote.len > 0:
        node["quote"] = %quote
      active_prov[key] = node

  template apply_output(oi: ReactiveOutput, src_id: string, sal: int) =
    var cand_node: JsonNode = nil
    if oi.from_bind.len > 0:
      let m = sess.get_meas(oi.from_bind)
      if m.ok:
        cand_node = %*{
          "value": round(m.val, output_round_digits), "unit": oi.unit,
          "rule_id": src_id, "salience": sal,
        }
    else:
      cand_node = %*{
        "value": oi.static_val, "unit": oi.unit, "rule_id": src_id, "salience": sal,
      }
    if cand_node != nil:
      if oi.name notin out_map:
        out_map[oi.name] = cand_node
      elif out_map[oi.name]["value"] != cand_node["value"]:
        let winner = out_map[oi.name]
        output_conflicts.add(%*{
          "output": oi.name, "winner_rule_id": winner["rule_id"],
          "winner_salience": winner["salience"], "winner_value": winner["value"],
          "overridden_rule_id": src_id, "overridden_salience": sal,
          "overridden_value": cand_node["value"],
          "same_salience": winner["salience"].getInt() == sal,
        })

  var out_sources: seq[tuple[neg_sal, kind, ridx: int, key: string]] = @[]
  for ri in ordered:
    template r: untyped = sess.rules[ri]
    active_ids.add(r.id)
    for al in r.alerts:
      alert_set.incl(al)
    record_prov(r.id, r.citation, r.quote)
    if r.outputs.len > 0:
      out_sources.add((-r.salience, 0, ri, r.id))

  for gid in sorted_keys(sess.ground_active):
    let ga = sess.ground_active[gid]
    active_ids.add(gid)
    for al in ga.alerts:
      alert_set.incl(al)
    record_prov(gid, ga.citation, ga.quote)
    if ga.outputs.len > 0:
      out_sources.add((-ga.salience, 1, ga.rule_idx, gid))

  out_sources.sort()
  for src in out_sources:
    if src.kind == 0:
      let r = sess.rules[src.ridx]
      for oi in r.outputs:
        apply_output(oi, r.id, r.salience)
    else:
      let ga = sess.ground_active[src.key]
      for oi in ga.outputs:
        apply_output(oi, ga.ground_id, ga.salience)
  active_ids.sort()

  var fact_conflicts = newJArray()
  var all_jkeys = initHashSet[string]()
  for k in sess.justifications.keys:
    all_jkeys.incl(k)
  for k in sess.ground_just.keys:
    all_jkeys.incl(k)
  for k in toSeq(all_jkeys).sorted():
    var entries: seq[tuple[neg_sal, kind, ridx: int, rid, val: string, sal: int]] = @[]
    for s in sess.justifications.getOrDefault(k, @[]):
      entries.add((-s.salience, 0, s.rule_idx, sess.rules[s.rule_idx].id, s.val, s.salience))
    for gs in sess.ground_just.getOrDefault(k, @[]):
      entries.add((-gs.salience, 1, 0, gs.ground_id, gs.val, gs.salience))
    if entries.len > 1:
      entries.sort()
      let w = entries[0]
      for s in entries[1 .. ^1]:
        if s.val != w.val:
          fact_conflicts.add(%*{
            "fact": k, "winner_rule_id": w.rid, "winner_salience": w.sal, "winner_value": w.val,
            "overridden_rule_id": s.rid, "overridden_salience": s.sal, "overridden_value": s.val,
            "same_salience": w.sal == s.sal,
          })

  var out_obj = newJObject()
  for k in sorted_keys(out_map):
    out_obj[k] = out_map[k]

  var suppressed_ids: seq[string] = @[]
  var suppressed_seen = initHashSet[int]()
  for hi in sess.active_rules:
    for lo in sess.rules[hi].supersedes_idxs:
      if lo notin sess.active_rules and lo notin suppressed_seen:
        suppressed_seen.incl(lo)
        if sess.eval_reactive_conditions(sess.rules[lo]):
          suppressed_ids.add(sess.rules[lo].id)
  suppressed_ids.sort()

  %*{
    "facts": all_facts, "derived_facts": tbl_to_json(sess.derived_facts),
    "derived_measurements": float_tbl_to_json(sess.derived_meas, cf_round_digits),
    "active_rules": active_ids, "suppressed_rules": suppressed_ids,
    "alerts": toSeq(alert_set).sorted(), "outputs": out_obj,
    "output_conflicts": output_conflicts, "fact_conflicts": fact_conflicts,
    "active_rule_provenance": active_prov, "tms_events": tms_events_json(sess.events),
    "alpha_stats": {
      "num_rules": sess.rules.len, "indexed_fact_keys": sess.fact_alpha.len,
      "indexed_meas_keys": sess.meas_alpha.len, "num_binds": sess.binds.len,
      "last_evaluated_rules": sess.last_evaluated_rules,
      "last_propagation_steps": sess.last_propagation_steps,
    },
  }

proc reactive_update_impl*(
  sess: ReactiveSession, assert_json, retract_json, meas_json: string,
  retract_meas_json: string = "",
): JsonNode =
  sess.last_evaluated_rules = 0
  sess.last_propagation_steps = 0
  var dirty_rules = initHashSet[int]()
  var dirty_meas = initHashSet[string]()

  template mark_dirty(alpha: Table[string, seq[int]], key: string) =
    for ri in alpha.getOrDefault(key, @[]):
      dirty_rules.incl(ri)

  if not sess.initialized:
    sess.initialized = true
    for i in sess.vacuously_eligible:
      dirty_rules.incl(i)

  if assert_json.len > 0:
    let an = parseJson(assert_json)
    if an.kind == JObject:
      for k, v in an.pairs:
        sess.user_facts[k] = json_as_str(v)
        mark_dirty(sess.fact_alpha, k)
    elif an.kind == JArray:
      for item in an.items:
        let k = item.getStr()
        sess.user_facts[k] = "true"
        mark_dirty(sess.fact_alpha, k)

  if retract_json.len > 0:
    let rn = parseJson(retract_json)
    if rn.kind == JArray:
      for item in rn.items:
        let k = item.getStr()
        if k in sess.user_facts:
          sess.user_facts.del(k)
          mark_dirty(sess.fact_alpha, k)

  if meas_json.len > 0:
    let mn = parseJson(meas_json)
    if mn.kind == JObject:
      for k, v in mn.pairs:
        sess.measurements[k] = get_finite_float(v, "reactive." & k)
        dirty_meas.incl(k)
        mark_dirty(sess.meas_alpha, k)

  if retract_meas_json.len > 0:
    let rmn = parseJson(retract_meas_json)
    if rmn.kind == JArray:
      for item in rmn.items:
        let k = item.getStr()
        if k in sess.measurements:
          sess.measurements.del(k)
          dirty_meas.incl(k)
          mark_dirty(sess.meas_alpha, k)

  if dirty_meas.len > 0:
    sess.recompute_binds(dirty_meas, dirty_rules)
  if sess.pattern_rules.len == 0 and sess.fact_agg_binds.len == 0:
    sess.propagate_reactive(dirty_rules)
  else:
    for _ in 0 ..< max_tms_steps:
      if dirty_rules.len > 0:
        sess.propagate_reactive(dirty_rules)
        dirty_rules.clear()
      var pat_changed = initHashSet[string]()
      if sess.pattern_rules.len > 0:
        pat_changed = sess.eval_pattern_fixpoint()
        for fk in pat_changed:
          for ri in sess.fact_alpha.getOrDefault(fk, @[]):
            if ri in sess.active_rules or sess.has_all_positive_facts(sess.rules[ri]):
              dirty_rules.incl(ri)
      var agg_changed = initHashSet[string]()
      if sess.fact_agg_binds.len > 0:
        agg_changed = sess.recompute_fact_agg_binds(dirty_rules)
        if agg_changed.len > 0:
          sess.recompute_binds(agg_changed, dirty_rules)
      if dirty_rules.len == 0 and pat_changed.len == 0 and agg_changed.len == 0:
        break
  reactive_state_json_impl(sess)

proc reactive_snapshot_impl*(sess: ReactiveSession): JsonNode =
  var just_obj = newJObject()
  for k in sorted_keys(sess.justifications):
    var sup_arr = newJArray()
    for s in sess.justifications[k]:
      sup_arr.add(%*{"rule_id": sess.rules[s.rule_idx].id, "salience": s.salience, "value": s.val})
    just_obj[k] = sup_arr

  result = %*{
    "schema_version": 1, "initialized": sess.initialized,
    "last_evaluated_rules": sess.last_evaluated_rules,
    "last_propagation_steps": sess.last_propagation_steps,
    "user_facts": tbl_to_json(sess.user_facts), "derived_facts": tbl_to_json(sess.derived_facts),
    "measurements": float_tbl_to_json(sess.measurements),
    "derived_measurements": float_tbl_to_json(sess.derived_meas),
    "active_rules": toSeq(sess.active_rules).mapIt(sess.rules[it].id).sorted(),
    "justifications": just_obj, "tms_events": tms_events_json(sess.events),
  }
  if sess.ground_active.len > 0:
    var ga_arr = newJArray()
    for gid in sorted_keys(sess.ground_active):
      let ga = sess.ground_active[gid]
      var a_obj = newJObject()
      for af in ga.asserted:
        a_obj[af.key] = %af.val
      var ga_node = %*{
        "ground_id": ga.ground_id, "rule_id": ga.rule_id, "salience": ga.salience,
        "asserted": a_obj, "alerts": ga.alerts, "citation": ga.citation, "quote": ga.quote,
      }
      if ga.outputs.len > 0:
        var o_arr = newJArray()
        for o in ga.outputs:
          o_arr.add(%*{"name": o.name, "from_bind": o.from_bind, "unit": o.unit, "value": o.static_val})
        ga_node["outputs"] = o_arr
      ga_arr.add(ga_node)
    result["ground_active"] = ga_arr

proc reactive_restore_impl*(sess: ReactiveSession, snap_json: string, recompute: bool = false): JsonNode =
  let snap = parseJson(snap_json)
  if snap.kind != JObject:
    fail("reactive snapshot must be a json object")

  var id_to_idx = initTable[string, int]()
  for i, r in sess.rules:
    id_to_idx[r.id] = i

  if recompute:
    sess.reset_reactive_session()
    return reactive_update_impl(
      sess, opt_json_obj_str(snap, "user_facts"), "", opt_json_obj_str(snap, "measurements")
    )

  var restored_active = initHashSet[int]()
  var restored_just = initTable[string, seq[TmsSupport]]()
  if snap.hasKey("active_rules"):
    for item in snap["active_rules"].items:
      let rule_id = item.getStr()
      if rule_id notin id_to_idx:
        fail(
          "reactive snapshot references unknown rule_id '" & rule_id &
            "' (pass recompute=true to migrate)"
        )
      restored_active.incl(id_to_idx[rule_id])

  if snap.hasKey("justifications") and snap["justifications"].kind == JObject:
    for k, arr in snap["justifications"].pairs:
      var supports: seq[TmsSupport] = @[]
      for item in arr.items:
        let rule_id = item["rule_id"].getStr()
        if rule_id notin id_to_idx:
          fail(
            "reactive snapshot justification references unknown rule_id '" & rule_id &
              "' (pass recompute=true to migrate)"
          )
        let ri = id_to_idx[rule_id]
        supports.add(TmsSupport(
          rule_idx: ri,
          salience: item.getOrDefault("salience").getInt(sess.rules[ri].salience),
          val: item.getOrDefault("value").getStr("true"),
        ))
      if supports.len > 0:
        restored_just[k] = supports

  sess.reset_reactive_session()
  sess.initialized = snap.getOrDefault("initialized").getBool(true)
  sess.last_evaluated_rules = snap.getOrDefault("last_evaluated_rules").getInt(0)
  sess.last_propagation_steps = snap.getOrDefault("last_propagation_steps").getInt(0)

  template load_str_tbl(dst: var Table[string, string], field: string) =
    if snap.hasKey(field) and snap[field].kind == JObject:
      for k, v in snap[field].pairs:
        dst[k] = json_as_str(v)

  template load_float_tbl(dst: var Table[string, float64], field: string) =
    if snap.hasKey(field) and snap[field].kind == JObject:
      for k, v in snap[field].pairs:
        dst[k] = get_finite_float(v, "snapshot." & field & "." & k)

  load_str_tbl(sess.user_facts, "user_facts")
  load_str_tbl(sess.derived_facts, "derived_facts")
  load_float_tbl(sess.measurements, "measurements")
  load_float_tbl(sess.derived_meas, "derived_measurements")

  sess.active_rules = restored_active
  sess.justifications = restored_just
  if snap.hasKey("ground_active") and snap["ground_active"].kind == JArray:
    for item in snap["ground_active"].items:
      let gid = item["ground_id"].getStr()
      let rid = item.getOrDefault("rule_id").getStr("")
      let sal = item.getOrDefault("salience").getInt(0)
      var ga_asserted: seq[tuple[key, val: string]] = @[]
      if item.hasKey("asserted") and item["asserted"].kind == JObject:
        for fk, fv in item["asserted"].pairs:
          let vs = json_as_str(fv)
          ga_asserted.add((fk, vs))
          sess.ground_just.mgetOrPut(fk, @[]).add((gid, sal, vs))
      var ga_outs: seq[ReactiveOutput] = @[]
      if item.hasKey("outputs") and item["outputs"].kind == JArray:
        for oi in item["outputs"].items:
          ga_outs.add(ReactiveOutput(
            name: oi.getOrDefault("name").getStr(""),
            from_bind: oi.getOrDefault("from_bind").getStr(""),
            unit: oi.getOrDefault("unit").getStr(""),
            static_val: oi.getOrDefault("value").getStr(""),
          ))
      sess.ground_active[gid] = GroundAct(
        ground_id: gid, rule_id: rid, rule_idx: id_to_idx.getOrDefault(rid, -1), salience: sal,
        asserted: ga_asserted, alerts: opt_str_seq(item, "alerts"), outputs: ga_outs,
        citation: item.getOrDefault("citation").getStr(""), quote: item.getOrDefault("quote").getStr(""),
      )
  if snap.hasKey("tms_events") and snap["tms_events"].kind == JArray:
    for item in snap["tms_events"].items:
      sess.events.add(TmsEvent(
        rule_id: item.getOrDefault("rule_id").getStr(""),
        event: item.getOrDefault("event").getStr(""),
        facts: opt_str_seq(item, "facts"),
      ))

  reactive_state_json_impl(sess)

# public summary helpers

proc backward_stats*(kb: BackwardKB): JsonNode =
  %*{
    "name": kb.name,
    "version": kb.version,
    "num_contexts": kb.contexts.len,
    "num_parameters": kb.params.len,
    "num_rules": kb.rules.len,
  }

proc hypothesis_stats*(kb: HypothesisKB): JsonNode =
  %*{
    "name": kb.name,
    "version": kb.version,
    "num_findings": kb.findings.len,
    "num_hypotheses": kb.hypotheses.len,
    "num_rules": kb.rules.len,
    "num_computed_metrics": kb.computed_metrics.len,
    "bitset_words": kb.num_words,
  }

proc reactive_stats*(sess: ReactiveSession): JsonNode =
  %*{
    "num_rules": sess.rules.len,
    "num_binds": sess.binds.len,
    "num_fact_keys": sess.fact_alpha.len,
    "num_meas_keys": sess.meas_alpha.len,
  }

# nimpy exports

when appType == "lib":
  const default_top_k_questions = 5
  var g_backward_kbs: seq[BackwardKB] = @[]
  var g_hypothesis_kbs: seq[HypothesisKB] = @[]
  var g_reactive_sessions: seq[ReactiveSession] = @[]

  proc check_handle[T](store: seq[T], handle: int, label: string) {.inline.} =
    if handle < 0 or handle >= store.len:
      fail("invalid " & label & " engine handle: " & $handle)

  proc create_backward_engine(kb_json: string): int {.exportpy.} =
    result = g_backward_kbs.len
    g_backward_kbs.add(compile_backward_kb(kb_json))

  proc reload_backward_engine(handle: int, kb_json: string): bool {.exportpy.} =
    check_handle(g_backward_kbs, handle, "backward")
    g_backward_kbs[handle] = compile_backward_kb(kb_json)
    true

  proc backward_consult_json(
    handle: int, facts_json: string = "{}", goals_json: string = "[]", interactive: bool = false,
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
      "name": kb.name, "version": kb.version, "num_findings": kb.findings.len,
      "num_hypotheses": kb.hypotheses.len, "num_rules": kb.rules.len,
      "num_computed_metrics": kb.computed_metrics.len, "bitset_words": kb.num_words,
    })

  proc hypothesis_infer_json(
    handle: int, case_json: string, config_json: string = "",
    top_k_questions: int = default_top_k_questions, max_cost: int = max_cost_tier,
  ): string {.exportpy.} =
    check_handle(g_hypothesis_kbs, handle, "hypothesis")
    $infer_hypothesis_impl(
      g_hypothesis_kbs[handle], case_json, config_json, top_k_questions, max_cost
    )

  proc hypothesis_backward_chain_json(handle: int, goal_id: string, case_json: string): string {.exportpy.} =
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
    handle: int, assert_json: string = "", retract_json: string = "",
    meas_json: string = "", retract_meas_json: string = "",
  ): string {.exportpy.} =
    check_handle(g_reactive_sessions, handle, "reactive")
    $reactive_update_impl(
      g_reactive_sessions[handle], assert_json, retract_json, meas_json, retract_meas_json
    )

  proc reactive_state_json(handle: int): string {.exportpy.} =
    check_handle(g_reactive_sessions, handle, "reactive")
    $reactive_state_json_impl(g_reactive_sessions[handle])

  proc reactive_snapshot_json(handle: int): string {.exportpy.} =
    check_handle(g_reactive_sessions, handle, "reactive")
    $reactive_snapshot_impl(g_reactive_sessions[handle])

  proc reactive_restore_json(handle: int, state_json: string, recompute: bool = false): string {.exportpy.} =
    check_handle(g_reactive_sessions, handle, "reactive")
    $reactive_restore_impl(g_reactive_sessions[handle], state_json, recompute)

when isMainModule and appType != "lib":
  let backward_kb = compile_backward_kb("""{
    "contexts": [{"name": "p", "goals": ["out"]}],
    "parameters": [
      {"context": "p", "name": "x", "kind": "bool", "ask_first": true},
      {"context": "p", "name": "out", "kind": "string", "ask_first": false}
    ],
    "rules": [{
      "id": "B1", "cf": 0.9,
      "premises": [{"context": "p", "param": "x", "op": "==", "value": true}],
      "conclusions": [{"context": "p", "param": "out", "value": "ok"}]
    }]
  }""")
  let backward_out = backward_consult_impl(backward_kb, """{"p.x": true}""", """["p.out"]""", true)
  assert backward_out["goal_findings"]["p.out"][0]["value"].getStr() == "ok"

  let hyp_kb = compile_hypothesis_kb("""{
    "findings": {"a": {}},
    "hypotheses": {
      "h1": {"conclude_threshold": 0.5, "profile": [{"finding_id": "a", "evoking": 5, "frequency": 5}]}
    },
    "rules": [{
      "id": "H1", "conditions": [{"finding_id": "a", "op": "present"}],
      "target_hypothesis_id": "h1", "cf": 0.9
    }]
  }""")
  assert infer_hypothesis_impl(hyp_kb, """{"present": ["a"]}""", "", 3, 5)["concluded_hypotheses"].len == 1

  let reactive_sess = compile_reactive_session("""{
    "rules": [{
      "id": "R1", "salience": 10,
      "conditions": [{"key": "a", "op": "present"}], "alerts": ["A1"]
    }]
  }""")
  assert reactive_update_impl(reactive_sess, """["a"]""", "", "")["alerts"][0].getStr() == "A1"
  echo "expert_engine.nim smoke ok"
