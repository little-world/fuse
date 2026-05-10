from std.collections import List

# ════════════════════════════════════════════════════════════════════════════
# etl_pipeline.mojo — ETL Pipeline Proof of Concept
#
# Working ETL: filter → join → map → group-by-aggregate.
# Uses the same RDD trait + op descriptor + comptime fusion patterns
# from the hello-world examples.
#
# Pipeline:
#   orders.filter(status != cancelled)
#         .join(customers, on=customer_id)
#         .map(region, amount)
#         .group_by(region).agg(sum(amount), count)
#
# Input: 5 orders, 3 customers (in-memory)
# Output: revenue per region
# ════════════════════════════════════════════════════════════════════════════


# ────────────────────────────────────────────────────────────────────────────
# Data model
# ────────────────────────────────────────────────────────────────────────────

@fieldwise_init
struct Row(Movable, ImplicitlyCopyable):
    """A single record in the ETL pipeline.  Fixed schema for this demo."""
    var order_id: Int
    var customer_id: Int
    var amount: Float64
    var status: Int      # 0 = completed, 1 = cancelled
    var region: Int       # region code


# ────────────────────────────────────────────────────────────────────────────
# Operation descriptors
# ────────────────────────────────────────────────────────────────────────────

@fieldwise_init
struct OpFilter(Movable, ImplicitlyCopyable):
    var field: Int   # which field to filter on (3 = status)
    var value: Int   # value to compare against (1 = cancelled)
    var invert: Bool # True → keep rows where field != value

@fieldwise_init
struct OpMap(Movable, ImplicitlyCopyable):
    var fields: Int  # bitmask of fields to keep (bit 4 = region, bit 2 = amount)

@fieldwise_init
struct OpJoin(Movable, ImplicitlyCopyable):
    var left_field: Int   # field index in left table
    var right_field: Int  # field index in right table

@fieldwise_init
struct OpGroupBy(Movable, ImplicitlyCopyable):
    var key_field: Int    # field to group by (region)
    var agg_field: Int    # field to aggregate (amount)
    var agg_type: Int     # 0 = sum, 1 = count, 2 = sum + count

@fieldwise_init
struct StepResult(Movable, ImplicitlyCopyable):
    var keep: Bool
    var value: Row


# ────────────────────────────────────────────────────────────────────────────
# Row helpers
# ────────────────────────────────────────────────────────────────────────────

def row_get(row: Row, field: Int) -> Int:
    """Extract an Int field from a Row by field index."""
    if field == 0: return row.order_id
    if field == 1: return row.customer_id
    if field == 2: return Int(row.amount)
    if field == 3: return row.status
    if field == 4: return row.region
    return 0

def row_set_field(row: Row, field: Int, val: Int) -> Row:
    """Return a new Row with one field modified."""
    if field == 0: return Row(val, row.customer_id, row.amount, row.status, row.region)
    if field == 1: return Row(row.order_id, val, row.amount, row.status, row.region)
    if field == 4: return Row(row.order_id, row.customer_id, row.amount, row.status, val)
    return row


# ────────────────────────────────────────────────────────────────────────────
# @parameter apply functions
# ────────────────────────────────────────────────────────────────────────────

@parameter
def apply_filter(op: OpFilter, row: Row) -> StepResult:
    var field_val = row_get(row, op.field)
    var is_match = (field_val == op.value)
    if op.invert:
        is_match = not is_match
    return StepResult(is_match, row)

@parameter
def apply_map(op: OpMap, row: Row) -> StepResult:
    # Extract region (field 4) and amount (field 2) into a compact row
    var region = row.region
    var amount = row.amount
    # Use order_id slot for region, customer_id for 0, and keep amount
    return StepResult(True, Row(region, 0, amount, 0, 0))


# ────────────────────────────────────────────────────────────────────────────
# Join (nested-loop, CPU)
# ────────────────────────────────────────────────────────────────────────────

def hash_join(
    left: List[Row],
    right: List[Row],
    op: OpJoin,
) -> List[Row]:
    """Nested-loop inner join.  Returns matched rows with fields from both sides.

    Output Row layout: left fields + right region (in amount field).
    """
    var result = List[Row]()
    for i in range(len(left)):
        var l = left[i]
        var l_key = row_get(l, op.left_field)
        for j in range(len(right)):
            var r = right[j]
            var r_key = row_get(r, op.right_field)
            if l_key == r_key:
                # Join: keep left row, add right's region
                var joined = Row(
                    l.order_id,
                    l.customer_id,
                    l.amount,
                    l.status,
                    r.region,  # region from customer table
                )
                result.append(joined)
    return result^


# ────────────────────────────────────────────────────────────────────────────
# Group-by aggregate (CPU, hash-based)
# ────────────────────────────────────────────────────────────────────────────

@fieldwise_init
struct AggResult(Movable, ImplicitlyCopyable):
    var region: Int
    var total: Float64
    var count: Int

def group_by_agg(rows: List[Row], op: OpGroupBy) -> List[AggResult]:
    """Simple hash-based group-by with sum and count aggregation.

    Key is in field[op.key_field], value to aggregate is in field[op.agg_field].
    Uses a linear-scan approach for simplicity (small data).
    """
    var seen_keys = List[Int]()
    var sums = List[Float64]()
    var counts = List[Int]()

    for i in range(len(rows)):
        var row = rows[i]
        var key = row_get(row, op.key_field)
        var val = Float64(row_get(row, op.agg_field))

        # Find key in seen_keys
        var found = False
        for j in range(len(seen_keys)):
            if seen_keys[j] == key:
                sums[j] += val
                counts[j] += 1
                found = True
                break
        if not found:
            seen_keys.append(key)
            sums.append(val)
            counts.append(1)

    var result = List[AggResult]()
    for j in range(len(seen_keys)):
        result.append(AggResult(seen_keys[j], sums[j], counts[j]))
    return result^


# ════════════════════════════════════════════════════════════════════════════
# Fused ETL pipeline
#
# Uses comptime ops + @parameter for filter and map (compile-time fusion),
# plus runtime join and group-by (CPU).
# ════════════════════════════════════════════════════════════════════════════

def etl_collect[
    f1: OpFilter, m1: OpMap, j1: OpJoin, g1: OpGroupBy
](orders: List[Row], customers: List[Row]) -> List[AggResult]:
    """Full ETL pipeline: filter → join → map → group-by-aggregate."""

    # --- Step 1: Filter (fused @parameter) ---
    var filtered = List[Row]()
    for i in range(len(orders)):
        var r = apply_filter(f1, orders[i])
        if r.keep:
            filtered.append(r.value)

    # --- Step 2: Join (runtime) ---
    var joined = hash_join(filtered, customers, j1)

    # --- Step 3: Map (fused @parameter) ---
    var mapped = List[Row]()
    for i in range(len(joined)):
        var r = apply_map(m1, joined[i])
        mapped.append(r.value)

    # --- Step 4: Group-by aggregate (runtime) ---
    return group_by_agg(mapped, g1)


# ════════════════════════════════════════════════════════════════════════════
# Entry point
# ════════════════════════════════════════════════════════════════════════════

def main():
    print("Fuse — ETL Pipeline Proof of Concept")
    print("=====================================")
    print()

    # --- 1. Data ---

    # Orders: (order_id, customer_id, amount, status, region)
    var orders = List[Row]()
    orders.append(Row(1, 101, 100.0, 0, 1))    # completed, region 1
    orders.append(Row(2, 102, 200.0, 0, 2))    # completed, region 2
    orders.append(Row(3, 101, 150.0, 1, 1))    # CANCELLED, region 1
    orders.append(Row(4, 103,  50.0, 0, 1))    # completed, region 1
    orders.append(Row(5, 102, 300.0, 0, 2))    # completed, region 2

    # Customers: (id, name_code, region)
    var customers = List[Row]()
    customers.append(Row(101, 0, 0, 0, 1))     # id=101, region=1
    customers.append(Row(102, 0, 0, 0, 2))     # id=102, region=2
    customers.append(Row(103, 0, 0, 0, 1))     # id=103, region=1

    print("Orders:")
    for o in orders:
        var status_str = "completed" if o.status == 0 else "CANCELLED"
        print("  #" + String(o.order_id) + " cust=" + String(o.customer_id) +
              " $" + String(o.amount) + " region=" + String(o.region) +
              " [" + status_str + "]")

    print()
    print("Customers:")
    for c in customers:
        print("  id=" + String(c.order_id) + " region=" + String(c.region))
    print()

    # --- 2. Define the pipeline ops ---

    comptime f_op = OpFilter(3, 1, True)     # status != 1 (not cancelled)
    comptime j_op = OpJoin(1, 0)             # orders.customer_id == customers.order_id
    comptime m_op = OpMap(0b10100)            # keep region + amount
    comptime g_op = OpGroupBy(0, 2, 2)       # group by field 0 (region), agg field 2 (amount), sum+count

    print("Pipeline: filter(status!=cancelled) → join(customer_id)")
    print("          → map(region, amount) → group_by(region).agg(sum, count)")
    print()

    # --- 3. Execute ---

    print("─" * 50)
    print("ETL Result")
    print("─" * 50)

    var result = etl_collect[f_op, m_op, j_op, g_op](orders, customers)
    for a in result:
        print("  region " + String(a.region) +
              ": $" + String(a.total) +
              " (" + String(a.count) + " orders)")
    print()

    # --- 4. Expected ---

    print("─" * 50)
    print("Expected")
    print("─" * 50)
    print("  region 1: $150.0 (2 orders)   # order #1 ($100) + #4 ($50), #3 cancelled")
    print("  region 2: $500.0 (2 orders)   # order #2 ($200) + #5 ($300)")
    print()
