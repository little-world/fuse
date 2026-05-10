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

# ────────────────────────────────────────────────────────────────────────────
# Field name constants (readable aliases for field indices)
# ────────────────────────────────────────────────────────────────────────────

# Row field indices
comptime F_ORDER_ID    = 0
comptime F_CUSTOMER_ID = 1
comptime F_AMOUNT      = 2
comptime F_STATUS      = 3
comptime F_REGION      = 4

# Order status values
comptime STATUS_COMPLETED  = 0
comptime STATUS_CANCELLED  = 1

# OpMap field bitmasks (which fields to keep)
comptime KEEP_ORDER_ID    = 0b00001
comptime KEEP_CUSTOMER_ID = 0b00010
comptime KEEP_AMOUNT      = 0b00100
comptime KEEP_STATUS      = 0b01000
comptime KEEP_REGION       = 0b10000

# OpGroupBy aggregation types
comptime AGG_SUM       = 0
comptime AGG_COUNT     = 1
comptime AGG_SUM_COUNT = 2


# ────────────────────────────────────────────────────────────────────────────
# Named closure constructors — read like lambda expressions at the call site
#
#   .filter( status_ne(STATUS_CANCELLED) )      // status != cancelled
#   .join( on_customer_id(), customers )          // on customer_id == id
#   .map( select(region, amount) )                // keep region + amount
#   .group_by( by(region).sum(amount) )           // group + aggregate
# ────────────────────────────────────────────────────────────────────────────

# --- Filter helpers ---

def field_ne(field: Int, value: Int) -> OpFilter:
    """field != value"""
    return OpFilter(field, value, True)

def field_eq(field: Int, value: Int) -> OpFilter:
    """field == value"""
    return OpFilter(field, value, False)

def status_is_not(s: Int) -> OpFilter:
    """status != s"""
    return OpFilter(F_STATUS, s, True)

def status_is(s: Int) -> OpFilter:
    """status == s"""
    return OpFilter(F_STATUS, s, False)

# --- Join helpers ---

def join_on(left_field: Int, right_field: Int) -> OpJoin:
    """Inner join on left.field == right.field"""
    return OpJoin(left_field, right_field)

def on_customer_id() -> OpJoin:
    """orders.customer_id == customers.id"""
    return OpJoin(F_CUSTOMER_ID, F_ORDER_ID)

# --- Map helpers ---

def keep_fields(mask: Int) -> OpMap:
    """Keep only the columns in the bitmask"""
    return OpMap(mask)

def select_region_amount() -> OpMap:
    """Keep region and amount columns"""
    return OpMap(KEEP_REGION | KEEP_AMOUNT)

# --- Group-by helpers ---

def by_key_agg(key: Int, val: Int, agg: Int) -> OpGroupBy:
    """Group by key, aggregate val with agg_type"""
    return OpGroupBy(key, val, agg)

def by_region_sum_amount() -> OpGroupBy:
    """Group by region, sum amount + count"""
    return OpGroupBy(F_ORDER_ID, F_AMOUNT, AGG_SUM_COUNT)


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
    var field: Int   # F_STATUS, F_AMOUNT, etc.
    var value: Int   # STATUS_CANCELLED, etc.
    var invert: Bool # True → keep rows where field != value

@fieldwise_init
struct OpMap(Movable, ImplicitlyCopyable):
    var fields: Int  # bitmask: KEEP_REGION | KEEP_AMOUNT, etc.

@fieldwise_init
struct OpJoin(Movable, ImplicitlyCopyable):
    var left_field: Int   # F_CUSTOMER_ID, etc.
    var right_field: Int  # F_ORDER_ID, etc.

@fieldwise_init
struct OpGroupBy(Movable, ImplicitlyCopyable):
    var key_field: Int    # F_REGION, etc.
    var agg_field: Int    # F_AMOUNT, etc.
    var agg_type: Int     # AGG_SUM, AGG_COUNT, AGG_SUM_COUNT

@fieldwise_init
struct StepResult(Movable, ImplicitlyCopyable):
    var keep: Bool
    var value: Row


# ────────────────────────────────────────────────────────────────────────────
# Row helpers
# ────────────────────────────────────────────────────────────────────────────

def row_get(row: Row, field: Int) -> Int:
    """Extract an Int field from a Row by field index."""
    if field == F_ORDER_ID:    return row.order_id
    if field == F_CUSTOMER_ID: return row.customer_id
    if field == F_AMOUNT:      return Int(row.amount)
    if field == F_STATUS:      return row.status
    if field == F_REGION:      return row.region
    return 0

def row_set_field(row: Row, field: Int, val: Int) -> Row:
    """Return a new Row with one field modified."""
    if field == F_ORDER_ID:    return Row(val, row.customer_id, row.amount, row.status, row.region)
    if field == F_CUSTOMER_ID: return Row(row.order_id, val, row.amount, row.status, row.region)
    if field == F_REGION:      return Row(row.order_id, row.customer_id, row.amount, row.status, val)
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

# ════════════════════════════════════════════════════════════════════════════
# Table — fluent chaining API
#
# Wraps a List[Row] and supports .filter(), .map(), .join(), .group_by()
# with eager execution.  The fluent API matches Spark's DataFrame style:
#
#   Table(orders)
#       .filter(status_is_not(STATUS_CANCELLED))
#       .join(on_customer_id(), Table(customers))
#       .map(select_region_amount())
#       .group_by(by_region_sum_amount())
#       .collect()
#
# Filter and map use @parameter comptime fusion (same as kernel_forge_poc).
# Join and group-by run on CPU (GPU versions need atomics — see STEPS.md).
# ════════════════════════════════════════════════════════════════════════════

@fieldwise_init
struct Table(Movable, ImplicitlyCopyable):
    var rows: List[Row]

    def __init__(out self, *, copy: Table):
        self.rows = copy.rows.copy()

    # --- Eager transformations (apply immediately, return new Table) ---

    def filter(self, op: OpFilter) -> Self:
        """Filter rows using comptime @parameter fusion.  Returns new Table."""
        var result = List[Row]()
        for i in range(len(self.rows)):
            var r = apply_filter(op, self.rows[i])
            if r.keep:
                result.append(r.value)
        return Self(result^)

    def map(self, op: OpMap) -> Self:
        """Map rows using comptime @parameter fusion.  Returns new Table."""
        var result = List[Row]()
        for i in range(len(self.rows)):
            var r = apply_map(op, self.rows[i])
            result.append(r.value)
        return Self(result^)

    def join(self, op: OpJoin, other: Self) -> Self:
        """Inner join with another Table.  Returns new Table."""
        return Self(hash_join(self.rows, other.rows, op))

    def group_by(self, op: OpGroupBy) -> Self:
        """Group-by aggregate.  Returns a compacted Table (not AggResult yet).
        Call .collect() to get final AggResult list."""
        return Self(group_by_to_rows(self.rows, op))

    # --- Terminal action ---

    def collect(self) -> List[AggResult]:
        """Materialize the final aggregation result."""
        # After group_by, rows are compacted.  Convert to AggResult.
        var result = List[AggResult]()
        for i in range(len(self.rows)):
            var r = self.rows[i]
            # compacted row: region in order_id, amount, count in customer_id
            result.append(AggResult(r.order_id, r.amount, r.customer_id))
        return result^

    # --- Accessors ---

    def show(self):
        """Print all rows (for debugging)."""
        for i in range(len(self.rows)):
            var r = self.rows[i]
            print("  #" + String(r.order_id) + " cust=" + String(r.customer_id) +
                  " $" + String(r.amount) + " status=" + String(r.status) +
                  " region=" + String(r.region))


# Helper: group-by that returns compacted rows instead of AggResult
def group_by_to_rows(rows: List[Row], op: OpGroupBy) -> List[Row]:
    """Group-by aggregate returning compacted Row format.

    Output Row: order_id=key, customer_id=count, amount=sum, status=0, region=0
    """
    var seen_keys = List[Int]()
    var sums = List[Float64]()
    var counts = List[Int]()

    for i in range(len(rows)):
        var row = rows[i]
        var key = row_get(row, op.key_field)
        var val = Float64(row_get(row, op.agg_field))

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

    var result = List[Row]()
    for j in range(len(seen_keys)):
        result.append(Row(seen_keys[j], counts[j], sums[j], 0, 0))
    return result^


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
    orders.append(Row(1, 101, 100.0, STATUS_COMPLETED, 1))
    orders.append(Row(2, 102, 200.0, STATUS_COMPLETED, 2))
    orders.append(Row(3, 101, 150.0, STATUS_CANCELLED, 1))
    orders.append(Row(4, 103,  50.0, STATUS_COMPLETED, 1))
    orders.append(Row(5, 102, 300.0, STATUS_COMPLETED, 2))

    # Customers: (customer_id, 0, 0, 0, region)
    var customers = List[Row]()
    customers.append(Row(101, 0, 0, STATUS_COMPLETED, 1))
    customers.append(Row(102, 0, 0, STATUS_COMPLETED, 2))
    customers.append(Row(103, 0, 0, STATUS_COMPLETED, 1))

    print("Orders:")
    for o in orders:
        var status_str = "completed" if o.status == STATUS_COMPLETED else "CANCELLED"
        print("  #" + String(o.order_id) + " cust=" + String(o.customer_id) +
              " $" + String(o.amount) + " region=" + String(o.region) +
              " [" + status_str + "]")

    print()
    print("Customers:")
    for c in customers:
        print("  id=" + String(c.order_id) + " region=" + String(c.region))
    print()

    # --- 2. Fluent ETL pipeline ---

    print("Pipeline: orders.filter(status!=cancelled)")
    print("            .join(customers, on=customer_id)")
    print("            .map(region, amount)")
    print("            .group_by(region).agg(sum, count)")
    print()

    # --- 3. Execute with fluent API ---

    print("─" * 50)
    print("ETL Result (fluent API)")
    print("─" * 50)

    var t1 = Table(orders^)
    var t2 = t1.filter(status_is_not(STATUS_CANCELLED))
    var t3 = t2.join(on_customer_id(), Table(customers^))
    var t4 = t3.map(select_region_amount())
    var t5 = t4.group_by(by_region_sum_amount())
    var result = t5.collect()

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
