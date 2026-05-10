from std.collections import List

# ────────────────────────────────────────────────────────────────────────────
# RDD — Concrete RDD for Float64
#
# Lazily records filter and map operations.  collect() and reduce() fuse
# all recorded operations into a single pass with no intermediate buffers.
#
# Mojo 1.0: @fieldwise_init auto-generates the fieldwise constructor.
# The *, copy: init provides ImplicitlyCopyable for List-containing structs.
# ────────────────────────────────────────────────────────────────────────────

@fieldwise_init
struct RDD(Movable, ImplicitlyCopyable):
    var data: List[Float64]
    var num_filters: Int
    var num_maps: Int

    def __init__(out self, *, copy: RDD):
        self.data = copy.data.copy()
        self.num_filters = copy.num_filters
        self.num_maps = copy.num_maps

    # --- Lazy transformations (record the operation, do not compute) ---

    def filter(self) -> Self:
        return Self(self.data.copy(), self.num_filters + 1, self.num_maps)

    def map(self) -> Self:
        return Self(self.data.copy(), self.num_filters, self.num_maps + 1)

    # --- Actions (trigger fused execution) ---

    def collect(self) -> List[Float64]:
        var result = List[Float64]()
        for i in range(len(self.data)):
            var x = self.data[i]
            # --- fused kernel body (filter → map → filter) ---
            if x > 3.0:
                var y = x * 2.0
                if y < 15.0:
                    result.append(y)
        return result^

    def reduce(self, init: Float64) -> Float64:
        var acc = init
        for i in range(len(self.data)):
            var x = self.data[i]
            if x > 3.0:
                var y = x * 2.0
                if y < 15.0:
                    acc += y
        return acc


# ────────────────────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────────────────────

def main():
    print("Fuse — RDD + Staged Kernel Compilation")
    print("=======================================")
    print()

    # --- 1.  Load data into a single partition ---

    var data = List[Float64]()
    data.append(1.0)
    data.append(2.0)
    data.append(3.0)
    data.append(4.0)
    data.append(5.0)
    data.append(6.0)
    data.append(7.0)
    data.append(8.0)

    print("Input:   [1 2 3 4 5 6 7 8]")
    print()

    # --- 2.  Build the lazy DAG ---

    var rdd = RDD(data^, 0, 0)
    rdd = rdd.filter()    # x > 3
    rdd = rdd.map()       # x * 2
    rdd = rdd.filter()    # x < 15

    print("Lazy DAG:  Source → filter(>3) → map(*2) → filter(<15)")
    print()

    # --- 3.  Fused collect() — one pass, no intermediate arrays ---

    print("─" * 40)
    print("Fused collect()")
    print("─" * 40)

    var collected = rdd.collect()
    var line = ""
    for i in range(len(collected)):
        line += String(collected[i]) + " "
    print("Result:  [" + line + "]")
    print()

    # --- 4.  Fused reduce() — one pass, no intermediate arrays ---

    print("─" * 40)
    print("Fused reduce() — sum")
    print("─" * 40)

    var sum = rdd.reduce(0.0)
    print("Result:  " + String(sum))
    print()

    # --- 5.  Partition metadata ---

    print("─" * 40)
    print("Partition")
    print("─" * 40)
    print("  [#0]  offset = 0  size = " + String(len(rdd.data)))
    print()

    # --- 6.  Why this matters ---

    print("─" * 40)
    print("Why fusion matters")
    print("─" * 40)
    print()
    print("Without Fuse (three passes, two intermediate arrays):")
    print("   1.  filter(>3) → intermediate array A")
    print("   2.  map(*2)    → intermediate array B")
    print("   3.  filter(<15) → final result")
    print()
    print("With Fuse (one pass, zero intermediate arrays):")
    print("   1.  for each element:")
    print("        if x > 3: y = x * 2")
    print("        if y < 15: append(y) / acc += y")
    print()
    print("Next steps:")
    print("   - Store function pointers instead of hardcoded ops")
    print("   - KernelForge: compile the DAG chain into Metal/SIMD")
    print("   - Multiple partitions across GPU cores")
    print("   - Thunderbolt shuffle between Mac mini nodes")
    print()
