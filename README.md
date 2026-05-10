# Fuse

**A general-purpose compute engine for CPU, GPU, and clusters — built in Mojo.**
**RDD scheduling meets Halide-style kernel fusion. Native on Apple Silicon.**

---

## Proof of concept

Five working examples demonstrate the core thesis. Four apply the pipeline `filter(>3) → map(*2) → filter(<15)` to `[1..8]`, producing `[8, 10, 12, 14]`. The fifth runs a full ETL pipeline with join and group-by:

| Example | Command | Architecture | Passes | Intermediates |
|---------|---------|-------------|--------|---------------|
| `hello_fuse` | `pixi run run-hello` | Monolithic struct, hardcoded ops | 1 | 0 |
| `hello_rdd` | `pixi run run-rdd` | RDD trait + generic parent chain + op descriptors | 4 | 3 |
| `kernel_forge_poc` | `pixi run run-kf` | RDD trait + **compile-time fusion** via `comptime` + `@parameter` | 1 | 0 |
| `hello_gpu` | `pixi run run-gpu` | Compile-time fusion + **GPU execution** via `parallelize` | 1 | 0 |
| `etl_pipeline` | `pixi run run-etl` | **ETL**: filter → join → map → group-by-aggregate | 4 | 3 |

**Proven:** The RDD architecture compiles in Mojo 1.0. Compile-time kernel fusion works using only Mojo primitives — no string generation, no Metal compiler, no JIT. The Mojo compiler IS the KernelForge.

**Not yet proven:** auto-extraction of ops from DAG, streaming execution, GPU join/group-by, multi-partition, distribution. See the [roadmap](book/STEPS.md).

Full walkthrough: [Tutorial 1 — Fused kernel](book/TUTORIAL.md) · [Tutorial 2 — RDD architecture](book/TUTORIAL_RDD.md) · [Tutorial 3 — KernelForge](book/TUTORIAL_KF.md) · [Tutorial 4 — GPU execution](book/TUTORIAL_GPU.md) · [Tutorial 5 — ETL pipeline](book/TUTORIAL_ETL.md)

---

## The problem

You have data. You want to process it — filter, map, aggregate, join, transform. You want it fast. You want it on GPU when available, CPU when not, and across machines when one isn't enough. You want to write the pipeline once.

What you get today:

| Tool | GPU | Distributed | Apple Silicon |
|------|-----|-------------|---------------|
| Apache Spark | ✗ (CPU only) | ✓ | JVM overhead, no Metal |
| RAPIDS cuDF | ✓ (NVIDIA only) | Via Dask | ✗ (no CUDA) |
| Polars | ✗ (CPU only) | ✗ | ✓ |
| DuckDB | ✗ (CPU only) | ✗ | ✓ |
| MLX | ✓ (Apple GPU) | ✗ | ✓ |
| Ray | Partial | ✓ | No Metal backend |

Fuse fills the gap: **GPU-native, distributed, Apple Silicon-first, with the same API at every scale.**

---

## Architecture

Fuse combines two ideas:

1. **RDD** (Resilient Distributed Dataset) from Apache Spark — a lazy DAG of partitioned collections where transformations build a graph and actions trigger execution.

2. **Staged kernel compilation** from Halide — separate *what* you compute from *how* it runs. Fuse walks the operation DAG and fuses it into a single kernel.

```
                         ┌─────────────────────────────┐
                         │      RDD DAG                │
                         │  base.filter().map()        │
                         │  .filter().collect()        │
                         └─────────────┬───────────────┘
                                       │
                         ┌─────────────▼───────────────┐
                         │       KernelForge           │
                         │  • Walk parent chain        │
                         │  • Extract op descriptors   │
                         │  • Fuse into one kernel     │
                         └─────────────┬───────────────┘
                                       │
                          ┌────────────┼────────────┐
                          │            │            │
                     ┌────▼────┐  ┌────▼────┐  ┌───▼───┐
                     │ comptime│  │@parameter│  │ Mojo  │
                     │   ops   │  │  apply   │  │  MLIR │
                     └────┬────┘  └────┬────┘  └───┬───┘
                          │            │            │
                          └────────────┼────────────┘
                                       │
                          ┌────────────┼────────────┐
                          │            │            │
                     ┌────▼────┐  ┌────▼────┐  ┌───▼───┐
                     │  Metal  │  │  CUDA   │  │  SIMD │
                     │  (GPU)  │  │  (GPU)  │  │ (CPU) │
                     └─────────┘  └─────────┘  └───────┘
```

**KernelForge does not generate Metal strings.** It uses Mojo's `comptime` and `@parameter` to let the existing compiler fold operations into a fused kernel. The same Mojo loop lowers to Metal, CUDA, or SIMD through MLIR.

---

## How KernelForge works

Operations are data structs (the Halide model):

```mojo
@fieldwise_init
struct OpFilter(Movable, ImplicitlyCopyable):
    var threshold: Float64
    var less_than: Bool

@fieldwise_init
struct OpMap(Movable, ImplicitlyCopyable):
    var factor: Float64
```

`@parameter` functions know how to apply one operation to one value:

```mojo
@parameter
def apply_filter(op: OpFilter, val: Float64) -> StepResult:
    var keep = val < op.threshold if op.less_than else val > op.threshold
    return StepResult(keep, val)

@parameter
def apply_map(op: OpMap, val: Float64) -> StepResult:
    return StepResult(True, val * op.factor)
```

The fused kernel takes ops as comptime generic parameters. The compiler inlines, folds, and generates one loop:

```mojo
def kernel_forge_collect[
    f1: OpFilter, m1: OpMap, f2: OpFilter
](base: BaseRDD) -> List[Float64]:
    var result = List[Float64]()
    var source = base.collect()
    for i in range(len(source)):
        var x = source[i]
        var r1 = apply_filter(f1, x)     # inlined + folded
        if r1.keep:
            var r2 = apply_map(m1, r1.value)
            var r3 = apply_filter(f2, r2.value)
            if r3.keep:
                result.append(r3.value)
    return result^

# Call site (named closure constructors):
comptime f1 = fil_gt(3.0)    # x > 3
comptime m1 = map_mul(2.0)   # x * 2
comptime f2 = fil_lt(15.0)   # x < 15
var result = kernel_forge_collect[f1, m1, f2](base)
```

The generated code is equivalent to:

```mojo
for each element:
    if x > 3.0:        // fil_gt(3.0)
        y = x * 2.0    // map_mul(2.0)
        if y < 15.0:   // fil_lt(15.0)
            result.append(y)
```

One pass, zero intermediate arrays. No string generation, no JIT, no separate compiler.

---

## Three tiers, one API

Fuse scales by changing how you construct the data source — not by changing your pipeline.

### Tier 1 — Eager parallel collections (single machine)

Operations execute immediately. The compiler fuses the chain. The 90% case.

### Tier 2 — Lazy RDD DAG (single machine, out-of-core)

Transformations build a DAG. Actions trigger fused execution. KernelForge walks the parent chain and generates the fused kernel. Spills to unified memory under pressure.

### Tier 3 — Distributed (Thunderbolt cluster)

Same RDD API. Partitions scatter across Macs. Shuffle runs over Thunderbolt DMA — no serialization, microsecond latency, 80 Gbps throughput. TCP fallback for Ethernet clusters.

---

## Running the examples

```bash
git clone https://github.com/littleworld/fuse
cd fuse
pixi install
pixi run run-hello    # hand-written fused kernel
pixi run run-rdd      # trait-based recursive DAG
pixi run run-kf       # comptime KernelForge fusion
pixi run run-gpu      # GPU-accelerated fused kernel
pixi run run-etl      # ETL pipeline with join + group-by
```

All produce consistent output.

---

## Project status

**Pre-alpha. Concept proven on CPU and GPU. Distribution and advanced GPU operations (join, group-by) not yet implemented.**

| Milestone | Status |
|-----------|--------|
| RDD trait + FilterRDD / MapRDD / BaseRDD | **Working** (`hello_rdd`) |
| Operation descriptors (Halide model) | **Working** (`OpFilter`, `OpMap`, `OpJoin`, `OpGroupBy`) |
| Compile-time kernel fusion | **Working** (`kernel_forge_poc`) |
| GPU execution (Metal via `parallelize`) | **Working** (`hello_gpu`) |
| ETL pipeline (filter, join, map, group-by) | **Working** (`etl_pipeline`) |
| Auto-extract ops from DAG | Planned (needs comptime reflection or flat op list) |
| Streaming iterators (no intermediate allocs) | Planned |
| GPU join/group-by (atomics) | Planned |
| Multi-partition parallelism | Planned |
| Distribution (Thunderbolt DMA) | Planned |
| DataFrames / SQL layer | Planned |
| Domain packages (audio, ML, graph) | Planned |

---

## Domain specializations

Specialized operations on the same RDD substrate:

```
fuse            — core RDD, KernelForge, shuffle engine
fuse-dataframe  — schema-aware tables, SQL optimizer
fuse-signal     — FFT, convolution, filters (audio, radio, sensor)
fuse-image      — convolve, morphology, color transforms
fuse-graph      — Pregel, PageRank, connected components
fuse-ml         — gradient descent, autodiff, tensor operations
```

---

## Why Mojo

Mojo is the first language where the entire stack — GPU kernels, optimizer, scheduler, API — can be written in one language targeting multiple devices.

- **MLIR backend** lowers to Metal (Apple GPU), CUDA (NVIDIA), and SIMD (CPU) from the same source.
- **`comptime` + `@parameter`** enable compile-time kernel fusion without string generation or JIT.
- **Ownership and borrowing** eliminate GC pauses — predictable latency for GPU dispatch.
- **Generic structs with trait bounds** (`Parent: RDD & ImplicitlyCopyable & Movable`) encode the DAG at compile time.
- **`@fieldwise_init`** auto-generates constructors, copy, and move for data structs.

---

## Prior art

- **Apache Spark** (Zaharia et al., 2012–) — RDD, lazy DAG, lineage, Catalyst optimizer
- **Halide** (Ragan-Kelley et al., 2012–) — algorithm/schedule separation, automatic tiling and fusion
- **TVM** (Chen et al., 2018–) — ML compiler stack, multi-target code generation
- **RAPIDS cuDF** (NVIDIA, 2017–) — GPU DataFrame, Arrow-native, CUDA kernels
- **MLX** (Apple, 2023–) — unified memory GPU arrays, Metal compute
- **Ray** (Moritz et al., 2018–) — distributed task graph, Plasma object store
- **Rayon** (Rust, 2015–) — parallel iterators, work-stealing, zero-cost abstractions
- **Mojo** (Modular, 2023–) — MLIR-native language, compile-time metaprogramming, GPU targets

---

## Contributing

Areas where contributors can have immediate impact:

- **Stream-based execution** — replace `collect()` returning `List` with `Stream`/`Iterator` for zero-intermediate execution
- **Auto-extract ops from DAG** — walk the parent chain at compile time and collect op descriptors
- **GPU join and group-by** — add GPU atomics to `hash_join` and `group_by_to_rows` for full-ETL GPU execution
- **Benchmark suite** — comparative performance vs Polars, cuDF, Spark on Apple Silicon
- **Domain packages** — fuse-signal, fuse-ml, fuse-graph

See the [roadmap](ROADMAP.md) for the vision, [detailed plan](book/STEPS.md) for next steps, and [tutorials](book/) for architecture walkthroughs.

---

## License

Apache 2.0

---

*"The DAG is the algorithm. The kernel is the schedule. The Mojo compiler is the KernelForge."*
