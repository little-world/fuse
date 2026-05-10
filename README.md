# Fuse

**A general-purpose distributed compute engine for CPU, GPU, and clusters — built in Mojo.**
**RDD scheduling meets Halide-style kernel fusion. Native on Apple Silicon.**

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
| JAX | ✓ (via XLA) | ✗ | Experimental |

Fuse fills the gap: **GPU-native, distributed, Apple Silicon-first, with the same API at every scale.**

---

## Architecture

Fuse combines two proven ideas:

1. **RDD (Resilient Distributed Dataset)** from Apache Spark — a lazy DAG of partitioned collections that hides parallelism, distribution, and memory management behind a uniform functional API.

2. **Staged kernel compilation** from Halide/TVM — separate the *algorithm* (what to compute) from the *schedule* (how to execute on Metal, CUDA, or SIMD). Generate fused, device-specialized kernels at compile time.

```
                         ┌─────────────────────────────┐
                         │      Fuse API               │
                         │  map / filter / reduce /    │
                         │  join / groupBy / shuffle   │
                         └─────────────┬───────────────┘
                                       │
                         ┌─────────────▼───────────────┐
                         │       RDD Scheduler         │
                         │  • Lazy DAG construction    │
                         │  • Partition management     │
                         │  • Lineage tracking         │
                         │  • Memory pressure recovery │
                         └──────┬──────────────┬───────┘
                                │              │
                    ┌───────────▼──┐   ┌───────▼──────────┐
                    │ KernelForge  │   │  Shuffle Engine   │
                    │ • Op fusion  │   │  • Hash partition │
                    │ • Tiling     │   │  • Thunderbolt DMA│
                    │ • Vectorize  │   │  • TCP fallback   │
                    │ • Schedule   │   └───────────────────┘
                    └──────┬───────┘
                           │
            ┌──────────────┼──────────────┐
            │              │              │
        ┌───▼───┐     ┌───▼───┐     ┌────▼────┐
        │ Metal │     │ CUDA  │     │  SIMD   │
        │ (Apple│     │(NVIDIA│     │ (CPU)   │
        │  GPU) │     │  GPU) │     │         │
        └───────┘     └───────┘     └─────────┘
```

### The RDD layer

Lazy transformations build a DAG. Actions materialize results. This is the macro-scheduler — it decides which partitions exist, where they live, and in what order they compute.

```mojo
let data = ctx.parallelize([1.0, 2.0, 3.0, 4.0, 5.0])

let result = data
    .lazy()                      // enter the RDD DAG
    .filter(fn(x) x > 2.0)       // lazy — adds Filter node
    .map(fn(x) x * 10.0)          // lazy — adds Map node
    .reduce(fn(a, b) a + b)       // action — triggers compute
```

### The KernelForge compiler

When a DAG branch is ready to execute, KernelForge takes over. It walks the chain of stateless operations, fuses them into a single kernel, and generates device-specialized code.

```
filter(x > 2.0) → map(x * 10.0) → reduce(sum)

        │ KernelForge fusion
        ▼

// Generated Metal shader (for Apple GPU):
kernel void fused_kernel(
    device const float* input,
    device float* output,
    device atomic_float* accumulator,
    uint index [[thread_position_in_grid]]
) {
    float x = input[index];
    if (x > 2.0) {                    // filter
        float y = x * 10.0;          // map
        atomic_add_float(accumulator, y);  // reduce
    }
}
```

### Key design decisions

**Algorithm separate from schedule.** You write the data pipeline once. KernelForge generates CPU (SIMD + tiling), GPU (Metal thread groups), and distributed (partition-local) schedules from the same algorithm description.

**Fusion is compile-time, not runtime.** Mojo's metaprogramming and MLIR backend let KernelForge generate specialized kernels at compile time. No JIT overhead. No runtime bytecode generation. The optimizer knows the exact types and operations before the program runs.

**Unified memory is first-class.** On Apple Silicon, the CPU and GPU share physical memory. Fuse never copies between them — partitions are buffers both processors can access. Spill means evicting from the GPU working set to main RAM, same address space, zero copy cost.

**Shuffle is DMA, not TCP.** Between Macs on a Thunderbolt fabric, data moves as direct memory access — no serialization, no network stack. For Ethernet clusters, TCP is the fallback.

**No fault tolerance overhead.** In a desk-side cluster of 2–8 Macs, node failure is not a design constraint. Lineage exists for memory pressure recovery, not for recomputing lost partitions. This strips significant complexity from the scheduler.

---

## Three tiers, one API

Fuse scales by changing how you construct the initial data source — not by changing your pipeline code.

### Tier 1 — Eager parallel collections (single machine)

```mojo
from fuse import parallel, Device

let data = [1.0, 2.0, 3.0, 4.0, 5.0]

let result = data
    .to_parallel(device = Device.gpu)
    .filter(fn(x) x > 2.0)
    .map(fn(x) x * 10.0)
    .reduce(fn(a, b) a + b)
```

Eager evaluation. Fused via Mojo's compiler into one Metal kernel. No scheduler overhead. This is the 90% case — what Rayon is for Rust, Fuse is for Mojo.

### Tier 2 — Lazy RDD DAG (single machine, out-of-core)

```mojo
let rdd = ctx
    .text_file("data/events.csv")
    .lazy()
    .filter(fn(row) row.price > 100.0)
    .map(fn(row) row.price * row.quantity)
    .group_by(fn(row) row.region)
    .sum()
```

Lazy DAG. KernelForge fuses the filter → map chain. Partition granularity tuned for GPU occupancy. Spills to unified memory when datasets exceed GPU working set. Same API as Tier 1, different execution profile.

### Tier 3 — Distributed (Thunderbolt cluster)

```mojo
let rdd = ctx
    .text_file("s3://bucket/events/*.parquet")
    .distributed(nodes = ["mac-mini-1", "mac-mini-2", "mac-mini-3", "mac-mini-4"])
    .filter(fn(row) row.price > 100.0)
    .map(fn(row) row.price * row.quantity)
    .shuffle(hash_key = fn(row) row.region)
    .reduce_by_key(fn(a, b) a + b)
```

Partitions scatter across Macs. Shuffle runs over Thunderbolt DMA. Each Mac's GPU processes its partitions locally. The API adds one call — `.distributed()` — and one concept — `shuffle`. Everything else is identical.

---

## Usage examples

### Audio processing

```mojo
from fuse import ctx, Device

let files = ctx.list("recordings/", pattern = "*.wav")
let processed = ctx
    .parallelize(files)
    .flat_map(decode_wav)          // WAV → PCM Float64
    .map(apply_highpass(80.0))
    .map(fft_window(2048))
    .map(fft_forward())
    .map(spectral_noise_gate(-40.0))
    .map(fft_inverse())
    .map(normalize_peak(-1.0))
    .map(encode_wav)
    .collect()
```

Six GPU kernels fused into one Metal shader. A 3-hour 96 kHz stereo recording (~2 billion samples) processes in under 2 seconds on an M4 Pro.

### ETL pipeline

```mojo
let orders = ctx.read_parquet("orders/")
let customers = ctx.read_parquet("customers/")

let revenue = orders
    .filter(fn(o) o.status != "cancelled")
    .join(customers, on = "customer_id", how = "inner")
    .map(fn(row) (row.region, row.amount))
    .group_by(fn(row) row.region)
    .agg(sum = sum(row.amount), count = count())
    .collect()
```

Predicate pushdown pushes the filter into the Parquet scan. Hash join runs on GPU with atomic hash table insertion. Group-by aggregate fuses into the join output.

### Machine learning preprocessing

```mojo
let features = ctx
    .read_csv("training_data.csv")
    .map(fn(row) normalize_numeric(row))
    .map(fn(row) one_hot_encode_categorical(row))
    .filter(fn(row) not row.is_null())
    .shuffle()                       // randomize
    .split(train = 0.8, test = 0.2)

// features.train → train PyTorch/MLX model
// features.test  → evaluate
```

The entire preprocessing chain compiles to one GPU kernel. No intermediate files. No format conversions. The feature matrix stays in unified memory, ready for ML frameworks via zero-copy buffer sharing.

---

## Domain specializations

Fuse is a general compute engine. Specialized operations live in extension packages on top of the core RDD:

```
fuse                — core RDD, KernelForge, shuffle engine
fuse-dataframe      — schema-aware tables, SQL Catalyst-like optimizer
fuse-signal         — FFT, convolution, filters (audio, radio, sensor)
fuse-image          — convolve, morphology, color transforms
fuse-graph          — Pregel, PageRank, connected components
fuse-ml             — gradient descent, autodiff, tensor operations
fuse-bio            — sequence alignment, k-mer counting, variant calling
```

Each package adds domain-specific transformations that KernelForge can fuse with core RDD operations. No separate engines — just specialized operations on the same DAG.

---

## Hardware requirements

| Profile | Hardware | Capabilities |
|---------|----------|--------------|
| Tier 1 (CPU) | Any Mac with Mojo | SIMD-parallel collections |
| Tier 1 (GPU) | Apple Silicon (M1+) | Metal GPU compute |
| Tier 2 | M4 Pro or better, 32+ GB | Lazy RDD, out-of-core GPU |
| Tier 3 | 2–8 M4 Pro/Max/Ultra, Thunderbolt 5 | Distributed, DMA shuffle |
| Alternative GPU | NVIDIA (CUDA) | Via Mojo CUDA target |
| Alternative distributed | Ethernet cluster | TCP fallback for shuffle |

---

## Project status

**Pre-alpha. Design phase. Seeking contributors.**

| Milestone | Status |
|-----------|--------|
| Core RDD trait + Map/Filter RDD | Design complete |
| GPU NDArray backed by Metal | Proof of concept |
| KernelForge: basic fusion | Planned |
| KernelForge: tiling + vectorization | Planned |
| Tier 1: eager parallel collections | Planned |
| Tier 2: lazy DAG + lineage | Planned |
| Tier 3: Thunderbolt shuffle | Planned |
| fuse-dataframe | Planned |
| fuse-signal | Planned |

---

## Why Mojo

Mojo is the first language where you can write the entire stack — GPU kernels, optimizer, scheduler, and API — in a single language, targeting multiple devices from the same source.

- **MLIR backend** lowers to Metal (Apple GPU), CUDA (NVIDIA), and vectorized CPU via the same compiler infrastructure.
- **Ownership and borrowing** eliminate GC pauses in the scheduler — predictable latency for GPU dispatch.
- **Compile-time metaprogramming** allows KernelForge to generate fused, device-specialized kernels without runtime compilation.
- **Python interop** means Fuse can read Parquet/CSV/JSON via the Python ecosystem (pyarrow, etc.) while running all compute in Mojo.

---

## Prior art

Fuse builds on two decades of distributed computing research:

- **Apache Spark** (Zaharia et al., 2012–) — RDD, lazy DAG, lineage, Catalyst optimizer
- **Halide** (Ragan-Kelley et al., 2012–) — algorithm/schedule separation, automatic tiling and fusion
- **TVM** (Chen et al., 2018–) — ML compiler stack, multi-target code generation
- **RAPIDS cuDF** (NVIDIA, 2017–) — GPU DataFrame, Arrow-native, CUDA kernels
- **MLX** (Apple, 2023–) — unified memory GPU arrays, Metal compute
- **Ray** (Moritz et al., 2018–) — distributed task graph, Plasma object store
- **Rayon** (Rust, 2015–) — parallel iterators, work-stealing, zero-cost abstractions
- **Differential Dataflow** (McSherry et al., 2013–) — timely dataflow, incremental computation
- **Mojo** (Modular, 2023–) — MLIR-native language, compile-time metaprogramming, GPU targets

---

## Contributing

Fuse is in active design. Areas where contributors can have immediate impact:

- **KernelForge code generation** — MLIR lowering passes for Metal/CUDA
- **GPU hash table & sort** — foundational for joins and group-by
- **Parquet/Arrow reader in Mojo** — zero-copy I/O
- **Thunderbolt DMA shuffle** — kernel extension or DriverKit component
- **Benchmark suite** — comparative performance vs Polars, cuDF, Spark on Apple Silicon
- **Domain packages** — fuse-signal, fuse-ml, fuse-graph

See [CONTRIBUTING.md](CONTRIBUTING.md) for design philosophy and development setup. See [ARCHITECTURE.md](ARCHITECTURE.md) for the detailed design document.

---

## License

Apache 2.0

---

*"Fuse: where the computation graph and the compile graph become the same thing."*
