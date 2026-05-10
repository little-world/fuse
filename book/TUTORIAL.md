# Fuse Tutorial — Hello, Fusion

*A guided walkthrough of the Fuse framework through its minimal working example.*

---

## 1. What is Fuse?

Fuse is a general-purpose compute engine that runs on CPU, GPU, and clusters of
Apple Silicon Macs. It combines two ideas:

- **RDD** (Resilient Distributed Dataset) from Apache Spark — a lazy, partitioned
  collection where you chain transformations (`filter`, `map`, `reduce`) and they
  execute only when you ask for a result.

- **Staged kernel compilation** from Halide — separate *what* you compute from
  *how* it runs on the hardware. Fuse walks your chain of operations and fuses
  them into a single pass, with no intermediate arrays.

The result: you write a data pipeline once. Fuse runs it as one fused kernel on
Metal (Apple GPU), CUDA (NVIDIA), or SIMD (CPU) — and eventually across
multiple Macs over Thunderbolt.

### The problem Fuse solves

Without fusion, every operation in a pipeline creates an intermediate array:

```
filter(x > 3) → [4, 5, 6, 7, 8]          ← array A, allocated
map(x * 2)    → [8, 10, 12, 14, 16]       ← array B, allocated
filter(x < 15)→ [8, 10, 12, 14]            ← final result
```

Three passes over the data. Two intermediate allocations. On a GPU, each pass
is a separate kernel launch, and intermediate arrays consume precious VRAM.

With Fuse:

```
for each element:
    if x > 3:           ← filter
        y = x * 2       ← map
        if y < 15:      ← filter
            append(y)   ← collect
```

One pass. No intermediate arrays. This tutorial shows exactly how.

---

## 2. Running the demo

```bash
cd fuse
mojo run examples/hello_fuse.mojo
```

Or with pixi:

```bash
pixi run run-hello
```

Expected output:

```
Fuse — RDD + Staged Kernel Compilation
=======================================

Input:   [1 2 3 4 5 6 7 8]

Lazy DAG:  Source → filter(>3) → map(*2) → filter(<15)

────────────────────────────────────────
Fused collect()
────────────────────────────────────────
Result:  [8.0 10.0 12.0 14.0 ]

────────────────────────────────────────
Fused reduce() — sum
────────────────────────────────────────
Result:  44.0

────────────────────────────────────────
Partition
────────────────────────────────────────
  [#0]  offset = 0  size = 8

────────────────────────────────────────
Why fusion matters
────────────────────────────────────────

Without Fuse (three passes, two intermediate arrays):
   1.  filter(>3) → intermediate array A
   2.  map(*2)    → intermediate array B
   3.  filter(<15) → final result

With Fuse (one pass, zero intermediate arrays):
   1.  for each element:
        if x > 3: y = x * 2
        if y < 15: append(y) / acc += y
```

The input `[1, 2, 3, 4, 5, 6, 7, 8]` flows through three operations — filter,
map, filter — in a single pass. The result is `[8, 10, 12, 14]`, and the sum
is `44`. Now let's understand *how*.

---

## 3. The core idea: a pipeline as data

The heart of Fuse is a struct that holds two things: the **data**, and a
**description of what to do with it**.

```mojo
struct RDD:
    var data: List[Float64]    # the numbers we're working on
    var num_filters: Int        # how many filter() calls were made
    var num_maps: Int           # how many map() calls were made
```

That's it. An RDD doesn't store *which* filter or *which* map — in this
minimal demo, the operations are hardcoded (we know they're `x > 3`, `x * 2`,
`x < 15`). In the full framework, the RDD stores function pointers or
operation descriptors that KernelForge compiles into GPU code.

The key insight: **the RDD is a recipe, not a meal**. It remembers what you
asked for, but doesn't cook anything until you sit down at the table.

---

## 4. Building the pipeline (lazy transformations)

```mojo
var rdd = RDD(data)        # num_filters=0, num_maps=0
var rdd2 = rdd.filter()    # num_filters=1, num_maps=0
var rdd3 = rdd2.map()      # num_filters=1, num_maps=1
var rdd4 = rdd3.filter()   # num_filters=2, num_maps=1
```

Each call to `filter()` or `map()` creates a **new** RDD. The old one is
untouched. The new one has incremented counters:

```mojo
fn filter(self) -> Self:
    return Self(self.data.copy(), self.num_filters + 1, self.num_maps)
```

At this point, `rdd4` knows:
- It has the original data `[1, 2, 3, 4, 5, 6, 7, 8]`
- Two filters were requested
- One map was requested

But **nothing has been computed**. No loop has run. No array has been
allocated. We've built a DAG (Directed Acyclic Graph) of operations:

```
Source → filter → map → filter
```

This is how Spark's RDD works: transformations are lazy. You chain them up
like Lego bricks, and the framework figures out how to execute them together.

### Why use separate variables?

In Mojo 0.26, re-assigning to the same variable (`rdd = rdd.filter()`) doesn't
work for structs containing `List` — the compiler requires `Movable`, which
isn't auto-synthesized yet for memory-managed types. The separate-variable
pattern (`rdd → rdd2 → rdd3 → rdd4`) avoids this. In Mojo 0.27+, the
init-unified syntax (`fn __init__(out self, *, take: Self)`) will make `rdd =
rdd.filter()` work natively.

---

## 5. Fused execution (actions)

When you call `collect()` or `reduce()`, the RDD finally executes. This is
called an **action** — it triggers the DAG.

### collect()

```mojo
fn collect(self) -> List[Float64]:
    var result = List[Float64]()
    for i in range(len(self.data)):
        var x = self.data[i]
        # --- fused kernel body (filter → map → filter) ---
        if x > 3.0:
            var y = x * 2.0
            if y < 15.0:
                result.append(y)
    return result^
```

Look at the loop body. It does three things:

1. `if x > 3.0` — the first filter
2. `var y = x * 2.0` — the map
3. `if y < 15.0` — the second filter
4. `result.append(y)` — collect the survivor

All three operations happen **before the loop moves to the next element**.
This is fusion. There is no intermediate array between the first filter and
the map. There is no intermediate array between the map and the second filter.

The loop visits each element once. For element `4`:
- `4 > 3.0` → true
- `4 * 2.0` → `8`
- `8 < 15.0` → true
- append `8`

For element `8`:
- `8 > 3.0` → true
- `8 * 2.0` → `16`
- `16 < 15.0` → false (discarded)

After processing all 8 elements, the result is `[8, 10, 12, 14]`.

### reduce()

```mojo
fn reduce(self, init: Float64) -> Float64:
    var acc = init
    for i in range(len(self.data)):
        var x = self.data[i]
        # --- fused kernel body (filter → map → add) ---
        if x > 3.0:
            var y = x * 2.0
            if y < 15.0:
                acc += y
    return acc
```

Same fused loop. Same three operations. The only difference is the final step:
instead of appending to a list, we add to an accumulator. After the loop:

| Element | Passes filter? | After map | Passes 2nd filter? | Accumulator |
|---------|---------------|-----------|-------------------|-------------|
| 1.0 | No | — | — | 0 |
| 2.0 | No | — | — | 0 |
| 3.0 | No | — | — | 0 |
| 4.0 | Yes | 8.0 | Yes | 8 |
| 5.0 | Yes | 10.0 | Yes | 18 |
| 6.0 | Yes | 12.0 | Yes | 30 |
| 7.0 | Yes | 14.0 | Yes | 44 |
| 8.0 | Yes | 16.0 | No | 44 |

Result: `44`.

---

## 6. Partitions — the path to parallelism

The demo runs on a single partition:

```mojo
print("Partition")
print("  [#0]  offset = 0  size = 8")
```

A **partition** is a slice of data at a specific location. In the demo,
there's one partition containing all 8 elements on the CPU.

In Fuse's architecture, partitions are the unit of parallelism:

| Tier | Partitions | Location |
|------|-----------|----------|
| Tier 1 | 1 partition | CPU or GPU |
| Tier 2 | N partitions | Same Mac, different GPU cores |
| Tier 3 | N × M partitions | M Macs, Thunderbolt DMA |

When you have 4 partitions, `collect()` spawns 4 fused kernels — one per
partition — and concatenates the results. When you have 4 Macs, each Mac
processes its partitions locally and shuffles data over Thunderbolt when needed.

The demo's single partition is the building block. Everything Fuse does at scale
is the same pattern, replicated.

---

## 7. What Fuse does that other frameworks don't

### vs. writing the loop yourself

You could write the fused loop manually — it's 6 lines of Mojo. But:

- When the pipeline has 20 operations, manual fusion is error-prone
- When you want to run on GPU, you need Metal/CUDA kernels
- When you want to run across 4 Macs, you need a scheduler

Fuse automates all three. You write the transformations; the framework handles
fusion, device targeting, and distribution.

### vs. Apache Spark

Spark's RDD `compute()` returns an `Iterator[T]` — one element at a time, CPU
only, with JVM overhead. Fuse's RDD `compute()` will return an `NDArray[T]`
from a single fused GPU kernel. The architecture is the same; the execution
model is inverted.

### vs. cuDF (RAPIDS)

cuDF is the dominant GPU DataFrame but runs only on NVIDIA hardware. It won't
run on your Mac. Fuse targets Apple Silicon natively via Metal.

### vs. Polars / DuckDB

Both run well on Apple Silicon but are CPU-only. They use SIMD aggressively
but never touch the GPU. Fuse's GPU path (Metal compute shaders) is the step
after this demo.

---

## 8. From demo to framework

The hello_fuse demo has three deliberate limitations:

1. **Hardcoded operations.** The filter and map functions are baked into the
   `collect()` and `reduce()` bodies. The next step stores function pointers
   in the RDD so you can write `rdd.filter(fn(x) x > 3)`.

2. **Single partition, CPU only.** The loop runs on one CPU core. The next
   step splits data into multiple partitions and dispatches them to GPU cores
   via Metal compute shaders.

3. **No KernelForge integration.** The fusion is done by hand in the loop
   body. KernelForge will generate this loop — and its Metal/CUDA equivalents
   — from the operation chain automatically.

These three steps map to the Fuse roadmap:

| Step | What changes | Framework component |
|------|-------------|-------------------|
| Store function pointers | Generic `.filter(fn)` | RDD trait |
| GPU execution | Metal compute shader | KernelForge (Metal backend) |
| Multiple partitions | Split data, parallel dispatch | Scheduler |
| Multiple Macs | Thunderbolt DMA shuffle | Shuffle engine |

Each step builds on the previous one. The fused loop you see in this demo is
the same fused loop KernelForge will generate — first for CPU SIMD, then for
Metal GPU, then for a cluster.

---

## 9. The architecture at a glance

```
┌──────────────────────────────────────────┐
│              Your Pipeline                │
│   rdd.filter().map().filter().collect()   │
└──────────────────┬───────────────────────┘
                   │
┌──────────────────▼───────────────────────┐
│            RDD Scheduler                  │
│   • Lazy DAG construction                │
│   • Partition management                 │
│   • Decides what runs where              │
└──────┬───────────────────────┬───────────┘
       │                       │
┌──────▼──────┐      ┌─────────▼──────────┐
│ KernelForge │      │   Shuffle Engine    │
│ • Op fusion │      │ • Hash partition    │
│ • Tiling    │      │ • Thunderbolt DMA   │
│ • Metal gen │      │ • TCP fallback      │
└──────┬──────┘      └─────────────────────┘
       │
┌──────┼──────────┬──────────┐
│      │          │          │
▼      ▼          ▼          ▼
Metal  CUDA      SIMD      (more)
(Apple (NVIDIA)  (CPU)
 GPU)   GPU)
```

This demo lives in the top-left corner: the `RDD Scheduler` builds the DAG,
and `KernelForge` is represented by the hand-fused loop. Everything below
the dotted line is the next engineering phase.

---

## 10. Key concepts — a glossary

**RDD** — Resilient Distributed Dataset. A lazy, partitioned, typed
collection. You call `filter()` and `map()` to build a DAG. You call
`collect()` or `reduce()` to execute it.

**Transformation** — A lazy operation (`filter`, `map`, `flatMap`) that
returns a new RDD. Does not compute.

**Action** — An eager operation (`collect`, `reduce`, `count`) that triggers
execution of the entire DAG.

**Fusion** — Combining multiple transformations into a single pass over the
data. No intermediate arrays between stages.

**Partition** — A slice of data. The unit of parallelism. One partition can
run on one GPU core, or one CPU core, or one machine in a cluster.

**Lineage** — The record of which transformations produced which RDD. If a
partition is evicted from memory, it can be recomputed from lineage.

**KernelForge** — The Halide-inspired compiler that takes an operation chain
and generates a fused GPU/CPU kernel from it.

**Thunderbolt shuffle** — Moving partitions between Macs over Thunderbolt DMA
instead of TCP. No serialization, microsecond latency, 80 Gbps throughput.

---

## 11. Next steps for the reader

1. **Modify the demo.** Change the hardcoded thresholds in `collect()` and
   see how the output changes. Try adding a fourth operation.

2. **Read the RDD trait.** `src/fuse/rdd.mojo` shows the full RDD contract
   — the trait that all RDD implementations must satisfy.

3. **Explore KernelForge.** `src/fuse/kernelforge.mojo` describes the
   Halide-style kernel compiler that will replace the hand-fused loop.

4. **Read the README.** The project README covers the three-tier architecture
   (eager, lazy, distributed) and the domain packages (audio, ML, graphs).

5. **Contribute.** The project is in active design. KernelForge code generation,
   GPU hash tables, and Thunderbolt DMA are open areas.

---

*Fuse: where the computation graph and the compile graph become the same thing.*
