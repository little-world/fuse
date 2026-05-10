"""
RDD — Resilient Distributed Dataset.

The core abstraction. A lazy, partitioned, typed collection that supports
functional transformations (map, filter, flatMap) and actions (collect, reduce).

Partitions may live on GPU, CPU, or remote nodes. The RDD scheduler walks the
DAG at action-time, fuses adjacent stateless operations via KernelForge, and
executes them on the appropriate device.

Design follows Matei Zaharia's Spark RDD (2012), adapted for:
  - GPU-resident partitions (NDArray, not Iterator)
  - Compile-time device specialization (Metal, CUDA, SIMD)
  - Unified memory (no CPU↔GPU copy on Apple Silicon)
  - Thunderbolt DMA shuffle (no serialization between Macs)

Mojo 1.0 syntax:
  - @fieldwise_init for auto-generated fieldwise constructors
  - Struct trait conformance: (Movable, ImplicitlyCopyable)
  - Init-unified copy: def __init__(out self, *, copy: Self): ...
"""


# ────────────────────────────────────────────────────────────────────────────
# Core types
# ────────────────────────────────────────────────────────────────────────────

@fieldwise_init
struct Partition(Movable, ImplicitlyCopyable):
    """A slice of data in a specific location."""
    var index: Int              # partition number (0..n-1)
    var offset: Int             # byte offset into the buffer
    var length: Int             # number of elements
    var device: Int             # Device.CPU | Device.GPU | Device.Remote(n)
    var node: Int               # which machine (0 = local)


struct Device:
    alias CPU = 0
    alias GPU = 1

    @staticmethod
    def remote(node_id: Int) -> Int:
        return 1000 + node_id


# ────────────────────────────────────────────────────────────────────────────
# RDD trait (design contract)
# ────────────────────────────────────────────────────────────────────────────
#
# In Mojo 1.0, the RDD trait defines the interface all RDD implementations
# must satisfy.  See examples/hello_fuse.mojo for a working concrete RDD.

# trait RDD[ElementType]:
#     """A lazy, partitioned, typed collection."""
#
#     def partitions(self) -> List[Partition]: ...
#     def compute(self, partition: Partition) -> ...: ...
#
#     def map[B](self, f: def(ElementType) -> B) -> MapRDD[Self, B]: ...
#     def filter(self, f: def(ElementType) -> Bool) -> FilterRDD[Self]: ...
#     def flat_map[B](self, f: def(ElementType) -> List[B]) -> FlatMapRDD[Self, B]: ...
#
#     def collect(self) -> ...: ...
#     def reduce(self, f: def(ElementType, ElementType) -> ElementType) -> ElementType: ...
#     def count(self) -> Int: ...


# ────────────────────────────────────────────────────────────────────────────
# RDD implementations (placeholder structs)
# ────────────────────────────────────────────────────────────────────────────

struct MapRDD:
    """Records a map transformation in the DAG."""
    ...

struct FilterRDD:
    """Records a filter transformation in the DAG."""
    ...

struct FlatMapRDD:
    """Records a flatMap transformation in the DAG."""
    ...
