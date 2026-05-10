"""
Tier 1 — Eager parallel collections.

The simplest entry point. Operations execute immediately (no lazy DAG).
The Mojo compiler fuses the chain into a single kernel at compile time
via MLIR. No scheduler overhead.

Analogous to Rust's Rayon: parallel iterators with work-stealing on CPU,
Metal compute shaders on GPU.

Mojo 1.0 syntax for lifecycle: @fieldwise_init + (Movable, ImplicitlyCopyable).

Status: Design stub. See examples/hello_fuse.mojo for a working RDD.
"""

from ..rdd import Device


@fieldwise_init
struct ParallelCollection(Movable, ImplicitlyCopyable):
    """An eagerly-evaluated collection processed in parallel."""

    var data: ...  # NDArray[Float64] or List[Float64]
    var device: Int

    def filter(self, f: def(Float64) -> Bool) -> Self:
        ...

    def map(self, f: def(Float64) -> Float64) -> Self:
        ...

    def reduce(self, f: def(Float64, Float64) -> Float64) -> Float64:
        ...

    def collect(self) -> ...:
        return self.data
