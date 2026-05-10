"""
Fuse — A general-purpose distributed compute engine for CPU, GPU, and clusters.

RDD scheduling meets Halide-style kernel fusion. Native on Apple Silicon.

Tiers:
  Tier 1: Eager parallel collections (single machine, GPU/CPU)
  Tier 2: Lazy RDD DAG (single machine, out-of-core GPU)
  Tier 3: Distributed RDD (Thunderbolt cluster)

Domain packages:
  fuse-dataframe  — schema-aware tables, SQL optimizer
  fuse-signal     — FFT, convolution, filters
  fuse-image      — convolve, morphology, color transforms
  fuse-graph      — Pregel, PageRank, connected components
  fuse-ml         — gradient descent, autodiff, tensors

Status:
  Mojo 1.0. See examples/hello_fuse.mojo for a working concrete RDD demo.
"""

from .rdd import Partition, Device, MapRDD, FilterRDD, FlatMapRDD
from .parallel import ParallelCollection
from .context import SparkContext
from .kernelforge import KernelForge, KernelStage, CompiledKernel
