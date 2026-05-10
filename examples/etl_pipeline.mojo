#!/usr/bin/env mojo
"""
ETL pipeline example — demonstrate Tier 2 lazy RDD.

Join orders with customers, filter, aggregate revenue by region.
Predicate pushdown pushes the filter into Parquet scan.
Hash join runs on GPU with atomic hash table.
Group-by aggregate fuses into the join output.
"""

from fuse import SparkContext, Device


fn main():
    let ctx = SparkContext()
        .set_device(Device.GPU)

    # Lazy — DAG is built, nothing executes yet
    let orders = ctx.read_parquet("data/orders/")
    let customers = ctx.read_parquet("data/customers/")

    let revenue = orders
        .filter(fn(o) o.status != "cancelled")  # predicate pushdown
        .join(customers, on="customer_id", how="inner")  # GPU hash join
        .map(fn(row) (row.region, row.amount))
        .group_by(fn(row) row.region)
        .agg(sum=sum(row.amount), count=count())

    # Action — DAG executes, fused kernel on GPU
    let result = revenue.collect()

    for (region, total, count) in result:
        print(region, ":", total, "(", count, "orders)")
