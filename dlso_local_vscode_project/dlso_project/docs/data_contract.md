# Data Contract

The local pipeline expects four CSV files in one directory.

## nodes.csv

Required columns:

- `node_id`
- `zone`
- `cpu_capacity`
- `memory_capacity`
- `processing_rate`

## models.csv

Required columns:

- `model_id`
- `functionality`
- `input_size_bytes`
- `compute_cycles`
- `cpu_req`
- `memory_req`
- `max_instances_per_node`
- `max_assignments_per_instance`
- `throughput_capacity_mbps`

## links.csv

Required columns:

- `src_node`
- `dst_node`
- `allowed`
- `bandwidth_bytes_per_s`
- `prop_delay_s`

## requests.csv

Required columns:

- `interval`
- `request_id`
- `tuple_id`
- `order_index`
- `functionality`
- `required_node`
- `latency_budget_s`

Optional extra columns are allowed. The included generator also writes `service_class` and `arrival_ts_s`.
