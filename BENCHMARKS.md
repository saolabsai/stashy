# Retrieval benchmarks

Some earlier runs used the name ChunkFerry. Their saved measurements and the `chunkferry_bench` pgvector fixture retain that name.

## Stashy and Qdrant

On November 28, 2026, Stashy and direct Qdrant exact search returned the same five passages in the same order on **600 of 600 queries**. Their medians were close, and Qdrant exact had the lower p95. Enabling approximate search in Qdrant gave the lowest latency in this run and recovered **81.7%** of the exact top-five passages.

| Retrieval path | Median | p95 | Exact passages recovered | All five in exact order |
| --- | ---: | ---: | ---: | ---: |
| Stashy, exact cosine | 1.81 ms | 3.34 ms | 3,000 / 3,000 | 600 / 600 |
| Qdrant, exact cosine reference | 1.84 ms | 3.15 ms | 3,000 / 3,000 | 600 / 600 |
| Qdrant, approximate search with `hnsw_ef=64` | 1.29 ms | 2.47 ms | 2,452 / 3,000 | 223 / 600 |

**Workload.** A deterministic fixture contains 10,000 synthetic 384-dimensional float32 vectors with source IDs and passage text. One tenant owns 9,999 points and the query filter selects that tenant. Each query blends two fixture vectors in a 75/25 ratio. All three paths return scores, IDs, source IDs and text. Recall measures how many of Qdrant exact's five passages each path recovered, regardless of rank. The ordered check also requires the same rank, source ID and text.

**Index and preload.** Qdrant 1.15.3 reported a healthy collection with all 10,000 vectors indexed before Stashy loaded it. The collection has a keyword payload index on `tenant_id` and a cosine HNSW index with `m=16`, `ef_construct=100` and `full_scan_threshold=10`. The direct calls use the same endpoint and tenant filter, with `exact=true` for the reference and `exact=false, hnsw_ef=64` for approximate search. Stashy's startup preload took 3.25 seconds. [Qdrant query API](https://api.qdrant.tech/api-reference/search/query-points)

**Timing.** A single Rust client sent 30 warmup queries per path, then three rounds of 200 timed queries. Request order rotated across all six permutations. Timing covers JSON serialization, persistent loopback HTTP, retrieval, response decoding and conversion to a common passage format. Query generation, index construction and preload were outside the timer. The Linux containers ran in Podman 6.0.2 on WSL2 with 16 logical CPUs visible on an Intel Core i7-11800H. The application and client used Rust 1.90.0 release builds. These results cover one corpus size, one client and one filter selectivity. [Round-by-round results, image digests and settings](benchmarks/qdrant-local.json)

### Reproduce the Qdrant run

From the project directory, start a disposable Qdrant instance on a free local port, then seed the collection once and start Stashy. The seeder creates `stashy_qdrant_bench` and waits for indexing to finish.

```sh
docker run -d --rm --name stashy-qdrant-benchmark -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.15.3
cargo run --release --locked --example compare_qdrant -- seed
cargo run --release --locked -- qdrant stashy_qdrant_bench
```

Once Stashy reports its preload count, run the client in another shell from the same directory.

```sh
cargo run --release --locked --example compare_qdrant -- run > qdrant-run.json
```

The client uses `QDRANT_URL` and `STASHY_URL` if set. Their defaults are `http://127.0.0.1:6333` and `http://127.0.0.1:7433`. Stop Stashy with Ctrl+C and stop the disposable database with `docker stop stashy-qdrant-benchmark`. [Rust benchmark client](examples/compare_qdrant.rs)

## Stashy and Redis Search

On November 28, 2026, a local four-way run measured a median of **1.89 ms for Stashy** and **1.90 ms for Redis FLAT**. Both returned the same five passages in the same order on all 600 timed queries. The ordering of their median latencies varied across rounds. The largest absolute difference in their cosine scores was 0.00000024.

| Retrieval path | Median | p95 | Exact top-five passages recovered | All five in exact order |
| --- | ---: | ---: | ---: | ---: |
| Stashy, exact cosine | 1.89 ms | 4.67 ms | 3,000 / 3,000 | 600 / 600 |
| Redis FLAT, exact reference | 1.90 ms | 4.85 ms | 3,000 / 3,000 | 600 / 600 |
| Redis HNSW, automatic query plan | 3.15 ms | 7.87 ms | 3,000 / 3,000 | 600 / 600 |
| Redis HNSW, forced graph search | 0.77 ms | 2.06 ms | 2,519 / 3,000 | 230 / 600 |

Redis Search can choose a brute-force scan even when the index is HNSW. For the first timed query, Redis `FT.PROFILE` reported `HYBRID_ADHOC_BF` under its automatic policy and `HYBRID_BATCHES` when the client requested batches. The forced graph search had the lowest latency and 84.0% recall@5 on these synthetic queries. In an earlier three-way check, Stashy and Redis FLAT also had nearly identical medians, 1.73 ms and 1.72 ms respectively. [Round-by-round measurements](benchmarks/redis-local.json)

**Workload.** The fixture below supplies 10,000 384-dimensional float32 embeddings. The benchmark copies identical IDs, passages, source IDs, embeddings and tenant IDs to Redis hashes. Stashy preloads the same pgvector table. Both Redis indexes use cosine distance. HNSW uses `M=16`, `EF_CONSTRUCTION=200` and `EF_RUNTIME=64`. The tenant filter selects 9,999 chunks. Each query vector is a deterministic 75/25 blend of two fixture vectors.

**Timing.** A single Rust client issues the same query to each engine over persistent loopback connections. The order rotates so every engine occupies every position equally during the timed rounds. After 30 warmups, the client measures three rounds of 200 queries per engine. Timing starts with a computed query vector and ends after decoding the returned passages. Stashy uses its JSON HTTP API and Redis uses its binary Redis protocol. Startup, index construction, embedding generation and inference are outside the timings. The measured recall compares IDs, source IDs and passage text against Redis FLAT. Production traffic, memory usage and throughput under concurrent requests were outside this run.

**Environment.** Docker images ran locally in Podman 6.0.2 on a Windows WSL2 host with an Intel Core i7-11800H and 16 logical CPUs visible to the containers. Redis 8.2.11 used Search 8.2.13 with automatic snapshots and AOF disabled for the test. The fixture ran in PostgreSQL 18.6 with pgvector 0.8.6. The application and client used Rust 1.90.0 release builds.

**Repeat the comparison.** Create the pgvector fixture below and start Stashy on it. Use an empty, disposable Redis instance with Search enabled, such as the official `redis:8.2` image. Give the client a `PGVECTOR_URL` for the fixture, a `REDIS_BENCH_URL` for Redis, and optionally a `STASHY_URL` for the cache. Run the following command from a shell that can reach all three services.

```sh
cargo run --release --locked --example compare_redis
```

The client loads both Redis indexes, waits for 10,000 indexed documents in each, and prints latency and recall as JSON. It requires a fresh Redis instance on each run. [Rust comparison client](examples/compare_redis.rs)

## Earlier direct database searches

Two separate experiments compared Stashy with direct search against its own source. Each used a release build in Linux containers on the same machine, persistent loopback connections, 10 warmups and 100 timed queries. Each query asked for five passages from a tenant with 9,999 chunks in a collection of 10,000. Each vector had 384 dimensions. Requests ran one at a time and alternated which path went first.

| Experiment | Startup preload | Direct median / p95 | Stashy median / p95 | Result check |
| --- | ---: | ---: | ---: | --- |
| Qdrant 1.15.3 | 4.07 s | 3.04 / 5.58 ms | 2.31 / 3.97 ms | All top-five IDs matched in order |
| PostgreSQL 18.6, pgvector 0.8.6 | 0.10 s | 6.20 / 7.84 ms | 1.64 / 2.62 ms | All top-five IDs, source IDs and passages matched in order |

The Qdrant client requested exact search over HTTP with a tenant payload filter and requested the source ID and text. The PostgreSQL client used a prepared exact cosine query over the PostgreSQL wire protocol. Stashy used its HTTP API in both runs. The two fixtures and clients differ. Compare the direct and cached times **within each row**.

These results describe a read-heavy workload with warm data. The timings exclude preload, embedding generation and language model inference. Approximate indexes, concurrent traffic, frequent reloads and remote database links were outside these experiments.

## Reproduce the pgvector comparison

Use a disposable database with pgvector installed. The following statements create a dedicated fixture with deterministic embeddings and a primary key on `id`. Exact vector search uses a table scan.

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE chunkferry_bench (
    id integer PRIMARY KEY, tenant_id text NOT NULL, source_id text NOT NULL,
    text text NOT NULL, embedding vector(384) NOT NULL
);
INSERT INTO chunkferry_bench
SELECT i, CASE WHEN i = 10000 THEN 'other' ELSE 'demo' END,
       'doc-' || (i / 8), 'Passage ' || i,
       ARRAY(SELECT (('x' || left(md5(i::text || ':' || d::text), 8))::bit(32)::bigint
                     / 2147483648.0 - 1)::real FROM generate_series(1, 384) d)::vector
FROM generate_series(1, 10000) i;
ANALYZE chunkferry_bench;
```

Start Stashy from the project directory with `PGVECTOR_URL` pointing to that database.

```sh
cargo run --release --locked -- pgvector chunkferry_bench
```

In a second shell with the same `PGVECTOR_URL`, run the client. Set `STASHY_URL` if the service is on a different port.

```sh
cargo run --release --locked --example compare_pgvector
```

The client reads the query embeddings before starting the timer, checks both results after each pair and reports the median and 95th percentile. [Benchmark client](examples/compare_pgvector.rs)
