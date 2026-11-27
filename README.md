# Stashy

Stashy keeps a searchable copy of your Qdrant collection or pgvector table in a Rust process on the same machine as your application. It preloads the text and embeddings, then answers top-k cosine searches over loopback. Each result includes the passage and its source ID, ready to use in a model prompt.

**Why use it if you already have Redis?** If Redis already indexes your passages and stays in sync with your source, it can serve this workload well. Stashy is useful when your passages live in Qdrant or pgvector and you want a local reader with the loading and refresh code already built in. In a 10,000-passage test, Stashy and Redis FLAT returned the same five passages in the same order on all 600 queries, with median retrieval times of 1.89 ms and 1.90 ms respectively. [Redis comparison and benchmark method](BENCHMARKS.md#stashy-and-redis-search)

## When Stashy helps

Consider a support assistant that answers thousands of questions from a manual published once a day. Load the manual when the assistant starts and reload it after each publication. Between those loads, every question can retrieve evidence without contacting the main database. The application can keep answering from that edition during a database outage.

| Workload | What to expect |
| --- | --- |
| Repeated reads from a corpus that fits in RAM | The cost of loading the collection is paid once per refresh. Search runs next to the application and the source handles fewer read requests. |
| The same application runs on Qdrant at one site and pgvector at another | Both connectors expose the same search request and the same passage, source ID and score fields. |
| A change must appear on the very next request | Query the main database directly. Stashy serves the last successful load, including passages deleted upstream since that load. |
| Large collections, rich filters or many simultaneous requests | Query the database's indexes directly. Stashy scans every vector for one tenant and handles one request at a time. Qdrant supports HNSW and payload indexes. Pgvector supports HNSW, IVFFlat and SQL filters. [Qdrant indexing](https://qdrant.tech/documentation/manage-data/indexing/) · [pgvector indexing](https://github.com/pgvector/pgvector#indexing) |

### Measured retrieval latency

Each row compares a local database with a warmed Stashy process reading the same passages. Both runs used 10,000 synthetic 384-dimensional vectors, exact cosine search and one client. All five passages matched in rank order across each pair. The two experiments used different clients and fixtures.

| Source | Timed queries | Direct median | Stashy median | Direct p95 | Stashy p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qdrant 1.15.3 | 600 | 1.84 ms | 1.81 ms | 3.15 ms | 3.34 ms |
| PostgreSQL + pgvector | 100 | 6.20 ms | 1.64 ms | 7.84 ms | 2.62 ms |

With approximate search enabled, Qdrant reached a 1.29 ms median and recovered 81.7% of the exact top-five passages. These figures cover retrieval and response decoding. Embedding generation, model inference and startup take additional time. [Qdrant results and reproduction steps](BENCHMARKS.md#stashy-and-qdrant) · [pgvector benchmark](BENCHMARKS.md#reproduce-the-pgvector-comparison)

## Run

Run these commands from the project directory with Rust 1.88 or newer. Choose one source per process. The upstream database keeps the original chunks. The service needs read access.

**Qdrant**

```powershell
$env:QDRANT_URL = 'http://127.0.0.1:6333'
cargo run --locked --release -- qdrant chunks
```

Use a dense cosine collection. The point ID becomes the chunk ID. By default, the payload contains `text`, `tenant_id` and optionally `source_id`. The point ID serves as the source ID when that field is absent. Set `QDRANT_API_KEY` for an authenticated endpoint. The loader follows the continuation offset through the last page. [Qdrant scroll API](https://api.qdrant.tech/api-reference/points/scroll-points)

| Setting | Use |
| --- | --- |
| `QDRANT_VECTOR_NAME` | Select a named dense vector. Omit for an unnamed vector. |
| `QDRANT_TEXT_FIELD`, `QDRANT_SOURCE_FIELD`, `QDRANT_TENANT_FIELD` | Map top-level payload fields. |
| `QDRANT_FIXED_TENANT` | For a single-tenant collection, assign every point to this tenant. |

**PostgreSQL with pgvector**

```powershell
$env:PGVECTOR_URL = 'postgresql://reader@127.0.0.1:5432/app'
cargo run --locked --release -- pgvector chunks
```

The connector reads an existing table or view using a cursor in a read-only, repeatable-read transaction. The default schema is `public`. The default columns are `id`, `tenant_id`, `source_id`, `text` and `embedding`. Use a pgvector `vector` column with a consistent dimension across rows. The chunk ID must be unique within each tenant. For a remote TLS connection, use `sslmode=require` with a server certificate trusted by the bundled public roots.

Set `PGVECTOR_SCHEMA` or any of `PGVECTOR_ID_COLUMN`, `PGVECTOR_TENANT_COLUMN`, `PGVECTOR_SOURCE_COLUMN`, `PGVECTOR_TEXT_COLUMN` and `PGVECTOR_EMBEDDING_COLUMN` to match your schema. If the chunk ID is also its source ID, point both settings at the same column.

**Running the built executable**

Build with `cargo build --release --locked`. On Linux or WSL, set the connection variables in that shell and run `./target/release/stashy qdrant chunks` or `./target/release/stashy pgvector chunks`. On Windows the executable is `target\release\stashy.exe`.

## Search

The listener opens on `127.0.0.1:7433` after a successful preload. Set `STASHY_PORT` to select another port. Existing configurations can continue using `CHUNKFERRY_PORT` or `VECTOR_MEMORY_PORT`. Call it from a trusted local application that supplies the authorized tenant ID and computes the question embedding with the same model used for the chunks.

```powershell
Invoke-RestMethod http://127.0.0.1:7433/ready

# Example for a collection with three-dimensional embeddings
$query = @{ tenant_id = 'demo'; embedding = @(1.0, 0.0, 0.0); k = 3 } | ConvertTo-Json
(Invoke-RestMethod http://127.0.0.1:7433/search -Method Post -ContentType 'application/json' -Body $query).hits
```

Each hit contains `id`, `source_id`, `text` and `score`. Pass the text and source IDs into the model's evidence context. Equal scores sort by chunk ID. A tenant with no matching records returns an empty list.

## Refresh

After updating the main database, call the reload endpoint or restart the process.

```powershell
Invoke-RestMethod http://127.0.0.1:7433/reload -Method Post
```

A reload builds a replacement in RAM and swaps it in after the full read succeeds. Inserts, edits and deletions then become visible together. A failed reload returns HTTP 502 and keeps the previous index. A failed initial load exits before opening a port. Between loads, searches continue even if the database goes offline.

This version handles requests serially, so searches wait during reload. Allow RAM for both indexes during a refresh. Qdrant scrolling reads pages over time. If concurrent writes must appear as a single consistent version, load a stable collection. PostgreSQL reads from one transaction snapshot.

## Verification

Run `cargo test --release --locked`. The startup regression test holds back the last upstream page and checks that the search port is still closed.
