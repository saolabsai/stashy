//! Local benchmark using the pgvector fixture in BENCHMARKS.md and a disposable empty Redis.
use pgvector::Vector;
use postgres::Client;
use redis::{cmd, from_redis_value, Connection, Value};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;
use std::env;
use std::error::Error;
use std::time::{Duration, Instant};
use tokio_postgres_rustls::MakeRustlsConnect;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const WARMUPS: usize = 30;
const ROUNDS: usize = 3;
const PER_ROUND: usize = 200;
const K: usize = 5;
const NAMES: [&str; 4] = [
    "Stashy",
    "Redis FLAT",
    "Redis HNSW auto",
    "Redis HNSW batches",
];
const ORDERS: [[usize; 4]; 4] = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
const REDIS_SEARCHES: [(&str,&str); 3] = [
    ("cf_flat", "(@tenant_id:{demo})=>[KNN 5 @embedding $v AS distance]"),
    ("cf_hnsw", "(@tenant_id:{demo})=>[KNN 5 @embedding $v EF_RUNTIME 64 AS distance]"),
    ("cf_hnsw", "(@tenant_id:{demo})=>[KNN 5 @embedding $v EF_RUNTIME 64 HYBRID_POLICY BATCHES AS distance]"),
];

#[derive(Deserialize)]
struct Hit {
    id: String,
    source_id: String,
    text: String,
    score: f64,
}

#[derive(Deserialize)]
struct Response {
    hits: Vec<Hit>,
}

#[derive(Serialize)]
struct Query<'a> {
    tenant_id: &'a str,
    embedding: &'a [f32],
    k: usize,
}

fn bytes(vector: &[f32]) -> Vec<u8> {
    vector.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn seed(db: &mut Client, redis: &mut Connection) -> Result<Vec<Vec<f32>>> {
    if cmd("DBSIZE").query::<usize>(redis)? != 0
        || !cmd("FT._LIST").query::<Vec<String>>(redis)?.is_empty()
    {
        return Err("use a fresh disposable Redis instance for this benchmark".into());
    }
    let rows = db.query(
        "SELECT id, tenant_id, source_id, text, embedding FROM chunkferry_bench ORDER BY id",
        &[],
    )?;
    if rows.len() != 10_000 {
        return Err("expected the 10,000-row benchmark fixture".into());
    }
    let mut query_inputs = Vec::new();
    for batch in rows.chunks(128) {
        let mut pipe = redis::pipe();
        for row in batch {
            let id: i32 = row.try_get(0)?;
            let tenant: &str = row.try_get(1)?;
            let vector: Vector = row.try_get(4)?;
            pipe.cmd("HSET")
                .arg(format!("cfbench:{id}"))
                .arg("id")
                .arg(id)
                .arg("tenant_id")
                .arg(tenant)
                .arg("source_id")
                .arg(row.try_get::<_, &str>(2)?)
                .arg("text")
                .arg(row.try_get::<_, &str>(3)?)
                .arg("embedding")
                .arg(bytes(vector.as_slice()))
                .ignore();
            if tenant == "demo" {
                query_inputs.push(vector.into());
            }
        }
        pipe.query::<()>(redis)?;
    }
    if query_inputs.len() != 9_999 {
        return Err("expected 9,999 demo passages".into());
    }
    for (index, algorithm) in [("cf_flat", "FLAT"), ("cf_hnsw", "HNSW")] {
        let mut create = cmd("FT.CREATE");
        create
            .arg(index)
            .arg(
                &[
                    "ON",
                    "HASH",
                    "PREFIX",
                    "1",
                    "cfbench:",
                    "SCHEMA",
                    "tenant_id",
                    "TAG",
                    "embedding",
                    "VECTOR",
                ][..],
            )
            .arg(algorithm)
            .arg(if algorithm == "FLAT" { 6 } else { 10 })
            .arg(&["TYPE", "FLOAT32", "DIM", "384", "DISTANCE_METRIC", "COSINE"][..]);
        if algorithm == "HNSW" {
            create.arg(&["M", "16", "EF_CONSTRUCTION", "200"][..]);
        }
        create.query::<()>(redis)?;
        let deadline = Instant::now() + Duration::from_secs(180);
        loop {
            let info: HashMap<String, Value> = cmd("FT.INFO").arg(index).query(redis)?;
            if from_redis_value::<usize>(&info["num_docs"])? == rows.len()
                && from_redis_value::<usize>(&info["indexing"])? == 0
            {
                break;
            }
            if Instant::now() >= deadline {
                return Err(format!("{index} failed to finish indexing").into());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    Ok(query_inputs)
}

fn redis_search(
    redis: &mut Connection,
    (index, query): (&str, &str),
    vector: &[f32],
) -> Result<Vec<Hit>> {
    let values: Vec<Value> = cmd("FT.SEARCH")
        .arg(index)
        .arg(query)
        .arg(&["PARAMS", "2", "v"][..])
        .arg(bytes(vector))
        .arg(
            &[
                "SORTBY",
                "distance",
                "ASC",
                "RETURN",
                "4",
                "id",
                "source_id",
                "text",
                "distance",
                "LIMIT",
                "0",
                "5",
                "DIALECT",
                "2",
            ][..],
        )
        .query(redis)?;
    if values.len() != 1 + 2 * K {
        return Err(format!("unexpected hit count for {index}").into());
    }
    let mut hits = Vec::with_capacity(K);
    for pair in values[1..].chunks_exact(2) {
        let mut fields: HashMap<String, String> = from_redis_value(&pair[1])?;
        hits.push(Hit {
            id: fields.remove("id").ok_or("missing id")?,
            source_id: fields.remove("source_id").ok_or("missing source")?,
            text: fields.remove("text").ok_or("missing text")?,
            score: 1.0
                - fields
                    .remove("distance")
                    .ok_or("missing score")?
                    .parse::<f64>()?,
        });
    }
    Ok(hits)
}

fn same(a: &Hit, b: &Hit) -> bool {
    a.id == b.id && a.source_id == b.source_id && a.text == b.text
}

fn main() -> Result<()> {
    let mut db = Client::connect(
        &env::var("PGVECTOR_URL")?,
        MakeRustlsConnect::with_webpki_roots(),
    )?;
    let redis_url = env::var("REDIS_BENCH_URL")?;
    let mut redis = redis::Client::open(redis_url)?.get_connection()?;
    let inputs = seed(&mut db, &mut redis)?;
    drop(db);
    let agent = ureq::Agent::new_with_defaults();
    let base = env::var("STASHY_URL")
        .or_else(|_| env::var("CHUNKFERRY_URL"))
        .unwrap_or_else(|_| "http://127.0.0.1:7433".into());
    let url = format!("{}/search", base.trim_end_matches('/'));
    let mut samples: [Vec<f64>; 4] = Default::default();
    let mut order_matches = [0usize; 4];
    let mut overlap = [0usize; 4];
    let mut max_score_delta = 0.0_f64;
    for i in 0..WARMUPS + PER_ROUND * ROUNDS {
        let a = &inputs[(i * 89) % inputs.len()];
        let b = &inputs[(i * 131 + 19) % inputs.len()];
        let query: Vec<f32> = a.iter().zip(b).map(|(x, y)| 0.75 * x + 0.25 * y).collect();
        let mut results: [Vec<Hit>; 4] = Default::default();
        for engine in ORDERS[i % ORDERS.len()] {
            let start = Instant::now();
            results[engine] = match engine {
                0 => {
                    agent
                        .post(&url)
                        .send_json(Query {
                            tenant_id: "demo",
                            embedding: &query,
                            k: K,
                        })?
                        .body_mut()
                        .read_json::<Response>()?
                        .hits
                }
                _ => redis_search(&mut redis, REDIS_SEARCHES[engine - 1], &query)?,
            };
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            if i >= WARMUPS {
                samples[engine].push(ms);
            }
            if results[engine].len() != K {
                return Err("expected five passages per engine".into());
            }
        }
        if i < WARMUPS {
            continue;
        }
        let [cache, flat, _, _] = &results;
        for (engine, hits) in results.iter().enumerate() {
            order_matches[engine] += usize::from(hits.iter().zip(flat).all(|(a, b)| same(a, b)));
            overlap[engine] += flat
                .iter()
                .filter(|hit| hits.iter().any(|other| same(hit, other)))
                .count();
        }
        for hit in flat {
            if let Some(other) = cache.iter().find(|other| same(hit, other)) {
                max_score_delta = max_score_delta.max((hit.score - other.score).abs());
            }
        }
    }
    fn latency(values: &[f64]) -> serde_json::Value {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        json!({"median_ms": (sorted[(n-1)/2]+sorted[n/2])/2.0, "p95_ms": sorted[(95*n).div_ceil(100)-1]})
    }
    let queries = PER_ROUND * ROUNDS;
    let engines: Vec<_> = NAMES
        .iter()
        .zip(&samples)
        .enumerate()
        .map(|(i, (name, values))| {
            json!({"engine": name, "pooled": latency(values),
            "ordered_matches": order_matches[i], "overlap": overlap[i],
            "recall_at_5": overlap[i] as f64/(queries*K) as f64,
            "rounds": values.chunks(PER_ROUND).map(latency).collect::<Vec<_>>()})
        })
        .collect();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"warmups": WARMUPS, "queries": queries,
        "engines": engines, "max_exact_score_delta": max_score_delta}))?
    );
    Ok(())
}
