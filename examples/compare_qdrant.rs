//! Seed a disposable Qdrant collection, or benchmark Stashy after it has loaded that collection.
use serde::Deserialize;
use serde_json::{json, Value};
use std::env;
use std::error::Error;
use std::thread;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const COLLECTION: &str = "stashy_qdrant_bench";
const ROWS: usize = 10_000;
const DIM: usize = 384;
const K: usize = 5;
const WARMUPS: usize = 30;
const ROUNDS: usize = 3;
const PER_ROUND: usize = 200;
const NAMES: [&str; 3] = ["Stashy exact", "Qdrant exact", "Qdrant HNSW eligible"];
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
    [1, 0, 2],
    [0, 2, 1],
];

fn embedding(id: usize) -> Vec<f32> {
    // SplitMix64, with a distinct sequence of 384 values for every point.
    let mut state = (id as u64 * DIM as u64).wrapping_mul(0x9e3779b97f4a7c15);
    (0..DIM)
        .map(|_| {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            (((z ^ (z >> 31)) >> 40) as f32 / 8_388_608.0) - 1.0
        })
        .collect()
}

fn index_info(agent: &ureq::Agent, collection: &str) -> Result<Value> {
    let info: Value = agent.get(collection).call()?.body_mut().read_json()?;
    Ok(info["result"].clone())
}

fn indexed(info: &Value) -> bool {
    info["status"] == "green"
        && info["points_count"] == ROWS
        && info["indexed_vectors_count"] == ROWS
}

fn seed(agent: &ureq::Agent, collection: &str) -> Result<()> {
    // Creating an existing collection fails before any points are written.
    agent.put(collection).send_json(json!({
        "vectors": {"size": DIM, "distance":"Cosine"},
        "optimizers_config": {"default_segment_number":1, "indexing_threshold":0},
        "hnsw_config": {"m":16,"ef_construct":100,"full_scan_threshold":10}
    }))?;
    agent
        .put(format!("{collection}/index?wait=true"))
        .send_json(json!({
            "field_name":"tenant_id","field_schema":"keyword"
        }))?;
    for start in (1..=ROWS).step_by(128) {
        let points: Vec<_> = (start..(start + 128).min(ROWS + 1))
            .map(|id| {
                json!({
                    "id":id,"vector":embedding(id),"payload":{
                        "tenant_id":if id==ROWS {"other"} else {"demo"},
                        "source_id":format!("doc-{}",id/8),"text":format!("Passage {id}")
                    }
                })
            })
            .collect();
        agent
            .put(format!("{collection}/points?wait=true"))
            .send_json(json!({"points":points}))?;
    }
    agent
        .patch(collection)
        .send_json(json!({"optimizers_config":{"indexing_threshold":1}}))?;
    let start = Instant::now();
    loop {
        let info = index_info(agent, collection)?;
        if indexed(&info) {
            break;
        }
        if start.elapsed() > Duration::from_secs(600) || info["status"] == "red" {
            return Err(format!("collection did not finish indexing: {info}").into());
        }
        thread::sleep(Duration::from_millis(500));
    }
    eprintln!("Qdrant indexed all {ROWS} fixture points.");
    Ok(())
}

#[derive(Deserialize)]
struct Hit {
    id: String,
    source_id: String,
    text: String,
    score: f64,
}
#[derive(Deserialize)]
struct StashyResponse {
    hits: Vec<Hit>,
}
#[derive(Deserialize)]
struct Payload {
    source_id: String,
    text: String,
}
#[derive(Deserialize)]
struct Point {
    id: u64,
    payload: Payload,
    score: f64,
}
#[derive(Deserialize)]
struct Points {
    points: Vec<Point>,
}
#[derive(Deserialize)]
struct QdrantResponse {
    result: Points,
}

fn qdrant_search(agent: &ureq::Agent, url: &str, body: &Value) -> Result<Vec<Hit>> {
    let response: QdrantResponse = agent.post(url).send_json(body)?.body_mut().read_json()?;
    Ok(response
        .result
        .points
        .into_iter()
        .map(|p| Hit {
            id: p.id.to_string(),
            source_id: p.payload.source_id,
            text: p.payload.text,
            score: p.score,
        })
        .collect())
}

fn same_passage(a: &Hit, b: &Hit) -> bool {
    a.id == b.id && a.source_id == b.source_id && a.text == b.text
}

fn latency(timings: &[f64]) -> Value {
    let mut sorted = timings.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    json!({"median_ms":(sorted[(n-1)/2]+sorted[n/2])/2.0,"p95_ms":sorted[(95*n).div_ceil(100)-1]})
}

fn compare(agent: &ureq::Agent, collection: &str, base: &str) -> Result<()> {
    let stashy = env::var("STASHY_URL").unwrap_or_else(|_| "http://127.0.0.1:7433".into());
    let stashy = stashy.trim_end_matches('/');
    let ready: Value = agent
        .get(format!("{stashy}/ready"))
        .call()?
        .body_mut()
        .read_json()?;
    let info = index_info(agent, collection)?;
    if ready["chunks"] != ROWS || !indexed(&info) {
        return Err(
            "preload Stashy from the fully indexed fixture before running the comparison".into(),
        );
    }
    let version: Value = agent.get(base).call()?.body_mut().read_json()?;
    let search_url = format!("{stashy}/search");
    let query_url = format!("{collection}/points/query");
    let mut samples: [Vec<f64>; 3] = Default::default();
    let mut ordered = [0; 3];
    let mut overlap = [0; 3];
    let mut max_exact_score_delta = 0.0_f64;
    let queries = ROUNDS * PER_ROUND;
    for i in 0..WARMUPS + queries {
        let a = embedding(1 + (i * 89) % (ROWS - 1));
        let b = embedding(1 + (i * 131 + 19) % (ROWS - 1));
        let query: Vec<_> = a.iter().zip(b).map(|(x, y)| 0.75 * x + 0.25 * y).collect();
        let cache_body = json!({"tenant_id":"demo","embedding":query,"k":K});
        let exact_body = json!({"filter":{"must":[{"key":"tenant_id","match":{"value":"demo"}}]},
            "query":query, "limit":K, "params":{"exact":true},
            "with_payload":["source_id","text"],"with_vector":false});
        let mut ann_body = exact_body.clone();
        ann_body["params"] = json!({"exact":false,"hnsw_ef":64});
        let mut results: [Vec<Hit>; 3] = Default::default();
        for engine in ORDERS[i % ORDERS.len()] {
            let start = Instant::now();
            results[engine] = match engine {
                0 => {
                    agent
                        .post(&search_url)
                        .send_json(&cache_body)?
                        .body_mut()
                        .read_json::<StashyResponse>()?
                        .hits
                }
                1 => qdrant_search(agent, &query_url, &exact_body)?,
                _ => qdrant_search(agent, &query_url, &ann_body)?,
            };
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            if i >= WARMUPS {
                samples[engine].push(ms);
            }
            if results[engine].len() != K {
                return Err(format!("expected {K} hits from {}", NAMES[engine]).into());
            }
        }
        if i < WARMUPS {
            continue;
        }
        let [cache, exact, _] = &results;
        for (engine, hits) in results.iter().enumerate() {
            ordered[engine] += usize::from(hits.iter().zip(exact).all(|(a, b)| same_passage(a, b)));
            overlap[engine] += exact
                .iter()
                .filter(|hit| hits.iter().any(|other| same_passage(hit, other)))
                .count();
        }
        for hit in exact {
            if let Some(other) = cache.iter().find(|other| same_passage(hit, other)) {
                max_exact_score_delta = max_exact_score_delta.max((other.score - hit.score).abs());
            }
        }
    }
    let engines: Vec<_> = samples.iter().enumerate().map(|(i, times)| json!({
        "engine":NAMES[i],"pooled":latency(times),"rounds":times.chunks(PER_ROUND).map(latency).collect::<Vec<_>>(),
        "ordered_matches":ordered[i],"overlap":overlap[i],"recall_at_5":overlap[i] as f64/(K*queries) as f64
    })).collect();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "qdrant_version":version["version"],"collection":COLLECTION,"points":info["points_count"],
            "indexed_vectors":info["indexed_vectors_count"],"segments":info["segments_count"],"dimensions":DIM,
            "hnsw_config":info["config"]["hnsw_config"],"hnsw_ef":64,"warmups":WARMUPS,"queries":queries,
            "engines":engines,"max_exact_score_delta":max_exact_score_delta
        }))?
    );
    Ok(())
}

fn main() -> Result<()> {
    let base = env::var("QDRANT_URL").unwrap_or_else(|_| "http://127.0.0.1:6333".into());
    let base = base.trim_end_matches('/');
    let collection = format!("{base}/collections/{COLLECTION}");
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(60)))
        .build()
        .new_agent();
    match env::args().nth(1).as_deref() {
        Some("seed") => seed(&agent, &collection),
        Some("run") => compare(&agent, &collection, base),
        _ => Err("usage: cargo run --release --locked --example compare_qdrant -- seed|run".into()),
    }
}
