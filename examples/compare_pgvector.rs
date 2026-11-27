//! Compare two warm retrieval paths against the fixture in BENCHMARKS.md.
use pgvector::Vector;
use postgres::Client;
use serde::Deserialize;
use serde_json::json;
use std::env;
use std::error::Error;
use std::time::Instant;
use tokio_postgres_rustls::MakeRustlsConnect;

#[derive(Debug, Deserialize, PartialEq)]
struct Passage {
    id: String,
    source_id: String,
    text: String,
}

#[derive(Deserialize)]
struct Search {
    hits: Vec<Passage>,
}

fn timed<T>(run: impl FnOnce() -> Result<T, Box<dyn Error>>) -> Result<(T, f64), Box<dyn Error>> {
    let start = Instant::now();
    let result = run()?;
    Ok((result, start.elapsed().as_secs_f64() * 1000.0))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut db = Client::connect(
        &env::var("PGVECTOR_URL")?,
        MakeRustlsConnect::with_webpki_roots(),
    )?;
    let base = env::var("STASHY_URL")
        .or_else(|_| env::var("CHUNKFERRY_URL"))
        .unwrap_or_else(|_| "http://127.0.0.1:7433".into());
    let endpoint = format!("{}/search", base.trim_end_matches('/'));
    let agent = ureq::Agent::new_with_defaults();
    let query = db.prepare(
        "SELECT id::text, source_id, text, 1 - (embedding <=> $1) AS score
        FROM chunkferry_bench WHERE tenant_id = 'demo' ORDER BY embedding <=> $1 LIMIT 5",
    )?;
    let input = db.prepare("SELECT embedding FROM chunkferry_bench WHERE id = $1")?;
    let mut cache_times = Vec::new();
    let mut db_times = Vec::new();
    for i in 0..110 {
        let id = 1 + (i * 89) % 9999;
        let vector: Vector = db.query_one(&input, &[&id])?.try_get(0)?;
        let body = json!({"tenant_id": "demo", "embedding": vector.as_slice(), "k": 5});
        let cache_search = || {
            timed(|| {
                let result: Search = agent
                    .post(&endpoint)
                    .send_json(&body)?
                    .body_mut()
                    .read_json()?;
                Ok(result.hits)
            })
        };
        let mut db_search = || {
            timed(|| {
                let rows = db.query(&query, &[&vector])?;
                let mut hits = Vec::with_capacity(rows.len());
                for row in rows {
                    hits.push(Passage {
                        id: row.try_get(0)?,
                        source_id: row.try_get(1)?,
                        text: row.try_get(2)?,
                    });
                }
                Ok(hits)
            })
        };
        let (cache, direct) = if i % 2 == 0 {
            (cache_search()?, db_search()?)
        } else {
            let direct = db_search()?;
            (cache_search()?, direct)
        };
        if cache.0.len() != 5 || cache.0 != direct.0 {
            return Err(format!("different top-five passages for fixture row {id}").into());
        }
        if i >= 10 {
            cache_times.push(cache.1);
            db_times.push(direct.1);
        }
    }
    for (name, mut times) in [("Stashy", cache_times), ("pgvector", db_times)] {
        times.sort_by(f64::total_cmp);
        println!(
            "{name}: median {:.2} ms, p95 {:.2} ms",
            (times[49] + times[50]) / 2.0,
            times[94]
        );
    }
    println!("All 110 queries returned identical top-five passages in order.");
    Ok(())
}
