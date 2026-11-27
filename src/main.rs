mod pg;
mod qdrant;
mod store;

use qdrant::Qdrant;
use serde::Deserialize;
use serde_json::{json, Value};
use std::env;
use std::error::Error;
use std::io::Read;
use std::process::ExitCode;
use std::time::Instant;
use store::Store;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const MAX_QUERY_BYTES: u64 = 1024 * 1024;
const USAGE: &str = "Usage: stashy qdrant COLLECTION | stashy pgvector TABLE";

trait ChunkSource {
    fn preload(&self) -> Result<Store, Box<dyn Error>>;
}

#[derive(Deserialize)]
struct Query {
    tenant_id: String,
    embedding: Vec<f32>,
    k: usize,
}

fn search(request: &mut Request, store: &Store) -> (u16, Value) {
    let mut body = Vec::new();
    if let Err(e) = request
        .as_reader()
        .take(MAX_QUERY_BYTES + 1)
        .read_to_end(&mut body)
    {
        return (400, json!({"error": e.to_string()}));
    }
    if body.len() as u64 > MAX_QUERY_BYTES {
        return (413, json!({"error": "query exceeds 1 MiB"}));
    }
    let query: Query = match serde_json::from_slice(&body) {
        Ok(query) => query,
        Err(e) => return (400, json!({"error": e.to_string()})),
    };
    match store.search(&query.tenant_id, query.embedding, query.k) {
        Ok(hits) => (200, json!({"hits": hits})),
        Err(e) => (400, json!({"error": e})),
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args == ["--help"] || args == ["-h"] {
        println!("Stashy\n{USAGE}\nQdrant reads QDRANT_URL and optional QDRANT_API_KEY. Pgvector reads PGVECTOR_URL.\nListens on loopback after preload. STASHY_PORT defaults to 7433.");
        return Ok(());
    }
    let [backend, name] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let port: u16 = env::var("STASHY_PORT")
        .or_else(|_| env::var("CHUNKFERRY_PORT"))
        .or_else(|_| env::var("VECTOR_MEMORY_PORT"))
        .unwrap_or_else(|_| "7433".into())
        .parse()?;
    let source: Box<dyn ChunkSource> = match backend.as_str() {
        "qdrant" => Box::new(Qdrant::new(name)?),
        "pgvector" => Box::new(pg::PgVector::new(name)?),
        _ => return Err(USAGE.into()),
    };
    let start = Instant::now();
    let mut store = source.preload()?;
    let server = Server::http(("127.0.0.1", port)).map_err(|e| e.to_string())?;
    eprintln!(
        "Loaded {} chunks in {:.2}s. Listening on http://{}",
        store.count(),
        start.elapsed().as_secs_f64(),
        server.server_addr()
    );
    for mut request in server.incoming_requests() {
        let (status, body) = match (request.method(), request.url()) {
            (&Method::Get, "/ready") => (200, json!({"chunks": store.count()})),
            (&Method::Post, "/search") => search(&mut request, &store),
            (&Method::Post, "/reload") => match source.preload() {
                Ok(next) => {
                    store = next;
                    (200, json!({"chunks": store.count()}))
                }
                Err(e) => {
                    eprintln!("Reload failed: {e}");
                    (
                        502,
                        json!({"error": "preload failed", "retained_chunks": store.count()}),
                    )
                }
            },
            _ => (404, json!({"error": "unknown route or method"})),
        };
        let response = Response::from_string(body.to_string())
            .with_status_code(StatusCode(status))
            .with_header(Header::from_bytes("Content-Type", "application/json").unwrap());
        if let Err(e) = request.respond(response) {
            eprintln!("Response failed: {e}");
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
