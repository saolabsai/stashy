use serde_json::{json, Value};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::process::{Child, Command};
use std::thread;
use std::time::{Duration, Instant};
use tiny_http::{Response, Server};

struct Cache(Child);

impl Drop for Cache {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn waits_for_last_page_and_retains_chunks_after_a_failed_reload() {
    let upstream = Server::http("127.0.0.1:0").unwrap();
    let next_request = || {
        upstream
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap()
    };
    let addr: SocketAddr = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let _cache = Cache(
        Command::new(env!("CARGO_BIN_EXE_stashy"))
            .args(["qdrant", "fixture"])
            .env("QDRANT_URL", format!("http://{}", upstream.server_addr()))
            .env("QDRANT_TEXT_FIELD", "text")
            .env("QDRANT_TENANT_FIELD", "tenant_id")
            .env_remove("QDRANT_VECTOR_NAME")
            .env_remove("QDRANT_FIXED_TENANT")
            .env_remove("QDRANT_API_KEY")
            .env("STASHY_PORT", addr.port().to_string())
            .spawn()
            .unwrap(),
    );
    let metadata =
        json!({"result":{"config":{"params":{"vectors":{"size":2,"distance":"Cosine"}}}}});
    next_request()
        .respond(Response::from_string(metadata.to_string()))
        .unwrap();
    let page = |id, vector: [f32; 2], offset: Value| {
        json!({"result":{
            "points":[{"id":id,"vector":vector,"payload":{"tenant_id":"a","text":format!("chunk {id}")}}],
            "next_page_offset":offset
        }})
    };
    next_request()
        .respond(Response::from_string(
            page(1, [0., 1.], json!(2)).to_string(),
        ))
        .unwrap();
    let mut pending = next_request();
    let body: Value = serde_json::from_reader(pending.as_reader()).unwrap();
    assert_eq!(body["offset"], 2);
    assert!(
        TcpStream::connect(addr).is_err(),
        "search port opened during preload"
    );
    pending
        .respond(Response::from_string(
            page(2, [1., 0.], Value::Null).to_string(),
        ))
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    while TcpStream::connect(addr).is_err() {
        assert!(Instant::now() < deadline, "cache did not start");
        thread::sleep(Duration::from_millis(10));
    }
    let reload = thread::spawn(move || ureq::post(format!("http://{addr}/reload")).send_empty());
    next_request().respond(Response::empty(503)).unwrap();
    assert!(matches!(
        reload.join().unwrap(),
        Err(ureq::Error::StatusCode(502))
    ));
    drop(upstream);
    let result: Value = ureq::post(format!("http://{addr}/search"))
        .send_json(json!({"tenant_id":"a","embedding":[1,0],"k":2}))
        .unwrap()
        .body_mut()
        .read_json()
        .unwrap();
    assert_eq!(result["hits"][0]["text"], "chunk 2");
    assert_eq!(result["hits"][1]["text"], "chunk 1");
}
