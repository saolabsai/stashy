use crate::store::{Chunk, Store};
use percent_encoding::{utf8_percent_encode, NON_ALPHANUMERIC};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::env;
use std::error::Error;
use std::time::Duration;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub struct Qdrant {
    agent: ureq::Agent,
    collection_url: String,
    api_key: Option<String>,
    vector_name: Option<String>,
    text_field: String,
    tenant_field: String,
    fixed_tenant: Option<String>,
    source_field: String,
}

#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(untagged)]
enum PointId {
    Number(u64),
    Uuid(String),
}

impl PointId {
    fn into_string(self) -> String {
        match self {
            Self::Number(n) => n.to_string(),
            Self::Uuid(s) => s,
        }
    }
}

#[derive(Deserialize)]
struct Response<T> {
    result: T,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Vector {
    Unnamed(Vec<f32>),
    Named(HashMap<String, Vec<f32>>),
}

#[derive(Deserialize)]
struct Point {
    id: PointId,
    payload: Map<String, Value>,
    vector: Vector,
}

#[derive(Deserialize)]
struct Page {
    points: Vec<Point>,
    #[serde(deserialize_with = "Option::deserialize")]
    next_page_offset: Option<PointId>,
}

fn setting(name: &str) -> Option<String> {
    env::var(name).ok().filter(|v| !v.is_empty())
}

impl Qdrant {
    pub fn new(collection: &str) -> Result<Self> {
        if collection.trim().is_empty() || matches!(collection, "." | "..") {
            return Err("provide a collection name".into());
        }
        let base = setting("QDRANT_URL").unwrap_or_else(|| "http://127.0.0.1:6333".into());
        let collection_url = format!(
            "{}/collections/{}",
            base.trim_end_matches('/'),
            utf8_percent_encode(collection, NON_ALPHANUMERIC)
        );
        Ok(Self {
            agent: ureq::Agent::config_builder()
                .timeout_global(Some(Duration::from_secs(60)))
                .max_redirects(0)
                .build()
                .new_agent(),
            collection_url,
            api_key: setting("QDRANT_API_KEY"),
            vector_name: setting("QDRANT_VECTOR_NAME"),
            text_field: setting("QDRANT_TEXT_FIELD").unwrap_or_else(|| "text".into()),
            tenant_field: setting("QDRANT_TENANT_FIELD").unwrap_or_else(|| "tenant_id".into()),
            fixed_tenant: setting("QDRANT_FIXED_TENANT"),
            source_field: setting("QDRANT_SOURCE_FIELD").unwrap_or_else(|| "source_id".into()),
        })
    }

    fn dimensions(&self) -> Result<usize> {
        let mut request = self.agent.get(&self.collection_url);
        if let Some(key) = &self.api_key {
            request = request.header("api-key", key);
        }
        let info: Response<Value> = request.call()?.body_mut().read_json()?;
        let vectors = info
            .result
            .pointer("/config/params/vectors")
            .ok_or("missing collection vector configuration")?;
        let config = match &self.vector_name {
            Some(name) => vectors
                .get(name)
                .ok_or("configured vector name missing from collection")?,
            None => vectors,
        };
        if config.get("distance").and_then(Value::as_str) != Some("Cosine")
            || !config["multivector_config"].is_null()
        {
            return Err(
                "select a single dense Cosine vector (set QDRANT_VECTOR_NAME for named vectors)"
                    .into(),
            );
        }
        let dimensions = config["size"]
            .as_u64()
            .ok_or("missing vector size")?
            .try_into()?;
        if dimensions == 0 {
            return Err("invalid vector size".into());
        }
        Ok(dimensions)
    }
}

impl crate::ChunkSource for Qdrant {
    fn preload(&self) -> Result<Store> {
        let mut store = Store::new(Some(self.dimensions()?));
        let url = format!("{}/points/scroll", self.collection_url);
        let mut fields = vec![&self.text_field, &self.source_field];
        if self.fixed_tenant.is_none() {
            fields.push(&self.tenant_field);
        }
        let vectors = self
            .vector_name
            .as_ref()
            .map_or(json!(true), |name| json!([name]));
        let mut body = json!({"limit": 128, "with_payload": fields, "with_vector": vectors});
        let mut seen_offsets = HashSet::new();
        loop {
            let mut request = self.agent.post(&url);
            if let Some(key) = &self.api_key {
                request = request.header("api-key", key);
            }
            let page: Response<Page> = request
                .send_json(&body)?
                .body_mut()
                .with_config()
                .limit(64 * 1024 * 1024)
                .read_json()?;
            for point in page.result.points {
                self.insert_point(&mut store, point)?;
            }
            let Some(offset) = page.result.next_page_offset else {
                return Ok(store);
            };
            if !seen_offsets.insert(offset.clone()) {
                return Err("Qdrant repeated a page offset".into());
            }
            body["offset"] = json!(offset);
        }
    }
}

impl Qdrant {
    fn insert_point(&self, store: &mut Store, point: Point) -> Result<()> {
        let id = point.id.into_string();
        let payload_id = |field: &str| -> Result<String> {
            match point.payload.get(field) {
                Some(Value::String(s)) => Ok(s.clone()),
                Some(Value::Number(n)) if n.is_u64() || n.is_i64() => Ok(n.to_string()),
                _ => Err(format!(
                    "point {id} requires a string or integer in payload field {field}"
                )
                .into()),
            }
        };
        let tenant = match &self.fixed_tenant {
            Some(s) => s.clone(),
            None => payload_id(&self.tenant_field)?,
        };
        let source_id = if point.payload.contains_key(&self.source_field) {
            payload_id(&self.source_field)?
        } else {
            id.clone()
        };
        let text = point
            .payload
            .get(&self.text_field)
            .and_then(Value::as_str)
            .ok_or_else(|| {
                format!(
                    "point {id} requires text in payload field {}",
                    self.text_field
                )
            })?;
        let embedding = match (point.vector, &self.vector_name) {
            (Vector::Unnamed(v), None) => v,
            (Vector::Named(mut vectors), Some(name)) => vectors
                .remove(name)
                .ok_or_else(|| format!("point {id} lacks vector {name}"))?,
            _ => {
                return Err(format!("point {id} does not match the configured vector type").into())
            }
        };
        store.insert(
            tenant,
            id,
            Chunk {
                source_id,
                text: text.into(),
                embedding,
            },
        )?;
        Ok(())
    }
}
