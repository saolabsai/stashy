use indexmap::IndexMap;
use serde::Serialize;
use std::collections::HashMap;

pub struct Chunk {
    pub source_id: String,
    pub text: String,
    pub embedding: Vec<f32>,
}

#[derive(Serialize)]
pub struct Hit<'a> {
    pub id: &'a str,
    pub source_id: &'a str,
    pub text: &'a str,
    pub score: f32,
}

pub struct Store {
    dimensions: Option<usize>,
    tenants: HashMap<String, Tenant>,
    count: usize,
}

struct Passage {
    source_id: String,
    text: String,
}

#[derive(Default)]
struct Tenant {
    passages: IndexMap<String, Passage>,
    embeddings: Vec<f32>,
}

fn cosine(unit_vector: &[f32], unit_query: &[f32]) -> f32 {
    // Independent lanes let the compiler vectorize the dot product on a baseline CPU.
    let mut lanes = [0.0; 8];
    let vectors = unit_vector.chunks_exact(8);
    let queries = unit_query.chunks_exact(8);
    let tail: f32 = vectors
        .remainder()
        .iter()
        .zip(queries.remainder())
        .map(|(a, b)| a * b)
        .sum();
    for (v, q) in vectors.zip(queries) {
        for i in 0..8 {
            lanes[i] += v[i] * q[i];
        }
    }
    (lanes.iter().sum::<f32>() + tail).clamp(-1.0, 1.0)
}

fn normalize(vector: &mut [f32], dimensions: Option<usize>) -> Result<(), &'static str> {
    if dimensions.is_some_and(|n| n != vector.len()) {
        return Err("embedding dimensions do not match the collection");
    }
    // Use f64 for the norm so even the smallest and largest finite f32 inputs work.
    let length = vector
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt();
    if length == 0.0 || !length.is_finite() {
        return Err("embedding must be a nonempty, finite, nonzero vector");
    }
    for x in vector {
        *x = (f64::from(*x) / length) as f32;
    }
    Ok(())
}

impl Store {
    pub fn new(dimensions: Option<usize>) -> Self {
        Self {
            dimensions,
            tenants: HashMap::new(),
            count: 0,
        }
    }

    pub fn insert(
        &mut self,
        tenant: String,
        id: String,
        mut chunk: Chunk,
    ) -> Result<(), &'static str> {
        if [tenant.as_str(), &id, &chunk.source_id, &chunk.text]
            .iter()
            .any(|s| s.trim().is_empty())
        {
            return Err("tenant, chunk ID, source ID and text must contain text");
        }
        normalize(&mut chunk.embedding, self.dimensions)?;
        let tenant = self.tenants.entry(tenant).or_default();
        if tenant.passages.contains_key(&id) {
            return Err("duplicate chunk ID in tenant");
        }
        self.dimensions = Some(chunk.embedding.len());
        tenant.embeddings.extend_from_slice(&chunk.embedding);
        tenant.passages.insert(
            id,
            Passage {
                source_id: chunk.source_id,
                text: chunk.text,
            },
        );
        self.count += 1;
        Ok(())
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn search(
        &self,
        tenant: &str,
        mut query: Vec<f32>,
        k: usize,
    ) -> Result<Vec<Hit<'_>>, &'static str> {
        if tenant.trim().is_empty() || k == 0 {
            return Err("provide a tenant and a positive k");
        }
        normalize(&mut query, self.dimensions)?;
        let Some(chunks) = self.tenants.get(tenant) else {
            return Ok(Vec::new());
        };
        let mut hits: Vec<_> = chunks
            .embeddings
            .chunks_exact(query.len())
            .map(|vector| cosine(vector, &query))
            .enumerate()
            .collect();
        let passage = |i: usize| chunks.passages.get_index(i).unwrap();
        let best_first = |a: &(usize, f32), b: &(usize, f32)| {
            b.1.total_cmp(&a.1)
                .then_with(|| passage(a.0).0.cmp(passage(b.0).0))
        };
        if k < hits.len() {
            hits.select_nth_unstable_by(k, best_first);
            hits.truncate(k);
        }
        hits.sort_unstable_by(best_first);
        Ok(hits
            .into_iter()
            .map(|(i, score)| {
                let (id, row) = passage(i);
                Hit {
                    id,
                    source_id: &row.source_id,
                    text: &row.text,
                    score,
                }
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(embedding: Vec<f32>) -> Chunk {
        Chunk {
            source_id: "guide".into(),
            text: "A passage".into(),
            embedding,
        }
    }

    #[test]
    fn dot_product_includes_partial_lanes() {
        let mut vector = vec![1.0; 11];
        normalize(&mut vector, Some(11)).unwrap();
        assert!((cosine(&vector, &vector) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn exact_cosine_is_scoped_sorted_and_deterministic() {
        let mut index = Store::new(Some(2));
        for (tenant, id, vector) in [
            ("a", "z", vec![1.0, 0.0]),
            ("a", "b", vec![8.0, 0.0]),
            ("a", "c", vec![200.0, 200.0]),
            ("a", "d", vec![-1.0, 0.0]),
            ("other", "private", vec![1.0, 0.0]),
        ] {
            index
                .insert(tenant.into(), id.into(), chunk(vector))
                .unwrap();
        }
        let hits = index.search("a", vec![3.0, 0.0], 3).unwrap();
        assert_eq!(
            hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
            ["b", "z", "c"]
        );
        assert!((hits[2].score - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert_eq!(index.search("a", vec![1.0, 0.0], 20).unwrap().len(), 4);
        assert!(index
            .search("unknown", vec![1.0, 0.0], 1)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn rejects_invalid_input_and_duplicate_chunks() {
        let mut index = Store::new(Some(1));
        index
            .insert("a".into(), "1".into(), chunk(vec![f32::MAX]))
            .unwrap();
        assert!(index
            .insert("a".into(), "1".into(), chunk(vec![1.0]))
            .is_err());
        assert!(index
            .insert("a".into(), "2".into(), chunk(vec![1.0, 2.0]))
            .is_err());
        for query in [
            vec![],
            vec![0.0],
            vec![f32::NAN],
            vec![f32::INFINITY],
            vec![0.0, 1.0],
        ] {
            assert!(index.search("a", query, 1).is_err());
        }
        assert!(index.search("a", vec![1.0], 0).is_err());
        assert_eq!(index.count(), 1);
    }
}
