use crate::store::{Chunk, Store};
use crate::ChunkSource;
use pgvector::Vector;
use postgres::{Config, IsolationLevel};
use std::env;
use std::error::Error;
use std::time::Duration;
use tokio_postgres_rustls::MakeRustlsConnect;

pub struct PgVector {
    connection: Config,
    select: String,
}

// PostgreSQL identifiers cannot be bound as query parameters.
fn identifier(name: &str) -> Result<String, Box<dyn Error>> {
    if name.is_empty() || name.len() > 63 || name.contains('\0') {
        return Err("PostgreSQL identifiers must contain 1 to 63 bytes and no NUL".into());
    }
    Ok(format!("\"{}\"", name.replace('"', "\"\"")))
}

impl PgVector {
    pub fn new(table: &str) -> Result<Self, Box<dyn Error>> {
        let mut connection: Config = env::var("PGVECTOR_URL")
            .map_err(|_| "set PGVECTOR_URL")?
            .parse()?;
        if connection.get_connect_timeout().is_none() {
            connection.connect_timeout(Duration::from_secs(15));
        }
        let schema = identifier(&env::var("PGVECTOR_SCHEMA").unwrap_or_else(|_| "public".into()))?;
        let table = identifier(table)?;
        let column = |name: &str, default: &str| {
            identifier(&env::var(name).unwrap_or_else(|_| default.into()))
        };
        let id = column("PGVECTOR_ID_COLUMN", "id")?;
        let tenant = column("PGVECTOR_TENANT_COLUMN", "tenant_id")?;
        let source = column("PGVECTOR_SOURCE_COLUMN", "source_id")?;
        let text = column("PGVECTOR_TEXT_COLUMN", "text")?;
        let embedding = column("PGVECTOR_EMBEDDING_COLUMN", "embedding")?;
        let select = format!("SELECT {id}::text, {tenant}::text, {source}::text, {text}::text, {embedding} FROM {schema}.{table}");
        Ok(Self { connection, select })
    }
}

impl ChunkSource for PgVector {
    fn preload(&self) -> Result<Store, Box<dyn Error>> {
        let mut client = self
            .connection
            .connect(MakeRustlsConnect::with_webpki_roots())?;
        let mut transaction = client
            .build_transaction()
            .read_only(true)
            .isolation_level(IsolationLevel::RepeatableRead)
            .start()?;
        transaction.batch_execute(&format!(
            "DECLARE chunks NO SCROLL CURSOR FOR {}",
            self.select
        ))?;
        let fetch = transaction.prepare("FETCH FORWARD 128 FROM chunks")?;
        if fetch.columns()[4].type_().name() != "vector" {
            return Err("the pgvector embedding column must have type vector".into());
        }
        let mut store = Store::new(None);
        loop {
            let rows = transaction.query(&fetch, &[])?;
            if rows.is_empty() {
                break;
            }
            for row in rows {
                let embedding: Vector = row.try_get(4)?;
                store.insert(
                    row.try_get(1)?,
                    row.try_get(0)?,
                    Chunk {
                        source_id: row.try_get(2)?,
                        text: row.try_get(3)?,
                        embedding: embedding.into(),
                    },
                )?;
            }
        }
        transaction.commit()?;
        Ok(store)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configured_names_stay_single_identifiers() {
        assert_eq!(identifier("Sales.Log").unwrap(), "\"Sales.Log\"");
        assert_eq!(identifier("chunk\"id").unwrap(), "\"chunk\"\"id\"");
        assert!(identifier("").is_err());
        assert!(identifier("bad\0name").is_err());
    }
}
