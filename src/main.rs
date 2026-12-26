//! Ternary vector search server — high-performance Rust replacement for the Python semantic search server.

mod concepts;
mod vectors;

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use axum::{
    extract::{Path, Query, Request, State},
    http::{header, StatusCode},
    middleware::{self, Next},
    response::IntoResponse,
    routing::get,
    Json, Router,
};
use clap::Parser;
use serde::{Deserialize, Serialize};

use concepts::ConceptAnalysis;
use vectors::{SearchHit, VectorStore, DIM};

/// CLI args.
#[derive(Parser, Debug)]
#[command(
    name = "ternary-search",
    about = "High-performance ternary vector search server"
)]
struct Args {
    /// Path to fleet_embeddings.ndjson
    #[arg(long, env = "VECTORS_FILE")]
    vectors: String,

    /// Path to concept_analysis.json (optional)
    #[arg(long, env = "ANALYSIS_FILE")]
    analysis: Option<String>,

    /// Address to listen on. Anything but this machine needs SEARCH_TOKEN.
    #[arg(long, env = "HOST", default_value = "127.0.0.1")]
    host: IpAddr,

    /// Port to listen on
    #[arg(long, env = "PORT", default_value = "7777")]
    port: u16,

    /// Concept boost multiplier for guided search
    #[arg(long, env = "CONCEPT_BOOST", default_value = "1.15")]
    concept_boost: f32,

    /// Number of Tokio worker threads (0 = auto)
    #[arg(long, env = "WORKER_THREADS", default_value = "0")]
    worker_threads: usize,
}

/// Shared application state.
#[derive(Clone)]
struct AppState {
    store: Arc<VectorStore>,
    analysis: Arc<ConceptAnalysis>,
    concept_boost: f32,
}

/// Query params for /search.
#[derive(Deserialize)]
struct SearchQuery {
    q: Option<String>,
    k: Option<usize>,
}

/// Search response.
#[derive(Serialize)]
struct SearchResponse {
    query: String,
    concept: Option<String>,
    concept_confidence: f32,
    results: Vec<SearchHit>,
    cross_pollination: Vec<SearchHit>,
    search_time_ms: f64,
    total_crates: usize,
}

/// /concepts response.
#[derive(Serialize)]
struct ConceptsResponse {
    concepts: HashMap<String, vectors::ConceptInfo>,
}

/// /concept/:name response.
#[derive(Serialize)]
struct ConceptDetail {
    concept: String,
    count: usize,
    members_sample: Vec<String>,
}

/// /cross response.
#[derive(Serialize)]
struct CrossResponse {
    cross_pollination: Vec<concepts::CrossPair>,
}

/// /frontier response.
#[derive(Serialize)]
struct FrontierResponse {
    frontier: Vec<concepts::FrontierEntry>,
}

/// /stats response.
#[derive(Serialize)]
struct StatsResponse {
    total_crates: usize,
    dimensions: usize,
    concepts: usize,
    engine: &'static str,
}

/// Parse a query string into 384 floats.
/// Accepts comma-separated values or raw float array.
fn parse_query_vector(q: &str) -> Option<[f32; DIM]> {
    // Try parsing as comma-separated f32 values
    let parts: Vec<&str> = q.split(',').collect();
    if parts.len() != DIM {
        return None;
    }
    let mut arr = [0.0f32; DIM];
    for (i, p) in parts.iter().enumerate() {
        arr[i] = p.trim().parse().ok()?;
    }
    // NaN, infinity, or too large to measure a length.
    if !arr.iter().map(|x| x * x).sum::<f32>().is_finite() {
        return None;
    }
    Some(arr)
}

/// GET /search?q=...&k=10
async fn search_handler(
    State(state): State<AppState>,
    Query(params): Query<SearchQuery>,
) -> Result<Json<SearchResponse>, (StatusCode, String)> {
    let q = params
        .q
        .ok_or((StatusCode::BAD_REQUEST, "Missing ?q= parameter".into()))?;

    let top_k = params.k.unwrap_or(10).clamp(1, 100);

    // Parse the query vector — q is expected to be comma-separated f32 values
    // This is the pre-computed embedding from the client (BGE model output)
    let query_vec = parse_query_vector(&q).ok_or_else(|| {
        (
            StatusCode::BAD_REQUEST,
            format!(
                "Expected {} finite comma-separated float values, got: {}",
                DIM,
                q.chars().take(80).collect::<String>()
            ),
        )
    })?;

    let start = std::time::Instant::now();

    let (scored, concept_info) = state.store.search(&query_vec, top_k, state.concept_boost);

    let concept_name = concept_info.as_ref().map(|(c, _)| c.clone());
    let concept_conf = concept_info.as_ref().map(|(_, s)| *s).unwrap_or(0.0);

    // Build primary results
    let results: Vec<SearchHit> = scored
        .iter()
        .map(|(idx, score)| {
            let in_concept = concept_name
                .as_ref()
                .map(|c| state.store.concepts[*idx].iter().any(|x| x == c))
                .unwrap_or(false);
            state.store.hit(*idx, *score, in_concept)
        })
        .collect();

    // Cross-pollination: crates NOT in the matched concept
    let cross_raw = state
        .store
        .cross_pollination(&query_vec, concept_name.as_deref(), 5);
    let cross: Vec<SearchHit> = cross_raw
        .iter()
        .map(|(idx, score)| state.store.hit(*idx, *score, false))
        .collect();

    let elapsed = start.elapsed().as_secs_f64() * 1000.0;

    Ok(Json(SearchResponse {
        query: format!("vec[{}]", DIM),
        concept: concept_name,
        concept_confidence: (concept_conf * 10000.0).round() / 10000.0,
        results,
        cross_pollination: cross,
        search_time_ms: (elapsed * 10.0).round() / 10.0,
        total_crates: state.store.len,
    }))
}

/// GET /concepts
async fn concepts_handler(State(state): State<AppState>) -> Json<ConceptsResponse> {
    Json(ConceptsResponse {
        concepts: state.store.concept_info(),
    })
}

/// GET /concept/:name
async fn concept_detail_handler(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<ConceptDetail>, (StatusCode, String)> {
    match state.store.concept_index.get(&name) {
        Some(indices) => {
            let members_sample: Vec<String> = indices
                .iter()
                .take(50)
                .map(|&i| state.store.names[i].clone())
                .collect();
            Ok(Json(ConceptDetail {
                concept: name,
                count: indices.len(),
                members_sample,
            }))
        }
        None => Err((StatusCode::NOT_FOUND, format!("Unknown concept: {name}"))),
    }
}

/// GET /cross
async fn cross_handler(State(state): State<AppState>) -> Json<CrossResponse> {
    Json(CrossResponse {
        cross_pollination: state.analysis.cross.iter().take(20).cloned().collect(),
    })
}

/// GET /frontier
async fn frontier_handler(State(state): State<AppState>) -> Json<FrontierResponse> {
    Json(FrontierResponse {
        frontier: state.analysis.frontier.iter().take(20).cloned().collect(),
    })
}

/// GET /stats
async fn stats_handler(State(state): State<AppState>) -> Json<StatsResponse> {
    Json(StatsResponse {
        total_crates: state.store.len,
        dimensions: DIM,
        concepts: state.store.concept_index.len(),
        engine: concat!(
            "ternary-search-rs/",
            env!("CARGO_PKG_VERSION"),
            " (rust+axum+rayon)"
        ),
    })
}

/// GET /healthz
async fn healthz_handler() -> &'static str {
    "ok"
}

/// GET / — API info
async fn root_handler() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "service": "SuperInstance Ternary Search",
        "version": env!("CARGO_PKG_VERSION"),
        "endpoints": [
            "/search?q=<comma-separated-384-floats>&k=10",
            "/concepts",
            "/concept/:name",
            "/cross",
            "/frontier",
            "/stats",
            "/healthz"
        ]
    }))
}

/// The shortest token that is accepted.
const TOKEN_LENGTH: usize = 16;

/// No token is fine as long as only this machine can reach the server.
fn check_token(host: IpAddr, token: Option<String>) -> Result<Option<String>, String> {
    let token = token.filter(|t| !t.is_empty());
    match &token {
        Some(t) if t.len() < TOKEN_LENGTH || !t.bytes().all(|b| b.is_ascii_graphic()) => Err(
            format!("SEARCH_TOKEN needs at least {TOKEN_LENGTH} visible ASCII characters"),
        ),
        None if !host.is_loopback() => Err(format!(
            "{host} can be reached from other machines, so set SEARCH_TOKEN"
        )),
        _ => Ok(token),
    }
}

/// Ask for `Authorization: Bearer <token>` on everything but `/healthz`.
fn require_token(router: Router, token: &str) -> Router {
    let wanted: Arc<str> = format!("Bearer {token}").into();
    router.layer(middleware::from_fn(move |request: Request, next: Next| {
        let wanted = wanted.clone();
        async move {
            let sent = request.headers().get(header::AUTHORIZATION);
            let sent = sent.map_or(&b""[..], |value| value.as_bytes());
            if request.uri().path() == "/healthz" || same(sent, wanted.as_bytes()) {
                next.run(request).await
            } else {
                StatusCode::UNAUTHORIZED.into_response()
            }
        }
    }))
}

/// Compare without telling by the time it takes how much was right.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |all, (x, y)| all | (x ^ y)) == 0
}

fn main() {
    tracing_subscriber::fmt()
        .with_target(false)
        .compact()
        .init();

    let args = Args::parse();

    let token = check_token(args.host, std::env::var("SEARCH_TOKEN").ok()).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    });

    let vectors_path = args.vectors.as_str();
    let analysis_path = args.analysis.as_deref();

    tracing::info!("Loading vectors from {vectors_path}");

    // Load vectors (blocking — startup only)
    let store =
        VectorStore::load(std::path::Path::new(vectors_path)).expect("Failed to load vectors");

    let analysis =
        ConceptAnalysis::load_or_compute(analysis_path.map(std::path::Path::new), &store)
            .expect("Failed to load analysis");

    let state = AppState {
        store: Arc::new(store),
        analysis: Arc::new(analysis),
        concept_boost: args.concept_boost,
    };

    // Build router
    let app = Router::new()
        .route("/", get(root_handler))
        .route("/search", get(search_handler))
        .route("/concepts", get(concepts_handler))
        .route("/concept/{name}", get(concept_detail_handler))
        .route("/cross", get(cross_handler))
        .route("/frontier", get(frontier_handler))
        .route("/stats", get(stats_handler))
        .route("/healthz", get(healthz_handler))
        .with_state(state);
    let app = match token {
        Some(token) => require_token(app, &token),
        None => app,
    };

    let addr = SocketAddr::new(args.host, args.port);
    tracing::info!("🚀 Listening on http://{addr}");

    // Configure Tokio runtime
    let mut builder = tokio::runtime::Builder::new_multi_thread();
    builder.enable_all();
    if args.worker_threads > 0 {
        builder.worker_threads(args.worker_threads);
    }
    let rt = builder.build().expect("Failed to build Tokio runtime");

    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .expect("Failed to bind");
        axum::serve(listener, app).await.expect("Server error");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows are given by their first two coordinates; the rest are zero.
    fn store(rows: &[(&str, &str, f32, f32)]) -> VectorStore {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("tsearch-{}-{n}", std::process::id()));
        let text: String = rows
            .iter()
            .map(|(name, concept, x, y)| {
                let mut values = vec![0.0f32; DIM];
                values[0] = *x;
                values[1] = *y;
                serde_json::json!({"name": name, "description": "d",
                    "concepts": [concept], "values": values})
                .to_string()
                    + "\n"
            })
            .collect();
        std::fs::write(&path, text).unwrap();
        let store = VectorStore::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        store
    }

    fn query(x: f32, y: f32) -> [f32; DIM] {
        let mut q = [0.0f32; DIM];
        q[0] = x;
        q[1] = y;
        q
    }

    #[test]
    fn concept_is_chosen_by_angle_not_length() {
        let s = store(&[("long", "a", 30.0, 40.0), ("near", "b", 1.0, 0.0)]);
        let (_, concept) = s.search(&query(2.0, 0.0), 2, 1.15);
        let (name, similarity) = concept.unwrap();
        assert_eq!(name, "b");
        assert!((similarity - 1.0).abs() < 1e-6);
    }

    #[test]
    fn boost_never_lowers_a_score() {
        let s = store(&[("for", "a", 1.0, 0.0), ("against", "a", -0.1, 1.0)]);
        let (scored, _) = s.search(&query(1.0, 0.0), 2, 1.15);
        let against = scored.iter().find(|(i, _)| *i == 1).unwrap().1;
        assert!(against >= -0.1 / 1.01f32.sqrt(), "{against}");
    }

    #[test]
    fn non_finite_queries_are_refused() {
        for bad in ["NaN", "inf", "1e39"] {
            let q = format!("{bad}{}", ",0".repeat(DIM - 1));
            assert!(parse_query_vector(&q).is_none(), "{bad}");
        }
    }

    #[test]
    fn other_machines_need_a_token() {
        let local: IpAddr = "127.0.0.1".parse().unwrap();
        let open: IpAddr = "0.0.0.0".parse().unwrap();
        assert_eq!(check_token(local, None), Ok(None));
        assert!(check_token(open, None).is_err());
        assert!(check_token(open, Some(String::new())).is_err());
        assert!(check_token(open, Some("short".into())).is_err());
        assert!(check_token(open, Some("0123456789abcdef".into())).is_ok());
    }

    #[test]
    fn top_k_matches_a_full_sort() {
        let mut s = 5u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 2001) as f32 / 1000.0 - 1.0
        };
        let names: Vec<String> = (0..40).map(|i| i.to_string()).collect();
        let rows: Vec<_> = names
            .iter()
            .map(|n| (n.as_str(), "a", rnd(), rnd()))
            .collect();
        let st = store(&rows);
        for _ in 0..50 {
            let (x, y) = (rnd(), rnd());
            let mut want: Vec<f32> = rows
                .iter()
                .map(|r| {
                    let cos = (x * r.2 + y * r.3) / (x.hypot(y) * r.2.hypot(r.3));
                    cos + cos.abs() * 0.15
                })
                .collect();
            want.sort_by(|a, b| b.total_cmp(a));
            let (got, _) = st.search(&query(x, y), 5, 1.15);
            for (g, w) in got.iter().zip(&want) {
                assert!((g.1 - w).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn long_multibyte_query_is_a_bad_request() {
        let state = AppState {
            store: Arc::new(store(&[("x", "a", 1.0, 0.0)])),
            analysis: Arc::new(ConceptAnalysis {
                cross: vec![],
                frontier: vec![],
            }),
            concept_boost: 1.15,
        };
        let q = format!("x{}", "é".repeat(100));
        let params = SearchQuery {
            q: Some(q),
            k: None,
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let result = runtime.block_on(search_handler(State(state), Query(params)));
        assert_eq!(result.err().unwrap().0, StatusCode::BAD_REQUEST);
    }
}

#[cfg(test)]
mod version_tests {
    #[test]
    fn the_reported_version_is_the_package_version() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let info = runtime.block_on(super::root_handler());
        assert_eq!(info.0["version"], env!("CARGO_PKG_VERSION"));
    }
}
