use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::header::{self, HeaderName, HeaderValue};
use axum::http::{Method, Request, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::json;
use tower_http::cors::{AllowOrigin, CorsLayer};

use super::AppState;

/// Control Center WebUI oturum çerezinin adı (`HttpOnly; SameSite=Strict`).
pub const SESSION_COOKIE_NAME: &str = "velocers_session";

/// Yerel API sunucusunun 4 katmanlı güvenlik yapılandırması.
#[derive(Debug, Clone)]
pub struct SecurityConfig {
    /// Sunucunun dinlediği yerel adres (ör. `127.0.0.1`).
    pub bind_host: String,
    /// İsteğe bağlı API anahtarı; `Some(key)` olduğunda `/api/*` ve `/v1/*` uçları
    /// geçerli `Authorization: Bearer`, `x-api-key` veya `velocers_session` çerezi gerektirir.
    pub api_key: Option<String>,
    /// Anahtar dosyasının yolu (yalnızca bilgilendirme için).
    pub api_key_path: Option<PathBuf>,
    /// Her sunucu başlangıcında bellekte üretilen 256-bit WebUI oturum belirteci.
    pub session_token: String,
}

impl SecurityConfig {
    /// Üretim sunucusu (`velocers serve`) için tam güvenlik yapılandırması oluşturur.
    ///
    /// - `no_auth == true`: API anahtarı kontrolü kapatılır, ancak `Host` (DNS Rebinding),
    ///   `Origin` ve `Sec-Fetch-Site` korumaları her zaman aktif kalır.
    /// - `explicit_key`: `--api-key` veya `VELOCERS_API_KEY` ile verilen anahtar.
    /// - Aksi halde `~/.config/velocers/api_key` (`0600`) dosyasından kalıcı yerel anahtar
    ///   yüklenir veya ilk çalıştırmada kriptografik olarak rastgele üretilip kaydedilir.
    pub fn for_server(
        bind_host: impl Into<String>,
        explicit_key: Option<String>,
        no_auth: bool,
    ) -> Result<Self> {
        let session_token = generate_secret_hex(32);
        let bind_host = bind_host.into();

        if no_auth {
            return Ok(Self {
                bind_host,
                api_key: None,
                api_key_path: None,
                session_token,
            });
        }

        if let Some(key) = explicit_key.filter(|k| !k.trim().is_empty()) {
            return Ok(Self {
                bind_host,
                api_key: Some(key),
                api_key_path: None,
                session_token,
            });
        }

        let (key, path) = load_or_create_persisted_api_key()?;
        Ok(Self {
            bind_host,
            api_key: Some(key),
            api_key_path: Some(path),
            session_token,
        })
    }

    /// Açık anahtar ve dinleme adresiyle tam korumalı test yapılandırması.
    #[cfg(test)]
    pub fn enforced_for_test(api_key: impl Into<String>) -> Self {
        Self {
            bind_host: "127.0.0.1".to_string(),
            api_key: Some(api_key.into()),
            api_key_path: None,
            session_token: generate_secret_hex(32),
        }
    }

    /// Mevcut protokol/API birim testleri için Host+Origin korumalı ama anahtar zorlamasız yapılandırma.
    pub fn permissive_local() -> Self {
        Self {
            bind_host: "127.0.0.1".to_string(),
            api_key: None,
            api_key_path: None,
            session_token: generate_secret_hex(32),
        }
    }

    /// `config_gen` çıktılarında gösterilecek API anahtarını döndürür.
    pub fn display_api_key(&self) -> &str {
        self.api_key.as_deref().unwrap_or("velocers-local")
    }

    /// `GET /` WebUI yanıtına eklenecek `Set-Cookie` başlık değerini oluşturur.
    pub fn session_cookie_header(&self) -> String {
        format!(
            "{SESSION_COOKIE_NAME}={}; HttpOnly; SameSite=Strict; Path=/",
            self.session_token
        )
    }
}

/// Varsayılan kalıcı API anahtarı dosya yolunu döndürür (`~/.config/velocers/api_key`).
pub fn default_api_key_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("velocers").join("api_key"));
    }
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join(".config")
            .join("velocers")
            .join("api_key")
    })
}

pub fn load_or_create_persisted_api_key() -> Result<(String, PathBuf)> {
    let path = default_api_key_path()
        .context("HOME veya XDG_CONFIG_HOME bulunamadığı için yerel API anahtarı kaydedilemedi")?;

    if path.is_file() {
        let existing = std::fs::read_to_string(&path)
            .with_context(|| format!("API anahtarı okunamadı: {}", path.display()))?;
        let trimmed = existing.trim();
        if !trimmed.is_empty() {
            return Ok((trimmed.to_string(), path));
        }
    }

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Yapılandırma dizini oluşturulamadı: {}", parent.display()))?;
    }

    let key = format!("vrs_{}", generate_secret_hex(24));
    std::fs::write(&path, format!("{key}\n"))
        .with_context(|| format!("Yerel API anahtarı yazılamadı: {}", path.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }

    Ok((key, path))
}

/// İşletim sistemi entropi kaynağından (`/dev/urandom`) `byte_len` baytlık güvenli hex belirteç üretir.
pub fn generate_secret_hex(byte_len: usize) -> String {
    let mut buf = vec![0u8; byte_len];
    let filled = File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut buf))
        .is_ok();

    if !filled {
        // Unix dışı / fallback: zaman + süreç kimliği karıştırması
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut seed = (nanos as u64)
            ^ ((nanos >> 64) as u64)
            ^ ((std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for b in &mut buf {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *b = (seed & 0xff) as u8;
        }
    }

    let mut hex = String::with_capacity(byte_len * 2);
    for b in buf {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

/// Zamanlama saldırılarına karşı sabit zamanlı bayt karşılaştırması.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// `Host` başlığından port bilgisini sıyırarak ham host adını çıkarır (IPv4, IPv6 ve alan adı uyumlu).
fn extract_host_without_port(raw_host: &str) -> &str {
    let trimmed = raw_host.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        if let Some(end) = rest.find(']') {
            return &rest[..end];
        }
        return trimmed;
    }
    match trimmed.rsplit_once(':') {
        Some((host, port)) if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => host,
        _ => trimmed,
    }
}

/// DNS Rebinding koruması: yalnızca loopback (`127.0.0.1`, `localhost`, `::1`) veya açıkça
/// bağlanılan yerel arayüze gelen `Host` başlıklarına izin verir.
pub fn is_trusted_host(raw_host: &str, bind_host: &str) -> bool {
    let host = extract_host_without_port(raw_host);
    if host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1" {
        return true;
    }
    let clean_bind = bind_host.trim_matches(|c| c == '[' || c == ']');
    !clean_bind.is_empty()
        && clean_bind != "0.0.0.0"
        && clean_bind != "::"
        && host.eq_ignore_ascii_case(clean_bind)
}

/// Sıkı köken (`Origin`) denetimi: yalnızca yerel loopback kökenleri ile Tauri 2 masaüstü
/// kökenlerine izin verir; tüm dış web sitelerini (`https://evil.com` vb.) reddeder.
pub fn is_allowed_origin(origin: &str, bind_host: &str) -> bool {
    let trimmed = origin.trim();
    if trimmed.eq_ignore_ascii_case("tauri://localhost")
        || trimmed.eq_ignore_ascii_case("http://tauri.localhost")
        || trimmed.eq_ignore_ascii_case("https://tauri.localhost")
    {
        return true;
    }

    let Some(rest) = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
    else {
        return false;
    };

    // Origin başlığında yol/sorgu/kimlik bilgisi bulunmamalıdır.
    if rest.contains('/') || rest.contains('?') || rest.contains('#') || rest.contains('@') {
        return false;
    }

    is_trusted_host(rest, bind_host)
}

/// Yalnızca izinli yerel loopback ve Tauri 2 kökenlerine izin veren sıkı `CorsLayer` oluşturur.
pub fn build_strict_cors(bind_host: String) -> CorsLayer {
    let allowed_headers = [
        header::AUTHORIZATION,
        header::CONTENT_TYPE,
        header::ACCEPT,
        HeaderName::from_static("x-api-key"),
        HeaderName::from_static("anthropic-version"),
        HeaderName::from_static("anthropic-beta"),
        HeaderName::from_static("x-velocers-ui"),
    ];

    CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(move |origin, _req_parts| {
            origin
                .to_str()
                .map(|o| is_allowed_origin(o, &bind_host))
                .unwrap_or(false)
        }))
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers(allowed_headers)
        .allow_credentials(true)
}

fn extract_cookie<'a>(cookie_header: &'a str, name: &str) -> Option<&'a str> {
    for part in cookie_header.split(';') {
        let trimmed = part.trim();
        if let Some((k, v)) = trimmed.split_once('=')
            && k.trim() == name
        {
            return Some(v.trim());
        }
    }
    None
}

fn is_request_authenticated(req: &Request<Body>, sec: &SecurityConfig) -> bool {
    let Some(expected_key) = sec.api_key.as_deref() else {
        return true;
    };

    // 1. OpenAI / JCode / OpenCode / Hermes: `Authorization: Bearer <key>`
    if let Some(auth) = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        && let Some(token) = auth
            .strip_prefix("Bearer ")
            .or_else(|| auth.strip_prefix("bearer "))
        && constant_time_eq(token.trim().as_bytes(), expected_key.as_bytes())
    {
        return true;
    }

    // 2. Anthropic / Claude Code: `x-api-key: <key>`
    if let Some(key_hdr) = req
        .headers()
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        && constant_time_eq(key_hdr.trim().as_bytes(), expected_key.as_bytes())
    {
        return true;
    }

    // 3. VeloceRS Control Center WebUI: `Cookie: velocers_session=<session_token>`
    if let Some(cookie_hdr) = req
        .headers()
        .get(header::COOKIE)
        .and_then(|v| v.to_str().ok())
        && let Some(session_val) = extract_cookie(cookie_hdr, SESSION_COOKIE_NAME)
        && constant_time_eq(session_val.as_bytes(), sec.session_token.as_bytes())
    {
        return true;
    }

    false
}

fn is_public_path(path: &str) -> bool {
    path == "/" || path == "/health" || path.starts_with("/assets/")
}

fn forbidden_json(reason: &str) -> Response {
    (
        StatusCode::FORBIDDEN,
        Json(json!({
            "error": {
                "type": "forbidden",
                "message": reason
            }
        })),
    )
        .into_response()
}

fn unauthorized_json() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        [(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"))],
        Json(json!({
            "error": {
                "type": "authentication_error",
                "message": "Yetkisiz yerel API isteği. Geçerli Bearer / x-api-key anahtarı veya Control Center oturumu gerekir."
            }
        })),
    )
        .into_response()
}

/// Tüm isteklere uygulanan 4 katmanlı yerel güvenlik ara katmanı (middleware):
/// 1. `Host` doğrulaması (DNS Rebinding koruması),
/// 2. `Sec-Fetch-Site: cross-site` engeli,
/// 3. Sıkı `Origin` doğrulaması (kötü niyetli web sitelerinden gelen tarayıcı isteklerini reddeder),
/// 4. `/api/*` ve `/v1/*` için API anahtarı veya WebUI `HttpOnly; SameSite=Strict` çerez kontrolü,
/// 5. Güvenlik yanıt başlıkları (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`).
pub async fn security_middleware(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let sec = &state.security;

    // 1. DNS Rebinding koruması: Host başlığını doğrula.
    if let Some(host_val) = req.headers().get(header::HOST).and_then(|v| v.to_str().ok())
        && !is_trusted_host(host_val, &sec.bind_host)
    {
        return forbidden_json(
            "Güvenilmeyen Host başlığı engellendi (DNS rebinding koruması).",
        );
    }

    // 2. Modern tarayıcı cross-site isteğini işleyiciye ulaşmadan kes.
    if let Some(fetch_site) = req
        .headers()
        .get("sec-fetch-site")
        .and_then(|v| v.to_str().ok())
        && fetch_site.eq_ignore_ascii_case("cross-site")
    {
        return forbidden_json(
            "Harici web sitesinden gelen cross-site istek engellendi.",
        );
    }

    // 3. Tarayıcı Origin başlığı varsa yalnızca loopback / Tauri kökenlerine izin ver.
    if let Some(origin_val) = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        && !is_allowed_origin(origin_val, &sec.bind_host)
    {
        return forbidden_json(
            "İzin verilmeyen Origin engellendi (yalnızca yerel loopback/WebUI erişebilir).",
        );
    }

    // 4. Preflight OPTIONS dışında korunan API yollarında kimlik doğrulama zorunlu.
    let path = req.uri().path();
    if req.method() != Method::OPTIONS
        && !is_public_path(path)
        && !is_request_authenticated(&req, sec)
    {
        return unauthorized_json();
    }

    let mut resp = next.run(req).await;
    let headers = resp.headers_mut();
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static("frame-ancestors 'none'"),
    );
    resp
}

/// `POST /api/bench` için yol güvenliği: path traversal (`..`) engeller ve hedefin yalnızca
/// çalışma dizini, kullanıcı ev dizini (`$HOME`) veya geçici dizin (`/tmp`) içinde olmasını doğrular.
pub fn validate_bench_path(raw_path: &str) -> Result<PathBuf> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Ok(PathBuf::from("."));
    }

    let p = Path::new(trimmed);
    for comp in p.components() {
        if matches!(comp, std::path::Component::ParentDir) {
            bail!("Benchmark yolunda '..' (üst dizin geçişi) kullanılamaz.");
        }
    }

    let canonical = p
        .canonicalize()
        .with_context(|| format!("Benchmark hedef yolu bulunamadı: {trimmed}"))?;

    let mut allowed_roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir().and_then(|d| d.canonicalize()) {
        allowed_roots.push(cwd);
    }
    if let Some(home) = std::env::var_os("HOME")
        && let Ok(h) = PathBuf::from(home).canonicalize()
    {
        allowed_roots.push(h);
    }
    if let Ok(tmp) = std::env::temp_dir().canonicalize() {
        allowed_roots.push(tmp);
    }

    if allowed_roots.iter().any(|root| canonical.starts_with(root)) {
        Ok(canonical)
    } else {
        bail!(
            "Güvenlik politikası: benchmark hedefi yalnızca çalışma dizini, kullanıcı ev dizini veya geçici dizin içinde olabilir."
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_and_origin_guards_block_external_sites_and_allow_local() {
        // İzinli Host değerleri
        assert!(is_trusted_host("127.0.0.1:8080", "127.0.0.1"));
        assert!(is_trusted_host("localhost:8080", "127.0.0.1"));
        assert!(is_trusted_host("[::1]:8080", "127.0.0.1"));
        assert!(is_trusted_host("localhost", "127.0.0.1"));

        // DNS Rebinding / Dış alan adları engellenmeli
        assert!(!is_trusted_host("evil.com:8080", "127.0.0.1"));
        assert!(!is_trusted_host("localhost.evil.com:8080", "127.0.0.1"));
        assert!(!is_trusted_host("127.0.0.1.nip.io:8080", "127.0.0.1"));

        // İzinli Origin kökenleri
        assert!(is_allowed_origin("http://127.0.0.1:8080", "127.0.0.1"));
        assert!(is_allowed_origin("http://localhost:5173", "127.0.0.1"));
        assert!(is_allowed_origin("http://[::1]:8080", "127.0.0.1"));
        assert!(is_allowed_origin("tauri://localhost", "127.0.0.1"));
        assert!(is_allowed_origin("http://tauri.localhost", "127.0.0.1"));

        // Harici siteler engellenmeli
        assert!(!is_allowed_origin("https://evil.example", "127.0.0.1"));
        assert!(!is_allowed_origin("http://evil.example:8080", "127.0.0.1"));
        assert!(!is_allowed_origin("null", "127.0.0.1"));
        assert!(!is_allowed_origin("http://127.0.0.1@evil.com", "127.0.0.1"));
    }

    #[test]
    fn bench_path_validator_blocks_traversal_and_system_dirs() {
        assert!(validate_bench_path(".").is_ok());
        assert!(validate_bench_path("../etc").is_err());
        assert!(validate_bench_path("/etc").is_err());
        assert!(validate_bench_path("/proc").is_err());
    }
}
