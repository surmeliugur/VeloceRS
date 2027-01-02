use std::fs::OpenOptions;
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use axum::Json;
use axum::body::Body;
use axum::extract::{ConnectInfo, State};
use axum::http::header::{self, HeaderMap, HeaderName, HeaderValue};
use axum::http::{Method, Request, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::json;
use tower_http::cors::{AllowOrigin, CorsLayer};

use super::AppState;

/// Control Center WebUI oturum çerezinin adı (`HttpOnly; SameSite=Strict`).
pub const SESSION_COOKIE_NAME: &str = "velocers_session";

/// Tauri masaüstü uygulaması için açık ve sınırlı köken listesi.
pub const TAURI_APP_ORIGINS: &[&str] = &[
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
];

/// Yalnızca `VELOCERS_DEV_ORIGINS=1` ile açıkça etkinleştirilen dar Vite WebUI geliştirme kökenleri.
pub const DEV_WEBUI_ORIGINS: &[&str] = &["http://127.0.0.1:5173", "http://localhost:5173"];

/// Yerel API sunucusunun sıkılaştırılmış güvenlik yapılandırması.
#[derive(Debug, Clone)]
pub struct SecurityConfig {
    /// Sunucunun dinlediği yerel loopback adresi (ör. `127.0.0.1`).
    pub bind_host: String,
    /// Sunucunun dinlediği kesin port; `Some(port)` olduğunda `Host` ve `Origin`
    /// kontrolleri yalnızca bu porta izin verir.
    pub bind_port: Option<u16>,
    /// Açıkça izin verilen CORS / WebUI köken listesi.
    pub allowed_origins: Vec<String>,
    /// İsteğe bağlı API anahtarı; `Some(key)` olduğunda `/api/*` ve `/v1/*` uçları
    /// geçerli `Authorization: Bearer`, `x-api-key` veya kapsamlı WebUI oturum çerezi gerektirir.
    pub api_key: Option<String>,
    /// Anahtar dosyasının yolu (yalnızca bilgilendirme için).
    pub api_key_path: Option<PathBuf>,
    /// Her sunucu başlangıcında bellekte üretilen 256-bit WebUI oturum belirteci.
    pub session_token: String,
    /// Gerçek istemci soket bilgisinin (`ConnectInfo<SocketAddr>`) zorunlu olup olmadığı.
    /// Üretim yapılandırmaları (`for_server`) her zaman `true` (fail-closed) olarak ayarlar;
    /// yalnızca `#[cfg(test)] permissive_local()` içinde `false` olabilir.
    require_connect_info: bool,
}

impl SecurityConfig {
    /// Üretim sunucusu (`velocers serve`) için tam güvenlik yapılandırması oluşturur.
    ///
    /// - Yalnızca loopback bind adreslerine (`127.0.0.1`, `::1`, `localhost`) izin verir;
    ///   `0.0.0.0`, `::` ve diğer non-loopback adresler (ve non-loopback `--no-auth`) reddedilir.
    /// - `no_auth == true`: yalnızca loopback'te API anahtarı kontrolünü kapatır;
    ///   istemci peer IP, `Host`, `Origin` ve `Sec-Fetch-Site` korumaları her zaman aktif kalır.
    /// - CORS `Origin` listesi yalnızca bağlı kesin port + Tauri uygulama kökenleriyle sınırlıdır
    ///   (geliştirme Vite kökenleri `VELOCERS_DEV_ORIGINS=1` verildiğinde eklenir).
    pub fn for_server(
        bind_host: impl Into<String>,
        bind_port: u16,
        explicit_key: Option<String>,
        no_auth: bool,
    ) -> Result<Self> {
        Self::for_server_with_rng(bind_host, bind_port, explicit_key, no_auth, fill_os_random)
    }

    fn for_server_with_rng<F>(
        bind_host: impl Into<String>,
        bind_port: u16,
        explicit_key: Option<String>,
        no_auth: bool,
        mut fill_random: F,
    ) -> Result<Self>
    where
        F: FnMut(&mut [u8]) -> Result<()>,
    {
        let bind_host = bind_host.into();
        parse_and_validate_bind_addr(&bind_host, bind_port, no_auth)?;

        let include_dev_origins = std::env::var("VELOCERS_DEV_ORIGINS")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let allowed_origins =
            build_allowed_origins(&bind_host, Some(bind_port), include_dev_origins);
        let session_token = generate_secret_hex_with(32, &mut fill_random)?;

        if no_auth {
            return Ok(Self {
                bind_host,
                bind_port: Some(bind_port),
                allowed_origins,
                api_key: None,
                api_key_path: None,
                session_token,
                require_connect_info: true,
            });
        }

        if let Some(key) = explicit_key.filter(|k| !k.trim().is_empty()) {
            return Ok(Self {
                bind_host,
                bind_port: Some(bind_port),
                allowed_origins,
                api_key: Some(key),
                api_key_path: None,
                session_token,
                require_connect_info: true,
            });
        }

        let path = default_api_key_path().context(
            "HOME veya XDG_CONFIG_HOME bulunamadığı için yerel API anahtarı kaydedilemedi",
        )?;
        let key = load_or_create_persisted_api_key_at_with_rng(&path, &mut fill_random)?;
        Ok(Self {
            bind_host,
            bind_port: Some(bind_port),
            allowed_origins,
            api_key: Some(key),
            api_key_path: Some(path),
            session_token,
            require_connect_info: true,
        })
    }

    /// Açık anahtar ve kesin dinleme portuyla tam korumalı test yapılandırması.
    #[cfg(test)]
    pub fn enforced_for_test_on_port(api_key: impl Into<String>, bind_port: u16) -> Self {
        Self {
            bind_host: "127.0.0.1".to_string(),
            bind_port: Some(bind_port),
            allowed_origins: build_allowed_origins("127.0.0.1", Some(bind_port), false),
            api_key: Some(api_key.into()),
            api_key_path: None,
            session_token: generate_secret_hex(32).expect("OS CSPRNG başarısız oldu"),
            require_connect_info: true,
        }
    }

    /// Yalnızca testlerde kullanılan Host+Origin korumalı, anahtar zorlamasız ve
    /// `ConnectInfo` opsiyonel yapılandırma. Üretim derlemelerine dahil edilmez.
    #[cfg(test)]
    pub fn permissive_local() -> Self {
        Self {
            bind_host: "127.0.0.1".to_string(),
            bind_port: None,
            allowed_origins: build_allowed_origins("127.0.0.1", None, false),
            api_key: None,
            api_key_path: None,
            session_token: generate_secret_hex(32).expect("OS CSPRNG başarısız oldu"),
            require_connect_info: false,
        }
    }

    /// Yapılandırılan bind adresinin gerçekten loopback olup olmadığını döndürür.
    pub fn is_loopback_bind(&self) -> bool {
        is_loopback_bind_host(&self.bind_host)
    }

    /// Bu yapılandırmanın gerçek istemci soket bilgisini (`ConnectInfo<SocketAddr>`)
    /// fail-closed biçimde zorunlu tutup tutmadığını döndürür.
    pub fn requires_connect_info(&self) -> bool {
        self.require_connect_info
    }

    /// İstemci peer adresinin bu yapılandırma altında kabul edilip edilmeyeceğini doğrular.
    /// Güvenli modda (`require_connect_info == true`) `None` reddedilir (fail-closed).
    /// Non-loopback peer adresleri her modda reddedilir.
    pub fn is_peer_allowed(&self, peer: Option<SocketAddr>) -> bool {
        match peer {
            Some(addr) => addr.ip().is_loopback(),
            None => !self.require_connect_info,
        }
    }

    /// `bind_host` ve `bind_port` alanlarından HTTP temel adresini üretir.
    /// IPv6 adresleri köşeli parantez içine alınır (`http://[::1]:8080`).
    pub fn base_url(&self) -> String {
        let clean_host = strip_ip_brackets(&self.bind_host);
        let formatted_host = if clean_host.parse::<std::net::Ipv6Addr>().is_ok() {
            format!("[{clean_host}]")
        } else {
            clean_host.to_string()
        };
        match self.bind_port {
            Some(port) => format!("http://{formatted_host}:{port}"),
            None => format!("http://{formatted_host}"),
        }
    }

    /// Verilen `Origin` başlığının bu sunucu yapılandırması altında izinli olup olmadığını doğrular.
    pub fn is_origin_allowed(&self, origin: &str) -> bool {
        if !self.is_loopback_bind() {
            return false;
        }
        if self.require_connect_info && self.bind_port.is_none() {
            return false;
        }
        let trimmed = origin.trim();
        if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
            return false;
        }
        if self.bind_port.is_some() {
            return is_allowed_origin(trimmed, &self.allowed_origins);
        }

        // Yalnızca `permissive_local()` test modu (`bind_port == None`):
        // Tauri sabit kökenleri veya loopback `http://` kökeni + sayısal port.
        if TAURI_APP_ORIGINS
            .iter()
            .any(|allowed| trimmed.eq_ignore_ascii_case(allowed))
        {
            return true;
        }
        let Some(rest) = trimmed.strip_prefix("http://") else {
            return false;
        };
        if rest.contains('/') || rest.contains('?') || rest.contains('#') || rest.contains('@') {
            return false;
        }
        is_trusted_host(rest, &self.bind_host, None)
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

struct TempFileCleanupGuard {
    path: Option<PathBuf>,
}

impl TempFileCleanupGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileCleanupGuard {
    fn drop(&mut self) {
        if let Some(ref p) = self.path {
            let _ = std::fs::remove_file(p);
        }
    }
}

#[cfg(unix)]
fn verify_or_fix_key_file_permissions(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let meta = std::fs::symlink_metadata(path).with_context(|| {
        format!(
            "API anahtarı dosya üst verisi okunamadı: {}",
            path.display()
        )
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        bail!(
            "Güvenlik politikası: API anahtarı yolu normal bir dosya olmalıdır (sembolik bağ/dizin reddedildi): {}",
            path.display()
        );
    }

    let mode = meta.permissions().mode() & 0o777;
    if mode != 0o600 {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).with_context(
            || {
                format!(
                    "API anahtarı dosyasının izinleri 0600 olarak düzeltilemedi ({}: mevcut {:04o})",
                    path.display(),
                    mode
                )
            },
        )?;
        let verified_mode = std::fs::symlink_metadata(path)
            .with_context(|| {
                format!(
                    "API anahtarı dosya izinleri yeniden doğrulanamadı: {}",
                    path.display()
                )
            })?
            .permissions()
            .mode()
            & 0o777;
        if verified_mode != 0o600 {
            bail!(
                "API anahtarı dosyasının izinleri 0600 olarak doğrulanamadı ({}: mevcut {:04o}). Dosya izinlerini elle `chmod 600` ile düzeltin.",
                path.display(),
                verified_mode
            );
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn verify_or_fix_key_file_permissions(path: &Path) -> Result<()> {
    let meta = std::fs::symlink_metadata(path).with_context(|| {
        format!(
            "API anahtarı dosya üst verisi okunamadı: {}",
            path.display()
        )
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        bail!(
            "Güvenlik politikası: API anahtarı yolu normal bir dosya olmalıdır: {}",
            path.display()
        );
    }
    Ok(())
}

fn read_existing_verified_key(path: &Path) -> Result<Option<String>> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "API anahtarı dosya üst verisi okunamadı: {}",
                    path.display()
                )
            });
        }
    }
    verify_or_fix_key_file_permissions(path)?;
    let existing = std::fs::read_to_string(path)
        .with_context(|| format!("API anahtarı okunamadı: {}", path.display()))?;
    let trimmed = existing.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_string()))
    }
}

pub(crate) fn load_or_create_persisted_api_key_at(path: &Path) -> Result<String> {
    load_or_create_persisted_api_key_at_with_rng(path, fill_os_random)
}

fn load_or_create_persisted_api_key_at_with_rng<F>(
    path: &Path,
    mut fill_random: F,
) -> Result<String>
where
    F: FnMut(&mut [u8]) -> Result<()>,
{
    if let Some(existing) = read_existing_verified_key(path)? {
        return Ok(existing);
    }

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent_existed = parent.exists();
    std::fs::create_dir_all(parent)
        .with_context(|| format!("Yapılandırma dizini oluşturulamadı: {}", parent.display()))?;
    #[cfg(unix)]
    if !parent_existed {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
    }

    let key = format!("vrs_{}", generate_secret_hex_with(24, &mut fill_random)?);
    let tmp_suffix = generate_secret_hex_with(8, &mut fill_random)?;
    let tmp_path = parent.join(format!(".api_key.tmp.{}.{tmp_suffix}", std::process::id()));

    let mut open_opts = OpenOptions::new();
    open_opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open_opts.mode(0o600);
    }
    let mut file = open_opts.open(&tmp_path).with_context(|| {
        format!(
            "Geçici API anahtarı dosyası oluşturulamadı: {}",
            tmp_path.display()
        )
    })?;
    let mut guard = TempFileCleanupGuard::new(tmp_path.clone());

    file.write_all(format!("{key}\n").as_bytes())
        .with_context(|| format!("Geçici API anahtarı yazılamadı: {}", tmp_path.display()))?;
    file.sync_all().with_context(|| {
        format!(
            "Geçici API anahtarı diske senkronize edilemedi: {}",
            tmp_path.display()
        )
    })?;
    drop(file);

    verify_or_fix_key_file_permissions(&tmp_path)?;

    match std::fs::hard_link(&tmp_path, path) {
        Ok(()) => {
            // `guard` drop sırasında geçici bağlantıyı temizler; hedef `path` atomik olarak yayınlanmıştır.
            verify_or_fix_key_file_permissions(path)?;
            Ok(key)
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            if let Some(winner_key) = read_existing_verified_key(path)? {
                return Ok(winner_key);
            }
            std::fs::rename(&tmp_path, path).with_context(|| {
                format!(
                    "Boş API anahtarı dosyası atomik olarak değiştirilemedi: {}",
                    path.display()
                )
            })?;
            guard.disarm();
            verify_or_fix_key_file_permissions(path)?;
            Ok(key)
        }
        Err(_) => {
            std::fs::rename(&tmp_path, path).with_context(|| {
                format!(
                    "Yerel API anahtarı atomik olarak taşınamadı: {}",
                    path.display()
                )
            })?;
            guard.disarm();
            verify_or_fix_key_file_permissions(path)?;
            Ok(key)
        }
    }
}

pub fn load_or_create_persisted_api_key() -> Result<(String, PathBuf)> {
    let path = default_api_key_path()
        .context("HOME veya XDG_CONFIG_HOME bulunamadığı için yerel API anahtarı kaydedilemedi")?;
    let key = load_or_create_persisted_api_key_at(&path)?;
    Ok((key, path))
}

fn fill_os_random(buf: &mut [u8]) -> Result<()> {
    getrandom::fill(buf).map_err(|err| {
        anyhow::anyhow!(
            "İşletim sistemi kriptografik rastgelelik kaynağı (CSPRNG) başarısız oldu: {err}"
        )
    })
}

fn generate_secret_hex_with<F>(byte_len: usize, fill_random: F) -> Result<String>
where
    F: FnOnce(&mut [u8]) -> Result<()>,
{
    if byte_len == 0 {
        bail!("Gizli belirteç uzunluğu en az 1 bayt olmalıdır.");
    }
    let mut buf = vec![0u8; byte_len];
    fill_random(&mut buf)
        .context("İşletim sistemi kriptografik rastgelelik kaynağı (CSPRNG) başarısız oldu")?;

    let mut hex = String::with_capacity(byte_len * 2);
    for b in buf {
        hex.push_str(&format!("{b:02x}"));
    }
    Ok(hex)
}

/// İşletim sistemi kriptografik rastgelelik kaynağından (`getrandom`) `byte_len` baytlık
/// güvenli hex belirteç üretir. CSPRNG başarısız olursa güvensiz fallback kullanmaz, hata döner.
pub fn generate_secret_hex(byte_len: usize) -> Result<String> {
    generate_secret_hex_with(byte_len, fill_os_random)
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

fn strip_ip_brackets(host: &str) -> &str {
    let trimmed = host.trim();
    if let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        inner
    } else {
        trimmed
    }
}

/// Verilen bind host dizesinin loopback (`127.0.0.1`, `127.x.x.x`, `::1`, `localhost`)
/// olup olmadığını doğrular.
pub fn is_loopback_bind_host(host: &str) -> bool {
    let clean = strip_ip_brackets(host);
    if clean.eq_ignore_ascii_case("localhost") {
        return true;
    }
    clean.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Sunucu dinleme adresini ayrıştırır ve güvenlik politikasına göre doğrular.
///
/// İlk sürümde non-loopback bind adresleri (`0.0.0.0`, `::`, LAN IP'leri vb.) ve
/// non-loopback `--no-auth` kullanımı kesin olarak reddedilir.
pub fn parse_and_validate_bind_addr(host: &str, port: u16, no_auth: bool) -> Result<SocketAddr> {
    let clean = strip_ip_brackets(host);
    let ip = if clean.eq_ignore_ascii_case("localhost") {
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    } else {
        match clean.parse::<IpAddr>() {
            Ok(parsed) => parsed,
            Err(_) => {
                if no_auth {
                    bail!(
                        "Güvenlik politikası: --no-auth yalnızca loopback adreslerinde (127.0.0.1, ::1, localhost) kullanılabilir; geçersiz veya non-loopback bind adresi reddedildi: {host}"
                    );
                }
                bail!(
                    "Güvenlik politikası: ilk sürümde yalnızca loopback bind adreslerine (127.0.0.1, ::1, localhost) izin verilir; geçersiz adres: {host}"
                );
            }
        }
    };

    if !ip.is_loopback() {
        if no_auth {
            bail!(
                "Güvenlik politikası: --no-auth yalnızca loopback adreslerinde (127.0.0.1, ::1, localhost) kullanılabilir; non-loopback bind adresi reddedildi: {host}"
            );
        }
        bail!(
            "Güvenlik politikası: ilk sürümde non-loopback bind adresleri ({host}) desteklenmez; yalnızca loopback (127.0.0.1, ::1, localhost) kullanın."
        );
    }

    Ok(SocketAddr::new(ip, port))
}

/// Açık ve sınırlı CORS / WebUI `Origin` izin listesini oluşturur.
///
/// Üretimde tüm `localhost:*` portları varsayılan olarak güvenilir kabul EDİLMEZ;
/// yalnızca kesin bağlı port, sabit Tauri uygulama kökenleri ve (`include_dev_origins == true`
/// ise) Vite geliştirme port kökenleri eklenir.
pub fn build_allowed_origins(
    bind_host: &str,
    bind_port: Option<u16>,
    include_dev_origins: bool,
) -> Vec<String> {
    if !is_loopback_bind_host(bind_host) {
        return Vec::new();
    }

    let mut origins: Vec<String> = Vec::new();
    let mut push_unique = |origin: String| {
        if !origins
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(&origin))
        {
            origins.push(origin);
        }
    };

    if let Some(port) = bind_port {
        let clean = strip_ip_brackets(bind_host);
        if clean.eq_ignore_ascii_case("localhost") {
            push_unique(format!("http://127.0.0.1:{port}"));
            push_unique(format!("http://localhost:{port}"));
            push_unique(format!("http://[::1]:{port}"));
            if port == 80 {
                push_unique("http://127.0.0.1".to_string());
                push_unique("http://localhost".to_string());
                push_unique("http://[::1]".to_string());
            }
        } else if let Ok(ip) = clean.parse::<IpAddr>() {
            match ip {
                IpAddr::V6(v6) => {
                    push_unique(format!("http://[{v6}]:{port}"));
                    push_unique(format!("http://localhost:{port}"));
                    if port == 80 {
                        push_unique(format!("http://[{v6}]"));
                        push_unique("http://localhost".to_string());
                    }
                }
                IpAddr::V4(v4) => {
                    push_unique(format!("http://{v4}:{port}"));
                    push_unique(format!("http://localhost:{port}"));
                    if port == 80 {
                        push_unique(format!("http://{v4}"));
                        push_unique("http://localhost".to_string());
                    }
                }
            }
        }
    }

    for &origin in TAURI_APP_ORIGINS {
        push_unique(origin.to_string());
    }

    if include_dev_origins {
        for &origin in DEV_WEBUI_ORIGINS {
            push_unique(origin.to_string());
        }
    }

    origins
}

/// `Host` başlığını katı biçimde `(host, Option<port>)` olarak ayrıştırır.
fn parse_host_and_port(raw_host: &str) -> Option<(&str, Option<u16>)> {
    let trimmed = raw_host.trim();
    if trimmed.is_empty()
        || trimmed.chars().any(char::is_whitespace)
        || trimmed.contains('/')
        || trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.contains('@')
    {
        return None;
    }

    if let Some(rest) = trimmed.strip_prefix('[') {
        let end = rest.find(']')?;
        let ipv6 = &rest[..end];
        let after = &rest[end + 1..];
        if ipv6.is_empty() {
            return None;
        }
        if after.is_empty() {
            return Some((ipv6, None));
        }
        let port_str = after.strip_prefix(':')?;
        if port_str.is_empty() || !port_str.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        let port = port_str.parse::<u16>().ok()?;
        return Some((ipv6, Some(port)));
    }

    if let Some((host, port_str)) = trimmed.rsplit_once(':') {
        if host.is_empty()
            || host.contains(':')
            || port_str.is_empty()
            || !port_str.chars().all(|c| c.is_ascii_digit())
        {
            return None;
        }
        let port = port_str.parse::<u16>().ok()?;
        return Some((host, Some(port)));
    }

    Some((trimmed, None))
}

/// DNS Rebinding koruması: yalnızca loopback bind üzerinde, bağlı loopback arayüzüne
/// ve (`bind_port` belirtilmişse) kesin porta ait `Host` başlıklarına izin verir.
/// Non-loopback bind adreslerinde loopback `Host` değerleri hiçbir zaman güvenilir sayılmaz.
pub fn is_trusted_host(raw_host: &str, bind_host: &str, bind_port: Option<u16>) -> bool {
    if !is_loopback_bind_host(bind_host) {
        return false;
    }
    let Some((host, port)) = parse_host_and_port(raw_host) else {
        return false;
    };

    let clean_bind = strip_ip_brackets(bind_host);
    let host_ok = if clean_bind.eq_ignore_ascii_case("localhost") {
        host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
    } else if let Ok(bind_ip) = clean_bind.parse::<IpAddr>() {
        host.eq_ignore_ascii_case("localhost")
            || host.parse::<IpAddr>().is_ok_and(|h_ip| h_ip == bind_ip)
    } else {
        false
    };
    if !host_ok {
        return false;
    }

    match bind_port {
        Some(expected_port) => {
            port == Some(expected_port) || (port.is_none() && expected_port == 80)
        }
        None => true,
    }
}

/// Açık `Origin` izin listesiyle kesin eşleşme kontrolü.
pub fn is_allowed_origin(origin: &str, allowed_origins: &[String]) -> bool {
    let trimmed = origin.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return false;
    }
    allowed_origins
        .iter()
        .any(|allowed| trimmed.eq_ignore_ascii_case(allowed))
}

/// Yalnızca açıkça tanımlanan yerel loopback/Tauri kökenlerine izin veren sıkı `CorsLayer` oluşturur.
pub fn build_strict_cors(security: SecurityConfig) -> CorsLayer {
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
                .map(|o| security.is_origin_allowed(o))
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

/// `GET /` WebUI oturum çerezinin yalnızca gerçek loopback istemciye, güvenilir `Host` ve
/// izinli `Sec-Fetch-Site` / `Origin` bağlamında verilmesini doğrular.
pub fn can_issue_webui_session_cookie(
    headers: &HeaderMap,
    peer: Option<SocketAddr>,
    sec: &SecurityConfig,
) -> bool {
    if !sec.is_loopback_bind() {
        return false;
    }
    if sec.require_connect_info && sec.bind_port.is_none() {
        return false;
    }
    if !sec.is_peer_allowed(peer) {
        return false;
    }
    let Some(host_val) = headers.get(header::HOST).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    if !is_trusted_host(host_val, &sec.bind_host, sec.bind_port) {
        return false;
    }
    if let Some(fetch_site) = headers.get("sec-fetch-site").and_then(|v| v.to_str().ok())
        && !fetch_site.eq_ignore_ascii_case("none")
        && !fetch_site.eq_ignore_ascii_case("same-origin")
    {
        return false;
    }
    if let Some(origin_val) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok())
        && !sec.is_origin_allowed(origin_val)
    {
        return false;
    }
    true
}

/// WebUI oturum çerezinin kullanılabileceği sınırlı yol kümesi.
/// Ajan-özel uç noktalar (`/v1/messages`, `/v1/models` vb.) yalnızca API anahtarı kabul eder.
fn is_webui_cookie_allowed_path(path: &str) -> bool {
    path.starts_with("/api/") || path == "/v1/chat/completions"
}

fn is_request_authenticated(req: &Request<Body>, sec: &SecurityConfig) -> bool {
    let peer = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0);
    if !sec.is_loopback_bind()
        || (sec.require_connect_info && sec.bind_port.is_none())
        || !sec.is_peer_allowed(peer)
    {
        return false;
    }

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
    if let Some(key_hdr) = req.headers().get("x-api-key").and_then(|v| v.to_str().ok())
        && constant_time_eq(key_hdr.trim().as_bytes(), expected_key.as_bytes())
    {
        return true;
    }

    // 3. VeloceRS Control Center WebUI: sıkı kapsamlı `velocers_session` çerezi.
    //    Yalnızca loopback istemci, izinli WebUI yolu, `X-VeloceRS-UI: 1` özel başlığı
    //    ve uyumlu `Sec-Fetch-Site` / `Origin` bağlamında kabul edilir.
    if !is_webui_cookie_allowed_path(req.uri().path()) {
        return false;
    }
    let has_ui_header = req
        .headers()
        .get("x-velocers-ui")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim() == "1");
    if !has_ui_header {
        return false;
    }
    if let Some(fetch_site) = req
        .headers()
        .get("sec-fetch-site")
        .and_then(|v| v.to_str().ok())
    {
        if fetch_site.eq_ignore_ascii_case("same-origin") {
            // izinli
        } else if fetch_site.eq_ignore_ascii_case("same-site") {
            let origin_ok = req
                .headers()
                .get(header::ORIGIN)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|o| sec.is_origin_allowed(o));
            if !origin_ok {
                return false;
            }
        } else {
            return false;
        }
    }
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

/// Tüm isteklere uygulanan sıkı yerel güvenlik ara katmanı (middleware):
/// 1. Loopback-only bind ve gerçek istemci IP (`ConnectInfo<SocketAddr>`) doğrulaması,
/// 2. Zorunlu ve kesin portlu `Host` doğrulaması (DNS Rebinding koruması),
/// 3. `Sec-Fetch-Site` engeli (`cross-site` her zaman, `same-site` izinli `Origin` yoksa ret),
/// 4. Açık `Origin` izin listesi doğrulaması,
/// 5. `/api/*` ve `/v1/*` için API anahtarı veya kapsamlı WebUI `HttpOnly; SameSite=Strict` çerez kontrolü,
/// 6. Güvenlik yanıt başlıkları (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`).
pub async fn security_middleware(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let sec = &state.security;

    // 1. Bind adresi, bound port ve gerçek istemci peer IP doğrulaması (fail-closed).
    if !sec.is_loopback_bind() {
        return forbidden_json(
            "Güvenlik politikası: non-loopback bind adreslerinde istek işlenmez.",
        );
    }
    if sec.require_connect_info && sec.bind_port.is_none() {
        return forbidden_json(
            "Güvenlik politikası: güvenli modda açık dinleme portu (bind_port) zorunludur.",
        );
    }
    let peer = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0);
    if !sec.is_peer_allowed(peer) {
        return match peer {
            None => forbidden_json(
                "Güvenlik politikası: gerçek istemci adresi (ConnectInfo<SocketAddr>) olmadan istek işlenmez. Router'ı into_make_service_with_connect_info::<SocketAddr>() ile sunun.",
            ),
            Some(_) => forbidden_json("Yalnızca loopback istemci bağlantıları kabul edilir."),
        };
    }

    // 2. DNS Rebinding koruması: Host başlığı zorunlu ve kesin port/arayüz eşleşmeli.
    let Some(host_val) = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
    else {
        return forbidden_json(
            "Eksik veya geçersiz Host başlığı engellendi (DNS rebinding koruması).",
        );
    };
    if !is_trusted_host(host_val, &sec.bind_host, sec.bind_port) {
        return forbidden_json("Güvenilmeyen Host başlığı engellendi (DNS rebinding koruması).");
    }

    // 3. Modern tarayıcı Sec-Fetch-Site kontrolü: cross-site her zaman ret,
    //    same-site (ör. başka bir localhost portu) yalnızca açıkça izinli Origin varsa kabul.
    if let Some(fetch_site) = req
        .headers()
        .get("sec-fetch-site")
        .and_then(|v| v.to_str().ok())
    {
        if fetch_site.eq_ignore_ascii_case("cross-site") {
            return forbidden_json("Harici web sitesinden gelen cross-site istek engellendi.");
        }
        if fetch_site.eq_ignore_ascii_case("same-site") {
            let origin_allowed = req
                .headers()
                .get(header::ORIGIN)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|o| sec.is_origin_allowed(o));
            if !origin_allowed {
                return forbidden_json(
                    "İzin verilmeyen same-site istek engellendi (başka localhost portu güvenilir değildir).",
                );
            }
        }
    }

    // 4. Tarayıcı Origin başlığı varsa yalnızca açık izin listesindeki kökenlere izin ver.
    if let Some(origin_val) = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        && !sec.is_origin_allowed(origin_val)
    {
        return forbidden_json(
            "İzin verilmeyen Origin engellendi (yalnızca yerel loopback/WebUI erişebilir).",
        );
    }

    // 5. Preflight OPTIONS dışında korunan API yollarında kimlik doğrulama zorunlu.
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

const FORBIDDEN_SYSTEM_ROOTS: &[&str] = &[
    "/etc", "/proc", "/sys", "/dev", "/boot", "/usr", "/var", "/bin", "/sbin", "/lib", "/lib64",
    "/root",
];

fn canonicalize_existing_or_ancestor(path: &Path) -> Result<PathBuf> {
    if path.exists() {
        return path
            .canonicalize()
            .with_context(|| format!("Hedef yol çözümlenemedi: {}", path.display()));
    }

    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .context("Çalışma dizini okunamadı")?
            .join(path)
    };

    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = abs.as_path();
    while !cur.exists() {
        let Some(name) = cur.file_name() else {
            bail!(
                "Hedef yolun geçerli bir üst dizini bulunamadı: {}",
                path.display()
            );
        };
        tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            bail!(
                "Hedef yolun geçerli bir üst dizini bulunamadı: {}",
                path.display()
            );
        };
        cur = parent;
    }

    let mut resolved = cur
        .canonicalize()
        .with_context(|| format!("Üst dizin çözümlenemedi: {}", cur.display()))?;
    for seg in tail.into_iter().rev() {
        resolved.push(seg);
    }
    Ok(resolved)
}

/// Model ağırlık dosyaları ve indirme hedef dizinleri için yol güvenliği doğrulaması:
/// - Boş yol, NUL bayt ve `..` (üst dizin geçişi) reddedilir.
/// - Sistem dizinleri (`/etc`, `/proc`, `/sys`, `/dev`, `/boot`, `/usr`, `/var`, `/bin`, `/sbin`, `/lib`, `/lib64`, `/root`) reddedilir.
/// - Yolun `cwd`, `$HOME`, `/tmp` veya `extra_allowed_roots` içinden birinin altında olması zorunludur.
/// - Henüz oluşturulmamış indirme dizinleri için en yakın mevcut üst dizin `canonicalize` edilerek kontrol edilir.
pub fn validate_model_path(raw_path: &str, extra_allowed_roots: &[PathBuf]) -> Result<PathBuf> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        bail!("Model yolu boş veya geçersiz karakter içeremez.");
    }

    let p = Path::new(trimmed);
    for comp in p.components() {
        if matches!(comp, std::path::Component::ParentDir) {
            bail!("Model yolunda '..' (üst dizin geçişi) kullanılamaz.");
        }
    }

    let canonical = canonicalize_existing_or_ancestor(p)?;

    if FORBIDDEN_SYSTEM_ROOTS
        .iter()
        .any(|sys_root| canonical.starts_with(Path::new(sys_root)))
    {
        bail!(
            "Güvenlik politikası: sistem dizini ({}) model yolu veya indirme hedefi olarak kullanılamaz.",
            canonical.display()
        );
    }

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
    for extra in extra_allowed_roots {
        if let Ok(canon) = canonicalize_existing_or_ancestor(extra) {
            allowed_roots.push(canon);
        }
    }

    if allowed_roots.iter().any(|root| canonical.starts_with(root)) {
        Ok(canonical)
    } else {
        bail!(
            "Güvenlik politikası: model yolu yalnızca çalışma dizini, kullanıcı ev dizini, geçici dizin veya yapılandırılmış model dizinleri içinde olabilir ({}).",
            canonical.display()
        )
    }
}

fn normalize_absolute_no_parent(path: &Path) -> Result<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .context("Çalışma dizini okunamadı")?
            .join(path)
    };
    let mut normalized = PathBuf::new();
    for comp in abs.components() {
        match comp {
            std::path::Component::ParentDir => {
                bail!("İndirme dizini yolunda '..' (üst dizin geçişi) kullanılamaz.");
            }
            std::path::Component::CurDir => {}
            other => normalized.push(other.as_os_str()),
        }
    }
    Ok(normalized)
}

fn reject_symlinks_under_root(root: &Path, target: &Path) -> Result<()> {
    let rel = target.strip_prefix(root).with_context(|| {
        format!(
            "Güvenlik politikası: indirme dizini yapılandırılmış kökün dışında ({}).",
            target.display()
        )
    })?;
    let mut cur = root.to_path_buf();
    if let Ok(meta) = std::fs::symlink_metadata(&cur)
        && meta.file_type().is_symlink()
    {
        bail!(
            "Güvenlik politikası: model dizini sembolik bağlantı (symlink) olamaz ({}).",
            cur.display()
        );
    }
    for comp in rel.components() {
        if let std::path::Component::Normal(seg) = comp {
            cur.push(seg);
            match std::fs::symlink_metadata(&cur) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        bail!(
                            "Güvenlik politikası: indirme dizini yolu sembolik bağlantı (symlink) içeremez ({}).",
                            cur.display()
                        );
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("İndirme dizini denetlenemedi: {}", cur.display())
                    });
                }
            }
        }
    }
    Ok(())
}

/// Hub indirme hedefleri için katı dizin doğrulaması:
/// - Boş yol, NUL bayt ve `..` reddedilir.
/// - `allowed_roots` boşsa reddedilir; `$HOME`, `cwd` veya `/tmp` örtük olarak eklenmez.
/// - Sistem dizinleri reddedilir.
/// - Yol yalnızca yapılandırılmış model dizinlerinden (`allowed_roots`) birinin içinde olabilir.
/// - Yol veya ara bileşenler sembolik bağlantı (symlink) olamaz; mevcut hedef dizin olmalıdır.
pub fn validate_download_dir(raw_path: &str, allowed_roots: &[PathBuf]) -> Result<PathBuf> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        bail!("İndirme dizini boş veya geçersiz karakter içeremez.");
    }
    if allowed_roots.is_empty() {
        bail!("Güvenlik politikası: yapılandırılmış model indirme dizini tanımlı değil.");
    }

    let p = Path::new(trimmed);
    for comp in p.components() {
        if matches!(comp, std::path::Component::ParentDir) {
            bail!("İndirme dizini yolunda '..' (üst dizin geçişi) kullanılamaz.");
        }
    }

    let abs = normalize_absolute_no_parent(p)?;
    let mut root_pairs = Vec::with_capacity(allowed_roots.len());
    for root in allowed_roots {
        if root.as_os_str().is_empty() {
            continue;
        }
        if let Ok(norm_root) = normalize_absolute_no_parent(root)
            && let Ok(canon_root) = canonicalize_existing_or_ancestor(&norm_root)
        {
            root_pairs.push((norm_root, canon_root));
        }
    }
    if root_pairs.is_empty() {
        bail!("Güvenlik politikası: geçerli bir yapılandırılmış model indirme dizini bulunamadı.");
    }

    let canonical = canonicalize_existing_or_ancestor(&abs)?;

    if FORBIDDEN_SYSTEM_ROOTS
        .iter()
        .any(|sys_root| canonical.starts_with(Path::new(sys_root)))
    {
        bail!(
            "Güvenlik politikası: sistem dizini ({}) indirme hedefi olarak kullanılamaz.",
            canonical.display()
        );
    }

    let matched = root_pairs
        .iter()
        .find(|(_, canon_root)| canonical.starts_with(canon_root));
    let Some((norm_root, canon_root)) = matched else {
        bail!(
            "Güvenlik politikası: Hub indirme hedefi yalnızca yapılandırılmış model dizinleri içinde olabilir ({}).",
            canonical.display()
        );
    };

    if abs.starts_with(norm_root) {
        reject_symlinks_under_root(norm_root, &abs)?;
    } else if abs.starts_with(canon_root) {
        reject_symlinks_under_root(canon_root, &abs)?;
    } else {
        bail!(
            "Güvenlik politikası: indirme dizini sembolik bağlantı üzerinden çözümlenemez ({}).",
            abs.display()
        );
    }

    match std::fs::symlink_metadata(&abs) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "Güvenlik politikası: indirme dizini sembolik bağlantı (symlink) olamaz ({}).",
                    abs.display()
                );
            }
            if !meta.is_dir() {
                bail!(
                    "Güvenlik politikası: indirme hedefi bir dizin olmalıdır ({}).",
                    abs.display()
                );
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(e).with_context(|| {
                format!(
                    "İndirme dizini metadata bilgisi okunamadı: {}",
                    abs.display()
                )
            });
        }
    }

    Ok(canonical)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_validate_bind_addr_allows_loopback_and_rejects_non_loopback_and_no_auth() {
        // İzinli loopback adresleri (no_auth=false ve true)
        for host in ["127.0.0.1", "127.0.0.2", "::1", "[::1]", "localhost"] {
            assert!(
                parse_and_validate_bind_addr(host, 8080, false).is_ok(),
                "loopback host kabul edilmeli: {host}"
            );
            assert!(
                parse_and_validate_bind_addr(host, 8080, true).is_ok(),
                "loopback --no-auth kabul edilmeli: {host}"
            );
        }

        // Reddedilen non-loopback / geçersiz adresler
        for host in [
            "0.0.0.0",
            "::",
            "[::]",
            "192.168.1.10",
            "10.0.0.5",
            "example.com",
        ] {
            assert!(
                parse_and_validate_bind_addr(host, 8080, false).is_err(),
                "non-loopback bind reddedilmeli: {host}"
            );
            let err = parse_and_validate_bind_addr(host, 8080, true)
                .expect_err("non-loopback --no-auth reddedilmeli");
            assert!(
                err.to_string().contains("--no-auth"),
                "hata mesajı --no-auth kısıtını açıklamalı: {err}"
            );
        }
    }

    #[test]
    fn security_config_for_server_rejects_non_loopback_and_non_loopback_no_auth() {
        assert!(SecurityConfig::for_server("0.0.0.0", 8080, Some("k".into()), false).is_err());
        assert!(SecurityConfig::for_server("0.0.0.0", 8080, None, true).is_err());
        assert!(SecurityConfig::for_server("::", 8080, None, true).is_err());

        let local_no_auth = SecurityConfig::for_server("127.0.0.1", 8080, None, true).unwrap();
        assert!(local_no_auth.api_key.is_none());
        assert_eq!(local_no_auth.bind_port, Some(8080));

        let v6_no_auth = SecurityConfig::for_server("::1", 8080, None, true).unwrap();
        assert!(v6_no_auth.api_key.is_none());
    }

    #[test]
    fn host_and_origin_guards_enforce_exact_port_and_explicit_allowlist() {
        // Kesin portlu izinli Host değerleri
        assert!(is_trusted_host("127.0.0.1:8080", "127.0.0.1", Some(8080)));
        assert!(is_trusted_host("localhost:8080", "127.0.0.1", Some(8080)));
        assert!(is_trusted_host("[::1]:8080", "::1", Some(8080)));
        assert!(is_trusted_host("localhost:8080", "::1", Some(8080)));
        assert!(is_trusted_host("localhost", "127.0.0.1", Some(80)));

        // Yanlış port, portsuz (80 dışı), yanlış aile veya non-loopback bind engellenmeli
        assert!(!is_trusted_host("127.0.0.1:9999", "127.0.0.1", Some(8080)));
        assert!(!is_trusted_host("localhost", "127.0.0.1", Some(8080)));
        assert!(!is_trusted_host("127.0.0.1:8080", "::1", Some(8080)));
        assert!(!is_trusted_host("127.0.0.1:8080", "0.0.0.0", Some(8080)));
        assert!(!is_trusted_host("localhost:8080", "::", Some(8080)));

        // DNS Rebinding / Dış alan adları engellenmeli
        assert!(!is_trusted_host("evil.com:8080", "127.0.0.1", Some(8080)));
        assert!(!is_trusted_host(
            "localhost.evil.com:8080",
            "127.0.0.1",
            Some(8080)
        ));
        assert!(!is_trusted_host(
            "127.0.0.1.nip.io:8080",
            "127.0.0.1",
            Some(8080)
        ));

        // Üretim CORS izin listesi: yalnızca bağlı port + sabit Tauri kökenleri
        let prod_origins = build_allowed_origins("127.0.0.1", Some(8080), false);
        assert!(is_allowed_origin("http://127.0.0.1:8080", &prod_origins));
        assert!(is_allowed_origin("http://localhost:8080", &prod_origins));
        assert!(is_allowed_origin("tauri://localhost", &prod_origins));
        assert!(is_allowed_origin("http://tauri.localhost", &prod_origins));
        assert!(is_allowed_origin("https://tauri.localhost", &prod_origins));

        // Rastgele localhost portları ve Vite dev portu üretimde reddedilmeli
        assert!(!is_allowed_origin("http://localhost:3000", &prod_origins));
        assert!(!is_allowed_origin("http://localhost:5173", &prod_origins));
        assert!(!is_allowed_origin("http://127.0.0.1:9999", &prod_origins));
        assert!(!is_allowed_origin("http://[::1]:8080", &prod_origins));
        assert!(!is_allowed_origin("https://evil.example", &prod_origins));
        assert!(!is_allowed_origin(
            "http://evil.example:8080",
            &prod_origins
        ));
        assert!(!is_allowed_origin("null", &prod_origins));
        assert!(!is_allowed_origin(
            "http://127.0.0.1@evil.com",
            &prod_origins
        ));

        // Geliştirme modu açıkça etkinleştirildiğinde yalnızca 5173 eklenir
        let dev_origins = build_allowed_origins("127.0.0.1", Some(8080), true);
        assert!(is_allowed_origin("http://127.0.0.1:5173", &dev_origins));
        assert!(is_allowed_origin("http://localhost:5173", &dev_origins));
        assert!(!is_allowed_origin("http://localhost:3000", &dev_origins));

        // Non-loopback bind için izinli origin listesi tamamen boş
        assert!(build_allowed_origins("0.0.0.0", Some(8080), true).is_empty());
    }

    #[test]
    fn bench_path_validator_blocks_traversal_and_system_dirs() {
        assert!(validate_bench_path(".").is_ok());
        assert!(validate_bench_path("../etc").is_err());
        assert!(validate_bench_path("/etc").is_err());
        assert!(validate_bench_path("/proc").is_err());
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        let rand = generate_secret_hex(8).expect("test dizini için OS CSPRNG çalışmalı");
        let dir = std::env::temp_dir().join(format!(
            "velocers_sec_{label}_{}_{rand}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn csprng_failure_stops_secret_generation_and_server_startup() {
        assert!(generate_secret_hex_with(32, |_| bail!("csprng down")).is_err());
        assert!(generate_secret_hex(0).is_err());

        let h1 = generate_secret_hex(32).expect("OS CSPRNG çalışmalı");
        let h2 = generate_secret_hex(32).expect("OS CSPRNG çalışmalı");
        assert_eq!(h1.len(), 64);
        assert!(h1.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(h1, h2);

        assert!(
            SecurityConfig::for_server_with_rng(
                "127.0.0.1",
                8080,
                Some("k".into()),
                false,
                |_| bail!("csprng down")
            )
            .is_err()
        );
        assert!(
            SecurityConfig::for_server_with_rng("127.0.0.1", 8080, None, true, |_| {
                bail!("csprng down")
            })
            .is_err()
        );

        let dir = unique_temp_dir("csprng_fail");
        let key_path = dir.join("api_key");
        assert!(
            load_or_create_persisted_api_key_at_with_rng(&key_path, |_| bail!("csprng down"))
                .is_err()
        );
        assert!(!key_path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn persisted_api_key_enforces_0600_repairs_loose_perms_and_rejects_symlink() {
        use std::os::unix::fs::PermissionsExt;

        let dir = unique_temp_dir("unix_perms");
        let key_path = dir.join("api_key");

        // 1. Yeni anahtar 0600 izinle atomik oluşturulmalı ve artık geçici dosya kalmamalı.
        let key1 = load_or_create_persisted_api_key_at(&key_path).expect("Anahtar oluşturulmalı");
        assert!(key1.starts_with("vrs_"));
        let mode1 = std::fs::symlink_metadata(&key_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode1, 0o600);
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty());

        // 2. Gevşetilmiş 0644 izinler okuma sırasında 0600 olarak onarılmalı ve anahtar korunmalı.
        std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let key2 = load_or_create_persisted_api_key_at(&key_path).expect("Mevcut anahtar okunmalı");
        assert_eq!(key2, key1);
        let mode2 = std::fs::symlink_metadata(&key_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode2, 0o600);

        // 3. Boş 0644 dosya atomik olarak yeni 0600 anahtarla değiştirilmeli.
        let empty_path = dir.join("empty_api_key");
        std::fs::write(&empty_path, "   \n").unwrap();
        std::fs::set_permissions(&empty_path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let replaced =
            load_or_create_persisted_api_key_at(&empty_path).expect("Boş anahtar değiştirilmeli");
        assert!(replaced.starts_with("vrs_"));
        let mode3 = std::fs::symlink_metadata(&empty_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode3, 0o600);

        // 4. Sembolik bağ kesin olarak reddedilmeli.
        let symlink_path = dir.join("api_key_symlink");
        std::os::unix::fs::symlink(&key_path, &symlink_path).unwrap();
        assert!(load_or_create_persisted_api_key_at(&symlink_path).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persisted_api_key_atomic_creation_is_race_safe() {
        use std::sync::Barrier;

        let dir = unique_temp_dir("race");
        let key_path = Arc::new(dir.join("api_key"));
        let barrier = Arc::new(Barrier::new(8));

        let mut handles = Vec::new();
        for _ in 0..8 {
            let p = Arc::clone(&key_path);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                load_or_create_persisted_api_key_at(&p)
            }));
        }

        let results: Vec<String> = handles
            .into_iter()
            .map(|h| {
                h.join()
                    .expect("thread panic olmamalı")
                    .expect("anahtar üretilmeli")
            })
            .collect();
        let first = &results[0];
        assert!(first.starts_with("vrs_"));
        for k in &results[1..] {
            assert_eq!(
                k, first,
                "eşzamanlı tüm thread'ler aynı atomik anahtarı almalı"
            );
        }

        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::symlink_metadata(&*key_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn secure_config_requires_connect_info_and_fails_closed_when_peer_missing_or_non_loopback() {
        let mut with_key = SecurityConfig::for_server("127.0.0.1", 8080, Some("k".into()), false)
            .expect("loopback config oluşturulmalı");
        let no_auth = SecurityConfig::for_server("127.0.0.1", 8080, None, true)
            .expect("loopback no-auth config oluşturulmalı");
        let enforced_test = SecurityConfig::enforced_for_test_on_port("k", 8080);

        let remote_peer: SocketAddr = "198.51.100.10:1234".parse().unwrap();
        let loopback_v4: SocketAddr = "127.0.0.1:1234".parse().unwrap();
        let loopback_v6: SocketAddr = "[::1]:1234".parse().unwrap();

        for cfg in [&with_key, &no_auth, &enforced_test] {
            assert!(cfg.requires_connect_info());
            assert!(!cfg.is_peer_allowed(None));
            assert!(!cfg.is_peer_allowed(Some(remote_peer)));
            assert!(cfg.is_peer_allowed(Some(loopback_v4)));
            assert!(cfg.is_peer_allowed(Some(loopback_v6)));
        }

        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8080"));
        assert!(!can_issue_webui_session_cookie(&headers, None, &with_key));
        assert!(!can_issue_webui_session_cookie(
            &headers,
            Some(remote_peer),
            &with_key
        ));
        assert!(can_issue_webui_session_cookie(
            &headers,
            Some(loopback_v4),
            &with_key
        ));

        // base_url IPv6 parantezleme kontrolü
        assert_eq!(with_key.base_url(), "http://127.0.0.1:8080");
        let v6_cfg = SecurityConfig::for_server("::1", 9090, None, true).unwrap();
        assert_eq!(v6_cfg.base_url(), "http://[::1]:9090");

        // bind_port sonradan None yapılırsa bile güvenli mod fail-closed davranmalı
        with_key.bind_port = None;
        assert!(!with_key.is_origin_allowed("http://127.0.0.1:8080"));
        assert!(!with_key.is_origin_allowed("tauri://localhost"));
        assert!(!can_issue_webui_session_cookie(
            &headers,
            Some(loopback_v4),
            &with_key
        ));
    }

    #[test]
    fn permissive_local_test_config_allows_missing_peer_but_rejects_non_loopback_peer() {
        let cfg = SecurityConfig::permissive_local();
        let remote_peer: SocketAddr = "198.51.100.10:1234".parse().unwrap();
        let loopback_v4: SocketAddr = "127.0.0.1:1234".parse().unwrap();

        assert!(!cfg.requires_connect_info());
        assert!(cfg.is_peer_allowed(None));
        assert!(cfg.is_peer_allowed(Some(loopback_v4)));
        assert!(!cfg.is_peer_allowed(Some(remote_peer)));
    }

    #[test]
    fn validate_download_dir_restricts_to_configured_roots_and_rejects_symlinks() {
        let base = std::env::temp_dir().join(format!(
            "velocers_dl_dir_sec_{}_{}",
            std::process::id(),
            crate::bridge::runtime::unix_now_secs()
        ));
        let models_root = base.join("models");
        let sibling_tmp = base.join("outside");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&models_root).unwrap();
        std::fs::create_dir_all(&sibling_tmp).unwrap();

        let roots = vec![models_root.clone()];

        // Yapılandırılmış kök ve henüz oluşmamış alt dizin kabul edilmeli.
        assert!(validate_download_dir(&models_root.to_string_lossy(), &roots).is_ok());
        assert!(
            validate_download_dir(&models_root.join("qwen/q4").to_string_lossy(), &roots).is_ok()
        );

        // Boş allowed_roots, .., sistem dizini, sibling /tmp ve $HOME reddedilmeli.
        assert!(validate_download_dir(&models_root.to_string_lossy(), &[]).is_err());
        assert!(
            validate_download_dir(&format!("{}/../outside", models_root.display()), &roots)
                .is_err()
        );
        assert!(validate_download_dir("/etc/velocers", &roots).is_err());
        assert!(validate_download_dir(&sibling_tmp.to_string_lossy(), &roots).is_err());
        if let Some(home) = std::env::var_os("HOME") {
            let home_sub = PathBuf::from(home).join("velocers_unauthorized_dl_dir");
            assert!(validate_download_dir(&home_sub.to_string_lossy(), &roots).is_err());
        }

        // Mevcut dosya (dizin değil) reddedilmeli.
        let file_not_dir = models_root.join("not_a_dir.gguf");
        std::fs::write(&file_not_dir, b"x").unwrap();
        assert!(validate_download_dir(&file_not_dir.to_string_lossy(), &roots).is_err());

        // Symlink alt dizin ve dışarıdan kök içine bakan symlink reddedilmeli.
        #[cfg(unix)]
        {
            let link_inside = models_root.join("sym_sub");
            std::os::unix::fs::symlink(&sibling_tmp, &link_inside).unwrap();
            assert!(validate_download_dir(&link_inside.to_string_lossy(), &roots).is_err());
            assert!(
                validate_download_dir(&link_inside.join("nested").to_string_lossy(), &roots)
                    .is_err()
            );

            let link_to_root = base.join("alias_to_models");
            std::os::unix::fs::symlink(&models_root, &link_to_root).unwrap();
            assert!(validate_download_dir(&link_to_root.to_string_lossy(), &roots).is_err());
        }

        let _ = std::fs::remove_dir_all(&base);
    }
}
