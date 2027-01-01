use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};

use anyhow::{Context, Result};

/// Desteklenen CLI ve kurulum sihirbazı dilleri.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CliLang {
    #[default]
    En,
    Tr,
}

impl CliLang {
    pub fn code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::Tr => "tr",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::En => "English",
            Self::Tr => "Türkçe",
        }
    }
}

static ACTIVE_LANG: AtomicU8 = AtomicU8::new(0);

/// Çalışan CLI oturumunun etkin dilini döndürür.
pub fn current_lang() -> CliLang {
    match ACTIVE_LANG.load(Ordering::Relaxed) {
        1 => CliLang::Tr,
        _ => CliLang::En,
    }
}

/// Çalışan CLI oturumunun etkin dilini günceller.
pub fn set_current_lang(lang: CliLang) {
    let val = match lang {
        CliLang::En => 0,
        CliLang::Tr => 1,
    };
    ACTIVE_LANG.store(val, Ordering::Relaxed);
}

/// Verilen dile göre İngilizce veya Türkçe metin seçer.
pub fn pick<'a>(lang: CliLang, en: &'a str, tr: &'a str) -> &'a str {
    match lang {
        CliLang::En => en,
        CliLang::Tr => tr,
    }
}

/// Etkin CLI diline göre İngilizce veya Türkçe metin seçer.
pub fn t<'a>(en: &'a str, tr: &'a str) -> &'a str {
    pick(current_lang(), en, tr)
}

/// Kullanıcı girişinden veya locale dizgesinden dil çözümler.
pub fn parse_lang(raw: &str) -> Option<CliLang> {
    let norm = raw.trim().to_ascii_lowercase();
    if norm.is_empty() {
        return None;
    }
    if norm == "tr"
        || norm.starts_with("tr_")
        || norm.starts_with("tr-")
        || norm.starts_with("tr.")
        || norm == "turkish"
        || norm == "türkçe"
        || norm == "turkce"
    {
        return Some(CliLang::Tr);
    }
    if norm == "en"
        || norm.starts_with("en_")
        || norm.starts_with("en-")
        || norm.starts_with("en.")
        || norm == "english"
    {
        return Some(CliLang::En);
    }
    None
}

/// Ortam değişkenlerinden (`LC_ALL`, `LC_MESSAGES`, `LANG`) sistem dilini tespit eder.
pub fn detect_system_lang() -> CliLang {
    for var in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(val) = std::env::var(var)
            && !val.trim().is_empty()
        {
            return parse_lang(&val).unwrap_or(CliLang::En);
        }
    }
    CliLang::En
}

/// Kalıcı CLI dil dosyasının varsayılan yolunu döndürür (`~/.config/velocers/lang`).
pub fn default_lang_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("velocers").join("lang"));
    }
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join(".config")
            .join("velocers")
            .join("lang")
    })
}

pub fn load_lang_from(path: &Path) -> Option<CliLang> {
    let raw = std::fs::read_to_string(path).ok()?;
    parse_lang(&raw)
}

pub fn load_saved_lang() -> Option<CliLang> {
    load_lang_from(&default_lang_path()?)
}

pub fn save_lang_to(path: &Path, lang: CliLang) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| {
            format!(
                "Could not create config directory: {} / Yapılandırma dizini oluşturulamadı",
                parent.display()
            )
        })?;
    }
    std::fs::write(path, format!("{}\n", lang.code())).with_context(|| {
        format!(
            "Could not save language setting: {} / Dil ayarı kaydedilemedi",
            path.display()
        )
    })?;
    Ok(())
}

pub fn save_default_lang(lang: CliLang) -> Result<PathBuf> {
    let path = default_lang_path().context("HOME or XDG_CONFIG_HOME is not set")?;
    save_lang_to(&path, lang)?;
    Ok(path)
}

/// CLI dilini öncelik sırasıyla çözer:
/// 1. `--lang` bayrağı
/// 2. `VELOCERS_LANG` ortam değişkeni
/// 3. `~/.config/velocers/lang` kayıtlı tercih
/// 4. Sistem locale (`LC_ALL` / `LC_MESSAGES` / `LANG`) — `tr*` ise TR, aksi halde EN
pub fn resolve_cli_lang(explicit: Option<CliLang>) -> CliLang {
    if let Some(lang) = explicit {
        return lang;
    }
    if let Ok(env_lang) = std::env::var("VELOCERS_LANG")
        && let Some(parsed) = parse_lang(&env_lang)
    {
        return parsed;
    }
    if let Some(saved) = load_saved_lang() {
        return saved;
    }
    detect_system_lang()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_lang_accepts_common_locale_variants() {
        assert_eq!(parse_lang("en"), Some(CliLang::En));
        assert_eq!(parse_lang("en_US.UTF-8"), Some(CliLang::En));
        assert_eq!(parse_lang("en-GB"), Some(CliLang::En));
        assert_eq!(parse_lang("English"), Some(CliLang::En));
        assert_eq!(parse_lang("tr"), Some(CliLang::Tr));
        assert_eq!(parse_lang("tr_TR.UTF-8"), Some(CliLang::Tr));
        assert_eq!(parse_lang("tr-TR"), Some(CliLang::Tr));
        assert_eq!(parse_lang("Türkçe"), Some(CliLang::Tr));
        assert_eq!(parse_lang("turkish"), Some(CliLang::Tr));
        assert_eq!(parse_lang("   "), None);
        assert_eq!(parse_lang("de_DE.UTF-8"), None);
    }

    #[test]
    fn save_and_load_lang_roundtrip_in_temp_dir() {
        let dir = std::env::temp_dir().join(format!("velocers_i18n_test_{}", std::process::id()));
        let path = dir.join("lang");
        save_lang_to(&path, CliLang::Tr).unwrap();
        assert_eq!(load_lang_from(&path), Some(CliLang::Tr));
        save_lang_to(&path, CliLang::En).unwrap();
        assert_eq!(load_lang_from(&path), Some(CliLang::En));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pick_returns_expected_language_string() {
        assert_eq!(pick(CliLang::En, "Hello", "Merhaba"), "Hello");
        assert_eq!(pick(CliLang::Tr, "Hello", "Merhaba"), "Merhaba");
    }
}
