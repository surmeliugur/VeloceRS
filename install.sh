#!/bin/sh
set -eu

REPO="${VELOCERS_REPO:-surmeliugur/VeloceRS}"
VERSION="${VELOCERS_VERSION:-latest}"
BIN_DIR="${VELOCERS_BIN_DIR:-${HOME:-}/.local/bin}"
DATA_DIR="${VELOCERS_DATA_DIR:-${XDG_DATA_HOME:-${HOME:-}/.local/share}/velocers}"
BASE_URL_OVERRIDE="${VELOCERS_DOWNLOAD_BASE_URL:-}"
INSTALL_LANG="${VELOCERS_LANG:-}"
VERIFY_ATTESTATION="${VELOCERS_VERIFY_ATTESTATION:-auto}"
INSTALL_UI=1

TMP_DIR=""
BIN_TMP=""
UI_TMP=""
UI_OLD=""

detect_lang() {
    if [ -z "$INSTALL_LANG" ]; then
        sys_loc="${LC_ALL:-${LC_MESSAGES:-${LANG:-}}}"
        case "$sys_loc" in
            tr*|TR*)
                INSTALL_LANG="tr"
                ;;
            *)
                INSTALL_LANG="en"
                ;;
        esac
    else
        case "$INSTALL_LANG" in
            tr|TR|tr_*|tr-*|turkish|Türkçe)
                INSTALL_LANG="tr"
                ;;
            en|EN|en_*|en-*|english|English)
                INSTALL_LANG="en"
                ;;
            *)
                printf 'error: unsupported language: %s (use en or tr)\n' "$INSTALL_LANG" >&2
                exit 1
                ;;
        esac
    fi
}

say() {
    printf '%s\n' "$*"
}

msg() {
    if [ "$INSTALL_LANG" = "tr" ]; then
        printf '%s\n' "$2"
    else
        printf '%s\n' "$1"
    fi
}

err() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

err_msg() {
    if [ "$INSTALL_LANG" = "tr" ]; then
        printf 'hata: %s\n' "$2" >&2
    else
        printf 'error: %s\n' "$1" >&2
    fi
    exit 1
}

usage() {
    if [ "$INSTALL_LANG" = "tr" ]; then
        cat <<EOF
Kullanım: install.sh [SEÇENEKLER]

Önceden derlenmiş VeloceRS (Linux x86_64) ve Control Center WebUI kurulumunu yapar.

Seçenekler:
  --version <TAG>     Kurulacak sürüm etiketi (varsayılan: latest; ör. v0.2.0)
  --bin-dir <DIR>     velocers ikilisi için dizin (varsayılan: ~/.local/bin)
  --data-dir <DIR>    WebUI dosyaları için ana dizin (varsayılan: \$XDG_DATA_HOME/velocers veya ~/.local/share/velocers)
  --repo <OWNER/REPO> GitHub deposu (varsayılan: surmeliugur/VeloceRS)
  --lang <en|tr>         Kurulum çıktı dili (varsayılan: sistem locale / en)
  --verify-attestation   SHA-256 sonrasında GitHub Artifact Attestation doğrulamasını zorunlu kıl (gh gerekir; yoksa veya geçersizse hata verir)
  --no-verify-attestation Artifact attestation doğrulamasını atla (SHA-256 yine zorunludur)
  --no-ui                WebUI (ui/dist) kurulumunu atla
  -h, --help             Bu yardım metnini göster ve çık

Attestation modları (VELOCERS_VERIFY_ATTESTATION):
  auto (varsayılan)      gh kurulu ve oturum açıksa doğrular; eski sürümlerde (ör. v0.1.0)
                         attestation bulunamazsa uyarıyla devam eder; gerçek doğrulama
                         hatasında kurulumu durdurur.
  required               --verify-attestation ile aynı: attestation yoksa veya geçersizse hata verir.
  skip                   --no-verify-attestation ile aynı: yalnızca SHA-256 doğrulanır.

Ortam değişkenleri:
  VELOCERS_VERSION, VELOCERS_BIN_DIR, VELOCERS_DATA_DIR, VELOCERS_REPO,
  VELOCERS_LANG (en|tr),
  VELOCERS_VERIFY_ATTESTATION (auto|required|skip),
  VELOCERS_DOWNLOAD_BASE_URL (yerel/mirror adresi; açık --version gerektirir)
EOF
    else
        cat <<EOF
Usage: install.sh [OPTIONS]

Install prebuilt VeloceRS (Linux x86_64) and its Control Center WebUI.

Options:
  --version <TAG>        Release tag to install (default: latest; e.g. v0.2.0)
  --bin-dir <DIR>        Directory for the velocers binary (default: ~/.local/bin)
  --data-dir <DIR>       Base directory for WebUI assets (default: \$XDG_DATA_HOME/velocers or ~/.local/share/velocers)
  --repo <OWNER/REPO>    GitHub repository (default: surmeliugur/VeloceRS)
  --lang <en|tr>         Installer output language (default: auto-detect / en)
  --verify-attestation   Require GitHub Artifact Attestation verification after SHA-256 (needs gh CLI; fails if missing or invalid)
  --no-verify-attestation Skip artifact attestation verification (SHA-256 remains mandatory)
  --no-ui                Skip installing the WebUI (ui/dist)
  -h, --help             Show this help message and exit

Attestation modes (VELOCERS_VERIFY_ATTESTATION):
  auto (default)         Verifies when gh is installed and signed in; warns and continues
                         if an older release (e.g. v0.1.0) has no attestation; fails on
                         real verification errors.
  required               Same as --verify-attestation: fails if attestation is missing or invalid.
  skip                   Same as --no-verify-attestation: verifies SHA-256 only.

Environment overrides:
  VELOCERS_VERSION, VELOCERS_BIN_DIR, VELOCERS_DATA_DIR, VELOCERS_REPO,
  VELOCERS_LANG (en|tr),
  VELOCERS_VERIFY_ATTESTATION (auto|required|skip),
  VELOCERS_DOWNLOAD_BASE_URL (local/mirror override; requires explicit --version)
EOF
    fi
}

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        err_msg "required command not found: $1" "gerekli komut bulunamadı: $1"
    fi
}

cleanup() {
    if [ -n "$BIN_TMP" ] && [ -e "$BIN_TMP" ]; then
        rm -f "$BIN_TMP"
    fi
    if [ -n "$UI_TMP" ] && [ -e "$UI_TMP" ]; then
        rm -rf "$UI_TMP"
    fi
    if [ -n "$UI_OLD" ] && [ -e "$UI_OLD" ]; then
        if [ ! -e "${DATA_DIR}/ui/dist" ]; then
            mv "$UI_OLD" "${DATA_DIR}/ui/dist" 2>/dev/null || true
        else
            rm -rf "$UI_OLD"
        fi
    fi
    if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR"
    fi
}

trap cleanup EXIT INT TERM HUP

SHOW_HELP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --version)
            [ $# -ge 2 ] || err "--version requires a value"
            VERSION="$2"
            shift 2
            ;;
        --version=*)
            VERSION="${1#*=}"
            shift
            ;;
        --bin-dir)
            [ $# -ge 2 ] || err "--bin-dir requires a value"
            BIN_DIR="$2"
            shift 2
            ;;
        --bin-dir=*)
            BIN_DIR="${1#*=}"
            shift
            ;;
        --data-dir)
            [ $# -ge 2 ] || err "--data-dir requires a value"
            DATA_DIR="$2"
            shift 2
            ;;
        --data-dir=*)
            DATA_DIR="${1#*=}"
            shift
            ;;
        --repo)
            [ $# -ge 2 ] || err "--repo requires a value"
            REPO="$2"
            shift 2
            ;;
        --repo=*)
            REPO="${1#*=}"
            shift
            ;;
        --lang)
            [ $# -ge 2 ] || err "--lang requires a value (en or tr)"
            INSTALL_LANG="$2"
            shift 2
            ;;
        --lang=*)
            INSTALL_LANG="${1#*=}"
            shift
            ;;
        --verify-attestation)
            VERIFY_ATTESTATION="required"
            shift
            ;;
        --no-verify-attestation)
            VERIFY_ATTESTATION="skip"
            shift
            ;;
        --no-ui)
            INSTALL_UI=0
            shift
            ;;
        -h|--help)
            SHOW_HELP=1
            shift
            ;;
        *)
            detect_lang
            err_msg "unknown option: $1 (run with --help for usage)" "bilinmeyen seçenek: $1 (kullanım için --help)"
            ;;
    esac
done

detect_lang

if [ "$SHOW_HELP" -eq 1 ]; then
    usage
    exit 0
fi

[ -n "$BIN_DIR" ] || err_msg "BIN_DIR cannot be empty (set HOME or pass --bin-dir)" "BIN_DIR boş olamaz (HOME tanımlayın veya --bin-dir verin)"
[ -n "$DATA_DIR" ] || err_msg "DATA_DIR cannot be empty (set HOME or pass --data-dir)" "DATA_DIR boş olamaz (HOME tanımlayın veya --data-dir verin)"
[ -n "$REPO" ] || err_msg "REPO cannot be empty" "REPO boş olamaz"

case "$VERIFY_ATTESTATION" in
    auto|AUTO)
        VERIFY_ATTESTATION="auto"
        ;;
    required|REQUIRED|1|true|TRUE|yes|YES)
        VERIFY_ATTESTATION="required"
        ;;
    skip|SKIP|0|false|FALSE|no|NO)
        VERIFY_ATTESTATION="skip"
        ;;
    *)
        err_msg \
            "invalid VELOCERS_VERIFY_ATTESTATION value: ${VERIFY_ATTESTATION} (use auto, required, or skip)" \
            "geçersiz VELOCERS_VERIFY_ATTESTATION değeri: ${VERIFY_ATTESTATION} (auto, required veya skip kullanın)"
        ;;
esac

detect_target() {
    os="$(uname -s)"
    arch="$(uname -m)"

    case "$os" in
        Linux)
            ;;
        Darwin)
            err_msg \
                "prebuilt binaries are currently published for Linux x86_64 only (detected macOS). Install from source with: cargo install velocers" \
                "hazır ikililer şu an yalnızca Linux x86_64 için yayınlanıyor (macOS algılandı). Kaynaktan kurulum için: cargo install velocers"
            ;;
        *)
            err_msg \
                "unsupported operating system: ${os}. Install from source with: cargo install velocers" \
                "desteklenmeyen işletim sistemi: ${os}. Kaynaktan kurulum için: cargo install velocers"
            ;;
    esac

    case "$arch" in
        x86_64|amd64)
            TARGET="x86_64-unknown-linux-gnu"
            ;;
        *)
            err_msg \
                "unsupported architecture: ${arch} (prebuilt binaries are published for x86_64 only). Install from source with: cargo install velocers" \
                "desteklenmeyen mimari: ${arch} (hazır ikililer yalnızca x86_64 için yayınlanıyor). Kaynaktan kurulum için: cargo install velocers"
            ;;
    esac

    if command -v ldd >/dev/null 2>&1; then
        if ldd --version 2>&1 | grep -qi musl; then
            if [ "$INSTALL_LANG" = "tr" ]; then
                printf 'uyarı: musl libc algılandı; hazır Linux ikilileri glibc (%s) hedefler.\n' "$TARGET" >&2
            else
                printf 'warning: musl libc detected; prebuilt Linux binaries target glibc (%s).\n' "$TARGET" >&2
            fi
            err_msg \
                "please install from source on musl systems with: cargo install velocers" \
                "musl sistemlerde kaynaktan kurulum yapın: cargo install velocers"
        fi
    fi
}

download_file() {
    url="$1"
    dest="$2"

    case "$url" in
        file://*)
            src_path="${url#file://}"
            [ -f "$src_path" ] || err_msg "local file not found: $src_path" "yerel dosya bulunamadı: $src_path"
            cp "$src_path" "$dest"
            return 0
            ;;
    esac

    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 --output "$dest" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "$dest" "$url"
    else
        err_msg "neither curl nor wget is installed" "curl veya wget kurulu değil"
    fi
}

resolve_latest_version() {
    latest_url="https://github.com/${REPO}/releases/latest"
    effective_url=""

    if command -v curl >/dev/null 2>&1; then
        effective_url="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "$latest_url" 2>/dev/null || true)"
    elif command -v wget >/dev/null 2>&1; then
        effective_url="$(wget --max-redirect=10 -S -O /dev/null "$latest_url" 2>&1 | awk 'BEGIN{IGNORECASE=1} /^ *location:/{print $2}' | tail -n 1 | tr -d '\r' || true)"
    else
        err_msg "neither curl nor wget is installed" "curl veya wget kurulu değil"
    fi

    case "$effective_url" in
        */releases/tag/*)
            tag="${effective_url##*/releases/tag/}"
            tag="${tag%%[?#]*}"
            ;;
        *)
            tag=""
            ;;
    esac

    if [ -z "$tag" ]; then
        err_msg \
            "No published GitHub Releases found for ${REPO} yet. Pass --version <tag> or install from source via cargo install velocers." \
            "${REPO} için henüz yayınlanmış GitHub Release bulunamadı. --version <tag> verin veya cargo install velocers ile kaynaktan kurun."
    fi

    VERSION="$tag"
}

sha256_file() {
    file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$file" | awk '{print tolower($1)}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$file" | awk '{print tolower($1)}'
    else
        err_msg \
            "neither sha256sum nor shasum is installed (required to verify SHA256SUMS)" \
            "sha256sum veya shasum kurulu değil (SHA256SUMS doğrulaması için gerekli)"
    fi
}

need_cmd tar
need_cmd mktemp
need_cmd awk
need_cmd grep
need_cmd uname

detect_target

if [ "$VERSION" = "latest" ]; then
    if [ -n "$BASE_URL_OVERRIDE" ]; then
        err_msg \
            "VELOCERS_DOWNLOAD_BASE_URL requires an explicit --version <tag> (or VELOCERS_VERSION)" \
            "VELOCERS_DOWNLOAD_BASE_URL açık bir --version <tag> (veya VELOCERS_VERSION) gerektirir"
    fi
    resolve_latest_version
else
    case "$VERSION" in
        v*)
            ;;
        *)
            VERSION="v${VERSION}"
            ;;
    esac
fi

ARCHIVE="velocers-${VERSION}-${TARGET}.tar.gz"

if [ -n "$BASE_URL_OVERRIDE" ]; then
    BASE_URL="${BASE_URL_OVERRIDE%/}"
    ARCHIVE_URL="${BASE_URL}/${ARCHIVE}"
    SUMS_URL="${BASE_URL}/SHA256SUMS"
else
    BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
    ARCHIVE_URL="${BASE_URL}/${ARCHIVE}"
    SUMS_URL="${BASE_URL}/SHA256SUMS"
fi

TMP_DIR="$(mktemp -d)"
ARCHIVE_PATH="${TMP_DIR}/${ARCHIVE}"
SUMS_PATH="${TMP_DIR}/SHA256SUMS"

msg "Installing VeloceRS ${VERSION} (${TARGET})..." "VeloceRS ${VERSION} (${TARGET}) kuruluyor..."
msg "  Downloading ${ARCHIVE}..." "  ${ARCHIVE} indiriliyor..."
download_file "$ARCHIVE_URL" "$ARCHIVE_PATH" || err_msg "failed to download ${ARCHIVE_URL}" "${ARCHIVE_URL} indirilemedi"

msg "  Downloading SHA256SUMS..." "  SHA256SUMS indiriliyor..."
download_file "$SUMS_URL" "$SUMS_PATH" || err_msg "failed to download ${SUMS_URL}" "${SUMS_URL} indirilemedi"

EXPECTED_SHA="$(awk -v target="$ARCHIVE" '
    NF >= 2 {
        name = $2
        sub(/^\*/, "", name)
        if (name == target) {
            print tolower($1)
            found = 1
            exit
        }
    }
    END {
        if (!found) exit 1
    }
' "$SUMS_PATH" || true)"

if [ -z "$EXPECTED_SHA" ]; then
    err_msg \
        "checksum entry for ${ARCHIVE} not found in SHA256SUMS" \
        "SHA256SUMS içinde ${ARCHIVE} için doğrulama kaydı bulunamadı"
fi

case "$EXPECTED_SHA" in
    *[!0-9a-f]*)
        err_msg \
            "invalid SHA-256 checksum format in SHA256SUMS for ${ARCHIVE}" \
            "SHA256SUMS içinde ${ARCHIVE} için geçersiz SHA-256 biçimi"
        ;;
esac
if [ "${#EXPECTED_SHA}" -ne 64 ]; then
    err_msg \
        "invalid SHA-256 checksum length in SHA256SUMS for ${ARCHIVE}" \
        "SHA256SUMS içinde ${ARCHIVE} için geçersiz SHA-256 uzunluğu"
fi

ACTUAL_SHA="$(sha256_file "$ARCHIVE_PATH")"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
    err_msg \
        "SHA-256 checksum mismatch for ${ARCHIVE} (expected ${EXPECTED_SHA}, got ${ACTUAL_SHA})" \
        "${ARCHIVE} için SHA-256 doğrulaması başarısız (beklenen ${EXPECTED_SHA}, alınan ${ACTUAL_SHA})"
fi
msg "  Checksum verified." "  SHA-256 doğrulandı."

is_missing_attestation_output() {
    grep -qiE 'no attestations? found|no matching attestations?|attestations? not found|http 404|404 not found' "$1"
}

verify_attestation_with_gh() {
    log_file="$1"
    if gh attestation verify "$ARCHIVE_PATH" --repo "$REPO" >"$log_file" 2>&1; then
        [ ! -s "$log_file" ] || cat "$log_file"
        return 0
    else
        status=$?
        [ ! -s "$log_file" ] || cat "$log_file" >&2
        return "$status"
    fi
}

ATTEST_LOG="${TMP_DIR}/attestation.log"
if [ "$VERIFY_ATTESTATION" = "required" ]; then
    need_cmd gh
    msg "  Verifying GitHub artifact attestation..." "  GitHub artifact attestation doğrulanıyor..."
    verify_attestation_with_gh "$ATTEST_LOG" || err_msg \
        "GitHub artifact attestation verification failed for ${ARCHIVE}" \
        "${ARCHIVE} için GitHub artifact attestation doğrulaması başarısız"
    msg "  Artifact attestation verified." "  Artifact attestation doğrulandı."
elif [ "$VERIFY_ATTESTATION" = "auto" ]; then
    if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
        msg "  Verifying GitHub artifact attestation..." "  GitHub artifact attestation doğrulanıyor..."
        if verify_attestation_with_gh "$ATTEST_LOG"; then
            msg "  Artifact attestation verified." "  Artifact attestation doğrulandı."
        elif is_missing_attestation_output "$ATTEST_LOG"; then
            if [ "$INSTALL_LANG" = "tr" ]; then
                printf '  uyarı: %s için artifact attestation bulunamadı (eski sürüm olabilir; SHA-256 doğrulandığı için devam ediliyor). Zorunlu kılmak için --verify-attestation kullanın.\n' "$ARCHIVE" >&2
            else
                printf '  warning: no artifact attestation found for %s (older release may predate provenance attestations; continuing because SHA-256 verified). Pass --verify-attestation to require it.\n' "$ARCHIVE" >&2
            fi
        else
            err_msg \
                "GitHub artifact attestation verification failed for ${ARCHIVE}" \
                "${ARCHIVE} için GitHub artifact attestation doğrulaması başarısız"
        fi
    else
        msg \
            "  Note: artifact attestation check skipped (install & sign in with gh CLI, or pass --verify-attestation to require it)." \
            "  Not: artifact attestation doğrulaması atlandı (zorunlu kılmak için gh CLI kurup oturum açın veya --verify-attestation kullanın)."
    fi
fi

EXTRACT_DIR="${TMP_DIR}/extract"
mkdir -p "$EXTRACT_DIR"
tar -xzf "$ARCHIVE_PATH" -C "$EXTRACT_DIR"

PKG_DIR="${EXTRACT_DIR}/velocers-${VERSION}-${TARGET}"
[ -f "${PKG_DIR}/velocers" ] || err_msg \
    "archive did not contain expected binary at velocers-${VERSION}-${TARGET}/velocers" \
    "arşiv beklenen ikiliyi içermiyor: velocers-${VERSION}-${TARGET}/velocers"

mkdir -p "$BIN_DIR"
BIN_TMP="${BIN_DIR}/.velocers.tmp.$$"
cp "${PKG_DIR}/velocers" "$BIN_TMP"
chmod 0755 "$BIN_TMP"
mv -f "$BIN_TMP" "${BIN_DIR}/velocers"
BIN_TMP=""

INSTALLED_UI=""
if [ "$INSTALL_UI" -eq 1 ]; then
    if [ -f "${PKG_DIR}/ui/dist/index.html" ]; then
        mkdir -p "${DATA_DIR}/ui"
        UI_TMP="${DATA_DIR}/ui/.dist.tmp.$$"
        UI_DEST="${DATA_DIR}/ui/dist"
        cp -R "${PKG_DIR}/ui/dist" "$UI_TMP"
        if [ -e "$UI_DEST" ]; then
            UI_OLD="${DATA_DIR}/ui/.dist.old.$$"
            mv "$UI_DEST" "$UI_OLD"
            if mv "$UI_TMP" "$UI_DEST"; then
                UI_TMP=""
                rm -rf "$UI_OLD"
                UI_OLD=""
            else
                mv "$UI_OLD" "$UI_DEST" 2>/dev/null || true
                UI_OLD=""
                err_msg \
                    "failed to replace existing WebUI directory at ${UI_DEST}" \
                    "mevcut WebUI dizini değiştirilemedi: ${UI_DEST}"
            fi
        else
            mv "$UI_TMP" "$UI_DEST"
            UI_TMP=""
        fi
        INSTALLED_UI="$UI_DEST"
    else
        msg \
            "  Note: archive does not contain ui/dist/index.html; skipping WebUI install." \
            "  Not: arşiv ui/dist/index.html içermiyor; WebUI kurulumu atlanıyor."
    fi
fi

INSTALLED_VERSION="$("${BIN_DIR}/velocers" --version)" || err_msg \
    "installed binary failed to execute: ${BIN_DIR}/velocers --version" \
    "kurulan ikili çalıştırılamadı: ${BIN_DIR}/velocers --version"

say ""
msg "Successfully installed ${INSTALLED_VERSION}" "${INSTALLED_VERSION} başarıyla kuruldu"
msg "  Binary: ${BIN_DIR}/velocers" "  İkili: ${BIN_DIR}/velocers"
if [ -n "$INSTALLED_UI" ]; then
    say "  WebUI:  ${INSTALLED_UI}"
fi

case ":${PATH:-}:" in
    *":${BIN_DIR}:"*)
        ;;
    *)
        say ""
        msg \
            "Note: ${BIN_DIR} is not in your PATH. Add it with:" \
            "Not: ${BIN_DIR} PATH içinde değil. Eklemek için:"
        say "  export PATH=\"${BIN_DIR}:\$PATH\""
        msg \
            "(Add that line to your ~/.bashrc or ~/.zshrc to persist it.)" \
            "(Kalıcı olması için bu satırı ~/.bashrc veya ~/.zshrc dosyanıza ekleyin.)"
        ;;
esac

say ""
if [ "$INSTALL_LANG" = "tr" ]; then
    say "Sonraki adımlar:"
    say "  velocers init --lang tr  # Donanımı tara, dil seç ve kodlama ajanı yapılandır"
    say "  velocers code            # Yerel köprüyü başlat ve ajanı doğrudan aç"
    say "  velocers serve           # Control Center WebUI ve API köprüsünü başlat"
else
    say "Next steps:"
    say "  velocers init            # Profile hardware, pick EN/TR & configure an agent"
    say "  velocers code            # Start the local bridge and launch your agent"
    say "  velocers serve           # Start the Control Center WebUI & API bridge"
fi
