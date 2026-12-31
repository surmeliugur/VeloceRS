#!/bin/sh
set -eu

REPO="${VELOCERS_REPO:-surmeliugur/VeloceRS}"
VERSION="${VELOCERS_VERSION:-latest}"
BIN_DIR="${VELOCERS_BIN_DIR:-${HOME:-}/.local/bin}"
DATA_DIR="${VELOCERS_DATA_DIR:-${XDG_DATA_HOME:-${HOME:-}/.local/share}/velocers}"
BASE_URL_OVERRIDE="${VELOCERS_DOWNLOAD_BASE_URL:-}"
INSTALL_UI=1

TMP_DIR=""
BIN_TMP=""
UI_TMP=""
UI_OLD=""

usage() {
    cat <<EOF
Usage: install.sh [OPTIONS]

Install prebuilt VeloceRS (Linux x86_64) and its Control Center WebUI.

Options:
  --version <TAG>     Release tag to install (default: latest; e.g. v0.1.0)
  --bin-dir <DIR>     Directory for the velocers binary (default: ~/.local/bin)
  --data-dir <DIR>    Base directory for WebUI assets (default: \$XDG_DATA_HOME/velocers or ~/.local/share/velocers)
  --repo <OWNER/REPO> GitHub repository (default: surmeliugur/VeloceRS)
  --no-ui             Skip installing the WebUI (ui/dist)
  -h, --help          Show this help message and exit

Environment overrides:
  VELOCERS_VERSION, VELOCERS_BIN_DIR, VELOCERS_DATA_DIR, VELOCERS_REPO,
  VELOCERS_DOWNLOAD_BASE_URL (local/mirror override; requires explicit --version)
EOF
}

say() {
    printf '%s\n' "$*"
}

err() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        err "required command not found: $1"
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
        --no-ui)
            INSTALL_UI=0
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            err "unknown option: $1 (run with --help for usage)"
            ;;
    esac
done

[ -n "$BIN_DIR" ] || err "BIN_DIR cannot be empty (set HOME or pass --bin-dir)"
[ -n "$DATA_DIR" ] || err "DATA_DIR cannot be empty (set HOME or pass --data-dir)"
[ -n "$REPO" ] || err "REPO cannot be empty"

detect_target() {
    os="$(uname -s)"
    arch="$(uname -m)"

    case "$os" in
        Linux)
            ;;
        Darwin)
            err "prebuilt binaries are currently published for Linux x86_64 only (detected macOS). Install from source with: cargo install velocers"
            ;;
        *)
            err "unsupported operating system: ${os}. Install from source with: cargo install velocers"
            ;;
    esac

    case "$arch" in
        x86_64|amd64)
            TARGET="x86_64-unknown-linux-gnu"
            ;;
        *)
            err "unsupported architecture: ${arch} (prebuilt binaries are published for x86_64 only). Install from source with: cargo install velocers"
            ;;
    esac

    if command -v ldd >/dev/null 2>&1; then
        if ldd --version 2>&1 | grep -qi musl; then
            printf 'warning: musl libc detected; prebuilt Linux binaries target glibc (%s).\n' "$TARGET" >&2
            err "please install from source on musl systems with: cargo install velocers"
        fi
    fi
}

download_file() {
    url="$1"
    dest="$2"

    case "$url" in
        file://*)
            src_path="${url#file://}"
            [ -f "$src_path" ] || err "local file not found: $src_path"
            cp "$src_path" "$dest"
            return 0
            ;;
    esac

    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 --output "$dest" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "$dest" "$url"
    else
        err "neither curl nor wget is installed"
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
        err "neither curl nor wget is installed"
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
        err "No published GitHub Releases found for ${REPO} yet. Pass --version <tag> or install from source via cargo install velocers."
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
        err "neither sha256sum nor shasum is installed (required to verify SHA256SUMS)"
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
        err "VELOCERS_DOWNLOAD_BASE_URL requires an explicit --version <tag> (or VELOCERS_VERSION)"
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

say "Installing VeloceRS ${VERSION} (${TARGET})..."
say "  Downloading ${ARCHIVE}..."
download_file "$ARCHIVE_URL" "$ARCHIVE_PATH" || err "failed to download ${ARCHIVE_URL}"

say "  Downloading SHA256SUMS..."
download_file "$SUMS_URL" "$SUMS_PATH" || err "failed to download ${SUMS_URL}"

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
    err "checksum entry for ${ARCHIVE} not found in SHA256SUMS"
fi

case "$EXPECTED_SHA" in
    *[!0-9a-f]*)
        err "invalid SHA-256 checksum format in SHA256SUMS for ${ARCHIVE}"
        ;;
esac
if [ "${#EXPECTED_SHA}" -ne 64 ]; then
    err "invalid SHA-256 checksum length in SHA256SUMS for ${ARCHIVE}"
fi

ACTUAL_SHA="$(sha256_file "$ARCHIVE_PATH")"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
    err "SHA-256 checksum mismatch for ${ARCHIVE} (expected ${EXPECTED_SHA}, got ${ACTUAL_SHA})"
fi
say "  Checksum verified."

EXTRACT_DIR="${TMP_DIR}/extract"
mkdir -p "$EXTRACT_DIR"
tar -xzf "$ARCHIVE_PATH" -C "$EXTRACT_DIR"

PKG_DIR="${EXTRACT_DIR}/velocers-${VERSION}-${TARGET}"
[ -f "${PKG_DIR}/velocers" ] || err "archive did not contain expected binary at velocers-${VERSION}-${TARGET}/velocers"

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
                err "failed to replace existing WebUI directory at ${UI_DEST}"
            fi
        else
            mv "$UI_TMP" "$UI_DEST"
            UI_TMP=""
        fi
        INSTALLED_UI="$UI_DEST"
    else
        say "  Note: archive does not contain ui/dist/index.html; skipping WebUI install."
    fi
fi

INSTALLED_VERSION="$("${BIN_DIR}/velocers" --version)" || err "installed binary failed to execute: ${BIN_DIR}/velocers --version"

say ""
say "Successfully installed ${INSTALLED_VERSION}"
say "  Binary: ${BIN_DIR}/velocers"
if [ -n "$INSTALLED_UI" ]; then
    say "  WebUI:  ${INSTALLED_UI}"
fi

case ":${PATH:-}:" in
    *":${BIN_DIR}:"*)
        ;;
    *)
        say ""
        say "Note: ${BIN_DIR} is not in your PATH. Add it with:"
        say "  export PATH=\"${BIN_DIR}:\$PATH\""
        say "(Add that line to your ~/.bashrc or ~/.zshrc to persist it.)"
        ;;
esac

say ""
say "Next steps:"
say "  velocers init    # Profile hardware & configure a coding agent"
say "  velocers code    # Start the local bridge and launch your agent"
say "  velocers serve   # Start the Control Center WebUI & API bridge"
