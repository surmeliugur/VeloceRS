#!/bin/sh
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "${SCRIPT_DIR}/.." && pwd)"
INSTALL_SH="${REPO_ROOT}/install.sh"

TAG="v0.2.0"
TARGET="x86_64-unknown-linux-gnu"
PKG_NAME="velocers-${TAG}-${TARGET}"
ARCHIVE="${PKG_NAME}.tar.gz"

TMP_ROOT="$(mktemp -d)"
trap 'rm -rf "$TMP_ROOT"' EXIT INT TERM HUP

DIST_DIR="${TMP_ROOT}/dist"
STAGE_DIR="${TMP_ROOT}/stage/${PKG_NAME}"
BIN_SHIMS="${TMP_ROOT}/shims"
mkdir -p "${STAGE_DIR}/ui/dist" "$DIST_DIR" "$BIN_SHIMS"

# Build fake release archive and SHA256SUMS
cat >"${STAGE_DIR}/velocers" <<EOF
#!/bin/sh
echo "velocers ${TAG#v}"
EOF
chmod 0755 "${STAGE_DIR}/velocers"
printf '<!doctype html><html><body>ok</body></html>\n' >"${STAGE_DIR}/ui/dist/index.html"
tar -C "${TMP_ROOT}/stage" -czf "${DIST_DIR}/${ARCHIVE}" "${PKG_NAME}"
(
    cd "$DIST_DIR"
    sha256sum "$ARCHIVE" >SHA256SUMS
)

# Build tampered dist directory (bad SHA256SUMS)
BAD_DIST="${TMP_ROOT}/bad-dist"
mkdir -p "$BAD_DIST"
cp "${DIST_DIR}/${ARCHIVE}" "${BAD_DIST}/${ARCHIVE}"
printf '0000000000000000000000000000000000000000000000000000000000000000  %s\n' "$ARCHIVE" >"${BAD_DIST}/SHA256SUMS"

make_gh_shim() {
    dir="$1"
    mode="$2"
    mkdir -p "$dir"
    cat >"${dir}/gh" <<EOF
#!/bin/sh
if [ "\${1:-}" = "auth" ] && [ "\${2:-}" = "status" ]; then
    exit 0
fi
if [ "\${1:-}" = "attestation" ] && [ "\${2:-}" = "verify" ]; then
    echo "gh attestation verify \$*" >>"${dir}/gh.calls"
    case "$mode" in
        ok)
            echo "Verification succeeded!"
            exit 0
            ;;
        missing)
            echo "no attestations found for subject" >&2
            exit 1
            ;;
        invalid)
            echo "verification failed: signature mismatch" >&2
            exit 1
            ;;
    esac
fi
echo "unexpected gh invocation: \$*" >&2
exit 2
EOF
    chmod 0755 "${dir}/gh"
}

pass() {
    printf 'PASS: %s\n' "$1"
}

fail() {
    printf 'FAIL: %s\n' "$1" >&2
    exit 1
}

# Case 1: auto + missing attestation -> warns and succeeds after SHA-256 verification
GH_MISSING="${BIN_SHIMS}/missing"
OUT1="${TMP_ROOT}/out1"
LOG1="${TMP_ROOT}/log1.txt"
make_gh_shim "$GH_MISSING" "missing"
if ! PATH="${GH_MISSING}:${PATH}" \
    VELOCERS_DOWNLOAD_BASE_URL="file://${DIST_DIR}" \
    VELOCERS_VERIFY_ATTESTATION="auto" \
    sh "$INSTALL_SH" --version "$TAG" --lang en --bin-dir "${OUT1}/bin" --data-dir "${OUT1}/data" >"$LOG1" 2>&1; then
    cat "$LOG1" >&2
    fail "auto + missing attestation should succeed with warning"
fi
grep -qi "warning: no artifact attestation found" "$LOG1" || {
    cat "$LOG1" >&2
    fail "auto + missing attestation did not print warning"
}
grep -qi "Checksum verified" "$LOG1" || fail "auto + missing attestation skipped checksum log"
test -x "${OUT1}/bin/velocers" || fail "auto + missing attestation did not install binary"
test -f "${OUT1}/data/ui/dist/index.html" || fail "auto + missing attestation did not install WebUI"
pass "auto + missing attestation warns and succeeds after SHA-256"

# Case 2: auto + real verification failure -> fails hard (does not swallow)
GH_INVALID="${BIN_SHIMS}/invalid"
OUT2="${TMP_ROOT}/out2"
LOG2="${TMP_ROOT}/log2.txt"
make_gh_shim "$GH_INVALID" "invalid"
if PATH="${GH_INVALID}:${PATH}" \
    VELOCERS_DOWNLOAD_BASE_URL="file://${DIST_DIR}" \
    VELOCERS_VERIFY_ATTESTATION="auto" \
    sh "$INSTALL_SH" --version "$TAG" --lang en --bin-dir "${OUT2}/bin" --data-dir "${OUT2}/data" >"$LOG2" 2>&1; then
    cat "$LOG2" >&2
    fail "auto + invalid attestation must fail"
fi
grep -qi "signature mismatch" "$LOG2" || {
    cat "$LOG2" >&2
    fail "auto + invalid attestation hid gh error output"
}
test ! -e "${OUT2}/bin/velocers" || fail "auto + invalid attestation should not install binary"
pass "auto + real verification failure fails hard"

# Case 3: required (--verify-attestation) + missing attestation -> fails hard
OUT3="${TMP_ROOT}/out3"
LOG3="${TMP_ROOT}/log3.txt"
if PATH="${GH_MISSING}:${PATH}" \
    VELOCERS_DOWNLOAD_BASE_URL="file://${DIST_DIR}" \
    sh "$INSTALL_SH" --version "$TAG" --lang en --verify-attestation --bin-dir "${OUT3}/bin" --data-dir "${OUT3}/data" >"$LOG3" 2>&1; then
    cat "$LOG3" >&2
    fail "required + missing attestation must fail"
fi
grep -qi "attestation verification failed" "$LOG3" || {
    cat "$LOG3" >&2
    fail "required + missing attestation did not explain failure"
}
test ! -e "${OUT3}/bin/velocers" || fail "required + missing attestation should not install binary"
pass "required + missing attestation fails hard"

# Case 4: required (--verify-attestation) + valid attestation -> succeeds
GH_OK="${BIN_SHIMS}/ok"
OUT4="${TMP_ROOT}/out4"
LOG4="${TMP_ROOT}/log4.txt"
make_gh_shim "$GH_OK" "ok"
if ! PATH="${GH_OK}:${PATH}" \
    VELOCERS_DOWNLOAD_BASE_URL="file://${DIST_DIR}" \
    sh "$INSTALL_SH" --version "$TAG" --lang en --verify-attestation --bin-dir "${OUT4}/bin" --data-dir "${OUT4}/data" >"$LOG4" 2>&1; then
    cat "$LOG4" >&2
    fail "required + valid attestation should succeed"
fi
grep -qi "Artifact attestation verified" "$LOG4" || {
    cat "$LOG4" >&2
    fail "required + valid attestation did not log verification success"
}
test -x "${OUT4}/bin/velocers" || fail "required + valid attestation did not install binary"
test -f "${OUT4}/data/ui/dist/index.html" || fail "required + valid attestation did not install WebUI"
pass "required + valid attestation succeeds"

# Case 5a: skip (--no-verify-attestation) + valid SHA-256 -> succeeds without calling gh
GH_SKIP="${BIN_SHIMS}/skip"
OUT5A="${TMP_ROOT}/out5a"
LOG5A="${TMP_ROOT}/log5a.txt"
make_gh_shim "$GH_SKIP" "invalid"
if ! PATH="${GH_SKIP}:${PATH}" \
    VELOCERS_DOWNLOAD_BASE_URL="file://${DIST_DIR}" \
    sh "$INSTALL_SH" --version "$TAG" --lang en --no-verify-attestation --bin-dir "${OUT5A}/bin" --data-dir "${OUT5A}/data" >"$LOG5A" 2>&1; then
    cat "$LOG5A" >&2
    fail "skip + valid SHA-256 should succeed"
fi
test ! -e "${GH_SKIP}/gh.calls" || fail "skip mode should not invoke gh attestation verify"
test -x "${OUT5A}/bin/velocers" || fail "skip mode did not install binary"
pass "skip + valid SHA-256 succeeds without invoking gh"

# Case 5b: skip (--no-verify-attestation) + tampered SHA-256 -> fails hard
OUT5B="${TMP_ROOT}/out5b"
LOG5B="${TMP_ROOT}/log5b.txt"
if PATH="${GH_OK}:${PATH}" \
    VELOCERS_DOWNLOAD_BASE_URL="file://${BAD_DIST}" \
    sh "$INSTALL_SH" --version "$TAG" --lang en --no-verify-attestation --bin-dir "${OUT5B}/bin" --data-dir "${OUT5B}/data" >"$LOG5B" 2>&1; then
    cat "$LOG5B" >&2
    fail "skip + tampered SHA-256 must fail"
fi
grep -qi "SHA-256 checksum mismatch" "$LOG5B" || {
    cat "$LOG5B" >&2
    fail "skip + tampered SHA-256 did not report mismatch"
}
test ! -e "${OUT5B}/bin/velocers" || fail "skip + tampered SHA-256 should not install binary"
pass "skip + tampered SHA-256 fails hard"

printf 'All install.sh attestation tests passed (6/6).\n'
