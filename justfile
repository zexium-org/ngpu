set shell := ["sh", "-cu"]

target_lin := "x86_64-unknown-linux-gnu"
target_win := "x86_64-pc-windows-gnu"
target_mac := "aarch64-apple-darwin"

host_os := os()

# pacman管理のRust用（build-std + zig cc）
mac_env := if host_os != "macos" { "RUSTC_BOOTSTRAP=1 CC_aarch64_apple_darwin='zig cc -target aarch64-macos' CXX_aarch64_apple_darwin='zig c++ -target aarch64-macos' AR_aarch64_apple_darwin='zig ar'" } else { "" }

# 非ネイティブ macOS の check / clippy は C コンパイラを実行しない（ビルドスクリプトが要求する .o / .a は空ファイルで代替）。
# check はリンクも C 成果物の参照もしないため、Objective-C ヘッダ（macOS SDK）が不要になる。
mac_stub_dir := justfile_directory() + "/target/mac-stub"

mac_stub_env := if host_os != "macos" { "RUSTC_BOOTSTRAP=1 CC_aarch64_apple_darwin=" + mac_stub_dir + "/cc CXX_aarch64_apple_darwin=" + mac_stub_dir + "/cc AR_aarch64_apple_darwin=" + mac_stub_dir + "/ar" } else { "" }

mac_build_std := if host_os != "macos" { "-Z build-std=std,panic_abort" } else { "" }

clippy_flags := "\
  -W clippy::all \
  -W clippy::pedantic \
  -W clippy::nursery \
  -W clippy::cargo \
  -W clippy::unwrap_used \
  -W clippy::expect_used \
  -W clippy::panic \
  -W clippy::todo \
  -W clippy::unimplemented \
  -W clippy::allow_attributes \
  -W clippy::string_slice \
  -W clippy::unreachable \
  -W clippy::indexing_slicing \
  -D warnings"

default:
    @just --list

# just build

build: build-lin build-win build-mac

build-lin:
    @if [ "{{ host_os }}" = "linux" ]; then \
        cargo build; \
    else \
        RUSTC_BOOTSTRAP=1 cargo zigbuild --target {{ target_lin }} -Z build-std=std,panic_abort; \
    fi

build-win:
    @if [ "{{ host_os }}" = "windows" ]; then \
        cargo build; \
    else \
        RUSTC_BOOTSTRAP=1 cargo zigbuild --target {{ target_win }} -Z build-std=std,panic_abort; \
    fi

build-mac:
    @if [ "{{ host_os }}" = "macos" ]; then \
        cargo build; \
    elif [ -n "${SDKROOT:-}" ]; then \
        RUSTC_BOOTSTRAP=1 cargo zigbuild --target {{ target_mac }} -Z build-std=std,panic_abort; \
    else \
        {{ mac_env }} cargo build --lib --target {{ target_mac }} {{ mac_build_std }}; \
    fi

# just check

check: check-lin check-win check-mac

check-lin:
    @if [ "{{ host_os }}" = "linux" ]; then \
        cargo check --all-targets; \
    else \
        RUSTC_BOOTSTRAP=1 cargo zigbuild --target {{ target_lin }} -Z build-std=std,panic_abort --all-targets; \
    fi

check-win:
    @if [ "{{ host_os }}" = "windows" ]; then \
        cargo check --all-targets; \
    else \
        RUSTC_BOOTSTRAP=1 cargo zigbuild --target {{ target_win }} -Z build-std=std,panic_abort --all-targets; \
    fi

check-mac: _mac-stubs
    @if [ "{{ host_os }}" = "macos" ]; then \
        cargo check --all-targets; \
    else \
        {{ mac_stub_env }} cargo check --all-targets --target {{ target_mac }} {{ mac_build_std }}; \
    fi

# just clippy

clippy: clippy-lin clippy-win clippy-mac

clippy-lin:
    @if [ "{{ host_os }}" = "linux" ]; then \
        cargo clippy --all-targets --all-features --workspace -- {{ clippy_flags }}; \
    else \
        RUSTC_BOOTSTRAP=1 RUSTC_WORKSPACE_WRAPPER=clippy-driver RUSTFLAGS="{{ clippy_flags }}" \
        cargo zigbuild --target {{ target_lin }} -Z build-std=std,panic_abort --all-targets --all-features --workspace; \
    fi

clippy-win:
    @if [ "{{ host_os }}" = "windows" ]; then \
        cargo clippy --all-targets --all-features --workspace -- {{ clippy_flags }}; \
    else \
        RUSTC_BOOTSTRAP=1 RUSTC_WORKSPACE_WRAPPER=clippy-driver RUSTFLAGS="{{ clippy_flags }}" \
        cargo zigbuild --target {{ target_win }} -Z build-std=std,panic_abort --all-targets --all-features --workspace; \
    fi

clippy-mac: _mac-stubs
    @if [ "{{ host_os }}" = "macos" ]; then \
        cargo clippy --all-targets --all-features --workspace -- {{ clippy_flags }}; \
    else \
        {{ mac_stub_env }} cargo clippy --all-targets --all-features --workspace --target {{ target_mac }} {{ mac_build_std }} -- {{ clippy_flags }}; \
    fi

# just test

test: test-lin test-win test-mac

test-lin:
    @if [ "{{ host_os }}" = "linux" ]; then \
        cargo test --all-targets --all-features --workspace; \
    else \
        RUSTC_BOOTSTRAP=1 cargo zigbuild --tests --target {{ target_lin }} -Z build-std=std,panic_abort --all-features --workspace; \
    fi

test-win:
    @if [ "{{ host_os }}" = "windows" ]; then \
        cargo test --all-targets --all-features --workspace; \
    else \
        RUSTC_BOOTSTRAP=1 cargo zigbuild --tests --target {{ target_win }} -Z build-std=std,panic_abort --all-features --workspace; \
    fi

test-mac: _mac-stubs
    @if [ "{{ host_os }}" = "macos" ]; then \
        cargo test --all-targets --all-features --workspace; \
    elif [ -n "${SDKROOT:-}" ]; then \
        RUSTC_BOOTSTRAP=1 cargo zigbuild --tests --target {{ target_mac }} -Z build-std=std,panic_abort --all-features --workspace; \
    else \
        {{ mac_stub_env }} cargo check --tests --all-features --workspace --target {{ target_mac }} {{ mac_build_std }}; \
    fi

# 非ネイティブ macOS の check 用スタブ（cc: -o の出力先に空ファイルを作る / ar: 空のアーカイブを作る）
[private]
_mac-stubs:
    #!/bin/sh
    set -eu
    [ "{{ host_os }}" != "macos" ] || exit 0
    mkdir -p "{{ mac_stub_dir }}"
    cat > "{{ mac_stub_dir }}/cc" <<'EOF'
    #!/bin/sh
    out=
    while [ $# -gt 0 ]; do
        if [ "$1" = "-o" ]; then out=${2:-}; shift; fi
        shift
    done
    if [ -n "$out" ]; then : > "$out"; fi
    EOF
    cat > "{{ mac_stub_dir }}/ar" <<'EOF'
    #!/bin/sh
    shift
    : > "$1"
    EOF
    chmod +x "{{ mac_stub_dir }}/cc" "{{ mac_stub_dir }}/ar"
