set shell := ["sh", "-cu"]

target_lin := "x86_64-unknown-linux-gnu"
target_win := "x86_64-pc-windows-gnu"
target_mac := "aarch64-apple-darwin"

host_os := os()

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
    else \
        RUSTC_BOOTSTRAP=1 cargo zigbuild --target {{ target_mac }} -Z build-std=std,panic_abort; \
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

check-mac:
    @if [ "{{ host_os }}" = "macos" ]; then \
        cargo check --all-targets; \
    else \
        RUSTC_BOOTSTRAP=1 cargo zigbuild --target {{ target_mac }} -Z build-std=std,panic_abort --all-targets; \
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

clippy-mac:
    @if [ "{{ host_os }}" = "macos" ]; then \
        cargo clippy --all-targets --all-features --workspace -- {{ clippy_flags }}; \
    else \
        RUSTC_BOOTSTRAP=1 RUSTC_WORKSPACE_WRAPPER=clippy-driver RUSTFLAGS="{{ clippy_flags }}" \
        cargo zigbuild --target {{ target_mac }} -Z build-std=std,panic_abort --all-targets --all-features --workspace; \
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

test-mac:
    @if [ "{{ host_os }}" = "macos" ]; then \
        cargo test --all-targets --all-features --workspace; \
    else \
        RUSTC_BOOTSTRAP=1 cargo zigbuild --tests --target {{ target_mac }} -Z build-std=std,panic_abort --all-features --workspace; \
    fi
