# Contributing to Idiolect

Thank you for your interest in contributing to **Idiolect (개인어)**!

## Development Setup

Requirements:
- macOS 15+ (Apple Silicon recommended)
- Xcode Command Line Tools (`swift` 6.0+)
- Rust toolchain (`cargo`)

```bash
# Run Rust core unit tests
cargo test --workspace

# Build release app bundle
./scripts/build_app.sh

# Run end-to-end Swift<->Rust self-test
./dist/Idiolect.app/Contents/MacOS/IdiolectApp --self-test
```

### Tip: Keep macOS Permissions Across Local Rebuilds

By default `./scripts/build_app.sh` signs ad-hoc (`-`), which resets macOS TCC permissions (Accessibility, Microphone, etc.) after each rebuild. To preserve permissions permanently on your Mac:

1. Open **Keychain Access** → **Certificate Assistant** → **Create a Certificate...**
2. Set **Name** to `Idiolect Dev`, **Identity Type** to `Self Signed Root`, **Certificate Type** to **Code Signing**, and click **Create**.
3. Re-run `./scripts/build_app.sh` — it automatically detects `"Idiolect Dev"` and signs with it (or pass `CODESIGN_IDENTITY="..."`). Never commit private keys or `.p12` files.

## Guidelines

1. **Zero external Rust crates**: Keep `crates/idiolect-core` dependency-free (`std` + system `libsqlite3`) for instant builds and minimal binary size.
2. **Local-first privacy**: Never upload user audio, transcripts, or personal dictionaries to third-party servers by default.
3. **Verify before opening a PR**: Ensure `cargo test --workspace`, `./scripts/build_app.sh`, and `--self-test` all pass locally.
