# Security & Privacy Policy

## Local-First Privacy Guarantee

- All personal dictionaries, app profiles, and learning logs are stored strictly locally in `~/Library/Application Support/Idiolect/` (`0600` SQLite permissions).
- Raw audio PCM buffers used for **Personal LoRA** calibration or post-edit capture are held briefly in memory only to extract anonymized `audio_tower` features and are immediately discarded — raw voice audio is never written to disk.
- Utterance history archiving is **off by default** (opt-in only).

## Reporting a Vulnerability

Please report security issues privately via [GitHub Security Advisories](https://github.com/CREE1116/idiolect/security/advisories/new) instead of opening a public issue.
