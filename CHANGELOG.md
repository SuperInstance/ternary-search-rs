# Changelog

## 0.2.0

The server now listens on this machine only, and a long query cannot crash a request.

- Listens on 127.0.0.1; any other `HOST` needs `SEARCH_TOKEN`. The permissive CORS layer is gone.
- A rejected query with multibyte characters no longer panics.
- Concept matching and cross pairs use cosine similarity.
- The concept boost no longer lowers negative scores.
- NaN and infinite values are refused.
- `--vectors` is required; the built-in file paths are gone.
- `/` and `/stats` report the package version.
