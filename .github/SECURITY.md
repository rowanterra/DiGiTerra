# Security

## Reporting a vulnerability

Please report a suspected vulnerability by email to the maintainer listed in `CITATION.cff`, not in a public issue. A useful report names the version or commit, the configuration, and the smallest input that shows the problem. Reports about the desktop application, a hosted installation, or a dependency are all in scope.

## Supported versions

Fixes are made on `main` and released from `main`. Earlier releases do not receive fixes.

## Security model

DiGiTerra runs on a desktop computer or on a server that an operator controls. `DIGITERRA_PROFILE` selects one of two sets of controls.

- `desktop` (the default) has no sign-in, CSRF token, or rate limit, because the only user is the person at the computer.
- `server` requires all three. The user name comes from a trusted proxy header. Uploads are size-checked before parsing, data checks run before a model is fit, and a model bundle that is unsigned, altered, or signed by another installation is refused.

The `server` profile runs upload parsing in a child process with a memory limit set through `RLIMIT_AS`. Linux and the BSDs enforce that limit, and macOS and Windows do not, so the `server` profile refuses uploads on macOS and Windows.

DiGiTerra has no account system. Session data is stored under the session cookie of a browser, and the cookie is bound to the proxy identity where authentication is required. Two browsers with one proxy identity have separate sessions. A deployment for untrusted users needs per-person accounts first.

`docs/SECURITY_REVIEW.md` describes each control and lists the open items. `docs/CONFIGURATION.md` lists the environment variables, and `tests/unit/test_docs.py` fails when the code reads a `DIGITERRA_*` variable that neither file names.

## Dependencies

`requirements.txt` pins the runtime versions, and `docs/THIRD_PARTY_NOTICES.md` lists each package with its license. CI runs `pip-audit` on `requirements.txt` and `npm audit --omit=dev`. The page has no runtime JavaScript dependency. `python scripts/check_requirements.py` lists any pinned package that fails to import.
