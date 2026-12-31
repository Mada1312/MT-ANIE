# Security policy

MT-ANIE is under testing and development.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Contact the
maintainer privately through the repository owner's GitHub profile
(private vulnerability reporting if enabled on the repository, or a
direct message), with:

- a description of the issue and its impact,
- steps or a proof of concept to reproduce it,
- affected component (`mt-anie-core`, adapter contract, or server).

You should receive an acknowledgement within a few days. Fixes land in
a new release; there is no long-term support branch yet.

## Scope notes

- The adapter assumes the model child process is semi-trusted: it is
  bounded (queues, line size, deadlines, process-group kill) but it runs
  with the adapter's privileges. Do not point it at untrusted binaries.
- The JSON-lines server has no authentication or TLS; it is a local
  sidecar boundary (stdio), not a network service.
- Memory isolation is enforced by tenant/chat grants in the core, but
  the SQLite file itself is not encrypted at rest.
