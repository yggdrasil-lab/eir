# Eir

Health, biometrics, and wearable telemetry stack for the Yggdrasil homelab ecosystem. Ingests Withings and Apple Health metrics into PostgreSQL and exposes REST and MCP endpoints on the Gaia Docker Swarm.

## Services

| Service | Image / Build | Port / Ingress | Purpose |
| :--- | :--- | :--- | :--- |
| `eir-api` | `./api` (`eir-api`) | `8000` (`aether-net`), `https://eir.${DOMAIN_NAME}/integrations` & `/mcp` | FastAPI telemetry ingestion, biometrics/feedback API, Kratos workout sync, and MCP server |
| `eir-db` | `postgres:16-alpine` | `5432` (internal `aether-net`) | PostgreSQL time-series store for biometrics, health samples, OAuth tokens, and feedback |

## Prerequisites

- External Docker Swarm overlay network `aether-net` and Swarm secret `eir_mcp_token`.
- Reachable `kratos-api:8000` on `aether-net` for workout reconciliation.

## Quick Deploy & Test

- **Deploy**: Automated via `.github/workflows/deploy.yml` on push to `main` (deploys Swarm stack `eir` from `docker-compose.yml`).
- **CI Tests**: `.github/workflows/test.yml` builds `./api` and runs `python -m tests -v` inside the test container.
- **Host Runner**: `python3 .agents/plugins/court-of-odin/skills/forge-pr-workflow/scripts/run_eir_unit_tests.py`

## Documentation

- Canonical Stack Reference: [Areas/90-Infrastructure/Eir/Eir Stack.md](../../second-brain/Areas/90-Infrastructure/Eir/Eir%20Stack.md)
