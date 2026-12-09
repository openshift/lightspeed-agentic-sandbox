# Project Structure

Package tree (authoritative for agents): see `AGENTS.md` Architecture section.
Do not maintain a duplicate path inventory here.

## Key Entry Points

| Entry point | How invoked |
|---|---|
| `lightspeed_agentic.batch` | Container CMD: `python -m lightspeed_agentic.batch` |
| `batch.main()` | Read `/input/`, run agent, publish Result CR, exit |
| `config.resolve_model_family()` | Resolve family, SDK env mapping, and credentials once per batch run |
| `providers.model_router.resolve_model_route(model_family=...)` | Reuse that family; return an Anthropic, Vertex/Google, native/custom OpenAI, or Azure model route without constructing clients; unsupported Vertex families are rejected earlier by `resolve_model_family()` |
| `run_readiness_checks(model_family, model_route)` | R1 credential env (+ file paths) and route parameters before LLM (`readiness.py`) |
| `providers.deepagents.DeepAgentsProvider(model_route)` | Construct the shared adapter directly with the resolved model route |
| `AgentExecutor.batch_query()` / `observe_batch()` | Shared agent execution and sandbox observability (`execution/run_agent.py`) |
| `publish_agent_result()` | Result CR create + status via Kubernetes API |
| `init_tracer` / `shutdown_tracer` | OTel TracerProvider setup/teardown in `batch.main()` |

## Naming Conventions

- **Package:** `lightspeed_agentic` under `src/` (hatchling src-layout).
- **Shared execution:** provider adapters, model routing, and the executor live in `lightspeed_agent_core`; see the [core architecture](https://github.com/openshift/lightspeed-agent-base/blob/main/ARCHITECTURE.md).
- **Batch / agent:** `batch.py` (entrypoint + input reading), `execution/run_agent.py` (context formatting, observability, and batch result mapping).
- **Publish results:** `publish_results/publish.py`, `publish_results/status.py`.
- **Observability modules:** `telemetry/logging.py` (logging), `metrics.py` (histograms), `tracing.py` (TracerProvider + traceparent parsing).
- **Config / MCP / readiness:** `config.py` maps `LIGHTSPEED_*` → SDK env; `mcp.py` parses `LIGHTSPEED_MCP_SERVERS`; `readiness.py` runs `run_readiness_checks()` at batch startup (see `health-probes.md`).
- **Test layout:** `tests/` mirrors source. `tests/e2e/` holds batch cluster BDD (feature files, `batch_runner.py`, `suite_setup.py`). Live provider coverage runs via `make e2e` (see [e2e-testing.md](../what/e2e-testing.md)).

## Dependency Organization

Sandbox pins the `lightspeed-agent-base` release sdist by HTTPS URL and hash.
The base package supplies the provider SDKs by default; `deepagents`, `openai`,
and `all` are compatibility extras. Sandbox declares its own Kubernetes,
telemetry runtime, and test dependencies. `tests/unit/sandbox/` covers the
host integration; the core unit suite lives in the core repository.
