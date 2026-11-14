# Behavioral spec: Batch entrypoint

Audience: AI agents (Claude). Precision over narrative.

Cross-references: provider behavior and events → `provider-contract.md`. Env defaults → `configuration.md`. Result CR publishing → `publish_results/` in `how/project-structure.md`. Product trace content → `data-collection.md`.

The sandbox runs as a one-shot batch process (OLS-3066). There is **no HTTP server** — no FastAPI routes, no `/health` or `/ready` probes, no inbound connections.

## Behavioral Rules

### Integration and lifecycle

1. **Operator integration boundary.** The operator mounts a ConfigMap at `/input/` and starts the sandbox container. The process reads files, runs the LLM agent, publishes a Result CR, and exits. The sandbox does not interpret workflow phase names — the operator carries step semantics via input files and `context`.

2. **No HTTP server.** The sandbox MUST NOT start a FastAPI/HTTP server. The process reads files, runs the agent, writes results, and exits.

3. **Process entry.** The container runs `python -m lightspeed_agentic.batch` (via `catatonit` as PID 1). See `configuration.md` rule 14.

### Input files (`/input/`)

4. **Required files.** The operator mounts a read-only ConfigMap at `/input/` with keys mapped to files:
   - `/input/query` — step input text (must not embed role/system instructions after OLS-3491)
   - `/input/output-schema` — JSON schema for structured agent output
   - `/input/context` — JSON object (`targetNamespaces`, `previousAttempts`, `approvedOption`, `executionResult`, …)
   - `/input/result-template` — pre-filled Result CR JSON (`apiVersion`, `kind`, `metadata`, `spec`); sandbox fills `status` only

5. **Optional system prompt.** `/input/system-prompt` — step system instructions. When the file is **absent** or empty, the sandbox uses the fixed default persona (`"You are an AI agent."`). Absence of this file is valid and MUST NOT be treated as an input-read failure (contrast rule 15).

6. **Input read failures.** When a required file cannot be read or JSON is invalid, the sandbox MUST treat this as a sandbox failure (rule 23).

### Agent execution

7. **Provider startup.** The batch entrypoint calls `resolve_model_family()` once and passes its result to `resolve_model_route(model_family=...)`. Family resolution rejects unsupported Vertex model families, including `openai`, with `ValueError` before routing, readiness, MCP discovery, or provider creation. Routing returns `model_route` directly for Anthropic, Vertex/Google, native/custom OpenAI, and Azure without constructing model clients. Reasoning and MCP configuration are parsed before OTLP export or readiness I/O, then `run_readiness_checks(model_family, model_route)` (see `health-probes.md`) validates the same family's credentials and required route parameters. After tracer initialization and MCP admission, batch constructs `DeepAgentsProvider(model_route)` directly and uses `model_route.model` for every migrated route, including Azure's two auth modes; the legacy SDK-name dispatch, model-resolution helpers, and credential handoff have been removed. [PLANNED: OLS-3743] It also validates required `LIGHTSPEED_AGENT_TIMEOUT_SECONDS` and `LIGHTSPEED_AGENT_MAX_TURNS` before invoking the provider. When readiness or required configuration checks fail, the sandbox MUST fail before invoking the LLM (sandbox failure path, rule 23). Provider selection cannot change mid-process.

8. **Agent query.** `batch._batch()` formats the context prefix before opening the invocation span or constructing a model; a `ContextFormatError` produces a failure Result. For valid context, it passes the effective prompt, system prompt, output schema, skills directory, MCP servers, and reasoning config to `AgentExecutor.batch_query()` through `ProviderQueryOptions`. Tool execution (kubectl, oc) is unchanged — delegated to provider SDKs.

9. **[PLANNED: OLS-3743] Agent timeout.** `LIGHTSPEED_AGENT_TIMEOUT_SECONDS` is a required positive integer supplied by the operator. It limits the complete `AgentExecutor.batch_query()` invocation, including model calls, tools, MCP calls, and processing across turns; it is not an individual LLM request timeout. `batch._batch()` computes one monotonic deadline, passes it as `ProviderQueryOptions.deadline`, and uses the remaining budget for its outer `asyncio.wait_for()`; the core uses the same deadline for cooperative execution and inspection. Missing, zero, negative, or malformed values are sandbox configuration failures (rule 23). On timeout, `observe_batch()` maps the error to `success=false` with an actionable summary and a structured timeout classification for Result publishing; the publisher MUST NOT infer timeout from summary text. `LIGHTSPEED_TIMEOUT_MS` and its sandbox-owned 300-second default are removed.

10. **Tool surface.** DeepAgents owns its native built-in tools; there is no enforced sandbox built-in-tool allowlist or input-file override. MCP tool exposure remains restricted by canonical admission (see `provider-contract.md`).

### Context prefix formatting

When `context` is non-empty, `format_context_prefix()` prepends a block to `query` before the provider call:

12. **Envelope.** Block starts with `[context]` and ends with `[/context]`, separated from query by newlines.

13. **`targetNamespaces`.** When present and non-empty, include a comma-separated namespace list.

14. **`attempt`.** When present, include `Attempt: {n} of max` (literal `of max`; max not injected).

15. **`previousAttempts`.** When present and non-empty, list each attempt with optional `failureReason`.

16. **`approvedOption`.** When present, include title, diagnosis root cause, remediation plan description, reversible flag, and optional actions (command, type, description) within approved-remediation banners. When `approvedOption` or other expanded fields are present but malformed, `format_context_prefix()` MUST fail with a clear `Invalid context: …` message; `batch._batch()` publishes `success=false` with that summary (agent failure path, rule 22) and MUST NOT invoke the LLM.

### Step-limit recovery (OLS-4998)

If LangGraph reaches its step limit and one finalization call produces schema-valid output, publish the result under the normal outcome rules. Reaching the limit alone does not fail the run. Add `ResultMayBeIncomplete=True` with reason `StepLimitReached` to the Result CR's existing `status.conditions`; do not change the model output schema or CRD. If recovery is unavailable or fails, preserve the original step-limit failure. Console rendering of the advisory is a separate follow-up.

### Agent output shaping

The `finish()` callback yielded by `observe_batch()` maps the terminal event or execution error to the batch `AgentResult`:

17. **Structured JSON.** When final `result` text parses as a JSON object, `success` defaults to true when absent; `summary` defaults to raw text when absent; remaining keys are merged into the agent output dict.

18. **Text fallback.** Non-object JSON or parse failure → `success=true`, `summary` = full result text.

19. **Agent errors.** Provider exceptions → `success=false`, summary prefixed with agent-error label. Exceptions escaping SDK tool handlers are normalized to payload-free `ToolExecutionError`: summary `Agent error: tool execution failed.`, developer diagnostics limited to tool name and original exception class without exception objects or traceback. MCP client-construction and admitted-tool reload exceptions similarly normalize to payload-free `MCPInitializationError`: summary `Agent error: MCP initialization failed.`, with only affected server name(s) and exception class in developer diagnostics. Duplicate admitted MCP tool names normalize to `MCPToolNameCollisionError`: summary `Agent error: MCP tool name collision.`, with only the original/current server names, tool name, and fixed reason `duplicate_tool_name` in diagnostics, without exception objects or traceback. These remain operational failures published through the normal Result/exit-0 path, not `ToolResultSafetyInspectionFailed` termination. Cancellation propagates unchanged. Other provider/internal exceptions retain existing diagnostics.

20. **Empty result.** No non-empty final `result` text → `success=false`, fixed empty-response summary.

### Result CR publishing

21. **Success path.** On sandbox success (agent completed, including agent failure), the sandbox MUST:
   - (a) merge agent structured output into Result CR `status` fields per step kind (`publish_results/status.py`),
   - (a₁) populate `status.tokenUsage` on the Result CR with `inputTokens` and `outputTokens` from the provider's terminal `result` event, or from the invocation's observed usage when the run ends in a timeout or error before a terminal event (see `provider-contract.md` rule 7a). A count that was never reported MUST be omitted, never written as 0; when no model call reported usage, omit `status.tokenUsage` entirely so the operator's completeness observation reports the omission (operator `sandbox-execution.md` rule 43.2a) instead of trusting a substituted zero. Counters are required on a successful Result CR only in the sense that a success always made a model call whose usage is therefore reported; a provider that cannot report usage leaves them absent. The operator reads this field during result processing for run-level aggregation (see operator `sandbox-execution.md` rule 43.1 and `crd-api.md` rule 6e).
   - (a₂) also populate the optional `tokenUsage` fields `reasoningTokens`, `toolTokens`, `peakInputTokens` and `model` from the terminal `result` event, or from observed usage when a failure prevents a terminal event or the stream ends without a `ResultEvent` (`provider-contract.md` rule 7a). Counts that are `None` — partial coverage, no main-agent call to derive an estimate from, missing reasoning needed for tool attribution, a negative tool-attribution delta, or reasoning the provider cannot surface — MUST be omitted, not written as 0; `model` is omitted when empty. Before publishing, clamp so that `reasoningTokens <= outputTokens`, `toolTokens <= inputTokens` and `peakInputTokens <= inputTokens`, each against the total it is derived from only when that total is present. Every failure path that publishes a Result CR — timeout, tool, MCP, and generic provider/internal failures — MUST forward the usage observed up to the failure instead of substituting zeros; when nothing was observed such a CR carries no `tokenUsage`. A measured zero (no tool-result growth between main calls, or a provider-reported 0) is a real value and IS published. A tool-result safety termination publishes no Result CR (rule 23b); its observed usage appears only in per-turn developer logs and completed spans.
   - (b) set `status.conditions` with `Started=True` and `Completed=True` (`Started.lastTransitionTime` = wall clock before context formatting and agent invocation; `Completed` = after agent returns),
   - (c) create the CR from `result-template` (metadata + spec) via the Kubernetes API,
   - (d) update the CR `status` subresource via the Kubernetes API,
   - (e) exit 0.

21b. [DONE: OLS-3465] **RBAC entry normalization at publish**: Before writing `AnalysisResult` status, the sandbox MUST drop any `RemediationOption` RBAC rule that fails the CRD constraints on a rule: `apiGroups`, `resources`, or `verbs` missing, empty, containing empty-string, non-string, or over-length items, or exceeding the CRD's `MaxItems` (`resources`/`verbs` items have `MinLength=1`; `apiGroups: [""]` is the valid core group and MUST be kept; item `MaxLength` is 253 for `apiGroups`/`resources` and 63 for `verbs`; `MaxItems` is 20 for `apiGroups`/`resources`, 10 for `verbs`), `justification` missing, empty, or an empty string (`MinLength=1`), `namespace` present but not a string or not a valid RFC 1123 DNS label (`MaxLength=63`), or `resourceNames` present but not a list of at most 50 non-empty strings of at most 253 characters. Values that `_strip_empty_values` deletes before the patch (empty strings, lists, or objects on optional fields, e.g. `namespace: ""`, `resourceNames: []`) are treated as omitted and stay valid. The predicate lives in `publish_results/rbac_rules.py` and MUST match the CRD constraints exactly, and any violation drops the whole rule — the sandbox MUST NOT truncate list items or `namespace` to force a rule through, since truncating a permission-bearing name silently changes what the rule grants (only `justification`, which is prose, is truncated, in `status.py`). A `rbac` value that is neither a JSON object nor a strippable-empty (deleted by `_strip_empty_values`), or a scope value that is neither a list nor a strippable-empty, MUST be dropped with a warning log — it cannot contain valid rules and would fail the CRD's type validation. A `namespaceScoped`/`clusterScoped` list MUST NOT exceed the CRD's `MaxItems=50`: an over-limit scope is a structural violation — the step MUST fail with a `failureReason` naming the option, scope, and limit, and the over-limit scope MUST be removed from the published status so the failure status patch itself stays CRD-valid. Overflow rules MUST NOT be silently truncated or dropped while the step otherwise succeeds, because removing valid rules changes the permission set the analysis describes. A drift test (`tests/unit/sandbox/batch/test_rbac_crd_drift.py`) derives boundary cases from a vendored copy of the operator CRD's `rbac` schema (`tests/unit/sandbox/batch/fixtures/analysisresult_rbac_schema.yaml`) and MUST stay passing; a change to the operator CRD requires refreshing that fixture so the predicate and the CRD cannot drift apart silently. If a `namespaceScoped` or `clusterScoped` list becomes empty after rule dropping, it MUST be removed; if the `rbac` object retains no properties, it MUST be removed (the CRD requires `MinProperties=1`). Dropping is silent salvage with a warning log — the option remains valid and the step MUST NOT fail — unlike structural option violations such as diagnosis/remediationPlan pairing problems, which fail the step. This tolerates LLM hedging (speculative rules with empty arrays or empty justifications) by dropping the hedged rules, so a single invalid RBAC rule cannot cause the API server to reject the entire `AnalysisResult` (see operator `crd-api.md` rule 36a). Prompt-side mitigation — instructing the shaping pass never to fabricate placeholder entries — is owned by the shared core (`lightspeed-agent-base`, unified-execution-core spec).
22. **Agent failure path.** When agent output has `success=false` or rule 19–20 applies, the sandbox MUST still publish the Result CR with `status.failureReason` set from the agent summary and **exit 0**. Generic agent failures use `Completed=True` with `reason=Failed`. [PLANNED: OLS-3743] The timeout path defined by rule 9 instead uses `Completed=True` with `reason=AgentTimeout`. Exit 0 means the **sandbox process** completed its job (read input, ran agent, published Result CR); it does **not** mean the agent step succeeded.

    The operator treats `PodSucceeded` (exit 0) as the signal to read the Result CR, then validates `status.failureReason` and the `Completed` reason. It maps `AgentTimeout` to the distinct terminal step reason `AgentTimeout`; other failures map to `AgentFailed`. See operator `sandbox-execution.md` rules 8 and 40b. Exit non-zero on this path would make `PodFailed`; the operator would use the termination log / exit code (rule 43e) and would **not** consume `failureReason` from the Result CR.

23. **Sandbox failure path.** When input cannot be read, readiness checks fail, Kubernetes create/update fails, or any other infrastructure error occurs, the sandbox MUST write a human-readable message to `/dev/termination-log` (max 4096 bytes) and exit non-zero. The operator reads `pod.status.containerStatuses[].state.terminated.message` — **no Result CR is published** on this path (contrast rules 21–22).

23a. [PLANNED: OLS-3928] Tool-result safety failure handling MUST conform to `openshift/ols/.ai/spec/what/tool-result-inspection.md` and follow the sandbox failure path.

23b. The sandbox MUST write exactly `ToolResultSafetyInspectionFailed` to `/dev/termination-log`, exit nonzero, and publish no Result CR.

24. **Kubernetes API (not `oc`).** Publishing uses the `kubernetes` Python client (`CustomObjectsApi`): `create_namespaced_custom_object` for create (HTTP 409 AlreadyExists tolerated for idempotent retry), then `replace_namespaced_custom_object_status` for status. In a Kubernetes pod (`KUBERNETES_SERVICE_HOST` set), authentication MUST use in-cluster config only; if that fails, the sandbox MUST fail publish (sandbox failure path, rule 23) and MUST NOT fall back to a local kubeconfig file. Outside a cluster (local dev), `kubeconfig` MAY be used when in-cluster config is unavailable. The sandbox MUST NOT shell out to `oc` for Result CR lifecycle.

25. **RBAC.** The sandbox ServiceAccount MUST have `create` and `update` (with `status` subresource) on `AnalysisResult`, `ExecutionResult`, `VerificationResult`, and `EscalationResult` in the AgenticRun namespace.

### Observability

26. **Tracing.** When `LIGHTSPEED_AUDIT_ENABLED=true` or `OTEL_EXPORTER_OTLP_ENDPOINT` is set, `batch.main()` calls `init_tracer()` / `shutdown_tracer()` around the agent run. When both are absent, OTEL providers are not initialized (no exporters, no `LoggingHandler`). `LIGHTSPEED_AGENTICRUN_UID` and `LIGHTSPEED_AGENTICRUN_STEP` stamp spans and bridged OTLP logs when OTEL is active (see `audit-logging.md`). When the operator sets W3C `TRACEPARENT` on the pod, `batch.main()` passes it to `observe_batch()` so the `invoke_agent` span is a child of the operator phase span. When `TRACEPARENT` is unset, the sandbox generates a new trace ID (graceful degradation).

27. **Metrics.** Prometheus histograms (`metrics.py`) are recorded in-process by `observe_batch()` for unit-test verification. The batch entrypoint MUST NOT expose `/metrics` and MUST NOT push or export histograms at shutdown (one-shot pods; use OTLP traces for operational token/duration signals — see `audit-logging.md` rule 19).

### Agentic Trace Profile

28. **Agentic trace profile.** When tracing is already active, `observe_batch()` records an INTERNAL `invoke_agent` child span with `gen_ai.operation.name="invoke_agent"` and the configured `gen_ai.request.model`. It stores the effective post-context prompt in `gen_ai.input.messages`, the supplied system prompt in `gen_ai.system_instructions`, and sets `gen_ai.output.type="json"` iff `output_schema is not None`. On an observed `ResultEvent`, it records the exact `event.text` in `gen_ai.output.messages` before parsing or shaping; preserve empty text and omit the attribute when no `ResultEvent` arrives. The root does not claim a provider or response model; existing `ResultEvent` usage remains aggregate, with `gen_ai.usage.reasoning.output_tokens` recorded only when nonzero. Full attributes are independent of audit/content flags once the span is recording. See `data-collection.md` for JSON shapes, tool matching, root errors, and sandbox-owned canonical provider-generation spans; `audit-logging.md` for unchanged runtime, exporter, and legacy log/event gates. Canonical `invoke_agent` is a child of the received context, and each accepted provider-generation and local `execute_tool` span is a direct child of it. The stdout and OTLP trace exporters exclude only spans whose instrumentation scope name is exactly `gcp.vertex.agent`, leaving canonical parentage intact and native Google SDK span processing/log correlation/gates and other scopes unchanged.

## Configuration Surface

| Mechanism | Purpose |
|-----------|---------|
| `LIGHTSPEED_AGENT_TIMEOUT_SECONDS` | [PLANNED: OLS-3743] Required whole-agent invocation timeout resolved by the operator |
| `LIGHTSPEED_AGENT_MAX_TURNS` | [PLANNED: OLS-3743] Required provider iteration cap resolved by the operator |
| `LIGHTSPEED_SKILLS_DIR` | Skills root and provider `cwd` (default `/app/skills`) |
| `resolve_model_family()` | SDK env/credential mapping and readiness requirements, resolved once per run |
| `resolve_model_route(model_family=...)` | Typed DeepAgents route and authoritative model for all supported providers; unsupported Vertex families fail during family resolution |
| Input files under `/input/` | Query, schema, context, template, optional system prompt |

## Constraints

- Model id, provider id, agent timeout, and maximum turns are not in input files; they are fixed or env-driven per `configuration.md`. Built-in tools follow the SDK surface; MCP tools follow admission.
- Provider streaming is internal only; no streaming to an HTTP client.

## Planned Changes

- Operator may later pass `llm` and `allowedTools` via input or env. [PLANNED: OLS-3033]
- `system-prompt` file as sole system-instructions carrier. [PLANNED: OLS-3491]
- [PLANNED: OLS-3743] Replace `LIGHTSPEED_TIMEOUT_MS` with required operator-resolved agent timeout and max-turn limits; publish cooperative timeouts with the distinct `AgentTimeout` reason.
- [PLANNED: OLS-3928] Treat DeepAgents tool-result inspection failure as a controlled sandbox failure without a Result CR.

## Verification

Harness scope: [e2e-testing.md](e2e-testing.md). Live batch BDD creates Jobs against
`SANDBOX_IMAGE`, reads Result CR status, and enriches from pod logs when the CR
status is generic (see `batch_log_contract.py`).

| Artifact | Rules exercised | Notes |
|----------|-----------------|-------|
| [test_batch_input.py](../../../tests/test_batch_input.py) | 4–6 | Required/optional `/input` files |
| [test_batch.py](../../../tests/test_batch.py) | 2, 7, 9, 15, 21–23 | Single family resolution across all hosting/family paths, route/provider/model propagation, required execution-limit parsing, timeout Result publication, and readiness fail-fast (mocked) |
| [test_batch_safety.py](../../../tests/test_batch_safety.py) | 23a–23b | Actual inspection → DeepAgents → runner → batch failure path for malicious output and exhausted classifier retries; exit 1, safe termination file, no Result publication or sensitive developer-log content (offline scripted models) |
| [test_run_agent.py](../../../tests/test_run_agent.py) | 8–21 | Agent query, context prefix, timeout classification, max-turn forwarding, extended usage propagation, and observed usage on failure paths |
| [test_deepagents_token_usage.py](../../../tests/test_deepagents_token_usage.py) | 21 (a₁)(a₂) | Invocation usage collection, reasoning completeness, tool/peak derivation, and published model fallback |
| [test_tool_execution_errors.py](../../../tests/test_tool_execution_errors.py) | 19 | Real main/subagent SDK tool failures produce safe operational summaries and logs; real batch/status assembly publishes a payload-free failed Result through a recording Kubernetes client |
| [test_mcp_initialization_errors.py](../../../tests/test_mcp_initialization_errors.py) | 19 | Admitted MCP setup/reload failures keep remote error bodies and credentials out of developer logs and failed Result status; inspection on/off and cancellation covered |
| [test_mcp_tool_collisions.py](../../../tests/test_mcp_tool_collisions.py) | 19 | Ambiguous admitted MCP tool names fail with safe operational summaries and logs before model/tool execution; unique tools and filtering of unadmitted reload entries remain intact |
| [test_ready.py](../../../tests/test_ready.py) | 7 | R1 readiness checks (`health-probes.md`) |
| [test_publish_results_publish.py](../../../tests/test_publish_results_publish.py) | 21, 24 | K8s create + status replace |
| [test_publish_results_status.py](../../../tests/test_publish_results_status.py) | 21 | Status assembly from agent output, including omission of unreported counters, measured zeros, and clamps |
| [test_model_router.py](../../../tests/test_model_router.py) | 7 | Model precedence and unsupported Vertex/OpenAI rejection during family resolution |
| Live batch BDD | 4–23 (semantic) | [e2e-testing.md](e2e-testing.md) Verification map — context echo, structured output, skills, analysis output, MCP, reasoning, OTEL. The extended `status.tokenUsage` fields are not yet verified live (OLS-4921 had no cluster access); offline coverage is in the rows above |

Offline analysis schema helpers: [test_analysis_schemas.py](../../../tests/test_analysis_schemas.py),
[test_analysis_tokens.py](../../../tests/test_analysis_tokens.py).
