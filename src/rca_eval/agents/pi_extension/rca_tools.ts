import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

interface BridgeToolResult {
  output: string;
  success: boolean;
  error?: string | null;
  step?: number;
  latency_ms?: number;
}

function parseBoolEnv(value: string | undefined, fallback: boolean): boolean {
  if (value === undefined) return fallback;
  const norm = value.trim().toLowerCase();
  if (["1", "true", "yes", "on"].includes(norm)) return true;
  if (["0", "false", "no", "off"].includes(norm)) return false;
  return fallback;
}

function parseNumberEnv(value: string | undefined, fallback: number): number {
  if (value === undefined) return fallback;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

async function callToolboxBridge(
  bridgeUrl: string,
  toolName: string,
  params: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<{
  content: Array<{ type: "text"; text: string }>;
  details: Record<string, unknown>;
}> {
  const response = await fetch(`${bridgeUrl.replace(/\/$/, "")}/tool`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ name: toolName, arguments: params ?? {} }),
    signal,
  });

  if (!response.ok) {
    const body = await response.text();
    throw new Error(`RCA tool bridge HTTP ${response.status}: ${body}`);
  }

  const data = (await response.json()) as BridgeToolResult;
  return {
    content: [{ type: "text", text: String(data.output ?? "") }],
    details: {
      success: Boolean(data.success),
      error: data.error ?? null,
      step: data.step ?? null,
      latency_ms: data.latency_ms ?? null,
    },
  };
}

function readMessageText(msg: Record<string, unknown>): string {
  const c = msg.content;
  if (typeof c === "string") return c;
  if (Array.isArray(c)) {
    const parts: string[] = [];
    for (const part of c) {
      if (part && typeof part === "object" && (part as Record<string, unknown>).type === "text") {
        const txt = (part as Record<string, unknown>).text;
        if (typeof txt === "string") parts.push(txt);
      }
    }
    return parts.join("\n");
  }
  return "";
}

function writeMessageText(msg: Record<string, unknown>, text: string): Record<string, unknown> {
  const copy: Record<string, unknown> = { ...msg };
  if (typeof msg.content === "string" || msg.content == null) {
    copy.content = text;
  } else if (Array.isArray(msg.content)) {
    copy.content = [{ type: "text", text }];
  }
  return copy;
}

function messageCharLen(msg: Record<string, unknown>): number {
  let len = readMessageText(msg).length;
  if (Array.isArray(msg.tool_calls)) {
    len += JSON.stringify(msg.tool_calls).length;
  }
  return len;
}

function stripHistoricalReasoning(messages: unknown[]): Record<string, unknown>[] {
  return messages.map((m) => {
    if (!m || typeof m !== "object") return {};
    const copy: Record<string, unknown> = { ...(m as Record<string, unknown>) };
    delete copy.reasoning_content;
    delete copy.reasoning;
    delete copy.reasoning_text;
    return copy;
  });
}

function trimMessagesToCharBudget(
  messages: unknown[],
  maxContextChars = 22000,
  keepRecentMessages = 4,
  compressedToolChars = 260,
): Record<string, unknown>[] {
  const out: Record<string, unknown>[] = messages.map((m) =>
    m && typeof m === "object" ? { ...(m as Record<string, unknown>) } : {},
  );
  if (maxContextChars <= 0 || out.length === 0) return out;

  let total = out.reduce((acc, m) => acc + messageCharLen(m), 0);
  if (total <= maxContextChars) return out;

  const protectedTail = Math.max(0, out.length - keepRecentMessages);

  // Pass 1: compress older tool / executor observation messages
  for (let idx = 2; idx < protectedTail && total > maxContextChars; idx += 1) {
    const role = String(out[idx].role ?? "").toLowerCase();
    const content = readMessageText(out[idx]);
    const isObs = role === "tool" || content.startsWith("Executor observation:");
    if (isObs && content.length > compressedToolChars + 40) {
      const nextText = `${content.slice(0, compressedToolChars)}...[compressed]`;
      total -= content.length - nextText.length;
      out[idx] = writeMessageText(out[idx], nextText);
    }
  }

  // Pass 2: compress remaining middle messages if still above budget
  for (let idx = 2; idx < protectedTail && total > maxContextChars; idx += 1) {
    const content = readMessageText(out[idx]);
    if (content.length > 160) {
      const nextText = `${content.slice(0, 120)}...[compressed]`;
      total -= content.length - nextText.length;
      out[idx] = writeMessageText(out[idx], nextText);
    }
  }

  // Pass 3: last-resort compress recent tail tool outputs
  for (let idx = protectedTail; idx < out.length && total > maxContextChars; idx += 1) {
    const role = String(out[idx].role ?? "").toLowerCase();
    const content = readMessageText(out[idx]);
    if (role === "tool" && content.length > compressedToolChars + 40) {
      const nextText = `${content.slice(0, compressedToolChars)}...[compressed]`;
      total -= content.length - nextText.length;
      out[idx] = writeMessageText(out[idx], nextText);
    }
  }

  return out;
}

export default function (pi: ExtensionAPI) {
  const baseUrl = process.env.RCA_VLLM_BASE_URL || "http://127.0.0.1:8000/v1";
  const apiKey = process.env.RCA_VLLM_API_KEY || "EMPTY";
  const modelId = process.env.RCA_VLLM_MODEL || "student";
  const bridgeUrl = process.env.RCA_TOOL_BRIDGE_URL;
  if (!bridgeUrl) {
    throw new Error("RCA_TOOL_BRIDGE_URL environment variable is required.");
  }

  const maxSteps = Math.max(1, Math.floor(parseNumberEnv(process.env.RCA_MAX_STEPS, 12)));
  const temperature = parseNumberEnv(process.env.RCA_TEMPERATURE, 0.6);
  const seed = Math.floor(parseNumberEnv(process.env.RCA_SEED, 0));
  const maxTokens = Math.max(1, Math.floor(parseNumberEnv(process.env.RCA_MAX_TOKENS, 1024)));
  const contextWindow = Math.max(
    2048,
    Math.floor(parseNumberEnv(process.env.RCA_CONTEXT_WINDOW, 16384)),
  );
  const maxContextChars = Math.max(
    0,
    Math.floor(parseNumberEnv(process.env.RCA_MAX_CONTEXT_CHARS, 22000)),
  );
  const enableThinking = parseBoolEnv(process.env.RCA_ENABLE_THINKING, false);

  pi.registerProvider("rca-vllm", {
    baseUrl,
    apiKey,
    api: "openai-completions",
    models: [
      {
        id: modelId,
        name: modelId,
        reasoning: enableThinking,
        input: ["text"],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow,
        maxTokens,
        samplingParams: {
          temperature,
          seed,
          max_tokens: maxTokens,
        },
        compat: {
          supportsStore: false,
          supportsDeveloperRole: false,
          supportsReasoningEffort: false,
          supportsUsageInStreaming: true,
          maxTokensField: "max_tokens",
          requiresToolResultName: true,
          requiresNonNullAssistantContent: true,
          thinkingFormat: "qwen-chat-template",
        },
      },
    ],
  });

  pi.registerTool({
    name: "list_services",
    label: "List Services",
    description:
      "List all candidate services/components/pods/nodes in the system, " +
      "their hierarchy levels, and which telemetry modalities (metrics, logs, traces) " +
      "are available.",
    parameters: Type.Object({}),
    async execute(_toolCallId, params, signal) {
      return callToolboxBridge(bridgeUrl, "list_services", params as Record<string, unknown>, signal);
    },
  });

  pi.registerTool({
    name: "query_metrics",
    label: "Query Metrics",
    description:
      "Query KPI metric anomalies for a target component within a time window. " +
      "Returns top anomalous KPIs ranked by Z-score relative to baseline, including " +
      "mean, min, max, baseline mean/std, max Z-score, earliest onset timestamp, " +
      "and a compact downsampled time series.",
    parameters: Type.Object({
      component: Type.String({
        description: "Exact component/service/pod/node name from list_services.",
      }),
      start_time: Type.Optional(
        Type.String({
          description:
            "Optional start time (YYYY-MM-DD HH:MM:SS, HH:MM:SS, or Unix epoch). Defaults to incident window start.",
        }),
      ),
      end_time: Type.Optional(
        Type.String({
          description:
            "Optional end time (YYYY-MM-DD HH:MM:SS, HH:MM:SS, or Unix epoch). Defaults to incident window end.",
        }),
      ),
      kpi_filter: Type.Optional(
        Type.String({
          description: "Optional substring filter on KPI names (e.g. 'cpu', 'mem', 'latency', 'disk').",
        }),
      ),
    }),
    async execute(_toolCallId, params, signal) {
      return callToolboxBridge(bridgeUrl, "query_metrics", params as Record<string, unknown>, signal);
    },
  });

  pi.registerTool({
    name: "query_logs",
    label: "Query Logs",
    description:
      "Query error/warning log burst summary and representative log entries for a component. " +
      "Returns a structured modality_unavailable notice if the system does not collect logs.",
    parameters: Type.Object({
      component: Type.String({
        description: "Exact component/service/pod name from list_services.",
      }),
      start_time: Type.Optional(
        Type.String({
          description: "Optional start time; defaults to incident window start.",
        }),
      ),
      end_time: Type.Optional(
        Type.String({
          description: "Optional end time; defaults to incident window end.",
        }),
      ),
      keyword: Type.Optional(
        Type.String({
          description: "Optional case-insensitive substring keyword to filter log messages.",
        }),
      ),
      limit: Type.Optional(
        Type.Integer({
          description: "Maximum number of representative log lines to return (default 10, max 50).",
          default: 10,
        }),
      ),
    }),
    async execute(_toolCallId, params, signal) {
      return callToolboxBridge(bridgeUrl, "query_logs", params as Record<string, unknown>, signal);
    },
  });

  pi.registerTool({
    name: "query_traces",
    label: "Query Traces",
    description:
      "Query upstream and/or downstream distributed trace latency (p50/p95/max ms), " +
      "error rate, and earliest anomalous call hops involving a component.",
    parameters: Type.Object({
      component: Type.String({
        description: "Exact component/service name from list_services.",
      }),
      start_time: Type.Optional(
        Type.String({
          description: "Optional start time; defaults to incident window start.",
        }),
      ),
      end_time: Type.Optional(
        Type.String({
          description: "Optional end time; defaults to incident window end.",
        }),
      ),
      direction: Type.Optional(
        Type.Union(
          [Type.Literal("upstream"), Type.Literal("downstream"), Type.Literal("both")],
          {
            description:
              "Filter trace hops by upstream (callers -> component), downstream (component -> callees), or both.",
            default: "both",
          },
        ),
      ),
      only_anomalous: Type.Optional(
        Type.Boolean({
          description: "If true (default), prioritize edges with errors or elevated latency.",
          default: true,
        }),
      ),
    }),
    async execute(_toolCallId, params, signal) {
      return callToolboxBridge(bridgeUrl, "query_traces", params as Record<string, unknown>, signal);
    },
  });

  pi.registerTool({
    name: "get_topology",
    label: "Get Topology",
    description:
      "Retrieve service/pod/node deployment topology and call dependency edges. " +
      "Optionally filter to the 1-hop neighborhood of a specific component.",
    parameters: Type.Object({
      component: Type.Optional(
        Type.String({
          description: "Optional component name to return only its 1-hop neighbors and hierarchy.",
        }),
      ),
    }),
    async execute(_toolCallId, params, signal) {
      return callToolboxBridge(bridgeUrl, "get_topology", params as Record<string, unknown>, signal);
    },
  });

  let toolTurns = 0;
  let budgetForced = false;

  pi.on("turn_end", async (event) => {
    const hasToolResults = Array.isArray(event.toolResults) && event.toolResults.length > 0;
    if (!budgetForced && hasToolResults) {
      toolTurns += 1;
      if (toolTurns >= maxSteps) {
        budgetForced = true;
        pi.setActiveTools([]);
        return {
          entries: [
            ...event.entries,
            {
              type: "custom_message",
              customType: "rca-budget-forced",
              content:
                "Investigation budget reached. Do not call more tools. " +
                "Output your final JSON root-cause decision now based strictly on the gathered evidence.",
              display: false,
            },
          ],
          continue: true,
        };
      }
    }
    return undefined;
  });

  pi.on("tool_call", async () => {
    if (budgetForced) {
      return {
        block: true,
        reason:
          "Investigation budget reached. Do not call more tools. " +
          "Output your final JSON root-cause decision now.",
      };
    }
    return undefined;
  });

  pi.on("before_provider_request", (event) => {
    const payload = { ...(event.payload as Record<string, unknown>) };
    payload.temperature = temperature;
    payload.seed = seed;
    payload.max_tokens = maxTokens;
    delete payload.max_completion_tokens;
    delete payload.reasoning_effort;
    delete payload.store;
    payload.chat_template_kwargs = {
      enable_thinking: enableThinking,
      preserve_thinking: false,
    };
    if (Array.isArray(payload.messages)) {
      const cleaned = stripHistoricalReasoning(payload.messages);
      payload.messages =
        maxContextChars > 0 ? trimMessagesToCharBudget(cleaned, maxContextChars) : cleaned;
    }
    if (budgetForced) {
      delete payload.tools;
      delete payload.tool_choice;
    }
    return payload;
  });
}
