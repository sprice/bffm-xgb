import { serve } from "@hono/node-server";
import { Hono } from "hono";
import { bodyLimit } from "hono/body-limit";
import { getMimeType } from "hono/utils/mime";
import { readFile } from "node:fs/promises";
import { extname, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";
import { getPredictor, isPredictorReady } from "./predictor.js";
import { isNavigationRequest } from "./route-guards.js";
import { isMiniIpip, reverseScore } from "./reverse-score.js";

export const app = new Hono();
const appRoot = resolve(import.meta.dirname, "..", "..");
const clientDistDir = resolve(appRoot, "dist", "client");
const isBuiltServer = import.meta.dirname.includes(`${sep}dist${sep}server`);

function resolveClientFile(pathname: string): string | null {
  const relativePath = pathname === "/" ? "index.html" : pathname.replace(/^\/+/, "");
  const resolvedPath = resolve(clientDistDir, relativePath);
  if (resolvedPath !== clientDistDir && !resolvedPath.startsWith(`${clientDistDir}${sep}`)) {
    return null;
  }
  return resolvedPath;
}

async function serveClientFile(pathname: string): Promise<Response | null> {
  const filePath = resolveClientFile(pathname);
  if (!filePath) return null;

  try {
    const body = await readFile(filePath);
    const mimeType = getMimeType(extname(filePath)) || "application/octet-stream";
    return new Response(body, {
      status: 200,
      headers: {
        "Content-Type": mimeType,
      },
    });
  } catch {
    return null;
  }
}

app.get("/api/health", async (c) => {
  if (!isPredictorReady()) return c.json({ status: "loading" });
  const predictor = await getPredictor();
  return c.json({ status: "ok", model: predictor.isImago ? "imago" : undefined });
});

app.post("/api/predict", bodyLimit({ maxSize: 4 * 1024 }), async (c) => {
  if (!isPredictorReady()) {
    return c.json({ error: "Model is still loading, please try again shortly" }, 503);
  }
  let body: { responses: Record<string, number> };
  try {
    body = await c.req.json();
  } catch {
    return c.json({ error: "Invalid JSON in request body" }, 400);
  }

  try {
    if (!body || typeof body !== "object" || Array.isArray(body)) {
      return c.json({ error: "Request body must be a JSON object" }, 400);
    }

    if (!body.responses || typeof body.responses !== "object" || Array.isArray(body.responses)) {
      return c.json({ error: "Missing 'responses' object in request body" }, 400);
    }

    const keys = Object.keys(body.responses);
    if (keys.length === 0) {
      return c.json({ error: "responses must not be empty" }, 400);
    }

    // Validate before subtraction can coerce strings or booleans to numbers.
    if (Object.values(body.responses).some(v => !Number.isInteger(v) || v < 1 || v > 5)) {
      return c.json({ error: "Responses must be integers from 1 to 5" }, 400);
    }
    const predictor = await getPredictor();
    // The predictor checks all keys against the 50 recognized features.
    if (predictor.isImago && keys.length !== 50 && !isMiniIpip(keys)) {
      return c.json({ error: "Supply the 20 Mini-IPIP answers or all 50 answers" }, 400);
    }
    const scored = reverseScore(body.responses);
    const results = await predictor.predict(scored);

    return c.json({ results });
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : "Unknown error";
    const isValidation =
      message.includes("Unrecognized item IDs") ||
      message.includes("Response values must be") ||
      message.includes("Expected Float32Array");
    if (!isValidation) {
      console.error("Prediction error:", err);
    }
    return c.json(
      { error: isValidation ? message : "Internal server error" },
      isValidation ? 400 : 500
    );
  }
});

// Analytics proxy – forward to Umami Cloud, passing Cloudflare geo headers
app.post("/a", bodyLimit({ maxSize: 4 * 1024 }), async (c) => {
  const umamiEndpoint = process.env.UMAMI_ENDPOINT;
  const websiteId = process.env.UMAMI_WEBSITE_ID;
  if (!umamiEndpoint || !websiteId) {
    return c.body(null, 204);
  }

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    "User-Agent": c.req.header("User-Agent") || "Mozilla/5.0",
  };

  // Forward client IP for geo lookup
  const ip =
    c.req.header("CF-Connecting-IP") ||
    c.req.header("X-Forwarded-For")?.split(",")[0]?.trim();
  if (ip) headers["X-Forwarded-For"] = ip;

  // Parse and validate the analytics payload
  let payload: unknown;
  try {
    payload = await c.req.json();
  } catch {
    return c.body(null, 400);
  }

  if (
    typeof payload !== "object" ||
    payload === null ||
    Array.isArray(payload)
  ) {
    return c.body(null, 400);
  }

  const p = payload as Record<string, unknown>;

  if (
    typeof p.type !== "string" ||
    (p.type !== "event" && p.type !== "identify" && p.type !== "performance")
  ) {
    return c.body(null, 400);
  }

  if (typeof p.payload !== "object" || p.payload === null || Array.isArray(p.payload)) {
    return c.body(null, 400);
  }

  const inner = p.payload as Record<string, unknown>;

  // Validate expected inner-payload fields
  if (typeof inner.hostname !== "string" || typeof inner.language !== "string" ||
      typeof inner.screen !== "string" || typeof inner.url !== "string") {
    return c.body(null, 400);
  }

  // Overwrite the website ID so callers cannot spoof it
  inner.website = websiteId;
  // Self-hosted Umami reads payload.ip directly: real geo, session, IGNORE_IP.
  if (ip) inner.ip = ip;

  try {
    const res = await fetch(umamiEndpoint, {
      method: "POST",
      headers,
      body: JSON.stringify({ type: p.type, payload: inner }),
    });
    if (!res.ok) return c.body(null, 204);
    const text = await res.text();
    try {
      return c.json(JSON.parse(text), res.status as 200);
    } catch {
      return c.body(null, 204);
    }
  } catch {
    return c.body(null, 204);
  }
});

if (isBuiltServer) {
  app.get("/*", async (c) => {
    const pathname = new URL(c.req.url).pathname;
    const accept = c.req.header("Accept") || "";
    const secFetchMode = c.req.header("Sec-Fetch-Mode");
    const secFetchDest = c.req.header("Sec-Fetch-Dest");

    if (isNavigationRequest(pathname, accept, secFetchMode, secFetchDest)) {
      return (await serveClientFile("/index.html")) ?? c.notFound();
    }

    return (await serveClientFile(pathname)) ?? c.notFound();
  });
}

// Bootstrap only when run as the entrypoint (node dist/server/index.js or
// `tsx src/server/index.ts`), NOT when imported by a test, so importing `app`
// does not bind a port or trigger the model load.
const isMain =
  Boolean(process.argv[1]) &&
  import.meta.url === pathToFileURL(process.argv[1]).href;

if (isMain) {
  const port = Number(process.env.PORT) || 7860;

  // Start server immediately so HF Spaces sees the port bound before its startup
  // timeout. The model loads in the background; /api/predict returns 503 until ready.
  serve({ fetch: app.fetch, port }, (info) => {
    console.log(`Server running on http://localhost:${info.port}`);
  });

  console.log("Loading ONNX model...");
  getPredictor()
    .then(() => console.log("Model loaded successfully."))
    .catch((err) => {
      console.error("Failed to load model:", err);
      process.exit(1);
    });
}
