// Typed fetch layer over the FastAPI backend. Base is the relative "/api" prefix so the
// same code works in dev (Vite proxies /api → :8001) and behind a single origin in prod.
const BASE = "/api";

// Fields are declared, not constructor parameter properties: tsconfig sets
// erasableSyntaxOnly, which rejects `constructor(readonly status: number)`.
export class ApiError extends Error {
  status: number;
  body: unknown;

  constructor(status: number, body: unknown) {
    super(`request failed with ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
  }
}

type JsonBody = Record<string, unknown> | FormData | null;

async function request<T>(method: string, path: string, body?: JsonBody): Promise<T> {
  // Auth rides the httpOnly session cookie automatically — never add auth headers here.
  const isMultipart = typeof FormData !== "undefined" && body instanceof FormData;
  const res = await fetch(`${BASE}${path}`, {
    method,
    headers: body === undefined || isMultipart ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : isMultipart ? body : JSON.stringify(body),
  });

  // FastAPI reports request-validation failures as 422 with a {detail: [...]} body.
  if (!res.ok) {
    const errBody = await res.json().catch(() => null);
    throw new ApiError(res.status, errBody);
  }

  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

// The response type is yours to declare: nothing infers across the Python boundary, so a
// TS interface here mirrors the endpoint's Pydantic model by hand — keep the two in sync.
export const apiGet = <T>(path: string) => request<T>("GET", path);
export const apiPost = <T>(path: string, body?: JsonBody) => request<T>("POST", path, body ?? null);
export const apiPut = <T>(path: string, body?: JsonBody) => request<T>("PUT", path, body ?? null);
export const apiPatch = <T>(path: string, body?: JsonBody) =>
  request<T>("PATCH", path, body ?? null);
export const apiDelete = <T>(path: string) => request<T>("DELETE", path);

const CHUNKED_THRESHOLD_BYTES = 32 * 1024 * 1024; // 32 MB
const UPLOAD_CHUNK_BYTES = 16 * 1024 * 1024; // 16 MB slices up to 2 GB

function postFormWithProgress<T>(
  path: string,
  form: FormData,
  onProgress?: (pct: number) => void
): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${BASE}${path}`);
    xhr.timeout = 120_000;
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        onProgress(Math.min(99, Math.round((ev.loaded / ev.total) * 100)));
      }
    };
    xhr.onload = () => {
      let body: unknown = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        body = null;
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        if (onProgress) onProgress(100);
        resolve(body as T);
      } else {
        reject(new ApiError(xhr.status, body));
      }
    };
    xhr.onerror = () => reject(new ApiError(0, { detail: "Network error during upload" }));
    xhr.ontimeout = () => reject(new ApiError(408, { detail: "Upload timed out. Check that the backend server is running on port 8000." }));
    xhr.send(form);
  });
}

/** Uploads datasets up to 2 GB using direct progress streaming (<=32 MB) or 16 MB chunked slicing (>32 MB). */
export async function uploadDatasetWithProgress<T>(
  file: File,
  onProgress?: (pct: number) => void
): Promise<T> {
  if (file.size <= CHUNKED_THRESHOLD_BYTES) {
    const form = new FormData();
    form.append("file", file);
    return postFormWithProgress<T>("/datasets/analyze", form, onProgress);
  }

  const totalChunks = Math.ceil(file.size / UPLOAD_CHUNK_BYTES);
  const initRes = await apiPost<{ upload_id: string }>("/datasets/analyze/init", {
    filename: file.name,
    total_size: file.size,
    total_chunks: totalChunks,
  });

  for (let idx = 0; idx < totalChunks; idx += 1) {
    const start = idx * UPLOAD_CHUNK_BYTES;
    const end = Math.min(file.size, start + UPLOAD_CHUNK_BYTES);
    const slice = file.slice(start, end);
    const form = new FormData();
    form.append("upload_id", initRes.upload_id);
    form.append("chunk_index", String(idx));
    form.append("chunk", slice, file.name);
    await apiPost("/datasets/analyze/chunk", form);
    if (onProgress) {
      onProgress(Math.min(96, Math.round(((idx + 1) / totalChunks) * 95)));
    }
  }

  const result = await apiPost<T>("/datasets/analyze/complete", {
    upload_id: initRes.upload_id,
  });
  if (onProgress) onProgress(100);
  return result;
}
