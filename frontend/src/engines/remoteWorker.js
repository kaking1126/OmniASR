export class WorkerApiError extends Error {
  constructor(message, { status = 0, errorCode = 'WORKER_ERROR', details = null } = {}) {
    super(message);
    this.name = 'WorkerApiError';
    this.status = status;
    this.errorCode = errorCode;
    this.details = details;
  }
}

export function normalizeBaseUrl(baseUrl) {
  return String(baseUrl || '').trim().replace(/\/+$/, '');
}

export function isValidWorkerUrl(url) {
  try {
    const parsed = new URL(String(url || '').trim());
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
}

export function buildWsUrl(baseUrl, path = '/ws/realtime', token = '') {
  const clean = normalizeBaseUrl(baseUrl);
  const wsBase = clean.replace(/^https:/i, 'wss:').replace(/^http:/i, 'ws:');
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  if (!token) {
    return `${wsBase}${cleanPath}`;
  }
  return `${wsBase}${cleanPath}?token=${encodeURIComponent(token)}`;
}

async function parseJsonSafe(response) {
  try {
    return await response.json();
  } catch {
    try {
      const text = await response.text();
      return { message: text || `HTTP ${response.status}` };
    } catch {
      return { message: `HTTP ${response.status}` };
    }
  }
}

function sleep(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Polling aborted', 'AbortError'));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException('Polling aborted', 'AbortError'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

export function createRemoteWorkerClient({
  baseUrl,
  getToken = () => '',
  fetchImpl = (...args) => globalThis.fetch(...args),
  wsFactory = (url) => new globalThis.WebSocket(url),
} = {}) {
  const root = normalizeBaseUrl(baseUrl);

  function authHeaders(extra = {}) {
    const headers = { ...extra };
    const token = getToken ? getToken() : '';
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }
    return headers;
  }

  async function requestJson(path, options = {}) {
    const response = await fetchImpl(`${root}${path}`, {
      ...options,
      headers: authHeaders(options.headers),
    });

    const data = await parseJsonSafe(response);
    if (!response.ok) {
      throw new WorkerApiError(
        data?.message || data?.detail || `Request failed with HTTP ${response.status}`,
        {
          status: response.status,
          errorCode: data?.error_code || (response.status === 401 ? 'UNAUTHORIZED' : `HTTP_${response.status}`),
          details: data,
        }
      );
    }
    return data;
  }

  async function health() {
    return requestJson('/api/health', { method: 'GET' });
  }

  async function capabilities() {
    return requestJson('/api/capabilities', { method: 'GET' });
  }

  async function submitTranscribeJob(
    file,
    { engine, language = 'auto', itn = true, script = 'raw' } = {}
  ) {
    const form = new FormData();
    form.append('file', file);
    form.append('engine', engine);
    form.append('language', language);
    form.append('itn', String(Boolean(itn)));
    form.append('script', script);

    return requestJson('/api/transcribe', {
      method: 'POST',
      body: form,
    });
  }

  async function pollJob(
    jobId,
    onProgress,
    { initialDelayMs = 500, maxDelayMs = 1500, timeoutMs = 600000, signal } = {}
  ) {
    const deadline = Date.now() + timeoutMs;
    let delay = initialDelayMs;

    while (Date.now() < deadline) {
      const data = await requestJson(`/api/transcribe/${encodeURIComponent(jobId)}`, {
        method: 'GET',
        signal,
      });

      if (onProgress) onProgress(data);

      if (data.status === 'completed') {
        return data;
      }

      if (data.status === 'failed') {
        throw new WorkerApiError(data.message || 'Transcription job failed.', {
          status: 200,
          errorCode: data.error_code || 'TRANSCRIPTION_FAILED',
          details: data,
        });
      }

      await sleep(delay, signal);
      delay = Math.min(maxDelayMs, Math.round(delay * 1.25));
    }

    throw new WorkerApiError('Transcription job timed out while polling worker.', {
      errorCode: 'JOB_TIMEOUT',
    });
  }

  async function transcribeFile(file, opts = {}, onProgress, pollOpts = {}) {
    const submitted = await submitTranscribeJob(file, opts);
    if (onProgress) onProgress(submitted);
    return pollJob(submitted.job_id, onProgress, pollOpts);
  }

  function openRealtimeStream({
    engine,
    language = 'auto',
    itn = true,
    script = 'raw',
    sampleRate = 16000,
    onReady,
    onLoading,
    onPartial,
    onFinal,
    onError,
    onDone,
    onClose,
  } = {}) {
    const token = getToken ? getToken() : '';
    const wsUrl = buildWsUrl(root, '/ws/realtime', token);
    const socket = wsFactory(wsUrl);
    let closedByClient = false;
    let receivedDone = false;

    const handleOpen = () => {
      socket.send(
        JSON.stringify({
          type: 'start',
          engine,
          language,
          sample_rate: sampleRate,
          format: 'pcm_s16le',
          itn: Boolean(itn),
          script,
          supports_loading: true,
        })
      );
    };

    const handleMessage = (event) => {
      let msg;
      try {
        msg = typeof event.data === 'string' ? JSON.parse(event.data) : null;
      } catch {
        if (onError) {
          onError({ error_code: 'BAD_MESSAGE', message: 'Received malformed JSON from worker.' });
        }
        return;
      }
      if (!msg) return;

      if (msg.type === 'ready') {
        if (onReady) onReady(msg);
      } else if (msg.type === 'loading') {
        if (onLoading) onLoading(msg);
      } else if (msg.type === 'partial') {
        if (onPartial) onPartial(msg);
      } else if (msg.type === 'final') {
        if (onFinal) onFinal(msg);
      } else if (msg.type === 'error') {
        if (onError) onError(msg);
      } else if (msg.type === 'done') {
        receivedDone = true;
        if (onDone) onDone(msg);
      }
    };

    const handleError = () => {
      if (onError) {
        onError({
          error_code: 'WS_CONNECTION_ERROR',
          message: 'WebSocket connection to worker encountered an error.',
        });
      }
    };

    const handleClose = (event) => {
      if (onClose) {
        onClose({
          code: event?.code ?? 1006,
          reason: event?.reason ?? '',
          unexpected: !closedByClient && !receivedDone,
        });
      }
    };

    socket.addEventListener('open', handleOpen);
    socket.addEventListener('message', handleMessage);
    socket.addEventListener('error', handleError);
    socket.addEventListener('close', handleClose);

    return {
      sendPcm(buffer) {
        if (socket.readyState !== 1) return false;
        socket.send(buffer);
        return true;
      },
      stop() {
        closedByClient = true;
        if (socket.readyState === 1) {
          socket.send(JSON.stringify({ type: 'stop' }));
        }
      },
      close() {
        closedByClient = true;
        socket.removeEventListener('open', handleOpen);
        socket.removeEventListener('message', handleMessage);
        socket.removeEventListener('error', handleError);
        socket.removeEventListener('close', handleClose);
        if (socket.readyState === 1 || socket.readyState === 0) {
          socket.close(1000, 'client_closed');
        }
      },
    };
  }

  return {
    baseUrl: root,
    health,
    capabilities,
    submitTranscribeJob,
    pollJob,
    transcribeFile,
    openRealtimeStream,
  };
}
