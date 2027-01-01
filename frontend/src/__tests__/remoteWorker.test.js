import { describe, it, expect, vi } from 'vitest';
import {
  createRemoteWorkerClient,
  buildWsUrl,
  WorkerApiError,
} from '../engines/remoteWorker.js';

function jsonResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
    text: async () => JSON.stringify(body),
  };
}

class FakeWebSocket {
  static OPEN = 1;
  static CLOSED = 3;

  constructor(url) {
    this.url = url;
    this.readyState = FakeWebSocket.OPEN;
    this.sent = [];
    this.listeners = {};
  }

  addEventListener(type, fn) {
    this.listeners[type] = this.listeners[type] || [];
    this.listeners[type].push(fn);
  }

  removeEventListener(type, fn) {
    this.listeners[type] = (this.listeners[type] || []).filter((cb) => cb !== fn);
  }

  send(data) {
    this.sent.push(data);
  }

  close(code = 1000, reason = '') {
    this.readyState = FakeWebSocket.CLOSED;
    this.emit('close', { code, reason });
  }

  emit(type, event = {}) {
    for (const fn of this.listeners[type] || []) {
      fn(event);
    }
  }
}

describe('remoteWorker client', () => {
  it('converts https base URL to wss and appends encoded token', () => {
    expect(buildWsUrl('https://demo.trycloudflare.com/', '/ws/realtime', 'abc 123')).toBe(
      'wss://demo.trycloudflare.com/ws/realtime?token=abc%20123'
    );
    expect(buildWsUrl('http://localhost:8000', '/ws/realtime', '')).toBe(
      'ws://localhost:8000/ws/realtime'
    );
  });

  it('sends bearer header on health/capabilities requests', async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse({ status: 'ok', device: 'cuda' }));
    const client = createRemoteWorkerClient({
      baseUrl: 'https://worker.example.com/',
      getToken: () => 'secret-tok',
      fetchImpl,
    });

    const res = await client.health();
    expect(res.device).toBe('cuda');
    expect(fetchImpl).toHaveBeenCalledWith(
      'https://worker.example.com/api/health',
      expect.objectContaining({
        headers: expect.objectContaining({ Authorization: 'Bearer secret-tok' }),
      })
    );
  });

  it('polls async job until completed with progress updates', async () => {
    const fetchImpl = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse({ success: true, job_id: 'job_1', status: 'queued' }, 202))
      .mockResolvedValueOnce(
        jsonResponse({ success: true, job_id: 'job_1', status: 'processing', elapsed_sec: 1.2 })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          success: true,
          job_id: 'job_1',
          status: 'completed',
          text: '你好世界',
          language_detected: 'yue',
          segments: [{ start: 0, end: 1.5, text: '你好世界' }],
        })
      );

    const progress = [];
    const client = createRemoteWorkerClient({
      baseUrl: 'http://localhost:8000',
      fetchImpl,
    });

    const file = new File(['abc'], 'sample.wav', { type: 'audio/wav' });
    const result = await client.transcribeFile(
      file,
      { engine: 'funasr-sensevoice', language: 'auto', itn: true, script: 'raw' },
      (p) => progress.push(p),
      { initialDelayMs: 1, maxDelayMs: 2 }
    );

    expect(result.text).toBe('你好世界');
    expect(result.language_detected).toBe('yue');
    expect(progress.map((p) => p.status)).toEqual(['queued', 'processing', 'completed']);
  });

  it('surfaces FILE_TOO_LARGE and BUSY errors cleanly', async () => {
    const fetchImpl = vi
      .fn()
      .mockResolvedValueOnce(
        jsonResponse({ success: false, error_code: 'FILE_TOO_LARGE', message: 'Exceeds 95 MB' }, 413)
      )
      .mockResolvedValueOnce(
        jsonResponse({ success: false, error_code: 'BUSY', message: 'Model busy' }, 429)
      );

    const client = createRemoteWorkerClient({
      baseUrl: 'http://localhost:8000',
      fetchImpl,
    });
    const file = new File(['x'], 'big.wav', { type: 'audio/wav' });

    await expect(client.submitTranscribeJob(file, { engine: 'e', language: 'zh' })).rejects.toMatchObject({
      name: 'WorkerApiError',
      errorCode: 'FILE_TOO_LARGE',
      status: 413,
    });

    await expect(client.pollJob('job_2')).rejects.toBeInstanceOf(WorkerApiError);
  });

  it('opens WS with token, sends start frame, emits partial/final/done, and flags unexpected drop', () => {
    let capturedWs;
    const client = createRemoteWorkerClient({
      baseUrl: 'https://colab.trycloudflare.com',
      getToken: () => 'tok123',
      wsFactory: (url) => {
        capturedWs = new FakeWebSocket(url);
        return capturedWs;
      },
    });

    const events = [];
    const stream = client.openRealtimeStream({
      engine: 'funasr-paraformer-native',
      language: 'zh',
      itn: true,
      script: 'raw',
      onReady: (e) => events.push(['ready', e]),
      onLoading: (e) => events.push(['loading', e]),
      onPartial: (e) => events.push(['partial', e]),
      onFinal: (e) => events.push(['final', e]),
      onDone: (e) => events.push(['done', e]),
      onClose: (e) => events.push(['close', e]),
    });

    expect(capturedWs.url).toBe('wss://colab.trycloudflare.com/ws/realtime?token=tok123');
    capturedWs.emit('open');
    expect(JSON.parse(capturedWs.sent[0])).toEqual({
      type: 'start',
      engine: 'funasr-paraformer-native',
      language: 'zh',
      sample_rate: 16000,
      format: 'pcm_s16le',
      itn: true,
      script: 'raw',
      supports_loading: true,
    });

    capturedWs.emit('message', {
      data: JSON.stringify({ type: 'loading', engine: 'funasr-paraformer-native', message: 'Loading…' }),
    });
    capturedWs.emit('message', {
      data: JSON.stringify({ type: 'ready', engine: 'funasr-paraformer-native', realtime_mode: 'native-streaming' }),
    });
    capturedWs.emit('message', {
      data: JSON.stringify({ type: 'partial', text: '你' }),
    });
    capturedWs.emit('message', {
      data: JSON.stringify({ type: 'final', text: '你好', language: 'zh', start: 0, end: 1.0 }),
    });
    capturedWs.emit('close', { code: 1006, reason: 'lost' });

    expect(events.map((e) => e[0])).toEqual(['loading', 'ready', 'partial', 'final', 'close']);
    expect(events[4][1].unexpected).toBe(true);

    stream.close();
  });
});
