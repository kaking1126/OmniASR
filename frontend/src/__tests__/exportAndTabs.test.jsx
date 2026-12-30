import { describe, it, expect, vi } from 'vitest';
import { render, screen, waitFor, act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { formatSrt } from '../utils/exportTranscript.js';
import FileTranscription from '../components/FileTranscription.jsx';
import RealtimeTranscription from '../components/RealtimeTranscription.jsx';
import App from '../App.jsx';

describe('exportTranscript', () => {
  it('formats SRT timestamps exactly as HH:MM:SS,mmm', () => {
    const srt = formatSrt([
      { start: 0, end: 2.5, text: '你好' },
      { start: 61.045, end: 3662.9, text: '今日天氣好好' },
    ]);
    expect(srt).toBe(
      '1\n00:00:00,000 --> 00:00:02,500\n你好\n\n2\n00:01:01,045 --> 01:01:02,900\n今日天氣好好\n'
    );
  });
});

describe('FileTranscription async job progression', () => {
  it('displays queued -> processing -> completed result and detected language badge', async () => {
    const user = userEvent.setup();
    let emitProgress;
    let resolveJob;
    const transcribe = vi.fn((_file, _opts, onProgress) => {
      emitProgress = onProgress;
      onProgress({ status: 'queued' });
      return new Promise((resolve) => {
        resolveJob = resolve;
      });
    });

    render(
      <FileTranscription
        engine={{ id: 'funasr-sensevoice', name: 'SenseVoiceSmall', family: 'funasr' }}
        mode="worker"
        maxUploadMb={95}
        language="auto"
        itn={true}
        script="raw"
        onTranscribe={transcribe}
        onDownloadPack={vi.fn()}
        onSelectLanguage={vi.fn()}
      />
    );

    const fileInput = screen.getByTestId('audio-file-input');
    const file = new File(['dummy'], 'demo.wav', { type: 'audio/wav' });
    await user.upload(fileInput, file);

    await user.click(screen.getByRole('button', { name: /transcribe audio/i }));
    expect(await screen.findByText(/queued/i)).toBeInTheDocument();

    act(() => {
      emitProgress({ status: 'processing', elapsed_sec: 1.4 });
    });
    expect(await screen.findByText(/processing/i)).toBeInTheDocument();

    act(() => {
      resolveJob({
        status: 'completed',
        text: '今日天氣好好。',
        language_detected: 'yue',
        duration_sec: 2.0,
        processing_sec: 0.4,
        segments: [{ start: 0, end: 2.0, text: '今日天氣好好。', language: 'yue' }],
      });
    });

    expect(await screen.findByText('今日天氣好好。')).toBeInTheDocument();
    expect(screen.getByText(/廣東話 \/ 粵語/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /download \.srt/i })).toBeInTheDocument();
  });
});

describe('App integration controls', () => {
  it('disables Traditional and Simplified script options when opencc_available is false', () => {
    render(<App />);
    const scriptSelect = screen.getByRole('combobox', { name: /^script$/i });
    expect(scriptSelect).toHaveValue('raw');
    expect(screen.getByRole('option', { name: /traditional/i })).toBeDisabled();
    expect(screen.getByRole('option', { name: /simplified/i })).toBeDisabled();
  });

  it('switches language selection with notice when changing to narrower engine', async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn((url) => {
      if (url.endsWith('/api/health')) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => ({
            status: 'ok',
            mode: 'worker',
            offline: false,
            device: 'cuda',
            opencc_available: true,
          }),
        });
      }
      if (url.endsWith('/api/capabilities')) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => ({
            default_engine: 'funasr-sensevoice',
            opencc_available: true,
            max_upload_mb: 95,
            engines: [
              {
                id: 'funasr-sensevoice',
                name: 'FunASR SenseVoiceSmall',
                family: 'funasr',
                status: 'ready',
                available: true,
                supports_file: true,
                supports_realtime: true,
                realtime_mode: 'vad-chunked',
                languages: ['auto', 'zh', 'yue', 'en'],
              },
              {
                id: 'funasr-paraformer-native',
                name: 'FunASR Paraformer Native',
                family: 'funasr',
                status: 'ready',
                available: true,
                supports_file: true,
                supports_realtime: true,
                realtime_mode: 'native-streaming',
                languages: ['zh'],
              },
            ],
          }),
        });
      }
      return Promise.reject(new Error(`Unexpected fetch ${url}`));
    });

    vi.stubGlobal('fetch', fetchMock);
    try {
      render(<App />);
      await user.click(screen.getByRole('button', { name: /server.*settings/i }));
      await user.click(screen.getByRole('button', { name: /local worker/i }));
      await user.click(screen.getByRole('button', { name: /test & connect/i }));

      await waitFor(() => {
        expect(screen.getByText(/Worker Connected · cuda/i)).toBeInTheDocument();
      });

      const langSelect = screen.getByLabelText(/language/i);
      await user.selectOptions(langSelect, 'yue');
      expect(langSelect).toHaveValue('yue');

      const engineSelect = screen.getByLabelText(/engine/i);
      await user.selectOptions(engineSelect, 'funasr-paraformer-native');

      expect(langSelect).toHaveValue('zh');
      expect(screen.getByText(/switched to 普通话/i)).toBeInTheDocument();
      expect(screen.getByRole('option', { name: /traditional/i })).not.toBeDisabled();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe('RealtimeTranscription regression tests', () => {
  function stubMediaApis() {
    const mockTrack = { stop: vi.fn() };
    const mockStream = { getTracks: () => [mockTrack] };
    const mockAnalyser = {
      fftSize: 256,
      frequencyBinCount: 128,
      getByteFrequencyData: vi.fn(),
    };
    const mockSource = { connect: vi.fn(), disconnect: vi.fn() };
    const mockScriptNode = {
      connect: vi.fn(),
      disconnect: vi.fn(),
      onaudioprocess: null,
    };

    class FakeAudioContext {
      constructor() {
        this.sampleRate = 16000;
        this.destination = {};
      }
      createMediaStreamSource() {
        return mockSource;
      }
      createAnalyser() {
        return mockAnalyser;
      }
      createScriptProcessor() {
        return mockScriptNode;
      }
      close() {
        return Promise.resolve();
      }
    }

    vi.stubGlobal('AudioContext', FakeAudioContext);
    Object.defineProperty(navigator, 'mediaDevices', {
      value: { getUserMedia: vi.fn().mockResolvedValue(mockStream) },
      configurable: true,
    });
  }

  it('preserves structured server error on immediate WS close without showing disconnect banner', async () => {
    const user = userEvent.setup();
    stubMediaApis();
    const callbacks = {};
    const onStartStream = vi.fn((opts) => {
      Object.assign(callbacks, opts);
      return { sendPcm: vi.fn(), stop: vi.fn(), close: vi.fn() };
    });

    try {
      render(
        <RealtimeTranscription
          engine={{ id: 'funasr-sensevoice', name: 'SenseVoiceSmall', realtime_mode: 'vad-chunked' }}
          mode="worker"
          language="auto"
          itn={true}
          script="raw"
          onStartStream={onStartStream}
          onDownloadPack={vi.fn()}
          onFallbackToBrowser={vi.fn()}
        />
      );

      await user.click(screen.getByRole('button', { name: /start microphone recording/i }));
      await waitFor(() => expect(onStartStream).toHaveBeenCalledTimes(1));

      act(() => {
        callbacks.onError({
          type: 'error',
          error_code: 'BUSY',
          message: 'Engine is currently busy handling another stream.',
        });
        callbacks.onClose({ code: 1013, reason: 'busy', unexpected: true });
      });

      expect(
        await screen.findByText('Engine is currently busy handling another stream.')
      ).toBeInTheDocument();
      expect(screen.queryByText(/dropped unexpectedly/i)).not.toBeInTheDocument();
      expect(screen.queryByText(/Remote worker disconnected/i)).not.toBeInTheDocument();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('retains detected language on final segments when msg.language is omitted', async () => {
    const user = userEvent.setup();
    stubMediaApis();
    const callbacks = {};
    const onStartStream = vi.fn((opts) => {
      Object.assign(callbacks, opts);
      return { sendPcm: vi.fn(), stop: vi.fn(), close: vi.fn() };
    });

    try {
      render(
        <RealtimeTranscription
          engine={{ id: 'tinyasr-wasm', name: 'TinyASR', realtime_mode: 'native-streaming' }}
          mode="browser"
          language="auto"
          itn={true}
          script="raw"
          onStartStream={onStartStream}
          onDownloadPack={vi.fn()}
          onFallbackToBrowser={vi.fn()}
        />
      );

      await user.click(screen.getByRole('button', { name: /start microphone recording/i }));
      await waitFor(() => expect(onStartStream).toHaveBeenCalledTimes(1));

      act(() => {
        callbacks.onLanguageDetected('yue');
        callbacks.onFinal({ type: 'final', text: '多謝你' });
      });

      const finalLine = (await screen.findByText('多謝你')).closest('.final-line');
      expect(finalLine).toHaveTextContent('廣東話 / 粵語');
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
