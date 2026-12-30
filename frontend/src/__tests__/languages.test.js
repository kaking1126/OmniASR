import { describe, it, expect } from 'vitest';
import {
  getEnabledLanguages,
  filterLanguagesForEngine,
  resolveFallbackLanguage,
  findLanguageEntry,
} from '../config/languages.js';

const SAMPLE_REGISTRY = {
  version: 1,
  languages: [
    { code: 'auto', label: 'Auto-detect', nativeLabel: '自動偵測 / Auto', enabled: true, aliases: [] },
    { code: 'zh', label: 'Putonghua (Mandarin)', nativeLabel: '普通话', enabled: true, aliases: ['cmn', 'zh-CN'] },
    { code: 'yue', label: 'Cantonese', nativeLabel: '廣東話 / 粵語', enabled: true, aliases: ['zh-HK', 'zh-yue'] },
    { code: 'en', label: 'English', nativeLabel: 'English', enabled: true, aliases: ['en-US'] },
    { code: 'ja', label: 'Japanese', nativeLabel: '日本語', enabled: false, aliases: ['ja-JP'] },
    { code: 'ko', label: 'Korean', nativeLabel: '한국어', enabled: false, aliases: ['ko-KR'] },
  ],
};

describe('language registry helpers', () => {
  it('returns only enabled languages', () => {
    const enabled = getEnabledLanguages(SAMPLE_REGISTRY);
    expect(enabled.map((l) => l.code)).toEqual(['auto', 'zh', 'yue', 'en']);
  });

  it('filters languages to intersection with engine capability and excludes disabled languages', () => {
    const filtered = filterLanguagesForEngine(SAMPLE_REGISTRY, {
      languages: ['auto', 'zh', 'yue', 'ja', 'ko'],
    });
    expect(filtered.map((l) => l.code)).toEqual(['auto', 'zh', 'yue']);
  });

  it('resolves aliases declared in engine capabilities', () => {
    const filtered = filterLanguagesForEngine(SAMPLE_REGISTRY, {
      languages: ['cmn', 'zh-HK'],
    });
    expect(filtered.map((l) => l.code)).toEqual(['zh', 'yue']);
  });

  it('falls back to first allowed language when current code is unsupported', () => {
    expect(resolveFallbackLanguage('yue', [{ code: 'zh' }])).toEqual({
      code: 'zh',
      changed: true,
    });
  });

  it('prefers auto when falling back and auto is supported', () => {
    expect(resolveFallbackLanguage('yue', [{ code: 'zh' }, { code: 'auto' }, { code: 'en' }])).toEqual({
      code: 'auto',
      changed: true,
    });
  });

  it('keeps current language when still supported', () => {
    expect(resolveFallbackLanguage('yue', [{ code: 'auto' }, { code: 'yue' }])).toEqual({
      code: 'yue',
      changed: false,
    });
  });

  it('finds language metadata by canonical code or alias', () => {
    expect(findLanguageEntry(SAMPLE_REGISTRY, 'zh-HK')?.code).toBe('yue');
    expect(findLanguageEntry(SAMPLE_REGISTRY, 'ja')?.enabled).toBe(false);
    expect(findLanguageEntry(SAMPLE_REGISTRY, 'xx')).toBeNull();
  });
});
