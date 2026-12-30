import defaultLanguageRegistry from '@config/languages.json';

export { defaultLanguageRegistry };

function normalizeEntry(entry) {
  return {
    code: String(entry.code),
    label: String(entry.label ?? entry.code),
    nativeLabel: String(entry.nativeLabel ?? entry.native_label ?? entry.label ?? entry.code),
    enabled: Boolean(entry.enabled),
    aliases: Array.isArray(entry.aliases) ? entry.aliases.map(String) : [],
  };
}

function getAllEntries(registry) {
  const source = registry && Array.isArray(registry.languages)
    ? registry.languages
    : defaultLanguageRegistry.languages;
  return source.map(normalizeEntry);
}

export function getEnabledLanguages(registry = defaultLanguageRegistry) {
  return getAllEntries(registry).filter((entry) => entry.enabled);
}

export function findLanguageEntry(registry = defaultLanguageRegistry, codeOrAlias = '') {
  if (!codeOrAlias) return null;
  const target = String(codeOrAlias).trim().toLowerCase();
  const entries = getAllEntries(registry);
  for (const entry of entries) {
    if (entry.code.toLowerCase() === target) return entry;
    if (entry.aliases.some((alias) => alias.toLowerCase() === target)) return entry;
  }
  return null;
}

export function resolveLanguageCode(registry = defaultLanguageRegistry, codeOrAlias = '') {
  const match = findLanguageEntry(registry, codeOrAlias);
  return match ? match.code : null;
}

export function filterLanguagesForEngine(registry = defaultLanguageRegistry, engineCapability = null) {
  const enabled = getEnabledLanguages(registry);
  if (!engineCapability || !Array.isArray(engineCapability.languages)) {
    return [];
  }

  const allowedCanonical = new Set();
  for (const raw of engineCapability.languages) {
    const resolved = resolveLanguageCode(registry, raw);
    if (resolved) {
      allowedCanonical.add(resolved);
    }
  }

  return enabled.filter((entry) => allowedCanonical.has(entry.code));
}

export function resolveFallbackLanguage(currentCode, allowedLanguages = []) {
  if (!Array.isArray(allowedLanguages) || allowedLanguages.length === 0) {
    return { code: '', changed: false };
  }

  if (currentCode && allowedLanguages.some((lang) => lang.code === currentCode)) {
    return { code: currentCode, changed: false };
  }

  const autoEntry = allowedLanguages.find((lang) => lang.code === 'auto');
  return {
    code: autoEntry ? autoEntry.code : allowedLanguages[0].code,
    changed: Boolean(currentCode),
  };
}

export function formatLanguageOption(entry) {
  if (!entry) return '';
  if (!entry.nativeLabel || entry.nativeLabel === entry.label) {
    return entry.label;
  }
  return `${entry.nativeLabel} (${entry.label})`;
}

export function formatLanguageBadge(registry = defaultLanguageRegistry, code = '') {
  if (!code) return '';
  const entry = findLanguageEntry(registry, code);
  if (!entry) return String(code);
  return entry.nativeLabel || entry.label || entry.code;
}
