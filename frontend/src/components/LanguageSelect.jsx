import React from 'react';
import { formatLanguageOption } from '../config/languages.js';

export default function LanguageSelect({
  languages = [],
  value = '',
  onChange,
  notice = '',
  disabled = false,
  id = 'language-select',
}) {
  return (
    <div className="control-field">
      <label className="control-label" htmlFor={id}>
        Language
      </label>
      <select
        id={id}
        className="control-select"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled || languages.length === 0}
      >
        {languages.length === 0 ? (
          <option value="">No languages available</option>
        ) : (
          languages.map((lang) => (
            <option key={lang.code} value={lang.code}>
              {formatLanguageOption(lang)}
            </option>
          ))
        )}
      </select>
      {notice ? (
        <p className="inline-notice" role="status" aria-live="polite">
          {notice}
        </p>
      ) : null}
    </div>
  );
}
