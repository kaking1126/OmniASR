import { describe, it, expect, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import LanguageSelect from '../components/LanguageSelect.jsx';

const LANGUAGES = [
  { code: 'auto', label: 'Auto-detect', nativeLabel: '自動偵測 / Auto' },
  { code: 'zh', label: 'Putonghua (Mandarin)', nativeLabel: '普通话' },
  { code: 'yue', label: 'Cantonese', nativeLabel: '廣東話 / 粵語' },
];

describe('LanguageSelect', () => {
  it('renders native labels dynamically and triggers change', async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(
      <LanguageSelect
        languages={LANGUAGES}
        value="auto"
        onChange={onChange}
        notice=""
      />
    );

    const select = screen.getByLabelText(/language/i);
    expect(select).toHaveValue('auto');
    expect(screen.getByRole('option', { name: /廣東話 \/ 粵語/ })).toBeInTheDocument();

    await user.selectOptions(select, 'yue');
    expect(onChange).toHaveBeenCalledWith('yue');
  });

  it('displays inline fallback notice when language changed automatically', () => {
    render(
      <LanguageSelect
        languages={[{ code: 'zh', label: 'Putonghua (Mandarin)', nativeLabel: '普通话' }]}
        value="zh"
        onChange={vi.fn()}
        notice="Previous language is not supported by this engine; switched to 普通话."
      />
    );

    expect(screen.getByRole('status')).toHaveTextContent(/switched to 普通话/i);
  });
});
