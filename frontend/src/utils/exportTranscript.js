export function formatSrtTime(seconds) {
  const safe = Math.max(0, Number(seconds) || 0);
  const totalMs = Math.round(safe * 1000);
  const hours = Math.floor(totalMs / 3600000);
  const minutes = Math.floor((totalMs % 3600000) / 60000);
  const secs = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;

  return `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(secs).padStart(2, '0')},${String(ms).padStart(3, '0')}`;
}

export function formatSrt(segments = []) {
  if (!Array.isArray(segments) || segments.length === 0) return '';
  return (
    segments
      .map((seg, idx) => {
        const start = formatSrtTime(seg.start ?? 0);
        const end = formatSrtTime(seg.end ?? (Number(seg.start) || 0) + 1);
        const text = String(seg.text || '').trim();
        return `${idx + 1}\n${start} --> ${end}\n${text}`;
      })
      .join('\n\n') + '\n'
  );
}

export function downloadTextFile(filename, content, mimeType = 'text/plain;charset=utf-8') {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
