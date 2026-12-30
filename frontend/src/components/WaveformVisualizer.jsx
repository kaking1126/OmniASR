import React, { useEffect, useRef } from 'react';

export default function WaveformVisualizer({ analyserNode, isRecording }) {
  const canvasRef = useRef(null);
  const frameRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const ctx = canvas.getContext('2d');
    if (!ctx) return undefined;

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      const width = Math.max(1, Math.floor(rect.width || 600));
      const height = Math.max(1, Math.floor(rect.height || 96));
      canvas.width = width * dpr;
      canvas.height = height * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    window.addEventListener('resize', resize);

    const drawIdle = () => {
      const width = canvas.getBoundingClientRect().width || 600;
      const height = canvas.getBoundingClientRect().height || 96;
      ctx.clearRect(0, 0, width, height);

      const midY = height / 2;
      const gradient = ctx.createLinearGradient(0, 0, width, 0);
      gradient.addColorStop(0, 'rgba(59, 130, 246, 0.25)');
      gradient.addColorStop(0.5, 'rgba(139, 92, 246, 0.35)');
      gradient.addColorStop(1, 'rgba(6, 182, 212, 0.25)');

      ctx.strokeStyle = gradient;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(0, midY);
      ctx.lineTo(width, midY);
      ctx.stroke();
    };

    const reducedMotion =
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (!isRecording || !analyserNode || reducedMotion) {
      drawIdle();
      return () => window.removeEventListener('resize', resize);
    }

    const data = new Uint8Array(analyserNode.frequencyBinCount);

    const render = () => {
      const width = canvas.getBoundingClientRect().width || 600;
      const height = canvas.getBoundingClientRect().height || 96;
      analyserNode.getByteFrequencyData(data);
      ctx.clearRect(0, 0, width, height);

      const bars = Math.min(48, Math.floor(width / 12));
      const step = Math.max(1, Math.floor(data.length / bars));
      const barWidth = Math.max(3, width / bars - 4);
      const midY = height / 2;

      const gradient = ctx.createLinearGradient(0, 0, width, 0);
      gradient.addColorStop(0, '#3b82f6');
      gradient.addColorStop(0.5, '#8b5cf6');
      gradient.addColorStop(1, '#06b6d4');
      ctx.fillStyle = gradient;

      for (let i = 0; i < bars; i += 1) {
        const value = data[i * step] / 255;
        const barH = Math.max(4, value * (height - 16));
        const x = i * (width / bars) + 2;
        const y = midY - barH / 2;
        ctx.beginPath();
        if (typeof ctx.roundRect === 'function') {
          ctx.roundRect(x, y, barWidth, barH, 3);
        } else {
          ctx.rect(x, y, barWidth, barH);
        }
        ctx.fill();
      }

      frameRef.current = window.requestAnimationFrame(render);
    };

    render();

    return () => {
      window.removeEventListener('resize', resize);
      if (frameRef.current) window.cancelAnimationFrame(frameRef.current);
    };
  }, [analyserNode, isRecording]);

  return (
    <div className="waveform-container" aria-label={isRecording ? 'Live audio level visualizer' : 'Audio visualizer idle'}>
      <canvas ref={canvasRef} className="waveform-canvas" />
    </div>
  );
}
