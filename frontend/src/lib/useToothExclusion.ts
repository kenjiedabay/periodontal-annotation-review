import {useEffect, useState} from 'react';
import type {OverlayImage} from './rblScenarios';
import {boneVisibility} from './rblPolygons';

export type ToothExclusion = {status: 'loading' | 'ready' | 'unavailable'; src?: string; error?: string; masks?: Uint8ClampedArray[]};
export function useToothExclusion(image: OverlayImage, masks: string[], expected: number): ToothExclusion {
  const key = JSON.stringify([image.imageId, image.src, image.width, image.height, masks, expected]);
  const [result, setResult] = useState<{key: string; value: ToothExclusion} | null>(null);
  useEffect(() => {
    let cancelled = false;
    async function prepare() {
      try {
        if (!expected || masks.length !== expected) throw new Error('Complete tooth masks are unavailable; red regions are withheld to protect tooth anatomy.');
        const decoded = await Promise.all(masks.map(src => new Promise<Uint8ClampedArray>((resolve, reject) => {
          const mask = new Image(); mask.crossOrigin = 'anonymous';
          mask.onload = () => {
            try {
              if (mask.naturalWidth !== image.width || mask.naturalHeight !== image.height) throw new Error('Tooth mask dimensions do not match the radiograph.');
              const canvas = document.createElement('canvas'); canvas.width = image.width; canvas.height = image.height;
              const ctx = canvas.getContext('2d', {willReadFrequently: true}); if (!ctx) throw new Error('Cannot decode tooth masks.');
              ctx.drawImage(mask, 0, 0); resolve(ctx.getImageData(0, 0, image.width, image.height).data);
            } catch (e) {reject(e);}
          };
          mask.onerror = () => reject(new Error('Cannot load a tooth protection mask.')); mask.src = src;
        })));
        const visible = boneVisibility(image.width, image.height, decoded);
        const canvas = document.createElement('canvas'); canvas.width = image.width; canvas.height = image.height;
        const ctx = canvas.getContext('2d'); if (!ctx) throw new Error('Cannot prepare tooth exclusion.');
        const pixels = ctx.createImageData(image.width, image.height); pixels.data.set(visible); ctx.putImageData(pixels, 0, 0);
        if (!cancelled) setResult({key, value: {status: 'ready', src: canvas.toDataURL('image/png'), masks: decoded}});
      } catch (e) {if (!cancelled) setResult({key, value: {status: 'unavailable', error: e instanceof Error ? e.message : String(e)}});}
    }
    void prepare(); return () => {cancelled = true;};
  }, [key]);
  return result?.key === key ? result.value : {status: 'loading'};
}
