/*
 * Shared scale for showing the mood model's valence (F3).
 *
 * The model was trained on EmoBank writer ratings (1–5, 3 = neutral) and its outputs sit in a
 * narrow band, so charts span 2.0–4.0: the 1st to 99th percentile of EmoBank's training ratings.
 * Values outside are clamped. Differences smaller than the model's typical error on dev data
 * (valence MAE ≈ 0.19) aren't called a difference.
 */
export const LOW = 2.0;
export const HIGH = 4.0;
export const NEUTRAL = 3.0;
export const LEVEL = 0.2;

export const clamp = (v: number) => Math.min(HIGH, Math.max(LOW, v));

export function reads(v: number): string {
    if (v >= NEUTRAL + LEVEL) return 'reads pleasant';
    if (v <= NEUTRAL - LEVEL) return 'reads unpleasant';
    return 'reads about neutral';
}

export const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
