/** Mood-map quadrants: pleasant/unpleasant x lots of energy/low energy (see tokens.css for colours). */
export type Quadrant = 'pleasant-high' | 'pleasant-low' | 'unpleasant-high' | 'unpleasant-low';

export const QUADRANTS: { key: Quadrant; label: string }[] = [
    { key: 'pleasant-high', label: 'Pleasant, lots of energy' },
    { key: 'pleasant-low', label: 'Pleasant, calm' },
    { key: 'unpleasant-high', label: 'Unpleasant, lots of energy' },
    { key: 'unpleasant-low', label: 'Unpleasant, low energy' },
];

export function quadrantName(q: string | null | undefined): string | undefined {
    return QUADRANTS.find((x) => x.key === q)?.label;
}

/** Same rule as the backend (feelings.quadrant): valence and arousal on the lexicon's -1..1 scale. */
export function quadrantOf(valence: number | null | undefined, arousal: number | null | undefined): Quadrant | undefined {
    if (typeof valence !== 'number' || typeof arousal !== 'number') return undefined;
    return `${valence >= 0 ? 'pleasant' : 'unpleasant'}-${arousal >= 0 ? 'high' : 'low'}` as Quadrant;
}
