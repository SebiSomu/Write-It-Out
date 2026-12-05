import { createMemo, createSignal, For, onMount, type JSX } from 'solid-js';
import type { FeelingWord } from '../lib/api';
import { QUADRANTS, quadrantName } from '../lib/feelings';
import { cellColor, CELL_INK } from '../lib/feelingColors';

/**
 * The How We Feel grid: one word per cell, more pleasant to the right, more energy to the top.
 * A gap separates the four quadrants. Each cell is filled with its own colour, blended across the
 * quadrant as in How We Feel (lib/feelingColors.ts). Keyboard: Tab enters the grid once, arrow keys move between
 * cells, Enter/Space picks a word, double-click or Enter twice saves it.
 */
export default function FeelingGrid(props: {
    words: FeelingWord[];
    size: number;
    chosen: string | null;
    onPick: (word: string) => void;
    onSave: (word: string) => void;
}) {
    const half = () => props.size / 2;
    const byCell = createMemo(() => new Map(props.words.map((w) => [`${w.col},${w.row}`, w] as const)));
    // CSS grid track for a cell: one empty track between the halves, rows counted from the top.
    const track = (n: number) => (n > half() ? n + 1 : n);
    const rowTrack = (row: number) => track(props.size + 1 - row);
    let grid!: HTMLDivElement;

    // Each word's width in em in the cell font, so a cell can size its word to fit on one line.
    // Until the font has loaded, an estimate (0.56 em per letter) is used.
    const [widths, setWidths] = createSignal<Map<string, number>>(new Map());
    const emWidth = (word: string) => widths().get(word) ?? word.length * 0.56;
    onMount(async () => {
        await document.fonts?.ready;
        // Measured in the page at about the size words are shown (11px), not on a canvas: the serif
        // is a variable font whose letters widen at small sizes (optical sizing).
        const probe = document.createElement('span');
        probe.className = 'feel-cell-probe';
        grid.appendChild(probe);
        const out = new Map<string, number>();
        for (const w of props.words) {
            probe.textContent = w.word;
            out.set(w.word, probe.getBoundingClientRect().width / 11);
        }
        probe.remove();
        setWidths(out);
    });

    const focusCell = (col: number, row: number) =>
        grid.querySelector<HTMLButtonElement>(`[data-col="${col}"][data-row="${row}"]`)?.focus();

    const onKeyDown: JSX.EventHandler<HTMLDivElement, KeyboardEvent> = (e) => {
        const el = e.target as HTMLElement;
        const col = Number(el.dataset.col), row = Number(el.dataset.row);
        if (!col || !row) return;
        const step: Record<string, [number, number]> = {
            ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1],
        };
        const d = step[e.key];
        if (d) {
            e.preventDefault();
            focusCell(Math.min(props.size, Math.max(1, col + d[0])), Math.min(props.size, Math.max(1, row + d[1])));
        } else if (e.key === 'Home' || e.key === 'End') {
            e.preventDefault();
            focusCell(e.key === 'Home' ? 1 : props.size, row);
        }
    };

    // The one cell reachable with Tab: the chosen word if it is on the grid, else the first pleasant/high-energy cell.
    const tabCell = () => {
        const w = props.words.find((x) => x.word === props.chosen);
        return w ? `${w.col},${w.row}` : `${half() + 1},${half() + 1}`;
    };

    const cells = () => {
        const out: FeelingWord[] = [];
        for (let row = props.size; row >= 1; row--)
            for (let col = 1; col <= props.size; col++) {
                const w = byCell().get(`${col},${row}`);
                if (w) out.push(w);
            }
        return out;
    };

    return (
        <div class="feel-grid-wrap">
            <p class="feel-grid-axes" aria-hidden="true">
                <span>More energy ↑</span>
                <span>More pleasant →</span>
            </p>
            <div class="feel-grid-scroll">
                <div
                    ref={grid}
                    class="feel-grid"
                    role="group"
                    aria-label="Feeling words: more pleasant to the right, more energy to the top. Use the arrow keys to move."
                    style={{ '--n': props.size }}
                    onKeyDown={onKeyDown}
                >
                    <For each={cells()}>
                        {(w) => (
                            <button
                                type="button"
                                class="feel-cell"
                                lang="en"
                                data-q={w.quadrant ?? undefined}
                                data-col={w.col!}
                                data-row={w.row!}
                                style={{
                                    'grid-column': track(w.col!), 'grid-row': rowTrack(w.row!),
                                    '--cell': cellColor(w.col!, w.row!, props.size), '--cell-ink': CELL_INK,
                                    '--w': emWidth(w.word),
                                }}
                                title={quadrantName(w.quadrant)}
                                tabindex={`${w.col},${w.row}` === tabCell() ? 0 : -1}
                                aria-pressed={props.chosen === w.word}
                                // detail 0 = keyboard (Enter/Space): pressing it again on the chosen word saves
                                onClick={(e) => (props.chosen === w.word && e.detail === 0 ? props.onSave(w.word) : props.onPick(w.word))}
                                onDblClick={() => props.onSave(w.word)}
                            >
                                <span>{w.word}</span>
                            </button>
                        )}
                    </For>
                </div>
            </div>
            <ul class="feel-grid-key">
                <For each={QUADRANTS}>
                    {(q) => {
                        // swatch: a cell from the middle of that quadrant
                        const [c, r] = { 'pleasant-high': [9, 9], 'pleasant-low': [9, 4], 'unpleasant-high': [4, 9], 'unpleasant-low': [4, 4] }[q.key];
                        return <li style={{ '--q': cellColor(c, r, props.size) }}>{q.label}</li>;
                    }}
                </For>
            </ul>
        </div>
    );
}
