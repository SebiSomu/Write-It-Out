import { A, useNavigate, useParams } from '@solidjs/router';
import { createMemo, createResource, createSignal, For, Show } from 'solid-js';
import { api, ApiError, type FeelingWord } from '../lib/api';
import FeelingHints from '../components/FeelingHints';
import FeelingGrid from '../components/FeelingGrid';
import { QUADRANTS, quadrantName } from '../lib/feelings';
import SafetyNote from '../components/SafetyNote';

/** Fallback when the grid file is missing: words grouped by NRC VAD quadrant, or ungrouped without the lexicon. */
const GROUPS = QUADRANTS;

export default function Feel() {
    const params = useParams();
    const navigate = useNavigate();
    const id = () => Number(params.id);

    const [vocab] = createResource(api.feelings);
    const [recent] = createResource(() => api.recentFeelings());
    const [safety] = createResource(id, (entryId) => api.safety(entryId).catch(() => null));
    const [current] = createResource(id, async (entryId) => {
        const f = await api.getFeeling(entryId);
        if (f) setChosen(f.word);
        return f;
    });

    const [chosen, setChosen] = createSignal<string | null>(null);
    const [own, setOwn] = createSignal('');
    const [error, setError] = createSignal('');
    const [saving, setSaving] = createSignal(false);

    const onGrid = () => vocab()?.source === 'grid' && !!vocab()?.grid_size;
    const grouped = createMemo(() => {
        const words = vocab()?.words ?? [];
        const placed = GROUPS.map((g) => ({ ...g, words: words.filter((w) => w.quadrant === g.key) }));
        const unplaced = words.filter((w) => !w.quadrant);
        return { placed: placed.filter((g) => g.words.length), unplaced };
    });

    // Quadrant of every word we have a position for, so recent and suggested words get their colour too.
    const quadrants = createMemo(() => new Map((vocab()?.words ?? []).map((w) => [w.word, w.quadrant] as const)));
    const quadrantFor = (word: string) => quadrants().get(word) ?? undefined;

    const save = async (word: string) => {
        setSaving(true);
        setError('');
        try {
            await api.setFeeling(id(), word);
            navigate(`/entries/${id()}`, { replace: true });
        } catch (e) {
            setError(e instanceof ApiError ? e.message : String(e));
            setSaving(false);
        }
    };

    const useOwn = (e: Event) => {
        e.preventDefault();
        const word = own().trim();
        if (word) save(word);
    };

    const Word = (props: { w: FeelingWord | string }) => {
        const word = typeof props.w === 'string' ? props.w : props.w.word;
        return (
            <button
                type="button"
                class="feeling-word"
                data-q={quadrantFor(word)}
                title={quadrantName(quadrantFor(word))}
                aria-pressed={chosen() === word}
                onClick={() => { setChosen(word); setOwn(''); }}
                onDblClick={() => save(word)}
            >
                {word}
            </button>
        );
    };

    return (
        <section class="feel">
            <Show when={safety()?.held}>
                <SafetyNote entryId={id()} />
            </Show>
            <h1 class="page-title">How did that feel?</h1>
            <p class="lede">Pick the word that fits best, or write your own. Naming a feeling is part of writing it out.</p>

            <FeelingHints entryId={id()} held={!!safety()?.held} chosen={chosen()} quadrantFor={quadrantFor} onPick={(w) => { setChosen(w); setOwn(''); }} onSave={save} />

            <Show when={(recent() ?? []).length}>
                <div class="feeling-group">
                    <h2 class="feeling-group-label">Your recent words</h2>
                    <div class="feeling-words"><For each={recent()}>{(w) => <Word w={w} />}</For></div>
                </div>
            </Show>

            <Show when={vocab.error}><p class="notice">{vocab.error?.message}</p></Show>
            <Show when={onGrid()}>
                <FeelingGrid
                    words={vocab()!.words}
                    size={vocab()!.grid_size!}
                    chosen={chosen()}
                    onPick={(w) => { setChosen(w); setOwn(''); }}
                    onSave={save}
                />
            </Show>
            <Show when={!onGrid()}>
            <For each={grouped().placed}>
                {(g) => (
                    <div class="feeling-group">
                        <h2 class="feeling-group-label" data-q={g.key}>{g.label}</h2>
                        <div class="feeling-words"><For each={g.words}>{(w) => <Word w={w} />}</For></div>
                    </div>
                )}
            </For>
            <Show when={grouped().unplaced.length}>
                <div class="feeling-group">
                    <Show when={grouped().placed.length}>
                        <h2 class="feeling-group-label">More words</h2>
                    </Show>
                    <div class="feeling-words"><For each={grouped().unplaced}>{(w) => <Word w={w} />}</For></div>
                </div>
            </Show>
            </Show>

            <form class="feeling-own" onSubmit={useOwn}>
                <label for="own-word" class="feeling-group-label">Or in your own word</label>
                <div class="row">
                    <input
                        id="own-word"
                        class="input"
                        value={own()}
                        onInput={(e) => { setOwn(e.currentTarget.value); setChosen(null); }}
                        maxLength={40}
                        autocomplete="off"
                        placeholder="e.g. wistful"
                    />
                </div>
            </form>

            <div class="actions feel-actions">
                <Show when={error()}><p class="notice">{error()}</p></Show>
                <span class="spacer" />
                <A href={`/entries/${id()}`} class="btn" replace>{current() ? 'Keep current word' : 'Skip'}</A>
                <button
                    class="btn btn-primary"
                    disabled={saving() || !(chosen() || own().trim())}
                    onClick={() => save(own().trim() || chosen()!)}
                >
                    Save feeling
                </button>
            </div>
        </section>
    );
}
