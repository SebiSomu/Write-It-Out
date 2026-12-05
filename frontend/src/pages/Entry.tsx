import { A, useNavigate, useParams } from '@solidjs/router';
import { createMemo, createResource, createSignal, For, Show } from 'solid-js';
import EntryTopics from '../components/EntryTopics';
import SafetyNote from '../components/SafetyNote';
import EntryPatterns from '../components/EntryPatterns';
import LoopNote from '../components/LoopNote';
import EntryNeeds from '../components/EntryNeeds';
import MoodTrace from '../components/MoodTrace';
import { api, FAST_PARTS } from '../lib/api';
import { longDate, plural, time } from '../lib/dates';
import { quadrantName, quadrantOf } from '../lib/feelings';

export default function EntryPage() {
    const params = useParams();
    const navigate = useNavigate();
    const [entry] = createResource(() => Number(params.id), api.get);
    const [feeling] = createResource(() => Number(params.id), api.getFeeling);
    // Everything but needs first, so the page fills in fast; needs (slow) is asked for after.
    const [analysis, { refetch: reanalyse }] = createResource(
        () => (entry()?.status === 'done' ? Number(params.id) : false),
        (id) => api.analysis(id, FAST_PARTS),
    );
    // Reading a resource that failed throws, so everything below reads it through this.
    // 'refreshing' keeps the last result on screen while a topic correction reloads it.
    const ready = () => (analysis.state === 'ready' || analysis.state === 'refreshing' ? analysis() : undefined);
    const ok = () => {
        const a = ready();
        return a && a.available ? a : undefined;
    };
    const off = () => {
        const a = ready();
        return a && !a.available ? a : undefined;
    };
    // Needs: the full analysis, asked for once the fast parts are on screen. Fast parts come from
    // the cache, so only needs is computed. Refetched whenever the fast analysis reloads.
    const [full, { refetch: reloadNeeds }] = createResource(
        () => (ok() && ok()!.models.needs !== undefined ? { id: Number(params.id), at: ok() } : false),
        ({ id }) => api.analysis(id),
    );
    const needsOf = () => {
        const f = full.state === 'ready' || full.state === 'refreshing' ? full() : undefined;
        return f && f.available && f.needs && f.need_view ? { found: f.needs, view: f.need_view } : undefined;
    };
    const needsPending = () => !!ok()?.pending?.includes('needs') && (full.loading || full.state === 'unresolved');
    // F9: the loop ending at this entry, if any. Asked for once this entry's own analysis exists.
    const [loops, { refetch: reloadLoops }] = createResource(() => (ok() ? Number(params.id) : false), (id) => api.loops(id));
    const loop = () => {
        const l = loops.state === 'ready' || loops.state === 'refreshing' ? loops() : undefined;
        return l && l.available && l.loops.length ? { loop: l.loops[0], settings: l.settings } : undefined;
    };
    const [active, setActive] = createSignal<number | null>(null);
    const [range, setRange] = createSignal<{ start: number; end: number } | null>(null);
    const [confirming, setConfirming] = createSignal(false);

    // Sentences the mood model scored, so the text and the trace can point at each other.
    const scored = createMemo(() => {
        const a = ready();
        return a?.available ? a.sentences.filter((s) => typeof s.valence === 'number') : [];
    });
    const segments = createMemo(() => {
        const body = entry()?.body ?? '';
        const out: { text: string; i: number | null; start: number; end: number }[] = [];
        let pos = 0;
        scored().forEach((s, i) => {
            if (s.start > pos) out.push({ text: body.slice(pos, s.start), i: null, start: pos, end: s.start });
            out.push({ text: body.slice(s.start, s.end), i, start: s.start, end: s.end });
            pos = s.end;
        });
        if (pos < body.length) out.push({ text: body.slice(pos), i: null, start: pos, end: body.length });
        return out;
    });
    const devR = () => {
        const a = ready();
        const r = a?.available ? (a.about.mood?.dev as { valence?: { pearson_r?: number } } | null)?.valence?.pearson_r : null;
        return typeof r === 'number' ? r : null;
    };
    const [error, setError] = createSignal('');

    const remove = async () => {
        try {
            await api.remove(Number(params.id));
            navigate('/entries', { replace: true });
        } catch (e) {
            setError((e as Error).message);
        }
    };

    return (
        <Show when={!entry.error} fallback={<p class="notice page-title">{entry.error?.message}</p>}>
            <Show when={entry()}>
                {(e) => (
                    <article>
                        <p class="note-date">{longDate(new Date(e().created_at))}</p>
                        <h1 class="note-title note-title-read">{e().title || 'Untitled'}</h1>
                        <div class="reading">
                            <For each={segments()}>
                                {(seg) =>
                                    seg.i === null ? (
                                        seg.text
                                    ) : (
                                        <span
                                            class="sentence"
                                            classList={{
                                                'is-active':
                                                    active() === seg.i ||
                                                    (range() !== null && seg.start >= range()!.start && seg.end <= range()!.end),
                                            }}
                                            onMouseEnter={() => setActive(seg.i)}
                                            onMouseLeave={() => setActive(null)}
                                        >
                                            {seg.text}
                                        </span>
                                    )
                                }
                            </For>
                        </div>
                        <Show when={e().status === 'done' && !feeling.loading}>
                            <p class="felt">
                                <Show when={feeling()} fallback={<A href={`/entries/${e().id}/feel`}>Name the feeling</A>}>
                                    {(f) => <>Felt <span class="felt-word" data-q={quadrantOf(f().valence, f().arousal)} title={quadrantName(quadrantOf(f().valence, f().arousal))}>{f().word}</span> <A href={`/entries/${e().id}/feel`}>Change</A></>}
                                </Show>
                            </p>
                        </Show>
                        <Show when={e().status === 'done'}>
                            <Show
                                when={analysis.state !== 'pending' && analysis.state !== 'unresolved'}
                                fallback={<p class="mood-note mood-pending">Reading the entry for mood…</p>}
                            >
                                <Show when={ok()}>
                                    {(r) => (
                                        <>
                                            <Show when={r().topics}>
                                                {(found) => (
                                                    <EntryTopics
                                                        entryId={e().id}
                                                        found={found()}
                                                        overrides={r().topic_overrides}
                                                        highlight={setRange}
                                                        changed={() => void reanalyse()}
                                                    />
                                                )}
                                            </Show>
                                            <Show when={r().models.mood}>
                                                <MoodTrace body={e().body} sentences={scored()} devR={devR()} active={active()} setActive={setActive} />
                                            </Show>
                                            <Show when={r().patterns}>
                                                {(found) => (
                                                    <EntryPatterns
                                                        entryId={e().id}
                                                        body={e().body}
                                                        found={found()}
                                                        dismissed={r().pattern_dismissed}
                                                        highlight={setRange}
                                                        changed={() => reanalyse()}
                                                    />
                                                )}
                                            </Show>
                                            <Show when={needsPending()}>
                                                <p class="mood-note mood-pending">Reading the entry for needs…</p>
                                            </Show>
                                            <Show when={needsOf()}>
                                                {(n) => (
                                                    <EntryNeeds
                                                        entryId={e().id}
                                                        body={e().body}
                                                        found={n().found}
                                                        view={n().view}
                                                        highlight={setRange}
                                                        changed={() => reloadNeeds()}
                                                    />
                                                )}
                                            </Show>
                                            <Show when={loop()}>
                                                {(l) => (
                                                    <LoopNote
                                                        loop={l().loop}
                                                        settings={l().settings}
                                                        current={e().id}
                                                        changed={() => reloadLoops()}
                                                    />
                                                )}
                                            </Show>
                                            <Show when={r().safety_overridden}>
                                                <p class="mood-note">
                                                    You chose to analyse this entry.{' '}
                                                    <button
                                                        class="link-btn"
                                                        onClick={async () => { await api.setSafety(e().id, false); void reanalyse(); }}
                                                    >
                                                        Stop analysing it
                                                    </button>
                                                </p>
                                            </Show>
                                            <Show when={r().personal}>
                                                {(p) => (
                                                    <p class="mood-note pm-entry">
                                                        Adjusted to the feelings you’ve named, this entry{' '}
                                                        <strong>reads {p().reads}</strong>.{' '}
                                                        <A href="/personal">About the personal model</A>
                                                    </p>
                                                )}
                                            </Show>
                                        </>
                                    )}
                                </Show>
                                <Show when={off()}>
                                    {(r) => (
                                        <Show
                                            when={r().safety}
                                            fallback={<p class="mood-note">No mood trace: {r().reason}</p>}
                                        >
                                            <SafetyNote entryId={e().id} onAnalyse={() => reanalyse()} />
                                        </Show>
                                    )}
                                </Show>
                                <Show when={analysis.error}>
                                    <p class="mood-note">No mood trace: {analysis.error?.message}</p>
                                </Show>
                            </Show>
                        </Show>
                        <div class="actions">
                            <Show
                                when={confirming()}
                                fallback={
                                    <>
                                        <span class="meta">
                                            Written at {time(new Date(e().created_at))}, {plural(e().word_count, 'word')}
                                        </span>
                                        <A href={`/entries/${e().id}/edit`} class="btn">Edit</A>
                                        <button class="btn" onClick={() => setConfirming(true)}>Delete</button>
                                    </>
                                }
                            >
                                <div class="confirm" role="alertdialog" aria-label="Delete this entry">
                                    <p>Delete this entry? This can’t be undone.</p>
                                    <button class="btn" onClick={() => setConfirming(false)} autofocus>Keep entry</button>
                                    <button class="btn btn-danger" onClick={remove}>Delete entry</button>
                                </div>
                            </Show>
                            <Show when={error()}><p class="notice">{error()}</p></Show>
                        </div>
                    </article>
                )}
            </Show>
        </Show>
    );
}
