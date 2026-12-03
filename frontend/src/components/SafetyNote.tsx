import { createSignal, Show } from 'solid-js';
import { api } from '../lib/api';

/*
 * F13: shown instead of any analysis when an entry may be about hurting yourself or not wanting
 * to be alive (app/safety.py). The check runs on this computer; the link is a plain link with
 * nothing from the entry in it.
 */
export const HELPLINE = 'https://findahelpline.com';

export default function SafetyNote(props: { entryId: number; onAnalyse?: () => unknown }) {
    const [busy, setBusy] = createSignal(false);
    const [error, setError] = createSignal('');

    const analyse = async () => {
        setBusy(true);
        setError('');
        try {
            await api.setSafety(props.entryId, true);
            await props.onAnalyse?.();
        } catch (e) {
            setError((e as Error).message);
        } finally {
            setBusy(false);
        }
    };

    return (
        <aside class="safety" role="note" aria-label="Support">
            <p class="safety-lead">
                Some of what you wrote sounds like you might be thinking about hurting yourself or not wanting to be
                alive.
            </p>
            <p>
                If that’s where you are, you don’t have to carry it alone. Talking to someone can help, even right now.{' '}
                <a href={HELPLINE} target="_blank" rel="noreferrer">Find A Helpline</a> lists free, confidential
                phone, text and chat lines in your country. If you might act on these thoughts soon, call your local
                emergency number now.
            </p>
            <p class="safety-quiet">
                The app won’t chart, sort or prompt from this entry. The check ran on this computer and nothing about it
                was sent anywhere.
            </p>
            <Show when={props.onAnalyse}>
                <p class="safety-quiet">
                    If this entry is about something else, like a film or someone else’s story,{' '}
                    <button class="link-btn" onClick={analyse} disabled={busy()}>
                        {busy() ? 'reading the entry…' : 'analyse it as usual'}
                    </button>
                    {busy() ? '' : '.'}
                </p>
            </Show>
            <Show when={error()}>
                <p class="notice">{error()}</p>
            </Show>
        </aside>
    );
}
