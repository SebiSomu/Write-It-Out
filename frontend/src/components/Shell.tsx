import { A, type RouteSectionProps } from '@solidjs/router';
import { createSignal, onCleanup, onMount, Show } from 'solid-js';
import { logout, refreshSession, session, username } from '../lib/vault';
import Unlock from '../pages/Unlock';

/** Shared focus-mode flag: the Write page turns it on while you type. */
export const [writing, setWriting] = createSignal(false);

const IDLE_MS = 15 * 60 * 1000; // matches the backend's idle logout

export default function Shell(props: RouteSectionProps) {
    let idle: number | undefined;
    const resetIdle = () => {
        window.clearTimeout(idle);
        if (session() === 'in') idle = window.setTimeout(logout, IDLE_MS);
    };

    onMount(() => {
        refreshSession();
        const wake = () => { setWriting(false); resetIdle(); };
        window.addEventListener('pointermove', wake);
        window.addEventListener('keydown', resetIdle);
        onCleanup(() => {
            window.removeEventListener('pointermove', wake);
            window.removeEventListener('keydown', resetIdle);
            window.clearTimeout(idle);
        });
    });

    const loggedIn = () => session() === 'in';

    return (
        <div class="shell" classList={{ 'is-writing': writing() && loggedIn() }}>
            <a class="skip" href="#main">Skip to content</a>
            <header class="topbar">
                <A href="/" class="wordmark" end>Write It Out</A>
                <Show when={loggedIn()}>
                    <nav class="nav" aria-label="Main">
                        <A href="/" end>Write</A>
                        <A href="/entries">Entries</A>
                        <A href="/timeline">Timeline</A>
                        <A href="/people">People & topics</A>
                        <A href="/feelings">Feelings</A>
                        <A href="/settings">Settings</A>
                        <button class="nav-btn" onClick={logout} title={`Logged in as ${username()}`}>
                            Log out
                        </button>
                    </nav>
                </Show>
            </header>
            <main id="main">
                <Show when={loggedIn()} fallback={<Unlock />}>{props.children}</Show>
            </main>
        </div>
    );
}
