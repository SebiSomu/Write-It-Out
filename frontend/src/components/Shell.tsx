import { A, useLocation, type RouteSectionProps } from '@solidjs/router';
import { createEffect, createSignal, onCleanup, onMount, Show } from 'solid-js';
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

    // "More" menu: closes on outside click, Escape and navigation.
    const MORE = ['/week', '/people', '/feelings', '/personal', '/settings'];
    const location = useLocation();
    const [more, setMore] = createSignal(false);
    const moreActive = () => MORE.some((p) => location.pathname.startsWith(p));
    let moreEl: HTMLDivElement | undefined;
    createEffect(() => { location.pathname; setMore(false); });
    onMount(() => {
        const away = (e: PointerEvent) => {
            if (more() && moreEl && !moreEl.contains(e.target as Node)) setMore(false);
        };
        const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') setMore(false); };
        document.addEventListener('pointerdown', away);
        document.addEventListener('keydown', esc);
        onCleanup(() => {
            document.removeEventListener('pointerdown', away);
            document.removeEventListener('keydown', esc);
        });
    });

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
                        <div class="more" ref={moreEl}>
                            <button
                                class="nav-btn"
                                classList={{ active: moreActive() }}
                                aria-haspopup="true"
                                aria-expanded={more()}
                                onClick={() => setMore(!more())}
                            >
                                More <span aria-hidden="true">▾</span>
                            </button>
                            <Show when={more()}>
                                <div class="more-menu">
                                    <A href="/week">This week</A>
                                    <A href="/people">People & topics</A>
                                    <A href="/feelings">Feelings</A>
                                    <A href="/personal">Personal model</A>
                                    <A href="/settings">Settings</A>
                                    <button onClick={logout} title={`Logged in as ${username()}`}>
                                        Log out
                                    </button>
                                </div>
                            </Show>
                        </div>
                    </nav>
                </Show>
            </header>
            <main id="main">
                <Show when={loggedIn()} fallback={<Unlock />}>{props.children}</Show>
            </main>
        </div>
    );
}
