import { A, type RouteSectionProps } from '@solidjs/router';
import { createSignal, onCleanup, onMount, Show } from 'solid-js';
import { lockJournal, refreshVault, vault } from '../lib/vault';
import Unlock from '../pages/Unlock';

/** Shared focus-mode flag: the Write page turns it on while you type. */
export const [writing, setWriting] = createSignal(false);

const IDLE_MS = 15 * 60 * 1000; // matches the backend's idle lock

export default function Shell(props: RouteSectionProps) {
  let idle: number | undefined;
  const resetIdle = () => {
    window.clearTimeout(idle);
    if (vault() === 'unlocked') idle = window.setTimeout(lockJournal, IDLE_MS);
  };

  onMount(() => {
    refreshVault();
    const wake = () => { setWriting(false); resetIdle(); };
    window.addEventListener('pointermove', wake);
    window.addEventListener('keydown', resetIdle);
    onCleanup(() => {
      window.removeEventListener('pointermove', wake);
      window.removeEventListener('keydown', resetIdle);
      window.clearTimeout(idle);
    });
  });

  const unlocked = () => vault() === 'unlocked';

  return (
    <div class="shell" classList={{ 'is-writing': writing() && unlocked() }}>
      <a class="skip" href="#main">Skip to content</a>
      <header class="topbar">
        <A href="/" class="wordmark" end>Write It Out</A>
        <Show when={unlocked()}>
          <nav class="nav" aria-label="Main">
            <A href="/" end>Write</A>
            <A href="/entries">Entries</A>
            <A href="/settings">Settings</A>
            <button class="nav-btn" onClick={lockJournal}>Lock</button>
          </nav>
        </Show>
      </header>
      <main id="main">
        <Show when={unlocked()} fallback={<Unlock />}>{props.children}</Show>
      </main>
    </div>
  );
}
