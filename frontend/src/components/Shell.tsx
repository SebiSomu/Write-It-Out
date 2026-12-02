import { A, type RouteSectionProps } from '@solidjs/router';
import { createSignal, onCleanup, onMount } from 'solid-js';

/** Shared focus-mode flag: the Write page turns it on while you type. */
export const [writing, setWriting] = createSignal(false);

export default function Shell(props: RouteSectionProps) {
  onMount(() => {
    const wake = () => setWriting(false);
    window.addEventListener('pointermove', wake);
    onCleanup(() => window.removeEventListener('pointermove', wake));
  });

  return (
    <div class="shell" classList={{ 'is-writing': writing() }}>
      <a class="skip" href="#main">Skip to content</a>
      <header class="topbar">
        <A href="/" class="wordmark" end>Write It Out</A>
        <nav class="nav" aria-label="Main">
          <A href="/" end>Write</A>
          <A href="/entries">Entries</A>
          <A href="/settings">Settings</A>
        </nav>
      </header>
      <main id="main">{props.children}</main>
    </div>
  );
}
