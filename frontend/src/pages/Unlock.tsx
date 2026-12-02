import { createSignal, Match, Show, Switch } from 'solid-js';
import { minLength, refreshVault, setupPassphrase, unlockJournal, vault } from '../lib/vault';

export default function Unlock() {
  const [pass, setPass] = createSignal('');
  const [confirm, setConfirm] = createSignal('');
  const [error, setError] = createSignal('');
  const [busy, setBusy] = createSignal(false);

  const isNew = () => vault() === 'new';
  const ready = () =>
    isNew() ? pass().length >= minLength() && pass() === confirm() : pass().length > 0;

  const submit = async (e: Event) => {
    e.preventDefault();
    if (!ready() || busy()) return;
    setBusy(true);
    setError('');
    try {
      await (isNew() ? setupPassphrase(pass()) : unlockJournal(pass()));
    } catch (err) {
      setError((err as Error).message);
      setPass('');
    } finally {
      setBusy(false);
    }
  };

  return (
    <Switch>
      <Match when={vault() === 'loading'}>{null}</Match>
      <Match when={vault() === 'offline'}>
        <h1 class="page-title">Can’t reach your journal</h1>
        <p class="lede">The journal service isn’t running. Start the backend, then try again.</p>
        <button class="btn" onClick={refreshVault}>Try again</button>
      </Match>
      <Match when={true}>
        <form class="unlock" onSubmit={submit}>
          <h1 class="page-title">{isNew() ? 'Set a passphrase' : 'Unlock your journal'}</h1>
          <Show
            when={isNew()}
            fallback={<p class="lede">Enter your passphrase to read and write entries.</p>}
          >
            <p class="lede">
              Your entries are encrypted with this passphrase. If you forget it, they can’t be
              recovered: there is no reset.
            </p>
          </Show>

          <label class="field-label" for="pass">Passphrase</label>
          <input
            id="pass"
            class="input input-wide"
            type="password"
            autocomplete={isNew() ? 'new-password' : 'current-password'}
            value={pass()}
            onInput={(e) => setPass(e.currentTarget.value)}
            ref={(el) => queueMicrotask(() => el.focus())}
          />
          <Show when={isNew()}>
            <p class="meta">At least {minLength()} characters. A few unrelated words is easy to remember and hard to guess.</p>
            <label class="field-label" for="confirm">Repeat passphrase</label>
            <input
              id="confirm"
              class="input input-wide"
              type="password"
              autocomplete="new-password"
              value={confirm()}
              onInput={(e) => setConfirm(e.currentTarget.value)}
            />
            <Show when={confirm() && pass() !== confirm()}>
              <p class="notice">The passphrases don’t match.</p>
            </Show>
          </Show>

          <div class="unlock-actions">
            <button class="btn btn-primary" type="submit" disabled={!ready() || busy()}>
              {busy() ? (isNew() ? 'Encrypting…' : 'Unlocking…') : isNew() ? 'Set passphrase' : 'Unlock'}
            </button>
            <Show when={error()}><p class="notice" role="alert">{error()}</p></Show>
          </div>
        </form>
      </Match>
    </Switch>
  );
}
