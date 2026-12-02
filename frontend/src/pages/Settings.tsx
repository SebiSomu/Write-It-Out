import { createResource, createSignal, Show } from 'solid-js';
import { api } from '../lib/api';
import { deleteAccount, username } from '../lib/vault';

export default function Settings() {
  const [confirmText, setConfirmText] = createSignal('');
  const [accountPass, setAccountPass] = createSignal('');
  const [message, setMessage] = createSignal('');
  const [error, setError] = createSignal('');
  const [profile] = createResource(api.profile);
  const [firstName, setFirstName] = createSignal<string | null>(null);
  const nameValue = () => firstName() ?? profile()?.first_name ?? '';

  const saveName = async (e: Event) => {
    e.preventDefault();
    setError('');
    try {
      const p = await api.setProfile(nameValue());
      setFirstName(p.first_name);
      setMessage(p.first_name ? `Your name is set to ${p.first_name}.` : 'Your name is cleared.');
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const exportAll = async () => {
    setError('');
    try {
      const data = await api.exportAll();
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = Object.assign(document.createElement('a'), {
        href: url,
        download: `write-it-out-${new Date().toISOString().slice(0, 10)}.json`,
      });
      a.click();
      URL.revokeObjectURL(url);
      setMessage('Exported. Check your downloads folder.');
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const deleteAll = async () => {
    setError('');
    try {
      await api.removeAll();
      setConfirmText('');
      setMessage('All entries deleted.');
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <>
      <h1 class="page-title">Settings</h1>
      <p class="lede">Logged in as {username()}. Your entries are encrypted with your password and stored only on this computer.</p>

      <section class="setting">
        <h2>Your first name</h2>
        <p>Optional. Used only to count when you write about yourself by name (see “Language” on an entry). Stored encrypted with your entries.</p>
        <form class="row" onSubmit={saveName}>
          <label for="first-name" class="skip">First name</label>
          <input id="first-name" class="input" value={nameValue()} onInput={(e) => setFirstName(e.currentTarget.value)}
            maxLength={40} autocomplete="given-name" placeholder="First name" />
          <button class="btn" type="submit">Save name</button>
        </form>
      </section>

      <section class="setting">
        <h2>Export entries</h2>
        <p>Download every entry as a JSON file. The file isn’t encrypted, so keep it somewhere safe.</p>
        <button class="btn" onClick={exportAll}>Export entries</button>
      </section>

      <section class="setting">
        <h2>Delete all entries</h2>
        <p>Removes every entry from this computer. This can’t be undone, so export first if you want a copy.</p>
        <div class="field">
          <label for="confirm-delete" class="skip">Type delete to confirm</label>
          <input
            id="confirm-delete"
            class="input"
            placeholder="Type delete to confirm"
            value={confirmText()}
            onInput={(e) => setConfirmText(e.currentTarget.value)}
            autocomplete="off"
          />
          <button class="btn btn-danger" disabled={confirmText().trim() !== 'delete'} onClick={deleteAll}>
            Delete all entries
          </button>
        </div>
      </section>

      <section class="setting">
        <h2>Delete account</h2>
        <p>Deletes this account and all its entries from this computer. This can’t be undone. Enter your password to confirm.</p>
        <form class="field" onSubmit={async (e) => {
          e.preventDefault(); setError('');
          try { await deleteAccount(accountPass()); } catch (err) { setError((err as Error).message); setAccountPass(''); }
        }}>
          <label for="account-pass" class="skip">Password</label>
          <input id="account-pass" class="input" type="password" placeholder="Password" autocomplete="current-password"
            value={accountPass()} onInput={(e) => setAccountPass(e.currentTarget.value)} />
          <button class="btn btn-danger" type="submit" disabled={!accountPass()}>Delete account</button>
        </form>
      </section>

      <Show when={message()}><p role="status" class="meta">{message()}</p></Show>
      <Show when={error()}><p class="notice">{error()}</p></Show>
    </>
  );
}
