import { createSignal, Show } from 'solid-js';
import { api } from '../lib/api';

export default function Settings() {
  const [confirmText, setConfirmText] = createSignal('');
  const [message, setMessage] = createSignal('');
  const [error, setError] = createSignal('');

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
      <p class="lede">Your entries are encrypted with your passphrase and stored only on this computer.</p>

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

      <Show when={message()}><p role="status" class="meta">{message()}</p></Show>
      <Show when={error()}><p class="notice">{error()}</p></Show>
    </>
  );
}
