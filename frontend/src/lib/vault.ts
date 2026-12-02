import { createSignal } from 'solid-js';

export type VaultStatus = 'loading' | 'new' | 'locked' | 'unlocked' | 'offline';

export const [vault, setVault] = createSignal<VaultStatus>('loading');
export const [minLength, setMinLength] = createSignal(8);

/** Pages with unsaved text register a flush so locking never loses writing. */
const flushers = new Set<() => Promise<unknown>>();
export const beforeLock = (fn: () => Promise<unknown>) => {
  flushers.add(fn);
  return () => flushers.delete(fn);
};

async function post(path: string, body?: unknown) {
  const res = await fetch(`/api/vault${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `Request failed (${res.status})`);
  setVault(data.status);
}

export async function refreshVault() {
  try {
    const res = await fetch('/api/vault');
    const data = await res.json();
    setMinLength(data.min_length);
    setVault(data.status);
  } catch {
    setVault('offline');
  }
}

export const setupPassphrase = (passphrase: string) => post('/setup', { passphrase });
export const unlockJournal = (passphrase: string) => post('/unlock', { passphrase });

export async function lockJournal() {
  await Promise.allSettled([...flushers].map((f) => f()));
  await post('/lock').catch(() => setVault('locked'));
}
