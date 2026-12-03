import { createSignal } from 'solid-js';

export type Session = 'loading' | 'out' | 'in' | 'offline';
export type Legacy = 'none' | 'plain' | 'encrypted';

export const [session, setSession] = createSignal<Session>('loading');
export const [username, setUsername] = createSignal<string | null>(null);
export const [hasAccounts, setHasAccounts] = createSignal(false);
export const [legacy, setLegacy] = createSignal<Legacy>('none');
export const [minPassword, setMinPassword] = createSignal(8);

/** Pages with unsaved text register a flush so logging out never loses writing. */
const flushers = new Set<() => Promise<unknown>>();
export const beforeLogout = (fn: () => Promise<unknown>) => {
    flushers.add(fn);
    return () => flushers.delete(fn);
};

interface AuthStatus {
    status: 'in' | 'out';
    username: string | null;
    has_accounts: boolean;
    legacy: Legacy;
    min_password: number;
}

function apply(s: AuthStatus) {
    setSession(s.status);
    setUsername(s.username);
    setHasAccounts(s.has_accounts);
    setLegacy(s.legacy);
    setMinPassword(s.min_password);
}

async function post(path: string, body?: unknown) {
    const res = await fetch(`/api/auth${path}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: body ? JSON.stringify(body) : undefined,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `Request failed (${res.status})`);
    apply(data);
}

export async function refreshSession() {
    try {
        const res = await fetch('/api/auth');
        apply(await res.json());
    } catch {
        setSession('offline');
    }
}

export const register = (username: string, password: string) => post('/register', { username, password });
export const claimJournal = (username: string, password: string) => post('/claim', { username, password });
export const login = (username: string, password: string) => post('/login', { username, password });
export const deleteAccount = (password: string) => post('/delete-account', { password });

export async function logout() {
    await Promise.allSettled([...flushers].map((f) => f()));
    await post('/logout').catch(() => setSession('out'));
}
