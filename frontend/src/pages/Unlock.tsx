import { createSignal, Match, Show, Switch } from 'solid-js';
import {
    claimJournal, hasAccounts, legacy, login, minPassword, refreshSession, register, session,
} from '../lib/vault';

type Mode = 'login' | 'register';

export default function Unlock() {
    const [mode, setMode] = createSignal<Mode>('login');
    const [name, setName] = createSignal('');
    const [pass, setPass] = createSignal('');
    const [confirm, setConfirm] = createSignal('');
    const [error, setError] = createSignal('');
    const [busy, setBusy] = createSignal(false);

    // What this screen is for, from the backend's state.
    const claiming = () => !hasAccounts() && legacy() === 'encrypted';
    const creating = () => claiming() || (!hasAccounts() ? true : mode() === 'register');
    const adopting = () => !hasAccounts() && legacy() === 'plain';

    const ready = () => {
        if (!name().trim() || !pass()) return false;
        if (claiming()) return true;
        return creating() ? pass().length >= minPassword() && pass() === confirm() : true;
    };

    const submit = async (e: Event) => {
        e.preventDefault();
        if (!ready() || busy()) return;
        setBusy(true);
        setError('');
        try {
            if (claiming()) await claimJournal(name().trim(), pass());
            else if (creating()) await register(name().trim(), pass());
            else await login(name().trim(), pass());
        } catch (err) {
            setError((err as Error).message);
            setPass('');
            setConfirm('');
        } finally {
            setBusy(false);
        }
    };

    const switchMode = (m: Mode) => { setMode(m); setError(''); setPass(''); setConfirm(''); };

    const title = () => (claiming() ? 'Move your journal into an account' : creating() ? 'Create your account' : 'Log in');
    const action = () => (claiming() ? 'Create account' : creating() ? 'Create account' : 'Log in');

    return (
        <Switch>
            <Match when={session() === 'loading'}>{null}</Match>
            <Match when={session() === 'offline'}>
                <h1 class="page-title">Can’t reach your journal</h1>
                <p class="lede">The journal service isn’t running. Start the backend, then try again.</p>
                <button class="btn" onClick={refreshSession}>Try again</button>
            </Match>
            <Match when={true}>
                <form class="unlock" onSubmit={submit}>
                    <h1 class="page-title">{title()}</h1>
                    <Show when={claiming()}>
                        <p class="lede">
                            Choose a username. Use the passphrase you set before as the password: it becomes the
                            password for this account.
                        </p>
                    </Show>
                    <Show when={!claiming() && creating()}>
                        <p class="lede">
                            This account exists only on this computer. Your entries are encrypted with your
                            password, so if you forget it they can’t be recovered: there is no reset.
                            <Show when={adopting()}> Your existing entries will move into this account.</Show>
                        </p>
                    </Show>

                    <label class="field-label" for="username">Username</label>
                    <input
                        id="username" class="input input-wide" autocomplete="username" spellcheck={false}
                        autocapitalize="none" value={name()} onInput={(e) => setName(e.currentTarget.value)}
                        ref={(el) => queueMicrotask(() => el.focus())}
                    />

                    <label class="field-label" for="pass">{claiming() ? 'Existing passphrase' : 'Password'}</label>
                    <input
                        id="pass" class="input input-wide" type="password"
                        autocomplete={creating() && !claiming() ? 'new-password' : 'current-password'}
                        value={pass()} onInput={(e) => setPass(e.currentTarget.value)}
                    />
                    <Show when={creating() && !claiming()}>
                        <p class="meta">At least {minPassword()} characters. A few unrelated words is easy to remember and hard to guess.</p>
                        <label class="field-label" for="confirm">Repeat password</label>
                        <input
                            id="confirm" class="input input-wide" type="password" autocomplete="new-password"
                            value={confirm()} onInput={(e) => setConfirm(e.currentTarget.value)}
                        />
                        <Show when={confirm() && pass() !== confirm()}>
                            <p class="notice">The passwords don’t match.</p>
                        </Show>
                    </Show>

                    <div class="unlock-actions">
                        <button class="btn btn-primary" type="submit" disabled={!ready() || busy()}>
                            {busy() ? (creating() ? 'Encrypting…' : 'Logging in…') : action()}
                        </button>
                        <Show when={hasAccounts()}>
                            <button
                                type="button" class="link-btn"
                                onClick={() => switchMode(mode() === 'login' ? 'register' : 'login')}
                            >
                                {mode() === 'login' ? 'Create an account' : 'I already have an account'}
                            </button>
                        </Show>
                        <Show when={error()}><p class="notice" role="alert">{error()}</p></Show>
                    </div>
                </form>
            </Match>
        </Switch>
    );
}
