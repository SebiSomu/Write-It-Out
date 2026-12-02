import { A, useNavigate, useParams } from '@solidjs/router';
import { createResource, createSignal, Show } from 'solid-js';
import { api } from '../lib/api';
import Markers from '../components/Markers';
import { longDate, plural, time } from '../lib/dates';

export default function EntryPage() {
  const params = useParams();
  const navigate = useNavigate();
  const [entry] = createResource(() => Number(params.id), api.get);
  const [feeling] = createResource(() => Number(params.id), api.getFeeling);
  const [confirming, setConfirming] = createSignal(false);
  const [error, setError] = createSignal('');

  const remove = async () => {
    try {
      await api.remove(Number(params.id));
      navigate('/entries', { replace: true });
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <Show when={!entry.error} fallback={<p class="notice page-title">{entry.error?.message}</p>}>
      <Show when={entry()}>
        {(e) => (
          <article>
            <p class="note-date">{longDate(new Date(e().created_at))}</p>
            <h1 class="note-title note-title-read">{e().title || 'Untitled'}</h1>
            <div class="reading">{e().body}</div>
            <Show when={e().status === 'done' && !feeling.loading}>
              <p class="felt">
                <Show when={feeling()} fallback={<A href={`/entries/${e().id}/feel`}>Name the feeling</A>}>
                  {(f) => <>Felt <span class="felt-word">{f().word}</span> <A href={`/entries/${e().id}/feel`}>Change</A></>}
                </Show>
              </p>
            </Show>
            <Show when={e().status === 'done'}><Markers entryId={e().id} /></Show>
            <div class="actions">
              <Show
                when={confirming()}
                fallback={
                  <>
                    <span class="meta">
                      Written at {time(new Date(e().created_at))}, {plural(e().word_count, 'word')}
                    </span>
                    <A href={`/entries/${e().id}/edit`} class="btn">Edit</A>
                    <button class="btn" onClick={() => setConfirming(true)}>Delete</button>
                  </>
                }
              >
                <div class="confirm" role="alertdialog" aria-label="Delete this entry">
                  <p>Delete this entry? This can’t be undone.</p>
                  <button class="btn" onClick={() => setConfirming(false)} autofocus>Keep entry</button>
                  <button class="btn btn-danger" onClick={remove}>Delete entry</button>
                </div>
              </Show>
              <Show when={error()}><p class="notice">{error()}</p></Show>
            </div>
          </article>
        )}
      </Show>
    </Show>
  );
}
