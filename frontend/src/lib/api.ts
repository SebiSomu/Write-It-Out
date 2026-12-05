import { setSession } from './vault';

export type Status = 'draft' | 'done';

export interface Entry {
    id: number;
    title: string;
    body: string;
    status: Status;
    created_at: string;
    updated_at: string;
    word_count: number;
}

export interface EntrySummary {
    id: number;
    title: string;
    status: Status;
    created_at: string;
    updated_at: string;
    word_count: number;
    excerpt: string;
    feeling: string | null;
}

export interface FeelingWord {
    word: string;
    valence: number | null;
    arousal: number | null;
    quadrant: string | null;
    /** How We Feel grid cell: pleasantness 1-12 (left to right), energy 1-12 (bottom to top). */
    col: number | null;
    row: number | null;
}

export interface Vocabulary {
    /** 'grid': the How We Feel grid file; 'lexicon': the fallback list placed by NRC VAD. */
    source: 'grid' | 'lexicon';
    grid_size: number | null;
    lexicon: string | null;
    words: FeelingWord[];
    unplaced: string[];
}

export interface MonthVocabulary {
    month: string;
    labels: number;
    distinct: number;
    entropy_bits: number | null;
    words: { word: string; count: number }[];
    new_words: string[];
}

export interface VocabularyStats {
    total: { labels: number; distinct: number; entropy_bits: number | null };
    months: MonthVocabulary[];
    min_for_entropy: number;
}

export interface Marker {
    key: 'i_me' | 'my' | 'absolutist' | 'own_name';
    label: string;
    count: number;
    per_100: number;
    words: { word: string; count: number }[];
    spans: [number, number][];
    baseline: { entries: number; days: number; mean_per_100: number; sd: number } | null;
    z: number | null;
    comparison: 'higher' | 'lower' | 'usual' | null;
}

export interface Markers {
    words: number;
    min_words: number;
    min_baseline_entries: number;
    baseline_candidates: number;
    markers: Marker[];
}

export interface Feeling {
    entry_id: number;
    word: string;
    source: 'list' | 'own';
    valence: number | null;
    arousal: number | null;
    created_at: string;
}

export interface AnalyzedSentence {
    start: number;
    end: number;
    valence?: number;
    arousal?: number;
    emotions?: { label: string; p: number; above?: boolean }[];
}

interface ModelAbout {
    name: string;
    trained_on: string | null;
    epoch: number | null;
    dev: Record<string, unknown> | null;
}

export interface EntryTopic {
    topic: string;
    score: number;
    threshold: number;
    start: number;
    end: number;
}

export interface LoopEntry {
    id: number;
    title: string;
    created_at: string;
    valence: number;
    action_per_100: number;
}

export interface Loop {
    anchor: number;
    entries: LoopEntry[];
    shared: string[];
    days: number;
    similar_cut: number;
    action: { per_100: number; baseline_median: number; baseline_entries: number; words: { word: string; count: number }[] };
    prompt: string;
}

export interface LoopSettings {
    window_days: number;
    recent_days: number;
    min_entries: number;
    top_share: number;
    floor: number;
    pair_days: number;
    min_shared: number;
    negative: number;
    min_baseline: number;
    min_words: number;
}

export type Loops =
    | { available: false; reason: string }
    | { available: true; loops: Loop[]; usable: number; settings: LoopSettings; dismissed: number[]; missing: number[] };

export interface EntryPattern {
    pattern: string;
    p: number;
    threshold: number;
    start: number;
    end: number;
}

export interface EntryNeeds {
    labels: Record<string, { score: number; start: number; end: number }>;
    default_threshold: number;
}

export interface NeedThreshold {
    threshold: number;
    source: 'default' | 'yours';
    answers: number;
    fits: number;
    doesnt_fit: number;
    agrees_default: number | null;
    agrees: number | null;
}

export interface NeedView {
    thresholds: Record<string, NeedThreshold>;
    answers: Record<string, boolean>;
    min_answers: number;
    min_each: number;
}

/** F5: feeling words suggested from the entry's wording (backend/app/emotions.py). */
export interface FeelingHints {
    model: string;
    hints: { emotion: string; words: string[]; sentences: { start: number; end: number; p: number }[] }[];
    usable: { emotion: string; precision: number; support: number }[];
    rule: { min_precision: number; min_support: number };
    missing_dev_scores: boolean;
}

export interface TopicLabelState {
    total: number;
    labelled: number;
    stale: number[];
    queue: number[];
    topics: string[];
}

export interface TopicScore {
    precision: number;
    recall: number;
    f1: number;
    support: number;
    predicted: number;
}

export type TopicEvaluation =
    | {
            available: true;
            model: string;
            missing: number[];
            metrics: {
                n: number;
                macro_f1: number | null;
                macro_over: number;
                micro_f1: number;
                exact_match: number;
                macro_f1_ci: [number, number] | null;
                micro_f1_ci: [number, number] | null;
                too_few: string[];
                min_support: number;
                per_topic: Record<string, TopicScore>;
            } | null;
            disagreements: { id: number; title: string; model: string[]; yours: string[] }[];
            reference: { macro_f1: number; on: string } | null;
        }
    | { available: false; reason: string };

export type AnalysisPart = 'mood' | 'emotions' | 'topics' | 'patterns' | 'needs';
/** Everything but needs, which is by far the slowest (24 NLI passes per sentence). */
export const FAST_PARTS: AnalysisPart[] = ['mood', 'emotions', 'topics', 'patterns'];

export type Analysis =
    | {
            available: true;
            models: { mood: string | null; emotions: string | null; topics: string | null; patterns?: string | null; needs?: string | null };
            sentences: AnalyzedSentence[];
            entry: { valence: number; arousal: number } | null;
            shift: { valence: number; arousal: number } | null;
            topics: EntryTopic[] | null;
            topic_overrides: Record<string, boolean>;
            about: { mood?: ModelAbout; emotions?: ModelAbout; topics?: ModelAbout };
            personal: { valence: number; reads: string; base: number; labels: number } | null;
            safety_overridden: boolean;
            patterns?: EntryPattern[] | null;
            pattern_dismissed: { pattern: string; start: number; end: number }[];
            needs?: EntryNeeds | null;
            need_view?: NeedView | null;
            feeling_hints?: FeelingHints | null;
            pending?: AnalysisPart[];
        }
    | { available: false; reason: string; safety?: boolean };

export interface TimelinePoint {
    id: number;
    title: string;
    created_at: string;
    words: number;
    feeling: { word: string; valence: number | null; arousal: number | null } | null;
    mood: { valence: number; sentences: number } | null;
}

export interface Timeline {
    available: boolean;
    reason: string | null;
    models: { mood: string | null; emotions: string | null } | null;
    entries: TimelinePoint[];
    missing: number[];
}

export interface PersonMood {
    n_with: number;
    n_without: number;
    tested: boolean;
    diff?: number;
    ci?: [number, number];
    p?: number;
    q?: number;
    clear?: boolean;
}

export interface Person {
    key: string;
    name: string;
    spellings: string[];
    merged: string[];
    entries: { id: number; title: string; created_at: string }[];
    count: number;
    last: string;
    mood: PersonMood | null;
}

export type PeopleData =
    | {
            available: true;
            model: string;
            min_n: number;
            mood_available: boolean;
            mood_reason: string | null;
            analysed: number;
            missing: number[];
            people: Person[];
            hidden: { key: string; name: string }[];
        }
    | { available: false; reason: string };

export interface TopicGroup {
    topic: string;
    count: number;
    last: string | null;
    entries: { id: number; title: string; created_at: string }[];
    mood: PersonMood | null;
}

export type TopicsData =
    | {
            available: true;
            model: string;
            min_n: number;
            mood_available: boolean;
            analysed: number;
            missing: number[];
            topics: TopicGroup[];
        }
    | { available: false; reason: string };

export interface EntryRef {
    id: number;
    title: string;
    created_at: string;
}

export interface WeekMood {
    available: boolean;
    reason: string | null;
    week_n: number;
    baseline_n: number;
    min_week: number;
    min_baseline: number;
    level: number;
    comparison: 'more pleasant' | 'less pleasant' | 'about the same' | null;
    week_mean?: number;
    baseline_mean?: number;
    diff?: number;
    g?: number | null;
}

export interface WeekMarker {
    key: Marker['key'];
    label: string;
    per_100: number;
    words: { word: string; count: number }[];
    baseline: { entries: number; days: number; mean_per_100: number; sd: number };
    z: number | null;
    comparison: 'higher' | 'lower';
}

export type WeekPrompt =
    | { kind: 'distanced'; entry: EntryRef; name: string | null }
    | { kind: 'friend'; words: string[] }
    | { kind: 'expressive'; topic: string | null; count: number };

export interface Week {
    start: string;
    end: string;
    baseline_weeks: number;
    earliest: string | null;
    current: string;
    entries: EntryRef[];
    writing: { entries: number; words: number; days: number; baseline_entries: number };
    mood: WeekMood;
    lowest: EntryRef | null;
    feelings: { word: string; count: number; new: boolean }[];
    topics: { topic: string; count: number; new: boolean }[] | null;
    topics_reason: string | null;
    people: { key: string; name: string; count: number; new: boolean }[] | null;
    people_reason: string | null;
    markers: {
        words: number;
        min_words: number;
        min_baseline_entries: number;
        compared: boolean;
        changed: WeekMarker[];
    } | null;
    prompt: WeekPrompt;
    missing: number[];
}

export interface PersonalStep {
    id: number;
    created_at: string;
    labels_before: number;
    y: number;
    base: number;
    average: number | null;
    personal: number | null;
}

export interface Personal {
    available: boolean;
    reason: string | null;
    labels: number;
    no_number: number;
    usable_labels: number;
    missing: number[];
    min_fit: number;
    min_use: number;
    alpha: number;
    features: string[];
    coef: Record<string, number> | null;
    intercept: number | null;
    steps: PersonalStep[];
    curve: { labels: number; base: number; average: number; personal: number }[];
    summary: {
        n: number;
        mae_base: number;
        mae_average: number;
        mae_personal: number;
        diff_vs_base: number;
        ci_vs_base: [number, number] | null;
        diff_vs_average: number;
        ci_vs_average: [number, number] | null;
    } | null;
    used: boolean;
}

export class ApiError extends Error {
    constructor(public status: number, message: string) {
        super(message);
    }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
    let res: Response;
    try {
        res = await fetch(`/api${path}`, {
            ...init,
            headers: { 'Content-Type': 'application/json', ...init?.headers },
        });
    } catch {
        throw new ApiError(0, "Can't reach the journal service. Start the backend and try again.");
    }
    if (res.status === 423) {
        setSession('out');
        throw new ApiError(423, 'You’re logged out. Log in to continue.');
    }
    if (!res.ok) {
        const detail = await res.json().then((d) => d?.detail).catch(() => null);
        throw new ApiError(res.status, typeof detail === 'string' ? detail : `Request failed (${res.status})`);
    }
    return res.status === 204 ? (undefined as T) : res.json();
}

export const api = {
    list: (status?: Status) => request<EntrySummary[]>(`/entries${status ? `?status=${status}` : ''}`),
    get: (id: number) => request<Entry>(`/entries/${id}`),
    create: (title: string, body: string) => request<Entry>('/entries', { method: 'POST', body: JSON.stringify({ title, body }) }),
    update: (id: number, patch: { title?: string; body?: string; status?: Status }) => request<Entry>(`/entries/${id}`, { method: 'PATCH', body: JSON.stringify(patch) }),
    remove: (id: number) => request<void>(`/entries/${id}`, { method: 'DELETE' }),
    removeAll: () => request<void>('/entries?confirm=delete', { method: 'DELETE' }),
    exportAll: () => request<unknown>('/export'),
    topicLabels: () => request<TopicLabelState>('/topic-labels'),
    setTopicLabel: (id: number, topics: string[]) =>
        request<void>(`/topic-labels/${id}`, { method: 'PUT', body: JSON.stringify({ topics }) }),
    topicEvaluation: () => request<TopicEvaluation>('/topic-labels/evaluation'),
    feelings: () => request<Vocabulary>('/feelings'),
    vocabularyStats: (tzOffset: number) => request<VocabularyStats>(`/feelings/vocabulary?tz_offset=${tzOffset}`),
    markers: (id: number) => request<Markers>(`/entries/${id}/markers`),
    profile: () => request<{ first_name: string }>('/profile'),
    setProfile: (first_name: string) => request<{ first_name: string }>('/profile', { method: 'PUT', body: JSON.stringify({ first_name }) }),
    recentFeelings: () => request<string[]>('/feelings/recent'),
    getFeeling: (id: number) => request<Feeling | null>(`/entries/${id}/feeling`),
    setFeeling: (id: number, word: string) => request<Feeling>(`/entries/${id}/feeling`, { method: 'PUT', body: JSON.stringify({ word }) }),
    clearFeeling: (id: number) => request<void>(`/entries/${id}/feeling`, { method: 'DELETE' }),
    /** parts: compute only these if missing (the rest come back if cached, else in `pending`). */
    analysis: (id: number, parts?: AnalysisPart[]) =>
        request<Analysis>(`/entries/${id}/analysis${parts ? `?parts=${parts.join(',')}` : ''}`),
    timeline: () => request<Timeline>('/timeline'),
    people: () => request<PeopleData>('/people'),
    topics: () => request<TopicsData>('/topics'),
    personal: () => request<Personal>('/personal'),
    fixPattern: (id: number, pattern: string, start: number, end: number, dismissed: boolean) =>
        request<void>(`/entries/${id}/patterns`, { method: 'PUT', body: JSON.stringify({ pattern, start, end, dismissed }) }),
    answerNeed: (id: number, label: string, fits: boolean | null) =>
        request<void>(`/entries/${id}/needs`, { method: 'PUT', body: JSON.stringify({ label, fits }) }),
    loops: (entryId?: number) => request<Loops>(`/loops${entryId ? `?entry_id=${entryId}` : ''}`),
    fixLoop: (entries: number[], dismissed: boolean) =>
        request<void>('/loops', { method: 'PUT', body: JSON.stringify({ entries, dismissed }) }),
    safety: (id: number) => request<{ flagged: boolean; held: boolean }>(`/entries/${id}/safety`),
    setSafety: (id: number, analyse: boolean) =>
        request<{ flagged: boolean; held: boolean }>(`/entries/${id}/safety`, { method: 'PUT', body: JSON.stringify({ analyse }) }),
    week: (start: string | null, tzOffset: number) =>
        request<Week>(`/week?tz_offset=${tzOffset}${start ? `&start=${start}` : ''}`),
    fixTopic: (id: number, topic: string, present: boolean | null) =>
        request<void>(`/entries/${id}/topics`, { method: 'PUT', body: JSON.stringify({ topic, present }) }),
    mergePerson: (key: string, into: string) => request<void>('/people/merge', { method: 'POST', body: JSON.stringify({ key, into }) }),
    unmergePerson: (key: string) => request<void>('/people/unmerge', { method: 'POST', body: JSON.stringify({ key }) }),
    hidePerson: (key: string, hidden: boolean) => request<void>('/people/hidden', { method: 'POST', body: JSON.stringify({ key, hidden }) }),
};
