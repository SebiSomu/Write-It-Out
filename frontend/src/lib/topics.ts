/*
 * Lemotif's 11 topics (F8). The ids are the dataset's; only the names shown are ours.
 * Lemotif calls one topic "god"; it covers faith and religion, so it's shown as "faith".
 */
export const TOPICS = [
    'exercise', 'family', 'food', 'friends', 'god', 'health', 'love', 'recreation', 'school', 'sleep', 'work',
] as const;

export type Topic = (typeof TOPICS)[number];

const NAMES: Record<string, string> = { god: 'faith', recreation: 'free time' };

export const topicName = (t: string) => NAMES[t] ?? t;
export const TopicTitle = (t: string) => {
    const n = topicName(t);
    return n.charAt(0).toUpperCase() + n.slice(1);
};

/** The model's topics with the writer's corrections applied; corrections win. */
export function finalTopics(found: string[], overrides: Record<string, boolean>): string[] {
    const all = new Set([...found, ...Object.keys(overrides)]);
    return TOPICS.filter((t) => all.has(t) && (overrides[t] ?? found.includes(t)));
}
