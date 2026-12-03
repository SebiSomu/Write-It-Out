const locale = 'en-GB';

export const longDate = (d: Date) =>
    d.toLocaleDateString(locale, { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' });

export const monthYear = (d: Date) => d.toLocaleDateString(locale, { month: 'long', year: 'numeric' });
export const weekdayShort = (d: Date) => d.toLocaleDateString(locale, { weekday: 'short' });
export const time = (d: Date) => d.toLocaleTimeString(locale, { hour: '2-digit', minute: '2-digit' });

export const countWords = (text: string) => (text.trim() ? text.trim().split(/\s+/).length : 0);
// "1 entry", "2 entries", "3 words". Consonant + y becomes -ies; everything else adds -s.
export const plural = (n: number, word: string) =>
    `${n} ${n === 1 ? word : /[^aeiou]y$/.test(word) ? `${word.slice(0, -1)}ies` : `${word}s`}`;
