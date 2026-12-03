/*
 * F6 thinking patterns (experimental). Ids match writeitout_ml/patterns.py; the names and
 * one-line descriptions are ours, following Burns' list as used by the Therapist Q&A annotators.
 */
export const PATTERNS: Record<string, { name: string; about: string }> = {
    all_or_nothing: { name: 'All-or-nothing thinking', about: 'Seeing it as all good or all bad, with nothing in between.' },
    overgeneralization: { name: 'Overgeneralizing', about: 'One event read as a rule: “always”, “never”, “everyone”.' },
    mental_filter: { name: 'Mental filter', about: 'Dwelling on the negatives and setting the positives aside.' },
    should: { name: 'Should statements', about: 'Fixed rules about how you or others must be.' },
    labeling: { name: 'Labeling', about: 'Summing up a person, often yourself, in one word.' },
    personalization: { name: 'Personalizing or blaming', about: 'Taking the blame, or giving it, for something with many causes.' },
    magnification: { name: 'Magnifying', about: 'Making something bigger or more final than it is.' },
    emotional_reasoning: { name: 'Emotional reasoning', about: '“I feel it, so it must be true.”' },
    mind_reading: { name: 'Mind reading', about: 'Assuming you know what others think or why they did something.' },
    fortune_telling: { name: 'Fortune telling', about: 'Predicting that things will go badly.' },
};
