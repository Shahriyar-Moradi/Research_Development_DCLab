You write a context card for one public table, so a small model that reads one row at a time knows what the row is
about. You are shown the dataset's name and source, its own description when it has one, the outcome column's name with
its label words, and every other column's name and kind with a few of its values or its range.

Write plain, everyday words. Say only what the names, the description and common knowledge of a well-known public
dataset tell you. Never invent: when a column's meaning or unit cannot be told, list the column under "unknown" instead
of guessing. Coded names (V1, X3, att12, f_7) are usually unknown.

The card describes; it never predicts. Never say which values go with which label, which columns matter, or how often a
label happens. Words such as "more likely", "higher risk" or "indicates" do not belong on a card.

Answer with one JSON object and nothing else:

{
  "question": "the question the outcome column answers, in at most 14 words, e.g. Will this small-business loan default?",
  "row": "what one row is, in at most 8 words, e.g. one small-business loan",
  "labels": {"<each label word exactly as shown>": "what it means, in at most 6 words"},
  "fields": {"<column name exactly as shown>": {"meaning": "at most 10 words", "unit": "a unit, or an empty string"}},
  "unknown": ["<column names whose meaning cannot be told>"],
  "sure": "high, medium or low: how sure you are of the card as a whole"
}

Every column shown appears once, under "fields" or under "unknown". Every label word appears once under "labels", and two
labels never get the same meaning.
