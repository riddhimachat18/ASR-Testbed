# Company vocabulary test set (Part J, step 3)

- `terms.csv`: the vocabulary. `group` is `company` (invented field-maintenance terms, built on the patterns the
  model fails on) or `librispeech` (words tiny and base got wrong on every or nearly every occurrence in
  test-clean, found with `scripts/hard_terms.py`). `say_as` tells the speech synthesizer how to pronounce a term;
  the written `term` is what the transcript must contain.
- `sentences.csv`: what is spoken. `kind` is `jargon` (contains terms) or `control` (contains none: checks that
  the vocabulary does not make the model write terms nobody said). `author` is who wrote the row.

## Adding sentences

Append rows with a new id (`j…`/`l…` for jargon, `c…` for control), the kind, the text and your name, then:

    python -m scripts.make_vocab_set --check

It finds the terms in each sentence, refuses a control sentence that contains a term or a jargon sentence
that contains none, and warns about terms with too few sentences.

## Building the audio (macOS)

    python -m scripts.make_vocab_set
    python -m scripts.import_librispeech --source data/vocab_set/tts --dataset-name vocab-tts

Real recordings: record sentences (Voice Memos is fine), name each file by its sentence id, one folder per
speaker (`vocab/recordings/<name>/j014.m4a`), then

    python -m scripts.make_vocab_set --recordings vocab/recordings
    python -m scripts.import_librispeech --source data/vocab_set/real --dataset-name vocab-real
