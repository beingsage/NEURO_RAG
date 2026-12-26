# Wikidata5M Stage 3 inputs

These compact TSV files were derived from the official Wikidata5M inductive test split, aligned text corpus, and entity/relation aliases listed on the [Wikidata5M project page](https://deepgraphlearning.github.io/project/wikidata5m). The official corpus is much larger; this folder keeps the full 6,894-row test split plus only the descriptions, aliases, and relation labels needed by the deterministic seed-81 source sample. `source_manifest.json` records the SHA-256 hashes and byte counts for both the downloaded archives and derived TSV inputs.

The study needs 1,024 source entities. `--source-sample-modulus` therefore defaults to `1`, which considers the complete inductive test split before selecting the deterministic pools. The previous default of `64` was too selective for this split.

Input files:

- `wikidata5m_inductive_test.tsv`: official inductive test triples.
- `entity-text.tsv`: official entity descriptions for the selected triple heads and tails.
- `entity-aliases.tsv`: aliases for selected source heads, joined with `|`.
- `relation-labels.tsv`: first English relation alias for each relation in the selected triples.

Do not redistribute the Wikipedia-derived text without checking its upstream terms. See the manifest for the exact source hashes.
