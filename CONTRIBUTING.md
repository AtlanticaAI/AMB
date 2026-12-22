# Contributing to AMB (`atlantica-amb`)

We welcome contributions from Moroccan linguists, native Darija and Tamazight speakers (Tachelhit, Tarifit, Central Atlas, Standard Amazigh), and ML evaluation engineers.

## Ways to contribute

- **New evaluation cases**: Submit PRs adding culturally grounded Darija (Arabic script & Arabizi), Tamazight (Tifinagh, Latin, Arabic), or Moroccan French/Arabic code-switching cases with clear rubrics or deterministic checks.
- **Native speaker spot-checks**: Review draft cases in `data/amb-v0.1-public.jsonl` and report dialectal or orthographic improvements, including valid spellings that the automatic checks reject. A case reviewed by a native speaker gets `"native_review": "done"` in its `metadata`, with the reviewer in `reviewer`.
- **Harness improvements**: Keep `atlantica_amb/` **zero-dependency** (Python 3.10+ standard library only) so any researcher can clone and run evaluations reproducibly.

## Guidelines

1. Never include copyrighted, private, or personally identifiable text in benchmark cases.
2. Run all tests and dataset validation before opening a PR:
   ```bash
   python3 -m unittest discover -s tests -v
   python3 -m atlantica_amb validate data/amb-v0.1-public.jsonl
   ```
3. After changing the dataset, update `version` and `sha256` in `data/MANIFEST.json`; `validate` fails if the hash does not match.
4. All contributions are licensed under the [Apache License 2.0](LICENSE).

For questions or institutional evaluation partnerships, reach us at `contact@atlantica.ma`.
