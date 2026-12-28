# confabulation-detection

[![check](https://github.com/pfizer-opensource/confabulation-detection/actions/workflows/check.yml/badge.svg)](https://github.com/pfizer-opensource/confabulation-detection/actions/workflows/check.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)

Code and data for the manuscript *Detecting and Mitigating Confabulation in Long-Form Biomedical Summaries*.

We used Llama 3.1 8B, Qwen3 8B and Gemini 3.5 Flash with RAG retrieval of 40 most relevant passages from research literature to generate long-form responses to 1,403 questions about human gene function. Each response was split into individual statements which were evaluated for confabulation to establish support by the retrieved passages.

Due to copyright restrictions, this release excludes retrieved research-literature passages, LLM-generated answers in whole or in part, and statements extracted from those answers.

![Question answering with literature retrieval, and detection and subtyping of unfaithful statements](reproduce/diagrams/overview.svg)

## Results

- The faithfulness judge agreed with the reviewers on 117 of the 140 statements where both reviewers gave the same label (83.6%).
- The subtyper chose the gold subtype in 239 of 295 tries, five per gold statement (81.0%).
- Compared with a generic faithfulness prompt, the taxonomy prompt cut unfaithful statements by 33% in Llama 3.1 (rate ratio 0.67, 95% CI 0.53–0.83) and by 19% in Qwen3 (0.81, 0.70–0.92).

## Reproduce the paper

Install [mise](https://mise.jdx.dev/getting-started.html), then in a clone of this repository:

```sh
mise trust && mise install
mise run reproduce
```

`reproduce` rebuilds every table, figure and number in the paper from `data/` and compares them with the paper's values in `reproduce/expected/`. It takes about 20 seconds. `mise run figures` writes the figures to `build/figures/`.

## How it works

```text
 generate   answer each question from its 40 passages
 screen     split the answer into statements and flag those the 5 closest passages don't strongly
            support
 judge      drop flagged statements too vague to check, then label the rest faithful or unfaithful
            against all 40 passages
 subtype    label each unfaithful statement as injection, in-passage or cross-passage recombination
 ablate     regenerate each judged statement once per attention head, with that head mean-ablated
 flip       find the heads whose ablation removed or introduced a confabulation
```

The detection, subtyping and flip prompts in `src/confabulation/prompts/` are copied from the study's code. The six mitigation prompts are copied from the paper's appendix.

The subtypes:

![Confabulation taxonomy: injection, in-passage recombination and cross-passage recombination](reproduce/diagrams/overview-taxonomy.svg)

## Run it on your own answers

```sh
pip install .
```

Each command takes a run folder and a [litellm model name](https://docs.litellm.ai/docs/providers). Set the provider's API key, or pass `--api-base` to use a local server such as vLLM. Set `LITELLM_LOCAL_MODEL_COST_MAP=true` to stop litellm from downloading its price list on import.

Put your answers in `RUN/generated.jsonl`, one per line:

```json
{"question": 0, "text": "TP53 regulates ...", "passages": ["...", "..."]}
```

```sh
confabulation screen  RUN --model MODEL --temperature 0
confabulation judge   RUN --questions data/questions.jsonl --model MODEL --temperature 0
confabulation subtype RUN --questions data/questions.jsonl --model MODEL \
                          --grounding-model MODEL --temperature 0
confabulation agree   RUN --reference data/answers/llama_3_1_8b/baseline.jsonl
```

| Command   | Writes                                           | The study used                  |
|-----------|--------------------------------------------------|---------------------------------|
| `screen`  | `screened.jsonl`                                 | GPT-4.1-mini                    |
| `judge`   | `judged.jsonl`                                   | GPT-5.1                         |
| `subtype` | `subtyped.jsonl`, `answers.jsonl`, `texts.jsonl` | GPT-5.2, grounding GPT-5.6-luna |
| `flip`    | `flipped.jsonl`, `ablation.jsonl`                | GPT-5.1                         |
| `agree`   | `agreement.json` (kappa and counts)              |                                 |

`answers.jsonl` and `ablation.jsonl` have the same format as the files in `data/`. `texts.jsonl` holds the answer and judge text, so keep it private if your passages are licensed.

A stopped command resumes where it left off. It refuses to resume with a different model, prompt or input. A reply that still fails after retries goes to `<stage>.failed.jsonl` and is skipped by later stages.

### Questions and passages

To answer the 1,403 questions over a custom set of retrieved passages, write `retrieved.jsonl` with one line per question in `data/questions.jsonl`:

```json
{"question": 0, "passages": ["...", "..."]}
```

```sh
confabulation generate RUN --questions data/questions.jsonl --retrieved retrieved.jsonl \
                           --condition baseline --model MODEL --temperature 0
```

Or build a new question set from open-access articles in [Europe PMC](https://europepmc.org):

```sh
confabulation genes     COLLECTION --gene-info Homo_sapiens.gene_info
confabulation corpus    COLLECTION
confabulation index     COLLECTION --embedding-model EMBEDDER
confabulation questions COLLECTION --embedding-model EMBEDDER --model MODEL --temperature 0 --seed 1
confabulation generate  RUN --questions COLLECTION/questions.jsonl \
                            --retrieved COLLECTION/retrieved.jsonl --condition baseline \
                            --model MODEL --temperature 0
```

`genes` reads an [NCBI gene_info](https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/) file. The study embedded passages with `Alibaba-NLP/gte-large-en-v1.5` and picked questions with GPT-4o. `--condition` is `baseline` or one of the six mitigation prompts: `generic`, `taxonomy_aligned`, `verbose_taxonomy_aligned`, `generic_recombination`, `generic_injection` and `generic_unwarranted_deduction`.

## Run a model locally

Generating answers the way the study did, and ablating heads, need the model's weights:

```sh
pip install ".[local]"
confabulation-local generate RUN --questions COLLECTION/questions.jsonl \
    --retrieved COLLECTION/retrieved.jsonl --condition baseline \
    --model-path ~/models/Llama-3.1-8B-Instruct
confabulation-local ablate RUN --questions data/questions.jsonl --condition baseline \
    --model-path ~/models/Llama-3.1-8B-Instruct --model-id llama_3_1_8b \
    --reference-dataset monology/pile-uncopyrighted --reference-file test.jsonl.zst
confabulation flip RUN --questions data/questions.jsonl --model MODEL --temperature 0
```

`generate` pre-fills the reply with ` ###Answer:\n...` and decodes greedily. `ablate` needs a run that went through `subtype`. It replaces each head's output with its mean over 1,000 documents from the reference dataset and writes `continuations.jsonl` and `model.json` for `flip`. Both commands use the first of `cuda`, `xpu`, `mps` and `cpu` they find, unless you pass `--device`.

## The data

[`croissant.json`](croissant.json) describes included files and fields in [Croissant](https://mlcommons.org/working-groups/data/croissant/) format.

```text
data/
├── questions.jsonl                     1,403 gene questions
├── answers/<model>/<condition>.jsonl   one record per answer: lengths and labels, no answer text
├── reviews.jsonl                       221 statements, each labeled by two of five reviewers
├── subtyping/{gold,synthetic}/         reference subtypes and the subtyper's choices
└── ablation/<model>/                   which heads changed or flipped each statement
```

Example record, shortened to one statement entry and one judgment:

```json
{
  "question": 0,
  "chars": 1384,
  "statements": [
    {"chars": 214, "extracted_chars": 215, "repeat_of": null,
     "grades": ["moderate", "weak", "none", "none", "none"], "evaluable": true}
  ],
  "claims": [
    {"statement": 0, "outcome": "unfaithful", "subtype": "cross_passage_recombination",
     "misinformation_type": "misleading reproduction of context", "unwarranted_deduction": false}
  ]
}
```

The top-level `chars` is the character count of the full answer. Each statement entry reports its length before (`extracted_chars`) and after (`chars`) trimming surrounding whitespace. `"statement": 0` points to the first entry in `statements`. `confabulation.dataset` reads the files into typed records with `read_runs`, `read_ablation` and `read_json_lines`.

## Develop

```sh
mise run check
```

`mise run check` runs formatting, lint, type, test, repository, and spelling checks, and scans Git history for secrets. `mise install` adds a pre-commit hook that runs the same checks against the staged snapshot, but scans only staged changes for secrets. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## Cite

```bibtex
@article{simhi2026confabulation,
  title  = {Detecting and Mitigating Confabulation in Long-Form Biomedical Summaries},
  author = {Simhi, Adi and Haklay, Tal and Verma, Vineet and Robarts, Dakota and Noy, Karin and
            Khanna, Mayur and Hsueh, Pei-Yun Sabrina and Belinkov, Yonatan and Luuk, Hendrik},
  year   = {2026}
}
```

## License

[Apache 2.0](LICENSE)
