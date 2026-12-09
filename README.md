# AlignScope

**LLM post-training, preference alignment and mechanistic interpretability**

An individual academic research assignment exploring generalization and internal mechanisms of a decoder-only Transformer trained on Harry Potter text.

## Research scope

| Experiment | Focus |
|---|---|
| Q1 | Grokking and repeated-passage generalization |
| Q2 | Random-feature and Transformer double descent |
| Q3 | RLHF-related reward and policy losses, DPO, ORPO and GRPO |
| Q4 | TransformerLens port, residual stream and activation hooks |
| Q5 | Attention head ablation, patching and positional perturbation |
| Q6 | QK offset profiles, logit lens and direct logit attribution |

```mermaid
flowchart TD
 A[Decoder-only Transformer] --> B[Grokking experiments]
 A --> C[Double descent]
 A --> D[Preference alignment]
 B --> E[Memorised and grokked checkpoints]
 E --> F[TransformerLens port]
 F --> G[Ablation and patching]
 F --> H[Logit lens and attribution]
```

## Recorded results

| Metric | Saved notebook result |
|---|---:|
| Held-out repeated-copy accuracy | 84.53% |
| Accuracy after zero-ablation of L1H3 | 8.61% |
| Accuracy after mean-ablation of L1H3 | 11.41% |
| Grokked port maximum absolute logit error | 4.268e-5 |
| Memorised port maximum absolute logit error | 3.815e-5 |
| Preferred QK offset | 24 |
| Patch recovery | -0.1105 |

The shift experiment supports a fixed-offset copying mechanism, not a demonstrated content-based induction circuit. Negative patch recovery limits the causal interpretation. The saved autograder summary reports 130/130 checks passed across Q1–Q6; this is not a newly verified grade or rerun.

## Repository layout

- `notebook.ipynb`: original experiments, analytical answers and saved outputs, with direct student identifiers redacted.
- `src/`: seven Python modules extracted from notebook writefile cells, without changing algorithms.
- `requirements.txt`: partial dependency list based on visible imports.

## Reproduction

View the saved notebook outputs directly on GitHub or in Jupyter. Full execution requires the original course package (`common_a5.py`, `tl_analysis_support.py`, preference data and autograders), the corpus, and a suitable compute environment. The notebook uses Kaggle paths and generates checkpoints during training. These external files and checkpoints were not supplied and are not included. Dependencies are not fully pinned or tested. The extracted modules were syntax-checked only.

## Attribution and publication

Preet Patel — individual CS781 Assignment 5. Original course instructions, scaffolding and LLM usage declaration remain in the notebook. Dataset referenced by the assignment: `WutYee/HarryPotter_books_1to7`. No corpus or checkpoint files are distributed separately. Keep this repository private until course-material and dataset publication permissions are confirmed. No public license is assigned.
