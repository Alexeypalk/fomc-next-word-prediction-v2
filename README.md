# What does the Fed say next? Version 2

A Bayesian neural language model of Federal Reserve press conferences, and a test of whether its uncertainty can be trusted.

Version 2 of my final project for STCS 6701 (Probabilistic Models and Machine Learning), a PhD-level course, December 2026. [Version 1](https://github.com/Alexeypalk/fomc-next-word-prediction) is the project as I presented it in class. It ended with a list of next steps, and this version carries them out. Doing so also overturned version 1's main finding: see [What changed from version 1](#what-changed-from-version-1).

## The question

An FOMC press conference opens with a prepared statement and then moves into unscripted answers. I model the Chair's next word using the previous two words plus a two-dimensional latent state that drifts over the conference. I then ask two things: does the Bayesian treatment predict better, and do its credible intervals mean what they say?

The data are 63 press conferences. The models train on 2011–2019, with the last 8 of those conferences kept for validation, and are tested on 2020–2022. Scoring uses 267 test occurrences of eight trigger phrases such as "the economy is ___".

## Results

| Model | Log predictive likelihood per slot (nats) | Perplexity (lower is better) |
|---|---|---|
| Unigram | −6.428 | 619.2 |
| Trigram | −6.068 | 431.8 |
| Bigram | −5.305 | 201.3 |
| Neural, MAP | −5.042 | 154.8 |
| Neural, BBVI with low-rank q | −4.984 | 146.1 |
| Neural, BBVI with mean-field q | −4.949 | **141.0** |

Neural rows are averages over two training seeds, and every forecast uses only the words before the one being predicted.

- **The neural model beats the n-grams.** The best one has 30% lower perplexity than the bigram, the best n-gram.
- **The credible intervals are only slightly too narrow.** Across 20 corpora simulated from the model, nominal 90% intervals contained the truth 85.1% of the time with mean-field black-box variational inference (BBVI), with a 95% interval of [84.7, 85.5].
- **A richer approximation helps only a little.** Letting weights be correlated raises that coverage to 86.3% [85.9, 86.7]. On the transcripts it predicts slightly worse than mean-field. On one simulated corpus, Hamiltonian Monte Carlo (HMC), the reference method, covers 89.4%.
- **The Bayesian version is not clearly better than the point estimate.** Mean-field BBVI leads MAP by 0.093 nats, but the 95% paired-bootstrap interval [−0.006, +0.195] includes zero.

![Held-out perplexity by model, and the output bias against log word frequency with and without centring](figures/perplexity.png)

![Coverage of nominal 90% and 50% intervals in 20 simulated corpora, for each approximation and for version 1's test](figures/coverage.png)

## What changed from version 1

The first four rows are the next steps from version 1. The last two show the effect on the headline numbers.

| | Version 1 | Version 2 |
|---|---|---|
| Encoder input at test time | The whole 100-word block, including the answer | Only the 100 words before the answer |
| Prior on the output bias `c` | Centred at zero | Centred on each word's log frequency |
| Approximation | Mean-field, unchecked | Mean-field and low-rank, both checked against HMC |
| Coverage study | One simulated corpus | 20 simulated corpora |
| Coverage of 90% intervals | 53.6% | 85.1% |
| Perplexity, BBVI | 159.6 | 141.0 |

- **Version 1's coverage figure came mostly from a flaw in the test.** This was not on the list of next steps, and came to light while building version 2. The latent state is only identified up to a rotation, but the test gave the true state directly to a fitted model that had learned a rotated one. On the 20 new corpora, that test gives 45.9% on average. Lining up the states first raises the same fits to 82.9%.
- **The leak barely affected the scores.** Hiding the answer changes them by about 0.01 nats per slot.
- **Centring `c` helped.** With everything else equal, perplexity falls from 150.3 to 141.0.
- **Training also changed,** which was not on the list either. Version 1's BBVI fits stopped well before their objective levelled off, so version 2 uses a schedule that gets much closer to convergence.

## Method

- **Baselines:** Dirichlet-categorical unigram, bigram and trigram models.
- **Neural model:** two 48-dimensional word embeddings and the latent state feed a 96-unit tanh layer and a softmax over 4,102 words. The latent state has a stationary AR(1) prior, and the output bias is centred on log word frequency.
- **Inference:** MAP, and BBVI with reparameterization gradients, using a mean-field or a low-rank-plus-diagonal Gaussian. An encoder infers the latent state from a 100-word window.
- **Checks:** a paired bootstrap, a coverage study on 20 simulated corpora, an HMC reference on one of them, a posterior-collapse check and a posterior predictive check.

## Limitations

- The new training schedule was chosen because it reaches a much better objective. On the 62 validation slots, the old schedule scores better, so part of the perplexity gain may not be robust.
- The bootstrap intervals reflect variation between test slots, not between training runs. Two seeds are too few to measure the latter well.
- Coverage was measured on data simulated from the model itself. It does not show that intervals on real transcripts are right.
- HMC was run on one simulated corpus, so its coverage has no error bar.
- The latent state's contribution to prediction was not isolated, and in some mean-field fits one of its two dimensions still collapses to the prior.
- The posterior predictive check has too little power to say whether the model fits.
- The relation between trigger phrases and direction words changed between the training and test periods, but every model here assumes it is fixed.

## Files

| Path | Contents |
|---|---|
| [fomc_next_word_v2.ipynb](fomc_next_word_v2.ipynb) | Code with saved outputs |
| [figures/](figures) | The two charts above, taken from the notebook |
| [Version 1 repository](https://github.com/Alexeypalk/fomc-next-word-prediction) | The original notebook, report and poster |

## Running it

```bash
pip install -r requirements.txt
jupyter notebook fomc_next_word_v2.ipynb
```

The notebook needs `git` and an internet connection, because it downloads the transcripts on first run. The first full run is long: the model fits take about 15 hours of single-core time. They are then saved in `fomc_v2_cache/`, so later runs take about 30 minutes, or a few minutes with `RUN_SWEEP = False`.


## Data

Transcripts come from [Trillion Dollar Words](https://github.com/gtfintechlab/fomc-hawkish-dovish) (Shah, Paturi and Chava, ACL 2023), released under CC BY-NC 4.0. They are not included in this repository.
