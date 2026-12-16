# Related work and implementation boundary

The papers below are primary sources or author-hosted records checked for this
audit. They identify relevant prior methods; listing a paper does not mean this
repository reproduces it.

| Work | Primary source | Relevance here | Current implementation boundary |
| --- | --- | --- | --- |
| AHA! (Kowadlo et al., 2019) | [arXiv:1909.10340](https://arxiv.org/abs/1909.10340) | Hippocampal-inspired one-shot episodic learning; evaluates separation, completion, and recall. | No AHA reproduction is present. |
| Temporal Context Model (Howard & Kahana, 2002) | [Journal of Mathematical Psychology DOI](https://doi.org/10.1006/jmps.2001.1388) | Distributed temporal context and forward-biased contiguity in free recall. | The repository's leaky context population is a simplified mechanism; no lag-CRP/free-recall validation. |
| Willshaw associative memory (Willshaw, Buneman & Longuet-Higgins, 1969) | [Nature DOI](https://doi.org/10.1038/222960a0) | Binary associative storage. | A fixed-feature binary association control is included; no full experimental reproduction. |
| Hopfield network (Hopfield, 1982) | [PNAS author-hosted paper](https://authors.library.caltech.edu/records/w41x7-8bn13) | Recurrent content-addressable memory and classical capacity reference. | The Storkey adapter below is algorithmic and fixed-feature, not a neural-model comparison. |
| Storkey learning rule (Storkey & Valabregue, 1997) | [Electronics Letters DOI](https://doi.org/10.1049/el:19971233) | Local incremental learning for Hopfield memories. | The adapter uses the local-field update over hashed binary features; no paper protocol/results reproduced. |
| Sparse Distributed Memory (Kanerva) | [NASA technical record](https://ntrs.nasa.gov/citations/19890017031) | Distributed hard-location memory and noisy addressing. | A small hard-location associative control is included. |
| The Kanerva Machine (Wu et al., 2018) | [ICLR 2018 paper](https://arxiv.org/abs/1804.01756) | Learned generative distributed memory with Bayesian updates. | The repository's same-name control is only a fixed-feature hard-location adaptation; it is not the learned generative model. |
| FlyHash (Dasgupta et al., 2020) | [arXiv:2001.04907](https://arxiv.org/abs/2001.04907) | Fly-inspired sparse random projection hashing. | A fixed random projection/WTA control is included; no learned encoder or original evaluation protocol. |
| Larimar (Das et al., 2024) | [arXiv:2403.11901](https://arxiv.org/abs/2403.11901) | Distributed episodic memory for LLM editing and retrieval. | No Larimar reproduction is present. |
| EM-LLM (Fountas et al., 2024) | [arXiv:2407.09450](https://arxiv.org/abs/2407.09450) | Event segmentation and temporal retrieval for long-context memory. | No EM-LLM reproduction is present. |
| HippoRAG (Gutiérrez et al., 2024) | [arXiv:2405.14831](https://arxiv.org/abs/2405.14831) | Knowledge-graph and personalized-PageRank retrieval inspired by hippocampal indexing. | The local HippoRAG adapter is an explicitly labeled lexical/entity-based algorithmic adaptation. |
| Titans (Behrouz et al., 2025) | [arXiv:2501.00663](https://arxiv.org/abs/2501.00663) | Test-time learned long-term neural memory. | No Titans reproduction is present. |

## Benchmark and dataset terms

- LoCoMo is released with [CC BY-NC 4.0 terms](https://github.com/snap-research/locomo/blob/main/LICENSE.txt). The source license is non-commercial and requires attribution; derived context exports can contain benchmark text.
- LongMemEval's [official repository carries an MIT license](https://github.com/xiaowu0162/LongMemEval/blob/main/LICENSE). Record the exact downloaded artifact hash in each run manifest.
- FB15k-237 and MNIST/CIFAR artifacts must retain their own source and license information in the run manifest. This repository does not infer or override those terms.

The project dependency file is an install range, not a lock. Use
`tools/create_reproducibility_manifest.py` to capture exact installed package
versions and source hashes alongside the dataset provenance before publishing
results.
