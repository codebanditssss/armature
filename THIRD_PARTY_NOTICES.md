# Third-party notices

## Included scientific sample

`reviewer/fixtures/plant-sterol-study.json` includes canonical article text and
saved model quotations from:

Peter J. H. Jones, Isabelle Demonty, Yvonne M. Chan, Yael Herzog and Doron Pelled.
“Fish-oil esters of plant sterols differ from vegetable-oil sterol esters in
triglycerides lowering, carotenoid bioavailability and impact on plasminogen
activator inhibitor-1 (PAI-1) concentrations in hypercholesterolemic subjects.”
*Lipids in Health and Disease* 6, 28 (2007).
DOI: [10.1186/1476-511X-6-28](https://doi.org/10.1186/1476-511X-6-28).
[Publisher source in PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC2194675/).

The article is licensed under [Creative Commons Attribution 2.0](https://creativecommons.org/licenses/by/2.0/).
The included text is the ERASER Evidence Inference canonical adaptation:
punctuation and line breaks differ from the publisher. Saved model records
retain that text's exact quote offsets. Source text, quotations and model
outputs have not been edited during this repository import. The model's
interpretations can be wrong and are not endorsed by the article's authors.

See also [the fixture notice](reviewer/fixtures/NOTICE.md).

## ERASER canonical adaptation

The ERASER-provided dataset layer carries its own MIT notice, reproduced
verbatim in [reviewer/fixtures/ERASER-LICENSE.txt](reviewer/fixtures/ERASER-LICENSE.txt).
It does not replace or broaden the article's CC BY 2.0 terms.

## Fetched dependencies

No dependency source tree, model weights or database image is checked in.
Installation/build scripts fetch these separately:

- [SelfGraph](https://github.com/hydra-db/selfgraph), Apache-2.0.
- [HydraDB](https://github.com/hydra-db/hydradb), Elastic License 2.0.
- [llama.cpp](https://github.com/ggml-org/llama.cpp), MIT.
- Qwen3-14B and Qwen3-Embedding-0.6B model releases, Apache-2.0, with pinned sources in `configs/local-models.json`.

These licenses apply to their respective upstream projects, not automatically
to all software in this repository. Consult the fetched distributions for
their full license terms and transitive notices.

## Repository software

No repository-wide software license has been selected by the owner as part of
this import. Public source availability, the sample's CC BY license and
dependency licenses do not constitute a blanket license for the application.
