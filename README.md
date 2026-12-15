# Armature

Armature is a clinical-trial evidence reviewer for analysts checking evidence tables and the draft text that relies on them. Compare a row with the paper, record a correction, and review dependent drafts against the revised comparison. The source, machine extraction and reviewer decisions remain separate.

![Evidence row, highlighted source passage and review controls](docs/images/evidence-review.png)

*Saved example: Jones et al. (2007), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), shown using the [attributed canonical-text adaptation](reviewer/fixtures/NOTICE.md).*

## Review a comparison

1. **Read the source.** Open a comparison from **Review queue** and use **Locate quote** to inspect its cited passage in the article.
2. **Check the scope.** Verify the ordered intervention and comparator, outcome and reported direction. In the example, distinguish PS-FO versus PS-OO from PS-FO versus PS-SO. Browse alternative findings and inspect missing qualifiers.
3. **Record a decision.** Accept, reject or correct the row. For a correction, preview the dependency impact, explain the change and confirm the source binding before saving. The original row and earlier source selections stay in history.
4. **Review dependent drafts.** Under **Linked drafts**, retain or manually revise the text with a reason. Review parents before children. Each review pins the source, row and parent-review versions; later dependency changes make affected drafts stale again.
5. **Export the audit.** Download JSON, CSV, row and draft histories, source references and a hash manifest. Incomplete work remains downloadable and is explicitly labeled.

[SelfGraph](https://github.com/hydra-db/selfgraph) structures the findings; [HydraDB](https://github.com/hydra-db/hydradb) stores their source links and draft dependencies. See the [draft-review contract](docs/draft-review.md) for versioning, conflicts and export contents.

## Run the saved example

Requires Linux x86_64, Python 3.12+, `uv`, Docker, Rust 1.99+/Cargo, a C/C++ toolchain, CMake, libclang, libcypher-parser and GraphBLAS. Install the [native prerequisites](docs/development.md#prerequisites) first.

```sh
git clone https://github.com/codebanditssss/armature.git
cd armature
make reviewer-setup
.venv/bin/python -m reviewer.launch
```

Open http://127.0.0.1:8010. Initial setup compiles the pinned HydraDB source and can take substantial time and memory.

The included trial uses saved Qwen3-14B findings. Reviewing it needs no API key or model weights and does not run fresh extraction. A new checkout does not include the demonstration's review history.

## Extraction and development

- **Fresh local extraction:** import permitted trial text alongside an existing evidence row using pinned local Qwen models. CPU inference can take minutes per chunk. See [model setup and import limits](docs/development.md#fresh-local-extraction).
- **Development:** see [test commands and source layout](docs/development.md#development-and-tests).
- **Evaluation:** see the [12-case pilot results](docs/validation-pilot.md) and [evaluation protocol](docs/evaluation.md). The graph did not outperform the dense or hybrid baselines in this pilot.

## Scope and attribution

This is a single-user prototype without application login or production isolation. Do not use private health data. Saved findings and demonstration reviews are not expert-verified. Exact quotations and completed workflow reviews do not establish clinical validity or treatment benefit. Linked drafts are illustrative dependencies, not an external-editor integration; text is not automatically regenerated.

The sample is Jones et al., *Lipids in Health and Disease* 6:28 (2007), [DOI: 10.1186/1476-511X-6-28](https://doi.org/10.1186/1476-511X-6-28). Read the [sample attribution](reviewer/fixtures/NOTICE.md) and [third-party notices](THIRD_PARTY_NOTICES.md) before reuse. No repository-wide software license is currently specified.
