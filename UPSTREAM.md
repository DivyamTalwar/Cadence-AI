# Upstream provenance

Cadence-AI is an experimental derivative of **CALM (Continuous Autoregressive
Language Models)** by Shaochen Ze and collaborators:

- Source: https://github.com/shaochenze/calm
- Paper: https://arxiv.org/abs/2510.27688
- License: MIT; the inherited `LICENSE` and source notices are preserved.

The initial public Cadence-AI tree retained CALM's autoencoder, continuous
language-model backbone, energy/diffusion/flow heads, training scripts, and
BrierLM evaluation structure. Cadence-specific work must be identified in pull
requests and release notes rather than presented as part of the inherited
baseline.

## Cadence change policy

Every research result should state:

1. the upstream CALM commit or release used as the baseline;
2. the Cadence commit and exact configuration;
3. the original code paths changed by Cadence;
4. raw outputs, seeds, hardware, and environment; and
5. both quality and end-to-end generation cost.

This file is an engineering provenance record. It does not replace the license
or the copyright notices in individual source files.
