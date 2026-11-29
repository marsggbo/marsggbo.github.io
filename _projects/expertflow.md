---
layout: page
title: "ExpertFlow | Predictive MoE Caching & Scheduling"
description: >
  DAC 2026. Jointly optimizes Mixture-of-Experts (MoE) expert activation prediction,
  prefetch caching, and token scheduling to cut GPU memory footprint and PCIe I/O overhead.
importance: 2
category: papers
img: assets/img/project_preview/expertflow.png
github: https://github.com/marsggbo/expertflow
github_stars: marsggbo/expertflow
paper: https://arxiv.org/abs/2410.17954
---

## English

**GitHub:** [marsggbo/expertflow](https://github.com/marsggbo/expertflow) · **Paper:** [arXiv:2410.17954 (DAC 2026)](https://arxiv.org/abs/2410.17954)

**ExpertFlow** is an inference engine optimization framework for sparse Mixture-of-Experts (MoE) Large Language Models, published at **DAC 2026**.

### Key Contributions

- **Predictive Expert Caching:** Exploits cross-layer routing correlations to predict upcoming expert activations ahead of execution and overlap CPU–GPU expert transfers with computation.
- **Expert-Aware Token Scheduling:** Reorders and batches requests to maximize cache hit rates and amortize expert weight loading across tokens.
- **System Efficiency:** Substantially reduces GPU VRAM requirements and PCIe I/O stalls when serving large sparse MoE models on memory-constrained GPUs.

---

## 中文版本

**GitHub：** [marsggbo/expertflow](https://github.com/marsggbo/expertflow) · **论文：** [arXiv:2410.17954（DAC 2026）](https://arxiv.org/abs/2410.17954)

**ExpertFlow** 是面向稀疏混合专家（MoE）大语言模型的高效推理系统框架（发表于 **DAC 2026**），联合优化专家激活预测缓存与 Token 批调度，大幅降低显存占用与跨总线通信开销。
