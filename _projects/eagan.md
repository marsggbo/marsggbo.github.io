---
layout: page
title: "EAGAN | Two-Stage Evolutionary GAN Search"
description: >
  ECCV 2022 (Co-first & Corresponding Author). Decouples generator and discriminator
  evolutionary architecture search to stabilize GAN training and discover high-fidelity models.
importance: 6
category: papers
img: assets/img/project_preview/eagan.png
github: https://github.com/marsggbo/EAGAN
github_stars: marsggbo/EAGAN
paper: https://arxiv.org/abs/2111.15097
---

## English

**GitHub:** [marsggbo/EAGAN](https://github.com/marsggbo/EAGAN) · **Paper:** [ECCV 2022 / arXiv:2111.15097](https://arxiv.org/abs/2111.15097)

Official implementation of _"EAGAN: Efficient Two-stage Evolutionary Architecture Search for GANs"_ (**ECCV 2022**).

### Highlights

- **Decoupled Two-Stage Search:** Separates generator and discriminator search stages with Pareto-front selection, avoiding mode collapse and training instability common in one-shot GAN NAS.
- **Competitive Synthesis Quality:** Discovers lightweight GAN architectures with strong FID and Inception Scores on CIFAR-10 and STL-10 within ~1.2 GPU-days.

---

## 中文版本

**GitHub：** [marsggbo/EAGAN](https://github.com/marsggbo/EAGAN) · **论文：** [ECCV 2022 / arXiv:2111.15097](https://arxiv.org/abs/2111.15097) · **知乎解读：** [论文详解](https://zhuanlan.zhihu.com/p/542169585)

**ECCV 2022** 论文《_EAGAN: Efficient Two-stage Evolutionary Architecture Search for GANs_》官方开源代码。通过解耦生成器与判别器的两阶段多目标进化搜索策略，有效缓解对抗训练不稳定性，在 1.2 GPU 天内自动发现高质量生成网络架构。
