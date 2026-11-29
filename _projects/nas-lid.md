---
layout: page
title: "NAS-LID | Local Intrinsic Dimension for NAS"
description: >
  AAAI 2023 (CCF-A). Characterizes subnet geometric properties via Local Intrinsic
  Dimension (LID) to enable accurate, low-memory supernet partitioning for NAS.
importance: 5
category: papers
img: assets/img/project_preview/nas-lid.png
github: https://github.com/marsggbo/NAS-LID
github_stars: marsggbo/NAS-LID
paper: https://arxiv.org/abs/2211.12759
---

## English

**GitHub:** [marsggbo/NAS-LID](https://github.com/marsggbo/NAS-LID) · **Paper:** [AAAI 2023 / arXiv:2211.12759](https://arxiv.org/abs/2211.12759)

Official PyTorch implementation of _"NAS-LID: Efficient Neural Architecture Search with Local Intrinsic Dimension"_ (**AAAI 2023**, CCF-A).

### Key Idea

Few-shot NAS partitions a weight-sharing supernet into multiple sub-supernets to mitigate weight co-adaptation, but directly comparing high-dimensional gradient or activation vectors incurs prohibitive memory overhead. **NAS-LID** introduces **Local Intrinsic Dimension (LID)** as a compact geometric descriptor of subnet representations, achieving superior architecture rankings on NAS-Bench-201, DARTS, and ImageNet spaces at a fraction of the memory cost.

---

## 中文版本

**GitHub：** [marsggbo/NAS-LID](https://github.com/marsggbo/NAS-LID) · **论文：** [AAAI 2023 / arXiv:2211.12759](https://arxiv.org/abs/2211.12759) · **知乎解读：** [论文详解](https://zhuanlan.zhihu.com/p/591027254)

**AAAI 2023（CCF-A）** 论文《_NAS-LID: Efficient Neural Architecture Search with Local Intrinsic Dimension_》官方代码。提出利用**局部本征维度（LID）**刻画候选子网流形几何特征，以极低显存开销实现更精准的超网划分与架构搜索。
