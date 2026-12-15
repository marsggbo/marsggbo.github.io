---
layout: post
title: "说人话理解 Prompt Lookup Decoding：干掉草稿模型，无模型投机解码的原理与演进脉络"
date: 2026-12-15
tags: [LLM, 推理加速, Speculative Decoding]
---

# 说人话理解 Prompt Lookup Decoding：干掉草稿模型，无模型投机解码的原理与演进脉络

> 原文与核心文献：
> - 初代开源实现：[Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding)（Apoorv Saxena, 2023.11）
> - 同源前身论文：[Inference with Reference: Lossless Acceleration of Large Language Models (LLMA)](https://arxiv.org/abs/2304.04487)（Microsoft Research, 2023.04）
> - 后续演进代表：[REST](https://arxiv.org/abs/2311.08252)（NAACL'24）、[PLD+](https://arxiv.org/abs/2412.01447)（Adobe Research, 2024.12）、[SuffixDecoding](https://arxiv.org/abs/2411.04975)（NeurIPS Spotlight）、[SAM-Decoding](https://arxiv.org/abs/2411.10666)

---

## 1. 前言：为什么改两行代码，大模型也要一个字一个字重算？

日常用大模型改代码时，有个场景非常让人抓狂：你把一个 200 行的 Python 函数贴进对话框，只让模型修其中两行的边界条件。接下来你会眼睁睁看着屏幕上的光标一个词一个词往外蹦——哪怕那 198 行代码连一个缩进都没变，模型还是得老老实实把你刚喂给它的变量名、函数签名、异常处理再逐字“默写”一遍。

如果背后跑的是一个 70B 参数的 FP16 模型，这意味着什么？为了把本来就躺在输入里的 1000 个 token 原样抄出来，GPU 得把 140GB 的模型权重从高带宽显存（HBM，GPU 芯片旁那块速度最快但也最金贵的显存）里反复搬进计算单元 **1000 次**。

想给这个过程提速，工业界最标准的答案叫**投机解码（Speculative Decoding）**：找一个参数量只有几亿的小模型当“草稿模型（Draft Model）”在前面飞快地猜词，再让几十亿、上百亿参数的“目标大模型（Target LLM）”在后面一次性批改。但这套方案一到真实线上环境就会撞上一堆工程包袱：草稿模型必须和大模型共用完全一致的分词器（Tokenizer），还得额外吃掉一块显存去装草稿权重和它自己那套历史键值缓存（KV Cache）。在长上下文或者稀疏混合专家（MoE）部署场景里，显存本来就是按 MB 抠出来的，多塞一个小模型往往意味着并发数直接缩水。

这就逼出了一个非常朴素的问题：**既然在改代码、文档问答、长文总结这些任务里，模型接下来要说的话十有八九就在上文里，那到底还需要草稿模型干什么？直接用字符串查找去上文里“抄一段草稿”塞给大模型批改，行不行？**

2023 年底，Apoorv Saxena 开源的 **Prompt Lookup Decoding（简称 PLD，提示词查找解码）** 用不到 30 行核心查找代码证明了这件事不仅完全可行，而且**零训练开销、零额外显存、输出在数学上与原模型 100% 等价**，在摘要、上下文问答和代码修改场景下直接跑出了 $2\times \sim 4\times$ 的端到端加速，很快被直接合进了 Hugging Face `transformers` 和 vLLM 主干。今天想和大家聊聊 PLD 背后的底层硬件账本、完整的张量级数据流，以及它留下的三个缺陷是如何一步步催生出后续整条**无模型投机解码（Model-Free Speculative Decoding）**技术路线的。

---

## 2. 投机解码的底层账本：省的不是算力，而是搬运权重的显存带宽

要理解“先抄草稿、再让大模型批改”为什么不仅没多干活反而变快了，得先把大模型推理的两阶段账本算清楚。

Decoder-only 架构的 LLM 生成文本分为两个截然不同的阶段：
1. **Prefill（预填充阶段）**：把用户输入的整段 Prompt（假设长度为 $N$ 个 token）一次性喂进模型，并行算出所有层、所有位置的历史键（Key）和值（Value）向量并存进显存，也就是常说的 **KV Cache**，同时产出第 1 个生成 token。这一步里，模型权重只从 HBM 读取 1 次，却同时服务了 $N$ 个 token 的矩阵乘法（GEMM），计算单元吃得很饱，属于**计算受限（Compute-Bound）**。
2. **Decode（自回归解码阶段）**：从第 2 个 token 开始，第 $t+1$ 个位置的输入严格依赖第 $t$ 个位置的采样输出，串行依赖锁死了并行度。每次 forward 只能喂进长度为 $1$ 的新 token，算的是矩阵乘向量（GEMV）——权重还是那几十 GB，一个字节都不能少读，但摊到单个 token 上的浮点运算量极小。这时候 GPU 绝大部分时间都在等显存总线搬运权重，计算核心大量空转，属于典型的**访存受限（Memory-Bound）**。

换个直观的比方：Decode 阶段就像**派一辆 50 座的大巴车去接人，但规矩要求每次只能拉 1 个乘客**。跑一趟花 10 分钟，其中 9 分 50 秒都花在路上（从 HBM 搬运模型权重），乘客上下车（实际矩阵计算）只占 10 秒。

这时候硬件给了一个非常关键的窗口：**只要一次塞进去的 token 数量 $K+1$（比如 $5 \sim 11$ 个）还没把 GPU 的算力打满，大模型同时跑 $K+1$ 个 token 的一次 forward，和只跑 $1$ 个 token 的一次 forward，耗时几乎是一样的**——因为大巴车同样只发一趟车，权重同样只从 HBM 读一遍！

传统投机解码正是靠这个窗口省出时间的：让小模型先跑 $K$ 步猜出草稿 $[c_1, c_2, \dots, c_K]$，连同当前最后一个已确认 token 拼成长度为 $K+1$ 的小序列喂给大模型做**单次并行验证**。但一旦把账算细，小模型的三笔隐性成本立刻浮出水面：
- **显存双倍账本**：除了小模型自身的参数权重，它为了快速生成草稿，也必须维护一套和当前上下文等长的独立 KV Cache；上下文拉长到 32K、128K 时，这笔开销相当肉疼。
- **词表死锁**：验证逻辑要求草稿 token ID 必须能直接喂进目标大模型，一旦换了底座模型（比如从 Llama 换到 Qwen），旧的草稿模型因为词表对不上直接报废。
- **串行草稿延迟**：小模型自己做 $K$ 步生成也是串行自回归的，要启动 $K$ 轮 CUDA kernel；如果猜不准（接受率低），小模型空耗的时间甚至会把省下来的时间倒贴回去。

如果把设计约束推到极致——**既想吃满大模型“一趟车验证 $K+1$ 个 token”的带宽红利，又要求草稿阶段的显存占用为 $0$、参数量为 $0$、且适配任意词表**，唯一的出路就是彻底抛弃神经网络草稿器，直接从手头现成的 token 序列里找规律。

---

## 3. Prompt Lookup Decoding：把草稿模型直接砍成一次上下文滑窗查找

在检索增强生成（RAG，先从文档库搜出相关段落塞进 Prompt 再让模型作答）、文档摘要、信息抽取以及代码重构这类**输入引导型（Input-Grounded）**任务中，输出序列和输入序列之间存在极高的局部重合度。你刚打出 `get_`，只要上文定义过 `def get_user_info_by_id:`，接下来大概率就是要接着写 `user`、`_info`、`_by`。

PLD 的做法干脆利落：**把“当前末尾刚生成的最后 $n$ 个 token”当成搜索词（N-gram，即连续 $n$ 个 token 组成的短片段），直接去前面的 Prompt 和已生成历史里做精确滑窗匹配；一旦匹配上，就把历史位置后面紧跟着的 $K$ 个 token 原封不动切出来当草稿。**

### 3.1 单轮端到端数据流：回看匹配、并行批改与 KV Cache 截断

下面这张数据流图把 PLD 单轮迭代拆成了上下两层：上半部分是 CPU/张量切片级的零模型开销查找，下半部分是 Target LLM 的单次并行验证与缓存修正。先从上半部分最右侧的蓝色 `get_` 往左看回指箭头，再顺着下半部分从左往右看 5 个位置是怎么同时比对出结果的。

![Prompt Lookup Decoding 单轮数据流](/assets/img/posts/20261215-prompt-lookup-decoding/pld_mechanism.png)

顺着图里的具体例子把每一步的状态变化走完，整个机制就彻底透明了：

1. **当前上下文状态**：假设历史序列（Prompt 加上已经确认生成的文本）为 `def`、`get_`、`user`、`_info`、`_by`、`_id`、`:`、`...`、`调用`、`get_`。注意末尾这个蓝色的 `get_` 是上一轮刚刚采样确认出来的新 token，它的文本已经追加到了序列末尾，但它自己还没有喂进 Target LLM 计算对应的 K/V 缓存。
2. **上下文 N-gram 滑窗查找（图上半部分 ①）**：PLD 取序列最末尾的 token 片段 `get_`（实战中通常设最大匹配长度 `max_ngram_size=3`，即先试最后 3 个 token，搜不到就退化试最后 2 个、最后 1 个），在它之前的历史序列里扫描，瞬间命中开头的 `def get_`。接着直接把那次出现位置后面的 $K=4$ 个 token 切片提取出来，得到候选草稿：`[user, _info, _by, _id]`。这一步纯粹是整数数组匹配与切片，耗时在微秒级，不占任何额外显存。
3. **构造长度为 $K+1$ 的验证输入并跑单次 Forward（图下半部分 ② 顶行）**：把尚未过模型的末尾已确认 token `get_` 放在第 $0$ 位，后面拼上 $4$ 个候选草稿，组成长度为 $K+1=5$ 的验证输入序列 `[get_, user, _info, _by, _id]`，连同之前的历史 KV Cache 一起送进 Target LLM。在因果注意力掩码（Causal Mask，保证第 $i$ 个位置只能看到第 $0 \sim i$ 个位置及更早的历史，绝不会偷看后面的草稿）的约束下，模型执行 **1 次前向传播**，同时吐出 $5$ 个位置的预测概率分布。
4. **逐位核对与错位修正（图下半部分 ② 底行）**：因为语言模型在每个位置预测的都是**“下一个 token”**，所以这 $5$ 个输出位置（对每个位置的 logits 取最大值索引 $\arg\max$）刚好和草稿形成严丝合缝的错位核对关系：
   - 第 $0$ 位输入是真实确认的 `get_`，模型输出 `user` —— 与第 $1$ 个草稿 `user` 一致，**接受**；
   - 第 $1$ 位输入是刚刚验证通过的 `user`，模型输出 `_info` —— 与第 $2$ 个草稿 `_info` 一致，**接受**；
   - 第 $2$ 位输入是验证通过的 `_info`，模型输出 `_by` —— 与第 $3$ 个草稿 `_by` 一致，**接受**；
   - 第 $3$ 位输入是验证通过的 `_by`（此时模型看到的上下文 `... 调用 get_ user _info _by` 全是它自己认可的真值！），模型输出它真正想写的 `_name`，而草稿抄过来的是 `_id` —— **猜错了！** 但注意，此时 `_name` 就是在完全正确的历史前提下算出来的标准答案，所以**直接丢弃草稿 `_id`，原位换上模型算出的 `_name`**；
   - 第 $4$ 位输入是已经作废的错误草稿 `_id`，建立在错误前提之上的输出 `(` 自然失去意义，**直接丢弃**，同时把这一步多写进 KV Cache 里的无效槽位截断清掉。

算一下这笔收益：Target LLM 的权重只从 HBM 搬运了 **1 趟**，却一口气确认产出了 `user`、`_info`、`_by`、`_name` **4 个有效 token**，这还不算省掉了草稿模型本身的开销。

### 3.2 为什么它 100% 无损，而且猜错了也保底不亏？

很多第一次接触 PLD 的同学会有两个顾虑：**第一，老去上文抄片段，会不会让模型变成“复读机”，拉低生成质量？第二，万一上文搜出来的草稿第 1 个词就猜错了，岂不是白跑一趟？**

把第 $j$ 个位置的验证条件写成数学形式，这两个顾虑一眼就能消掉。设当前已确认的前缀序列为 $x_{1:t}$（其中 $x_t$ 是末尾刚确认的 token），草稿序列为 $c_{1:K}$。在贪心解码（Greedy Decoding，每步取概率最大的词）下，拼接序列送入因果 Transformer 后，由于第 $j$ 个位置（$j \in \{0, 1, \dots, K\}$，对应输入 token $c_j$，记 $c_0 = x_t$）的注意力被因果掩码严格限制在前缀 $(x_{1:t}, c_1, \dots, c_j)$ 之内，模型在该位置算出的条件分布与自回归逐步推进时的分布完全一致：

$$\hat{y}_{j+1} = \arg\max_{v \in \mathcal{V}} P_{\theta}\left(v \mid x_{1:t}, c_1, \dots, c_j\right)$$

其中 $\mathcal{V}$ 是词表，$P_{\theta}$ 是目标大模型的输出概率分布。设首次出现草稿与模型预测不一致的位置下标为 $m$（若全部一致则记 $m = K$）：

$$m = \min \left\{ j \in \{0, \dots, K-1\} \;\middle|\; c_{j+1} \neq \hat{y}_{j+1} \right\}$$

那么对于所有 $j \le m$，前序草稿 $c_1, \dots, c_j$ 已经被逐一证明恒等于模型自己原本要生成的 $\hat{y}_1, \dots, \hat{y}_j$。这直接带来两条硬性质：

- **严格无损（Lossless）**：不仅前 $m$ 个被接受的草稿 token 与标准自回归逐字相同，就连第 $m$ 个位置修正出来的 $\hat{y}_{m+1}$，也是在完全无误的前缀 $(x_{1:t}, \hat{y}_1, \dots, \hat{y}_m)$ 上算出来的真值！（如果是带温度的随机采样，只需把 $\arg\max$ 比对换成标准投机采样的拒绝采样准则——由于无模型草稿可视作确定性单点分布，以目标模型概率决定接受或重采样，同样严格保持目标分布不变。）
- **单步保底前进 $1$ 个 token，全中还能拿 $K+1$ 个**：
  - **最坏情况（$m = 0$，第 1 个草稿就猜错）**：第 $0$ 位输入本来就是已经确认的真值 $x_t$，模型算出的 $\hat{y}_1 = \arg\max P_{\theta}(v \mid x_{1:t})$ 直接可用！也就是说，哪怕全猜错，这一趟 forward 也稳稳推进了 $1$ 个 token，和普通解码步数持平，唯一的代价只是多算了 $K$ 个被丢弃位置的矩阵列（在 Memory-Bound 区间内几乎不增加延迟）。
  - **最好情况（$m = K$，$K$ 个草稿全中）**：除了收下全部 $K$ 个草稿外，最后一个位置 $j=K$ 基于真值前缀 $(x_{1:t}, c_1, \dots, c_K)$ 算出来的 $\hat{y}_{K+1}$ 也是合法的下一个词，白赚 $1$ 个“奖励 token（Bonus Token）”，单轮直接前进 $K+1$ 步。

---

## 4. 几十行代码怎么跑起来：从原始实现到 Transformers 生产级落地

光看原理容易觉得一切顺理成章，真正落到张量操作和缓存管理上，有几个细节非常值得抠一抠。

### 4.1 核心查找函数与原始实现的边界小坑

先看 Apoorv Saxena 在 `apoorvumang/prompt-lookup-decoding` 仓库里给出的核心候选查找函数 `find_candidate_pred_tokens`。它的输入是当前已经拼好的完整 token ID 序列 `input_ids`（包含初始 Prompt 和截至目前生成的所有 token，单条请求下 shape 为 `[1, L]`，例如 `[1, 120]`），输出是一维候选草稿张量（长度不超过 `num_pred_tokens`，未命中时返回长度为 `0` 的空张量），返回值会被外层解码循环拼到验证输入里喂给大模型：

```python
# apoorvumang/prompt-lookup-decoding: demo_pld.ipynb / README.md
# 模块级核心函数（无外层类封装）
# def find_candidate_pred_tokens(input_ids, max_ngram_size=3, num_pred_tokens=10)

import torch

def find_candidate_pred_tokens(input_ids, max_ngram_size=3, num_pred_tokens=10):
    # input_ids: 当前完整序列（Prompt + 已生成 token），shape = [1, L]，例如 [1, 120]
    input_length = input_ids.size(1)  # L = 120

    # 从长到短尝试匹配：先找 3-gram，找不到再退化找 2-gram、1-gram
    # 越长的 N-gram 上下文约束越强，抄出来的后续片段准确率越高
    for ngram_size in range(max_ngram_size, 0, -1):
        # 取出序列最末尾的 ngram_size 个 token 作为查询目标
        # 例：ngram_size=2 时，ngram 为末尾两个 token ID，如 [412, 908]
        ngram = input_ids[0, -ngram_size:].tolist()

        # 利用 PyTorch 的 unfold 在序列维零拷贝构造所有长度为 ngram_size 的滑动窗口
        # 例：L=120, ngram_size=2 → windows.shape = [1, 119, 2]
        windows = input_ids.unfold(dimension=1, size=ngram_size, step=1)

        # 转成 shape = [1, 2] 的张量做广播逐元素比较
        ngram_tensor = torch.tensor(ngram, device=input_ids.device).unsqueeze(0)

        # matches.shape = [1, 119]，窗口内所有位置全相等才算命中
        matches = (windows == ngram_tensor).all(dim=2)
        match_indices = matches.nonzero(as_tuple=True)[1]

        # 遍历命中起点 idx，截取紧随其后的 num_pred_tokens 个 token
        for idx in match_indices:
            start_idx = idx + ngram_size
            end_idx = start_idx + num_pred_tokens

            # 原始仓库的边界判断：不能越界，且不能匹配到末尾自己身上
            if end_idx <= input_length and start_idx < input_length - ngram_size:
                # 返回一维草稿张量，shape = [num_pred_tokens]，例如 [10]
                return input_ids[0, start_idx:end_idx]

    # 没有任何匹配，返回空张量 shape = [0]，外层循环据此回退到普通单步解码
    return torch.tensor([], dtype=torch.long, device=input_ids.device)
```

仔细读上面倒数第 5 行的 `if end_idx <= input_length` 就会发现一个**原始 demo 里的真实边界小坑**：假设当前序列长度 `input_length = 120`，`num_pred_tokens = 10`，而你要找的那个函数名恰好出现在第 `idx = 112` 的位置（即距离当前末尾只有 8 个 token 远）。此时 `start_idx = 114`，`end_idx = 124 > 120`——原始代码因为强行要求“必须能凑够整整 10 个后续词”，会直接把这个距离最近、往往也最相关的匹配点跳过！

所以这段逻辑在被合入 Hugging Face `transformers` 官方源码（`src/transformers/generation/candidate_generator.py` 下的 `class PromptLookupCandidateGenerator`、`def get_candidates`）时，做了两处生产级修补：
1. **去掉末尾窗口防自匹配**：直接对滑动窗口切片 `windows = input_ids.unfold(dimension=1, size=ngram_size, step=1)[:, :-1]`，从根源上把序列最末尾那个窗口剔除掉，省去了繁琐的下标排除判断；
2. **截断代替丢弃**：把 `end_idx` 改成 `end_idx = min(start_idx + self.num_output_tokens, input_length)`，哪怕命中点后面只剩 4 个词，也照样把这 4 个词切出来当草稿返回（返回元组 `(candidate_input_ids, None)`，其中 `candidate_input_ids` 的 shape 为 `[batch_size, L + K']`，$K' \le K$），绝不浪费近期上下文里的复现模式。

在实际调用 `transformers` 时，甚至不需要手动实例化这个类，直接在 `generate()` 里传一个参数就能触发整套逻辑：

```python
# Hugging Face Transformers 官方启用方式
# 底层自动路由至 transformers/generation/candidate_generator.py -> class PromptLookupCandidateGenerator
outputs = model.generate(
    input_ids,
    max_new_tokens=256,
    do_sample=False,
    prompt_lookup_num_tokens=10,  # 开启 PLD，每次最多从上文抄 10 个候选草稿 token
)
```

而在 **vLLM** 这类生产级推理引擎里，同样已经把这套机制做成了内置的投机解码后端，启动服务或离线推理时将 `speculative_config` 配置为 `method="ngram"`（旧版参数为 `speculative_model="[ngram]"`），设好 `num_speculative_tokens` 和 `prompt_lookup_max` 即可零依赖跑起来。

### 4.2 验证循环里的张量生命周期与 KV Cache 回退

查找函数只是给出了草稿，真正决定推理对不对的，是外层解码循环里 **KV Cache（`past_key_values`）的生命周期对齐**。

很多手写简化版投机解码最容易写出的 bug，就是**搞混“序列里一共有多少个 token”和“KV Cache 里已经算完了多少个 token”**。下面这段精简但可直接对齐底层机制的贪心验证循环（封装在 `pld_greedy_decode` 函数中），把每一步 `past_key_values` 的长度变化全部标了出来。假设词表大小 $V = 32000$，初始 Prompt 长度 $N = 100$，每次最多猜 $K = 4$ 个词：

```python
# 端到端验证主循环还原（对应 transformers Assisted Decoding 核心步进逻辑）
# module: pld_minimal_runner.py
# class PLDRawDecoder
# def pld_greedy_decode(self, model, input_ids, max_new_tokens=64, max_ngram_size=3, num_pred_tokens=4)

class PLDRawDecoder:
    @torch.no_grad()
    def pld_greedy_decode(self, model, input_ids, max_new_tokens=64, max_ngram_size=3, num_pred_tokens=4):
        # input_ids: 初始 Prompt，shape = [1, N]，假设 N = 100
        # 返回值 generated: 生成完毕的完整序列，shape = [1, 100 + 实际生成长度]
        device = input_ids.device
        generated = input_ids.clone()

        # 【阶段 1：Prefill】跑完整 Prompt，初始化 KV Cache
        outputs = model(input_ids, use_cache=True)
        past_key_values = outputs.past_key_values  # 当前已缓存序列长度 = 100
        # 取最后一个位置的 logits (shape=[1, 32000]) 算出第 1 个新 token
        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)  # shape = [1, 1]
        generated = torch.cat([generated, next_token], dim=-1)  # generated 长度变为 101（注意：第 101 个 token 还没进 KV Cache！）

        while generated.size(1) - input_ids.size(1) < max_new_tokens:
            # 1. 在完整历史 generated (长度 L，首轮 L=101) 里查找草稿
            draft_tokens = find_candidate_pred_tokens(generated, max_ngram_size, num_pred_tokens)

            # 分支 A：没搜到匹配草稿，退化为普通单 token 自回归步进
            if draft_tokens.numel() == 0:
                outputs = model(next_token, past_key_values=past_key_values, use_cache=True)
                past_key_values = outputs.past_key_values  # 缓存长度从 L-1 推进到 L
                next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
                generated = torch.cat([generated, next_token], dim=-1)  # 序列长度推进到 L+1
                continue

            # 分支 B：搜到了 K' 个草稿（例：K'=4，draft_tokens.shape = [4]）
            # 2. 拼出长度为 K'+1 = 5 的验证输入：[next_token, c_1, c_2, c_3, c_4]
            verify_input = torch.cat([next_token, draft_tokens.unsqueeze(0)], dim=-1)  # shape = [1, 5]

            # 3. 单次 Forward 并行验证！
            # 输入前 past_key_values 长度为 L-1 (100)；跑完这 5 个 token 后，新缓存长度膨胀到了 L-1+5 = 105
            outputs = model(verify_input, past_key_values=past_key_values, use_cache=True)
            target_logits = outputs.logits  # shape = [1, 5, 32000]
            model_preds = torch.argmax(target_logits, dim=-1)  # shape = [1, 5]，模型在 5 个位置各自算出的真值

            # 4. 逐位比对草稿 draft_tokens 与 model_preds[0, :-1]
            n_matches = 0
            for i in range(draft_tokens.size(0)):
                if model_preds[0, i].item() == draft_tokens[i].item():
                    n_matches += 1
                else:
                    break

            # 无论匹配了几个（哪怕 n_matches=0），前 n_matches 个草稿 + 第 n_matches 位的模型修正词都是合法真值！
            # 例：前 3 个匹配 (n_matches=3)，则 valid_new_tokens 取 model_preds[0, :4]，共 4 个新 token，shape = [1, 4]
            valid_new_tokens = model_preds[:, : n_matches + 1]
            generated = torch.cat([generated, valid_new_tokens], dim=-1)  # generated 长度从 101 一步跳到 105！

            # 5. 【关键步：KV Cache 截断对齐】
            # 刚才 forward 往缓存里塞了 5 个位置（对应 next_token, c_1, c_2, c_3, c_4），使缓存长度到了 105；
            # 但实际有效并已过模型算对 K/V 的只有 next_token + 前 n_matches 个草稿，共 1 + n_matches = 4 个位置！
            # 多出来的 K' - n_matches = 1 个脏位置（由错误草稿 c_4 算出）必须从缓存末尾裁掉：
            valid_cache_len = generated.size(1) - 1  # 始终保持“缓存长度 = generated 总长度 - 1”，此处为 104
            past_key_values.crop(valid_cache_len)    # transformers DynamicCache 原生支持按长度原地截断

            # 最后把刚刚修正/奖励出来的最末尾真值 token 留作下一轮的起点 next_token
            next_token = valid_new_tokens[:, -1:]    # shape = [1, 1]

        return generated
```

盯住第 5 步那行不变量：**`valid_cache_len = generated.size(1) - 1`**。
为什么减 $1$？因为每轮校验结束时，最后一个新产出的 token（无论是纠错出来的 `_name`，还是全中时白送的奖励 token）都是从**前一个位置的输出 logits** 里刚刚拿到的，它自己还没进过模型算 K/V！把多余的脏缓存通过 `past_key_values.crop(valid_cache_len)` 一刀裁掉，并把这个末尾真值交给下一轮的 `next_token`，整个状态机就严丝合缝地闭环了，甚至不需要像早期粗糙脚本那样为了同步缓存再重跑一次 forward。

---

## 5. 实验账本与能力边界：什么时候起飞，什么时候失灵？

把复杂度和实测数据摆到台面上，PLD 的脾气秉性非常鲜明。

在单张 NVIDIA A100（40GB）上，原仓库用 **Mistral-7B-Instruct-v0.1**（贪心解码，`max_ngram_size=3`，`num_pred_tokens=10`）跑了一组很有代表性的基准测试：
- **CNN/DailyMail 新闻摘要**（100 条样本）：输出需要频繁复述原文中的人名、机构名、事件短语，平均端到端推理速度达到 **$2.4\times$**；
- **HAGRID 检索问答**（拼接参考文档的上下文 QA）：回答高度锚定参考段落，同样跑出平均 **$2.4\times$** 的稳定加速（在代码局部修改等极端高重合案例中峰值可达 $3\times \sim 4\times$）；
- **MT-Bench 多轮对话**（全量 80 道题，涵盖编程、抽取、写作、角色扮演等 8 个子类）：这里出现了一个非常有意思的分化——**第 1 轮对话（Turn 0）整体提速很有限，但到了第 2 轮（Turn 1），尤其是 Coding（代码修改）和 Extraction（信息抽取）子类，加速比突然大幅跃升**；唯独 Roleplay（角色扮演）和创意写作几乎在 $1.0\times$ 附近原地踏步。

这个分化一点都不意外，它直接划出了初代 PLD 的**能力边界**：
1. **严重依赖“输入—输出字面重合度”**：写诗、编故事、做纯数学推导（只要题目里没有现成算式可抄），历史序列里根本搜不到能接上的短语，PLD 会频繁走空分支回退成普通单步解码；Turn 0 提示词很短时没东西可抄，到了 Turn 1 把第一轮生成的大段代码拼进了历史上下文，瞬间就有了充足的“弹药库”。
2. **大 Batch 高并发下收益会收窄**：前面第 2 节算硬件账本时提过一个前提——大巴车是因为“没坐满”才能免费塞进草稿。如果线上服务开启了 Continuous Batching（连续批处理，即新请求随到随拼进当前批次、生成完立刻腾出槽位的动态调度机制），同时拼了 64 甚至 128 条并发请求一起 decode，GPU 算力本身已经被打到接近 Compute-Bound 了，这时候再给每条请求塞进 $10$ 个草稿 token，总计算量翻了十倍，单次 forward 的延迟就会明显上涨，甚至反过来拖慢吞吐。因此，和绝大多数投机解码方案一样，PLD 最甜的区间是**中小 Batch、低延迟敏感型服务，以及本地/端侧单并发推理**。

---

## 6. 从暴力滑窗到后缀树：无模型投机解码的四代演进脉络

初代 PLD 把“免训练、免草稿模型”这条路彻底跑通了，但如果你真把它放进更复杂的生产负载里，很快就会撞上**三个结构性短板**：
- **短板一（视野窄）**：只盯着当前这一条 Prompt 查找，如果用户只输入了一句短短的 `"用 Python 写一个快速排序"`，Prompt 里空空如也，上哪抄草稿？
- **短板二（挑不准）**：上下文拉长到几万字以后，像 `_id`、`self.`、`the` 这种短 N-gram 在前文里可能出现了几十次。初代 PLD 扫到第一个满足边界条件的就直接返回，遇到多处匹配完全是在“盲选”，接受率大打折扣。
- **短板三（扫得慢、步长死）**：每生成一个词都要用 `unfold` 把整条序列重新扫一遍，单步查找开销是 $O(L)$（$L$ 为当前上下文长度）；上下文飙到 100K 以上，或者在多轮 Agent 循环里反复跑几十轮时，线性扫描本身开始拖后腿，而且固定猜 $K=10$ 个词缺乏弹性。

2023 年到 2025 年间，学术界和工业界围绕这条路线发表的一系列顶会工作，本质上就是在**逐个拔掉这三颗钉子**。下面这张演进脉络图从最左侧传统投机解码的显存与词表痛点出发，按从左到右的因果链，展示了四代方法各自解决了上一代留下的什么瓶颈：

![无草稿模型投机解码演进脉络](/assets/img/posts/20261215-prompt-lookup-decoding/pld_roadmap.png)

顺着图上从左到右的四张演进卡片和顶部的三条突破箭头，可以把这条技术脉络捋得非常清楚：

### 6.1 第一代（LLMA & PLD）：确立“参考文本即草稿”的零显存基线

图里蓝色卡片代表的第一代，其实是由两项同源工作共同奠定的。早在 PLD 开源大半年之前的 2023 年 4 月，微软亚洲研究院就发表了 **LLMA（Inference with Reference，arXiv:2304.04487）**，首次系统性地提出在 RAG、搜索引擎摘要和多轮对话中，把参考文档里匹配到的连续文本片段直接复制进解码器做并行无损验证，在 LLaMA 系列模型上拿到了 $2\times$ 以上的实测提速。

半年后出现的 **PLD** 把这个思想推向了极简主义：不需要区分什么“外部参考文档”还是“用户指令”，只要在 `input_ids` 里一视同仁做滑窗匹配就行，并且顺手把它塞进了 Hugging Face `transformers` 的标准生成接口里。正是这一步工程化繁为简，让“N-gram 查找”成了所有推理框架标配的零成本基线。

### 6.2 第二代（REST）：当前 Prompt 没得抄，就去外部语料库里搜

既然单条短 Prompt 里没有现成代码可抄，那干脆去全网代码库里抄！图里青色卡片对应的 **REST（Retrieval-Based Speculative Decoding，NAACL 2024，arXiv:2311.08252）** 迈出了突破单条 Prompt 边界的一步。

REST 的思路是离线把预训练代码库（如 The Stack 里的 Python 代码）或指令微调对话库（如 UltraChat）构建成一个基于后缀数组（Suffix Array）的高速检索库（Datastore）。推理时拿着当前末尾的最后几个 token 去这个外部大库里做毫秒级精确前缀检索。因为外部库里同一个前缀后面往往跟着好几种常见写法（比如 `import numpy as np` 后面可能接 `import pandas`，也可能接 `from typing`），REST 不再只挑一条单链草稿，而是把高频后续片段组织成一棵前缀树（Trie），利用 **Tree Attention（树状注意力掩码，通过定制二维 mask 矩阵让同一次 forward 同时验证树上的多条候选分支互不干扰）** 交给大模型一趟批改。凭借外挂语料库，哪怕面对只有一句话的短 Prompt，REST 依然在 HumanEval 代码生成上给 CodeLlama 带来了 **$2.12\times \sim 2.36\times$** 的无损提速，在 MT-Bench 通用对话上也跑出了 **$1.62\times \sim 1.77\times$** 加速。

### 6.3 第三代（PLD+）：上文匹配位置太多，用现成的 Attention 权重指路

REST 解决了“没得抄”，但需要额外部署几十 GB 的 CPU 检索库。如果回到纯端内、零外部依赖的长文本编辑和代码重构场景，更痛的其实是第二个问题：**长 Prompt 里到处都是相同的短前缀，到底该抄哪一处？**

2024 年 12 月，初代 PLD 原作者 Apoorv Saxena 联合 Adobe Research 团队正式发了一篇论文 **PLD+（arXiv:2412.01447）**，也就是图中橙色卡片所示的第三代方案。它的洞察非常巧妙：**大模型在刚跑完上一轮 forward 时，注意力层（Self-Attention）里本来就已经算好了当前最新 token 对前面所有历史位置的 Attention 权重分数！** 这个分数天然代表了“模型此刻正在重点参考上文的哪一个段落”。

于是 PLD+ 根本不需要任何额外计算或微调，直接把模型推理副产物（Artifacts，如注意力权重和隐藏状态）拿过来给上文里的候选匹配位置打分排序——优先截取模型注意力最集中的那块上下文作为草稿。就靠这一下“借力打力”，PLD+ 在保持完全免训练（Tuning-Free）的前提下，在 5 个输入引导型评测基准中的 4 个上，端到端速度甚至反超了主流的有参训练方案 **EAGLE**（一种在目标模型倒数第二层隐藏状态之上额外训练单层轻量自回归草稿头的强基线），平均最高提速达 **$2.31\times$**。

### 6.4 第四代（SuffixDecoding & SAM-Decoding）：用后缀树与后缀自动机打穿长上下文和 Agent 循环

再往后走到 2024 年底至 2025 年，LLM 的核心负载变成了**长上下文多轮 Agent 循环**（比如用 OpenHands 跑 SWE-bench 自动修真实 GitHub 仓库的 bug，或者多轮 Text-to-SQL 自动纠错）：Agent 每跑一轮工具调用，都会把好几万 token 的代码文件、报错堆栈和上一轮的推理轨迹重新拼在一起。这时候每次暴力扫全序列的 $O(L)$ 开销和固定步长 $K$ 就彻底不够看了，图最右侧绿色卡片里的两篇代表作正面解决了这个问题：

1. **SAM-Decoding（arXiv:2411.10666，人大 & 清华）**：直接搬出了字符串算法里的终极武器——**后缀自动机（Suffix Automaton，简称 SAM，一种能表示字符串所有子串的最简有向无环自动机）**。系统一边生成新 token，一边在线把新字符增量塞进动态后缀自动机里维护状态指针。这样每一步寻找“当前末尾在历史中出现过的最长匹配后缀”，平均时间复杂度直接从 $O(L)$ 暴降到了 **$O(1)$**，不仅彻底消除了长文本扫描开销，找出来的匹配长度也不再受死板的 `max_ngram_size=3` 限制。在 Spec-Bench 综合评测上，SAM-Decoding 比初代 PLD、REST 等检索式基线平均快出 **$18\%$ 以上**（例如在 Vicuna-13B 上从 PLD 的 $1.59\times$ 提升到 $1.84\times$）。
2. **SuffixDecoding（NeurIPS Spotlight，arXiv:2411.04975，CMU & Snowflake）**：专门针对现代 Agent 负载做了系统级打磨。它为全局历史输出和当前请求分别维护高效的**后缀树（Suffix Tree）**，不仅能抄当前 Prompt，还能跨轮次复用同一个 Agent 之前几十轮试错时生成过的结构化片段；更重要的是，它引入了**自适应投机步长与树形打分机制**——当后缀树匹配很深、历史延续分支非常集中时，大胆拉长草稿树一口气猜十几个词；当分支发散没把握时，立刻收缩步长避免浪费算力，甚至支持在低置信度时平滑切换到 EAGLE-3 草稿头。在 SWE-bench 真实代码修复任务上（这类超长上下文任务经常直接把有长度限制的 EAGLE 草稿头卡崩），SuffixDecoding 单步平均能被接受 **$7.8$ 个 token**，端到端任务完成时间最高提速 **$4.5\times$**；在高度结构化的 AgenticSQL 上更是跑出了最高 **$5.3\times$** 的加速（比 EAGLE-2/3 快 $2.8\times$）。目前这套方案也已经由 Snowflake 团队推进落地到了 vLLM 生态中。

把这四代放在一张表里对照，整条路线的取舍一目了然：

| 方法 | 发表时间 / 出处 | 核心索引与草稿策略 | 查找范围 | 解决的核心痛点 | 典型场景实测加速 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **LLMA / PLD** | 2023.04 / 2023.11 | 暴力滑窗 N-gram 匹配 | 当前请求上下文 | 干掉 Draft 小模型与额外 KV Cache | 摘要 / RAG 约 $2.4\times$（峰值 $4\times$） |
| **REST** | NAACL'24 | 后缀数组 + Tree Attention | 外部离线语料库 | 解决短 Prompt 无内容可抄 | HumanEval $2.12\times \sim 2.36\times$ |
| **PLD+** | 2024.12 (Adobe) | 模型自身 Attention 权重排序 | 当前请求上下文 | 解决长文本多处匹配时的盲选 | 输入引导任务最高平均 $2.31\times$ |
| **SAM-Decoding** | 2024.11 | 动态 + 静态后缀自动机 | 当前上下文 + 语料库 | 将最长后缀查找降至平均 $O(1)$ | Spec-Bench 比检索基线快 $>18\%$ |
| **SuffixDecoding** | NeurIPS Spotlight | 后缀树 + 自适应置信度步长 | 当前上下文 + 跨轮历史 | 吃透超长上下文与多轮 Agent 重复模式 | SWE-bench 最高 $4.5\times$，SQL $5.3\times$ |

---

## 7. 总结

回看 Prompt Lookup Decoding 的走红，它其实给做系统优化的人提了个醒：**在急着上更复杂的模型结构之前，先看看负载本身的数据分布长什么样。**

大模型解码慢的物理本质是 HBM 带宽受限，投机解码的本质是用空闲的并行算力去换访存次数；而一旦认清线上大量 RAG、代码编辑和 Agent 循环本质上都在做高频局部复述，“训练一个神经网络去猜词”就不再是唯一解——从最初不到 30 行代码的 `unfold` 滑窗查找，到借用模型自身 Attention 权重的 PLD+，再到后缀自动机与后缀树加持的 SuffixDecoding，经典字符串数据结构在百亿参数大模型时代反而焕发出了极强的工程生命力。如果你的业务正好卡在代码修改、文档抽取或多轮 Agent 的解码延迟上，不妨先在推理参数里打开 `ngram` / `suffix` 投机模式跑一轮 benchmark，这大概是目前性价比最高的一笔“免费午餐”。欢迎在评论区交流你们在实际业务负载里测出来的接受率和踩坑经验！

---

顺带扯一句题外话：这篇聊的是怎么在**不改模型参数的前提下，靠解码期的投机验证把每次 HBM 访存的产出翻倍**；而要死磕大模型推理效率，另一条硬核路线则是直接给模型本体“瘦身”——通过结构剪枝、量化和模型融合，从源头上砍掉每次需要搬运的参数字节数。我们团队把过去几年在神经架构搜索（NAS）、AutoML 以及大模型压缩优化上的积累系统整理成了《动手学 AutoML：从 NAS 到大语言模型优化实战》一书（其中第 8 章和第 11 章专门拆解了 LLM 自动化压缩、剪枝量化与后训练剪枝代码实战）。两边切入的角度不同，但底层都在跟同一堵显存墙较劲，感兴趣的朋友可以去京东搜来看看。

> ![动手学AutoML书籍封面](https://github.com/marsggbo/marsggbo.github.io/blob/master/assets/img/book_cover_automl.png?raw=true)
