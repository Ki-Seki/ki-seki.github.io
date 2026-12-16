---
date: '2026-12-16T17:10:00+08:00'
title: '关于图像生成的 reward model、细节量和锐度指标的一些非正式思考'
author:
  - Elliot Shichao Song
summary: '花了两个月想让一个按 JSON 画图的渲染器画得更好，把一路上的判断列成清单：每条标明成立、一半成立，还是只是直觉。'
tags:
  - text-to-image
  - reward-model
  - fine-tuning
  - evaluation
math: false
---

以下是一些做过部分实验，部分非完全实验的观察和非正式的思考，主要是一些直觉。

## diffusion renderer 渲染器是个抄写员：规划里写了什么，它就画什么

今天的 diffusion 已经完全沦为 LLM 的一个工具了。当前最火的 JSON 引导生成的方式更是让渲染器几乎只负责照搬规划里的内容。

所以：
- 想象和画风是 prompt enhancement 的事，不是diffusion的事。
- 强 diffusion renderer 对 online 拒绝采样挑不敏感，RL 性价比低。

## 大框的文字确实更稀，模型之间的差异集中在大框和背景

JSON 引导生成时候，大的 BBox 和小的 BBox 如果文字 condition 长度相似，那么模型在大框小框上受到的监督就不一致。大框背景通常容易偏平。

TODO：补充个简单的示意图

## 训练图越锐，出图越锐

TODO：锐度计算公式或者示意图补充下

{{< media
src="assets/toes-sharpness.jpg"
caption="图 1：左：微调 diffusion时使用了更高锐度的训练图。右：微调diffusion时使用了较低锐度的训练图。"
>}}

锐度低的图训练后可能会导致生成假高清的图。我还观测到文字生成的时候可能也会不够锐利。

## 强的模型普遍画得更细

在 Design Arena [^design_arena] 上，拿很强的模型和相对十几名之后的弱模型去比较，大概率强模型的细节量更多。

我们可以用 JPEG 压缩难度来衡量细节量。

TODO：补充计算公式，或者示意图

## 拿奖励模型直接做 RL 会被钻空子；挑图再微调则不会崩

在 MOSS-Image [^mosi_moss] 上一个内部reward模型做 RL：学习率 3e-4 时，所有图都变成暖粉色水彩，prompt 要的内容也丢了；降到 3e-5 是同一个方向，只是慢一些。

## 高质量的种子图，能检索到同品类的高质量图

ANN 检索可能比 RL 来的更高效。种子图片的分数和检索回来的图的平均分相关 0.83。9 分的种子搜到的图里 82% 在 8 分以上；6 分及以下的种子只有 8%（3,131 张，GPT 评委打分）。

## 美没有统一标准，打分模型也各有口味

三个人判断两张图哪张细节更多，两两一致率只有 68–73%。GPT 评委怎么改提示词，也学不像某一位筛图人挑脸的口味（最好 AUROC 0.72）。

## 现在的美学奖励模型，量的主要是对题

对题程度一样时，它们分不出好坏。比如说 UnifiedReward-Think [^wang_unifiedreward] 有 85.7% 的判决和“更对题的那张”一致，真正由美学决定的只有 3.7%。

Design Arena 的投票者最看重的也是照着 prompt 画。

## 一个 9B 的打分模型就能接近 GPT 评委，但只能粗用

同一条 prompt 内的排序，它和 GPT 评委一致能高达 83%（评委自己重跑是 91%）。用它给 Design Arena 二次元和卡通对局里的 66 个模型排名，和人投票的相关是 0.77（已经高过人与人之间的一致性了）；但在头部 14 个模型里只有 0.27。

## 评委的总分用分项相加，不让它直接给

如果要做 thinking reward model，qwen 3.5 9b 是一个好的 base model。并且一定采取 judge 分项打分再相加的方式。

TODO：给一个分项打分示意图。

## Arena 的投票带着很强的人群偏见

Design Arena 的二次元和卡通 prompt 里，光欧美 2D 一项就占 37.5%。这显然受到了 demographic 的影响了，其实大多数其他的 arena 也有类似的问题。

arena 天然带着人群偏见，艺术偏好又严重受到人群偏见影响，所以这种投票很难反应模型能力，尤其是顶尖模型。

## 引用

{{< bibtex >}}

## 参考文献

[^design_arena]: **Design Arena.** *Design Arena*. 2026, https://www.designarena.ai/.

[^mosi_moss]: **MOSI.AI.** *MOSS-Image Technical Report*. 2026. *arXiv*, https://arxiv.org/abs/2610.23374.

[^wang_unifiedreward]: **Wang, Yibin, et al.** *Unified Multimodal Chain-of-Thought Reward Model through Reinforcement Fine-Tuning*. 2025. *arXiv*, https://arxiv.org/abs/2505.03318.
