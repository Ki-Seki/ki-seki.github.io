---
date: '2026-12-16T19:08:25+08:00'
title: '关于 image-gen 的一些非正式思考'
author:
  - Elliot Shichao Song
summary: 'JSON prompt 引导下，diffusion renderer 只是个抄写员；大框的文字更稀，模型之间的差异也集中在大框和背景；强的模型画得更细，训练图越锐出图越锐；美没有统一标准，Arena 的投票带着人群偏见，美学 reward model 量的主要是对题；一个 9B 的 reward model 就能接近 GPT judge，但直接拿它做 RL 会被钻空子，用高质量的种子图做检索可能更高效。'
tags:
  - text-to-image
  - diffusion
  - json-prompt
  - training-data
  - reward-model
  - evaluation
math: true
---

以下是一些观察和非正式的思考，有的做过实验，有的只是直觉。

## Diffusion renderer 是个抄写员

今天的 diffusion 已经完全沦为 LLM 的一个工具了。当前最火的 JSON 引导生成的方式更是让 diffusion renderer 几乎只负责照搬 JSON prompt 里的内容：JSON prompt 里写了什么，它就画什么。

所以：

- 想象和画风是 prompt enhancement 的事，不是 diffusion 的事。
- 强 diffusion renderer 对 online 拒绝采样不敏感；在线 RL 性价比同样也低。

## 大框的文字更稀，模型之间的差异集中在大框和背景

JSON 引导生成的时候，大的 BBox 和小的 BBox 如果文字 condition 长度相似，那么模型在大框小框上受到的监督就不一致。大框背景通常容易偏平。

{{< media
src="assets/text-density.svg"
caption="图 1：JSON prompt 里每个框的描述差不多长，约 50 个词。同样多的字，落在小框里很密，落在大框里很稀。"
>}}

模型之间的差别也主要出在这些地方：同一份 JSON prompt 交给两个模型画，细节量在最小的框里只差 10%，在最大的框里差 21%，背景差 25%。

## 强的模型普遍画得更细

我们可以用 JPEG 压缩难度来衡量细节量：把图缩到长边 1024，存成质量 90 的 JPEG，算每个像素占多少字节。

$$
D(I) = \frac{\mathrm{bytes}\big(\mathrm{JPEG}_{q=90}(I_{1024})\big)}{W_{1024} \times H_{1024}}
$$

其中 \(I_{1024}\) 是缩放后的图，\(W_{1024}\)、\(H_{1024}\) 是它的宽和高。

在 Design Arena [^design_arena] 上，拿很强的模型和相对十几名之后的弱模型去比较，大概率强模型的细节量更多。

## 训练图越锐，出图越锐

锐度是一个很有效的指标：把灰度图缩小一半再放大回原尺寸，看每个像素平均变了多少。丢得越多，原图越锐。必须要在同一分辨率的图之间比。

$$
S(I) = \sqrt{\frac{1}{HW}\sum_{x,y}\Big(I(x,y) - \big[\mathrm{up}_{2}\big(\mathrm{down}_{2}(I)\big)\big](x,y)\Big)^{2}}
$$

其中 \(I\) 是灰度图，取值 0–255，\(H\)、\(W\) 是它的高和宽；\(\mathrm{down}_{2}\)、\(\mathrm{up}_{2}\) 都用 bicubic 插值。

把同一批真实图按锐度分成两半各微调一次，锐的一半出图锐 22%，80 道题里 70 道如此。

{{< media
src="assets/toes-sharpness.jpg"
caption="图 2：左：微调 diffusion 时使用了较低锐度的训练图。右：微调 diffusion 时使用了更高锐度的训练图。"
>}}

锐度低的图训练后可能会导致生成假高清的图。如果出现生图模糊现象可以看看这个指标在训练集中的分布。

## 美没有统一标准，Arena 的投票也带着很强的人群偏见

连“哪张细节更多”这种问题，三个人两两一致率也只有 68–73%，更不用说美不美。GPT judge 怎么改提示词，也学不像某一位筛图人挑脸的口味（最好 AUROC 0.72）。

Design Arena 的二次元和卡通 prompt 里，光欧美 2D 一项就占 37.5%。这显然受到了 demographic 的影响，其实大多数其他的 arena 也有类似的问题。

Arena 天然带着人群偏见，艺术偏好又严重受到人群偏见影响，所以这种投票很难反映 image-gen 模型能力，尤其是顶尖模型。

## 现在的美学 reward model，量的主要是对题

对题程度一样时，它们分不出好坏。比如说 UnifiedReward-Think [^wang_unifiedreward] 有 85.7% 的判决和“更对题的那张”一致，真正由美学决定的只有 3.7%。

Design Arena 的投票者最看重的也是照着 prompt 画。

## 一个 9B 的 reward model 就能接近 GPT judge；总分记得用分项相加

如果要做 thinking reward model，Qwen3.5-9B 是一个不错的起点。同一条 prompt 内的排序，训出来的 reward model 和 GPT judge 一致能高达 83%（judge 自己重跑是 91%）。用它给 Design Arena 二次元和卡通对局里的 66 个模型排名，和人投票的相关是 0.77（接近一组人工评审的水平）；但在头部 14 个模型里只有 0.27。

并且一定采取 judge 分项打分再相加的方式：

{{< media
src="assets/subscore-judge.svg"
caption="图 3：judge 先给五个分项各打一个分，再把分项相加当总分。"
>}}

## 拿 reward model 直接做 RL 会被钻空子；挑图再微调则不会崩

在 MOSS-Image [^mosi_moss] 上用一个内部 reward model 做 RL：学习率 3e-4 时，所有图都变成暖粉色水彩，prompt 要的内容也丢了；降到 3e-5 是同一个方向，只是慢一些。

## 高质量的种子图，能检索到同品类的高质量图

ANN 检索可能比 RL 来得更高效。种子图片的分数和检索回来的图的平均分相关 0.83。9 分的种子搜到的图里 82% 在 8 分以上；6 分及以下的种子只有 8%（3,131 张，GPT judge 打分）。

## 引用

{{< bibtex >}}

## 参考文献

[^design_arena]: **Design Arena.** *Design Arena*. 2026, https://www.designarena.ai/.

[^mosi_moss]: **MOSI.AI.** *MOSS-Image Technical Report*. 2026. *arXiv*, https://arxiv.org/abs/2610.23374.

[^wang_unifiedreward]: **Wang, Yibin, et al.** *Unified Multimodal Chain-of-Thought Reward Model through Reinforcement Fine-Tuning*. 2025. *arXiv*, https://arxiv.org/abs/2505.03318.
