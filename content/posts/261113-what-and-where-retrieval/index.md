---
date: '2026-11-13T11:28:01+08:00'
title: 'BBox-SigLIP: A Better Way to Find Images by What and Where'
author:
  - Elliot Shichao Song
summary: 'BBox-SigLIP 按内容和位置一起找图，图库中每张图只存一个向量；在 WhatWhereBench 上的 nDCG@10 为 0.600，是原版 SigLIP2 的两倍。'
cover:
  image: "assets/dog-by-the-lake-cover.webp"
  relative: true
  alt: "A dark brown dog bounding through the shallows in the lower right of a woodblock landscape, framed by a red box."
  caption: "A dog in the lower right corner. (generated with [ChatGPT Images](https://chatgpt.com/))"
tags:
  - retrieval
  - siglip
  - contrastive-learning
  - spatial-reasoning
  - ANN
math: true
---

- **代码：** <https://github.com/Ki-Seki/bbox-siglip>
- **模型、数据和训练曲线：** [Hugging Face collection](https://huggingface.co/collections/Ki-Seki/bbox-siglip)

## 引言

用 CLIP、SigLIP 这类模型搜图，查询是一句话，比如「一只狗」，返回的是内容最像的图。但有时候，人想要的不只是图里有什么，还有它在哪儿。比如翻手机相册的人可能想找到「狗在右下角的那张照片」（图 1）。普通的图文检索只匹配内容，同一只狗在左边还是在右边，分数几乎一样。

一些图库网站曾做过类似的功能，但都没有开源实现。比如 iStock 可以在 3×3 的格子里指定哪里要留白 [^istock_copyspace]，Shutterstock 试过把关键词拖到版面上的某个位置再搜 [^petapixel_shutterstock]，Adobe Stock 能在示例图里拖动一个物体再找相似的图 [^adobe_findsimilar]。

学术上，这个问题探索得还不多。已有的方法通常在图像一侧下功夫：要么给每张图存一张空间特征图 [^xu_conceptmap][^mai_spatialsemantic][^kilickaya_cal]，要么给每个候选框各存一个向量 [^xie_fgclip][^chen_cloc][^fu_objembed]。用这样的表示建近似最近邻（ANN）索引，索引要比一图一向量大一到两个数量级。

因此我们提出 BBox-SigLIP，一个按精细内容和精确位置一起找图的图文表征模型。用它建库，**每张图只需要存一个向量**，和普通的 SigLIP 检索完全一样，IVF-PQ 这类 ANN 索引照常能用。位置和描述都放在查询里：一个框，坐标 $[x_1, y_1, x_2, y_2]$ 归一化到 0–1000；一段描述，说框里应该有什么。图 1 是一个例子：查询给出狗的精确位置和一段细致的描述，狗确实在框里的那张图分最高。

{{< media
src="assets/query-and-scores.svg"
caption="图 1：BBox-SigLIP 按内容和位置找图。查询是一个框加一段描述，图库里每张图只存一个向量；红框是查询的框在各张图上的位置。"
>}}

BBox-SigLIP 以 SigLIP2 为基座，只在查询一侧改动，描述照常送进文本编码器，框由一个很小的网络单独编码，再作为修正量残差式地加到文本向量上。训练时我们用带框的数据把两个编码器一起微调，让图像编码器把「什么东西在哪儿」压进一个向量。损失沿用 SigLIP 的 sigmoid 损失，只多了一种负样本：同一张图、同一段描述，把框挪到别处。

本文的贡献有三点：

- **提出 BBox-SigLIP。** 一个按内容和位置一起找图的图文表征模型，图库中每张图只存一个向量。它只在 SigLIP2 的查询一侧加了一个很小的框编码器，参数不到全模型的 1%。同一个模型还能用于另外两个方向：给定图和描述找框，给定图和框找描述（图 2）。
- **构建评测集 WhatWhereBench。** 六个图库（Flickr30k、COCO 和一个内部的混合图库，各有验证集和测试集），共 1,800 道题。每道题对图库中的每张图都标注了等级，用 nDCG@10 计分；每张出题的图都配有把东西挪出框的干扰图，不看框的模型拿不到高分。三人盲测中，它与人的一致程度不低于人与人之间。
- **在 WhatWhereBench 和 SPEC 上验证效果。** 在 WhatWhereBench 上，nDCG@10 为 0.600，是原版 SigLIP2（0.300）的两倍，也高于每张图存 9 个向量的 Sub-region Search（0.417）。分数更高的两种做法，一种每张图要存约 930 个向量，一种每次查询要把整个图库重新编码一遍；后者只用在 BBox-SigLIP 的前 100 名上，分数到 0.727。在公开基准 SPEC 的绝对位置子集上（九选一，随机水平 11.1%），图找文 95.4%，文找图 94.9%；同样以框输入位置的 Sub-region Search 不到两成，以句子输入位置的模型中，SPEC 作者专门微调的 CLIP 最高，为 30.6% / 34.2%。

## 问题定义

我们把图像、区域和描述放在一起，看成一个三元组 $(I, b, t)$：图 $I$ 里，框 $b$ 框住的地方是 $t$。框通常可以用四元组表示 $b = [x_1, y_1, x_2, y_2]$ ，本文我们选择将坐标归一化到 0–1000；$t$ 是一段自由文本，可以是一个词，也可以是几句细致的描述。

记 $t$ 所说的东西的紧框为 $b^\star$，只要 $b^\star \subseteq b$，三元组就算匹配；图里没有这个东西，或者 $b \cap b^\star = \varnothing$，就算不匹配。只部分重叠的框介于两者之间属于部分匹配。我们希望模型要学会一个打分函数 $s(I, b, t)$：三元组匹配时分高，不匹配时分低，部分匹配时分居中。

现实世界中，如果三个量里已知两个、找第三个，恰好可以划分出来真实的三类任务（图 2）。

{{< media
src="assets/three-tasks.svg"
caption="图 2：同一个三元组（图 I、框 b、描述 t），已知其中两个、找第三个，就是三类任务。"
>}}

- 已知 $(b, t)$，找 $I \in \mathcal{I}$：按内容和位置找图，也就是本文的 what-and-where 图像检索；
- 已知 $(I, t)$，找 $b \in \mathcal{B}$：视觉 grounding 和开放词表检测，比如在 RefCOCO [^yu_refcoco] 上按指代表达找框；
- 已知 $(I, b)$，找 $t \in \mathcal{T}$：区域分类和区域描述，比如给定框判断类别，或者给定框生成描述。

三类任务都可以写成对未知量取 argmax。记未知量为 $u \in \{I, b, t\}$，它的候选集合为 $\mathcal{U}$（找图时是 $\mathcal{I}$，找框时是 $\mathcal{B}$，找描述时是 $\mathcal{T}$）：

$$u^\star = \arg\max_{u \in \mathcal{U}} s(I, b, t)$$

所以同一个 $s$ 能做全部三类任务，区别只在代价。如果能尽可能地离线编码未知量的候选，就能降低在线检索时的时延。能够实现这样检索方式的只能是类似 CLIP [^radford_clip]、SigLIP [^zhai_siglip]、DPR [^karpukhin_dpr]的双塔模型，即把查询和候选分开编码，候选可以提前离线计算。

显而易见，对于 what-and-where 图像检索任务，我们最好也用双塔模型，并且把 $(b, t)$ 放在查询一侧，$I$ 放在候选一侧，即：

$$s(I, b, t) := \langle f(b, t),\ g(I) \rangle$$

{{% admonition type="tip" title="证明：任务结构与模型结构匹配时，时空复杂度最优" open=true %}}
双塔模型把三个量分成不重叠的两组 $X$ 和 $Y$，各进一个编码器，分数是两个向量的点积：

$$s(I, b, t) = \langle \phi(X),\ \psi(Y) \rangle$$

记未知量 $u$ 所在的那一组为 $Y$，它可能只含 $u$ 自己，也可能还带着一个已知量。以 what-and-where 这种找图任务为例（$u = I$）：若图独占一组，即 $Y = \{u\} = \{I\}$，每张图的向量 $\psi(I)$ 与查询无关，可以提前算好，查询时只需把已知量 $(b, t)$ 编码一次，再做 $|\mathcal{U}|$ 次点积；若图和框同组，即 $Y = \{I, b\} \neq \{u\}$，$\psi(I, b)$ 要等查询给出 $b$ 才能算，每个候选都得重新编码一次。一般地：

$$\mathrm{cost}(u) = \begin{cases} C_{\mathrm{enc}} + |\mathcal{U}| \, C_{\mathrm{dot}}, & Y = \{u\} \\ |\mathcal{U}| \, C_{\mathrm{enc}}, & Y \neq \{u\} \end{cases}$$

其中 $C_{\mathrm{enc}}$ 是一次编码，$C_{\mathrm{dot}}$ 是一次点积，并且 $C_{\mathrm{enc}} \gg C_{\mathrm{dot}}$。

找图时 $|\mathcal{I}|$ 可以有几百万甚至数十亿，只有 $Y = \{I\}$ 付得起。$Y = \{I, b\}$ 时也可以给每张图预存 $K$ 个候选框的 $\psi(I, b)$，但存储变成 $K$ 倍，查询的框也只能就近对上某个候选框。
{{% /admonition %}}

## 相关工作

根据任务和模型结构我们可以非常清晰的分出来12 种方法。下表的列是三类任务；行是模型结构，也就是三个量怎样分组编码，竖线右边是单独成组的量：$(b, t) \mid I$ 是框和描述一起编码、图单独编码，以此类推；$(I, b, t)$ 是单塔，三个量在同一个网络里一起算，比如多模态大模型。并且我们知道只有对角线上的方法是在对应任务上高效的。

实际上第二三列的任务，detection，classfication，caption 都是研究很充分的领域，完整的梳理也有相关综述 [^xiao_vgsurvey] [^wu_ovsurvey]。而第一种目前还没有充分的研究。而据我们所知，第一列的 what-and-where 任务尚只有这列出的 7 份工作。

| | 已知 $(b, t)$ 找 $I$ | 已知 $(I, t)$ 找 $b$ | 已知 $(I, b)$ 找 $t$ |
|---|---|---|---|
| ${(b, t) \mid I}$ | <small>Spatial&#8209;Semantic&nbsp;Search&nbsp;<small>CVPR'17</small>&nbsp;[^mai_spatialsemantic]<br>Text+Trace&nbsp;Model&nbsp;<small>ICCV'21</small>&nbsp;[^changpinyo_whatwhere]<br>**BBox&#8209;SigLIP**&nbsp;<small>本文</small></small> | <small>暂无</small> | <small>暂无</small> |
| ${(I, t) \mid b}$ | <small>不可行</small> | <small>MDETR&nbsp;<small>ICCV'21</small>&nbsp;[^kamath_mdetr]<br>GLIP&nbsp;<small>CVPR'22</small>&nbsp;[^li_glip]<br>Grounding&nbsp;DINO&nbsp;<small>ECCV'24</small>&nbsp;[^liu_groundingdino]</small> | <small>暂无</small> |
| ${(I, b) \mid t}$ | <small>Concept&nbsp;Map&nbsp;<small>SIGIR'10</small>&nbsp;[^xu_conceptmap]<br>FCN&#8209;based&nbsp;Retrieval&nbsp;<small>MMM'18</small>&nbsp;[^furuta_segretrieval]<br>Shutterstock&nbsp;构图检索&nbsp;<small>US&nbsp;Patent'19</small>&nbsp;[^ranzinger_patent]<br>Sub&#8209;region&nbsp;Search&nbsp;<small>Inf.&nbsp;Syst.&#39;26</small>&nbsp;[^kloda_subregion]</small> | <small>OWL&#8209;ViT&nbsp;<small>ECCV'22</small>&nbsp;[^minderer_owlvit]<br>RegionCLIP&nbsp;<small>CVPR'22</small>&nbsp;[^zhong_regionclip]<br>ObjEmbed&nbsp;<small>ICML'26</small>&nbsp;[^fu_objembed]</small> | <small>Alpha&#8209;CLIP&nbsp;<small>CVPR'24</small>&nbsp;[^sun_alphaclip]<br>CLOC&nbsp;<small>ICML'25</small>&nbsp;[^chen_cloc]<br>FG&#8209;CLIP&nbsp;2&nbsp;<small>ICML'26</small>&nbsp;[^xie_fgclip2]</small> |
| ${(I, b, t)}$ | <small>不可行</small> | <small>Kosmos&#8209;2&nbsp;<small>ICLR'24</small>&nbsp;[^peng_kosmos2]<br>Rex&#8209;Thinker&nbsp;<small>ICLR'26</small>&nbsp;[^jiang_rexthinker]</small> | <small>UniRef&nbsp;<small>EMNLP'22</small>&nbsp;[^zheng_uniref]<br>Ferret&nbsp;<small>ICLR'24</small>&nbsp;[^you_ferret]<br>GAR&nbsp;<small>ICLR'26</small>&nbsp;[^wang_gar]</small> |

第一列中以找图为目标的七个方法，差别在查询长什么样、框进了哪一侧、每张图要存什么（图 3）。和我们结构相同、都是 $(b, t) \mid I$ 的有两项。最接近的是 **Text+Trace Model** [^changpinyo_whatwhere]，「what+where 检索」这个叫法就出自这篇，图库一侧也和我们一样，每张图只存一个向量。但它的查询不是为找图设计的，而是直接搬用 Localized Narratives 的标注方式：标注员一边口述整张图，一边移动鼠标，每段话说出时鼠标扫过的范围取成一个框。位置因此只是说话时鼠标恰好停在哪里，不是用户有意圈出的范围：语音和鼠标对不齐，论文要在时间和空间上各放宽一圈才能用，"we can see" 这类虚词也带着轨迹。我们统计过它的评测数据，每条口述平均被切成 36 到 50 段，每段平均只有 1.1 个词，11% 到 15% 的段落里没有任何轨迹点。用户想找一只在右下角的狗，也得先把整张图用语音讲一遍，甚至不能通过文本搜索。另一项是 **Spatial-Semantic Search** [^mai_spatialsemantic]：它把画布上的词向量合成一张 7×7×832 的查询特征图，和图库里固定的 GoogLeNet 特征图整张比。结构对得上，但每张图存的是摊平后约 4 万维的空间特征图，是一个 SigLIP2 向量的几十倍（so400m 的 1,152 维算是 35 倍），查询也只能是单个词。

{{< media
src="assets/where-the-box-goes.svg"
caption="图 3：找图的七个方法。上面三行框和描述一起进查询编码器（表中 (b, t) | I），下面四行框只在打分时作用在图的格子或区域上（表中 (I, b) | t）。"
>}}

**Concept Map** [^xu_conceptmap] 和 **Shutterstock 构图检索** [^ranzinger_patent] 要找的是图，模型结构却是 $(I, b) \mid t$，任务和结构从一开始就对不上，注定低效：每张图要存一整张网格、每格一份特征；每来一个查询，都要拿关键词和每张图的每个格子比一遍，计算和存储都是格子数的倍数，框也只能对齐到格子边界。两者做法相同：离线把每张图切成网格，每格存一份特征；关键词单独编码；查询时先算关键词和每个格子的匹配度，得到一张热力图，再按用户给的位置读出分数。不同的只是各模块的实现：格子特征分别是视觉词袋直方图、CNN 向量，关键词分别表示成网页搜图挖出的视觉实例、神经语言模型的词向量，位置分别来自可拉伸的矩形、画布上的点。**FCN-based Retrieval** [^furuta_segretrieval] 也是这个结构，只是每格存的是类别概率：每张图离线存一张 DeepLab 输出的 60 类、64×64 的概率图，摊平约 24.6 万维，再用乘积量化压缩；用户在画布上直接画一张语义分割图，每块区域涂一个类别，查询时在涂了的类别上逐格比较画出的图和存下的概率图。它的区域可以是任意形状，但查询只能用这 60 个固定类别。**Sub-region Search** [^kloda_subregion] 的结构也是 $(I, b) \mid t$，只是每块的特征换成了现成的 SigLIP 向量，描述因此可以是任意一句话。离线把每张图切成 3×3 的重叠格子，或者用 SAM2 一类的分割模型切成若干区域，每块存一个向量 [^jackl_static] [^jackl_dynamic]；查询时框只用来挑出和它有重叠的块，取描述和这些块的最高相似度，分割的版本再加一项框和区域的几何距离。检索用的模型都是现成的，没有训练，存储和计算仍是块数的倍数。

以上工作训练出来的模型都没有公开。评测方面，公开的数据有两份。一份是 Text+Trace Model 用的 Localized Narratives，但是由于他的方法设定过于奇怪，我们不打算在本文中采用。另一份是 Sub-region Search 的水下视频标注 [^kloda_data]，但没有附带图片，我们同样不采用。

## 方法：BBox-SigLIP

BBox-SigLIP 以 Google 的 SigLIP2 [^tschannen_siglip2] 为基座：两个编码器原样沿用，查询一侧加一个很小的框编码器，再用带框的数据一起微调；图像编码器为什么也要训练，见[位置写在图像向量里](#位置写在图像向量里)。接下来依次讲查询怎么编码，训练数据怎么从标注造出来，损失怎么算。模型和训练配置见[附录 A](#附录-a实现细节)。

### 查询编码

查询里有两样东西，一段描述 $t$ 和一个框 $b$。我们让文本编码器只读描述，框交给一个单独的小网络，最后把两边合成一个向量（图 4）：

$$
\begin{aligned}
u &= \mathrm{norm}\big(T(t)\big) \\[4pt]
e &= \mathrm{norm}\big(\mathrm{MLP}_{\mathrm{box}}(\gamma(b))\big) \\[4pt]
f(b, t) &= \mathrm{norm}\big(u + \mathrm{MLP}_{\mathrm{fuse}}([\,u;\ e\,])\big)
\end{aligned}
$$

$T$ 是 SigLIP2 的文本编码器，$\mathrm{norm}$ 是 L2 归一化，所以 $u$ 就是 SigLIP2 给这段描述的文本向量。$\gamma(b)$ 由框的四个坐标（归一化到 0–1）和它们在 $K$ 个频率上的正弦、余弦拼成，交给一个两层的 MLP 得到框向量 $e$。另一个两层的 MLP 读入拼在一起的 $[\,u;\ e\,]$，输出一个和 $u$ 同维度的修正量，加回 $u$ 上，就是查询向量 $f(b, t)$。

{{< media
src="assets/model-structure.svg"
caption="图 4：BBox-SigLIP 的结构。查询一侧新加两个小 MLP（红框），把框变成对文本向量 u 的修正量 Δ；图像一侧就是 SigLIP2 的图像编码器。"
>}}

第二个 MLP 的最后一层初始化为零，所以训练开始时 $f(b, t) = u$：带框的查询和只有描述时分数完全一样。模型从 SigLIP2 现成的图文检索能力出发，框的作用是训练中一点点加进来的。两个 MLP 加起来不到整个模型参数量的 1%；它们从零学起，学习率比两个编码器高，取值见附录 A。

更省事的做法是把框也写成文字，和描述拼成一段 JSON 整个送进文本编码器，一个新模块都不用加。但框和 JSON 的格式符号要占掉二十多个 token，而 SigLIP2 的文本编码器一共只读 64 个，留给描述的不到 40 个，得把位置表扩到 128 再训练。分开编码后，文本编码器的输入和预训练时一样，64 个 token 全留给描述，位置表不用动。同样的训练下，分开编码的检索效果也更好，对比见[附录 B](#附录-b对照实验)。

### 训练数据

训练图是约 5,000 万张品类多样的非公开的通用图像。造训练查询需要每张图逐个元素的框和描述，全部由 Gemini 的标注微调过的 Qwen3.5-4B 标注模型生成。prompt 如下：

```text
[system]
You produce a complete structured design description from an image. Return only valid JSON in the requested full schema.

[user]
<image>
Generate the complete JSON containing elements. Every item must contain label, bbox in xyxy_1000 coordinates, and desc.
```

每张图标出若干元素，每个元素有一个类别名（label）、一个紧框 $b^\star$（bbox，坐标范围 0–1000）和一段描述（desc）。下面是一张训练图的标注，图 5 ① 把它画在了原图上：

```json
[
  {"label":"<woman 1>","bbox":[0,0,584,1000],"desc":"A woman shown from the chest up on the left side of the frame, bathed in slatted sunlight and shadow."},
  {"label":"<face 1>","bbox":[172,0,517,483],"desc":"The face of the woman, tilted upward with closed eyes, covered in horizontal shadow lines from window blinds."},
  {"label":"<lips 1>","bbox":[377,249,488,368],"desc":"The woman's lips, coated in deep red lipstick and slightly parted."},
  {"label":"<hair 1>","bbox":[0,0,273,990],"desc":"Dark, straight hair falling along the left side of the woman's face and shoulder."},
  {"label":"<rose 1>","bbox":[447,345,755,1000],"desc":"A single red rose held in the lower right foreground, featuring a full bloom and green stem."},
  {"label":"<flower head 1>","bbox":[447,345,735,747],"desc":"The deep red bloom of the rose, with dense, velvety petals catching soft light."},
  {"label":"<stem 1>","bbox":[481,627,755,1000],"desc":"The green stem and leaves of the rose extending downward from the flower head."}
]
```

{{< media
src="assets/training-queries.svg"
caption="图 5：一张训练图变成训练查询的三步：标注、造查询、配挪开的窗口。"
>}}

每张图从标注的元素里随机取 4 个，各造一条查询 $(b, t)$（图 5 ②）。本节和下一节把查询的框 $b$ 称为窗口，以区别于标注的紧框 $b^\star$：

- **窗口**：有 1/3 的概率直接用紧框 $b^\star$；为了满足用户的模糊查询，其他时候把宽高随机放大 5%–90%，放大后的窗口仍然包含 $b^\star$。
- **描述**：有四种写法，完整描述、第一句、2–3 个关键词、类别名，比例是 25 / 30 / 35 / 10%，让模型既读得了长描述，也接得住只打几个词的查询。

前 2 条查询还各配一个挪开的窗口（图 5 ③），作为同一张图上的负样本：描述不变，把同样大小的窗口随机挪到别处，不和这个元素的紧框 $b^\star$ 相交。同一种东西可能在图里出现好几次，比如两只狗，窗口挪到另一只狗身上就不该算负样本，所以挪开的窗口还要避开同名的元素：两个元素的类别名去掉虚词和词尾的 s 之后，只要有一个词相同，就当作同一种东西。随机试过一批位置都避不开时，这条查询就不配挪开的窗口。完整的规则见[附录 A](#附录-a实现细节)。

窗口放大、四种写法和挪开的窗口这三项各自去掉后的对照见[附录 B](#附录-b对照实验)，其中窗口放大的作用见[框不准时](#框不准时)。

### 损失

训练时一批 $N = 256$ 张图，每张出 4 条原窗口查询和至多 2 条挪开的窗口查询。进损失的对有三种（图 6）：

- 原窗口查询和它来源的那张图：窗口包含 $b^\star$，标为匹配；
- 原窗口查询和批里其他的图：和 SigLIP [^zhai_siglip] 一样当作负样本，标为不匹配；
- 挪开的窗口查询和它来源的那张图：窗口和 $b^\star$ 不相交，标为不匹配。

挪开的窗口是为它自己那张图造的负样本，只和那张图配对。

{{< media
src="assets/loss-matrix.svg"
caption="图 6：一批 4 张图的分数矩阵（示意）。行是图，列是查询；每张图出 4 条原窗口查询和 2 条挪开的窗口查询。"
>}}

损失就是 SigLIP 的 sigmoid 损失，在这三种对上取平均：

$$
\begin{aligned}
\mathcal{L} &= \frac{1}{|\Omega|}\sum_{(i,j)\in\Omega}\log\left(1+e^{-y_{ij}\,z_{ij}}\right) \\[6pt]
z_{ij} &= \alpha\, s(I_j, b_i, t_i) + \beta
\end{aligned}
$$

$z_{ij}$ 是第 $i$ 条查询和第 $j$ 张图的 logit，$s$ 是问题定义里的点积，$\alpha$、$\beta$ 是可学习的温度和偏置。$\Omega$ 是上面三种对的全体，$y_{ij}$ 在第一种对上取 $+1$，在后两种上取 $-1$。所有的对权重相同，没有额外的系数。和 SigLIP 不同的只有两点：每张图有好几条查询，分数矩阵是 $6N \times N$ 而不是方阵（图 6 为了排版把它转置画出）；挪开的窗口那 $2N$ 行，每行只用到自己那张图的一格。

前两种对和普通的图文对比学习一样，教模型分辨图里有没有查询说的东西。第三种对是专门为位置设的：它和第一种对用的是同一张图、同一段描述，只有框不同，标签却相反，要同时满足两者，模型只能去读框。问题定义里部分重叠的情况在训练里不出现，原窗口总是包含 $b^\star$，挪开的窗口总是和它不相交；我们不直接监督部分重叠，只约束这两端，希望它的分数自然落在两者之间。

## 评测

### 评测集：WhatWhereBench

相关工作里提到的两份公开数据我们都不采用，所以自己建了一个评测集 WhatWhereBench。它考的就是问题定义里的找图：给定一个图库和一道题，模型给图库里的每张图打一个分，我们看排在最前面的 10 张对不对。

图库有六个，来自三个来源，每个来源各有一个验证集和一个测试集，两者不共享图片。Flickr30k [^young_flickr30k]（1,014 和 1,000 张）和按 Karpathy 划分 [^karpathy_splits] 的 COCO [^lin_coco]（各 5,000 张）是公开数据，便于别人复现；第三个是从内部数据里随机抽的混合图库（各 3,000 张），用来反映我们自己数据的分布。每个图库出 300 道题，共 1,800 道。一道题由 1–3 条「描述 + 框」组成，一条、两条、三条的题约占 60%、30%、10%，多条的题要求一张图同时满足每一条。描述越短，图库里对得上的图越多，题就越难，所以描述的长短分开出：1 个词、2–3 个词、4–5 个词的各 60 道，其余 120 道保持原长。

为了让不看框的模型拿不到高分，每张出题的图都另造 3 张变换图，和原图一起放进图库，变换从裁剪、拉伸、加边、左右镜像和拼图里取。题目的框定在这 4 张中的一张上，这张是答案图；其余 3 张里至少有 2 张，题目说的东西被变换挪出了框（图 7 中标出的两张）。这些干扰图和答案图几乎是同一张图，只是东西不在框里，只看内容、不看框的模型分不开它们。每个图库因此多出 900 张图。

{{< media
src="assets/benchmark-question.svg"
caption="图 7：一道题和图库里 10 张图的等级（示意）。完全符合的不止答案图一张；标出的两张干扰图是答案图的镜像和加边，狗被挪出了红框。"
>}}

图库里符合一道题的图往往不止答案图一张，也有图只符合一部分（图 7）。所以我们不只认答案图，而是给每道题和图库里的每一张图都标一个等级：不符合、沾边、大部分符合、完全符合，记作 0 到 3。这样的标注量人工做不完，等级由开源模型 Qwen3.5-9B 给：把框画在图上，让它逐条描述判断；多条的题从严合成，每一条都完全符合才算完全符合。人只标一小批样本，用来校准。

指标用 nDCG@10 [^jarvelin_ndcg]，四个等级的增益是 0 / 1 / 3 / 7；先算每道题，再对所有题取平均。位置已经算在指标里：东西在图里但不在框里的图，大多只能拿到 0 或 1 级。模型参评时，图库里每张图只编码一次，不带框；一道题的每一条是一个查询，一张图的得分是各条相似度的平均。

等级是模型标的，所以我们另外用人工盲测检查这套评测可不可信。三个人在 Flickr30k 验证集上做左右对比，共 170 组，每组并排给出两个模型对同一道题的前 10 名，左右随机摆放，由人判断哪一边更好。在评测分数相差 0.05 以上的 108 组里，两个人选同一边的比例是 83–84%，一个人和评测选同一边的比例是 85–86%，三人取多数后和评测一致的比例是 92%。也就是说，评测和人的一致程度不低于人和人之间。

比较两个模型时，还要知道分数差多少才算有差别。我们对题目重抽样来估计随机波动：六个图库合起来，两个模型的差在 0.006 以内就分不出高低。

### 结果

对比的方法有五个，按图库一侧的代价分成两组。

第一组和 BBox-SigLIP 一样，图库里存的是向量，查询时只做向量比对，底座都是 SigLIP2 base。原版 SigLIP2 只读描述、不看框，代表普通图文检索在这个任务上的水平。Sub-region Search 的 3×3 格子 [^jackl_static] 是相关工作里唯一用现成模型、可以直接复现的方法：我们按论文的做法实现，每张图切成 9 个重叠的格子，各用原版 SigLIP2 提一个向量，查询时在和框有重叠的格子里取描述的最高相似度。

第二组把框用在图像一侧，对应相关工作表里非对角线的结构；按问题定义里的分析，代价要么落在存储上，要么落在查询时的计算上。FG-CLIP 2 [^xie_fgclip2] 的区域特征是 $(I, b) \mid t$ 结构：每张图存下整张特征图，一个 patch 一个向量；查询时把框内的特征池化成一个向量，再和描述比。逐图抠框再编码是同一结构、什么都不预存的做法：把查询的框从图库的每张图上裁下来，裁出的图用原版 SigLIP2 的图像编码器编码，再和描述比。第三个借用 $(I, t) \mid b$ 结构的检测模型，分两阶段：先用原版 SigLIP2 按描述取前 100 名，再让 Grounding DINO [^liu_groundingdino] 在每张候选图上检测描述所说的东西，按检测框落在查询框内的程度加分。三者的实现见[附录 C](#附录-c对比方法与测量的细节)。

| 方法 | 每张图存 | 每次查询 | nDCG@10 |
|---|---|---|---|
| 原版 SigLIP2 | 1 个向量 | 3.9 ms | 0.300 |
| Sub-region Search | 9 个向量 | 4.1 ms | 0.417 |
| **BBox-SigLIP** | 1 个向量 | 4.3 ms | 0.600 |
| SigLIP2 + Grounding DINO | 1 个向量和原图 | 8.7 s | 0.590 |
| 逐图抠框再编码 | 原图 | 2.4 s | 0.659 |
| FG-CLIP 2 区域特征 | 约 930 个向量 | 23 ms | 0.691 |

表中的分数是六个图库平均的 nDCG@10。「每张图存」是图库一侧要预存的内容；「每次查询」是在 COCO 测试图库（5,900 张）上回答一条查询的用时，用一张 RTX PRO 6000 测得，图库一侧能提前算的都已算好并放在显存里。各图库的分数如下。

| nDCG@10 | Flickr30k 验证 | Flickr30k 测试 | COCO 验证 | COCO 测试 | 混合 验证 | 混合 测试 | 平均 |
|---|---|---|---|---|---|---|---|
| 原版 SigLIP2 | 0.297 | 0.272 | 0.280 | 0.280 | 0.323 | 0.344 | 0.300 |
| Sub-region Search | 0.428 | 0.398 | 0.410 | 0.412 | 0.415 | 0.436 | 0.417 |
| BBox-SigLIP | 0.589 | 0.601 | 0.590 | 0.580 | 0.630 | 0.608 | 0.600 |
| SigLIP2 + Grounding DINO | 0.592 | 0.583 | 0.607 | 0.613 | 0.561 | 0.584 | 0.590 |
| 逐图抠框再编码 | 0.674 | 0.658 | 0.674 | 0.664 | 0.641 | 0.641 | 0.659 |
| FG-CLIP 2 区域特征 | 0.696 | 0.702 | 0.690 | 0.697 | 0.673 | 0.690 | 0.691 |

只做向量比对的三个方法里，BBox-SigLIP 最高：六个图库平均 0.600，是原版 SigLIP2（0.300）的两倍，比 Sub-region Search（0.417）高 0.183，六个图库上的排序都一样，差距远大于 0.006 的随机波动。Sub-region Search 用上了框，所以比原版高；但框只能在 9 个固定的格子里挑，每张图还要存 9 个向量，而 BBox-SigLIP 每张图只存 1 个。

分数高于 BBox-SigLIP 的有两个，都在图像一侧付出了代价。FG-CLIP 2 的区域特征是 0.691，每张图要存约 930 个向量，约 1.4 MB，是一个向量的近千倍；查询时每张图还要做一次池化，没法直接建 ANN 索引。逐图抠框再编码是 0.659，每次查询要把整个图库重新编码一遍，5,900 张图用时 2.4 秒，是 BBox-SigLIP 的五百多倍，并且随图库大小成正比增长。这两个代价能省下多少，见[精度与代价](#精度与代价)。

两阶段的做法是 0.590，不高于 BBox-SigLIP，每次查询 8.7 秒。它在两个 COCO 图库上高于 BBox-SigLIP，在混合图库上低 0.02 到 0.07。Grounding DINO 公开的 base 权重在训练时用过 COCO 的检测标注（见其[官方仓库](https://github.com/IDEA-Research/GroundingDINO)的模型列表）；两个 COCO 图库的原图有 88% 在 COCO 检测的训练集 train2017 里，不过出题的 600 张图只有 31 张在其中。

分数随训练步数的变化见图 8。训到 2,500 步，分数就从 0.300 涨到 0.448，超过了 Sub-region Search，这一段占了全部涨幅的一半。之后越涨越慢：2 万步是 0.531，10 万步是 0.587，从 10 万步到 20 万步只涨了 0.013，15 万步以后的变化已经分不出高低。

{{< media
src="assets/score-vs-steps.svg"
caption="图 8：BBox-SigLIP 的分数随训练步数的变化（六个图库平均的 nDCG@10）。两条虚线是不训练的两个做法。"
>}}

图 9 是几个真实查询的例子。

{{< media
src="assets/query-examples.svg"
caption="图 9：每句描述各用三张容易混淆的图，换框前后两个模型给出的排序和分数。BBox-SigLIP 的结果跟着框变，原版 SigLIP2 的不变。"
>}}

### 精度与代价

分数更高的两个方法，一个贵在存储，一个贵在计算。这一节分别看：FG-CLIP 2 少存一些，分数怎么变；逐图抠框只算一小部分图，分数还剩多少。

FG-CLIP 2 的特征图可以存得粗一些。我们把特征图上相邻的格子取平均，让每张图存的向量逐步减少（图 10）。从约 930 个减到 238 个，分数几乎不变（0.688）；减到 62 个是 0.665；减到 18 个是 0.577，已经低于每张图只存 1 个向量的 BBox-SigLIP；减到 2 个左右是 0.310，和它不用框时（0.324）相当。要超过 BBox-SigLIP，这种做法每张图至少要存几十个向量。

{{< media
src="assets/storage-vs-score.svg"
caption="图 10：每张图存的向量数和分数。FG-CLIP 2 的曲线由特征图上相邻的格子取平均得到，蓝色虚线是 BBox-SigLIP 的分数。"
>}}

逐图抠框的代价在于要对整个图库做。先用只做向量比对的模型取前 $K$ 名，再只对这 $K$ 张图抠框编码，计算量就不再随图库增长；这时的分数取决于第一阶段把多少该找的图留在了前 $K$ 名里。下表比较两个第一阶段，重排时两个分数加权相加，权重在验证图库上选定（[附录 C](#附录-c对比方法与测量的细节)）。

| 第一阶段 | 不重排 | 重排前 100 名 | 重排前 500 名 | 重排整个图库 |
|---|---|---|---|---|
| 原版 SigLIP2 | 0.300 | 0.600 | 0.654 | 0.670 |
| BBox-SigLIP | 0.600 | 0.727 | 0.735 | 0.735 |

以 BBox-SigLIP 为第一阶段，只重排前 100 名就到 0.727，高于对整个图库逐图抠框的 0.659，和重排整个图库的 0.735 相差不到 0.01。每次查询用时 51 毫秒，对整个图库逐图抠框要 2.4 秒。以原版 SigLIP2 为第一阶段，重排前 100 名只有 0.600：完全符合的图有 85% 排在 BBox-SigLIP 的前 100 名里，原版 SigLIP2 只有 71%。逐图抠框因此适合接在 BBox-SigLIP 之后做重排，而不是和它二选一。

### 框不准时

评测集里的框是准确的，用户画的框不会这么准。我们保持图库和等级不变，只改查询的框再评分。改法有两种：挪开，框的大小不变，横向和纵向各随机移动，幅度不超过边长的一定比例；缩放，框的中心不变，边长乘以一个倍数（图 11）。

{{< media
src="assets/box-changes.svg"
caption="图 11：查询的框不准确时的分数。左：框被挪开；右：框被缩放。两条灰线是 2 万步的对照，虚线那条训练时不放大窗口。"
>}}

BBox-SigLIP 的分数随偏差平缓下降。挪开的幅度不超过边长的 10% 时是 0.595，到 30% 是 0.572，这时挪开的框和原来的框平均 IoU 只有 0.61；到 50% 是 0.533。边长放大到 1.25 倍分数不变（0.601），1.5 倍是 0.587，2 倍是 0.543；缩小到一半是 0.530，仍高于框准确时的 Sub-region Search（0.417）。框画大比画小更容易被容忍：放大到 1.5 倍和缩小到 0.75 倍相比，与原框的 IoU 更低（0.48 对 0.56），分数反而更高。这和任务的定义一致，框只要包含所说的东西就算匹配。

对偏大的框的容忍来自训练时的窗口放大。图 11 的两条灰线是 2 万步的一组对照（[附录 B](#附录-b对照实验)），区别只在训练时查询的窗口放不放大。框准确时两者分不出高低（0.534 和 0.531）；查询的框放大到 1.5 倍和 2 倍时，训练时不放大的一组分别低 0.037 和 0.065。

### SPEC 绝对位置基准

为了在第三方的公开基准上检验位置能力，我们采用 SPEC [^peng_spec] 的绝对位置子集。该子集的图是合成的，每张图只有一个物体，位于 3×3 九个位置之一；共 500 组，每组包含同一物体分别位于九个位置的 9 张图，以及 9 句各描述一个位置的句子。测试为九选一，随机水平是 11.1%，分两个方向：图找文从 9 句中选出与图相符的一句，文找图从 9 张图中选出与句子相符的一张。

SPEC 用句子描述位置，而 BBox-SigLIP 用框接收位置，因此我们把格子换成框：以物体所在的格子为框，描述只保留物体名。文找图时，一个查询对同组的 9 张图打分，取分数最高者。图找文时，固定一张图，用同一物体名搭配九个格子的框构成九个查询，取分数最高者；对应到三元组，即固定 $I$ 和 $t$、只改变 $b$。

| 模型 | 位置输入 | 图找文 | 文找图 |
|---|---|---|---|
| CLIP | 句子 | 12.6% | 12.3% |
| SPEC 作者微调的 CLIP | 句子 | 30.6% | 34.2% |
| 原版 SigLIP2 | 句子 | 12.0% | 11.9% |
| Sub-region Search | 框 | 19.3% | 17.6% |
| BBox-SigLIP | 框 | 95.4% | 94.9% |

以框输入位置的 BBox-SigLIP 在两个方向上都在 95% 左右。同样以框输入位置的 Sub-region Search 不到两成：与框有重叠的格子都参与打分，相邻位置因此难以区分。以句子输入位置的模型中，CLIP 和原版 SigLIP2 接近随机水平，SPEC 作者专门微调的 CLIP 也只有三成左右。表中前两行取自 SPEC 论文，原版 SigLIP2 由我们按论文的做法测得，直接读 SPEC 的原句。

### 位置写在图像向量里

BBox-SigLIP 的框只进查询，训练时图像编码器却也一起微调。原因是查询向量带上了位置，图像向量里也得有位置和它对上，而原版 SigLIP2 的图像向量里位置信息很少。下表让图像一侧保持原版 SigLIP2 不动、只在查询一侧下功夫，和两个编码器一起训练作对比。

| 图像编码器 | 查询编码器 | nDCG@10 |
|---|---|---|
| 原版 SigLIP2 | 原版 SigLIP2，只读描述 | 0.300 |
| 原版 SigLIP2 | BBox-SigLIP 的查询编码器 | 0.370 |
| 原版 SigLIP2，不参与训练 | 单独训练 2 万步 | 0.395 |
| 两个编码器一起训练 2 万步 | 同左 | 0.534 |
| 两个编码器一起训练 20 万步，即 BBox-SigLIP | 同左 | 0.600 |

沿用原版 SigLIP2 的图库向量、只把查询编码器换成 BBox-SigLIP 的，分数是 0.370。专门训练一个图像编码器不动的版本，分数是 0.395，同样步数下两个编码器一起训练是 0.534。这个版本没有学到位置：把查询的框换到左右镜像的位置，它的分数不变（0.394 和 0.395），一起训练的版本则从 0.534 降到 0.449。

从图像向量里也能直接看到这一点。在 10 万张带元素标注的内部图像上，我们用线性回归从图像向量预测元素偏在画面的左半边还是右半边。原版 SigLIP2 的向量只能解释这个量 0.5% 的方差，BBox-SigLIP 的向量能解释 42%；上下方向是 13% 和 49%。

位置是微调时写进图像向量的，由此带来两个代价。图库要用 BBox-SigLIP 重新提向量，不能沿用已有的 SigLIP2 向量。整句描述的通用图文检索也随之下降：Flickr30k 测试集上文找图的 R@1 从 80.5% 降到 49.5%，COCO 上从 52.9% 降到 22.6%。BBox-SigLIP 用于带框的查询，不替代通用的图文检索模型。

## 结论

本文提出 BBox-SigLIP，用一图一向量的双塔模型完成按内容和位置一起找图的 what-and-where 图像检索。它只在 SigLIP2 的查询一侧加了一个参数不到全模型 1% 的框编码器，在 WhatWhereBench 上的 nDCG@10 为 0.600，是原版 SigLIP2（0.300）的两倍，也高于每张图存 9 个向量的 Sub-region Search（0.417）。分数更高的做法要么每张图存约 930 个向量，要么每次查询重新编码整个图库；后者只用在 BBox-SigLIP 的前 100 名上，分数到 0.727。为评测这一任务，我们构建了 WhatWhereBench：六个图库、1,800 道题，对整个图库逐张标注等级，并用干扰图使不看框的模型拿不到高分；人工盲测表明，它与人的一致程度不低于人与人之间。在公开基准 SPEC 的绝对位置子集上，以框输入位置的 BBox-SigLIP 图找文和文找图分别为 95.4% 和 94.9%，而以句子输入位置的模型最高只有三成左右。

## 附录 A：实现细节

### 概念词

**概念词**从元素的类别名里取：转成小写，按字母切词，数字和标点丢掉；去掉 a、an、the、of、and、with、in、on、part、group、unit 这 11 个词；长度超过 3 的词去掉词尾的 s；最后去重。正文图 5 那张训练图的 7 个元素：

| 类别名 | 概念词 |
|---|---|
| `<woman 1>` | woman |
| `<face 1>` | face |
| `<lips 1>` | lip |
| `<hair 1>` | hair |
| `<rose 1>` | rose |
| `<flower head 1>` | flower, head |
| `<stem 1>` | stem |

去 s 的规则很粗，比如 glass 会变成 glas，但比对的两边用的是同一个规则，不受影响。

概念词只用在一处，给挪开的窗口划禁区：这个元素自己的紧框，加上图里所有和它有共同概念词的元素的框。同样大小的窗口随机试 48 个位置，都和禁区相交，这条查询就不配挪开的窗口。这个办法只认字面相同的词，名字不同的同一种东西认不出来，比如这张图里的 flower head 和 rose。

### 描述的四种写法

| 写法 | 比例 | 怎么得到 |
|---|---|---|
| 完整描述 | 25% | 标注里 desc 的原文 |
| 第一句 | 30% | desc 的第一句 |
| 关键词 | 35% | 从 desc 里挑 2 个词（20%）或 3 个词（15%） |
| 类别名 | 10% | label 去掉编号和虚词，比如 flower head |

挑关键词的办法：先去掉 123 个虚词和套话词（a、the、featuring、positioned 这一类）；类别名里的词只要在描述里出现过，就先留下一个，保证关键词里有这个东西本身；其余的词按出现次数从多到少补，次数相同时颜色词（共 25 个）优先，再按出现的先后；最后按原文顺序输出。图 5 里花头的描述就这样取成了 deep red bloom。

所有描述在进文本编码器之前转成小写，和 SigLIP2 预训练时一致。

### 查询编码器

| 项目 | 设置 |
|---|---|
| 框的特征 $\gamma(b)$ | 四个坐标除以 1000；每个坐标配 $K = 8$ 个频率（1 到 128 个周期）的正弦和余弦，连同坐标本身共 68 维 |
| 框的 MLP | 68 → 256 → 256，GELU |
| 融合的 MLP | 输入是 $u$ 和 $e$ 拼在一起，$d + 256$ → $d$ → $d$，GELU；最后一层的权重和偏置初始化为零 |
| 新增参数量 | base（$d = 768$）时共 146 万，占全模型的 0.4% |
| 学习率 | 两个 MLP 1e-4，两个编码器 1e-6 |

两处细节。正弦和余弦是周期函数，坐标取 0 和取 1 时它们的值完全相同，分不出画面的左边缘和右边缘，所以把坐标本身也放进特征。文本编码器最多读 64 个 token，超过的描述在训练里直接跳过，不截断；20 万步里一共跳过 376 条，不到百万分之二。

### 模型参数

| 项目 | 设置 |
|---|---|
| 底座 | SigLIP2 base-patch16-naflex |
| 总参数量 | 约 3.77 亿 |
| 图像编码器 | 0.93 亿参数 |
| 文本编码器 | 2.82 亿参数，其中词表嵌入 1.97 亿（25.6 万个词 × 768 维） |
| 新增的两个 MLP | 146 万参数 |
| 图像切分 | NaFlex，按原图宽高比切 16×16 的 patch，最多 1,024 个（官方默认 256），训练和推理一致 |
| 文本长度 | 最多 64 个 token，和 SigLIP2 一样 |
| 输出向量 | 图和查询各一个 768 维向量 |
| 微调范围 | 两个编码器都微调 |

两个编码器都改过，所以图库要用 BBox-SigLIP 重新提向量；图像编码器不参与训练时的结果见[位置写在图像向量里](#位置写在图像向量里)。

### 训练配置

| 项目 | 设置 |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition（96 GB），共 8 张 |
| 并行方式 | 数据并行（DDP），每卡每步 32 张图 |
| 每步图片数 | 256 |
| 优化器 | AdamW，β = (0.9, 0.98)，ε = 1e-8 |
| 学习率 | 两个编码器 1e-6；新加的两个 MLP 1e-4 |
| 学习率调度 | 预热 1,000 步，之后余弦衰减，最低到峰值的 10%；按 20 万步来排 |
| weight decay | 0.01 |
| 梯度裁剪 | 1.0 |
| 精度 | FP32 参数，BF16 前向 |
| 步数 | 20 万步，约 5,000 万张训练图各看一遍 |
| 训练用时 | 约 19 小时（约 152 GPU 小时） |

## 附录 B：对照实验

这里的各组都用 SigLIP2 base、正文的损失和同样的随机种子，训 2 万步，每组相对正文的做法只改一项设计；分数是 WhatWhereBench 六个图库平均的 nDCG@10。两组的差在 0.006 以内时分不出高低。

| 改动的一项 | nDCG@10 |
|---|---|
| 无，正文的做法 | **0.534** |
| 查询编码：分开编码，文本位置扩到 128 | 0.529 |
| 查询编码：JSON 文本，文本位置扩到 128 | 0.519 |
| 训练数据：窗口不放大 | 0.530 |
| 训练数据：不配挪开的窗口 | 0.511 |
| 训练数据：描述只用完整描述 | 0.479 |
| 图像编码器不参与训练 | 0.395 |

查询编码的两组里，JSON 文本指框和描述写成一段 JSON，整个送进文本编码器。JSON 比只写描述多二十多个 token，所以按 Long-CLIP [^zhang_longclip] 的做法，把文本位置表从 64 线性插值扩到 128。分开编码比 JSON 文本高 0.010；文本位置不扩展，分数不降（+0.005）。

训练数据的三组各去掉正文里的一项设计。不配挪开的窗口，分数低 0.023；描述只用完整描述、不用另外三种更短的写法，低 0.055。窗口不放大、只用紧框时，分数只低 0.004，分不出高低；窗口放大的作用要到查询的框偏大时才显出来，见[框不准时](#框不准时)。

图像编码器不参与训练时是 0.395，分析见[位置写在图像向量里](#位置写在图像向量里)。

## 附录 C：对比方法与测量的细节

**FG-CLIP 2 区域特征。** 模型是 FG-CLIP 2 base，图像按它官方说明的档位切成 128 到 1,024 个 patch。每张图存下图像编码器输出的整张特征图，六个图库上平均每张图 822 到 1,005 个向量。查询时把框对应到每张图的特征图上，用 RoIAlign 池化成一个向量，算法和模型自带的区域特征接口相同，再和按区域描述方式编码的文本向量算余弦相似度。少存向量的实验把特征图上相邻的 $f \times f$ 个格子取平均后再存，$f$ 取 2、4、8、16、32，框也相应地对到变粗的特征图上。

**逐图抠框再编码。** 对每条查询，把框从图库的每张图上裁下来，裁出的图用原版 SigLIP2 的图像编码器编码，最多 256 个 patch，再和描述的文本向量算相似度。

**两阶段。** 第一阶段用原版 SigLIP2 按描述取前 100 名。第二阶段用 Grounding DINO base，以描述为提示词在每张候选图上检测。一个检测框对查询的支持度是它的置信度乘以它落在查询框内的面积比例，取支持度最高的检测框；最终分数是 SigLIP2 的相似度加上 0.5 倍的支持度。候选的数量、权重、取支持度最高还是置信度最高的检测框，都在三个验证图库上选定。

**重排。** 第一阶段的前 $K$ 名用逐图抠框再编码的分数重排：两个分数各自在这 $K$ 张图内标准化，再加权相加。第二个分数的权重在三个验证图库上选定，以 BBox-SigLIP 为第一阶段、$K = 100$ 时是 4。

**用时。** 在 COCO 测试图库（5,900 张）上，用一张 NVIDIA RTX PRO 6000 Blackwell（96 GB）逐条回答查询，一条查询是一个框加一段描述。图库一侧能提前算的都已算好并放在显存里：图库向量、FG-CLIP 2 的特征图、逐图抠框用的已解码的图片。计时从查询编码开始，到取出前 10 名为止，取 30 条查询的中位数，用时以秒计的方法取 8 条。Sub-region Search 的用时用同样形状的随机向量测得，运算量与真实的格子向量相同。两阶段的做法每次查询要读入并解码 100 张候选图。

**框的改动。** 挪开时框的大小不变，横向和纵向的位移各在边长的 $\pm d$ 内均匀随机，越出画面时贴边，随机抽三次取平均。缩放时框的中心不变，宽和高乘以同一个倍数，越出画面的部分截掉。

**从图像向量读出位置。** 图像是 10 万张带元素标注的内部图像。每张图算一个量：落在左半幅的元素面积减去落在右半幅的，除以总面积。用岭回归从图像向量预测这个量，7 万张拟合，1 万张选正则强度，在其余 2 万张上算 $R^2$。上下方向同理。

**通用图文检索。** 用 Flickr30k 的 1,000 张测试图和 COCO 的 5,000 张测试图（Karpathy 划分 [^karpathy_splits]），每张图五句描述。BBox-SigLIP 的查询是一句描述配上整幅画面的框。

## 引用

{{< bibtex >}}

## 参考文献

[^adobe_findsimilar]: **Adobe.** *Find assets similar to another asset in Adobe Stock*. Adobe Stock Help, https://helpx.adobe.com/stock/web/search-for-assets/find-similar-assets.html.

[^changpinyo_whatwhere]: **Changpinyo, Soravit, et al.** *Telling the What while Pointing to the Where: Multimodal Queries for Image Retrieval*. 2021. *ICCV*, https://openaccess.thecvf.com/content/ICCV2021/html/Changpinyo_Telling_the_What_While_Pointing_to_the_Where_Multimodal_Queries_ICCV_2021_paper.html.

[^chen_cloc]: **Chen, Hong-You, et al.** *Contrastive Localized Language-Image Pre-Training*. 2025. *ICML*, https://proceedings.mlr.press/v267/chen25ah.html.

[^fu_objembed]: **Fu, Shenghao, et al.** *ObjEmbed: Towards Universal Multimodal Object Embeddings*. 2026. *ICML*, https://proceedings.mlr.press/v306/fu26p.html.

[^furuta_segretrieval]: **Furuta, Ryosuke, Naoto Inoue, and Toshihiko Yamasaki.** *Efficient and Interactive Spatial-Semantic Image Retrieval*. 2018. *MMM*, https://doi.org/10.1007/978-3-319-73603-7_16.

[^istock_copyspace]: **CreativePro.** *iStockphoto Makes it Easy for Designers to Match Copy to Images with New CopySpace Feature*. 2005, https://creativepro.com/istockphoto-makes-it-easy-for-designers-to-match-copy-to-images-with-new-copyspace-feature/.

[^jackl_dynamic]: **Jäckl, Bastian, et al.** *Dynamic Sub-region Search in Homogeneous Collections Using CLIP*. 2025. *SISAP*, https://doi.org/10.1007/978-3-032-06069-3_9.

[^jackl_static]: **Jäckl, Bastian, et al.** *Experimental Evaluation of Static Image Sub-Region-Based Search Models Using CLIP*. 2025. *SISAP*, https://doi.org/10.1007/978-3-032-06069-3_12.

[^jarvelin_ndcg]: **Järvelin, Kalervo, and Jaana Kekäläinen.** *Cumulated Gain-Based Evaluation of IR Techniques*. 2002. *ACM Transactions on Information Systems*, https://doi.org/10.1145/582415.582418.

[^jiang_rexthinker]: **Jiang, Qing, et al.** *Rex-Thinker: Grounded Object Referring via Chain-of-Thought Reasoning*. 2026. *ICLR*, https://proceedings.iclr.cc/paper_files/paper/2026/hash/f6770316cf8aa1524f6282d6a147dd0d-Abstract-Conference.html.

[^kamath_mdetr]: **Kamath, Aishwarya, et al.** *MDETR – Modulated Detection for End-to-End Multi-Modal Understanding*. 2021. *ICCV*, https://openaccess.thecvf.com/content/ICCV2021/html/Kamath_MDETR_-_Modulated_Detection_for_End-to-End_Multi-Modal_Understanding_ICCV_2021_paper.html.

[^karpathy_splits]: **Karpathy, Andrej, and Li Fei-Fei.** *Deep Visual-Semantic Alignments for Generating Image Descriptions*. 2015. *CVPR*, https://openaccess.thecvf.com/content_cvpr_2015/html/Karpathy_Deep_Visual-Semantic_Alignments_2015_CVPR_paper.html.

[^karpukhin_dpr]: **Karpukhin, Vladimir, et al.** *Dense Passage Retrieval for Open-Domain Question Answering*. 2020. *EMNLP*, https://aclanthology.org/2020.emnlp-main.550/.

[^kilickaya_cal]: **Kilickaya, Mert, and Arnold W. M. Smeulders.** *Structured Visual Search via Composition-aware Learning*. 2021. *WACV*, https://openaccess.thecvf.com/content/WACV2021/html/Kilickaya_Structured_Visual_Search_via_Composition-Aware_Learning_WACV_2021_paper.html.

[^kloda_data]: **Kloda, Vojtěch, Jakub Lokoč, and Bastian Jäckl.** *User Study Results on Localized Sub-Region Search in Homogeneous Marine Collections*. 2026. *Zenodo*, https://zenodo.org/records/21258545.

[^kloda_subregion]: **Kloda, Vojtěch, et al.** *A User Study on Localized Sub-Region Search in Homogeneous Marine Collections*. 2026. *Information Systems*, https://doi.org/10.1016/j.is.2026.102774.

[^li_glip]: **Li, Liunian Harold, et al.** *Grounded Language-Image Pre-training*. 2022. *CVPR*, https://openaccess.thecvf.com/content/CVPR2022/html/Li_Grounded_Language-Image_Pre-Training_CVPR_2022_paper.html.

[^lin_coco]: **Lin, Tsung-Yi, et al.** *Microsoft COCO: Common Objects in Context*. 2014. *ECCV*, https://doi.org/10.1007/978-3-319-10602-1_48.

[^liu_groundingdino]: **Liu, Shilong, et al.** *Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection*. 2024. *ECCV*, https://doi.org/10.1007/978-3-031-72970-6_3.

[^mai_spatialsemantic]: **Mai, Long, et al.** *Spatial-Semantic Image Search by Visual Feature Synthesis*. 2017. *CVPR*, https://openaccess.thecvf.com/content_cvpr_2017/html/Mai_Spatial-Semantic_Image_Search_CVPR_2017_paper.html.

[^minderer_owlvit]: **Minderer, Matthias, et al.** *Simple Open-Vocabulary Object Detection*. 2022. *ECCV*, https://doi.org/10.1007/978-3-031-20080-9_42.

[^peng_kosmos2]: **Peng, Zhiliang, et al.** *Grounding Multimodal Large Language Models to the World*. 2024. *ICLR*, https://proceedings.iclr.cc/paper_files/paper/2024/hash/e112a4671e8779aa9f640a0e3f81bd26-Abstract-Conference.html.

[^peng_spec]: **Peng, Wujian, et al.** *Synthesize, Diagnose, and Optimize: Towards Fine-Grained Vision-Language Understanding*. 2024. *CVPR*, https://openaccess.thecvf.com/content/CVPR2024/html/Peng_Synthesize_Diagnose_and_Optimize_Towards_Fine-Grained_Vision-Language_Understanding_CVPR_2024_paper.html.

[^petapixel_shutterstock]: **PetaPixel.** *Shutterstock's Composition Aware AI Photo Search Uses Deep Learning*. 2017, https://petapixel.com/2017/10/13/shutterstocks-composition-aware-ai-photo-search-uses-deep-learning/.

[^radford_clip]: **Radford, Alec, et al.** *Learning Transferable Visual Models From Natural Language Supervision*. 2021. *ICML*, https://proceedings.mlr.press/v139/radford21a.html.

[^ranzinger_patent]: **Ranzinger, Mike, and Heath Hohwald.** *Composition Aware Image Querying*. 2019. *US Patent 10,503,775 B1*, https://patents.google.com/patent/US10503775B1/en.

[^sun_alphaclip]: **Sun, Zeyi, et al.** *Alpha-CLIP: A CLIP Model Focusing on Wherever You Want*. 2024. *CVPR*, https://openaccess.thecvf.com/content/CVPR2024/html/Sun_Alpha-CLIP_A_CLIP_Model_Focusing_on_Wherever_You_Want_CVPR_2024_paper.html.

[^tschannen_siglip2]: **Tschannen, Michael, et al.** *SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features*. 2025. *arXiv*, https://arxiv.org/abs/2502.14786.

[^wang_gar]: **Wang, Haochen, et al.** *Grasp Any Region: Towards Precise, Contextual Pixel Understanding for Multimodal LLMs*. 2026. *ICLR*, https://proceedings.iclr.cc/paper_files/paper/2026/hash/04b84142b99dae8560b517401e6e5275-Abstract-Conference.html.

[^wu_ovsurvey]: **Wu, Jianzong, et al.** *Towards Open Vocabulary Learning: A Survey*. 2024. *TPAMI*, https://doi.org/10.1109/TPAMI.2024.3361862.

[^xiao_vgsurvey]: **Xiao, Linhui, et al.** *Toward Visual Grounding: A Survey*. 2026. *TPAMI*, https://doi.org/10.1109/TPAMI.2025.3630635.

[^xie_fgclip]: **Xie, Chunyu, et al.** *FG-CLIP: Fine-Grained Visual and Textual Alignment*. 2025. *ICML*, https://proceedings.mlr.press/v267/xie25k.html.

[^xie_fgclip2]: **Xie, Chunyu, et al.** *FG-CLIP 2: A Bilingual Fine-grained Vision-Language Alignment Model*. 2026. *ICML*, https://proceedings.mlr.press/v306/xie26y.html.

[^xu_conceptmap]: **Xu, Hao, et al.** *Image Search by Concept Map*. 2010. *SIGIR*, https://doi.org/10.1145/1835449.1835497.

[^you_ferret]: **You, Haoxuan, et al.** *Ferret: Refer and Ground Anything Anywhere at Any Granularity*. 2024. *ICLR*, https://proceedings.iclr.cc/paper_files/paper/2024/hash/fd6613131889a4b656206c50a8bd7790-Abstract-Conference.html.

[^young_flickr30k]: **Young, Peter, et al.** *From Image Descriptions to Visual Denotations: New Similarity Metrics for Semantic Inference over Event Descriptions*. 2014. *TACL*, https://aclanthology.org/Q14-1006/.

[^yu_refcoco]: **Yu, Licheng, et al.** *Modeling Context in Referring Expressions*. 2016. *ECCV*, https://doi.org/10.1007/978-3-319-46475-6_5.

[^zhai_siglip]: **Zhai, Xiaohua, et al.** *Sigmoid Loss for Language Image Pre-Training*. 2023. *ICCV*, https://openaccess.thecvf.com/content/ICCV2023/html/Zhai_Sigmoid_Loss_for_Language_Image_Pre-Training_ICCV_2023_paper.html.

[^zhang_longclip]: **Zhang, Beichen, et al.** *Long-CLIP: Unlocking the Long-Text Capability of CLIP*. 2024. *ECCV*, https://doi.org/10.1007/978-3-031-72983-6_18.

[^zheng_uniref]: **Zheng, Duo, et al.** *Towards Unifying Reference Expression Generation and Comprehension*. 2022. *EMNLP*, https://aclanthology.org/2022.emnlp-main.442/.

[^zhong_regionclip]: **Zhong, Yiwu, et al.** *RegionCLIP: Region-based Language-Image Pretraining*. 2022. *CVPR*, https://openaccess.thecvf.com/content/CVPR2022/html/Zhong_RegionCLIP_Region-Based_Language-Image_Pretraining_CVPR_2022_paper.html.
