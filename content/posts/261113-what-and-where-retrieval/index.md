---
date: '2026-11-13T11:28:01+08:00'
title: 'BBox-SigLIP: A Better Way to Find Images by What and Where'
author:
  - Elliot Shichao Song
summary: 'BBox-SigLIP 按内容和位置一起找图，图库中每张图只存一个向量；在 WhatWhereBench 上的 nDCG@10 为 0.600，是原版 SigLIP2 的两倍。'
tags:
  - retrieval
  - siglip
  - contrastive-learning
  - spatial-reasoning
  - ANN
math: true
---

- **可公开的资源（占位，待整理）：**
  - 模型：BBox-SigLIP（SigLIP2 base，20 万步），还没整理发布
  - 实验记录：W&B [songsc-team/bbox-siglip](https://forge.coreweave.com/wandb/songsc-team/bbox-siglip)（待换成本文这次训练的记录）
  - 示例训练数据：100 对图像与标注 JSON，JSON 只保留训练时用到的字段
  - 评测集：WhatWhereBench，六个图库、1,800 道题，每道题对整个图库逐张标了等级（其中混合图库是内部图片，公开前要先处理）
  - 推理代码：查询怎么编码、怎么打分
  - 评测代码：WhatWhereBench 的 nDCG@10，加上 SPEC 的「格子换成框」转换
  - 训练代码：采样和损失

## 引言

用 CLIP、SigLIP 这类模型搜图，查询是一句话，比如「一只狗」，返回的是内容最像的图。但有时候，人想要的不只是图里有什么，还有它在哪儿。比如翻手机相册的人可能想找到「狗在右下角的那张照片」（图 1）。普通的图文检索只匹配内容，同一只狗在左边还是在右边，分数几乎一样。

一些图库网站曾做过类似的功能，但都没有开源实现。比如 iStock 可以在 3×3 的格子里指定哪里要留白 [^istock_copyspace]，Shutterstock 试过把关键词拖到版面上的某个位置再搜 [^petapixel_shutterstock]，Adobe Stock 能在示例图里拖动一个物体再找相似的图 [^adobe_findsimilar]。

学术上，这个问题探索得还不多。已有的方法通常在图像一侧下功夫：要么给每张图存一张空间特征图 [^xu_conceptmap][^mai_spatialsemantic][^kilickaya_cal]，要么给每个候选框各存一个向量 [^xie_fgclip][^chen_cloc][^fu_objembed]。用这样的表示建近似最近邻（ANN）索引，索引要比一图一向量大一到两个数量级。

因此我们提出 BBox-SigLIP，一个按精细内容和精确位置一起找图的图文表征模型。用它建库，**每张图只需要存一个向量**，和普通的 SigLIP 检索完全一样，IVF-PQ 这类 ANN 索引照常能用。位置和描述都放在查询里：一个框，坐标 $[x_1, y_1, x_2, y_2]$ 归一化到 0–1000；一段描述，说框里应该有什么。图 1 是一个例子：查询给出狗的精确位置和一段细致的描述，狗确实在框里的那张图分最高。

{{< media
src="assets/query-and-scores.svg"
caption="图 1：BBox-SigLIP 是一个双塔模型。查询是一个框加一段描述，进查询编码器得到一个向量 f(b, t)；图库里每张图进图像编码器，各得到一个向量 g(I)，可以离线算好。红色是查询给定的框：狗确实在框里的第一张图分最高；同一张图左右镜像、狗在别处、框里是别的东西，分数都更低。"
>}}

BBox-SigLIP 以 SigLIP2 为基座，只在查询一侧简单改动，描述照常送进文本编码器，框由一个很小的网络单独编码，再作为修正量加到文本向量上；这个修正量从零开始，所以训练的起点就是 SigLIP2 本身。分数是两个向量的点积（图 1）。训练时我们用带框的数据把两个编码器一起微调，让图像编码器把「什么东西在哪儿」压进一个向量。损失就是 SigLIP 的 sigmoid 损失，只多了一种负样本：同一张图、同一段描述，把框挪到别处。

本文的贡献有三点：

- **提出 BBox-SigLIP**，一个按内容和位置一起找图的图文表征模型，图库中每张图只存一个向量。它只在 SigLIP2 的查询一侧加了一个很小的框编码器，参数不到全模型的 1%；在 WhatWhereBench 上的 nDCG@10 为 0.600，是原版 SigLIP2（0.299）的两倍，也高于每张图存 9 个向量的 Sub-region Search（0.416）。同一个模型还能用于另外两个方向：给定图和描述找框，给定图和框找描述（图 2）。
- **构建评测集 WhatWhereBench。** 六个图库（Flickr30k、COCO 和一个内部的混合图库，各有验证集和测试集），共 1,800 道题。每道题对图库中的每张图都标注了等级，用 nDCG@10 计分；每张出题的图都配有把东西挪出框的干扰图，不看框的模型拿不到高分。三人盲测中，它与人的一致程度不低于人与人之间。
- **在公开基准 SPEC 的绝对位置子集上，图找文 95.4%，文找图 95.1%**（九选一，随机水平 11.1%）。同样以框输入位置的 Sub-region Search 不到两成；以句子输入位置的模型中，SPEC 作者专门微调的 CLIP 最高，为 30.6% / 34.2%。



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

{{% admonition type="tip" title="证明：任务结构与模型结构匹配时时空复杂度最优" open=true %}}
双塔模型把三个量分成不重叠的两组 $X$ 和 $Y$，各进一个编码器，分数是两个向量的点积：

$$s(I, b, t) = \langle \phi(X),\ \psi(Y) \rangle$$

记 $u$ 所在的一组为 $Y$。若 $Y = \{u\}$，所有候选的 $\psi(u)$ 都能提前算好，查询时只需把已知量编码一次，再做 $|\mathcal{U}|$ 次点积；否则 $u$ 要和已知量一起进编码器，每个候选都得重新编码一次：

$$\mathrm{cost}(u) = \begin{cases} C_{\mathrm{enc}} + |\mathcal{U}| \, C_{\mathrm{dot}}, & Y = \{u\} \\ |\mathcal{U}| \, C_{\mathrm{enc}}, & Y \neq \{u\} \end{cases}$$

其中 $C_{\mathrm{enc}}$ 是一次编码，$C_{\mathrm{dot}}$ 是一次点积，并且 $C_{\mathrm{enc}} \gg C_{\mathrm{dot}}$。

以 what-and-where 任务为例，$|\mathcal{I}|$ 可以有几百万甚至数十亿，只有 $Y = \{I\}$ 付得起。$Y = \{I, b\}$ 时也可以给每张图预存 $K$ 个候选框的 $\psi(I, b)$，但存储变成 $K$ 倍，查询的框也只能就近对上某个候选框。
{{% /admonition %}}

## 相关工作

根据任务和模型结构我们可以非常清晰的分出来12 种方法。下表的列是三类任务；行是模型结构，也就是三个量怎样分组编码，竖线右边是单独成组的量：$(b, t) \mid I$ 是框和描述一起编码、图单独编码，以此类推；$(I, b, t)$ 是单塔，三个量在同一个网络里一起算，比如多模态大模型。并且我们知道只有对角线上的方法是在对应任务上高效的。

实际上第二三列的任务，detection，classfication，caption 都是研究很充分的领域，完整的梳理也有相关综述 [^xiao_vgsurvey] [^wu_ovsurvey]。而第一种目前还没有充分的研究。而据我们所知，第一列的 what-and-where 任务尚只有这列出的 7 份工作。

| | 已知 $(b, t)$ 找 $I$ | 已知 $(I, t)$ 找 $b$ | 已知 $(I, b)$ 找 $t$ |
|---|---|---|---|
| ${(b, t) \mid I}$ | <small>Spatial&#8209;Semantic&nbsp;Search&nbsp;<small>CVPR'17</small>&nbsp;[^mai_spatialsemantic]<br>FCN&#8209;based&nbsp;Retrieval&nbsp;<small>MMM'18</small>&nbsp;[^furuta_segretrieval]<br>Text+Trace&nbsp;Model&nbsp;<small>ICCV'21</small>&nbsp;[^changpinyo_whatwhere]<br>**BBox&#8209;SigLIP**&nbsp;<small>本文</small></small> | <small>暂无</small> | <small>暂无</small> |
| ${(I, t) \mid b}$ | <small>不可行</small> | <small>MDETR&nbsp;<small>ICCV'21</small>&nbsp;[^kamath_mdetr]<br>GLIP&nbsp;<small>CVPR'22</small>&nbsp;[^li_glip]<br>Grounding&nbsp;DINO&nbsp;<small>ECCV'24</small>&nbsp;[^liu_groundingdino]</small> | <small>暂无</small> |
| ${(I, b) \mid t}$ | <small>Concept&nbsp;Map&nbsp;<small>SIGIR'10</small>&nbsp;[^xu_conceptmap]<br>Shutterstock&nbsp;构图检索&nbsp;<small>US&nbsp;Patent'19</small>&nbsp;[^ranzinger_patent]<br>Sub&#8209;region&nbsp;Search&nbsp;<small>Inf.&nbsp;Syst.&#39;26</small>&nbsp;[^kloda_subregion]</small> | <small>OWL&#8209;ViT&nbsp;<small>ECCV'22</small>&nbsp;[^minderer_owlvit]<br>RegionCLIP&nbsp;<small>CVPR'22</small>&nbsp;[^zhong_regionclip]<br>ObjEmbed&nbsp;<small>ICML'26</small>&nbsp;[^fu_objembed]</small> | <small>Alpha&#8209;CLIP&nbsp;<small>CVPR'24</small>&nbsp;[^sun_alphaclip]<br>CLOC&nbsp;<small>ICML'25</small>&nbsp;[^chen_cloc]<br>FG&#8209;CLIP&nbsp;2&nbsp;<small>ICML'26</small>&nbsp;[^xie_fgclip2]</small> |
| ${(I, b, t)}$ | <small>不可行</small> | <small>Kosmos&#8209;2&nbsp;<small>ICLR'24</small>&nbsp;[^peng_kosmos2]<br>Rex&#8209;Thinker&nbsp;<small>ICLR'26</small>&nbsp;[^jiang_rexthinker]</small> | <small>UniRef&nbsp;<small>EMNLP'22</small>&nbsp;[^zheng_uniref]<br>Ferret&nbsp;<small>ICLR'24</small>&nbsp;[^you_ferret]<br>GAR&nbsp;<small>ICLR'26</small>&nbsp;[^wang_gar]</small> |

第一列中以找图为目标的七个方法，差别在查询长什么样、框进了哪一侧、每张图要存什么（图 3）。和我们结构相同、都是 $(b, t) \mid I$ 的有三项。最接近的是 **Text+Trace Model** [^changpinyo_whatwhere]，「what+where 检索」这个叫法就出自这篇，图库一侧也和我们一样，每张图只存一个向量。但它的查询不是为找图设计的，而是直接搬用 Localized Narratives 的标注方式：标注员一边口述整张图，一边移动鼠标，每段话说出时鼠标扫过的范围取成一个框。位置因此只是说话时鼠标恰好停在哪里，不是用户有意圈出的范围：语音和鼠标对不齐，论文要在时间和空间上各放宽一圈才能用，"we can see" 这类虚词也带着轨迹。我们统计过它的评测数据，每条口述平均被切成 36 到 50 段，每段平均只有 1.1 个词，11% 到 15% 的段落里没有任何轨迹点。用户想找一只在右下角的狗，也得先把整张图用语音讲一遍，甚至不能通过文本搜索。另一项是 **Spatial-Semantic Search** [^mai_spatialsemantic]：它把画布上的词向量合成一张 7×7×832 的查询特征图，和图库里固定的 GoogLeNet 特征图整张比。结构对得上，但每张图存的是摊平后约 4 万维的空间特征图，是一个 SigLIP2 向量的几十倍（so400m 的 1,152 维算是 35 倍），查询也只能是单个词。**FCN-based Retrieval** [^furuta_segretrieval] 和它类似：用户在画布上直接画一张语义分割图，每块区域涂一个类别；每张图离线存一张 DeepLab 输出的 60 类、64×64 的概率图，摊平约 24.6 万维，再用乘积量化压缩。它的区域可以是任意形状，但查询同样只能用这 60 个固定类别。

{{< media
src="assets/where-the-box-goes.svg"
caption="图 3：找图的七个方法。左边是查询和查询编码器的输出，右边是每张图存的东西。上面四行框和描述一起进查询编码器（表中 (b, t) | I），下面三行框只在打分时作用在图的格子或区域上（表中 (I, b) | t）。"
>}}

**Concept Map** [^xu_conceptmap] 和 **Shutterstock 构图检索** [^ranzinger_patent] 要找的是图，模型结构却是 $(I, b) \mid t$，任务和结构从一开始就对不上，注定低效：每张图要存一整张网格、每格一份特征；每来一个查询，都要拿关键词和每张图的每个格子比一遍，计算和存储都是格子数的倍数，框也只能对齐到格子边界。两者做法相同：离线把每张图切成网格，每格存一份特征；关键词单独编码；查询时先算关键词和每个格子的匹配度，得到一张热力图，再按用户给的位置读出分数。不同的只是各模块的实现：格子特征分别是视觉词袋直方图、CNN 向量，关键词分别表示成网页搜图挖出的视觉实例、神经语言模型的词向量，位置分别来自可拉伸的矩形、画布上的点。

**Sub-region Search** [^kloda_subregion] 的结构也是 $(I, b) \mid t$，只是每块的特征换成了现成的 SigLIP 向量，描述因此可以是任意一句话。离线把每张图切成 3×3 的重叠格子，或者用 SAM2 一类的分割模型切成若干区域，每块存一个向量 [^jackl_static] [^jackl_dynamic]；查询时框只用来挑出和它有重叠的块，取描述和这些块的最高相似度，分割的版本再加一项框和区域的几何距离。检索用的模型都是现成的，没有训练，存储和计算仍是块数的倍数。

以上工作训练出来的模型都没有公开。评测方面，公开的数据有两份。一份是 Text+Trace Model 用的 Localized Narratives，但是由于他的方法设定过于奇怪，我们不打算在本文中采用。另一份是 Sub-region Search 的水下视频标注 [^kloda_data]，但没有附带图片，我们同样不采用。

## 方法：BBox-SigLIP

BBox-SigLIP 以 Google 的 SigLIP2 [^tschannen_siglip2] 为基座：两个编码器原样沿用，查询一侧加一个很小的框编码器，再用带框的数据一起微调。接下来依次讲查询怎么编码，训练数据怎么从标注造出来，损失怎么算。模型和训练配置见[附录 A](#附录-a实现细节)。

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
caption="图 4：BBox-SigLIP 的结构。描述进文本编码器得到 u；框展开成正弦、余弦特征，进一个小 MLP 得到 e；另一个小 MLP 读入 u 和 e，输出修正量 Δ，加回 u 上再归一化，就是查询向量 f(b, t)。图像进图像编码器得到 g(I)，分数是两个向量的点积。红框的两个 MLP 是新加的；训练开始时 Δ = 0。"
>}}

第二个 MLP 的最后一层初始化为零，所以训练开始时 $f(b, t) = u$：带框的查询和只有描述时分数完全一样。模型从 SigLIP2 现成的图文检索能力出发，框的作用是训练中一点点加进来的。两个 MLP 加起来不到整个模型参数量的 1%；它们从零学起，学习率比两个编码器高，取值见附录 A。

更省事的做法是把框也写成文字，和描述拼成一段 JSON 整个送进文本编码器，一个新模块都不用加。我们一开始就是这么做的，后来换掉了。框和 JSON 的格式符号要占掉二十多个 token，而 SigLIP2 的文本编码器一共只读 64 个，留给描述的不到 40 个，得把位置表扩到 128 再训练。分开编码后，文本编码器的输入和预训练时一样，64 个 token 全留给描述，位置表不用动。同样的训练下，分开编码的检索效果也更好，对比见[附录 B](#附录-b2-万步下的对照)。

### 训练数据

训练图是品类多样的约 5,000 万张非公开的通用图像，造训练查询需要每张图逐个元素的框和描述。内部实测 Gemini 的位置标注较准，但成本太高，所以我们先用 Gemini 的标注微调 Qwen3.5-4B，再用它逐张标注全部训练图（贪心解码，不开思考模式），prompt 如下：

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
caption="图 5：一张训练图怎样变成训练查询，三行依次对应标注、造查询和挪开的窗口。① 标注：上面那条标注画在原图上，7 个元素都能造查询；蓝框是花头的紧框 b*。② 查询：窗口和描述各按比例抽一种写法，红色是这次抽到的：紧框放大成窗口 b，描述取 2–3 个关键词。③ 挪开的窗口：描述不变，同样大小的窗口挪到左边，避开花头自己的紧框；这张图里没有别的元素和它同名。图片来自 Pixabay。"
>}}

每张图从标注的元素里随机取 4 个，各造一条查询 $(b, t)$（图 5 ②）。本节和下一节把查询的框 $b$ 称为窗口，以区别于标注的紧框 $b^\star$：

- **窗口**：有 1/3 的概率直接用紧框 $b^\star$；为了满足用户的模糊查询，其他时候把宽高随机放大 5%–90%，放大后的窗口仍然包含 $b^\star$。
- **描述**：有四种写法，完整描述、第一句、2–3 个关键词、类别名，比例是 25 / 30 / 35 / 10%，让模型既读得了长描述，也接得住只打几个词的查询。

前 2 条查询还各配一个挪开的窗口（图 5 ③），作为同一张图上的负样本：描述不变，把同样大小的窗口随机挪到别处，不和这个元素的紧框 $b^\star$ 相交。同一种东西可能在图里出现好几次，比如两只狗，窗口挪到另一只狗身上就不该算负样本，所以挪开的窗口还要避开同名的元素：两个元素的类别名去掉虚词和词尾的 s 之后，只要有一个词相同，就当作同一种东西。随机试过一批位置都避不开时，这条查询就不配挪开的窗口。完整的规则见[附录 A](#附录-a实现细节)。

### 损失

训练时一批 $N = 256$ 张图，每张出 4 条原窗口查询和至多 2 条挪开的窗口查询。进损失的对有三种（图 6）：

- 原窗口查询和它来源的那张图：窗口包含 $b^\star$，标为匹配；
- 原窗口查询和批里其他的图：和 SigLIP [^zhai_siglip] 一样当作负样本，标为不匹配；
- 挪开的窗口查询和它来源的那张图：窗口和 $b^\star$ 不相交，标为不匹配。

挪开的窗口是为它自己那张图造的负样本，只和那张图配对。

{{< media
src="assets/loss-matrix.svg"
caption="图 6：一批 4 张图的分数矩阵（示意，行是图、列是查询）。每张图出 4 条原窗口查询和 2 条挪开的窗口查询，每格是一对查询和图：绿色是原窗口查询配自己的图，标为匹配；灰色是原窗口查询配别的图，红色是挪开的窗口查询配自己的图，都标为不匹配；虚线空格不进损失。"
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

一步里第一种对有 $4N = 1{,}024$ 个，第二种有 $4N(N-1) \approx 26$ 万个，第三种至多 $2N = 512$ 个，只占千分之二。我们试过给第三种对单独加权，从 0.3 倍到 30 倍，没有一个比不加权更好（见[附录 B](#附录-b2-万步下的对照)），所以损失里没有任何系数。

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

比较两个模型时，还要知道分数差多少才算有差别。我们对题目重抽样来估计随机波动：六个图库合起来，两个模型的差在 0.006 以内就分不出高低；同一设置换一个随机种子，分数相差 0.004。

### 结果

我们把 BBox-SigLIP 和两个不用训练的做法放在一起比，三者的底座都是 SigLIP2 base。第一个是原版 SigLIP2，它只读描述、不看框，代表普通图文检索在这个任务上的水平。第二个是 Sub-region Search 的 3×3 格子 [^jackl_static]：相关工作里只有它用的是现成模型，可以直接复现。我们按论文的做法实现，每张图切成 9 个重叠的格子，各用原版 SigLIP2 提一个向量，查询时在和框有重叠的格子里取描述的最高相似度。

| nDCG@10 | Flickr30k 验证 | Flickr30k 测试 | COCO 验证 | COCO 测试 | 混合 验证 | 混合 测试 | 平均 |
|---|---|---|---|---|---|---|---|
| 原版 SigLIP2 | 0.296 | 0.272 | 0.280 | 0.279 | 0.324 | 0.346 | 0.299 |
| Sub-region Search | 0.427 | 0.396 | 0.411 | 0.414 | 0.412 | 0.435 | 0.416 |
| BBox-SigLIP | 0.590 | 0.601 | 0.588 | 0.579 | 0.633 | 0.608 | 0.600 |

BBox-SigLIP 在六个图库上平均是 0.600，是原版 SigLIP2（0.299）的两倍，比 Sub-region Search（0.416）高 0.184。六个图库上的排序都一样，差距远大于 0.006 的随机波动。Sub-region Search 用上了框，所以比原版高；但框只能在 9 个固定的格子里挑，每张图还要存 9 个向量，而 BBox-SigLIP 每张图只存 1 个。

分数随训练步数的变化见图 8。训到 2,500 步，分数就从 0.299 涨到 0.448，超过了 Sub-region Search，这一段占了全部涨幅的一半。之后越涨越慢：2 万步是 0.532，10 万步是 0.587，从 10 万步到 20 万步只涨了 0.013，15 万步以后的变化已经分不出高低。

{{< media
src="assets/score-vs-steps.svg"
caption="图 8：BBox-SigLIP 的分数随训练步数的变化（六个图库平均的 nDCG@10）。两条虚线是不训练的两个做法。"
>}}

图 9 是几个真实查询的例子。

{{< media
src="assets/query-examples.svg"
caption="图 9：每句描述各用三张容易混淆的图，换框前后两个模型给出的排序和分数。BBox-SigLIP 的结果跟着框变，原版 SigLIP2 的不变。"
>}}

### SPEC 绝对位置基准

为了在第三方的公开基准上检验位置能力，我们采用 SPEC [^peng_spec] 的绝对位置子集。该子集的图是合成的，每张图只有一个物体，位于 3×3 九个位置之一；共 500 组，每组包含同一物体分别位于九个位置的 9 张图，以及 9 句各描述一个位置的句子。测试为九选一，随机水平是 11.1%，分两个方向：图找文从 9 句中选出与图相符的一句，文找图从 9 张图中选出与句子相符的一张。

SPEC 用句子描述位置，而 BBox-SigLIP 用框接收位置，因此我们把格子换成框：以物体所在的格子为框，描述只保留物体名。文找图时，一个查询对同组的 9 张图打分，取分数最高者。图找文时，固定一张图，用同一物体名搭配九个格子的框构成九个查询，取分数最高者；对应到三元组，即固定 $I$ 和 $t$、只改变 $b$。

| 模型 | 位置输入 | 图找文 | 文找图 |
|---|---|---|---|
| CLIP | 句子 | 12.6% | 12.3% |
| SPEC 作者微调的 CLIP | 句子 | 30.6% | 34.2% |
| 原版 SigLIP2 | 句子 | 12.0% | 11.9% |
| Sub-region Search | 框 | 19.3% | 17.6% |
| BBox-SigLIP | 框 | 95.4% | 95.1% |

以框输入位置的 BBox-SigLIP 在两个方向上都超过 95%。同样以框输入位置的 Sub-region Search 不到两成：与框有重叠的格子都参与打分，相邻位置因此难以区分。以句子输入位置的模型中，CLIP 和原版 SigLIP2 接近随机水平，SPEC 作者专门微调的 CLIP 也只有三成左右。表中前两行取自 SPEC 论文，原版 SigLIP2 由我们按论文的做法测得，直接读 SPEC 的原句。

## 结论

本文提出 BBox-SigLIP，用一图一向量的双塔模型完成按内容和位置一起找图的 what-and-where 图像检索。它只在 SigLIP2 的查询一侧加了一个参数不到全模型 1% 的框编码器，在 WhatWhereBench 上的 nDCG@10 为 0.600，是原版 SigLIP2（0.299）的两倍，也高于每张图存 9 个向量的 Sub-region Search（0.416）。为评测这一任务，我们构建了 WhatWhereBench：六个图库、1,800 道题，对整个图库逐张标注等级，并用干扰图使不看框的模型拿不到高分；人工盲测表明，它与人的一致程度不低于人与人之间。在公开基准 SPEC 的绝对位置子集上，以框输入位置的 BBox-SigLIP 图找文和文找图分别为 95.4% 和 95.1%，而以句子输入位置的模型最高只有三成左右。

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

概念词只用在一处，给挪开的窗口划禁区：这个元素自己的紧框，加上图里所有和它有共同概念词的元素的框。同样大小的窗口随机试 48 个位置，都和禁区相交，这条查询就不配挪开的窗口。这个办法只认字面相同的词，名字不同的同一种东西认不出来，比如这张图里的 flower head 和 rose。我们试过手写一张同义词大类表来补，分数没有差别（[附录 B](#附录-b2-万步下的对照)），就没有保留。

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

两个编码器都改过，所以图库要用 BBox-SigLIP 重新提向量。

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

## 附录 B：2 万步下的对照

这里的每一组都用 SigLIP2 base、同样的随机种子，训 2 万步；分数是 WhatWhereBench 六个图库平均的 nDCG@10。两组的差在 0.006 以内时分不出高低。

### 从早期版本到现在的方法

我们最初的版本规则更多：框和描述写成一段 JSON 交给文本编码器；样本对分成四类，各自取平均再按 1 / 0.5 / 0.35 / 0.5 加权；标注判断不了的对不监督；还有一张手写的同义词大类表。下表从它出发，每一行在上一行的基础上只改一处。

| 改动 | nDCG@10 |
|---|---|
| 原版 SigLIP2（没训练，只读描述） | 0.299 |
| 早期版本 | 0.398 |
| 四类加权改成所有对一起取平均 | 0.499 |
| 和查询有共同概念词的其他图，从不监督改成负样本 | 0.514 |
| 删掉同义词大类表 | 0.516 |
| 描述里带方位词的元素也用来造查询 | 0.517 |
| 挑关键词时不再丢掉方位词 | 0.519 |
| 框和描述分开编码（正文的做法），文本位置仍扩到 128 | 0.529 |
| 文本位置不扩展，用 SigLIP2 原有的 64 个 | **0.534** |

提升来自三处：损失改成一个平均（+0.101），共享概念词的图也当负样本（+0.015），框和描述分开编码（+0.010）。中间删掉的三条规则对分数没有影响；去掉位置扩展也不掉分（+0.005）。

### 给挪开的窗口加权

在「所有对一起取平均」那一版上，给位置相关的负样本单独乘一个权重。位置相关的负样本指挪开的窗口，加上当时还在的另一类：别的图里有同一大类的东西、但全在窗口外（它依赖大类表，后来一起删了）。

| 权重 | 0.3 | 1 | 3 | 10 | 30 |
|---|---|---|---|---|---|
| nDCG@10 | 0.484 | 0.499 | 0.499 | 0.484 | 0.457 |

没有一个权重比 1 更好，所以正文的损失里没有系数。

### 查询编码 × 训练目标

| | 正文的损失 | 只做裁图蒸馏 |
|---|---|---|
| JSON 文本，文本位置扩到 128 | 0.519 | 0.419 |
| 分开编码，文本位置扩到 128 | 0.529 | 0.426 |
| 分开编码，原有的 64 个位置（正文的做法） | **0.534** | 0.428 |

- JSON 文本：框和描述写成一段 JSON，整个送进文本编码器。JSON 比只写描述多二十多个 token，所以按 Long-CLIP [^zhang_longclip] 的做法，把文本位置表从 64 线性插值扩到 128。
- 裁图蒸馏：冻结的原版 SigLIP2 当老师，按查询的窗口把图裁下来，给「描述，裁图」打分；学生用「描述加框，整图」去拟合这些分数。老师每步要看几千张裁图，训练时间约是正文损失的 8 倍。
- 两列里编码方式的排序一致。只做裁图蒸馏的三格都比正文的损失低约 0.10。
- 更早在 so400m、早期版本的规则上还试过成对蒸馏：在同一张图上，学生只拟合老师对「对的窗口」和「挪开的窗口」两个分数的比较。单独用它，找图的能力几乎全丢了（JSON 0.142，分开编码 0.051），所以没有再做。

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
