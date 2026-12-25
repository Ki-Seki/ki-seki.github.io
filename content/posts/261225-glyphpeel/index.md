---
date: '2026-12-25T16:09:24+08:00'
title: 'GlyphPeel: State of the Art in Pixel-Level Text Segmentation'
author:
  - Elliot Shichao Song
summary: 'GlyphPeel beats every open-source text segmentation model and Gemini Nano Banana 3, averaging 82.0 foreground IoU over 8 test sets.'
cover:
  image: "assets/glyphpeel-letterpress-cover.webp"
  relative: true
  alt: "The letters of GlyphPeel stand out in white against a tray of dark metal printing type."
  caption: "GlyphPeel in movable type. (generated with [ChatGPT Images](https://chatgpt.com/))"
tags:
  - text-segmentation
  - weak-supervision
  - pseudo-labeling
  - benchmark
  - distillation
math: true
---

{{< media
src="assets/seg-compare.html"
caption="Figure 1: Pixel-level text segmentation by each method. fgIoU is the intersection over union of the predicted and the ground-truth text foreground; Miss is the share of words the method leaves out."
height="724px"
>}}

## Introduction

像素级文字分割（Pixel-Level Text Segmentation）要逐像素分出图像中属于文字笔画的前景，同时排除字间距与笔画空隙里的背景。许多应用都以它为基础：做翻译、本地化和文字擦除时，逐像素的笔画掩码比词框更能在抹掉字迹的同时保住字缝里的底纹与材质 [^xu_textseg] [^yu_eaformer] [^zhang_context]；编辑设计图时，先要把文字干净地剥成独立图层，才能调色、换字体和重新排版 [^xie_was]；文生图模型把文字交给参数化渲染、让扩散模型专注非文字画面的做法 [^yang_glyphcontrol] [^chen_textdiffuser] [^qu_igd]，也需要大规模的像素级文字图层作监督。这些场景要求边缘逐像素贴合，召回也必须完整：哪怕漏掉一个小词，剥离后的底图里就会残留显眼的脏字。

然而，现有的三类方法都还做不到跨领域、多语言通用。专用的文字分割模型大多只在英文场景文字集上训练，换到其他语种、艺术字或平面设计图上，就容易成片漏字、边缘变差。开放词表的视觉分割模型和扩散图像抠图模型不了解文字的笔画，前者常把整个词糊成一团，后者认不出细碎的字符。前沿的生成式图像编辑模型能按提示画出掩码，但在密集小字上位置对不准，每张图还要几十秒、按次收费，并且会被内容审核拦截。要训练一个各领域、各语种都能用的专用模型，缺的是标注：逐像素描笔画的成本极高，公开训练集规模有限，并且高度偏向英文场景。

笔画标注很贵，文字框却很便宜。为了训练文字渲染和排版控制，如今的图像生成与视觉语言数据流程本来就会产出大量准确的文字框标注。更重要的是，一旦把字框住，框内就有两种便宜而互补的线索：按颜色聚类不挑语种、字体和画风，几乎不会整词漏字，只是会混进同色的底纹和装饰；预训练的分割模型懂字形、边缘干净，只是离开训练域就会漏字，在框外还常把色块和图标当成字。

基于这一观察，我们提出 **GlyphPeel**：用文字框、框内的颜色聚类和预训练分割模型自动生成带「忽略」类的三值伪标签，不需要新增人工笔画标注；再用这些伪标签在高分辨率分割骨干 BiRefNet-V2 [^zheng_birefnet_v2] 上做弱监督训练，得到一个跨领域通用的文字分割模型。本文的主要贡献如下：

- **无需转录的弱监督笔画伪标签流程，<https://github.com/Ki-Seki/glyphpeel>。** 仅需文字框，即可在框内合并颜色聚类与预训练分割模型的结果，并用「忽略」类隔离框外漏检与框内噪声，将任意领域与语种的普通图片批量转化为高召回、低噪声的像素级监督。
- **跨领域通用像素级文字分割模型，[GlyphPeel](https://huggingface.co/collections/Ki-Seki/glyphpeel)。** 只用 8 万张图片的弱监督信号训练，GlyphPeel 在 8 个全量测试集上的平均 fgIoU 为 82.0、漏词率为 5.0%，两项都超过全部开源模型、多模型教师流水线和通用闭源模型（其中较强的 Gemini Nano Banana 3 为 77.6 fgIoU，22.1 秒/张），每张图只需 0.15 秒；35M 参数的轻量版 GlyphPeel-Lite 也有 78.9。
- **开源多语言基准与统一评测套件，[Union-TS](https://huggingface.co/datasets/Ki-Seki/Union-TS)。** 我们统一了 8 个测试集与对应验证集（共 7,421 张图）的数据格式与计分协议，构建了覆盖中、日、韩、阿拉伯、天城五种文字体系的多语言设计图精标基准 MLD-TS 与逐像素对齐补标的 Crello [^yamaguchi_canvasvae] 模板集，并开源统一评测代码及可公开分发的数据与标注。

## Method

给定一张分辨率为 $H \times W$ 的输入图像 $I \in \mathbb{R}^{H \times W \times 3}$，像素级文字分割旨在学习一个逐像素映射：$f_\theta : I \longrightarrow \hat{M} \in \{0, 1\}^{H \times W}$，其中 $\hat{M}(u) = 1$ 表示像素 $u$ 属于文字笔画，$\hat{M}(u) = 0$ 表示背景、字间距或笔画空隙。

直接回答「哪些像素是字」很难，但它可以拆成两个容易得多的问题：字在哪里；框住以后，框里哪些像素是字。如图 2 所示，GlyphPeel 的训练按这个思路分为四个阶段：阶段一用定位模型找出图中所有的文字框 $B$；阶段二在每个框内提取笔画，得到教师掩码 $M_T$；阶段三把 $M_T$ 整理成带「忽略」类的三值伪标签 $Y$；阶段四在 $Y$ 上做弱监督学习，训练出学生模型 $f_\theta$，也就是 GlyphPeel。前两个阶段共同构成独立可用的教师流水线，后两个阶段把它蒸馏成学生模型。

{{< media
src="assets/method-overview.svg"
caption="Figure 2: Overview of GlyphPeel. The two rule-based modules in the lower half are detailed in Figures 4 and 5, and the Stage 3 rule in Figure 6."
>}}

### Stage 1: Text Box Localization

先把字框出来有两个直接好处：框内通常只剩字和它的底色，分割退化成一个局部的前背景分离问题；框外最容易引起误报的色块、箭头和装饰图标，一开始就被挡在了外面。

相比逐像素描笔画，获取文字框要廉价得多。现成的 OCR 模型与视觉语言模型（VLM）配合，已经能在多语言、复杂排版的图片上稳定且准确地框出所有文字区域，如图 2 阶段一的文字框所示。我们使用 HunyuanOCR-1.5 [^li_hunyuanocr] 与 Gemini 联合自动标注了约 20 万张文字框数据，并微调了 Qwen3.5-2B [^qwen_3_5]，得到一个专职定位的轻量模型 Qwen3.5-2B-Box：输入整张图，输出所有文字区域的坐标。它超过许多参数量更大的 VLM，并且延迟极低，如图 3 所示。

{{< media
src="assets/box-locator-scatter.svg"
caption="Figure 3: Box-region mIoU and median latency per image of 13 text locators."
>}}

### Stage 2: In-Box Stroke Extraction

有了文字框，剩下的问题是框里哪些像素属于字。如我们前文所述，这里有两种现成且互补的线索：

- **颜色线索：** 字要让人看得见，就必须与底色区分开，这一点不分语种、字体和画风；并且文字框边缘的留白（padding）里出现文字的概率，远小于框内中央区域。在框内按颜色聚类几乎不会整词漏掉，但它不认识字，框内的下划线、小图标和同色花纹容易被一并划进来。
- **预训练分割模型：** 懂得字形结构，切出的边缘干净，但离开训练域就会成片漏字。我们用两个在训练域与推理尺度上互补的 Hi-SAM [^ye_hisam]：在 HierText [^long_hiertext] 上训练的滑窗版 Hi-SAM-L 擅长密集小字，在 TextSeg 上训练的整图版 Hi-SAM-H 擅长大号艺术字。

因此我们在每个框内让两者分工，分两步做：先做框内颜色聚类，把字找全，得到颜色掩码 $M_c$；再做参考图引导合并，预训练模型认得的字边缘以它为准，认不得的字靠颜色留下，得到该框的教师掩码 $M_T$。图 2 下半部分是两个例子：框 A 的「茶」字两版 Hi-SAM 都没有响应，靠颜色聚类补回；框 B 的标题带投影，颜色聚类把投影也圈了进来，由参考图修掉。

#### In-Box Color Clustering

设单个文字框对应的像素集合为 $B$，其最外圈宽为 $b$ 像素的内边缘环为 $R \subset B$。将框内裁剪图转到感知均匀的 CIELAB 色彩空间，做 $K$-means 聚类，把 $B$ 划分为互不相交的颜色集合 $\{\Omega_1, \dots, \Omega_K\}$。哪几类是字，就靠上面说的位置规律来判断。对每一类 $c \in \{1, \dots, K\}$，分别计算它在整框内的面积占比 $a_c$、在边缘环上的像素占比 $r_c$，以及二者的比值——边缘富集比 $e_c$：

$$
a_c = \frac{|\Omega_c|}{|B|}, \qquad
r_c = \frac{|\Omega_c \cap R|}{|R|}, \qquad
e_c = \frac{r_c}{a_c}
$$

若某类颜色在框内均匀分布，则 $e_c \approx 1$；底色贴着框边，在环上高度富集（$e_c > 1$）；而文字笔画居于框内中央，在环上显著稀疏（$e_c \ll 1$）。据此筛选文字候选类别集合 $\mathcal{C}_{\text{text}}$，再取并集并滤除极小的孤立噪点，即得颜色掩码 $M_c$（如图 4 所示）：

$$
\mathcal{C}_{\text{text}} =
\begin{cases}
\{\, c \mid e_c < \rho \,\}, & \text{if } \exists\, c,\; e_c < \rho, \\[4pt]
\{\, \arg\min_{c}\, e_c \,\}, & \text{otherwise},
\end{cases}
\qquad
M_c = \operatorname{Denoise}\!\left(\bigcup_{c \in \mathcal{C}_{\text{text}}} \Omega_c\right)
$$

这条规则只依赖空间位置而不预设字底明暗，因此深色字、反白字与彩色艺术字都适用。

{{< media
src="assets/stage2-clustering.svg"
caption="Figure 4: The border-ring rule of in-box color clustering on box A, the In-box color clustering module in the lower half of Figure 2."
width="504px"
>}}

#### Reference-Guided Merging

两版 Hi-SAM 各给整张图出一张文字概率图 $P_1, P_2 \in [0, 1]^{H \times W}$，二值化后在框 $B$ 内的前景记为 $Q_1, Q_2 \subseteq B$。它们各有擅长的字，所以每个框只取一版作参考，由不带语种偏见的 $M_c$ 当裁判，挑选与它交并比更高的一版：

$$
Q^* = \arg\max_{Q \in \{Q_1,\, Q_2\}} \operatorname{IoU}(Q, M_c)
$$

若两版在框内均未检出文字，则不做修正，直接采用 $M_T = M_c$——Hi-SAM 漏掉的非拉丁文字和特殊字体，正是在这里靠颜色补回来的。

当参考图在框内检出了文字，$M_c$ 与参考前景 $Q^*$ 各有对错：$M_c$ 找得全，但带着毛边、粘连的底色和框内的装饰；$Q^*$ 边缘干净，但可能漏字。合并以字符为单位，参考图认出的部分以它为准，它漏掉的字符由颜色补上：

$$
M_T = Q^* \,\cup\, \operatorname{Keep}(M_c;\, Q^*)
$$

其中 $\operatorname{Keep}(M_c; Q^*)$ 是 $M_c$ 的 8-连通块（大致对应单个字符或独立的色斑）里，参考图没有认出、却确实像字符的那些：颜色与参考图认出的字一致，不贴框边，大小与已认出的字符相当。图 5 以框 C 为例展示了这一过程。各框的 $M_T$ 拼回整图，就是教师流水线的输出。边缘的处理、各项判据的精确定义与伪代码见[附录 A](#a-stroke-extraction-details) 算法 1。

{{< media
src="assets/stage2-merging.svg"
caption="Figure 5: Reference-guided merging on box C, the Reference-guided merging module in the lower half of Figure 2. Red marks the separator dot removed by the color filter; orange circles mark the dots the reference missed, kept as they are."
width="504px"
>}}

### Stage 3: Tri-State Pseudo-Labeling

前两阶段拼起来是一条高精度的文字笔画分割流水线。为了大幅降低在线推理延迟，我们用这条流水线给 8 万张图片造伪标签，再用这批伪标签训练了我们的 GlyphPeel 学生模型；学生不只更快，分割也比教师流水线更准、漏掉的词更少（见 [Ablation Study](#ablation-study)）。

但流水线的输出不能原样当成二值标签去训，因为它会出两种错：定位漏框时，框外的真字会被误当成背景惩罚；个别框内底纹太复杂时，提取结果可能全空、涂满整框，或在复杂底纹上画出大片误报。直接把这些错标签喂给学生，学生会学着把真字当成背景。好在这两类错大多可以事先识别：识别出来的区域不给标签，而是标为第三类「忽略」（$255$），训练时不计入损失。令 $P_{\max} = \max(P_1, P_2)$，训练标签 $Y \in \{0, 1, 255\}^{H \times W}$ 按像素所在的区域构造（如图 6 所示）：

$$
Y(u) =
\begin{cases}
\mathbb{1}[u \in M_T], & u \text{ 位于可信的框内}, \\[3pt]
255, & u \text{ 位于不可信的框内}, \\[3pt]
0, & u \text{ 位于所有框外，且 } P_{\max}(u) < \tau_{\text{bg}}, \\[3pt]
255, & u \text{ 位于所有框外，且 } P_{\max}(u) \ge \tau_{\text{bg}}.
\end{cases}
$$

- **框外区域：** 只有两版 Hi-SAM 都没有响应的像素才标为可靠背景。框外被 Hi-SAM 响应的区域，既可能是漏框的真字，也可能是它认错的平面图形，两种情况我们都不武断下结论。
- **框内区域：** 逐框检验教师掩码 $M_T$ 的可信度。有两种框不可信，整框标为忽略：一是提取结果几乎为空或几乎涂满整框；二是至少一版 Hi-SAM 在框内检出了字，而 $M_T$ 与 $Q_1$、$Q_2$ 的交并比都很低，说明颜色聚类在复杂底纹上大面积误涂、与参考图严重冲突。其余的框可信，框内像素按 $M_T$ 标为文字或背景。

需要强调的是，两版 Hi-SAM 在框内均一片空白时不算冲突。此时的 $M_T$ 完全由颜色聚类补回，对应的正是 Hi-SAM 认不出的非拉丁文字和特殊字体，需要保留下来教给学生，否则学生也会跟着漏掉这些字。

{{< media
src="assets/tristate-label-rule.svg"
caption="Figure 6: The per-pixel rule that builds the tri-state pseudo-labels in Stage 3, the Tri-state labeling module of Figure 2."
>}}

流水线和「忽略」类各有分工：跳过整条流水线、直接拿两张 Hi-SAM 概率图取较大值当标签，学生的分割精度明显下降；保留流水线、只去掉「忽略」类，学生漏掉的词会变多（见 [Ablation Study](#ablation-study)）。

### Stage 4: Weakly Supervised Learning

训练数据就是上面这 8 万张带三值伪标签的图，它们是私有的通用领域图像。这批图在使用前与全部 8 个测试集做过近重复排查，没有发现重复图片（见[附录 B](#b-training-details)）。

学生模型采用面向高分辨率精细分割的 BiRefNet-V2 [^zheng_birefnet_v2]：主版本 **GlyphPeel** 以 DINOv3-L 为骨干（总参数 0.3B），轻量版本 **GlyphPeel-Lite** 以 DINOv3-S+ 为骨干（总参数 35.4M）。两者均从作者公开的预训练权重初始化，只微调骨干的最后几层与全部解码器。训练时在原分辨率附近随机缩放并随机裁块（不足补零处同样标为忽略），配合温和的色彩抖动。在每个解码尺度 $l$ 上，仅对非忽略像素集合 $\mathcal{S} = \{u \mid Y(u) \neq 255\}$ 联合优化二元交叉熵（BCE）与软交并比（Soft IoU）：

$$
\mathcal{L} = \sum_{l} w_l \Big( \mathcal{L}_{\text{BCE}}^{\mathcal{S}}(z^{(l)}, Y) + \mathcal{L}_{\text{SoftIoU}}^{\mathcal{S}}(\sigma(z^{(l)}), Y) \Big)
$$

其中 $z^{(l)}$ 是第 $l$ 个尺度输出的 logits，$\sigma$ 是 sigmoid 函数；权重 $w_l$ 在最终的全分辨率输出上最高，其余中间尺度按统一系数衰减。

推理时把图像按原分辨率切成有重叠的 1024×1024 大小窗口逐个预测，重叠处取平均。更多训练配置与推理设置见[附录 B](#b-training-details)。

## Evaluation

### Datasets

我们选择了六个公开测试集，加上我们自己标注的 Crello 和自建的 MLD-TS（共 5,897 张测试图），并为每个测试集配了互不重叠的验证集（共 1,524 张）：

| 数据集 | 测试/验证 | 图片 | 文字 | 标注 |
|---|---:|---|---|---|
| HierText [^long_hiertext] | 1,634/150 | 自然场景和文档照片，字小而密 | 以英文为主 | 笔画级，由 Hi-SAM 作者补标 [^ye_hisam] |
| WAS-R [^xie_was] | 3,000/300 | 海报、卡片、封面、logo、商品、招牌上的艺术字 | 以英文为主 | 笔画级 |
| TextLogo3K [^wang_textlogo3k] | 300/300 | 中文电影海报 | 中文 | 只标了中文标题 |
| ICDAR 2013 FST [^karatzas_icdar13] | 233/229 | 对焦拍摄的场景文字 | 以英文为主，少量德文 | 笔画级 |
| COCO-TS [^bonechi_cocots] | 100/100 | COCO 日常照片里的文字 | 以英文为主 | 笔画级，EAFormer 作者重标 [^yu_eaformer] |
| MLT-S [^bonechi_mlts] | 100/95 | ICDAR 2017 MLT [^nayef_mlt17] 场景照片 | 拉丁字母为主，另有少量韩文、阿拉伯文、日文、中文、孟加拉文 | 笔画级，EAFormer 作者重标 |
| Crello [^yamaguchi_canvasvae] | 300/300 | 模板设计图 | 几乎全是英文 | 由设计图层渲染，再经 AI 标两轮、人工标一轮校正和补标 |
| MLD-TS | 230/50 | 海报为主，另有广告、封面、传单等设计图 | 中文 110 张，日文、韩文、阿拉伯文、天城文各 30 张 | 笔画级，标全部文字；模型预标后，AI 标两轮，人工标三轮 |

我们将全部 16 个划分（7,421 张图）整理为同一套数据格式；所有超参数、提示词、阈值与检查点均严格在这 8 个完整验证集上确定，测试集仅用于最终报告。有两个测试集的分数要结合标注方式来读。TextLogo3K 每张海报只标了中文标题，所以只在标题框各边外扩 10% 的范围内计分。ICDAR 2013 FST 有两处标注习惯和别的测试集不同：个别图里整块 logo 被标成了字，空心涂鸦字的内部也被填满；这几张图像素恰好很多，对 fgIoU 的影响很大，所以 FST 上要结合每张图权重相同的 F-score 一起看。各数据集的处理细节、验证集的来源和测试集的标注审计见[附录 C](#c-evaluation-details) 和[附录 D](#d-annotation-audit)。

### Metrics

主指标是 fgIoU，即文字像素的交并比：每个测试集把所有图片的交集像素和并集像素分别加总再相除，和领域里通行的算法一致；这种算法下大图的权重大。第二个指标是领域里同样通行的 F-score，即文字像素的精确率（precision）和召回率（recall）的调和平均。我们按 TexRNet [^xu_textseg] 官方代码的算法：每张图各算精确率和召回率，对所有图取平均，再合成 F-score；每张图的权重相同，和 fgIoU 互补。精确率低，说明把背景和装饰抠了进来；召回率低，说明有字没抠出来。

这几个像素指标对整个词漏掉都不敏感：一张图里漏掉一个小词，丢的像素很少，几乎不扣分，但对用户来说就是一个词没抠出来。所以我们另外按词框统计漏词率：框内真值文字像素不少于 20 个的词才计入，模型分出的文字像素不到真值的 20%，就算漏掉。各项指标都报 95% 置信区间，按图片做配对自助抽样（paired bootstrap）得到。不计分的区域和其余计算细节见[附录 C](#c-evaluation-details)。

### Baselines

主对比包含 9 个公开发布权重的端到端模型与两个闭源生成式旗舰，在同样的测试集和规则下由我们统一重跑。公开权重的模型里，Hi-SAM [^ye_hisam]（按训练集和推理方式共四个版本）、ST-SAM [^wei_stsam]、ConTextV [^zhang_context] 和 UPOCR [^peng_upocr] 是文字专用模型，SAM 3 [^carion_sam3] 和 WeVisOne-VL [^liang_wevisone] 是按文字提示分割的通才模型。闭源模型方面，我们先在 200 张固定子集上测试了几款前沿的生成式图像编辑模型（结果见[附录 E](#e-closed-source-model-screening)），再让其中最强的两个，Gemini Nano Banana 3 [^google_nb3] 和 GPT-Image 2.6 Sunburst [^openai_gpt_image]，参加全量测试。此外还有两个多模型系统作为参照：将两个 Hi-SAM 版本的概率图逐像素取最大的组合，以及我们的教师流水线。需要选的提示词和阈值都在验证集上选，各模型用的权重和推理设置见[附录 C](#c-evaluation-details)。

没有放出权重的方法，比如 WASNet [^xie_was]、EAFormer [^yu_eaformer] 和 TexRNet [^xu_textseg]（权重链接已失效），只引用它们论文里的数字，取用的规则和数值见 [Reported Results](#reported-results)。

## Results

### Main Results

{{< media
src="assets/pareto-frontier.html"
caption="Figure 7: Results of 13 end-to-end models, the teacher pipeline and the Hi-SAM ensemble. The best is in a solid box and the second best is in a dashed box."
height="700px"
>}}

GlyphPeel 在 8 个测试集上的平均 fgIoU 为 82.0，平均漏词率为 5.0%，两项都是全部端到端模型里最好的（图 7）。它在 5 个测试集上排第一；其余 3 个测试集的第一名各不相同，GlyphPeel 与它们相差 1.9 到 3.3 分。与最强的开源模型 Hi-SAM-H（HierText）相比，GlyphPeel 的平均 fgIoU 高 9.1 分（95% 置信区间 7.7–10.4），漏词率从 10.4% 降到 5.0%。与闭源最强的 Gemini Nano Banana 3 相比高 4.4 分（3.0–5.9）；后者每张图要 22 秒、约 0.066 美元，并且有 2.9% 的图因内容审核没有返回结果，即使只在正常返回的 5,724 张图上计分，它的平均 fgIoU 也只有 78.8。轻量版 GlyphPeel-Lite 只有 35M 参数，平均 fgIoU 为 78.9，同样高于全部端到端的对比模型。

对比模型的表现很依赖各自的训练域，每一个都至少在一个测试集上明显失手：Hi-SAM-H（HierText）在中文海报 TextLogo3K 上只有 49.5，Hi-SAM-H（TextSeg）在小字密集的 HierText 上只有 52.1，滑窗推理的 Hi-SAM-L 在 HierText 上最高（89.0），在 MLT-S 上却只有 44.5。Nano Banana 3 在艺术字和设计图上接近 GlyphPeel，但在 HierText 的小字上落后 18.5 分。GlyphPeel 最低的一项是 COCO-TS 上的 61.1，而这个测试集上没有模型超过 63.0；领先最多的是多语言设计图 MLD-TS（88.5，开源模型里最高的 UPOCR 为 73.0）。在 FST 上，没有用过 FST 训练集的 GlyphPeel（74.7）也高于 ST-SAM 作者用 FST 训练集训练的版本（72.6）。

两个通才模型 SAM 3 和 WeVisOne-VL-4B 的平均 fgIoU 只有 44.4 和 42.6，按概念提示或一句话描述来分割，目前还替代不了专门的笔画分割模型。速度方面（图 7 的时间视图），GlyphPeel 每张图 0.15 秒，GlyphPeel-Lite 0.10 秒；对比模型里只有 ST-SAM-B 更快（0.09 秒，平均 fgIoU 65.8），其余端到端模型在精度、漏词率和耗时三项上都不如 GlyphPeel。

### Reported Results

下表列出没有放出可用权重、因而无法由我们重跑的方法。数字直接取自原论文，并且只取测试集划分与本文一致的三个集（HierText、WAS-R 与 ICDAR 2013 FST 的官方测试集）。这些方法都在对应数据集自己的训练集上做全监督训练，而 GlyphPeel 的训练没有直接用到任何基准的训练集。

如表所示，GlyphPeel 在三个测试集上都高于表中已报告的最好成绩。

| 方法 | 监督方式 | HierText | WAS-R | FST |
|---|---|---:|---:|---:|
| TexRNet [^xu_textseg] | 域内全监督 | 70.8† | 77.2‡ | 73.4 |
| TextFormer [^wang_textformer] | 域内全监督 | – | – | 72.3 |
| TFT [^yu_tft] | 域内全监督 | – | 80.1‡ | 72.7 |
| DDP [^ji_ddp] | 域内全监督 | – | 81.1‡ | – |
| EAFormer [^yu_eaformer] | 域内全监督 | – | – | 72.6 |
| WASNet [^xie_was] | 域内全监督 | – | 82.1 | – |
| WASNet（WAS-S 预训练）[^xie_was] | 域内全监督，另加合成数据预训练 | – | 84.2 | – |
| *GlyphPeel-Lite（本文）* | 未直接使用任何基准的训练集 | 82.6 | 80.4 | 71.5 |
| *GlyphPeel（本文）* | 未直接使用任何基准的训练集 | 85.8 | 85.5 | 74.7 |

† 由 Hi-SAM 作者复现，输入短边 2048（短边 1024 时为 55.5）；‡ 由 WAS 作者用官方代码在 WAS-R 上重训。

### Ablation Study

图 7 的 Ensemble & pipeline 组给出了最粗的一层消融：去掉蒸馏，剩下教师流水线；连流水线也去掉，剩下两版 Hi-SAM 的概率图逐像素取最大的集成。这个集成的漏词率是 4.8%，与 GlyphPeel 的 5.0% 没有显著差别，因为两个模型只要有一个认出来就算数；代价是多出不少不属于文字的像素，平均 fgIoU 只有 77.3，与 Nano Banana 3（77.6）相当。教师流水线的像素更准，平均 fgIoU 为 79.3，漏词率却有 9.1%。两者的 fgIoU 都低于 GlyphPeel，每张图还分别要 1.29 秒和 1.85 秒，而 GlyphPeel 只要 0.15 秒。

跳过整条流水线、直接拿集成的输出当伪标签，训出的学生平均 fgIoU 比 GlyphPeel 低 2.2 分（95% 置信区间 1.84–2.50），差距全部来自像素精确率。图 8 把这段差距按方法的顺序拆开：每行在上一行的基础上加入一个部件，空心点是伪标签自身在测试集上的分数，实心点是用它训练出的学生的分数。

{{< media
src="assets/ablation-steps.html"
caption="Figure 8: Ablation of the pseudo-label pipeline, averaged over the eight test sets. Each row adds one step."
height="262px"
>}}

**文字框（阶段一）。** 在集成的输出上只保留文字框以内的部分，并不能单独带来提升：定位模型没有框到的字从标签里消失，学生的漏词率随之从 6.0% 升到 7.7%，fgIoU 也没有提高。文字框的作用体现在阶段二：有了框，才能逐框决定取哪一版、补哪些字。

**框内笔画提取（阶段二）。** 每个框只取一版 Hi-SAM，学生的 fgIoU 提高 1.8 分，全部来自像素精确率；代价是选中的那一版认不出的字被丢掉，漏词率升到 8.4%。颜色掩码把这些字补回来：两版都认不出字的框改用颜色掩码，其余的框里补上选中那一版漏掉的字，学生的漏词率先后降到 6.7% 和 6.4%，fgIoU 也略有提高。补回的字集中在 MLD-TS，学生在这个集上的漏词率从 15.1% 降到 6.9%。

**三值伪标签（阶段三）。** 在教师掩码上加入忽略类，学生的 fgIoU 没有显著变化，漏词率从 6.4% 降到 5.0%。

**学生与教师。** 图 8 的每一行里，学生的 fgIoU 都比它的伪标签高 1.3–2.8 分。GlyphPeel 在全部 8 个测试集上都高于教师流水线，平均高 2.7 分（95% 置信区间 1.9–3.5）。教师把框外的像素一律当作背景；学生在整张图上学习，三值标签又把教师拿不准的区域排除在监督之外，所以它能找回一部分教师漏掉的字。示例海报上的印章就是这样：教师没能从框里提取出字，这个框在标签里被标为忽略，学生最终把它分了出来。

### Single-Domain Training

为了排除骨干架构的影响，我们在同一个 BiRefNet-V2（DINOv3-L）上，分别用 HierText 和 WAS-R 的训练集做两种训练：从头训练（初始权重与 GlyphPeel 相同），以及从 GlyphPeel 出发继续微调。四种设置都训 4,000 步，batch size 为 8，按各自的验证集选检查点。

只在单域上从头训练，不如用伪标签训练的 GlyphPeel：只用 HierText，8 个测试集的平均 fgIoU 低 2.50 分（95% 置信区间 1.75–3.40），连 HierText 自己的测试集也低 0.8 分；只用 WAS-R，平均低 9.16 分（8.00–10.38），MLD-TS 上的漏词率达到 48.4%（GlyphPeel 为 5.8%）。

从 GlyphPeel 出发微调，结果因训练集而异。在 WAS-R 上微调，WAS-R 的分数升到 87.6，其他领域却明显变差：平均 fgIoU 低 1.19 分（0.79–1.57），平均漏词率升高 5.93 个百分点，MLD-TS 上升到 18.6%。在 HierText 上轻度微调（取第 1,000 步）则没有这种遗忘：平均 fgIoU 持平（+0.07，区间 −0.06 到 +0.20），平均漏词率再降 0.92 个百分点（0.66–1.20），HierText 上从 5.7% 降到 3.1%。可见 GlyphPeel 可以作为通用的预训练起点，再吸收域内的精细标注。

| 方案（统一 BiRefNet-V2） | 平均 fgIoU | 平均 F | 漏词率 | HierText | WAS-R | TextLogo3K | FST | COCO-TS | MLT-S | Crello | MLD-TS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GlyphPeel**（8 万伪标签） | 82.0 | 88.4 | 5.0% | 85.8 | 85.5 | 83.0 | 74.7 | 61.1 | **83.4** | 93.9 | 88.5 |
| 仅 HierText 从头训 | 79.5 | 87.1 | 5.6% | 84.9 | 83.1 | 77.2 | 72.9 | 59.2 | 81.7 | **94.0** | 82.7 |
| GlyphPeel + HierText 微调 | **82.1** | **88.5** | **4.1%** | **86.0** | 85.8 | 82.9 | 74.7 | **61.2** | 83.0 | **94.0** | **88.8** |
| 仅 WAS-R 从头训 | 72.8 | 78.3 | 23.3% | 77.6 | 87.3 | 65.4 | 72.9 | 43.9 | 75.1 | 92.9 | 67.4 |
| GlyphPeel + WAS-R 微调 | 80.8 | 86.8 | 10.9% | 82.8 | **87.6** | **83.6** | **74.8** | 57.6 | 81.6 | 93.9 | 84.5 |

## Related Work

**专用文字分割模型与数据集。** 早期文字分割研究主要围绕英文场景文字基准展开，如 ICDAR 2013 FST [^karatzas_icdar13]、Total-Text [^chng_totaltext]、TextSeg [^xu_textseg] 与 HierText [^long_hiertext]；后续工作逐步向中文艺术标题（TextLogo3K [^wang_textlogo3k]）、艺术特效字（WAS-R [^xie_was]）以及双语、重叠文字与视频场景 [^xu_bts] [^liu_mots] [^zhang_sam2text] 拓展。在模型设计上，TexRNet [^xu_textseg]、PGTSNet [^xu_bts]、TextFormer [^wang_textformer]、TFT [^yu_tft]、EAFormer [^yu_eaformer] 与 WASNet [^xie_was] 通过字符分类器、检测引导、识别监督、边缘感知或骨架监督提升笔画边缘质量；Hi-SAM [^ye_hisam] 与 ST-SAM [^wei_stsam] 将基础分割模型 SAM 适配到层次化或场景文字分割；UPOCR [^peng_upocr] 与 ConText / ConTextV [^zhang_context] 则在统一像素级 OCR 接口或视觉上下文学习框架下联合处理文字擦除与分割。这些方法通常在某个基准自己的训练集上训练、在同一基准上测试；受像素级标注成本所限，开源权重主要集中在英文场景文字域，离开训练域后在多语言设计图、密集小字或艺术字上普遍大幅退化。

**弱监督与自动伪标签。** 逐像素标注昂贵，少用甚至不用人工笔画标注，是这条线上反复出现的问题。通用分割很早就在用框做弱监督 [^dai_boxsup] [^tian_boxinst]：GrabCut [^rother_grabcut] 表明一个框加上框内的颜色统计就能切出前景，Simple Does It [^khoreva_simple] 还把拿不准的像素标为忽略、不计损失。文字领域里，COCO-TS [^bonechi_cocots] 与 MLT-S [^bonechi_mlts] 最早利用检测框自动生成掩码，但掩码普遍粗糙断裂，后续仍需人工重标修正 [^yu_eaformer]。此后的工作或用多边形级标注补充乃至替代像素标注 [^wang_mgnet] [^wang_selfsup]，或以检测框为提示让 SAM 批量造掩码，有的再加人工校正 [^he_samtext] [^ye_hisam]，或把文字擦除与弱监督结合起来 [^zhang_context] [^wang_tmim]。与我们思路最为接近的是 Char-SAM [^xie_charsam]：它从词框出发，结合文字转录、字符切分与字形模板生成点/框提示，因而强依赖可读转录与单字切分，在多语言连写、中文书法或复杂艺术字上难以稳定工作。相比之下，我们的造标签流程**无需文字转录、字符切分或字体模板**，仅凭廉价文字框结合语种无关的 CIELAB 局部颜色聚类、双参考图择优与三值「忽略」类即可规模化产出跨语种伪标签。用带噪的自动标签训练学生、并让学生反超教师，则延续了 Noisy Student [^xie_noisystudent] 的自训练思路，以及 SAM [^kirillov_sam] 与 Depth Anything [^yang_depthanything] 用模型自动标注来扩充数据的做法。

**通用视觉分割、图像抠图与生成式图像编辑。** 开放词表概念分割模型（如 SAM 3 [^carion_sam3]）支持以文字概念提示直接定位文本，但缺乏字形级笔画先验，常将密集文字粘连成块。把物体级与像素级感知统一进视觉语言模型的通才模型（如 WeVisOne-VL [^liang_wevisone]）同样可以按一句文字描述输出掩码，但一次只列出少量实例，小字和密集文字大面积漏掉。面向精细边缘的扩散抠图模型 [^hu_diffmatte] [^huang_sdmatte] [^ren_rendermatte] 虽擅长发丝与半透明边缘，却缺少文字语义先验，对小字与细笔画漏检严重。相比之下，高分辨率二值分割架构 BiRefNet-V2 [^zheng_birefnet_v2] 通过冻结强视觉骨干（DINOv3）配合全分辨率细节注入，在细结构保真与训练效率上非常契合笔画分割任务。另一方面，前沿闭源图像编辑模型（GPT-Image 2.6 [^openai_gpt_image] 与 Gemini Nano Banana 系列）也开始支持按提示输出二值掩码甚至原生透明抠图。正如前文评测所示，即便是较前代大幅跃升的 Gemini Nano Banana 3 [^google_nb3]，其在密集小字上的像素漂移、数十秒级延迟与偶发内容拦截，仍使轻量、确定性、可本地部署的专用分割模型不可替代。

**像素级文字掩码的下游需求。** 像素级文字掩码正在成为视觉文字生成与编辑的常用监督信号，而相关工作几乎都得自己先解决造掩码的问题：或训练、微调一个分割器，再给大批训练图标注掩码 [^chen_textdiffuser] [^wang_uniglyph] [^guan_tokenfd] [^hu_tadisr]，或直接以文字掩码、RGBA 文字前景为数据 [^jiang_controltext] [^zhao_utdesign]。把栅格设计图还原成可编辑图层的工作同样绕不开文字层 [^suzuki_layerd] [^yin_qwenlayered] [^chen_creatiparser] [^yun_redesign]，文字擦除的评测也开始借助笔画掩码 [^zdenek_otr]。这些工作里的分割器大多是在英文或中英数据上临时微调出来的，多数没有公开，也没有在多语言与设计图上系统评测过；GlyphPeel 想补上的正是这样一个开箱即用的通用部件。

## Conclusion

本文提出 GlyphPeel，一个不需要新增人工笔画标注的像素级文字分割模型。它用文字框定位、框内颜色聚类和参考引导的合并组成教师流水线，为 8 万张图生成带忽略类的三值伪标签，再用这些标签训练一个单次前向的学生模型。在 8 个完整测试集共 5,897 张图上，GlyphPeel 的平均 fgIoU 为 82.0，平均漏词率为 5.0%，都优于全部公开权重的端到端模型和闭源的 Gemini Nano Banana 3，也优于教它的教师流水线，每张图只需 0.15 秒；35M 参数的 GlyphPeel-Lite 平均 fgIoU 为 78.9。我们还整理了 8 个测试集和各自的验证集，其中包括自建的多语言设计图测试集 MLD-TS。

## Appendix

### A. Stroke Extraction Details

所有阶段二与阶段三的阈值均在验证集上一次选定，生成 8 万张训练伪标签与全部 8 个测试集上的教师流水线评测全程冻结不变；最终交付的学生模型 GlyphPeel 推理时不依赖以下任何规则或阈值。

单个文字框的教师掩码由算法 1 得到：先做框内颜色聚类（算法 2），再在两版 Hi-SAM 里选参考图；两版在框内都没有检出文字时直接返回颜色掩码，否则依次做字色筛选（算法 3）和逐块合并（算法 4）。

{{< media
src="assets/algorithm-1.html"
height="414px"
>}}

框内颜色聚类的每一步都已在正文给出，算法 2 只补充两处取值：边缘环宽 $b$ 取 2 像素，框很小时相应减小；去噪去掉的是面积不到框短边平方千分之一的 8-连通块。

{{< media
src="assets/algorithm-2.html"
height="383px"
>}}

参考图引导合并在一个框内的全过程如图 9 所示，例子仍是框 C。选参考图时，概率图在框内以 0.5 为阈值二值化，前景不足框面积 $\tau_d$ 的视为没有检出文字，不参加比较；框 C 里 Hi-SAM-H 的前景为空，参考图只能是 Hi-SAM-L。选出的参考图随后以概率图 $P^*$ 的形式参与合并，三处用到的置信水平各不相同（图 9 左下的标尺）：估计字色只用 $P^*$ 高于 $\tau_s$ 的像素，估计底色只用 $P^*$ 低于 0.05 且远离 $Q^*$ 的像素，修边时保留 $P^*$ 高于 $\tau_e$ 的像素，比二值化的 0.5 更宽松。

{{< media
src="assets/stage2-merging-detail.svg"
caption="Figure 9: Reference-guided merging on box C in full, an expanded version of Figure 5. Each column gives the rule of a step at the top and its actual values on box C below."
>}}

合并的第一步是清理 $M_c$ 里颜色不对的部分（算法 3）。颜色聚类只按位置挑类别，并不知道哪种颜色才是字，框内不贴边的异色图标也会留在 $M_c$ 里，比如框 C 中的橙色分隔点。参考图已经认出了框里的一部分字，正好用来确定字的颜色：对高置信笔画的颜色聚类，得到一组字色中心；对可靠背景连同框外一圈像素的颜色聚类，得到一组底色中心。记像素 $u$ 的颜色到最近的字色中心、最近的底色中心的 CIELAB 距离分别为 $d_t(u)$ 和 $d_b(u)$，$M_c$ 中只保留明显更接近字色的像素，得到同色掩码 $V$：

$$
V = \operatorname{Denoise}\big(\{\, u \in M_c \mid d_t(u) < \gamma\, d_b(u) \,\}\big), \qquad \gamma < 1
$$

{{< media
src="assets/algorithm-3.html"
height="385px"
>}}

清理之后的 $V$ 再逐块与参考前景对照（算法 4）。把 $V$ 拆成 8-连通块 $\{C_j\}$，按各块与参考前景的重叠比例 $o_j = |C_j \cap Q^*| / |C_j|$ 决定去留，其中 $m$ 是已被参考图认出的块（$o_j \ge \tau_o$）面积的中位数：

$$
\begin{gathered}
\tilde{C}_j =
\begin{cases}
C_j \cap \{\, u \mid P^*(u) > \tau_e \,\}, & o_j \ge \tau_o, \\[3pt]
C_j, & o_j < \tau_o,\ \text{不贴框边},\ |C_j| \le \kappa\, m, \\[3pt]
\varnothing, & \text{其余情况},
\end{cases} \\[8pt]
M_T = \bigcup_j \tilde{C}_j \,\cup\, Q^*
\end{gathered}
$$

三种情况依次是：参考图认得的字符，用 $P^*$ 的软边缘修边；参考图漏掉的字符，原样保留；贴着框边的伪影和明显过大的色斑，剔除。最后并回 $Q^*$，补回个别因反光或渐变被颜色筛掉的细笔画。第二种情况留下的块就是正文里的 $\operatorname{Keep}(M_c; Q^*)$；正文的式子略去了第一种情况对边缘的修正，即被认出的块里 $P^*$ 高于 $\tau_e$ 但不到 0.5 的像素也会留下。

{{< media
src="assets/algorithm-4.html"
height="380px"
>}}

### B. Training Details

下表列出阶段三的三值伪标签规则，以及学生模型的训练与推理配置。

| 模块 | 参数 / 规则 | 冻结取值 |
|---|---|---|
| 框外三值标签 | 可靠背景条件（其余像素标忽略 `255`） | $\max(P_1(u), P_2(u)) < 0.3$ |
| 框内不可信过滤 | 整框标忽略 `255`（多框重叠时忽略优先） | 框内前景占比 $< 1\%$ 或 $> 60\%$；或参考图检出 $\ge 1\%$ 且 $\max_i \operatorname{IoU}(M_T, Q_i) < 0.3$ |
| 学生模型架构 | 骨干、参数量与初始化 | 主版 **GlyphPeel**：BiRefNet-V2（DINOv3-L，0.3B 总参数，冻结前 18 层，84.9M 可训），`BiRefNet-V2-DIS5K` 初始化；轻量版 **GlyphPeel-Lite**：BiRefNet-V2-Lite（DINOv3-S+，35.4M 总参数，冻结前 8 层，16.2M 可训），`BiRefNet-V2_lite-DIS5K` 初始化 |
| 训练数据与增强 | 规模、裁块与色彩 | 80,000 张三值伪标签；对数均匀缩放 $0.5\times$–$1.25\times$、随机 $1024 \times 1024$ 裁块（补零处标 `255`）、轻度亮度/对比度/饱和度抖动、无翻转 |
| 训练图的文字框与去重 | 框的来源；与测试集的近重复排查 | 训练图使用自带的文字框（HunyuanOCR-1.5 的行框经 Gemini 合并、补漏）；与全部 8 个测试集（5,897 张）逐图比对 DINOv2-base 特征余弦相似度与 64 位 dHash，相似度 $\ge 0.88$ 或哈希距离 $\le 4$ 的 275 对逐对人工查看，未发现重复 |
| 优化器与精度 | 批量、权重衰减与精度 | AdamW（weight decay $10^{-2}$，梯度裁剪 $1.0$），batch size $8$，`bf16` 混合精度 |
| 步数与学习率调度 | 差异化学习率与多尺度权重 | $24\text{k}$ 步（约 $2.4$ epochs，500 步 warmup + 余弦退火），解码器峰值学习率 $1 \times 10^{-4}$，解冻骨干层 $1 \times 10^{-5}$；全分辨率损失权重 $1.0$，3 个中间解码尺度 $0.5$；每 $2\text{k}$ 步在全部 8 个完整验证集（1,524 图）选定最佳检查点 |
| 硬件与训练耗时 | 单卡算力与实测墙钟时间 | 单卡 NVIDIA RTX PRO 6000 Blackwell（98 GB），主版约 $6.5$ 小时（稳态 $0.96\text{ s/step}$），Lite 版约 $3.2$ 小时（稳态 $0.47\text{ s/step}$） |
| 推理 | 原分辨率滑窗 | $1024 \times 1024$ 窗口，步长 $768$，重叠处取平均 |

### C. Evaluation Details

#### C.1 Datasets

HierText 和 WAS-R 用官方测试集的全部图片。TextLogo3K 的海报上，副标题、英文译名和日期都没标；计分范围里如果有没标的英文或日期，模型把它们分出来会被算作错误，这是这个测试集的已知偏差。ICDAR 2013 FST 来自 ICDAR 2013 Robust Reading Competition 的文字分割任务。分割标注里每个字符一种颜色，我们把所有非白色像素当作字；词框取自同一挑战的文字检测标注。

COCO-TS 和 MLT-S 的原始标注是用弱监督自动生成的，比较粗。EAFormer 的作者人工重标了测试集，各公开了其中 100 张，我们只用这一部分。MLT-S 公开的部分缺 7 张原图，词框也没有放出；我们从 ICDAR 2017 MLT 官方补齐原图，并用它的词级标注作为词框（不计无法辨认的词）。

Crello 是 CyberAgent 公开的模板设计数据集，每个设计都带完整的图层。我们按图层顺序重画每个设计，文字图层的字形作为初始真值，被上层元素挡住的部分扣掉；重画结果和官方预览图对不上的设计跳过。从 Crello 测试集随机抽了 300 张。渲染出来的真值有两个问题：做成图片或矢量图形的字（比如 logo）不在文字图层里；约三分之一的文字元素和预览图错开一个像素。所以我们在渲染结果上再标注一遍，GPT 6.1 Sol 和 GPT 6.2 Astra 各标一轮、再由一个人标一轮，补上漏掉的字，并把笔画对齐到预览图。MLD-TS 是我们自建的多语言设计图测试集，同样先由这两个模型各标一轮，之后再由三个人各标一轮。

各验证集的来源不同：HierText 从官方验证集抽取，WAS-R 和 TextLogo3K 从各自的训练集抽取，ICDAR 2013 FST 用官方训练集，COCO-TS 和 MLT-S 用 EAFormer 作者重标的训练部分，Crello 取自它的验证集，MLD-TS 另行收集；Crello 和 MLD-TS 的验证集按与测试集相同的流程标注。

#### C.2 Metrics

fgIoU 的算法用公开权重核对过：我们用 ST-SAM [^wei_stsam] 作者放出的权重在 FST 上跑出 72.6，和它论文里的 72.62 一致。不同论文的 F-score 算法并不一致，这里统一用 TexRNet 官方代码的那一种，所有方法都由我们重新计算。有两类像素不参与计分：MLD-TS 和 Crello 里放大到原尺寸仍看不清、或拿不准是不是字的笔画（MLD-TS 230 张里 82 张有，平均占画面 0.18%；Crello 300 张里 10 张有），和 TextLogo3K 标题范围以外的区域。这些像素从真值和预测里都去掉，再算各项指标。置信区间按图片做 1,000 次配对自助抽样，所有方法用同一批抽样，报 95% 区间；两个方法之差的区间也用同一批抽样算。

#### C.3 Baselines

下表列出各对比方法所用的权重与推理设置。

| 模型 | 权重与推理设置 |
|---|---|
| Hi-SAM [^ye_hisam] | 选用官方专做像素级文字分割的 SAM-TS 系列在各设置下的最强权重——TextSeg、HierText、Total-Text 整图推理均取 ViT-H，HierText 滑窗推理取原论文精度最高的 ViT-L；更小骨干（ViT-B/L）及联合布局分析的多任务层次化 Hi-SAM 变体在原论文像素级分割上均严格弱于上述版本，故不重复列出。 |
| ST-SAM [^wei_stsam] | 作者只放出了 ViT-B 的权重，我们用 TextSeg 版。FST 上另加作者在 FST 训练集上训练的版本，作为见过这个领域的参照。 |
| ConTextV [^zhang_context] | ConText 论文中在四套英文场景文字集（HierText、TextSeg、Total-Text、SCUT-EnsText）联合训练的强化版本，基于视觉上下文学习统一做文字去除与文字分割。 |
| UPOCR [^peng_upocr] | 统一的像素级 OCR 模型，用它的文字分割任务，按滑窗推理。 |
| SAM 3 [^carion_sam3] | 用文字概念作提示词，提示词和置信度阈值都在验证集上选。 |
| WeVisOne-VL [^liang_wevisone] | 开源的通才视觉语言模型，按一句文字描述输出像素掩码。用作者放出的最大权重 4B，提示词和阈值同样在验证集上选。 |
| Gemini Nano Banana 3（黑白掩码）[^google_nb3] | 最新闭源图像编辑旗舰，以 2K 分辨率与黑白掩码提示词在全部 8 个完整测试集（5,897 张图）上单路实测（内容安全或版权复述拦截未出图的样本按空掩码计）。 |
| GPT-Image 2.6 Sunburst [^openai_gpt_image] | 闭源图像编辑模型，以高质量档与同一条黑白掩码提示词在全部 8 个完整测试集上单路实测；因内容安全拦截未出图的 35 张按空掩码计。 |

### D. Annotation Audit

{{< media
src="assets/annotation-audit-examples.svg"
caption="Figure 10: Typical cases flagged by the annotation audit on the public test sets."
>}}

测试集的标注质量直接影响分数是否可信，所以我们对 8 个测试集的真值做了一次自动审计。做法是让全部 9 个公开权重的对比模型（Hi-SAM 的四个版本、ST-SAM、ConTextV、UPOCR、SAM 3 和 WeVisOne-VL）逐像素投票：至少 5 个都认为是字、真值却没有标的连通区域，记为疑似漏标；真值标了、却没有任何一个模型认为是字的区域，记为疑似多标。

疑似漏标在每个测试集上都不到真值像素的 3%，疑似多标除 FST 外也不到 3%。几个偏高的数字和各测试集的标注习惯对得上：FST 的疑似多标占真值像素的 8.5%，主要是 logo 或个别字词被标成一整块（图 10c、10d）；WAS-R 的疑似漏标占 2.8%（图 10b）。TextLogo3K 的疑似漏标（1.5%）除了标题范围内没有标注的英文和日期，也有标题里漏标的个别字（图 10a）。我们自己标注的 MLD-TS 和校正过的 Crello，疑似漏标只占 0.4% 和 0.6%。

这些标记来自模型的共识，只是线索，不等于标注错误。它们说明 FST 和 TextLogo3K 上的 fgIoU 会受标注习惯影响，需要结合 F-score 和前文说明的计分范围来读。

| 测试集 | 疑似漏标像素 / 真值像素 | 疑似多标像素 / 真值像素 |
|---|---:|---:|
| MLD-TS | 0.4% | 0.7% |
| Crello | 0.6% | 0.3% |
| HierText | 0.5% | 0.2% |
| WAS-R | 2.8% | 0.3% |
| TextLogo3K | 1.5% | 1.8% |
| ICDAR 2013 FST | 2.2% | 8.5% |
| COCO-TS | 2.8% | 2.8% |
| MLT-S | 1.4% | 0.4% |

### E. Closed-Source Model Screening

我们在 8 个测试集各随机抽取 25 张组成的 200 张固定子集上，评测了几款闭源图像编辑模型，Nano Banana 系列都以 2K 分辨率调用。分数在全部 200 张图上统一计算，因内容安全或版权复述（如 `RECITATION`）被拦截、没有出图的样本按空掩码计；Gemini Nano Banana 3 的黑白掩码模式另外列出只计 198 张有效图的成绩。

Gemini Nano Banana 3 在黑白掩码提示下达到 80.8 fgIoU，远高于上一代 Nano Banana 2.1 的 62.6。但它整体仍低于 GlyphPeel（83.6）；每张图要 24.3 秒，是 GlyphPeel 的 160 倍，单价约 0.067 美元，还会遇到内容拦截。

它主打的原生透明抠图模式（`background="TRANSPARENT"`）反而只有 62.8 fgIoU：输出透明背景时，模型倾向于把孤立的标题当成贴纸素材，居中放大 2–3 倍并保留一整圈粗描边，逐像素的位置就对不上了。

| 模型 | 有效图 | 平均 fgIoU | 平均 F | 漏词率 | 速度（秒/张） | 费用（美元/张） |
|---|---:|---:|---:|---:|---:|---:|
| **GlyphPeel** | 200 | **83.6** | **88.3** | 3.6% | 0.15 | 本地 |
| GlyphPeel-Lite | 200 | 82.3 | 86.9 | 5.2% | **0.10** | 本地 |
| Gemini Nano Banana 3（黑白掩码） | 198 | 80.8 | 87.0 | 2.4% | 24.3 | 0.067 |
| Gemini Nano Banana 3（黑白掩码，仅有效图） | 198 | 81.0 | 87.9 | **1.6%** | 24.3 | 0.067 |
| GPT-Image 2.6 Sunburst | 198 | 65.3 | 70.5 | 7.7% | 21.7 | 0.052 |
| Gemini Nano Banana 3（原生透明抠图） | 199 | 62.8 | 78.7 | 12.4% | 27.8 | 0.066 |
| Gemini Nano Banana 2.1 | 200 | 62.6 | 74.6 | 5.6% | 21.4 | 0.137 |
| GPT-Image 2.6 Flare | 197 | 40.4 | 49.6 | 25.4% | 7.5 | 0.052 |

## Citation

{{< bibtex >}}

## References

[^bonechi_cocots]: **Bonechi, Simone, et al.** *COCO_TS Dataset: Pixel-level Annotations Based on Weak Supervision for Scene Text Segmentation*. 2019. *ICANN*, https://doi.org/10.1007/978-3-030-30508-6_20.

[^bonechi_mlts]: **Bonechi, Simone, et al.** *Weak Supervision for Generating Pixel-Level Annotations in Scene Text Segmentation*. 2020. *Pattern Recognition Letters*, https://doi.org/10.1016/j.patrec.2020.06.023.

[^carion_sam3]: **Carion, Nicolas, et al.** *SAM 3: Segment Anything with Concepts*. 2026. *ICLR*, https://proceedings.iclr.cc/paper_files/paper/2026/hash/e0982cbc81401df3430ee1ff780dc7a2-Abstract-Conference.html.

[^chen_creatiparser]: **Chen, Weidong, et al.** *CreatiParser: Generative Image Parsing of Raster Graphic Designs into Editable Layers*. 2026. *IEEE TMM*, https://doi.org/10.1109/TMM.2026.3741616.

[^chen_textdiffuser]: **Chen, Jingye, et al.** *TextDiffuser: Diffusion Models as Text Painters*. 2023. *NeurIPS*, https://proceedings.neurips.cc/paper_files/paper/2023/hash/1df4afb0b4ebf492a41218ce16b6d8df-Abstract-Conference.html.

[^chng_totaltext]: **Ch'ng, Chee Kheng, and Chee Seng Chan.** *Total-Text: A Comprehensive Dataset for Scene Text Detection and Recognition*. 2017. *ICDAR*, https://doi.org/10.1109/ICDAR.2017.157.

[^dai_boxsup]: **Dai, Jifeng, et al.** *BoxSup: Exploiting Bounding Boxes to Supervise Convolutional Networks for Semantic Segmentation*. 2015. *ICCV*, https://openaccess.thecvf.com/content_iccv_2015/html/Dai_BoxSup_Exploiting_Bounding_ICCV_2015_paper.html.

[^google_nb3]: **Google DeepMind.** *Nano Banana 3 brings precise creative control to your images*. 2026, https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/.

[^guan_tokenfd]: **Guan, Tongkun, et al.** *A Token-level Text Image Foundation Model for Document Understanding*. 2025. *ICCV*, https://openaccess.thecvf.com/content/ICCV2025/html/Guan_A_Token-level_Text_Image_Foundation_Model_for_Document_Understanding_ICCV_2025_paper.html.

[^he_samtext]: **He, Haibin, et al.** *Scalable Mask Annotation for Video Text Spotting*. 2023. *arXiv*, https://arxiv.org/abs/2305.01443.

[^hu_diffmatte]: **Hu, Yihan, et al.** *Diffusion for Natural Image Matting*. 2024. *ECCV*, https://doi.org/10.1007/978-3-031-72998-0_11.

[^hu_tadisr]: **Hu, Qiming, et al.** *Text-Aware Real-World Image Super-Resolution via Diffusion Model with Joint Segmentation Decoders*. 2025. *NeurIPS*, https://proceedings.neurips.cc/paper_files/paper/2025/hash/58ce6a4b9c16d11975f11e4a23871041-Abstract-Conference.html.

[^huang_sdmatte]: **Huang, Longfei, et al.** *SDMatte: Grafting Diffusion Models for Interactive Matting*. 2025. *ICCV*, https://openaccess.thecvf.com/content/ICCV2025/html/Huang_SDMatte_Grafting_Diffusion_Models_for_Interactive_Matting_ICCV_2025_paper.html.

[^ji_ddp]: **Ji, Yuanfeng, et al.** *DDP: Diffusion Model for Dense Visual Prediction*. 2023. *ICCV*, https://openaccess.thecvf.com/content/ICCV2023/html/Ji_DDP_Diffusion_Model_for_Dense_Visual_Prediction_ICCV_2023_paper.html.

[^jiang_controltext]: **Jiang, Bowen, et al.** *ControlText: Unlocking Controllable Fonts in Multilingual Text Rendering without Font Annotations*. 2025. *Findings of EMNLP*, https://aclanthology.org/2025.findings-emnlp.1385/.

[^karatzas_icdar13]: **Karatzas, Dimosthenis, et al.** *ICDAR 2013 Robust Reading Competition*. 2013. *ICDAR*, https://doi.org/10.1109/ICDAR.2013.221.

[^khoreva_simple]: **Khoreva, Anna, et al.** *Simple Does It: Weakly Supervised Instance and Semantic Segmentation*. 2017. *CVPR*, https://openaccess.thecvf.com/content_cvpr_2017/html/Khoreva_Simple_Does_It_CVPR_2017_paper.html.

[^kirillov_sam]: **Kirillov, Alexander, et al.** *Segment Anything*. 2023. *ICCV*, https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html.

[^li_hunyuanocr]: **Li, Gengluo, et al.** *HunyuanOCR-1.5: Making Lightweight OCR VLMs Faster and Better*. 2026. *arXiv*, https://arxiv.org/abs/2607.04884.

[^liang_wevisone]: **Liang, Tianming, et al.** *WeVisOne-VL: Unified Visual Perception from Objects to Pixels*. 2026. *arXiv*, https://arxiv.org/abs/2610.31329.

[^liu_mots]: **Liu, Yang, et al.** *Multi-scenario Overlapping Text Segmentation with Depth Awareness*. 2025. *ICCV*, https://openaccess.thecvf.com/content/ICCV2025/html/Liu_Multi-scenario_Overlapping_Text_Segmentation_with_Depth_Awareness_ICCV_2025_paper.html.

[^long_hiertext]: **Long, Shangbang, et al.** *Towards End-to-End Unified Scene Text Detection and Layout Analysis*. 2022. *CVPR*, https://openaccess.thecvf.com/content/CVPR2022/html/Long_Towards_End-to-End_Unified_Scene_Text_Detection_and_Layout_Analysis_CVPR_2022_paper.html.

[^nayef_mlt17]: **Nayef, Nibal, et al.** *ICDAR2017 Robust Reading Challenge on Multi-Lingual Scene Text Detection and Script Identification – RRC-MLT*. 2017. *ICDAR*, https://doi.org/10.1109/ICDAR.2017.237.

[^openai_gpt_image]: **OpenAI.** *Introducing Images 2.6*. 2026, https://openai.com/index/introducing-images-2-6/.

[^peng_upocr]: **Peng, Dezhi, et al.** *UPOCR: Towards Unified Pixel-Level OCR Interface*. 2024. *ICML*, https://proceedings.mlr.press/v235/peng24e.html.

[^qu_igd]: **Qu, Yadong, et al.** *IGD: Instructional Graphic Design with Multimodal Layer Generation*. 2025. *ICCV*, https://openaccess.thecvf.com/content/ICCV2025/html/Qu_IGD_Instructional_Graphic_Design_with_Multimodal_Layer_Generation_ICCV_2025_paper.html.

[^qwen_3_5]: **Qwen Team.** *Qwen3.5: Towards Native Multimodal Agents*. 2026, https://qwen.ai/blog?id=qwen3.5.

[^ren_rendermatte]: **Ren, Zecheng, et al.** *RenderMatte: Exact-Alpha Rendering and Group-Relative Alignment for Image Matting*. 2026. *arXiv*, https://arxiv.org/abs/2608.08487.

[^rother_grabcut]: **Rother, Carsten, et al.** *"GrabCut": Interactive Foreground Extraction Using Iterated Graph Cuts*. 2004. *ACM Transactions on Graphics (SIGGRAPH)*, https://doi.org/10.1145/1015706.1015720.

[^suzuki_layerd]: **Suzuki, Tomoyuki, et al.** *LayerD: Decomposing Raster Graphic Designs into Layers*. 2025. *ICCV*, https://openaccess.thecvf.com/content/ICCV2025/html/Suzuki_LayerD_Decomposing_Raster_Graphic_Designs_into_Layers_ICCV_2025_paper.html.

[^tian_boxinst]: **Tian, Zhi, et al.** *BoxInst: High-Performance Instance Segmentation with Box Annotations*. 2021. *CVPR*, https://openaccess.thecvf.com/content/CVPR2021/html/Tian_BoxInst_High-Performance_Instance_Segmentation_With_Box_Annotations_CVPR_2021_paper.html.

[^wang_mgnet]: **Wang, Chuan, et al.** *Semi-Supervised Pixel-Level Scene Text Segmentation by Mutually Guided Network*. 2021. *IEEE TIP*, https://ieeexplore.ieee.org/document/9541538.

[^wang_selfsup]: **Wang, Yibo, et al.** *Self-supervised Scene Text Segmentation with Object-centric Layered Representations Augmented by Text Regions*. 2022. *ACM MM*, https://doi.org/10.1145/3503161.3548315.

[^wang_textformer]: **Wang, Xiaocong, et al.** *TextFormer: Component-aware Text Segmentation with Transformer*. 2023. *ICME*, https://doi.org/10.1109/ICME55011.2023.00322.

[^wang_textlogo3k]: **Wang, Yizhi, et al.** *Aesthetic Text Logo Synthesis via Content-aware Layout Inferring*. 2022. *CVPR*, https://openaccess.thecvf.com/content/CVPR2022/html/Wang_Aesthetic_Text_Logo_Synthesis_via_Content-Aware_Layout_Inferring_CVPR_2022_paper.html.

[^wang_tmim]: **Wang, Zixiao, et al.** *Leveraging Text Localization for Scene Text Removal via Text-aware Masked Image Modeling*. 2024. *ECCV*, https://doi.org/10.1007/978-3-031-72848-8_21.

[^wang_uniglyph]: **Wang, Yuanrui, et al.** *UniGlyph: Unified Segmentation-Conditioned Diffusion for Precise Visual Text Synthesis*. 2025. *ICCV*, https://openaccess.thecvf.com/content/ICCV2025/html/Wang_UniGlyph_Unified_Segmentation-Conditioned_Diffusion_for_Precise_Visual_Text_Synthesis_ICCV_2025_paper.html.

[^wei_stsam]: **Wei, Jin, et al.** *ST-SAM: Multimodal Scene Text Segmentation with Dense Visual and Sparse Textual Prompts via SAM*. 2026. *AAAI*, https://ojs.aaai.org/index.php/AAAI/article/view/38025.

[^xie_charsam]: **Xie, Enze, et al.** *Char-SAM: Turning Segment Anything Model into Scene Text Segmentation Annotator with Character-level Visual Prompts*. 2025. *ICASSP*, https://doi.org/10.1109/ICASSP49660.2025.10888943.

[^xie_noisystudent]: **Xie, Qizhe, et al.** *Self-Training with Noisy Student Improves ImageNet Classification*. 2020. *CVPR*, https://openaccess.thecvf.com/content_CVPR_2020/html/Xie_Self-Training_With_Noisy_Student_Improves_ImageNet_Classification_CVPR_2020_paper.html.

[^xie_was]: **Xie, Xudong, et al.** *WAS: Dataset and Methods for Artistic Text Segmentation*. 2024. *ECCV*, https://doi.org/10.1007/978-3-031-73001-6_14.

[^xu_bts]: **Xu, Xixi, et al.** *BTS: A Bi-Lingual Benchmark for Text Segmentation in the Wild*. 2022. *CVPR*, https://openaccess.thecvf.com/content/CVPR2022/html/Xu_BTS_A_Bi-Lingual_Benchmark_for_Text_Segmentation_in_the_Wild_CVPR_2022_paper.html.

[^xu_textseg]: **Xu, Xingqian, et al.** *Rethinking Text Segmentation: A Novel Dataset and A Text-Specific Refinement Approach*. 2021. *CVPR*, https://openaccess.thecvf.com/content/CVPR2021/html/Xu_Rethinking_Text_Segmentation_A_Novel_Dataset_and_a_Text-Specific_Refinement_CVPR_2021_paper.html.

[^yamaguchi_canvasvae]: **Yamaguchi, Kota.** *CanvasVAE: Learning to Generate Vector Graphic Documents*. 2021. *ICCV*, https://openaccess.thecvf.com/content/ICCV2021/html/Yamaguchi_CanvasVAE_Learning_To_Generate_Vector_Graphic_Documents_ICCV_2021_paper.html.

[^yang_depthanything]: **Yang, Lihe, et al.** *Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data*. 2024. *CVPR*, https://openaccess.thecvf.com/content/CVPR2024/html/Yang_Depth_Anything_Unleashing_the_Power_of_Large-Scale_Unlabeled_Data_CVPR_2024_paper.html.

[^yang_glyphcontrol]: **Yang, Yukang, et al.** *GlyphControl: Glyph Conditional Control for Visual Text Generation*. 2023. *NeurIPS*, https://proceedings.neurips.cc/paper_files/paper/2023/hash/8951bbdcf234132bcce680825e7cb354-Abstract-Conference.html.

[^ye_hisam]: **Ye, Maoyuan, et al.** *Hi-SAM: Marrying Segment Anything Model for Hierarchical Text Segmentation*. 2025. *IEEE TPAMI*, https://doi.org/10.1109/TPAMI.2024.3495831.

[^yin_qwenlayered]: **Yin, Shengming, et al.** *Qwen-Image-Layered: Towards Inherent Editability via Layer Decomposition*. 2026. *CVPR*, https://openaccess.thecvf.com/content/CVPR2026/html/Yin_Qwen-Image-Layered_Towards_Inherent_Editability_via_Layer_Decomposition_CVPR_2026_paper.html.

[^yu_eaformer]: **Yu, Haiyang, et al.** *EAFormer: Scene Text Segmentation with Edge-Aware Transformers*. 2024. *ECCV*, https://doi.org/10.1007/978-3-031-72698-9_24.

[^yu_tft]: **Yu, Haiyang, et al.** *Scene Text Segmentation with Text-Focused Transformers*. 2023. *ACM MM*, https://dl.acm.org/doi/10.1145/3581783.3611755.

[^yun_redesign]: **Yun, Jooyeol, et al.** *ReDesign: Recovering Editable Design Structures from Images via Agentic Decomposition*. 2026. *ECCV*, https://doi.org/10.1007/978-3-032-37255-0_16.

[^zdenek_otr]: **Zdenek, Jan, et al.** *OTR: Synthesizing Overlay Text Dataset for Text Removal*. 2025. *ACM MM*, https://doi.org/10.1145/3746027.3758297.

[^zhang_context]: **Zhang, Fei, et al.** *ConText: Driving In-context Learning for Text Removal and Segmentation*. 2025. *ICML*, https://proceedings.mlr.press/v267/zhang25dg.html.

[^zhang_sam2text]: **Zhang, Jing-Yao, et al.** *SAM2Text: Towards Prompt-Free and Multi-Resolution Video Scene Text Segmentation*. 2026. *CVPR*, https://cvpr.thecvf.com/virtual/2026/poster/38558.

[^zhao_utdesign]: **Zhao, Yiming, et al.** *UTDesign: A Unified Framework for Stylized Text Editing and Generation in Graphic Design Images*. 2025. *SIGGRAPH Asia*, https://doi.org/10.1145/3757377.3763923.

[^zheng_birefnet_v2]: **Zheng, Peng, et al.** *BiRefNet-V2: Rethinking Bilateral Reference for High-Resolution Dichotomous Image Segmentation*. 2026. *arXiv*, https://arxiv.org/abs/2611.11272.
