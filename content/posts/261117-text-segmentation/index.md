---
date: '2026-11-17T14:00:00+08:00'
title: 'State of the Art in Pixel-Level Text Segmentation'
author:
  - Elliot Shichao Song
summary: ''
tags:
  - text-segmentation
  - benchmark
  - evaluation
math: true
---

<!-- TODO
glyphpeel的训练，推理，评测代码，模型，教师流水线生产出来的数据，教师流水线的代码，涉及到的各类实验（可以是非正式的 self-contained 代码），实验的评测结果，训练曲线，评估曲线等 -->

## 引言

像素级文字分割（Pixel-Level Text Segmentation）旨在输入任意图像后，逐像素分出属于文字笔画的前景，同时严格排除字间距与笔画空隙中的背景。作为文档理解、视觉编辑与内容生成的基础环节，这一能力在多个实际场景中至关重要：在电商详情页翻译、海报多语言本地化与场景文字擦除中，相比粗粒度的词框掩码，逐像素对齐的笔画掩码能够在修补字迹的同时完整保留字缝里的底纹与材质 [^xu_textseg] [^yu_eaformer] [^zhang_context]；在平面设计与特效编辑中，将成品海报或 AI 生成图中的文字干净剥离为独立图层，是实现局部调色、字体替换与重新排版的前提 [^xie_was]；而在近年来快速演进的文生图领域（如 Ideogram 4 [^ideogram_4]、MOSS-Image [^mosi_moss]、Reve 2.1 [^reve_2] 与 Canva Craft [^canva_craft]），将高度结构化的文字交由参数化渲染控制、让扩散模型专注非文字画面的图文解耦范式 [^yang_glyphcontrol] [^chen_textdiffuser] [^qu_igd]，同样需要面向海量真实图片与设计稿的大规模像素级文字图层监督。这些场景对分割质量提出了近乎苛刻的要求：边缘必须逐像素贴合，且召回必须完整——哪怕漏掉一个小词，剥离后的底图里就会残留显眼的脏字。

然而，现有三类主流技术路线均难以满足跨领域、多语言的通用需求。专用文字分割模型大多在有限的英文场景文字集上监督训练，离开训练域后在多语种、艺术字或平面设计图上容易出现大面积漏字与边缘退化；开放词表视觉分割与扩散图像抠图模型缺乏精细的文字笔画先验，前者常将整片词框糊作一团且漏检密集小字，后者虽擅长显著主体边缘却难以识别细碎字符；而前沿生成式图像编辑模型并非面向严格坐标锁定的掩码输出设计，在密集小字上易发生亚像素漂移，透明背景抠图易触发贴纸化重排，且数十秒级延迟、调用成本与内容拦截限制了规模化部署。上述局限共同指向同一个核心瓶颈：大规模、跨领域、多语言像素级文字标注的结构性缺失——逐像素手工描摹笔画成本极高，导致公开训练集规模受限且高度偏向英文场景。

转机恰好来自现代多模态与文生图的数据基础设施本身。为了训练精准的文字渲染与布局控制能力，新一代图像生成与视觉语言流水线通常会产出大量精准的区域级文字框标注。换言之，逐像素笔画真值虽贵如黄金，文字框却已成为廉价易得的副产品。更重要的是，一旦文字被框限定在局部范围内，框内天然存在一对高度互补的廉价先验：无监督的局部色彩聚类完全不挑语种、字体与画风，在框内几乎不会整词漏字，只是容易混入同色底纹与装饰；而预训练分割模型懂得字形结构、边缘锐利，只是受限于训练域容易跨语言漏字，且在框外常把色块、图标误判为文字。

基于这一观察，我们提出 **GlyphPeel**：以文字框为锚点融合局部颜色先验与预训练分割专家，并引入「忽略」类隔离漏框与冲突噪声，无需新增人工笔画标注即可批量合成高质量三值伪标签，进而在高分辨率分割骨干 BiRefNet-V2 [^zheng_birefnet_v2] 上通过弱监督训出单次前向的跨领域通用文字分割模型。本文的主要贡献如下：

1. **无需转录的弱监督笔画伪标签流程。** 仅需文字框即可在框内互补融合颜色聚类与预训练分割模型，并通过三值「忽略」掩码隔离框外漏检与框内噪声，将任意领域与语种的普通图片批量转化为高召回、低噪声的像素级监督。
2. **跨领域通用像素级文字分割模型 GlyphPeel。** 仅凭 8 万张图片的弱监督信号训练，主版本 GlyphPeel 在 8 个全量测试集（5,897 张图）上单次前向（0.15 秒/张）即取得 **82.0 fgIoU**、**88.4 F-score** 与 **5.0% 漏词率**，35M 轻量版 GlyphPeel-Lite 亦达 **78.9 fgIoU**（0.10 秒/张），全面领先所有已开源模型、多模型教师流水线以及最新闭源生成式旗舰 Gemini Nano Banana 3（77.6 fgIoU，22.1 秒/张）。
3. **开源多语言基准与统一评测套件。** 我们统一了 8 个测试集与对应验证集（共 7,421 张图）的数据格式与计分协议，构建了覆盖中、日、韩、阿拉伯、天城五种文字体系的多语言设计图精标基准 MLD-TS 与逐像素对齐补标的 Crello [^yamaguchi_canvasvae] 模板集，并将开源统一评测代码及可公开分发的数据与标注。

## 相关工作

**专用文字分割模型与数据集。** 早期文字分割研究主要围绕英文场景文字基准展开，如 ICDAR 2013 FST [^karatzas_icdar13]、Total-Text [^chng_totaltext]、TextSeg [^xu_textseg] 与 HierText [^long_hiertext]；后续工作逐步向双语场景（BTS [^xu_bts]）、中文艺术标题（TextLogo3K [^wang_textlogo3k]）、艺术特效字（WAS-R [^xie_was]）、多场景重叠文字（MOTS [^liu_mots]）与视频场景文字（SAM2Text [^zhang_sam2text]）拓展。在模型设计上，TexRNet [^xu_textseg]、PGTSNet [^xu_bts]、TextFormer [^wang_textformer]、TFT [^yu_tft]、RPFF-Net [^li_rpffnet]、EAFormer [^yu_eaformer]、WASNet [^xie_was] 以及 Kim 和 Kim [^kim_textsdf] 通过字符分类器、检测引导、识别监督、多尺度特征融合、边缘感知、骨架监督或符号距离图提升笔画边缘质量；Hi-SAM [^ye_hisam]、CHSAM [^zhang_chsam]、ST-SAM [^wei_stsam] 与 TOE-SAM [^shao_toesam] 将基础分割模型 SAM 适配到层次化或场景文字分割；UPOCR [^peng_upocr] 与 ConText / ConTextV [^zhang_context] 则在统一像素级 OCR 接口或视觉上下文学习框架下联合处理文字擦除与分割。这些方法通常在某个基准自己的训练集上训练、在同一基准上测试，针对标注稀缺也只有少样本设定下的初步探索（TSAL [^tang_tsal]）。受限于像素级真值标注成本，现有开源权重仍主要集中在英文场景文字域，离开训练域后在多语言设计图、密集小字或艺术字上普遍出现大幅退化。

**弱监督与自动伪标签。** 逐像素标注昂贵，少用甚至不用人工笔画标注，是这条线上反复出现的问题。通用分割很早就在用框做弱监督：GrabCut [^rother_grabcut] 表明一个框加上框内的颜色统计就能切出前景；BoxSup [^dai_boxsup]、Simple Does It [^khoreva_simple] 与 BoxInst [^tian_boxinst] 把框监督用于训练分割网络，其中 Simple Does It 还把拿不准的像素标为忽略、不计损失。文字领域里，COCO-TS [^bonechi_cocots] 与 MLT-S [^bonechi_mlts] 最早利用检测框经弱监督算法自动生成掩码，但掩码普遍粗糙断裂，后续仍需人工重标修正 [^yu_eaformer]。此后的工作大致有三类。其一是半监督与自监督：MGNet [^wang_mgnet] 联合利用像素级标注与多边形级标注；MDSeg [^xing_mdseg] 额外引入只有检测框的图像，让检测分支为分割提供定位先验；Wang 等 [^wang_selfsup] 完全不用像素标注、只靠文字区域多边形学习分层表示，精度与全监督方法仍有明显差距。其二是用提示驱动 SAM 批量造掩码：SAMText [^he_samtext] 以检测框为提示，为视频文字生成了 900 万个掩码；Char-SAM [^xie_charsam] 从词框出发，结合文字转录、字符切分与字形模板生成点/框提示；Hi-SAM [^ye_hisam] 则以模型预标加人工校正的迭代为 HierText 补齐了像素级真值，仍依赖特定域上的多轮人工介入。其三是借助擦除结果：ConTextV [^zhang_context] 把原图与擦除图之差当作分割伪标签，TMIM [^wang_tmim] 反过来用检测框为擦除任务提供弱监督。与我们思路最为接近的是 Char-SAM，但其流程强依赖可读转录与单字切分，在多语言连写、中文书法或复杂艺术字上难以稳定工作；相比之下，我们的造标签流程**无需文字转录、字符切分或字体模板**，仅凭廉价文字框结合语种无关的 CIELAB 局部颜色聚类、双参考图择优与三值「忽略」类即可规模化产出跨语种伪标签。用带噪的自动标签训练学生、并让学生反超教师，则延续了 Noisy Student [^xie_noisystudent] 的自训练思路，以及 SAM [^kirillov_sam] 与 Depth Anything [^yang_depthanything] 用模型自动标注来扩充数据的做法。

**像素级文字掩码的下游需求。** 像素级文字掩码正在成为视觉文字生成与编辑的常用监督信号，而相关工作几乎都得自己先解决造掩码的问题。TextDiffuser [^chen_textdiffuser] 用在合成数据上训练的字符分割器为 MARIO-10M 标注字符级掩码；UniGlyph [^wang_uniglyph] 直接以分割掩码作为扩散条件，为此把 Hi-SAM 在 BTS 上微调成中英双语分割器，再给三百多万张图造掩码；ControlText [^jiang_controltext] 用 TexRNet 的掩码在像素空间表示字体；TokenFD [^guan_tokenfd] 用微调的 SAM 与文档上的无监督聚类构造了 18 亿个 token–掩码对；TADiSR [^hu_tadisr] 用双语微调的分割器从识别数据集里抠出文字块，合成带全图文字掩码的超分训练集；UTDesign [^zhao_utdesign] 则为设计图文字编辑准备 RGBA 文字前景。把栅格设计图还原成可编辑图层的工作同样绕不开文字层：LayerD [^suzuki_layerd] 迭代地抠出最上层再补全背景，Qwen-Image-Layered [^yin_qwenlayered] 用扩散模型直接生成 RGBA 图层，CreatiParser [^chen_creatiparser] 把文字区域解析成可重新渲染的文本协议，ReDesign [^yun_redesign] 由智能体调度各类专用工具逐层还原。文字擦除一侧，OTR [^zdenek_otr] 指出人工擦除真值在笔画之外也改动了大片像素，并借助 Hi-SAM 的笔画掩码来评测。这些工作里的分割器大多是在英文或中英数据上临时微调出来的，多数没有公开，也没有在多语言与设计图上系统评测过；GlyphPeel 想补上的正是这样一个开箱即用的通用部件。

**通用视觉分割、图像抠图与生成式图像编辑。** 开放词表概念分割模型（如 SAM 3 [^carion_sam3]）支持以文字概念提示直接定位文本，但缺乏字形级笔画先验，常将密集文字粘连成块。面向精细边缘的扩散抠图模型（DiffMatte [^hu_diffmatte]、SDMatte [^huang_sdmatte]、RenderMatte [^ren_rendermatte]）虽擅长发丝与半透明边缘，却缺少文字语义先验，对小字与细笔画漏检严重。相比之下，高分辨率二值分割架构 BiRefNet-V2 [^zheng_birefnet_v2] 通过冻结强视觉骨干（DINOv3）配合全分辨率细节注入，在细结构保真与训练效率上非常契合笔画分割任务。另一方面，随着 Ideogram 4 [^ideogram_4]、MOSS-Image [^mosi_moss]、Reve 2.1 [^reve_2]、Canva Craft [^canva_craft] 以及分层/字形条件生成范式（GlyphControl [^yang_glyphcontrol]、TextDiffuser [^chen_textdiffuser]、IGD [^qu_igd]）的发展，前沿闭源图像编辑模型（GPT-Image 2.6 与 Gemini Nano Banana 系列）也开始支持按提示输出二值掩码甚至原生透明抠图。正如后文评测所示，即便最新发布的 Gemini Nano Banana 3 [^google_nb3] 在黑白掩码提示下较前代实现大幅跃升，其在密集小字上的像素漂移、透明抠图模式的贴纸化居中缩放、数十秒级延迟与偶发内容拦截，仍使轻量、确定性、可本地部署的专用分割模型不可替代。

## 方法

给定一张分辨率为 $H \times W$ 的输入图像 $I \in \mathbb{R}^{H \times W \times 3}$，像素级文字分割旨在学习一个逐像素映射：$f_\theta : I \longrightarrow \hat{M} \in \{0, 1\}^{H \times W}$，其中 $\hat{M}(u) = 1$ 表示像素 $u$ 属于文字笔画，$\hat{M}(u) = 0$ 表示背景、字间距或笔画空隙。

直接回答「哪些像素是字」很难，但它可以拆成两个容易得多的问题：字在哪里；框住以后，框里哪些像素是字。如图 1 所示，GlyphPeel 的训练按这个思路分为四个阶段：阶段一用定位模型找出图中所有的文字框 $B$；阶段二在每个框内提取笔画，得到教师掩码 $M_T$；阶段三把 $M_T$ 整理成带「忽略」类的三值伪标签 $Y$；阶段四在 $Y$ 上训练学生模型 $f_\theta$，也就是 GlyphPeel。前两个阶段共同构成独立可用的教师流水线，后两个阶段把它蒸馏成学生模型；推理时只需使用学生模型。

<!-- TODO: method-overview.svg 为初版暂用草图，版式、配色与图内细节后续还需重新精修，非最终稿 -->
{{< media
src="assets/method-overview.svg"
caption="图 1：GlyphPeel 流程示意。离线时在 8 万张私有通用领域图像上经四个阶段依次得到文字框 B、教师掩码 M_T、三值伪标签 Y 与学生模型；推理时只对原图运行学生模型（暂用初版，待细节精修）。"
>}}

### 阶段一：文字框定位

在整张图上直接找笔画，模型必须同时判断两件事：哪里有字，字的边缘在哪。先把字框出来，这两件事就解耦了。文字框有两个直接好处：框内通常只剩字和它的底色，分割退化成一个局部的前背景分离问题；框外最容易引起误报的色块、箭头和装饰图标，一开始就被挡在了外面。

相比逐像素描笔画，获取文字框要廉价得多。视觉语言模型（VLM），比如 Gemini 3.5 Flash [^google_gemini35]，已经能在多语言、复杂排版的图片上稳定且准确地框出所有文字区域，如图 1 阶段一的文字框所示。我们在约 20 万张由 Gemini 标注文字框的通用领域图像上微调了 Qwen3.5-2B [^qwen_3_5]，得到一个专职定位的轻量模型 Qwen3.5-2B-Box：输入整张图，输出所有文字区域的坐标。它超过许多参数量更大的 VLM，并且延迟极低，如图 2 所示。

{{< media
src="assets/box-locator-bars.svg"
caption="图 2：11 个文字定位模型在 6 种文字系统（英、中、日、韩、阿拉伯文与天城文）共 100 张测试图（1,580 个框）上的框区域 mIoU（含 95% 区间）与单图中位延迟（独占一张 RTX PRO 6000 测得）。"
>}}

### 阶段二：框内笔画提取

有了文字框，剩下的问题是框里哪些像素属于字。如我们前文所述，这里有两种现成且互补的线索：

- **颜色线索：** 字要让人看得见，就必须与底色区分开，这一点不分语种、字体和画风；并且文字框边缘的留白（padding）里出现文字的概率，远小于框内中央区域。在局部框内按颜色聚类，字和底自然分开，几乎不会整词漏掉；短处是不认识字，框内的下划线、小图标和同色花纹容易被一并划进来。
- **预训练分割模型：** 它们在笔画标注上训练过，懂得字形结构、切出的边缘干净；短处是离开训练域就会成片漏字。我们用两个在训练域与推理尺度上互补的 Hi-SAM [^ye_hisam]：在 HierText 上训练的滑窗版 Hi-SAM-L 擅长密集小字，在 TextSeg 上训练的整图版 Hi-SAM-H 擅长大号艺术字。

因此我们在每个框内让两者分工：预训练模型认得的字，边缘以它为准；它认不得的字，靠颜色兜底留下。这个阶段相应分成两部分，图 3 用图 1 中的琥珀框走了一遍：先用颜色把字找全，得到颜色掩码 $M_c$；再用分割模型把它修准，得到该框的教师掩码 $M_T$。

<!-- TODO: box-extraction.svg 为初版暂用草图，版式、放大倍率与标注细节后续还需重新精修，非最终稿 -->
{{< media
src="assets/box-extraction.svg"
caption="图 3：阶段二的两部分在单个真实文字框（图 1 的琥珀框「滿$173」）内的中间结果。颜色找全：框内颜色聚类得到 M_c；分割模型修准：以 M_c 为裁判选出参考图，再按字色筛噪、逐块合并，得到教师掩码 M_T（暂用初版，待细节精修）。"
>}}

**颜色找全。** 设单个文字框对应的像素集合为 $B$，其最外圈宽为 $b$ 像素的内边缘环为 $R \subset B$。将框内裁剪图转到感知均匀的 CIELAB 色彩空间，做 $K$-means 聚类，把 $B$ 划分为互不相交的颜色集合 $\{\Omega_1, \dots, \Omega_K\}$。哪几类是字，就靠上面说的位置规律来判断。对每一类 $c \in \{1, \dots, K\}$，分别计算它在整框内的面积占比 $a_c$、在边缘环上的像素占比 $r_c$，以及二者的比值——边缘富集比 $e_c$：

$$
a_c = \frac{|\Omega_c|}{|B|}, \qquad
r_c = \frac{|\Omega_c \cap R|}{|R|}, \qquad
e_c = \frac{r_c}{a_c}
$$

挑出哪几类是字，靠的是一个位置上的事实：若某类颜色在框内均匀分布，则 $e_c \approx 1$；底色贴着框边，在环上高度富集（$e_c > 1$）；而文字笔画居于框内中央，在环上显著稀疏（$e_c \ll 1$）。据此筛选文字候选类别集合 $\mathcal{C}_{\text{text}}$，再取并集并滤除极小孤立噪点，即得初始颜色掩码 $M_c$（如图 3 所示）：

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
src="assets/border-ring-rule.svg"
caption="图 3：框内边缘环富集比判据原理（以图 1 琥珀框「滿$173」为例）。底色 Ω₃ 贴满四边、在环上高度富集（e₃ = 1.47），而字主色 Ω₁ 与抗锯齿边 Ω₂ 集中在框内、远低于阈值 ρ = 0.6，合并即得初始颜色掩码 M_c。"
>}}

**分割模型修准。** 两版 Hi-SAM 各有擅长的字，所以先给每个框选出更合适的一版作参考。它们各给整张图出一张文字概率图 $P_1, P_2 \in [0, 1]^{H \times W}$；对每个文字框 $B$，将两张概率图在框内二值化为前景像素集合 $Q_1, Q_2 \subseteq B$。只要至少有一张在框内检出了文字，就拿不带语种偏见的 $M_c$ 当裁判，挑选与它交并比更高的一张作为这个框的参考：

$$
i^* = \arg\max_{i}\, \operatorname{IoU}(Q_i, M_c), \qquad
P^* = P_{i^*}\big|_B, \qquad
Q^* = Q_{i^*}
$$

其中 $P^*$ 是参考概率图，$Q^*$ 是对应的参考前景。若两张图在框内均未检出文字，则不做修正，直接采用 $M_T = M_c$——Hi-SAM 漏掉的非拉丁文字和特殊字体，正是在这里靠颜色补回来的。

**3. 按字色筛噪并逐块合并。** 当参考图在框内检出了文字，我们先剔除异色干扰，再把剩余区域拆成独立的连通块逐一决定去留（如图 4 所示）：

- **第一步（按字色去异色干扰，$M_c \to V$）：** 第 1 步的边缘环规则不挑颜色，框内不贴边的异色小图标仍可能留在 $M_c$ 里。既然 $P^*$ 已经在框内认出了部分真字，就拿这些高置信笔画（真字色）与框外低置信背景，在 CIELAB 空间分别聚出字色与底色中心，将 $M_c$ 里偏离字色的异色像素剔除并去噪，得到同色掩码 $V$。
- **第二步（拆成 8-连通块分流合并，$V \to M_T$）：** 将 $V$ 拆成独立的 8-连通块（大致对应单个字符或独立背景色斑），逐块与参考前景 $Q^*$ 对照：
  1. **参考图认得的字符块**（与 $Q^*$ 重叠足够）：用 $P^*$ 的软边缘裁切修边，削掉颜色聚类带进来的外圈毛边和粘连底色；
  2. **参考图漏掉的字符块**（未与 $Q^*$ 重叠，但不贴框边、且面积不超过已认出字符中位面积的 2 倍）：原样保留，补回参考图漏检的字；
  3. **贴框边或过大的未重叠块**：分别判为框边切入的伪影与非字大色斑，直接剔除。

最后把保留下来的块与参考前景 $Q^*$ 取并（补回个别因反光或渐变被颜色过滤漏掉的细笔画），即得该框的教师笔画掩码 $M_T \subseteq B$；各框拼回整图后交给下一阶段构造训练伪标签 $Y$。完整伪代码与全部冻结阈值见附录。

{{< media
src="assets/cc-merge-rule.svg"
caption="图 4：步骤 3 合并机理示意。① 输入框内原图、二值颜色掩码 M_c 与参考前景 Q*；② 第一步用 P* 在原图采样字色与底色中心踢掉异色星标，并将 V 拆为单字/色斑级 8-连通块；③ 第二步按 3 类规则逐块修边、兜底或剔除，再并回 Q* 得到最终教师掩码 M_T。"
>}}

<!-- TODO: box-extraction.svg 为初版暂用草图，版式、放大倍率与标注细节后续还需重新精修，非最终稿 -->
{{< media
src="assets/box-extraction.svg"
caption="图 5：第二阶段单个真实文字框内的颜色聚类、双参考图择优与连通块逐块合并示例（暂用初版，待细节精修）。"
>}}

### 阶段三：三值伪标签弱监督学习

前两阶段拼起来是一条高精度的文字笔画分割流水线。为了大幅降低在线推理延迟，我们用这条流水线给 8 万张图片造伪标签，再用这批伪标签训练了我们的 GlyphPeel 学生模型。

但流水线的输出不能原样当成二值标签去训，因为它会出两种错：定位漏框时，框外的真字会被误当成背景惩罚；个别框内底纹太复杂时，提取结果可能全空、涂满整框，或在复杂底纹上画出大片误报。直接把这些错标签喂给学生，反而会教坏模型。好在这两类错大多可以事先识别：识别出来的区域不给标签，而是标为第三类「忽略」（$255$），训练时不计入损失。令 $P_{\max} = \max(P_1, P_2)$，训练标签 $Y \in \{0, 1, 255\}^{H \times W}$ 按像素所在的区域构造（如图 6 所示）：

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

需要强调的是，两版 Hi-SAM 在框内均一片空白时不算冲突。这属于它们的漏检盲区，此时的 $M_T$ 完全由颜色聚类补回，正是学生超越 Hi-SAM 的核心增量，必须保留下来教给学生。

{{< media
src="assets/tristate-label-rule.svg"
caption="图 6：阶段三的三值伪标签 Y 构造规则示意。框外仅将两版 Hi-SAM 均无响应处标为背景 0，其余标为忽略 255；框内保留正常框（框 1）与 Hi-SAM 空白但颜色救回的盲区框（框 2），仅对过空、涂满或与检出参考图严重冲突的框（框 3）整框标为忽略 255。"
>}}

框和「忽略」类缺一不可。我们在消融实验中试过跳过文字框与忽略机制、直接拿两张 Hi-SAM 概率图取较大值当标签，训出的学生会把设计图里的色条和箭头一并学成文字，性能明显退化（见附录消融实验）。

### 阶段四：学生模型训练

训练数据就是上面这 8 万张带三值伪标签的图。它们是私有的通用领域图像，本身带有 Gemini 3.5 Flash 标注的文字框（与 Qwen3.5-2B-Box 的训练框同源），造标签时直接使用，免去重复推理；教师流水线在没有框的新图上运行时，包括实验中的全部测试集，一律由 Qwen3.5-2B-Box 出框。这批图在使用前与全部 8 个测试集做过近重复排查，没有发现重复图片（见附录）。

学生模型采用面向高分辨率精细分割的 BiRefNet-V2 [^zheng_birefnet_v2]：主版本 **GlyphPeel** 以 DINOv3-L 为骨干（总参数 0.3B），轻量版本 **GlyphPeel-Lite** 以 DINOv3-S+ 为骨干（总参数 35.4M）。两者均从对应的 DIS5K 权重初始化，只微调骨干的最后几层与全部解码器（可训练参数分别为 84.9M 与 16.2M）。训练时在原分辨率附近随机缩放并随机裁块（不足补零处同样标为忽略），配合温和的色彩抖动；全程不做翻转，因为镜像后的字不再是合法文字。在每个解码尺度 $l$ 上，仅对非忽略像素集合 $\mathcal{S} = \{u \mid Y(u) \neq 255\}$ 联合优化二元交叉熵（BCE）与软交并比（Soft IoU）：

$$
\mathcal{L} = \sum_{l} w_l \Big( \mathcal{L}_{\text{BCE}}^{\mathcal{S}}(z^{(l)}, Y) + \mathcal{L}_{\text{SoftIoU}}^{\mathcal{S}}(\sigma(z^{(l)}), Y) \Big)
$$

其中 $z^{(l)}$ 是第 $l$ 个尺度输出的 logits，$\sigma$ 是 sigmoid 函数；权重 $w_l$ 在最终的全分辨率输出上最高，其余中间尺度按统一系数衰减。

推理时只运行学生模型：把图像按原分辨率切成有重叠的窗口逐个预测，重叠处取平均。其余训练配置与推理设置见附录。

## 评测

### 测试集

领域里最常用的 TextSeg [^xu_textseg] 和 Total-Text [^chng_totaltext] 需要向作者申请使用许可，我们没有拿到，所以没有用。最后选了六个公开测试集，加上我们自己标注的 Crello 和自建的 MLD-TS（共 5,897 张测试图）：

| 测试集 | 图片数 | 图片 | 文字 | 标注 |
|---|---:|---|---|---|
| HierText [^long_hiertext] | 1,634 | 自然场景和文档照片，字小而密 | 以英文为主 | 笔画级，由 Hi-SAM 作者补标 [^ye_hisam] |
| WAS-R [^xie_was] | 3,000 | 海报、卡片、封面、logo、商品、招牌上的艺术字 | 以英文为主 | 笔画级 |
| TextLogo3K [^wang_textlogo3k] | 300 | 中文电影海报 | 中文 | 只标了中文标题 |
| ICDAR 2013 FST [^karatzas_icdar13] | 233 | 对焦拍摄的场景文字 | 以英文为主，少量德文 | 笔画级 |
| COCO-TS [^bonechi_cocots] | 100 | COCO 日常照片里的文字 | 以英文为主 | 笔画级，EAFormer 作者重标 [^yu_eaformer] |
| MLT-S [^bonechi_mlts] | 100 | ICDAR 2017 MLT [^nayef_mlt17] 场景照片 | 拉丁字母为主，另有少量韩文、阿拉伯文、日文、中文、孟加拉文 | 笔画级，EAFormer 作者重标 |
| Crello [^yamaguchi_canvasvae] | 300 | 模板设计图 | 几乎全是英文 | 由设计图层渲染，再经 AI 标两轮、人工标一轮校正和补标 |
| MLD-TS | 230 | 海报为主，另有广告、封面、传单等设计图 | 中文 110 张，日文、韩文、阿拉伯文、天城文各 30 张 | 笔画级，标全部文字；模型预标后，AI 标两轮，人工标三轮 |

- **HierText、WAS-R：** 用官方测试集的全部图片。
- **TextLogo3K：** 每张海报只标了中文标题，副标题、英文译名和日期都没标。所以只在标题框各边外扩 10% 的范围内计分。这个范围里如果有没标的英文或日期，模型把它们分出来会被算作错误，这是这个测试集的已知偏差。
- **ICDAR 2013 FST：** 来自 ICDAR 2013 Robust Reading Competition 的文字分割任务。分割标注里每个字符一种颜色，我们把所有非白色像素当作字；词框取自同一挑战的文字检测标注。它有两处标注习惯和别的测试集不同：个别图里整块 logo 被标成了字，空心涂鸦字的内部也被填满。这几张图像素恰好很多，对 fgIoU 的影响很大，所以 FST 上要结合每张图权重相同的 F-score 一起看（见下文指标）。
- **COCO-TS、MLT-S：** 原始标注是用弱监督自动生成的，比较粗。EAFormer 的作者人工重标了测试集，各公开了其中 100 张，我们只用这一部分。MLT-S 公开的部分缺 7 张原图，词框也没有放出；我们从 ICDAR 2017 MLT 官方补齐原图，并用它的词级标注作为词框（不计无法辨认的词）。
- **Crello：** CyberAgent 公开的模板设计数据集，每个设计都带完整的图层。我们按图层顺序重画每个设计，文字图层的字形作为初始真值，被上层元素挡住的部分扣掉；重画结果和官方预览图对不上的设计跳过。从 Crello 测试集随机抽了 300 张。渲染出来的真值有两个问题：做成图片或矢量图形的字（比如 logo）不在文字图层里；约三分之一的文字元素和预览图错开一个像素。所以我们在渲染结果上再标注一遍，两个 AI 各标一轮、人工标一轮，补上漏掉的字，并把笔画对齐到预览图。这个测试集几乎全是英文。
- **MLD-TS：** 我们自建的多语言设计图测试集，涵盖中文、日文、韩文、阿拉伯文和天城文。每张图都按笔画级标注，先由 GPT 6.1 Sol 和 GPT 6.2 Astra 各标一轮，再由三个人各标一轮，确保标注质量。

除了上述 8 个测试集，我们还为每个基准配齐了互不重叠的验证集（validation，共 1,524 张：HierText 150、WAS-R 300、TextLogo3K 300、ICDAR 2013 FST 官方训练集 229、COCO-TS 重标训练部分 100、MLT-S 重标训练部分 95、Crello 300、MLD-TS 50），并将全部 16 个划分（7,421 张图）整理为同一套数据格式。所有超参数、提示词、阈值与检查点均严格在这 8 个完整验证集上确定，测试集仅用于最终报告。

### 指标

- **fgIoU（主指标）：** 文字像素的交并比。每个测试集把所有图片的交集像素和并集像素分别加总再相除，和领域里通行的算法一致。我们用 ST-SAM [^wei_stsam] 作者放出的权重在 FST 上跑出 72.6，和它论文里的 72.62 一致。这种算法下大图的权重大。
- **F-score：** 领域里通行的第二个指标，是文字像素的精确率（precision）和召回率（recall）的调和平均。我们按 TexRNet [^xu_textseg] 官方代码的算法：每张图各算精确率和召回率，对所有图取平均，再合成 F-score。每张图的权重相同，和 fgIoU 互补。不同论文的 F-score 算法并不一致，这里统一用这一种，所有方法都由我们重新计算。
- **精确率、召回率：** F-score 的两个分量。精确率低，说明把背景和装饰抠了进来；召回率低，说明有字没抠出来。
- **漏词率：** 上面几个像素指标对整个词漏掉都不敏感。一张图里漏掉一个小词，丢的像素很少，几乎不扣分，但对用户来说就是一个词没抠出来。所以我们按词框统计：框内真值文字像素不少于 20 个的词才计入，模型分出的文字像素不到真值的 20%，就算漏掉。
- **不计分区域：** 有两类像素不参与计分：MLD-TS 和 Crello 里放大到原尺寸仍看不清、或拿不准是不是字的笔画（MLD-TS 230 张里 82 张有，平均占画面 0.18%；Crello 300 张里 10 张有），和 TextLogo3K 标题范围以外的区域。这些像素从真值和预测里都去掉，再算上面几个指标。
- **置信区间：** 按图片做 1,000 次配对自助抽样（paired bootstrap），所有方法用同一批抽样，报 95% 区间；两个方法之差的区间也用同一批抽样算。
- **速度：** 每张图的平均秒数。所有方法在同一张 RTX PRO 6000 Blackwell 上逐个单独跑；需要先找字的方法，时间里包括找字。

### 对比方法

主对比包含 8 个公开发布权重的端到端模型与最新闭源生成式旗舰 Gemini Nano Banana 3，在同样的测试集和规则下由我们统一重跑：

- **Hi-SAM [^ye_hisam]：** 选用官方专做像素级文字分割的 SAM-TS 系列在各设置下的最强权重——TextSeg、HierText、Total-Text 整图推理均取 ViT-H，HierText 滑窗推理取原论文精度最高的 ViT-L；更小骨干（ViT-B/L）及联合布局分析的多任务层次化 Hi-SAM 变体在原论文像素级分割上均严格弱于上述版本，故不重复列出。
- **ST-SAM [^wei_stsam]：** 作者只放出了 ViT-B 的权重，我们用 TextSeg 版。FST 上另加作者在 FST 训练集上训练的版本，作为见过这个领域的参照。
- **ConTextV [^zhang_context]：** ConText 论文中在四套英文场景文字集（HierText、TextSeg、Total-Text、SCUT-EnsText）联合训练的强化版本，基于视觉上下文学习统一做文字去除与文字分割。
- **UPOCR [^peng_upocr]：** 统一的像素级 OCR 模型，用它的文字分割任务，按滑窗推理。
- **SAM 3 [^carion_sam3]：** 用文字概念作提示词，提示词和置信度阈值都在验证集上选。
- **Gemini Nano Banana 3（黑白掩码）[^google_nb3]：** 最新闭源图像编辑旗舰，以 2K 分辨率与黑白掩码提示词在全部 8 个完整测试集（5,897 张图）上单路实测（内容安全或版权复述拦截未出图的样本按空掩码计）。

多模型组合（如将两个 Hi-SAM 版本的概率图逐像素取最大）与我们的教师流水线不混入主对比，而在后文的参照分析中单独讨论，以便考察蒸馏保真度以及精度与耗时的权衡。此外，我们在 8 个测试集各随机抽取 25 张构成的 200 张固定子集上，单独评测了包括 Gemini 和 GPT 的前沿生成式图像编辑旗舰，结果见附录。没有放出权重的方法，比如 WASNet [^xie_was]、EAFormer [^yu_eaformer] 和 TexRNet [^xu_textseg]（权重链接已失效），只在测试集划分和我们一致时，引用它们论文里的 fgIoU；F-score 各家算法不一致，不引用。这些引用值汇总在结果一节的「未放出权重方法的论文报告值」表中。

## 结果

### 八个全量测试集主对比

{{< media
src="assets/cross-domain-heatmap.svg"
caption="图 7：11 个端到端模型（8 个开源基线、闭源旗舰 Gemini Nano Banana 3 与本文双档位模型）在 8 个全量测试集（5,897 张图）上的跨领域性能热力矩阵与平均漏词率。颜色按各列与最优值的差距着色，越绿越接近该集最佳，越红差距越大；加粗下划线为该列最优值。"
>}}

{{< media
src="assets/pareto-frontier.html"
caption="图 8：8 个全量测试集上的帕累托前沿交互图，支持切换「fgIoU × 漏词率」与「fgIoU × 推理速度」双视图，并可按需叠加多模型集成与流水线参照。"
>}}

（文字分析待写）

| 方法 | HierText | WAS-R | TextLogo3K | FST | COCO-TS | MLT-S | Crello | MLD-TS | 平均 fgIoU | 平均 F | 平均漏词率 | 速度（秒/张） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemini Nano Banana 3（黑白掩码，闭源） | 67.2 | 84.9 | **85.5** | 74.5 | 55.2 | 80.4 | 91.4 | 81.2 | 77.6 | 85.0 | 6.2% | 22.1 |
| Hi-SAM-H（HierText） | 79.4 | 77.5 | 49.5 | 72.1 | **63.0** | 81.4 | 89.1 | 71.3 | 72.9 | 82.5 | 10.4% | 0.17 |
| UPOCR | 76.3 | 80.0 | 66.2 | 66.8 | 50.3 | 76.5 | 86.5 | 73.0 | 72.0 | 82.8 | 13.3% | 0.46 |
| ConTextV | 78.0 | 83.4 | 46.1 | 72.3 | 47.8 | 78.3 | 89.6 | 72.9 | 71.0 | 78.5 | 15.1% | 2.34 |
| Hi-SAM-H（TextSeg） | 52.1 | 84.6 | 80.7 | 71.1 | 54.0 | 79.0 | 81.3 | 62.6 | 70.7 | 79.6 | 36.2% | 0.17 |
| Hi-SAM-H（Total-Text） | 62.7 | 81.1 | 52.9 | 70.2 | 57.3 | 76.2 | 83.8 | 49.6 | 66.7 | 75.2 | 31.6% | 0.17 |
| ST-SAM-B（TextSeg） | 48.4 | 82.3 | 58.6 | 68.6 | 50.7 | 78.6 | 79.8 | 59.5 | 65.8 | 74.1 | 37.8% | **0.09** |
| Hi-SAM-L 滑窗（HierText） | **89.0** | 70.0 | 47.2 | 56.4 | 62.1 | 44.5 | 87.0 | 64.6 | 65.1 | 81.8 | 9.1% | 1.12 |
| SAM 3 | 19.8 | 56.0 | 55.1 | 49.1 | 27.3 | 55.9 | 52.0 | 40.2 | 44.4 | 58.6 | 39.0% | 0.32 |
| **GlyphPeel-Lite** | 82.7 | 80.4 | 80.4 | 71.5 | 58.8 | 83.1 | 90.4 | 83.9 | 78.9 | 86.4 | 6.3% | 0.10 |
| **GlyphPeel** | 85.8 | **85.5** | 83.0 | **74.7** | 61.1 | **83.4** | **93.9** | **88.5** | **82.0** | **88.4** | **5.0%** | 0.15 |

> 注：各列为对应完整测试集的 fgIoU。ST-SAM-B（IC13）在 FST 上为 72.6 fgIoU / 83.8 F / 3.8% 漏词率。Gemini Nano Banana 3（黑白掩码）以 2K 分辨率在全部 5,897 张图上单路实测（总费用 `$387.5`，均价 `$0.066`/张），其中 5,724 张正常出图、173 张（3.0%）因版权复述或安全策略被拦截并按空掩码计；即便仅在 5,724 张有效出图上计分，其 8 集均值为 78.8 fgIoU / 87.5 F / 3.0% 漏词率（HierText 73.5、WAS-R 85.2、MLD-TS 81.4），仍低于 35M 轻量版 GlyphPeel-Lite（78.9）并落后主版 GlyphPeel 3.2 分（全量口径 paired bootstrap 95% CI 为 `−4.36 [−5.99, −3.03]`）。开源模型速度为同一张 RTX PRO 6000 Blackwell 独占运行时在全部 8 个测试集上的 8 集等权平均耗时（三个 Hi-SAM-H 版本共用同一实测值；按全部 5,897 张图微平均计，GlyphPeel 为 0.11 秒/张，GlyphPeel-Lite 为 0.06 秒/张）。

### 多模型集成与教师流水线参照（8 个全量测试集）

（文字分析待写）

| 参照系统 | HierText | WAS-R | TextLogo3K | FST | COCO-TS | MLT-S | Crello | MLD-TS | 平均 fgIoU | 平均 F | 平均漏词率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 教师流水线 | 82.7 | 85.3 | 77.9 | 72.8 | 58.4 | 83.2 | 90.5 | 83.5 | 79.3 | 87.2 | 9.1% |
| Hi-SAM 两版取最大（多模型集成） | 80.9 | 84.1 | 81.2 | 71.7 | **61.4** | 81.5 | 83.7 | 74.1 | 77.3 | 86.5 | **4.8%** |
| *对比：GlyphPeel-Lite* | 82.7 | 80.4 | 80.4 | 71.5 | 58.8 | 83.1 | 90.4 | 83.9 | 78.9 | 86.4 | 6.3% |
| *对比：GlyphPeel* | **85.8** | **85.5** | **83.0** | **74.7** | 61.1 | **83.4** | **93.9** | **88.5** | **82.0** | **88.4** | 5.0% |

## 结论

（待写；局限性要点：当前主要残余误差集中在超粗笔画区域——全量测试集上最粗笔画 $8\text{–}64\text{ px}$ 召回率达 $94\%$，$64\text{–}128\text{ px}$ 为 $85\%$，$128\text{–}256\text{ px}$ 降至 $76\%$，$\ge 256\text{ px}$ 骤降至 $23\%$，主要源于 8 万张训练伪标签中几乎不含 $\ge 128\text{ px}$ 的超粗笔画样本。）

## 附录

### 阶段二至阶段四的细节

所有阶段二与阶段三的阈值均在验证集上一次选定，生成 8 万张训练伪标签与全部 8 个测试集上的教师流水线评测全程冻结不变；最终交付的学生模型 GlyphPeel 推理时不依赖以下任何规则或阈值。

**单框笔画提取伪代码（对应 `ours.py` 中的 `referee` + `skm2`）：**

```text
Input:  框内 CIELAB 裁剪图 X_B（大小 H_B × W_B），框外背景带像素 X_out，两张参考概率图 P_1, P_2
Output: 框内教师笔画掩码 M_T ⊆ B

# 颜色找全：框内颜色聚类
   对 X_B 做 K-means（K = 3）得颜色集合 {Ω_1, Ω_2, Ω_3}；
   取宽 b = max(1, min(2, ⌊H_B/4⌋, ⌊W_B/4⌋)) 的内边缘环 R ⊂ B，计算 a_c, r_c, e_c = r_c / a_c；
   选出 e_c < 0.6 的类别（均不满足时取 argmin e_c），合并并剔除面积 < 0.001 · min(H_B, W_B)^2 的连通噪点 → M_c

# 分割模型修准：选参考图
   Q_i = {u ∈ B | P_i(u) > 0.5}，有效候选 I = {i ∈ {1, 2} | |Q_i| / |B| ≥ 0.005}
   if I 为空:
       return M_T = M_c                         # 两张参考图均未检出，直接由颜色兜底
   i* = argmax_{i ∈ I} IoU(Q_i, M_c)，记 P* = P_{i*}|_B，Q* = Q_{i*}

# 分割模型修准：按字色筛噪并逐块合并
   若 |{u ∈ B | P*(u) > 0.7}| ≥ 10:
       在 CIELAB 空间分别用 K-means 聚出字色中心 T（K = 2，来自 P* > 0.7）
       与底色中心 B_c（K = 3，来自 X_out 及远离 Q* 5×5 膨胀区且 P* < 0.05 的像素）；
       V = Denoise({u ∈ M_c | min_{μ∈T} ||x(u)-μ||_2 < 0.8 · min_{μ∈B_c} ||x(u)-μ||_2})
   else:
       V = M_c
   将 V 拆分为 8-连通块 {C_j}：
       - 已认出块（|C_j ∩ Q*| / |C_j| ≥ 0.1）：按 P*(u) > 0.3 修边
       - 未认出块：剔除接触框边界的块，以及面积 > 2.0 × median(已认出块面积) 的大块，其余保留
   return M_T = (修边后的已认出块) ∪ (保留的未认出块) ∪ Q*
```

**三值伪标签规则与学生训练配置：**

| 模块 | 参数 / 规则 | 冻结取值 |
|---|---|---|
| 框外三值标签 | 可靠背景条件（其余像素标忽略 `255`） | $\max(P_1(u), P_2(u)) < 0.3$ |
| 框内不可信过滤 | 整框标忽略 `255`（多框重叠时忽略优先） | 框内前景占比 $< 1\%$ 或 $> 60\%$；或参考图检出 $\ge 1\%$ 且 $\max_i \operatorname{IoU}(M_T, Q_i) < 0.3$ |
| 学生模型架构 | 骨干、参数量与初始化 | 主版 **GlyphPeel**：BiRefNet-V2（DINOv3-L，0.3B 总参数，冻结前 18 层，84.9M 可训），DIS5K 初始化；轻量版 **GlyphPeel-Lite**：BiRefNet-V2-Lite（DINOv3-S+，35.4M 总参数，冻结前 8 层，16.2M 可训），lite-DIS5K 初始化 |
| 训练数据与增强 | 规模、裁块与色彩 | 80,000 张三值伪标签；对数均匀缩放 $0.5\times$–$1.25\times$、随机 $1024 \times 1024$ 裁块（补零处标 `255`）、轻度亮度/对比度/饱和度抖动、无翻转 |
| 训练图的文字框与去重 | 框的来源；与测试集的近重复排查 | 训练图使用自带的 Gemini 3.5 Flash 文字框；与全部 8 个测试集（5,897 张）逐图比对 DINOv2-base 特征余弦相似度与 64 位 dHash，相似度 $\ge 0.88$ 或哈希距离 $\le 4$ 的 275 对逐对人工查看，未发现重复 |
| 优化器与精度 | 批量、权重衰减与精度 | AdamW（weight decay $10^{-2}$，梯度裁剪 $1.0$），batch size $8$，`bf16` 混合精度 |
| 步数与学习率调度 | 差异化学习率与多尺度权重 | $24\text{k}$ 步（约 $2.4$ epochs，500 步 warmup + 余弦退火），解码器峰值学习率 $1 \times 10^{-4}$，解冻骨干层 $1 \times 10^{-5}$；全分辨率损失权重 $1.0$，3 个中间解码尺度 $0.5$；每 $2\text{k}$ 步在全部 8 个完整验证集（1,524 图）选定最佳检查点 |
| 硬件与训练耗时 | 单卡算力与实测墙钟时间 | 单卡 NVIDIA RTX PRO 6000 Blackwell（98 GB），主版约 $6.5$ 小时（稳态 $0.96\text{ s/step}$），Lite 版约 $3.2$ 小时（稳态 $0.47\text{ s/step}$） |
| 推理 | 原分辨率滑窗 | $1024 \times 1024$ 窗口，步长 $768$，重叠处取平均 |

### 单域微调与跨领域泛化

为剥离骨干架构影响，我们在相同 BiRefNet-V2（DINOv3-L）架构上对比了四种单域训练设置（均训 4,000 步、batch size 8，按各自验证集选检查点）：仅用单个公开真值集从头训练（DIS5K 起点），以及从 GlyphPeel 出发继续微调。仅在单域从头训时，模型在全部 8 个测试集上显著落后于零人工笔画标注的 GlyphPeel——HierText 从头训落后 `2.49 [1.72, 3.42]` fgIoU（连主场 HierText 也低 0.9 分），WAS-R 从头训更是暴跌 `9.17 [8.03, 10.49]` fgIoU，在多语言 MLD-TS 上漏词率飙升至 48.4%（GlyphPeel 为 5.8%）。在 GlyphPeel 上微调 WAS-R 虽能将域内分数拉高至 87.6，却引发明显灾难性遗忘（8 集均分降 `1.20 [0.81, 1.61]`、漏词率升 5.93 个百分点，MLD-TS 漏词率增至 18.6%）。与之对比，在 GlyphPeel 上轻度微调 HierText（第 1,000 步）既未发生跨领域遗忘，又在保持 8 集平均 fgIoU 持平（`+0.07 [−0.06, +0.21]`）的同时将平均漏词率显著再降 0.92 个百分点（`[0.67, 1.18]`，HierText 漏词率由 5.7% 降至 3.1%），说明 GlyphPeel 可作为高质量通用预训练底座进一步吸收域内精标。

| 方案（统一 BiRefNet-V2） | HierText | WAS-R | TextLogo3K | FST | COCO-TS | MLT-S | Crello | MLD-TS | 平均 fgIoU | 平均 F | 漏词率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GlyphPeel**（8 万伪标签） | 85.8 | 85.5 | 83.0 | 74.7 | 61.1 | **83.4** | 93.9 | 88.5 | **82.0** | 88.4 | 5.0% |
| 仅 HierText 从头训 | 84.9 | 83.1 | 77.2 | 73.0 | 59.2 | 81.7 | **94.0** | 82.8 | 79.5 | 87.1 | 5.6% |
| GlyphPeel + HierText 微调 | **86.0** | 85.8 | 82.9 | 74.7 | **61.2** | 83.0 | **94.0** | **88.8** | **82.0** | **88.5** | **4.1%** |
| 仅 WAS-R 从头训 | 77.6 | 87.3 | 65.4 | 72.9 | 43.9 | 75.1 | 92.9 | 67.4 | 72.8 | 78.3 | 23.3% |
| GlyphPeel + WAS-R 微调 | 82.8 | **87.6** | **83.6** | **74.8** | 57.6 | 81.6 | 93.9 | 84.5 | 80.8 | 86.8 | 10.9% |

### 消融实验

{{< media
src="assets/ablation-max2-mechanism.webp"
caption="图 9：跳过文字框与「忽略」类、直接拿两版 Hi-SAM 概率图取最大当伪标签时，学生模型在 Crello 设计图上将色块横条、几何图形、空心形状与矢量图标误判为文字（红），而我们的带框与忽略伪标签在相同 24k 步配方下完全避免这类误报。"
>}}

下表在统一 BiRefNet-V2 架构下拆解伪标签质量、数据规模与模型容量的影响。在相同 8 万张训练图与 24k 步（2.4 epochs）配方下，三值伪标签相比直接蒸馏两版 Hi-SAM 概率图取最大（无框、无忽略）显著提升 `2.15 [1.85, 2.49]` fgIoU、漏词率降低 1.0 个百分点，且增益全部来自像素查准率（`+2.73`，查全率持平）。在数据规模方面，严格对齐相同的 2.4 个 epoch（2 万张训 6k 步 vs 8 万张训 24k 步），数据从 2 万张扩至 8 万张带来稳定且显著的收益：8 集平均 fgIoU 由 81.3 升至 82.0（`+0.74 [+0.34, +1.05]`），平均漏词率由 5.8% 降至 5.0%（`−0.80 [−1.22, −0.41]` 个百分点），并在 8 个测试集中的 7 个上同步提升（WAS-R `+1.8`、COCO-TS `+1.6`、HierText `+1.4`、FST `+1.2`）。此外，BiRefNet-V2 的初始化权重严格按全部 8 个完整验证集选定 `DIS5K`（验证集 81.4，同配方下 `HRSOD` 为 81.0、`COD` 为 80.8），三者在全量测试集上均落在 81.2–82.0 之间（`HRSOD` 81.4、`COD` 81.2，差值不超过 0.8 fgIoU），说明结果对初始化不敏感且不依赖任何设计图预训练。

| 训练设置（BiRefNet-V2，统一 2.4 epochs） | HierText | WAS-R | TextLogo3K | FST | COCO-TS | MLT-S | Crello | MLD-TS | 平均 fgIoU | 平均 F | 漏词率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 万张 · 三值伪标签（6k 步） | 84.4 | 83.7 | **83.8** | 73.5 | 59.5 | 83.2 | 93.8 | 88.1 | 81.3 | 87.8 | 5.8% |
| 8 万张 · Hi-SAM 两版取最大（无框、无忽略，24k 步） | 83.3 | 83.1 | 81.8 | 74.2 | 60.4 | 82.7 | 90.8 | 82.3 | 79.8 | 87.0 | 6.0% |
| 8 万张 · 三值伪标签（**GlyphPeel-Lite**，35M，24k 步） | 82.7 | 80.4 | 80.4 | 71.5 | 58.8 | 83.1 | 90.4 | 83.9 | 78.9 | 86.4 | 6.3% |
| 8 万张 · 三值伪标签（**GlyphPeel**，0.3B，24k 步） | **85.8** | **85.5** | 83.0 | **74.7** | **61.1** | **83.4** | **93.9** | **88.5** | **82.0** | **88.4** | **5.0%** |

### 前沿生成式图像模型（200 张固定测试子集，8 集各 25 张）

我们在全部 8 个测试集各随机抽取 25 张构成的 200 张固定子集上，评测了当前主流闭源图像编辑旗舰（Nano Banana 系列均以 2K 分辨率调用）。主口径在全部 200 张图上统一计分，因内容安全或版权复述拦截（如 `RECITATION`）未能出图的样本按空掩码计；同时单独列出 Gemini Nano Banana 3 黑白掩码模式仅计 198 张有效图的成绩作为参照。相对 GlyphPeel 的 paired bootstrap 95% CI：GlyphPeel-Lite `−1.3 [−2.4, +0.1]`，Gemini Nano Banana 3 黑白掩码全量 `−2.5 [−4.3, +0.0]`（仅有效 198 张 `−2.3 [−4.1, +0.3]`），GPT-Image 2.6 Sunburst `−18.6 [−22.6, −15.3]`，Gemini Nano Banana 3 原生透明抠图 `−19.6 [−26.4, −12.4]`，Gemini Nano Banana 2.1 `−20.9 [−25.3, −16.8]`，GPT-Image 2.6 Flare `−43.2 [−47.5, −38.6]`。最新发布的 Gemini Nano Banana 3 在黑白掩码提示下跃升至 80.8 fgIoU，在艺术字标题（TextLogo3K 90.6 vs GlyphPeel 84.8）上表现突出；但整体仍落后单次前向的 GlyphPeel（83.6），尤其在密集小字上差距悬殊（HierText 71.1 vs 86.8），且单图耗时 24.3 秒（慢 160 倍）、单价约 `$0.067` 并存在内容拦截。至于其主打的原生透明抠图模式（`background="TRANSPARENT"`），实测反跌至 62.8 fgIoU——透明背景输出会强烈激活「贴纸/独立素材居中放大」先验，将孤立标题居中放大 2–3 倍并保留整圈粗描边，破坏逐像素坐标对齐。

| 模型 | 有效图 | HierText | WAS-R | TextLogo3K | FST | COCO-TS | MLT-S | Crello | MLD-TS | 平均 fgIoU | 平均 F | 漏词率 | 速度（秒/张） | 费用（$/张） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GlyphPeel** | 200 | **86.8** | **94.1** | 84.8 | **78.3** | **55.8** | 81.9 | **95.1** | **91.9** | **83.6** | **88.3** | 3.6% | 0.15 | 本地 |
| GlyphPeel-Lite | 200 | 83.5 | 91.8 | 85.1 | 73.9 | 54.4 | 84.1 | 94.1 | 91.4 | 82.3 | 86.9 | 5.2% | **0.10** | 本地 |
| Gemini Nano Banana 3（黑白掩码） | 198 | 71.1 | 91.6 | **90.6** | 77.1 | 50.9 | 84.7 | 91.7 | 88.5 | 80.8 | 87.0 | 2.4% | 24.3 | $0.067 |
| Gemini Nano Banana 3（黑白掩码，仅有效图） | 198 | 73.1 | 91.6 | **90.6** | 77.1 | 50.9 | **84.8** | 91.7 | 88.5 | 81.0 | 87.9 | **1.6%** | 24.3 | $0.067 |
| GPT-Image 2.6 Sunburst | 198 | 52.5 | 83.1 | 65.1 | 68.7 | 40.6 | 78.6 | 70.6 | 63.2 | 65.3 | 70.5 | 7.7% | 21.7 | $0.052 |
| Gemini Nano Banana 3（原生透明抠图） | 199 | 70.8 | 49.6 | 41.6 | 75.5 | 46.1 | 72.3 | 88.0 | 58.5 | 62.8 | 78.7 | 12.4% | 27.8 | $0.066 |
| Gemini Nano Banana 2.1 | 200 | 39.2 | 83.0 | 75.3 | 64.2 | 36.3 | 72.1 | 79.6 | 50.8 | 62.5 | 74.6 | 5.6% | 21.4 | $0.137 |
| GPT-Image 2.6 Flare | 197 | 23.6 | 52.0 | 66.0 | 34.9 | 32.4 | 31.0 | 47.9 | 35.1 | 40.4 | 49.6 | 25.4% | 7.5 | $0.052 |

### 全量基准标注审计

<!-- TODO: Fig - 公开测试集 GT 标注审计典型样例 -->

（文字分析待写）

| 测试集 | 图片数 | 空 GT | 整体移位警报 | 极低重合（IoU < 0.2） | GT 疑似漏标图占比 | GT 疑似多标图占比 | 漏标像素 / GT 像素 | 多标像素 / GT 像素 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLD-TS（自建） | 230 | 0 | 0 | 4 | 7.0% | 7.8% | 0.2% | 0.8% |
| Crello（精校后） | 300 | 0 | 0 | 2 | 4.7% | 1.7% | 0.5% | 0.8% |
| HierText | 1,634 | 0 | 0 | 5 | 9.7% | 2.8% | 0.5% | 0.3% |
| WAS-R | 3,000 | 0 | 3 | 30 | 21.9% | 8.0% | 2.4% | 0.7% |
| TextLogo3K | 300 | 1 | 1 | 12 | 32.0% | 13.3% | 1.5% | 2.8% |
| ICDAR 2013 FST | 233 | 0 | 0 | 4 | 5.6% | 34.8% | 1.5% | 9.8% |
| COCO-TS | 100 | 2 | 0 | 3 | 7.0% | 22.0% | 3.0% | 2.3% |
| MLT-S | 100 | 0 | 0 | 0 | 13.0% | 17.0% | 1.1% | 3.4% |

## References

[^bonechi_cocots]: **Bonechi, Simone, et al.** *COCO_TS Dataset: Pixel-level Annotations Based on Weak Supervision for Scene Text Segmentation*. 2019. *ICANN*, https://arxiv.org/abs/1904.00818.

[^bonechi_mlts]: **Bonechi, Simone, et al.** *Weak Supervision for Generating Pixel-Level Annotations in Scene Text Segmentation*. 2020. *Pattern Recognition Letters*, https://arxiv.org/abs/1911.09026.

[^canva_craft]: **Canva Research.** *Introducing Canva Craft*. 2026, https://www.canva.com/newsroom/news/canva-craft/.

[^carion_sam3]: **Carion, Nicolas, et al.** *SAM 3: Segment Anything with Concepts*. 2026. *ICLR*, https://proceedings.iclr.cc/paper_files/paper/2026/hash/e0982cbc81401df3430ee1ff780dc7a2-Abstract-Conference.html.

[^chakraborty_agunet]: **Chakraborty, Ritabrata, et al.** *A Lightweight Context-Driven Training-Free Network for Scene Text Segmentation and Recognition*. 2025. *ICDAR*, https://arxiv.org/abs/2503.15639.

[^chen_creatiparser]: **Chen, Weidong, et al.** *CreatiParser: Generative Image Parsing of Raster Graphic Designs into Editable Layers*. 2026. *arXiv*, https://arxiv.org/abs/2604.19632.

[^chen_textdiffuser]: **Chen, Jingye, et al.** *TextDiffuser: Diffusion Models as Text Painters*. 2023. *NeurIPS*, https://arxiv.org/abs/2305.10855.

[^chng_totaltext]: **Ch'ng, Chee Kheng, and Chee Seng Chan.** *Total-Text: A Comprehensive Dataset for Scene Text Detection and Recognition*. 2017. *ICDAR*, https://arxiv.org/abs/1710.10400.

[^dai_boxsup]: **Dai, Jifeng, et al.** *BoxSup: Exploiting Bounding Boxes to Supervise Convolutional Networks for Semantic Segmentation*. 2015. *ICCV*, https://arxiv.org/abs/1503.01640.

[^google_gemini35]: **Google DeepMind.** *Gemini 3.5: frontier intelligence with action*. 2026, https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-5/.

[^google_nb3]: **Google DeepMind.** *Nano Banana 3 brings precise creative control to your images*. 2026, https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/.

[^guan_tokenfd]: **Guan, Tongkun, et al.** *A Token-level Text Image Foundation Model for Document Understanding*. 2025. *ICCV*, https://arxiv.org/abs/2503.02304.

[^he_samtext]: **He, Haibin, et al.** *Scalable Mask Annotation for Video Text Spotting*. 2023. *arXiv*, https://arxiv.org/abs/2305.01443.

[^hu_diffmatte]: **Hu, Yihan, et al.** *Diffusion for Natural Image Matting*. 2024. *ECCV*, https://arxiv.org/abs/2312.05915.

[^hu_tadisr]: **Hu, Qiming, et al.** *Text-Aware Real-World Image Super-Resolution via Diffusion Model with Joint Segmentation Decoders*. 2025. *NeurIPS*, https://arxiv.org/abs/2506.04641.

[^huang_sdmatte]: **Huang, Longfei, et al.** *SDMatte: Grafting Diffusion Models for Interactive Matting*. 2025. *ICCV*, https://arxiv.org/abs/2508.00443.

[^ideogram_4]: **Ideogram.** *Ideogram 4.0*. 2026, https://ideogram.ai/models/4.0/.

[^ji_ddp]: **Ji, Yuanfeng, et al.** *DDP: Diffusion Model for Dense Visual Prediction*. 2023. *ICCV*, https://arxiv.org/abs/2303.17559.

[^jiang_controltext]: **Jiang, Bowen, et al.** *ControlText: Unlocking Controllable Fonts in Multilingual Text Rendering without Font Annotations*. 2025. *Findings of EMNLP*, https://arxiv.org/abs/2502.10999.

[^karatzas_icdar13]: **Karatzas, Dimosthenis, et al.** *ICDAR 2013 Robust Reading Competition*. 2013. *ICDAR*, https://rrc.cvc.uab.es/?ch=2.

[^khoreva_simple]: **Khoreva, Anna, et al.** *Simple Does It: Weakly Supervised Instance and Semantic Segmentation*. 2017. *CVPR*, https://arxiv.org/abs/1603.07485.

[^kim_textsdf]: **Kim, Ho Jun, and Hak Gu Kim.** *Leveraging Text Signed Distance Function Map for Boundary-Aware Guidance in Scene Text Segmentation*. 2025. *IEEE Access*, https://doi.org/10.1109/ACCESS.2025.3566045.

[^kirillov_sam]: **Kirillov, Alexander, et al.** *Segment Anything*. 2023. *ICCV*, https://arxiv.org/abs/2304.02643.

[^li_rpffnet]: **Li, Tian-Zuo, et al.** *Adaptive Scaling and Refined Pyramid Feature Fusion Network for Scene Text Segmentation*. 2024. *ICDAR*, https://doi.org/10.1007/978-3-031-70549-6_11.

[^liu_mots]: **Liu, Yang, et al.** *Multi-scenario Overlapping Text Segmentation with Depth Awareness*. 2025. *ICCV*, https://openaccess.thecvf.com/content/ICCV2025/html/Liu_Multi-scenario_Overlapping_Text_Segmentation_with_Depth_Awareness_ICCV_2025_paper.html.

[^long_hiertext]: **Long, Shangbang, et al.** *Towards End-to-End Unified Scene Text Detection and Layout Analysis*. 2022. *CVPR*, https://arxiv.org/abs/2203.15143.

[^mosi_moss]: **MOSI.AI.** *MOSS-Image Technical Report*. 2026. *arXiv*, https://arxiv.org/abs/2610.23374.

[^nayef_mlt17]: **Nayef, Nibal, et al.** *ICDAR2017 Robust Reading Challenge on Multi-Lingual Scene Text Detection and Script Identification – RRC-MLT*. 2017. *ICDAR*, https://rrc.cvc.uab.es/?ch=8.

[^peng_upocr]: **Peng, Dezhi, et al.** *UPOCR: Towards Unified Pixel-Level OCR Interface*. 2024. *ICML*, https://proceedings.mlr.press/v235/peng24e.html.

[^qu_igd]: **Qu, Yadong, et al.** *IGD: Instructional Graphic Design with Multimodal Layer Generation*. 2025. *ICCV*, https://openaccess.thecvf.com/content/ICCV2025/html/Qu_IGD_Instructional_Graphic_Design_with_Multimodal_Layer_Generation_ICCV_2025_paper.html.

[^qwen_3_5]: **Qwen Team.** *Qwen3.5: Towards Native Multimodal Agents*. 2026, https://qwen.ai/blog?id=qwen3.5.

[^ren_rendermatte]: **Ren, Zecheng, et al.** *RenderMatte: Exact-Alpha Rendering and Group-Relative Alignment for Image Matting*. 2026. *arXiv*, https://arxiv.org/abs/2608.08487.

[^reve_2]: **Reve.** *Reve 2.1*. 2026, https://app.reve.com/model.

[^rother_grabcut]: **Rother, Carsten, et al.** *"GrabCut": Interactive Foreground Extraction Using Iterated Graph Cuts*. 2004. *ACM Transactions on Graphics (SIGGRAPH)*, https://doi.org/10.1145/1015706.1015720.

[^shao_toesam]: **Shao, Qian, et al.** *Injecting Image Text Structure and Edge Priors into Segment Anything for Scene Text Segmentation*. 2026. *Image and Vision Computing*, https://doi.org/10.1016/j.imavis.2026.105987.

[^suzuki_layerd]: **Suzuki, Tomoyuki, et al.** *LayerD: Decomposing Raster Graphic Designs into Layers*. 2025. *ICCV*, https://arxiv.org/abs/2509.25134.

[^tang_tsal]: **Tang, Yifan, et al.** *Learning Attribute-aware Representations for Few-shot Scene Text Segmentation*. 2025. *arXiv*, https://arxiv.org/abs/2504.11164.

[^tian_boxinst]: **Tian, Zhi, et al.** *BoxInst: High-Performance Instance Segmentation with Box Annotations*. 2021. *CVPR*, https://arxiv.org/abs/2012.02310.

[^wang_mgnet]: **Wang, Chuan, et al.** *Semi-Supervised Pixel-Level Scene Text Segmentation by Mutually Guided Network*. 2021. *IEEE TIP*, https://ieeexplore.ieee.org/document/9541538.

[^wang_selfsup]: **Wang, Yibo, et al.** *Self-supervised Scene Text Segmentation with Object-centric Layered Representations Augmented by Text Regions*. 2022. *ACM MM*, https://arxiv.org/abs/2308.13178.

[^wang_textformer]: **Wang, Xiaocong, et al.** *TextFormer: Component-aware Text Segmentation with Transformer*. 2023. *ICME*, https://doi.org/10.1109/ICME55011.2023.00322.

[^wang_textlogo3k]: **Wang, Yizhi, et al.** *Aesthetic Text Logo Synthesis via Content-aware Layout Inferring*. 2022. *CVPR*, https://arxiv.org/abs/2204.02701.

[^wang_tmim]: **Wang, Zixiao, et al.** *Leveraging Text Localization for Scene Text Removal via Text-aware Masked Image Modeling*. 2024. *ECCV*, https://arxiv.org/abs/2409.13431.

[^wang_uniglyph]: **Wang, Yuanrui, et al.** *UniGlyph: Unified Segmentation-Conditioned Diffusion for Precise Visual Text Synthesis*. 2025. *ICCV*, https://arxiv.org/abs/2507.00992.

[^wei_stsam]: **Wei, Jin, et al.** *ST-SAM: Multimodal Scene Text Segmentation with Dense Visual and Sparse Textual Prompts via SAM*. 2026. *AAAI*, https://ojs.aaai.org/index.php/AAAI/article/view/38025.

[^xie_charsam]: **Xie, Enze, et al.** *Char-SAM: Turning Segment Anything Model into Scene Text Segmentation Annotator with Character-level Visual Prompts*. 2025. *ICASSP*, https://arxiv.org/abs/2412.19917.

[^xie_noisystudent]: **Xie, Qizhe, et al.** *Self-Training with Noisy Student Improves ImageNet Classification*. 2020. *CVPR*, https://arxiv.org/abs/1911.04252.

[^xie_was]: **Xie, Xudong, et al.** *WAS: Dataset and Methods for Artistic Text Segmentation*. 2024. *ECCV*, https://arxiv.org/abs/2408.00106.

[^xing_mdseg]: **Xing, Shicong, et al.** *MDSeg: Enhancing Text Segmentation via Detection-Guided Multi-Task Learning*. 2026. *ICIP*, https://doi.org/10.1109/ICIP61757.2026.11630248.

[^xu_bts]: **Xu, Xixi, et al.** *BTS: A Bi-Lingual Benchmark for Text Segmentation in the Wild*. 2022. *CVPR*, https://openaccess.thecvf.com/content/CVPR2022/html/Xu_BTS_A_Bi-Lingual_Benchmark_for_Text_Segmentation_in_the_Wild_CVPR_2022_paper.html.

[^xu_textseg]: **Xu, Xingqian, et al.** *Rethinking Text Segmentation: A Novel Dataset and A Text-Specific Refinement Approach*. 2021. *CVPR*, https://arxiv.org/abs/2011.14021.

[^yamaguchi_canvasvae]: **Yamaguchi, Kota.** *CanvasVAE: Learning to Generate Vector Graphic Documents*. 2021. *ICCV*, https://arxiv.org/abs/2108.01249.

[^yang_depthanything]: **Yang, Lihe, et al.** *Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data*. 2024. *CVPR*, https://arxiv.org/abs/2401.10891.

[^yang_glyphcontrol]: **Yang, Yukang, et al.** *GlyphControl: Glyph Conditional Control for Visual Text Generation*. 2023. *NeurIPS*, https://arxiv.org/abs/2305.18259.

[^ye_hisam]: **Ye, Maoyuan, et al.** *Hi-SAM: Marrying Segment Anything Model for Hierarchical Text Segmentation*. 2025. *IEEE TPAMI*, https://arxiv.org/abs/2401.17904.

[^yin_qwenlayered]: **Yin, Shengming, et al.** *Qwen-Image-Layered: Towards Inherent Editability via Layer Decomposition*. 2025. *arXiv*, https://arxiv.org/abs/2512.15603.

[^yu_eaformer]: **Yu, Haiyang, et al.** *EAFormer: Scene Text Segmentation with Edge-Aware Transformers*. 2024. *ECCV*, https://arxiv.org/abs/2407.17020.

[^yu_tft]: **Yu, Haiyang, et al.** *Scene Text Segmentation with Text-Focused Transformers*. 2023. *ACM MM*, https://dl.acm.org/doi/10.1145/3581783.3611755.

[^yun_redesign]: **Yun, Jooyeol, et al.** *ReDesign: Recovering Editable Design Structures from Images via Agentic Decomposition*. 2026. *ECCV*, https://arxiv.org/abs/2607.25565.

[^zdenek_otr]: **Zdenek, Jan, et al.** *OTR: Synthesizing Overlay Text Dataset for Text Removal*. 2025. *ACM MM*, https://arxiv.org/abs/2510.02787.

[^zhang_chsam]: **Zhang, Jing-Yao, et al.** *CHSAM: Efficient Scene Text Segmentation via SAM with Convolutional Adapters and Hierarchical Decoding*. 2025. *ICDAR*, https://link.springer.com/chapter/10.1007/978-3-032-04624-6_10.

[^zhang_context]: **Zhang, Fei, et al.** *ConText: Driving In-context Learning for Text Removal and Segmentation*. 2025. *ICML*, https://proceedings.mlr.press/v267/zhang25dg.html.

[^zhang_sam2text]: **Zhang, Jing-Yao, et al.** *SAM2Text: Towards Prompt-Free and Multi-Resolution Video Scene Text Segmentation*. 2026. *CVPR*, https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_SAM2Text_Towards_Prompt-Free_and_Multi-Resolution_Video_Scene_Text_Segmentation_CVPR_2026_paper.html.

[^zhao_utdesign]: **Zhao, Yiming, et al.** *UTDesign: A Unified Framework for Stylized Text Editing and Generation in Graphic Design Images*. 2025. *SIGGRAPH Asia*, https://arxiv.org/abs/2512.20479.

[^zheng_birefnet_v2]: **Zheng, Peng, et al.** *BiRefNet-V2: Rethinking Bilateral Reference for High-Resolution Dichotomous Image Segmentation*. 2026. *arXiv*, https://arxiv.org/abs/2611.11272.
