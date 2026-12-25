---
date: '2026-12-25T18:11:33+08:00'
title: 'GlyphPeel: State of the Art in Pixel-Level Text Segmentation'
author:
  - Elliot Shichao Song
summary: 'GlyphPeel beats every open-source text segmentation model and Gemini Nano Banana 3, averaging 82.0 foreground IoU over eight test sets.'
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

Pixel-level text segmentation labels every pixel that belongs to a text stroke as foreground and leaves out the background between characters and in the gaps between strokes. Many applications build on it. In translation, localization and text removal, a pixel-level stroke mask is better than a word box at erasing the writing while preserving the pattern and texture between the strokes [^xu_textseg] [^yu_eaformer] [^zhang_context]. Editing a graphic design starts by peeling the text off cleanly into its own layer, so that it can be recolored, set in another font or laid out again [^xie_was]. Text-to-image models that hand the text to a parametric renderer and let the diffusion model draw everything else [^yang_glyphcontrol] [^chen_textdiffuser] [^qu_igd] also need pixel-level text layers at scale as supervision. All of these require pixel-accurate edges and complete recall: a single small word that is missed remains as a conspicuous leftover in the background once the text is peeled off.

None of the three existing families of methods, however, works across domains and languages. Specialist text segmentation models are mostly trained only on English scene-text sets; on other languages, artistic text or graphic designs they tend to miss whole stretches of text, and their edges degrade. Open-vocabulary segmentation models and diffusion matting models know nothing about strokes: the former often blur a whole word into one blob, the latter fail to pick up small characters. Frontier generative image-editing models can draw a mask when prompted, but their masks drift on dense small text, each image takes tens of seconds and is billed per call, and content moderation blocks some requests. What is missing for training a specialist model that works in every domain and language is annotation: tracing strokes pixel by pixel is very expensive, and the public training sets are small and heavily skewed toward English scene text.

Stroke annotation is expensive, but text boxes are cheap. Data pipelines for image generation and vision-language models already produce accurate text boxes in bulk, because text rendering and layout control are trained on them. More importantly, once the text is boxed, two cheap and complementary cues are available inside the box. Color clustering does not depend on language, font or style and almost never drops a whole word, but it lets in textures and decorations of the same color. A pretrained segmentation model knows glyph shapes and gives clean edges, but it misses text outside its training domain and, outside the boxes, often takes color blocks and icons for text.

Building on this observation, we propose **GlyphPeel**. Text boxes, in-box color clustering and pretrained segmentation models automatically produce tri-state pseudo-labels with an "ignore" class, with no new human stroke annotation; BiRefNet-V2 [^zheng_birefnet_v2], a high-resolution segmentation architecture, is then trained on these pseudo-labels under weak supervision and becomes a text segmentation model that works across domains. Our main contributions are:

- **A transcription-free pipeline for weakly supervised stroke pseudo-labels, <https://github.com/Ki-Seki/glyphpeel>.** Given text boxes alone, it merges color clustering with pretrained segmentation models inside each box and uses the "ignore" class to isolate text missed outside the boxes and noise inside them, turning ordinary images of any domain and language into high-recall, low-noise pixel-level supervision at scale.
- **A general, cross-domain pixel-level text segmentation model, [GlyphPeel](https://huggingface.co/collections/Ki-Seki/glyphpeel).** Trained only on the weak supervision of 80,000 images, GlyphPeel averages 82.0 fgIoU with a 5.0% word miss rate over eight full test sets. On both it beats every open-source model, the multi-model teacher pipeline and the general-purpose closed-source models (the stronger one, Gemini Nano Banana 3, reaches 77.6 fgIoU at 22.1 s per image), and it takes only 0.15 s per image. The lightweight GlyphPeel-Lite, with 35M parameters, still reaches 78.9.
- **An open multilingual benchmark with a unified evaluation suite, [Union-TS](https://huggingface.co/datasets/Ki-Seki/Union-TS).** We bring eight test sets and their validation sets (7,421 images in total) into one data format and one scoring protocol; build MLD-TS, a finely annotated benchmark of multilingual designs in five scripts (Chinese, Japanese, Korean, Arabic and Devanagari); add pixel-aligned stroke annotation to the Crello [^yamaguchi_canvasvae] templates; and release the evaluation code together with the data and annotations that can be redistributed.

## Method

Given an input image $I \in \mathbb{R}^{H \times W \times 3}$ of resolution $H \times W$, pixel-level text segmentation learns a per-pixel mapping $f_\theta : I \longrightarrow \hat{M} \in \{0, 1\}^{H \times W}$, where $\hat{M}(u) = 1$ means that pixel $u$ belongs to a text stroke and $\hat{M}(u) = 0$ that it is background, a gap between characters or a gap between strokes.

Answering "which pixels are text" directly is hard, but the question splits into two much easier ones: where is the text, and, once it is boxed, which pixels inside the box are text. GlyphPeel is trained along this line in four stages (Figure 2). Stage 1 finds the set $\mathcal{B}$ of all text boxes of the image with a locator. Stage 2 extracts the strokes inside each box $B \in \mathcal{B}$, giving the teacher mask $M_T$. Stage 3 turns $M_T$ into the tri-state pseudo-label $Y$ with an "ignore" class. Stage 4 learns from $Y$ under weak supervision and yields the student $f_\theta$, which is GlyphPeel. The first two stages form a teacher pipeline that can be used on its own; the last two distill it into the student.

{{< media
src="assets/method-overview.svg"
caption="Figure 2: Overview of GlyphPeel. The two rule-based modules in the lower half are detailed in Figures 4 and 5, and the Stage 3 rule in Figure 6."
>}}

### Stage 1: Text Box Localization

Boxing the text first has two direct benefits. Inside a box there is usually only the text and its background, so segmentation reduces to a local foreground–background separation. And the color blocks, arrows and decorative icons outside the boxes, which are the likeliest sources of false positives, are kept out from the start.

Text boxes are far cheaper to obtain than pixel-level strokes. Off-the-shelf OCR models combined with vision-language models (VLMs) already box all text regions reliably and accurately on multilingual images with complex layouts, as the boxes of Stage 1 in Figure 2 show. We labeled the text boxes of about 200,000 images automatically with HunyuanOCR-1.5 [^li_hunyuanocr] and Gemini together and fine-tuned Qwen3.5-2B [^qwen_3_5] on them, which gives a lightweight model dedicated to localization, Qwen3.5-2B-Box: it takes the whole image and outputs the coordinates of all text regions. It outperforms many larger VLMs and has very low latency (Figure 3).

{{< media
src="assets/box-locator-scatter.svg"
caption="Figure 3: Box-region mIoU and median latency per image of 13 text locators."
>}}

### Stage 2: In-Box Stroke Extraction

With the boxes in hand, the remaining question is which pixels inside a box belong to text. As noted above, two readily available, complementary cues can be used:

- **Color.** To be seen, text must differ from its background in color, whatever the language, font or style; and text is far less likely to appear in the padding along a box's border than in its center. Color clustering inside a box almost never drops a whole word, but it cannot read: underlines, small icons and patterns of the same color inside the box easily come along.
- **Pretrained segmentation models.** They know glyph structure and cut clean edges, but miss whole stretches of text outside their training domain. We use two Hi-SAM [^ye_hisam] models that complement each other in training domain and inference scale: Hi-SAM-L, trained on HierText [^long_hiertext] and run with a sliding window, is good at dense small text; Hi-SAM-H, trained on TextSeg and run on the whole image, is good at large artistic text.

We therefore let the two share the work inside each box, in two steps. In-box color clustering first finds all the text and gives the color mask $M_c$. Reference-guided merging then takes the edges from the pretrained model for the text it recognizes and keeps, by color, the text it does not, giving the teacher mask $M_T$ of the box. The lower half of Figure 2 shows two examples. In box A neither Hi-SAM responds to the character 茶 ("tea"), and color clustering recovers it. In box B the title has a drop shadow that color clustering also takes in, and the reference removes it.

#### In-Box Color Clustering

Let $B$ be the set of pixels of one text box and $R \subset B$ its border ring, the band of width $b$ pixels along the inside of the box boundary. The crop of the box is converted to the perceptually uniform CIELAB color space and clustered with $K$-means, which partitions $B$ into disjoint color sets $\{\Omega_1, \dots, \Omega_K\}$. Which clusters are text is decided by the positional regularity above. For each cluster $c \in \{1, \dots, K\}$ we compute its share of the box area $a_c$, its share of the ring's pixels $r_c$, and their ratio, the border enrichment ratio $e_c$:

$$
a_c = \frac{|\Omega_c|}{|B|}, \qquad
r_c = \frac{|\Omega_c \cap R|}{|R|}, \qquad
e_c = \frac{r_c}{a_c}
$$

A color spread evenly over the box has $e_c \approx 1$. The background touches the border and is strongly enriched on the ring ($e_c > 1$), whereas text strokes sit in the center of the box and are markedly sparse on the ring ($e_c \ll 1$). This selects the set of text clusters $\mathcal{C}_{\text{text}}$; their union, with tiny isolated specks removed, is the color mask $M_c$ (Figure 4):

$$
\mathcal{C}_{\text{text}} =
\begin{cases}
\{\, c \mid e_c < \rho \,\}, & \text{if } \exists\, c,\; e_c < \rho, \\[4pt]
\{\, \arg\min_{c}\, e_c \,\}, & \text{otherwise},
\end{cases}
\qquad
M_c = \operatorname{Denoise}\!\left(\bigcup_{c \in \mathcal{C}_{\text{text}}} \Omega_c\right)
$$

The rule relies on position alone and assumes nothing about whether the text is darker or lighter than its background, so it applies equally to dark text, reversed-out text and colored artistic text.

{{< media
src="assets/stage2-clustering.svg"
caption="Figure 4: The border-ring rule of in-box color clustering on box A, the In-box color clustering module in the lower half of Figure 2."
width="504px"
>}}

#### Reference-Guided Merging

Each of the two Hi-SAM models gives a text probability map of the whole image, $P_1, P_2 \in [0, 1]^{H \times W}$; binarized, their foregrounds inside box $B$ are $Q_1, Q_2 \subseteq B$. Each model has text it is good at, so a box takes only one of them as its reference. The color mask $M_c$, which has no language bias, acts as the referee, and the map with the higher IoU with it is chosen:

$$
Q^* = \arg\max_{Q \in \{Q_1,\, Q_2\}} \operatorname{IoU}(Q, M_c)
$$

If neither model detects text in the box, nothing is corrected and $M_T = M_c$ is used as it is: this is where color recovers the non-Latin scripts and unusual fonts that Hi-SAM misses.

When the reference does detect text in the box, $M_c$ and the reference foreground $Q^*$ are each right in part: $M_c$ finds all the text but carries ragged edges, background stuck to the strokes and the decorations inside the box; $Q^*$ has clean edges but may miss characters. The two are merged character by character: where the reference recognizes text, the reference decides, and the characters it misses are filled in from color:

$$
M_T = Q^* \,\cup\, \operatorname{Keep}(M_c;\, Q^*)
$$

Here $\operatorname{Keep}(M_c; Q^*)$ is the set of 8-connected components of $M_c$ (each roughly a character or a separate patch of color) that the reference did not recognize but that do look like characters: their color matches the text the reference recognized, they do not touch the box border, and their size is comparable to that of the recognized characters. Figure 5 walks through the process on box C. Pasting the $M_T$ of all boxes back into the image gives the output of the teacher pipeline. The treatment of edges, the exact criteria and the pseudocode are in [Appendix A](#a-stroke-extraction-details), Algorithm 1.

{{< media
src="assets/stage2-merging.svg"
caption="Figure 5: Reference-guided merging on box C, the Reference-guided merging module in the lower half of Figure 2. Red marks the separator dot removed by the color filter; orange circles mark the dots the reference missed, kept as they are."
width="504px"
>}}

### Stage 3: Tri-State Pseudo-Labeling

Together, the first two stages are an accurate pipeline for segmenting text strokes. To cut the latency of online inference, we label 80,000 images with this pipeline and train the GlyphPeel student on the pseudo-labels. The student is not only faster: it also segments more accurately than the teacher pipeline and misses fewer words (see [Ablation Study](#ablation-study)).

The output of the pipeline, however, cannot serve as a binary label as it is, because it makes two kinds of errors. When the locator misses a box, real text outside the boxes is penalized as background. And when the texture inside a box is too complex, the extraction may come out empty, flood the whole box, or mark large false positives on the texture. Fed these wrong labels directly, the student would learn to treat real text as background. Fortunately, most errors of both kinds can be identified in advance: such regions are not labeled as text or background but assigned to a third class, "ignore" ($255$), which is excluded from the loss. With $P_{\max} = \max(P_1, P_2)$, the training label $Y \in \{0, 1, 255\}^{H \times W}$ is built from the region a pixel lies in (Figure 6):

$$
Y(u) =
\begin{cases}
\mathbb{1}[u \in M_T], & u \text{ in a trusted box}, \\[3pt]
255, & u \text{ in an untrusted box}, \\[3pt]
0, & u \text{ outside all boxes and } P_{\max}(u) < \tau_{\text{bg}}, \\[3pt]
255, & u \text{ outside all boxes and } P_{\max}(u) \ge \tau_{\text{bg}}.
\end{cases}
$$

- **Outside the boxes.** Only pixels to which neither Hi-SAM responds are labeled as reliable background. A region outside the boxes to which Hi-SAM responds may be real text that the locator missed or a graphic that Hi-SAM mistook for text; we do not decide either way.
- **Inside the boxes.** The teacher mask $M_T$ is checked box by box. Two kinds of boxes are untrusted and labeled ignore as a whole: boxes whose extraction is almost empty or almost fills the box, and boxes in which at least one Hi-SAM detects text while the IoU of $M_T$ with both $Q_1$ and $Q_2$ is low, which means that color clustering flooded a complex texture and conflicts badly with the references. All other boxes are trusted, and their pixels are labeled text or background as $M_T$ says.

Note that a box in which both Hi-SAM maps are blank is not a conflict. There $M_T$ comes entirely from color clustering and covers exactly the non-Latin scripts and unusual fonts that Hi-SAM cannot recognize; it must be kept and taught to the student, which would otherwise miss this text too.

{{< media
src="assets/tristate-label-rule.svg"
caption="Figure 6: The per-pixel rule that builds the tri-state pseudo-labels in Stage 3, the Tri-state labeling module of Figure 2."
>}}

The pipeline and the "ignore" class each do their part. If the whole pipeline is skipped and the pixel-wise maximum of the two Hi-SAM probability maps is used as the label, the student segments clearly less accurately; if the pipeline is kept and only the "ignore" class is dropped, the student misses more words (see [Ablation Study](#ablation-study)).

### Stage 4: Weakly Supervised Learning

The training data are the 80,000 images with tri-state pseudo-labels described above, private images of general domains. Before use they were checked for near-duplicates against all eight test sets, and no duplicate images were found (see [Appendix B](#b-training-details)).

The student is BiRefNet-V2 [^zheng_birefnet_v2], an architecture for fine segmentation at high resolution. The main model, **GlyphPeel**, uses a DINOv3-L backbone (0.3B parameters in total); the lightweight model, **GlyphPeel-Lite**, uses DINOv3-S+ (35.4M in total). Both are initialized from the pretrained weights released by the BiRefNet-V2 authors, and only the last layers of the backbone and the whole decoder are fine-tuned. Training images are randomly rescaled around their original resolution and randomly cropped (zero-padded areas are also labeled ignore), with mild color jitter. At every decoder scale $l$, binary cross-entropy (BCE) and soft IoU are optimized jointly over the non-ignored pixels $\mathcal{S} = \{u \mid Y(u) \neq 255\}$ only:

$$
\mathcal{L} = \sum_{l} w_l \Big( \mathcal{L}_{\text{BCE}}^{\mathcal{S}}(z^{(l)}, Y) + \mathcal{L}_{\text{SoftIoU}}^{\mathcal{S}}(\sigma(z^{(l)}), Y) \Big)
$$

where $z^{(l)}$ are the logits output at scale $l$ and $\sigma$ is the sigmoid function; the weight $w_l$ is largest on the final full-resolution output, and the intermediate scales are down-weighted by one common factor.

At inference, the image is cut at its original resolution into overlapping 1024×1024 windows that are predicted one by one, and overlaps are averaged. Further training and inference settings are in [Appendix B](#b-training-details).

## Evaluation

### Datasets

We use six public test sets plus Crello, which we annotated ourselves, and MLD-TS, which we built (5,897 test images in total), and give each test set a disjoint validation set (1,524 images in total):

| Dataset | Test/val | Images | Text | Annotation |
|---|---:|---|---|---|
| HierText [^long_hiertext] | 1,634/150 | Photos of natural scenes and documents, small dense text | Mostly English | Stroke level, added by the Hi-SAM authors [^ye_hisam] |
| WAS-R [^xie_was] | 3,000/300 | Artistic text on posters, cards, covers, logos, products and signs | Mostly English | Stroke level |
| TextLogo3K [^wang_textlogo3k] | 300/300 | Chinese movie posters | Chinese | Only the Chinese title is annotated |
| ICDAR 2013 FST [^karatzas_icdar13] | 233/229 | Focused scene text | Mostly English, some German | Stroke level |
| COCO-TS [^bonechi_cocots] | 100/100 | Text in everyday COCO photos | Mostly English | Stroke level, re-annotated by the EAFormer authors [^yu_eaformer] |
| MLT-S [^bonechi_mlts] | 100/95 | Scene photos of ICDAR 2017 MLT [^nayef_mlt17] | Mostly Latin scripts, some Korean, Arabic, Japanese, Chinese and Bangla | Stroke level, re-annotated by the EAFormer authors |
| Crello [^yamaguchi_canvasvae] | 300/300 | Template designs | Almost all English | Rendered from the design layers, then corrected and completed in two AI rounds and one human round |
| MLD-TS | 230/50 | Mostly posters, plus ads, covers, flyers and other designs | Chinese 110; Japanese, Korean, Arabic and Devanagari 30 each | Stroke level, all text annotated; model pre-labels, then two AI rounds and three human rounds |

All 16 splits (7,421 images) are brought into one data format. Every hyperparameter, prompt, threshold and checkpoint is chosen strictly on the eight full validation sets; the test sets are used for the final report only. The scores on two test sets must be read with their annotation in mind. TextLogo3K annotates only the Chinese title of each poster, so we score only inside the title boxes, each extended by 10% on every side. ICDAR 2013 FST differs from the other sets in two annotation conventions: in a few images a whole logo is annotated as text, and the inside of hollow graffiti letters is filled in. These images happen to be large and weigh heavily on fgIoU, so on FST fgIoU should be read together with the F-score, in which every image counts equally. Processing details of each dataset, the sources of the validation sets and an annotation audit of the test sets are in [Appendix C](#c-evaluation-details) and [Appendix D](#d-annotation-audit).

### Metrics

The main metric is fgIoU, the intersection over union of text pixels: for each test set the intersection pixels and the union pixels are summed over all images and then divided, as is common in the field; large images weigh more under this definition. The second metric, equally common, is the F-score, the harmonic mean of the precision and recall of text pixels. We follow the official code of TexRNet [^xu_textseg]: precision and recall are computed per image, averaged over all images and then combined into the F-score, so every image counts equally, which complements fgIoU. Low precision means that background and decorations were taken in; low recall means that text was left out.

These pixel metrics are insensitive to whole missed words: a small word missed in an image costs few pixels and hardly lowers the score, yet for the user a word has not been extracted. We therefore also report a word miss rate over the word boxes: a word is counted only if its box contains at least 20 ground-truth text pixels, and it counts as missed if the model segments fewer than 20% of them. All metrics come with 95% confidence intervals from a paired bootstrap over images. The regions that are not scored and the remaining details are in [Appendix C](#c-evaluation-details).

### Baselines

The main comparison covers nine end-to-end models with public weights and two closed-source generative flagships, all rerun by us on the same test sets under the same rules. Among the models with public weights, Hi-SAM [^ye_hisam] (four versions by training set and inference mode), ST-SAM [^wei_stsam], ConTextV [^zhang_context] and UPOCR [^peng_upocr] are text specialists, while SAM 3 [^carion_sam3] and WeVisOne-VL [^liang_wevisone] are generalists that segment from a text prompt. For the closed-source models, we first screened several frontier generative image-editing models on a fixed subset of 200 images (results in [Appendix E](#e-closed-source-model-screening)) and then ran the two strongest, Gemini Nano Banana 3 [^google_nb3] and GPT-Image 2.6 Sunburst [^openai_gpt_image], on the full test sets. Two multi-model systems serve as further references: the pixel-wise maximum of the probability maps of two Hi-SAM versions, and our teacher pipeline. Prompts and thresholds that need choosing are chosen on the validation sets; the weights and inference settings of each model are in [Appendix C](#c-evaluation-details).

For methods without released weights, such as WASNet [^xie_was], EAFormer [^yu_eaformer] and TexRNet [^xu_textseg] (whose weight link is dead), we only quote the numbers from their papers; the selection rules and the values are in [Reported Results](#reported-results).

## Results

### Main Results

{{< media
src="assets/pareto-frontier.html"
caption="Figure 7: Results of 13 end-to-end models, the teacher pipeline and the Hi-SAM ensemble. The best is in a solid box and the second best is in a dashed box."
height="700px"
>}}

GlyphPeel averages 82.0 fgIoU and a 5.0% word miss rate over the eight test sets, both the best among all end-to-end models (Figure 7). It ranks first on five test sets; the other three are each led by a different model, and GlyphPeel trails them by 1.9 to 3.3 points. Against the strongest open-source model, Hi-SAM-H (HierText), GlyphPeel is 9.1 points higher in mean fgIoU (95% confidence interval 7.7–10.4) and lowers the miss rate from 10.4% to 5.0%. Against the strongest closed-source model, Gemini Nano Banana 3, it is 4.4 points higher (3.0–5.9). The latter takes 22 s and costs about USD 0.066 per image and returns nothing for 2.9% of the images because of content moderation; even scored only on the 5,724 images it did answer, its mean fgIoU is only 78.8. The lightweight GlyphPeel-Lite has only 35M parameters and averages 78.9 fgIoU, also above every end-to-end model it is compared with.

The compared models depend heavily on their training domains, and each fails clearly on at least one test set: Hi-SAM-H (HierText) reaches only 49.5 on the Chinese posters of TextLogo3K, Hi-SAM-H (TextSeg) only 52.1 on the dense small text of HierText, and Hi-SAM-L with sliding windows is the best on HierText (89.0) but reaches only 44.5 on MLT-S. Nano Banana 3 comes close to GlyphPeel on artistic text and designs but trails by 18.5 points on the small text of HierText. GlyphPeel's lowest score is 61.1 on COCO-TS, a set on which no model exceeds 63.0; its largest lead is on the multilingual designs of MLD-TS (88.5, against 73.0 for UPOCR, the best open-source model on this set). On FST, GlyphPeel (74.7), which was not trained on the FST training set, is also above the ST-SAM version that its authors trained on it (72.6).

The two generalists, SAM 3 and WeVisOne-VL-4B, average only 44.4 and 42.6 fgIoU: segmenting from a concept prompt or a one-sentence description cannot yet replace a dedicated stroke segmentation model. As for speed (the time view of Figure 7), GlyphPeel takes 0.15 s per image and GlyphPeel-Lite 0.10 s. Among the compared models only ST-SAM-B is faster (0.09 s, 65.8 mean fgIoU); every other end-to-end baseline is worse than GlyphPeel in accuracy, miss rate and time alike.

### Reported Results

The table below lists methods that have no usable released weights and therefore could not be rerun by us. The numbers are taken directly from the original papers, and only for the three sets whose test split is the same as ours (the official test sets of HierText, WAS-R and ICDAR 2013 FST). All these methods are trained with full supervision on the training set of the respective dataset, whereas the training of GlyphPeel does not directly use the training set of any benchmark.

On all three test sets GlyphPeel is above the best result reported in the table.

| Method | Supervision | HierText | WAS-R | FST |
|---|---|---:|---:|---:|
| TexRNet [^xu_textseg] | In-domain, full | 70.8† | 77.2‡ | 73.4 |
| TextFormer [^wang_textformer] | In-domain, full | – | – | 72.3 |
| TFT [^yu_tft] | In-domain, full | – | 80.1‡ | 72.7 |
| DDP [^ji_ddp] | In-domain, full | – | 81.1‡ | – |
| EAFormer [^yu_eaformer] | In-domain, full | – | – | 72.6 |
| WASNet [^xie_was] | In-domain, full | – | 82.1 | – |
| WASNet (pretrained on WAS-S) [^xie_was] | In-domain, full, plus pretraining on synthetic data | – | 84.2 | – |
| *GlyphPeel-Lite (ours)* | No benchmark training set used directly | 82.6 | 80.4 | 71.5 |
| *GlyphPeel (ours)* | No benchmark training set used directly | 85.8 | 85.5 | 74.7 |

† Reproduced by the Hi-SAM authors with the shorter input side at 2048 (55.5 at 1024); ‡ retrained on WAS-R by the WAS authors with the official code.

### Ablation Study

The Ensemble & pipeline group of Figure 7 is the coarsest ablation: without distillation, the teacher pipeline remains; without the pipeline as well, what remains is the ensemble that takes the pixel-wise maximum of the two Hi-SAM probability maps. This ensemble's miss rate is 4.8%, not significantly different from GlyphPeel's 5.0%: a word counts as found as soon as either model recognizes it. The price is many extra pixels that are not text: its mean fgIoU is only 77.3, on a par with Nano Banana 3 (77.6). The teacher pipeline is more accurate per pixel, with a mean fgIoU of 79.3, but its miss rate is 9.1%. Both are below GlyphPeel in fgIoU, and they take 1.29 s and 1.85 s per image, respectively, against 0.15 s for GlyphPeel.

If the whole pipeline is skipped and the output of the ensemble is used directly as pseudo-labels, the resulting student is 2.2 points below GlyphPeel in mean fgIoU (95% confidence interval 1.84–2.50), and the whole gap comes from pixel precision. Figure 8 breaks this gap down in the order of the method: each row adds one component to the row above; a hollow dot is the score of the pseudo-labels themselves on the test sets, a solid dot the score of the student trained on them.

{{< media
src="assets/ablation-steps.html"
caption="Figure 8: Ablation of the pseudo-label pipeline, averaged over the eight test sets. Each row adds one step."
height="262px"
>}}

**Text boxes (Stage 1).** Keeping only the part of the ensemble's output that lies inside the text boxes brings no gain by itself: text the locator did not box disappears from the labels, the student's miss rate rises from 6.0% to 7.7%, and fgIoU does not improve. The boxes pay off in Stage 2: only with boxes can one decide, box by box, which map to take and which text to add.

**In-box stroke extraction (Stage 2).** Taking only one Hi-SAM map per box raises the student's fgIoU by 1.8 points, all from pixel precision; the price is that text the selected map does not recognize is dropped, and the miss rate rises to 8.4%. The color mask brings this text back: boxes in which neither map recognizes text use the color mask instead, and in the other boxes the characters the selected map missed are added, which lowers the student's miss rate to 6.7% and then 6.4% and slightly raises fgIoU. The recovered text is concentrated in MLD-TS, where the student's miss rate falls from 15.1% to 6.9%.

**Tri-state pseudo-labels (Stage 3).** Adding the ignore class to the teacher masks does not change the student's fgIoU significantly and lowers its miss rate from 6.4% to 5.0%.

**Student and teacher.** In every row of Figure 8 the student's fgIoU is 1.3–2.8 points above that of its pseudo-labels. GlyphPeel is above the teacher pipeline on all eight test sets, by 2.7 points on average (95% confidence interval 1.9–3.5). The teacher treats every pixel outside the boxes as background; the student learns from the whole image, and the tri-state labels keep the regions the teacher is unsure about out of the supervision, so the student recovers part of the text the teacher misses. The seal on the example poster is such a case: the teacher extracted no text from its box, the box was labeled ignore, and the student segments it in the end.

### Single-Domain Training

To rule out the effect of the architecture, we train the same BiRefNet-V2 (DINOv3-L) on the training sets of HierText and of WAS-R in two ways: directly, starting from the same initial weights as GlyphPeel, and by fine-tuning GlyphPeel. All four settings train for 4,000 steps with batch size 8 and select the checkpoint on the respective validation set.

Training directly on a single domain falls short of GlyphPeel, which is trained on pseudo-labels. With HierText alone, the mean fgIoU over the eight test sets is 2.50 points lower (95% confidence interval 1.75–3.40), and even on HierText's own test set it is 0.8 points lower. With WAS-R alone, the mean is 9.16 points lower (8.00–10.38) and the miss rate on MLD-TS reaches 48.4% (5.8% for GlyphPeel).

Fine-tuning GlyphPeel gives different results depending on the training set. Fine-tuning on WAS-R raises the WAS-R score to 87.6 but clearly hurts the other domains: the mean fgIoU is 1.19 points lower (0.79–1.57), the mean miss rate rises by 5.93 percentage points, and on MLD-TS it rises to 18.6%. Light fine-tuning on HierText (the checkpoint at step 1,000) shows no such forgetting: the mean fgIoU is unchanged (+0.07, interval −0.06 to +0.20), the mean miss rate falls by a further 0.92 percentage points (0.66–1.20), and on HierText it falls from 5.7% to 3.1%. GlyphPeel can thus serve as a general pretrained starting point that then absorbs fine-grained in-domain annotation.

| Setting (all BiRefNet-V2) | Mean fgIoU | Mean F | Miss rate | HierText | WAS-R | TextLogo3K | FST | COCO-TS | MLT-S | Crello | MLD-TS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GlyphPeel** (80,000 pseudo-labels) | 82.0 | 88.4 | 5.0% | 85.8 | 85.5 | 83.0 | 74.7 | 61.1 | **83.4** | 93.9 | 88.5 |
| HierText only | 79.5 | 87.1 | 5.6% | 84.9 | 83.1 | 77.2 | 72.9 | 59.2 | 81.7 | **94.0** | 82.7 |
| GlyphPeel + HierText fine-tuning | **82.1** | **88.5** | **4.1%** | **86.0** | 85.8 | 82.9 | 74.7 | **61.2** | 83.0 | **94.0** | **88.8** |
| WAS-R only | 72.8 | 78.3 | 23.3% | 77.6 | 87.3 | 65.4 | 72.9 | 43.9 | 75.1 | 92.9 | 67.4 |
| GlyphPeel + WAS-R fine-tuning | 80.8 | 86.8 | 10.9% | 82.8 | **87.6** | **83.6** | **74.8** | 57.6 | 81.6 | 93.9 | 84.5 |

## Related Work

**Specialist text segmentation models and datasets.** Early work on text segmentation centered on English scene-text benchmarks such as ICDAR 2013 FST [^karatzas_icdar13], Total-Text [^chng_totaltext], TextSeg [^xu_textseg] and HierText [^long_hiertext]; later work extended to Chinese artistic titles (TextLogo3K [^wang_textlogo3k]), artistic text with effects (WAS-R [^xie_was]), and bilingual, overlapping and video text [^xu_bts] [^liu_mots] [^zhang_sam2text]. On the model side, TexRNet [^xu_textseg], PGTSNet [^xu_bts], TextFormer [^wang_textformer], TFT [^yu_tft], EAFormer [^yu_eaformer] and WASNet [^xie_was] improve stroke edges through character classifiers, detection guidance, recognition supervision, edge awareness or skeleton supervision; Hi-SAM [^ye_hisam] and ST-SAM [^wei_stsam] adapt the segmentation foundation model SAM to hierarchical or scene text segmentation; UPOCR [^peng_upocr] and ConText / ConTextV [^zhang_context] handle text removal and segmentation jointly under a unified pixel-level OCR interface or a visual in-context learning framework. These methods are usually trained on the training set of one benchmark and tested on the same benchmark. Because pixel-level annotation is costly, the open weights concentrate on English scene text and degrade sharply outside their training domain, on multilingual designs, dense small text or artistic text.

**Weak supervision and automatic pseudo-labels.** Pixel-level annotation is expensive, and how to use little or no human stroke annotation is a recurring question in this line of work. General segmentation has long used boxes as weak supervision [^dai_boxsup] [^tian_boxinst]: GrabCut [^rother_grabcut] showed that a box plus the color statistics inside it suffices to cut out the foreground, and Simple Does It [^khoreva_simple] further labels uncertain pixels as ignore and leaves them out of the loss. For text, COCO-TS [^bonechi_cocots] and MLT-S [^bonechi_mlts] were the first to generate masks automatically from detection boxes, but the masks are coarse and broken and later had to be re-annotated by hand [^yu_eaformer]. Subsequent work supplements or even replaces pixel annotation with polygon-level annotation [^wang_mgnet] [^wang_selfsup], prompts SAM with detection boxes to produce masks in bulk, sometimes followed by manual correction [^he_samtext] [^ye_hisam], or combines text removal with weak supervision [^zhang_context] [^wang_tmim]. Closest to our approach is Char-SAM [^xie_charsam], which starts from word boxes and builds point and box prompts from text transcriptions, character segmentation and glyph templates; it therefore depends heavily on readable transcriptions and on splitting single characters, and is hard to run reliably on cursive multilingual scripts, Chinese calligraphy or complex artistic text. Our labeling pipeline, in contrast, **needs no transcription, character segmentation or glyph templates**: cheap text boxes, language-agnostic local color clustering in CIELAB, the choice between two references and the tri-state "ignore" class are enough to produce pseudo-labels across languages at scale. Training a student on noisy automatic labels and letting it overtake its teacher follows the self-training idea of Noisy Student [^xie_noisystudent] and the practice of SAM [^kirillov_sam] and Depth Anything [^yang_depthanything] of expanding data with model-generated labels.

**General segmentation, image matting and generative image editing.** Open-vocabulary concept segmentation models such as SAM 3 [^carion_sam3] can locate text directly from a text concept prompt, but they lack a glyph-level prior on strokes and often fuse dense text into blobs. Generalist models that unify object-level and pixel-level perception in a vision-language model, such as WeVisOne-VL [^liang_wevisone], can likewise output a mask from a one-sentence description, but they list only a few instances at a time and miss small and dense text over large areas. Diffusion matting models built for fine edges [^hu_diffmatte] [^huang_sdmatte] [^ren_rendermatte] excel at hair and semi-transparent edges but have no semantic prior on text and miss much small text and many thin strokes. BiRefNet-V2 [^zheng_birefnet_v2], a high-resolution dichotomous segmentation architecture, instead combines a frozen strong vision backbone (DINOv3) with full-resolution detail injection, and its fidelity on fine structures and its training efficiency suit stroke segmentation well. Meanwhile, frontier closed-source image-editing models (GPT-Image 2.6 [^openai_gpt_image] and the Gemini Nano Banana series) have begun to output binary masks when prompted, and even native transparent cut-outs. As our evaluation shows, even Gemini Nano Banana 3 [^google_nb3], a large step up from its predecessor, drifts by pixels on dense small text, takes tens of seconds and is occasionally blocked by content moderation, so a lightweight, deterministic specialist model that runs locally remains irreplaceable.

**Downstream demand for pixel-level text masks.** Pixel-level text masks are becoming a common supervision signal for visual text generation and editing, and almost all such work first has to solve the mask problem itself: either by training or fine-tuning a segmenter and labeling masks for a large training set [^chen_textdiffuser] [^wang_uniglyph] [^guan_tokenfd] [^hu_tadisr], or by using text masks or RGBA text foregrounds directly as data [^jiang_controltext] [^zhao_utdesign]. Work that turns raster designs back into editable layers cannot avoid the text layer either [^suzuki_layerd] [^yin_qwenlayered] [^chen_creatiparser] [^yun_redesign], and the evaluation of text removal has started to rely on stroke masks [^zdenek_otr]. The segmenters in these papers are mostly fine-tuned ad hoc on English or Chinese–English data; most are not released and have not been evaluated systematically on multilingual text and designs. GlyphPeel aims to fill exactly this gap with a general component that works out of the box.

## Conclusion

We presented GlyphPeel, a pixel-level text segmentation model that needs no new human stroke annotation. A teacher pipeline made of text box localization, in-box color clustering and reference-guided merging produces tri-state pseudo-labels with an ignore class for 80,000 images, and a single-pass student is trained on these labels. On the eight full test sets, 5,897 images in total, GlyphPeel averages 82.0 fgIoU and a 5.0% word miss rate, better on both than every end-to-end model with public weights and the closed-source Gemini Nano Banana 3, and better than the teacher pipeline that taught it, at 0.15 s per image; GlyphPeel-Lite, with 35M parameters, averages 78.9 fgIoU. We also curated eight test sets with their validation sets, among them MLD-TS, a test set of multilingual designs that we built.

## Appendix

### A. Stroke Extraction Details

All thresholds of Stages 2 and 3 were chosen once on the validation sets and stayed frozen while the 80,000 training pseudo-labels were generated and while the teacher pipeline was evaluated on all eight test sets. The delivered student, GlyphPeel, depends on none of the rules or thresholds below at inference.

Algorithm 1 gives the teacher mask of one text box: in-box color clustering first (Algorithm 2), then the choice of the reference between the two Hi-SAM maps; if neither detects text in the box, the color mask is returned as it is, otherwise the color filter (Algorithm 3) and component-wise merging (Algorithm 4) follow.

{{< media
src="assets/algorithm-1.html"
height="414px"
>}}

Every step of in-box color clustering is given in the main text; Algorithm 2 only adds two values: the ring width $b$ is 2 pixels, less for very small boxes, and denoising removes the 8-connected components whose area is below one thousandth of the square of the box's shorter side.

{{< media
src="assets/algorithm-2.html"
height="383px"
>}}

Figure 9 shows reference-guided merging inside one box in full, again on box C. To choose the reference, each probability map is binarized at 0.5 inside the box; a map whose foreground covers less than a share $\tau_d$ of the box area counts as detecting no text and does not take part in the comparison. In box C the foreground of Hi-SAM-H is empty, so the reference can only be Hi-SAM-L. The chosen reference then enters the merging as its probability map $P^*$, at three different confidence levels (the scale at the lower left of Figure 9): the text color is estimated only from pixels with $P^*$ above $\tau_s$, the background color only from pixels with $P^*$ below 0.05 and away from $Q^*$, and trimming keeps pixels with $P^*$ above $\tau_e$, which is more lenient than the 0.5 of binarization.

{{< media
src="assets/stage2-merging-detail.svg"
caption="Figure 9: Reference-guided merging on box C in full, an expanded version of Figure 5. Each column gives the rule of a step at the top and its actual values on box C below."
>}}

The first step of merging removes the parts of $M_c$ that have the wrong color (Algorithm 3). Color clustering picks clusters by position alone and does not know which color is the text, so an icon of another color that does not touch the border also stays in $M_c$, such as the orange separator dot in box C. The reference has already recognized part of the text in the box, which tells us the text color: clustering the colors of the high-confidence strokes gives a set of text color centers, and clustering the colors of the reliable background together with a band of pixels around the box gives a set of background color centers. Let $d_t(u)$ and $d_b(u)$ be the CIELAB distances from the color of pixel $u$ to the nearest text center and the nearest background center. Only the pixels of $M_c$ that are clearly closer to the text color are kept, giving the same-color mask $V$:

$$
V = \operatorname{Denoise}\big(\{\, u \in M_c \mid d_t(u) < \gamma\, d_b(u) \,\}\big), \qquad \gamma < 1
$$

{{< media
src="assets/algorithm-3.html"
height="385px"
>}}

The cleaned $V$ is then compared with the reference foreground component by component (Algorithm 4). $V$ is split into 8-connected components $\{C_j\}$, and each is kept or dropped according to its overlap with the reference foreground, $o_j = |C_j \cap Q^*| / |C_j|$, where $m$ is the median area of the components the reference recognized ($o_j \ge \tau_o$):

$$
\begin{gathered}
\tilde{C}_j =
\begin{cases}
C_j \cap \{\, u \mid P^*(u) > \tau_e \,\}, & o_j \ge \tau_o, \\[3pt]
C_j, & o_j < \tau_o,\ \text{off the box border},\ |C_j| \le \kappa\, m, \\[3pt]
\varnothing, & \text{otherwise},
\end{cases} \\[8pt]
M_T = \bigcup_j \tilde{C}_j \,\cup\, Q^*
\end{gathered}
$$

The three cases are, in order: characters the reference recognizes, trimmed to the soft edge of $P^*$; characters the reference missed, kept as they are; and artifacts touching the box border and patches that are clearly too large, discarded. Finally $Q^*$ is added back, which restores the occasional thin stroke that the color filter removed because of a highlight or a gradient. The components kept in the second case are the $\operatorname{Keep}(M_c; Q^*)$ of the main text; its formula leaves out the edge correction of the first case, namely that pixels of a recognized component with $P^*$ above $\tau_e$ but below 0.5 are kept as well.

{{< media
src="assets/algorithm-4.html"
height="380px"
>}}

### B. Training Details

The table below lists the tri-state pseudo-label rule of Stage 3 and the training and inference configuration of the student.

| Module | Parameter / rule | Frozen value |
|---|---|---|
| Tri-state label outside the boxes | Condition for reliable background (other pixels are labeled ignore, `255`) | $\max(P_1(u), P_2(u)) < 0.3$ |
| Untrusted boxes | The whole box is labeled ignore, `255` (ignore wins where boxes overlap) | Foreground share of the box $< 1\%$ or $> 60\%$; or a reference detects $\ge 1\%$ and $\max_i \operatorname{IoU}(M_T, Q_i) < 0.3$ |
| Student architecture | Backbone, parameters and initialization | Main model **GlyphPeel**: BiRefNet-V2 (DINOv3-L, 0.3B parameters in total, first 18 layers frozen, 84.9M trainable), initialized from `BiRefNet-V2-DIS5K`; lightweight model **GlyphPeel-Lite**: BiRefNet-V2-Lite (DINOv3-S+, 35.4M parameters in total, first 8 layers frozen, 16.2M trainable), initialized from `BiRefNet-V2_lite-DIS5K` |
| Training data and augmentation | Size, crops and color | 80,000 tri-state pseudo-labels; log-uniform rescaling $0.5\times$–$1.25\times$, random $1024 \times 1024$ crops (zero padding labeled `255`), mild brightness / contrast / saturation jitter, no flips |
| Text boxes and deduplication of the training images | Source of the boxes; near-duplicate check against the test sets | The training images use the text boxes they come with (line boxes of HunyuanOCR-1.5, merged and completed by Gemini); every image is compared with all 8 test sets (5,897 images) by the cosine similarity of DINOv2-base features and a 64-bit dHash, and the 275 pairs with similarity $\ge 0.88$ or hash distance $\le 4$ were inspected by hand one by one: no duplicates found |
| Optimizer and precision | Batch size, weight decay and precision | AdamW (weight decay $10^{-2}$, gradient clipping $1.0$), batch size $8$, `bf16` mixed precision |
| Steps and learning-rate schedule | Separate learning rates and multi-scale weights | $24\text{k}$ steps (about $2.4$ epochs; 500 warmup steps, then cosine decay), peak learning rate $1 \times 10^{-4}$ for the decoder and $1 \times 10^{-5}$ for the unfrozen backbone layers; loss weight $1.0$ at full resolution and $0.5$ at the 3 intermediate decoder scales; checkpoints are evaluated every $2\text{k}$ steps on all 8 full validation sets (1,524 images) and the best one is kept |
| Hardware and training time | One GPU and measured wall-clock time | One NVIDIA RTX PRO 6000 Blackwell (98 GB); about $6.5$ hours for the main model ($0.96\text{ s/step}$ at steady state) and about $3.2$ hours for Lite ($0.47\text{ s/step}$) |
| Inference | Sliding windows at the original resolution | $1024 \times 1024$ windows, stride $768$, overlaps averaged |

### C. Evaluation Details

#### C.1 Datasets

HierText and WAS-R use all images of the official test sets. On the TextLogo3K posters, subtitles, English titles and dates are not annotated; when unannotated English text or a date falls inside the scored region, a model that segments it is counted wrong, a known bias of this test set. ICDAR 2013 FST comes from the text segmentation task of the ICDAR 2013 Robust Reading Competition. Its segmentation annotation gives every character its own color, and we treat all non-white pixels as text; the word boxes come from the text detection annotation of the same challenge.

The original annotations of COCO-TS and MLT-S were generated automatically with weak supervision and are coarse. The EAFormer authors re-annotated the test sets by hand and released 100 images of each; we use only this part. The released part of MLT-S lacks seven source images and has no word boxes; we take the missing images from the official ICDAR 2017 MLT release and use its word-level annotation as word boxes (illegible words are not counted).

Crello is a dataset of template designs released by CyberAgent, each with its complete layers. We re-render every design in layer order and take the glyphs of the text layers as the initial ground truth, minus the parts covered by layers above; designs whose re-rendered result does not match the official preview are skipped. We sampled 300 designs at random from the Crello test set. The rendered ground truth has two problems: text made as an image or a vector shape (a logo, for example) is not in the text layers, and about one third of the text elements are off by one pixel from the preview. We therefore annotate once more on top of the rendering: GPT 6.1 Sol and GPT 6.2 Astra each do one round, then one person does one round, adding the missing text and aligning the strokes to the preview. MLD-TS is our own test set of multilingual designs; it is likewise annotated by these two models, one round each, and then by three people, one round each.

The validation sets come from different sources: HierText is drawn from the official validation set, WAS-R and TextLogo3K from their training sets, ICDAR 2013 FST uses the official training set, COCO-TS and MLT-S the training part re-annotated by the EAFormer authors, Crello is taken from its validation set, and MLD-TS is collected separately. The validation sets of Crello and MLD-TS are annotated with the same procedure as their test sets.

#### C.2 Metrics

Our fgIoU computation was checked against released weights: with the weights released by the ST-SAM [^wei_stsam] authors we obtain 72.6 on FST, in line with the 72.62 of their paper. Papers compute the F-score in different ways; we use the one of TexRNet's official code throughout and recompute it for every method. Two kinds of pixels are not scored: strokes in MLD-TS and Crello that are illegible even at full size or that may or may not be text (in 82 of the 230 MLD-TS images, 0.18% of the image area on average; in 10 of the 300 Crello images), and the regions outside the title range in TextLogo3K. These pixels are removed from both the ground truth and the prediction before any metric is computed. Confidence intervals come from 1,000 paired bootstrap resamples over images, the same resamples for all methods, reported as 95% intervals; the interval of the difference between two methods uses the same resamples.

#### C.3 Baselines

The table below lists the weights and inference settings of each compared method.

| Model | Weights and inference settings |
|---|---|
| Hi-SAM [^ye_hisam] | The strongest weights of the official SAM-TS series, which is dedicated to pixel-level text segmentation, in each setting: ViT-H for the whole-image models trained on TextSeg, HierText and Total-Text, and ViT-L, the most accurate in the original paper, for the sliding-window model trained on HierText. Smaller backbones (ViT-B/L) and the multi-task hierarchical Hi-SAM variants with joint layout analysis are strictly weaker in pixel-level segmentation in the original paper and are therefore not listed. |
| ST-SAM [^wei_stsam] | The authors released ViT-B weights only; we use the TextSeg version. On FST we add the version the authors trained on the FST training set, as a reference that has seen this domain. |
| ConTextV [^zhang_context] | The stronger version from the ConText paper, trained jointly on four English scene-text sets (HierText, TextSeg, Total-Text, SCUT-EnsText); it does text removal and text segmentation in one model through visual in-context learning. |
| UPOCR [^peng_upocr] | A unified pixel-level OCR model; we use its text segmentation task with sliding-window inference. |
| SAM 3 [^carion_sam3] | Prompted with text concepts; the prompts and the confidence threshold are chosen on the validation sets. |
| WeVisOne-VL [^liang_wevisone] | An open-source generalist vision-language model that outputs a pixel mask from a one-sentence description. We use the largest released weights, 4B; the prompts and the threshold are likewise chosen on the validation sets. |
| Gemini Nano Banana 3 (black-and-white mask) [^google_nb3] | The latest closed-source image-editing flagship, run on all 8 full test sets (5,897 images) at 2K resolution with a black-and-white mask prompt, one request at a time; images for which content safety or copyright recitation blocked the output count as empty masks. |
| GPT-Image 2.6 Sunburst [^openai_gpt_image] | A closed-source image-editing model, run on all 8 full test sets at high quality with the same black-and-white mask prompt, one request at a time; the 35 images blocked by content safety count as empty masks. |

### D. Annotation Audit

{{< media
src="assets/annotation-audit-examples.svg"
caption="Figure 10: Typical cases flagged by the annotation audit on the public test sets."
>}}

The annotation quality of the test sets decides how far the scores can be trusted, so we ran an automatic audit of the ground truth of the eight test sets. All nine compared models with public weights (the four Hi-SAM versions, ST-SAM, ConTextV, UPOCR, SAM 3 and WeVisOne-VL) vote pixel by pixel: a connected region that at least five of them take for text but the ground truth does not annotate is flagged as suspected missed text, and a region that the ground truth annotates but none of the models takes for text is flagged as suspected extra annotation.

Suspected missed text is below 3% of the ground-truth pixels on every test set, and suspected extra annotation is below 3% on all but FST. The higher numbers match the annotation conventions of the sets: on FST suspected extra annotation amounts to 8.5% of the ground-truth pixels, mostly logos or single words annotated as one solid block (Figures 10c and 10d); on WAS-R suspected missed text amounts to 2.8% (Figure 10b). The suspected missed text of TextLogo3K (1.5%) consists of unannotated English text and dates inside the title range and of single characters missed in the titles (Figure 10a). On MLD-TS, which we annotated ourselves, and on the corrected Crello, suspected missed text is only 0.4% and 0.6%.

These flags reflect the consensus of models; they are only hints and do not by themselves indicate annotation errors. They show that fgIoU on FST and TextLogo3K is affected by annotation conventions and should be read together with the F-score and the scored region described above.

| Test set | Suspected missed pixels / ground-truth pixels | Suspected extra pixels / ground-truth pixels |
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

We evaluated several closed-source image-editing models on a fixed subset of 200 images, 25 drawn at random from each of the eight test sets; the Nano Banana models are all called at 2K resolution. Scores are computed over all 200 images, and images for which content safety or copyright recitation (such as `RECITATION`) blocked the output count as empty masks; for the black-and-white mask mode of Gemini Nano Banana 3 we also list the score over its 198 valid images only.

With the black-and-white mask prompt, Gemini Nano Banana 3 reaches 80.8 fgIoU, far above the 62.6 of its predecessor, Nano Banana 2.1. It is still below GlyphPeel overall (83.6); each image takes 24.3 s, 160 times as long as GlyphPeel, costs about USD 0.067 and may be blocked by content moderation.

Its headline native transparent cut-out mode (`background="TRANSPARENT"`) reaches only 62.8 fgIoU: when it outputs a transparent background, the model tends to treat an isolated title as a sticker, centers it, enlarges it 2–3 times and keeps a thick outline around it, so the pixel positions no longer match.

| Model | Valid images | Mean fgIoU | Mean F | Miss rate | Speed (s/image) | Cost (USD/image) |
|---|---:|---:|---:|---:|---:|---:|
| **GlyphPeel** | 200 | **83.6** | **88.3** | 3.6% | 0.15 | local |
| GlyphPeel-Lite | 200 | 82.3 | 86.9 | 5.2% | **0.10** | local |
| Gemini Nano Banana 3 (black-and-white mask) | 198 | 80.8 | 87.0 | 2.4% | 24.3 | 0.067 |
| Gemini Nano Banana 3 (black-and-white mask, valid images only) | 198 | 81.0 | 87.9 | **1.6%** | 24.3 | 0.067 |
| GPT-Image 2.6 Sunburst | 198 | 65.3 | 70.5 | 7.7% | 21.7 | 0.052 |
| Gemini Nano Banana 3 (native transparent cut-out) | 199 | 62.8 | 78.7 | 12.4% | 27.8 | 0.066 |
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
