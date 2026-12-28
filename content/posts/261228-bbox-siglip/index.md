---
date: '2026-12-28T17:19:52+08:00'
title: 'BBox-SigLIP: What-and-Where Image Retrieval with One Vector per Image'
author:
  - Elliot Shichao Song
summary: 'BBox-SigLIP finds images by what and where while the gallery stores only one vector per image; its nDCG@10 on WhatWhereBench is 0.597, twice that of SigLIP2.'
cover:
  image: "assets/dog-by-the-lake-cover.webp"
  relative: true
  alt: "A dark brown dog bounding through the shallows in the lower right of a woodblock landscape, framed by a red box."
  caption: "A dog in the lower right corner. (generated with [ChatGPT Images](https://chatgpt.com/))"
tags:
  - retrieval
  - bounding-box
  - siglip
  - contrastive-learning
  - benchmark
math: true
---

- **Code:** <https://github.com/Ki-Seki/bbox-siglip>
- **Models, data and training curves:** [Hugging Face collection](https://huggingface.co/collections/Ki-Seki/bbox-siglip)

## Introduction

With models such as CLIP and SigLIP, an image search takes a sentence as the query, say "a dog", and returns the images whose content matches best. Sometimes, however, a person cares not only about what is in the image but also about where it is. Someone browsing the photos on a phone may want "the photo with the dog in the lower right corner" (Figure 1). Ordinary image-text retrieval matches content only: the same dog scores almost the same whether it is on the left or on the right.

Several stock image sites have offered similar features, but none has an open-source implementation. For example, iStock lets users mark on a 3×3 grid where the image should leave copy space [^istock_copyspace], Shutterstock experimented with dragging keywords to a position on the canvas before searching [^petapixel_shutterstock], and Adobe Stock can find similar images after an object is dragged within an example image [^adobe_findsimilar].

In the research literature, the problem remains little explored. Existing methods usually work on the image side: they store either a spatial feature map per image [^xu_conceptmap] [^mai_spatialsemantic] or one vector per candidate box [^xie_fgclip] [^chen_cloc] [^fu_objembed]. An approximate nearest neighbor (ANN) index built on such representations is one to two orders of magnitude larger than one built on a single vector per image.

We therefore propose BBox-SigLIP, an image-text embedding model that finds images by fine-grained content and precise position together. A gallery built with it stores **only one vector per image**, exactly as in ordinary SigLIP retrieval, so ANN indexes such as IVF-PQ work as usual. Both the position and the description go into the query: a box $[x_1, y_1, x_2, y_2]$, and a description of what should be inside it. Figure 1 gives an example: the query specifies the precise position of the dog together with a detailed description, and the image in which the dog is indeed inside the box scores highest.

{{< media
src="assets/query-and-scores.svg"
caption="Figure 1: BBox-SigLIP finds images by what and where. A query is a box plus a description, and the gallery stores one vector per image; the red boxes mark the query box on each gallery image."
>}}

BBox-SigLIP builds on SigLIP2 and changes only the query side: the description goes through the text encoder as usual, while the box is encoded separately by a small network and added to the text vector as a residual correction. During training we fine-tune both encoders on data with boxes, so that the image encoder packs "what is where" into a single vector. The loss is the sigmoid loss of SigLIP with one more kind of negative: the same image and the same description, with the box moved elsewhere.

Our main contributions are:

- **BBox-SigLIP.** An image-text embedding model that finds images by what and where while the gallery stores only one vector per image. It adds only a small box encoder to the query side of SigLIP2, with less than 1% of the parameters of the whole model.
- **WhatWhereBench, a benchmark for this task.** Six galleries (Flickr30k, COCO and an in-house mixed gallery, each with a validation and a test split) and 1,800 questions. Every question has a grade for every image of its gallery and is scored by nDCG@10; every image a question is based on comes with distractors in which the described content is moved out of the box, so a model that ignores the box cannot score high. In a blind test with three raters, the benchmark agrees with the raters no less than the raters agree with each other.
- **Results on WhatWhereBench and SPEC.** On WhatWhereBench, BBox-SigLIP reaches an nDCG@10 of 0.597, twice that of SigLIP2 and above Sub-region Search, which stores 9 vectors per image. On the absolute-position subset of the public benchmark SPEC, it reaches 95.4% image-to-text and 94.9% text-to-image accuracy, whereas the best model that takes the position as a sentence reaches only about 30%.

## Problem Definition

We treat an image, a region and a description as a triple $(I, b, t)$: in image $I$, the content enclosed by box $b$ is $t$. The box is a quadruple $b = [x_1, y_1, x_2, y_2]$ with coordinates normalized to 0–1000; $t$ is free text, anything from a single word to several sentences of detailed description.

Let $b^\star$ be the tight box of the content that $t$ refers to. The triple matches if $b^\star \subseteq b$; it does not match if the image lacks this content or if $b \cap b^\star = \varnothing$. We want to learn a scoring function $s(I, b, t)$ that gives matching triples high scores and non-matching ones low scores. Given any two of the three, finding the third corresponds to three kinds of practical tasks (Figure 2).

{{< media
src="assets/three-tasks.svg"
caption="Figure 2: One triple (image I, box b, description t) gives three tasks: given any two, find the third."
>}}

- Given $(b, t)$, find $I \in \mathcal{I}$: finding images by content and position, which is the what-and-where image retrieval of this work;
- Given $(I, t)$, find $b \in \mathcal{B}$: visual grounding and open-vocabulary detection, such as finding the box of a referring expression on RefCOCO [^yu_refcoco];
- Given $(I, b)$, find $t \in \mathcal{T}$: region classification and region captioning, such as classifying or describing the content of a given box.

All three tasks can be written as an argmax over the unknown. Let the unknown be $u \in \{I, b, t\}$ and its candidate set be $\mathcal{U}$ ($\mathcal{I}$ when finding images, $\mathcal{B}$ when finding boxes, $\mathcal{T}$ when finding descriptions):

$$u^\star = \arg\max_{u \in \mathcal{U}} s(I, b, t)$$

In principle the same $s$ can serve all three tasks; what differs is the cost: the more of the candidates can be encoded offline, the lower the latency of online retrieval. Dual-encoder models such as CLIP [^radford_clip], SigLIP [^zhai_siglip] and DPR [^karpukhin_dpr] encode queries and candidates separately, so the candidate vectors can be computed in advance, which makes them suitable for large-scale retrieval. For what-and-where image retrieval we likewise adopt a dual encoder, with $(b, t)$ on the query side and $I$ on the candidate side:

$$s(I, b, t) := \langle f(b, t),\ g(I) \rangle$$

{{% admonition type="tip" title="Cost Analysis: Time and Space Costs Are Lowest When the Model Structure Matches the Task Structure" open=false %}}
A dual-encoder model splits the three quantities into two disjoint groups $X$ and $Y$, each going into its own encoder, and the score is the dot product of the two vectors:

$$s(I, b, t) = \langle \phi(X),\ \psi(Y) \rangle$$

Let $Y$ be the group that contains the unknown $u$; it may hold $u$ alone or $u$ together with one known quantity. Take what-and-where retrieval, the task of finding images ($u = I$), as an example. If the image has a group of its own, $Y = \{u\} = \{I\}$, the vector $\psi(I)$ of every image is independent of the query and can be computed in advance; a query then encodes the known $(b, t)$ once and takes $|\mathcal{U}|$ dot products. If the image shares a group with the box, $Y = \{I, b\} \neq \{u\}$, then $\psi(I, b)$ can only be computed once the query supplies $b$, and every candidate has to be encoded again. In general:

$$\mathrm{cost}(u) = \begin{cases} C_{\mathrm{enc}} + |\mathcal{U}| \, C_{\mathrm{dot}}, & Y = \{u\} \\ |\mathcal{U}| \, C_{\mathrm{enc}}, & Y \neq \{u\} \end{cases}$$

Here $C_{\mathrm{enc}}$ is the cost of one encoding and $C_{\mathrm{dot}}$ that of one dot product, with $C_{\mathrm{enc}} \gg C_{\mathrm{dot}}$. When finding images, $|\mathcal{I}|$ can reach millions or even billions, and only $Y = \{I\}$ is affordable. With $Y = \{I, b\}$ one can also store $\psi(I, b)$ for $K$ candidate boxes per image in advance, but storage grows $K$-fold and the query box can only be matched to the nearest candidate box.
{{% /admonition %}}

## Related Work

Along two dimensions, task and model structure, existing methods fall into the 12 cells of the table below. The columns are the three tasks; the rows are model structures, that is, how the three quantities are grouped for encoding, with the quantity on the right of the bar encoded on its own: $(b, t) \mid I$ means that the box and the description are encoded together and the image separately, and so on; $(I, b, t)$ is a single tower in which all three are processed jointly in one network, as in multimodal large language models. By the cost analysis in [Problem Definition](#problem-definition), the structures on the diagonal have the lowest cost on their tasks.

The tasks of the second and third columns, detection and grounding as well as region classification and captioning, have been studied and surveyed extensively [^xiao_vgsurvey] [^wu_ovsurvey]; the table lists only representative methods for each cell. What-and-where retrieval, the first column, has been studied far less, and the table lists its representative works.

| | $(b, t) \to I$ | $(I, t) \to b$ | $(I, b) \to t$ |
|---|---|---|---|
| ${(b, t) \mid I}$ | <small>Spatial&#8209;Semantic&nbsp;Search&nbsp;<small>CVPR'17</small>&nbsp;[^mai_spatialsemantic]<br>Text+Trace&nbsp;Model&nbsp;<small>ICCV'21</small>&nbsp;[^changpinyo_whatwhere]<br>TASK&#8209;former&nbsp;<small>ECCV'22</small>&nbsp;[^sangkloy_taskformer]<br>**BBox&#8209;SigLIP**&nbsp;<small>ours</small></small> | <small>None yet</small> | <small>None yet</small> |
| ${(I, t) \mid b}$ | <small>Infeasible</small> | <small>MDETR&nbsp;<small>ICCV'21</small>&nbsp;[^kamath_mdetr]<br>GLIP&nbsp;<small>CVPR'22</small>&nbsp;[^li_glip]<br>Grounding&nbsp;DINO&nbsp;<small>ECCV'24</small>&nbsp;[^liu_groundingdino]</small> | <small>None yet</small> |
| ${(I, b) \mid t}$ | <small>Concept&nbsp;Map&nbsp;<small>SIGIR'10</small>&nbsp;[^xu_conceptmap]<br>FCN&#8209;based&nbsp;Retrieval&nbsp;<small>MMM'18</small>&nbsp;[^furuta_segretrieval]<br>Shutterstock&nbsp;<small>US&nbsp;Patent'19</small>&nbsp;[^ranzinger_patent]<br>Sub&#8209;region&nbsp;Search&nbsp;<small>Inf.&nbsp;Syst.&#39;26</small>&nbsp;[^kloda_subregion]</small> | <small>OWL&#8209;ViT&nbsp;<small>ECCV'22</small>&nbsp;[^minderer_owlvit]<br>RegionCLIP&nbsp;<small>CVPR'22</small>&nbsp;[^zhong_regionclip]<br>ObjEmbed&nbsp;<small>ICML'26</small>&nbsp;[^fu_objembed]</small> | <small>Alpha&#8209;CLIP&nbsp;<small>CVPR'24</small>&nbsp;[^sun_alphaclip]<br>CLOC&nbsp;<small>ICML'25</small>&nbsp;[^chen_cloc]<br>FG&#8209;CLIP&nbsp;2&nbsp;<small>ICML'26</small>&nbsp;[^xie_fgclip2]</small> |
| ${(I, b, t)}$ | <small>Infeasible</small> | <small>Kosmos&#8209;2&nbsp;<small>ICLR'24</small>&nbsp;[^peng_kosmos2]<br>Rex&#8209;Thinker&nbsp;<small>ICLR'26</small>&nbsp;[^jiang_rexthinker]</small> | <small>UniRef&nbsp;<small>EMNLP'22</small>&nbsp;[^zheng_uniref]<br>Ferret&nbsp;<small>ICLR'24</small>&nbsp;[^you_ferret]<br>GAR&nbsp;<small>ICLR'26</small>&nbsp;[^wang_gar]</small> |

The methods of the first column differ in what the query looks like, which side the box enters, and what is stored per image; Figure 3 illustrates five representative ones. Three works share our structure, $(b, t) \mid I$. **Text+Trace Model** [^changpinyo_whatwhere] is the closest: the term "what+where retrieval" comes from this paper, and on the gallery side it also stores one vector per image, as we do. Its query, however, is not designed for finding images. It follows the annotation protocol of Localized Narratives [^ponttuset_localized], a spoken narration of the whole image with a synchronized mouse trace: the position is merely where the mouse happened to be while the annotator spoke, not a region that a user marks on purpose, so a user looking for a dog in the lower right corner would first have to narrate the whole image aloud, and could not even search by text. **Spatial-Semantic Search** [^mai_spatialsemantic] synthesizes a query feature map from words placed on a canvas and compares it as a whole with the spatial feature map of every gallery image; the structure matches ours, but every image has to store a whole feature map, more than an order of magnitude larger than one SigLIP2 vector, and a query can only use single words. **TASK-former** [^sangkloy_taskformer] is also a dual encoder with one vector per image, but the position is given by a hand-drawn sketch, which conveys shape and position at once, rather than by a box for each description.

{{< media
src="assets/where-the-box-goes.svg"
caption="Figure 3: Five representative methods that find images. In the top three rows the box and the description enter the query encoder together, (b, t) | I in the table; in the bottom two the box only acts on the cells or regions of the image at scoring time, (I, b) | t in the table."
>}}

The other four look for images, yet their structure is $(I, b) \mid t$, so task and structure do not match: the box acts on the image only at scoring time, every image has to store the features of a whole grid or of a set of regions, and a query compares them block by block, so that computation and storage both scale with the number of blocks. **Concept Map** [^xu_conceptmap] and **Shutterstock's composition-aware search** [^ranzinger_patent] cut every image into a grid offline and store one feature per cell; a query first computes how well the keyword matches each cell and then reads out the score at the position given by the user, so a box can only be aligned to cell boundaries. **FCN-based Retrieval** [^furuta_segretrieval] stores class probabilities per cell, and the user queries by drawing a semantic segmentation map; a region can take any shape, but a query is limited to a fixed set of 60 classes. **Sub-region Search** [^kloda_subregion] replaces the feature of each block with an off-the-shelf SigLIP vector, so the description can be any sentence: every image is cut into 3×3 overlapping cells or into segmented regions with one vector per block [^jackl_static] [^jackl_dynamic], and a query takes the highest similarity of the description among the blocks that overlap the box; all models are off-the-shelf, with no training.

Among these works, only TASK-former has released its trained model, and its query requires a hand-drawn sketch, so it cannot be applied directly to our task; none of the others is public. Two public datasets could serve for evaluation. One is Localized Narratives, used by Text+Trace Model: its queries are narrations of whole images with mouse traces rather than boxes marked by a user with matching descriptions, which differs from our task setting, so we do not use it. The other is the underwater video annotation of Sub-region Search [^kloda_data], which comes without the images and cannot be used either.

## Method: BBox-SigLIP

BBox-SigLIP takes Google's SigLIP2 [^tschannen_siglip2] as its base: the two encoders are kept as they are, a small box encoder is added on the query side, and everything is fine-tuned together on data with boxes. The model and training configuration are given in [Appendix A](#a-model-and-training-configuration).

### Query Encoding

A query consists of two parts, a description $t$ and a box $b$. The text encoder reads only the description, the box goes to a separate small network, and the two are finally fused into one vector (Figure 4):

$$
\begin{aligned}
u &= \mathrm{norm}\big(T(t)\big) \\[4pt]
e &= \mathrm{norm}\big(\mathrm{MLP}_{\mathrm{box}}(\gamma(b))\big) \\[4pt]
f(b, t) &= \mathrm{norm}\big(u + \mathrm{MLP}_{\mathrm{fuse}}([\,u;\ e\,])\big)
\end{aligned}
$$

$T$ is the text encoder of SigLIP2 and $\mathrm{norm}$ is L2 normalization, so $u$ is exactly the text vector that SigLIP2 gives this description. $\gamma(b)$ concatenates the four coordinates of the box with their sines and cosines at multiple frequencies, and a two-layer MLP turns it into the box vector $e$. Another two-layer MLP reads the concatenation $[\,u;\ e\,]$ and outputs a correction of the same dimension as $u$, which is added back to $u$ to give the query vector $f(b, t)$.

{{< media
src="assets/model-structure.svg"
caption="Figure 4: Architecture of BBox-SigLIP. The query side adds two small MLPs that turn the box into a correction Δ to the text vector u; the image side is the SigLIP2 image encoder."
>}}

The last layer of the second MLP is initialized to zero, so $f(b, t) = u$ when training starts: a query with a box scores exactly as its description alone does. The model thus starts from the image-text retrieval ability that SigLIP2 already has, and the influence of the box is learned gradually during training. The two MLPs together hold less than 1% of the parameters of the whole model; they are learned from scratch with a higher learning rate than the two encoders, and the values are given in [Appendix B](#b-query-encoding-details).

A simpler alternative is to write the box as text too, join it with the description into one JSON string and feed the whole string to the text encoder, with no new module at all. But the text encoder of SigLIP2 reads only 64 tokens, and the box and the JSON syntax take up more than a third of them, which leaves too little room for the description, so the position embeddings would have to be extended before training. With separate encoding, the input of the text encoder is the same as in pretraining, the full length is left to the description, and the position embeddings stay untouched. Under the same training, separate encoding also yields better retrieval; the comparison is in [Appendix C](#c-query-encoding-comparison).

### Training Data

The training images are about 50 million non-public general-domain images of diverse categories. Building training queries requires a box and a description for every element of every image; all of them are generated by an annotation model, Qwen3.5-4B fine-tuned on Gemini annotations. Each image is annotated with a number of elements, each with a label, a tight box $b^\star$ and a description (the fields label, bbox and desc of the annotation). Figure 5a shows the annotation of one training image; the annotation prompt and the raw annotation of this image are given in [Appendix D](#d-training-data-details).

{{< media
src="assets/training-queries.svg"
caption="Figure 5: The three steps from a training image to training queries."
>}}

From the annotated elements of each image we sample $m$ at random and build one query $(b, t)$ from each (Figure 5b). To tell it apart from the annotated tight box $b^\star$, we call the box $b$ of a query its window:

- **Window**: with a fixed probability the tight box $b^\star$ is used as is; otherwise, to accommodate imprecise user queries, its width and height are enlarged at random, and the enlarged window still contains $b^\star$.
- **Description**: one of four styles is drawn at fixed proportions, the full description, its first sentence, keywords or the label, so that the model can read long descriptions and also handle queries of only a few typed words.

Half of the queries additionally get a moved window (Figure 5c), which serves as a negative on the same image: the description is unchanged, and a window of the same size is moved to a random place where it does not intersect the tight box $b^\star$ of the element. The same kind of object may appear several times in an image, two dogs for example, and a window moved onto the other dog should not count as a negative; the moved window therefore also avoids, by rule, the elements with the same name. The algorithm (Algorithm 1) and the values of the settings above are given in [Appendix D](#d-training-data-details).

### Loss Design

During training, every image in a batch comes with its real-window queries and its moved-window queries. Three kinds of pairs enter the loss (Figure 6):

- A real-window query and the image it comes from: the window contains $b^\star$, labeled as a match;
- A real-window query and the other images of the batch: treated as negatives as in SigLIP [^zhai_siglip], labeled as a non-match;
- A moved-window query and the image it comes from: the window does not intersect $b^\star$, labeled as a non-match.

{{< media
src="assets/loss-matrix.svg"
caption="Figure 6: Score matrix of a batch of 4 images (schematic). Rows are images and columns are queries; each image yields 4 real-window queries and 2 moved-window queries."
>}}

The loss is the sigmoid loss of SigLIP, averaged over these three kinds of pairs:

$$
\begin{aligned}
\mathcal{L} &= \frac{1}{|\Omega|}\sum_{(i,j)\in\Omega}\log\left(1+e^{-y_{ij}\,z_{ij}}\right) \\[6pt]
z_{ij} &= \alpha\, s(I_j, b_i, t_i) + \beta
\end{aligned}
$$

$z_{ij}$ is the logit of the $i$-th query and the $j$-th image, $s$ is the dot product of [Problem Definition](#problem-definition), and $\alpha$ and $\beta$ are the learnable temperature and bias. $\Omega$ is the set of all pairs of the three kinds above, and $y_{ij}$ is $+1$ on the first kind and $-1$ on the other two. All pairs have the same weight, with no extra coefficient. The loss differs from that of SigLIP in only two ways: each image has $m$ queries, so the score matrix is no longer square; and a moved-window query is a negative built for its own image, so it is paired with that image only and occupies a single cell of the matrix.

The first two kinds of pairs work as in ordinary image-text contrastive learning and teach the model to tell whether an image contains what the query describes. The third kind targets position: it uses the same image and the same description as the first kind and differs only in the box, yet carries the opposite label, so the model can satisfy both only by reading the box.

## WhatWhereBench

WhatWhereBench evaluates the image-finding task of [Problem Definition](#problem-definition): given a gallery and a question, a model scores every image of the gallery, and the benchmark checks whether the 10 top-ranked images match. Its design follows three requirements. First, position must matter: a model that looks only at content and ignores the box must not score high. Second, relevance has to be graded, because a gallery often holds more than one image that matches a question, and some images match only in part. Third, the grades have to cover the whole gallery; at this scale only a model can assign them, and whether its grades can be trusted has to be verified by humans.

### Galleries and Questions

There are six galleries from three sources; each source has a validation gallery and a test gallery, which share no images. The validation galleries are reserved for tuning, and all scores reported here are computed on the test galleries. Flickr30k [^young_flickr30k] and COCO [^lin_coco] in the Karpathy split [^karpathy_splits] are public data, so that others can reproduce the results; the third is a mixed gallery sampled at random from our in-house data, which reflects the distribution of our own data. Each gallery has 300 questions, 1,800 in total. A question consists of one to three "description + box" parts, and a question with several parts requires an image to satisfy all of them. The shorter a description, the more gallery images fit it and the harder the question, so the descriptions vary in length from a single word to a full sentence. The sizes of the galleries and the composition of the questions are given in [Appendix E](#e-benchmark-details).

### Distractors

To make position matter, every image a question is based on gets 3 transformed copies, which enter the gallery together with the original; the transformations are drawn from cropping, stretching, padding, horizontal mirroring and collage. The box of the question is defined on one of these 4 images, the answer image; in at least 2 of the other 3, the transformation moves the described content out of the box (the two marked in Figure 7). These distractors are almost the same image as the answer image, except that the content is not in the box, so a model that looks only at content and ignores the box cannot tell them apart.

{{< media
src="assets/benchmark-question.svg"
caption="Figure 7: One question and the grades of 10 gallery images (schematic)."
>}}

### Graded Relevance and Metric

To grade relevance, we do not credit the answer image alone but assign a grade to every pair of a question and a gallery image (Figure 7): no match, loosely related, mostly matches and fully matches, denoted 0 to 3. This amount of annotation cannot be done by hand, so the grades are given by the open-source model Qwen3.5-9B: the box is drawn on the image and the model judges each description in turn; for a question with several parts the judgments are combined strictly, so that it counts as a full match only if every part fully matches. Humans label only a small sample, which is used for calibration.

The metric is nDCG@10 [^jarvelin_ndcg] with a gain of $2^g - 1$ for grade $g$; it is computed per question and then averaged over all questions. Position is already part of the metric: an image that contains the described content, but not inside the box, mostly gets grade 0 or 1. When a model is evaluated, every gallery image is encoded once, without a box; each part of a question is one query, and the score of an image is the mean of its similarities to the parts.

### Human Validation

Because the grades come from a model, we additionally check with a human blind test whether the benchmark can be trusted. Three raters made side-by-side comparisons on the Flickr30k validation gallery: each comparison shows the top 10 of two models for the same question next to each other, with left and right assigned at random, and the rater judges which side is better. In the comparisons where the benchmark scores of the two models differ by 0.05 or more, a rater picks the same side as the benchmark in 85–86% of the cases and two raters pick the same side in 83–84%; that is, the benchmark agrees with the raters no less than the raters agree with each other. The number of comparisons and the details of the judgment are given in [Appendix E](#e-benchmark-details).

## Experiments

### Results on WhatWhereBench

We compare BBox-SigLIP with two training-free approaches; all three are built on SigLIP2 base. The first is SigLIP2 itself, which reads only the description and ignores the box, and represents what ordinary image-text retrieval achieves on this task. The second is the 3×3 grid of Sub-region Search [^jackl_static], the only method in [Related Work](#related-work) that uses off-the-shelf models and can be reproduced directly. We implement it as described in the paper: every image is cut into 9 overlapping cells, each encoded into one vector by SigLIP2, and a query takes the highest similarity of the description among the cells that overlap the box.

| nDCG@10 | Flickr30k test | COCO test | Mix test | Mean |
|---|---|---|---|---|
| SigLIP2 | 0.272 | 0.280 | 0.344 | 0.299 |
| Sub-region Search | 0.398 | 0.412 | 0.436 | 0.415 |
| BBox-SigLIP | 0.601 | 0.580 | 0.608 | 0.597 |

BBox-SigLIP averages 0.597 over the three test galleries, twice the score of SigLIP2 and above Sub-region Search; the ranking is the same on all three galleries, and the gaps are far larger than random variation. Sub-region Search uses the box and therefore beats SigLIP2, but the box can only select among 9 fixed cells and every image has to store 9 vectors, whereas BBox-SigLIP stores 1 per image. Figure 8 shows examples of real queries, and the score over training steps is given in [Appendix F](#f-training-curve).

{{< media
src="assets/query-examples.svg"
caption="Figure 8: Rankings and scores of the two models before and after the box changes, with three easily confused images for each description. The results of BBox-SigLIP follow the box; those of SigLIP2 do not."
>}}

### Results on SPEC

To test position awareness on a third-party public benchmark, we use the absolute-position subset of SPEC [^peng_spec]. Its images are synthetic, each with a single object at one of the nine positions of a 3×3 grid; there are 500 groups, each with 9 images of the same object at the nine positions and 9 sentences that each describe one position. The test is a nine-way choice with a chance level of 11.1%, in two directions: image-to-text picks, among the 9 sentences, the one that matches an image, and text-to-image picks, among the 9 images, the one that matches a sentence.

SPEC describes the position in a sentence, whereas BBox-SigLIP takes the position as a box, so we turn the grid cells into boxes: the cell that holds the object is the box, and the description keeps only the name of the object. For text-to-image, one query scores the 9 images of its group and the highest-scoring image is chosen. For image-to-text, the image is fixed and nine queries are formed from the same object name with the boxes of the nine cells, and the highest-scoring query is chosen; in terms of the triple, $I$ and $t$ are fixed and only $b$ varies.

| Model | Position input | Image-to-text | Text-to-image |
|---|---|---|---|
| CLIP | Sentence | 12.6% | 12.3% |
| CLIP fine-tuned by the SPEC authors | Sentence | 30.6% | 34.2% |
| SigLIP2 | Sentence | 12.0% | 11.9% |
| Sub-region Search | Box | 19.3% | 17.6% |
| BBox-SigLIP | Box | 95.4% | 94.9% |

BBox-SigLIP, which takes the position as a box, reaches about 95% in both directions. Sub-region Search, which also takes a box, stays below 20%: every cell that overlaps the box takes part in the score, so neighboring positions are hard to tell apart. Among the models that take the position as a sentence, CLIP and SigLIP2 are close to chance, and even the CLIP fine-tuned by the SPEC authors reaches only about 30%. The first two rows of the table are taken from the SPEC paper; we measured SigLIP2 ourselves following the protocol of the paper, on the original SPEC sentences.

## Conclusion

We presented BBox-SigLIP, a dual-encoder model with one vector per image for what-and-where image retrieval, the task of finding images by content and position together. It adds to the query side of SigLIP2 only a box encoder with less than 1% of the parameters of the whole model, and reaches an nDCG@10 of 0.597 on WhatWhereBench, twice that of SigLIP2 and above Sub-region Search, which stores 9 vectors per image. To evaluate the task we built WhatWhereBench: six galleries and 1,800 questions, with a grade for every image of the whole gallery and with distractors that keep a model that ignores the box from scoring high; a human blind test shows that it agrees with the raters no less than the raters agree with each other. On the absolute-position subset of the public benchmark SPEC, BBox-SigLIP, taking the position as a box, reaches 95.4% image-to-text and 94.9% text-to-image accuracy, whereas the best model that takes the position as a sentence reaches only about 30%.

## Appendix

### A. Model and Training Configuration

| Item | Setting |
|---|---|
| Base model | SigLIP2 base-patch16-naflex |
| Total parameters | About 377M |
| Image encoder | 93M parameters |
| Text encoder | 282M parameters, 197M of them token embeddings (256k tokens × 768 dimensions) |
| The two new MLPs | 1.46M parameters |
| Image patches | NaFlex: 16×16 patches at the aspect ratio of the image, at most 1,024 (the official default is 256), the same in training and inference |
| Text length | At most 64 tokens, as in SigLIP2 |
| Output | One 768-dimensional vector for an image and one for a query |
| Fine-tuned | Both encoders, so a gallery has to be re-encoded with BBox-SigLIP |
| GPUs | 8 × NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB) |
| Images per step | 256 |
| Optimizer | AdamW, β = (0.9, 0.98), ε = 1e-8 |
| Learning rate | 1e-6 for the two encoders; 1e-4 for the two new MLPs |
| Schedule | 1,000 warmup steps, then cosine decay down to 10% of the peak; laid out for 200k steps |
| Weight decay | 0.01 |
| Gradient clipping | 1.0 |
| Precision | FP32 parameters, BF16 forward pass |
| Steps | 200k, one pass over about 50M training images |
| Training time | About 19 hours (about 152 GPU hours) |

### B. Query Encoding Details

| Item | Setting |
|---|---|
| Box features $\gamma(b)$ | The four coordinates divided by 1000; for each coordinate, sines and cosines at 8 frequencies (1 to 128 periods). The coordinates themselves are appended, because the sines and cosines are the same at 0 and at 1 and cannot tell the left edge from the right; 68 dimensions in all |
| Box MLP | 68 → 256 → 256, GELU |
| Fusion MLP | Input is $u$ and $e$ concatenated, $d + 256$ → $d$ → $d$ with $d = 768$, GELU; the weights and bias of the last layer are initialized to zero |
| Learning rate | 1e-4 for the two MLPs, 1e-6 for the two encoders |

### C. Query Encoding Comparison

All three controls build on SigLIP2 base with the same loss and random seed and are trained for 20k steps; the scores are nDCG@10 averaged over the three test galleries of WhatWhereBench. Two controls whose scores differ by no more than 0.009 cannot be told apart.

| Query encoding | nDCG@10 |
|---|---|
| JSON text, text positions extended to 128 | 0.513 |
| Separate encoding, text positions extended to 128 | 0.526 |
| Separate encoding, the original 64 positions (ours) | **0.534** |

JSON text means that the box and the description are written as one JSON string, which is fed to the text encoder as a whole. The JSON string is over twenty tokens longer than the description alone, so the text position embeddings are extended from 64 to 128 by linear interpolation, following Long-CLIP [^zhang_longclip]. Separate encoding is 0.012 higher than JSON text; leaving the text positions unextended does not lower the score (+0.009).

### D. Training Data Details

The prompt of the annotation model and its output for the training image of Figure 5 are given below. A label carries the index of the element among those with the same name, as in `<woman 1>`.

```text
[system]
You produce a complete structured design description from an image. Return only valid JSON in the requested full schema.

[user]
<image>
Generate the complete JSON containing elements. Every item must contain label, bbox in xyxy_1000 coordinates, and desc.
```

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

We sample $m = 4$ elements per image and build one query from each. With probability 1/3 the window is the tight box as is; otherwise its width and height are enlarged at random by 5%–90%. The style of the description is drawn at the proportions of the table below.

| Style | Share | How it is made |
|---|---|---|
| Full description | 25% | The desc of the annotation as it is |
| First sentence | 30% | The first sentence of desc |
| Keywords | 35% | 2 words (20%) or 3 words (15%) picked from desc |
| Label | 10% | The label without its number and function words, e.g. flower head |

Keywords are picked as follows: 123 function words and filler words (such as a, the, featuring and positioned) are removed first; if words of the label occur in the description, one of them is kept first, so that the keywords name the element itself; the remaining slots are filled with the other words in descending order of frequency, with color words (25 in total) first among ties and then by order of appearance; finally the picked words are output in their original order. This is how the description of the flower head in Figure 5 became "deep red bloom". All descriptions are lowercased before they enter the text encoder, as in the pretraining of SigLIP2.

The first half of the queries of each image (2 queries) each get a moved window, given by Algorithm 1. Two elements have the same name if their labels share a word; before the comparison, the 11 words a, an, the, of, and, with, in, on, part, group and unit are removed.

{{< media
src="assets/algorithm-1.html"
height="407px"
>}}

### E. Benchmark Details

The table below gives the sizes of the six galleries. Of the 300 questions of each gallery, 180, 90 and 30 have one, two and three "description + box" parts; the description lengths are set separately: 60 questions each use 1 word, 2–3 words and 4–5 words, and the remaining 120 keep the original length.

| Gallery | Original images | Transformed copies | Questions |
|---|---|---|---|
| Flickr30k val | 1,014 | 900 | 300 |
| Flickr30k test | 1,000 | 900 | 300 |
| COCO val | 5,000 | 900 | 300 |
| COCO test | 5,000 | 900 | 300 |
| Mix val | 3,000 | 900 | 300 |
| Mix test | 3,000 | 900 | 300 |

The human blind test has 170 comparisons. In the 108 comparisons where the benchmark scores of the two models differ by 0.05 or more, two raters pick the same side in 83–84% of the cases, a rater and the benchmark pick the same side in 85–86%, and the majority of the three raters agrees with the benchmark in 92%.

### F. Training Curve

Figure 9 shows the score over training steps. After only 2,500 steps the score already exceeds that of Sub-region Search, and this stretch accounts for half of the total gain; the gain then slows down, and the changes after 150k steps can no longer be told apart.

{{< media
src="assets/score-vs-steps.svg"
caption="Figure 9: Score of BBox-SigLIP over training steps (nDCG@10 averaged over the three test galleries). The two dashed lines are the two methods that need no training."
>}}

## Citation

{{< bibtex >}}

## References

[^adobe_findsimilar]: **Adobe.** *Find assets similar to another asset in Adobe Stock*. Adobe Stock Help, 2025, https://helpx.adobe.com/stock/web/search-for-assets/find-similar-assets.html.

[^changpinyo_whatwhere]: **Changpinyo, Soravit, et al.** *Telling the What while Pointing to the Where: Multimodal Queries for Image Retrieval*. 2021. *ICCV*, https://openaccess.thecvf.com/content/ICCV2021/html/Changpinyo_Telling_the_What_While_Pointing_to_the_Where_Multimodal_Queries_ICCV_2021_paper.html.

[^chen_cloc]: **Chen, Hong-You, et al.** *Contrastive Localized Language-Image Pre-Training*. 2025. *ICML*, https://proceedings.mlr.press/v267/chen25ah.html.

[^fu_objembed]: **Fu, Shenghao, et al.** *ObjEmbed: Towards Universal Multimodal Object Embeddings*. 2026. *ICML*, https://proceedings.mlr.press/v306/fu26p.html.

[^furuta_segretrieval]: **Furuta, Ryosuke, Naoto Inoue, and Toshihiko Yamasaki.** *Efficient and Interactive Spatial-Semantic Image Retrieval*. 2018. *MMM*, https://doi.org/10.1007/978-3-319-73603-7_16.

[^istock_copyspace]: **CreativePro.** *iStockphoto Makes it Easy for Designers to Match Copy to Images with New CopySpace Feature*. 2005, https://creativepro.com/istockphoto-makes-it-easy-for-designers-to-match-copy-to-images-with-new-copyspace-feature/.

[^jackl_dynamic]: **Jäckl, Bastian, et al.** *Dynamic Sub-region Search in Homogeneous Collections Using CLIP*. 2025. *SISAP*, https://doi.org/10.1007/978-3-032-06069-3_9.

[^jackl_static]: **Jäckl, Bastian, et al.** *Experimental Evaluation of Static Image Sub-Region-Based Search Models Using CLIP*. 2025. *SISAP*, https://doi.org/10.1007/978-3-032-06069-3_12.

[^jarvelin_ndcg]: **Järvelin, Kalervo, and Jaana Kekäläinen.** *Cumulated Gain-Based Evaluation of IR Techniques*. 2002. *TOIS*, https://doi.org/10.1145/582415.582418.

[^jiang_rexthinker]: **Jiang, Qing, et al.** *Rex-Thinker: Grounded Object Referring via Chain-of-Thought Reasoning*. 2026. *ICLR*, https://proceedings.iclr.cc/paper_files/paper/2026/hash/f6770316cf8aa1524f6282d6a147dd0d-Abstract-Conference.html.

[^kamath_mdetr]: **Kamath, Aishwarya, et al.** *MDETR – Modulated Detection for End-to-End Multi-Modal Understanding*. 2021. *ICCV*, https://openaccess.thecvf.com/content/ICCV2021/html/Kamath_MDETR_-_Modulated_Detection_for_End-to-End_Multi-Modal_Understanding_ICCV_2021_paper.html.

[^karpathy_splits]: **Karpathy, Andrej, and Li Fei-Fei.** *Deep Visual-Semantic Alignments for Generating Image Descriptions*. 2015. *CVPR*, https://openaccess.thecvf.com/content_cvpr_2015/html/Karpathy_Deep_Visual-Semantic_Alignments_2015_CVPR_paper.html.

[^karpukhin_dpr]: **Karpukhin, Vladimir, et al.** *Dense Passage Retrieval for Open-Domain Question Answering*. 2020. *EMNLP*, https://aclanthology.org/2020.emnlp-main.550/.

[^kloda_data]: **Kloda, Vojtěch, Jakub Lokoč, and Bastian Jäckl.** *User Study Results on Localized Sub-Region Search in Homogeneous Marine Collections*. 2026. *Zenodo*, https://zenodo.org/records/21258545.

[^kloda_subregion]: **Kloda, Vojtěch, et al.** *A User Study on Localized Sub-Region Search in Homogeneous Marine Collections*. 2026. *Information Systems*, https://doi.org/10.1016/j.is.2026.102774.

[^li_glip]: **Li, Liunian Harold, et al.** *Grounded Language-Image Pre-training*. 2022. *CVPR*, https://openaccess.thecvf.com/content/CVPR2022/html/Li_Grounded_Language-Image_Pre-Training_CVPR_2022_paper.html.

[^lin_coco]: **Lin, Tsung-Yi, et al.** *Microsoft COCO: Common Objects in Context*. 2014. *ECCV*, https://doi.org/10.1007/978-3-319-10602-1_48.

[^liu_groundingdino]: **Liu, Shilong, et al.** *Grounding DINO: Marrying DINO with Grounded Pre-training for Open-Set Object Detection*. 2024. *ECCV*, https://doi.org/10.1007/978-3-031-72970-6_3.

[^mai_spatialsemantic]: **Mai, Long, et al.** *Spatial-Semantic Image Search by Visual Feature Synthesis*. 2017. *CVPR*, https://openaccess.thecvf.com/content_cvpr_2017/html/Mai_Spatial-Semantic_Image_Search_CVPR_2017_paper.html.

[^minderer_owlvit]: **Minderer, Matthias, et al.** *Simple Open-Vocabulary Object Detection*. 2022. *ECCV*, https://doi.org/10.1007/978-3-031-20080-9_42.

[^peng_kosmos2]: **Peng, Zhiliang, et al.** *Grounding Multimodal Large Language Models to the World*. 2024. *ICLR*, https://proceedings.iclr.cc/paper_files/paper/2024/hash/e112a4671e8779aa9f640a0e3f81bd26-Abstract-Conference.html.

[^peng_spec]: **Peng, Wujian, et al.** *Synthesize, Diagnose, and Optimize: Towards Fine-Grained Vision-Language Understanding*. 2024. *CVPR*, https://openaccess.thecvf.com/content/CVPR2024/html/Peng_Synthesize_Diagnose_and_Optimize_Towards_Fine-Grained_Vision-Language_Understanding_CVPR_2024_paper.html.

[^petapixel_shutterstock]: **PetaPixel.** *Shutterstock's Composition Aware AI Photo Search Uses Deep Learning*. 2017, https://petapixel.com/2017/10/13/shutterstocks-composition-aware-ai-photo-search-uses-deep-learning/.

[^ponttuset_localized]: **Pont-Tuset, Jordi, et al.** *Connecting Vision and Language with Localized Narratives*. 2020. *ECCV*, https://doi.org/10.1007/978-3-030-58558-7_38.

[^radford_clip]: **Radford, Alec, et al.** *Learning Transferable Visual Models From Natural Language Supervision*. 2021. *ICML*, https://proceedings.mlr.press/v139/radford21a.html.

[^ranzinger_patent]: **Ranzinger, Mike, and Heath Hohwald.** *Composition Aware Image Querying*. 2019. *US Patent 10,503,775 B1*, https://patents.google.com/patent/US10503775B1/en.

[^sangkloy_taskformer]: **Sangkloy, Patsorn, et al.** *A Sketch is Worth a Thousand Words: Image Retrieval with Text and Sketch*. 2022. *ECCV*, https://doi.org/10.1007/978-3-031-19839-7_15.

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
