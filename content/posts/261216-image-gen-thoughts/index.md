---
date: '2026-12-16T19:08:25+08:00'
title: 'Some Informal Thoughts on Image Generation'
author:
  - Elliot Shichao Song
summary: 'With JSON prompts, the diffusion renderer is just a transcriber. Large boxes get sparser text, and models differ mostly in large boxes and the background. Stronger models draw more detail, and sharper training images give sharper outputs. Beauty has no single standard, arena votes carry demographic bias, and aesthetic reward models mostly measure prompt following. A 9B reward model gets close to a GPT judge, but using it directly for RL gets gamed; retrieval from high-quality seed images may be more efficient.'
cover:
  image: "assets/whale-and-goldfish-cover.webp"
  relative: true
  alt: "A flat blue whale and an intricately engraved goldfish face each other in two red bounding boxes."
  caption: "A whale and a goldfish, each in its own box. (generated with [ChatGPT Images](https://chatgpt.com/))"
tags:
  - text-to-image
  - diffusion
  - json-prompt
  - training-data
  - reward-model
  - evaluation
math: true
---

Here are some observations and informal thoughts. Some come from experiments; some are only intuition.

## The Diffusion Renderer Is a Transcriber

Today, diffusion has been reduced to nothing more than a tool for the LLM. JSON-guided generation, the most popular approach right now, pushes this further: the diffusion renderer does little more than copy the JSON prompt. Whatever the JSON prompt says, it draws.

So:

- Imagination and style are the job of prompt enhancement, not of diffusion.
- A strong diffusion renderer is insensitive to rejection sampling; online RL is not worth its cost either.

## Large Boxes Get Sparser Text, and Models Differ Mostly in Large Boxes and the Background

In JSON-guided generation, if a large BBox and a small BBox get text conditions of similar length, the model is supervised unevenly across large and small boxes. Large boxes and the background tend to come out flat.

{{< media
src="assets/text-density.svg"
caption="Figure 1: Each box in the JSON prompt gets a description of about the same length, roughly 50 words. The same amount of text lands densely on a small box and sparsely on a large one."
>}}

Models also differ mostly in these places. Give the same JSON prompt to two models: the amount of detail differs by only 10% in the smallest boxes, by 21% in the largest, and by 25% in the background.

## Stronger Models Draw More Detail

We can measure detail by how hard an image is to compress as JPEG: resize the image to a long side of 1024, save it as a JPEG at quality 90, and count the bytes per pixel.

$$
D(I) = \frac{\mathrm{bytes}\big(\mathrm{JPEG}_{q=90}(I_{1024})\big)}{W_{1024} \times H_{1024}}
$$

where \(I_{1024}\) is the resized image, and \(W_{1024}\) and \(H_{1024}\) are its width and height.

On Design Arena [^design_arena], compare a very strong model with weaker ones ranked a dozen or more places below it, and the strong model most likely has more detail.

## Sharper Training Images, Sharper Outputs

Sharpness is a very useful metric: halve the grayscale image, scale it back to its original size, and see how much each pixel changes on average. The more is lost, the sharper the original. It must be compared between images of the same resolution.

$$
S(I) = \sqrt{\frac{1}{HW}\sum_{x,y}\Big(I(x,y) - \big[\mathrm{up}_{2}\big(\mathrm{down}_{2}(I)\big)\big](x,y)\Big)^{2}}
$$

where \(I\) is the grayscale image with values 0–255, \(H\) and \(W\) are its height and width, and \(\mathrm{down}_{2}\) and \(\mathrm{up}_{2}\) both use bicubic interpolation.

Split one set of real images into two halves by sharpness and fine-tune on each: the sharper half gives outputs that are 22% sharper, on 70 of 80 prompts.

{{< media
src="assets/toes-sharpness.jpg"
caption="Figure 2: Left: diffusion fine-tuned on training images of lower sharpness. Right: diffusion fine-tuned on training images of higher sharpness."
>}}

Training on images of low sharpness can lead to fake high-resolution outputs. If generated images look blurry, check the distribution of this metric in the training set.

## Beauty Has No Single Standard, and Arena Votes Carry a Strong Demographic Bias

Even on a question like “which image has more detail”, three people agree pairwise only 68–73% of the time, let alone on what is beautiful. However the prompt is changed, a GPT judge cannot learn one curator's taste in faces (best AUROC 0.72).

Among Design Arena's anime and cartoon prompts, Western 2D alone accounts for 37.5%. That is clearly shaped by demographics, and most other arenas have similar problems.

An arena carries demographic bias by nature, and artistic preference is itself heavily shaped by that bias. So these votes hardly reflect the ability of image-gen models, especially the top ones.

## Today's Aesthetic Reward Models Mostly Measure Prompt Following

When prompt adherence is equal, they cannot tell good from bad. For example, 85.7% of the verdicts of UnifiedReward-Think [^wang_unifiedreward] agree with “the image that follows the prompt better”, and only 3.7% are actually decided by aesthetics.

Design Arena voters also care most about following the prompt.

## A 9B Reward Model Gets Close to a GPT Judge; Sum Sub-Scores for the Total

If you want to build a thinking reward model, Qwen3.5-9B is a good place to start. On the ordering within one prompt, the trained reward model agrees with the GPT judge as much as 83% of the time (the judge agrees with its own rerun 91%). Used to rank 66 models from Design Arena's anime and cartoon battles, it correlates at 0.77 with the human votes (close to a panel of human raters), but only at 0.27 among the top 14 models.

And always have the judge score sub-items and sum them:

{{< media
src="assets/subscore-judge.svg"
caption="Figure 3: The judge scores five sub-items, and their sum is the total."
>}}

## Using a Reward Model Directly for RL Gets Gamed; Picking Images and Fine-Tuning Does Not Collapse

On MOSS-Image [^mosi_moss], I ran RL with an in-house reward model: at a learning rate of 3e-4, every image turned into warm pink watercolor and lost what the prompt asked for; at 3e-5 it went the same way, only more slowly.

## High-Quality Seed Images Retrieve High-Quality Images of the Same Kind

The score of a seed image and the mean score of the images it retrieves correlate at 0.83. Of the images retrieved by seeds scored 9, 82% score 8 or above; for seeds scored 6 or below it is only 8% (3,131 images, scored by a GPT judge).

## Citation

{{< bibtex >}}

## References

[^design_arena]: **Design Arena.** *Design Arena*. 2026, https://www.designarena.ai/.

[^mosi_moss]: **MOSI.AI.** *MOSS-Image Technical Report*. 2026. *arXiv*, https://arxiv.org/abs/2610.23374.

[^wang_unifiedreward]: **Wang, Yibin, et al.** *Unified Multimodal Chain-of-Thought Reward Model through Reinforcement Fine-Tuning*. 2025. *arXiv*, https://arxiv.org/abs/2505.03318.
