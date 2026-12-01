# From Binary Masks to Alpha Mattes for Sharper Portrait Cut-outs

This is an ongoing project, so the results below are those obtained so far, and this page will grow as the work continues.

The project builds on [A Lightweight EfficientNet U-Net for Background Removal](https://github.com/YounesToukal/efficientnet-unet-background-removal), in which a small architecture pretrained on ImageNet removes the background of portraits by predicting a binary mask at 320 × 320 and reaches an IoU of 0.982 on P3M-10k [1]. Such a high score, however, hides what matters most in a cut-out. At 320 × 320, the best architectures differ by less than 0.003 IoU, while the errors that a viewer notices lie along the edges of the person, in the hair and at the original resolution of the photo, where a binary mask cannot describe the pixels that the person only partly covers.

This study therefore evaluates every architecture at the original resolution of each test image, with the matting metrics of P3M-10k [1] and with Boundary IoU [2], and asks two questions in turn. The first is whether a stronger segmentation architecture, with a larger pretrained encoder and a richer decoder, gives better cut-outs, which the study tests with two segmentation architectures called S1 and S2. The second is whether replacing the binary mask by a soft alpha matte, which gives the opacity of the person at every pixel, improves the cut-outs further, which the study tests with two matting architectures called M1 and M2.

So far, the answer to the first question is modest and the answer to the second is clear. A larger encoder alone, in S1, brings no gain, and the richer decoder of S2 lowers the total error of the cut-out (SAD) only from 12.86 to 11.25 on the test set with blurred faces, whereas M1, the first matting architecture, lowers it to 9.72, which is 24% below the EfficientNet U-Net, and makes the edges markedly sharper. M2 refines the edges further at the original resolution, but it also fails on a small group of portraits with unblurred faces, which is the question that the work is now focused on.

## Architectures

The study builds four architectures on top of the EfficientNet U-Net, each adding one idea to the previous one, so that the effect of every idea can be read from the difference between two consecutive architectures. The first two, S1 and S2, still predict a binary mask, while the last two, M1 and M2, predict an alpha matte.

S1 keeps the decoder of the EfficientNet U-Net and replaces its encoder with ConvNeXt-Tiny [3], a modern convolutional network pretrained on ImageNet that brings the model to 34.3 M parameters, about four times the 8.2 M of the EfficientNet U-Net. S2 then strengthens the decoder in three ways, shown in purple in Figure 1. Pyramid pooling [4] adds to the deepest features their averages over grids of 1, 2, 3 and 6 cells, which gives the decoder a view of the whole image. Attention gates [5] then let the deeper features decide, pixel by pixel, how much of each skip connection passes. Finally, an image reference inspired by BiRefNet [6] feeds every decoder level with the original pixels, rearranged without loss by pixel unshuffle, instead of a blurred and downsampled version of the image.

<p align="center"><img src="images/segmentation_architectures.png" width="80%" alt="The segmentation architectures S1 and S2"></p>

<p align="center"><em>Figure 1. The segmentation architectures S1 and S2, where S2 adds the purple blocks to S1. As in the EfficientNet U-Net, decoder levels 2 to 5 also predict a mask of their own during training, as deep supervision.</em></p>

M1 turns S2 into a matting architecture, following GFM [7] and P3M-Net [1], as the top row of Figure 2 shows. Its glance head classifies every pixel as background, transition or foreground, which locates the person, and its focus head predicts the alpha of the transition band, which tells how much of each edge pixel belongs to the person. The two are fused into one alpha matte that keeps the foreground, removes the background and uses the focus prediction in between. Since M1 sees the image at 512 × 512, fine details such as single hairs are lost before the architecture sees them, which motivates M2. In the spirit of Background Matting V2 [8], M2 adds the refiner of the bottom row, which cuts 96 × 96 patches from the original image around the predicted edges and re-predicts their alpha at full resolution, using the matte and the features of M1 resampled onto each patch.

<p align="center"><img src="images/matting_architectures.png" width="80%" alt="The matting architectures M1 and M2"></p>

<p align="center"><em>Figure 2. The matting architectures M1, on the top row, and M2, which adds the refiner of the bottom row in purple.</em></p>

## Training and Evaluation

All four architectures follow the protocol of the EfficientNet U-Net, with batches of 10 images split over two GPUs, Adam with a learning rate of 1e-4 and 20 epochs, and they use the same 500 held-out training images to choose their best epoch. S1 and S2 are trained at 320 × 320 with the loss of the EfficientNet U-Net and keep the epoch with the highest IoU. M1 and M2 are trained on the high-resolution images, and their loss adds cross-entropy on the trimap for the glance head, an L1 loss on the transition band for the focus head, and L1 and Laplacian [9] losses on the fused matte, to which M2 adds the same two losses on its full-resolution patches. The ground-truth trimap comes from the alpha matte, by eroding the foreground and dilating everything that is not background by 11 pixels, and the matting architectures keep the epoch with the lowest validation loss.

Every trained model is then evaluated at the original resolution of each test image. The segmentation architectures see the image at 320 × 320 before their probability map is upsampled, while the matting architectures see it at 512 × 512 and M2 then refines its edges at the original resolution. The scores follow the official P3M code [1], so that they can be compared with published results. SAD sums the absolute error of the matte over the whole image, MSE averages its square, Grad and Conn measure errors in the gradient and in the connectivity of the matte [10], and SAD-T restricts SAD to the transition band of the ground-truth trimap. Two mask scores complete them, the IoU of the matte thresholded at 0.5 and its Boundary IoU [2], which only counts the pixels lying within 2% of the image diagonal from the contour and therefore focuses on the edges.

## Results

Tables 1 and 2 report the scores on the two test sets of P3M-10k, P3M-500-P, whose faces are blurred like those of the training images, and P3M-500-NP, whose faces are not.

| Architecture | Parameters | SAD ↓ | MSE ×10³ ↓ | Grad ↓ | Conn ↓ | SAD-T ↓ | IoU ↑ | Boundary IoU ↑ |
|---|---|---|---|---|---|---|---|---|
| U-Net | 31.0 M | 45.22 | 15.41 | 26.19 | 41.51 | 14.88 | 0.9354 | 0.7136 |
| U²-Net | 44.0 M | 31.25 | 10.15 | 24.39 | 29.23 | 14.88 | 0.9561 | 0.7514 |
| EfficientNet U-Net | 8.2 M | 12.78 | 3.59 | 19.12 | 12.22 | 9.31 | 0.9807 | 0.8484 |
| S1 (ConvNeXt encoder) | 34.3 M | 12.86 | 3.70 | 19.67 | 12.44 | 9.56 | 0.9802 | 0.8422 |
| S2 (S1 + new decoder) | 37.6 M | 11.25 | 3.32 | 18.64 | 10.83 | 8.94 | 0.9824 | 0.8596 |
| M1 (S2 + matting) | 37.6 M | 9.72 | **2.75** | 14.60 | 9.32 | 7.60 | **0.9857** | **0.8834** |
| M2 (M1 + refiner) | 37.7 M | **9.32** | 3.13 | **13.41** | **9.08** | **6.17** | 0.9850 | 0.8805 |

<p align="center"><em>Table 1. Scores at the original resolution on P3M-500-P, where the best score of each column is in bold.</em></p>

| Architecture | Parameters | SAD ↓ | MSE ×10³ ↓ | Grad ↓ | Conn ↓ | SAD-T ↓ | IoU ↑ | Boundary IoU ↑ |
|---|---|---|---|---|---|---|---|---|
| U-Net | 31.0 M | 47.07 | 15.43 | 26.05 | 43.40 | 16.54 | 0.9443 | 0.7118 |
| U²-Net | 44.0 M | 33.48 | 10.47 | 24.89 | 31.09 | 16.83 | 0.9586 | 0.7427 |
| EfficientNet U-Net | 8.2 M | 15.03 | 4.29 | 19.53 | 14.31 | 10.95 | 0.9789 | 0.8409 |
| S1 (ConvNeXt encoder) | 34.3 M | 15.00 | 4.23 | 20.17 | 14.43 | 10.97 | 0.9786 | 0.8317 |
| S2 (S1 + new decoder) | 37.6 M | 14.26 | 4.10 | 18.57 | 13.65 | 10.23 | 0.9809 | **0.8539** |
| M1 (S2 + matting) | 37.6 M | **13.87** | **3.79** | 14.76 | **13.34** | 8.61 | **0.9834** | 0.8469 |
| M2 (M1 + refiner) | 37.7 M | 17.46 | 6.71 | **13.69** | 17.08 | **6.63** | 0.9783 | 0.8116 |

<p align="center"><em>Table 2. Scores at the original resolution on P3M-500-NP, where the best score of each column is in bold.</em></p>

Figure 3 follows the total error of the cut-out from one architecture to the next, which shows at a glance where each idea helps.

<p align="center"><img src="images/sad_by_architecture.png" width="80%" alt="SAD of each architecture of the study on both test sets"></p>

<p align="center"><em>Figure 3. SAD of each architecture of the study on both test sets, in the order in which the architectures build on each other. U-Net and U²-Net, whose SAD is above 30, are left out to keep the scale readable.</em></p>

The answer to the first question comes in two steps. Replacing the encoder alone changes almost nothing, since S1 scores within 0.1 SAD of the EfficientNet U-Net on both test sets despite having four times as many parameters, which suggests that the encoder was not the bottleneck. The new decoder of S2 does help, lowering SAD from 12.86 to 11.25 on P3M-500-P and from 15.00 to 14.26 on P3M-500-NP, and raising Boundary IoU by about 0.02. These gains are much easier to see at full resolution than at 320 × 320, where the IoU of the EfficientNet U-Net, S1 and S2 on P3M-500-P all lie between 0.982 and 0.984.

Matting answers the second question more clearly. Compared with S2, on which it is built, M1 lowers SAD to 9.72 on P3M-500-P and its gradient error from 18.64 to 14.60, so its mattes are both more accurate and smoother along the edges, and its SAD is 24% lower than that of the EfficientNet U-Net. Splitting the error into the part on the edge band and the part away from the edges, as in Figure 4, shows where this gain comes from. On P3M-500-P, most of the gain of M1 over S2 lies on the edge band, exactly where a binary mask cannot represent partial coverage, and on P3M-500-NP the edge band improves even more, while the error away from the edges grows.

<p align="center"><img src="images/error_split.png" width="80%" alt="SAD of each architecture split into the error on the edge band and the error away from the edges"></p>

<p align="center"><em>Figure 4. SAD of each architecture of the study, split into the error inside the transition band of the ground-truth trimap (SAD-T) and the error away from the edges.</em></p>

The same split also explains the behaviour of M2. Working at the original resolution sharpens the edges further, so M2 reaches the lowest SAD-T and gradient error of all architectures on both test sets, with SAD-T falling from 7.60 to 6.17 on P3M-500-P and from 8.61 to 6.63 on P3M-500-NP. On P3M-500-NP, however, its error away from the edges more than doubles, which raises its total SAD to 17.46. Figure 5 compares M1 and M2 portrait by portrait on this test set and shows that the problem is not general. M2 still scores better than M1 on 310 of the 500 portraits, and the whole increase comes from about 20 of them, on which M2 misjudges large regions far from the edges. Without these portraits, M1 and M2 score almost the same, with a mean SAD of 13.57 and 13.62.

<p align="center"><img src="images/m1_vs_m2.png" width="80%" alt="SAD of M1 and M2 on every portrait of P3M-500-NP"></p>

<p align="center"><em>Figure 5. SAD of M1 and M2 on every portrait of P3M-500-NP, on logarithmic axes. Points below the dashed diagonal are portraits on which M2 does better.</em></p>

Finally, the comparison between the two test sets changes with matting. At 320 × 320, the segmentation architectures scored about the same on blurred and unblurred faces, whereas at full resolution every architecture does worse on P3M-500-NP, and the gap grows from 2.2 SAD for the EfficientNet U-Net to 4.1 for M1 and 8.1 for M2. Matting therefore seems more sensitive than segmentation to the unblurred faces it never saw during training, which is the problem that the authors of P3M-10k address with their copy-and-paste strategy [11].

## Ongoing Work

The work now focuses on the cause of the failures of M2. The notebook `3_segmentation_and_matting.ipynb` already scores M2 twice more on the same weights, once with its refiner turned off and once with the output of the refiner kept only on the transition band. If the failures remain without the refiner, they come from the glance head, which M2 trains separately from M1. If they disappear, limiting the refiner to the edges should fix them without any new training. Beyond this, each architecture has been trained only once, S2 adds its three decoder changes at the same time, and the results have not yet been placed next to the published scores of P3M-Net, so repeated runs, an ablation of the decoder and that comparison will make the conclusions firmer.

## Reproducing the Results

The study runs on Kaggle in three notebooks. The first one, [`1_prepare_data.ipynb`](notebooks/1_prepare_data.ipynb), runs on CPU with Internet turned on. It downloads P3M-10k from the link of its official repository, which means accepting its [release agreement](https://jizhizili.github.io/files/p3m_dataset_agreement/P3M-10k_Dataset_Release_Agreement.pdf), and prepares it both at 320 × 320 and at high resolution, after which its output becomes a private Kaggle dataset through **Output** and **New Dataset**. The second one, [`2_baselines.ipynb`](notebooks/2_baselines.ipynb), trains and scores the EfficientNet U-Net, U²-Net and U-Net on two T4 GPUs with that dataset as an input. The third one, [`3_segmentation_and_matting.ipynb`](notebooks/3_segmentation_and_matting.ipynb), then trains and scores S1, S2, M1 and M2 and draws the figures, with both the dataset and the output of `2_baselines` as inputs. When a version ends with `NOT FINISHED` because of Kaggle's 12-hour limit, adding its output as an input and running **Save & Run All** again continues the work where it stopped.

The tests run on CPU with a small fake copy of P3M-10k. They check that both kinds of training, segmentation and matting, end with exactly the same weights whether or not they are paused, that the two versions of the data hold out the same training images, that the notebooks continue a run from one Kaggle version to the next, and that the notebooks contain the same code as the scripts.

```sh
pip install -r requirements.txt
python -m pytest tests -v
```

The code is organised as follows, with the three notebooks generated from the scripts by `tools/build_notebooks.py`.

```
├── notebooks/
│   ├── 1_prepare_data.ipynb                # download P3M-10k, prepare it at 320 x 320 and at high resolution (Kaggle, CPU)
│   ├── 2_baselines.ipynb                   # train and score the EfficientNet U-Net, U²-Net and U-Net (Kaggle, GPU T4 x2)
│   └── 3_segmentation_and_matting.ipynb    # train and score S1, S2, M1 and M2, draw the figures (Kaggle, GPU T4 x2)
├── prepare_data.py       # P3M-10k zip -> 320 x 320 arrays
├── prepare_fullres.py    # P3M-10k zip -> high-resolution images, alpha mattes and trimaps
├── models.py             # the segmentation architectures, from the EfficientNet U-Net to S2
├── u2net.py              # U²-Net, from its official repository
├── matting.py            # the matting architectures M1 and M2
├── data.py               # 320 x 320 data, augmentation, segmentation loss and metrics
├── data_full.py          # high-resolution data, trimaps and matting loss
├── train.py              # distributed, resumable training of the segmentation architectures
├── train_matte.py        # distributed, resumable training of the matting architectures
├── evaluate.py           # scores at 320 x 320
├── evaluate_full.py      # scores at the original resolution
├── metrics_full.py       # matting metrics and Boundary IoU
├── figures.py            # the figures of this page
├── predict.py            # background removal on your own images
├── tools/build_notebooks.py
└── tests/                # CPU tests on a fake P3M-10k
```

## References

1. J. Li, S. Ma, J. Zhang and D. Tao. Privacy-preserving portrait matting. *ACM Multimedia*, 2021. [arXiv:2104.14222](https://arxiv.org/abs/2104.14222)
2. B. Cheng, R. Girshick, P. Dollár, A. C. Berg and A. Kirillov. Boundary IoU: improving object-centric image segmentation evaluation. *CVPR*, 2021. [arXiv:2103.16562](https://arxiv.org/abs/2103.16562)
3. Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell and S. Xie. A ConvNet for the 2020s. *CVPR*, 2022. [arXiv:2201.03545](https://arxiv.org/abs/2201.03545)
4. H. Zhao, J. Shi, X. Qi, X. Wang and J. Jia. Pyramid scene parsing network. *CVPR*, 2017. [arXiv:1612.01105](https://arxiv.org/abs/1612.01105)
5. O. Oktay et al. Attention U-Net: learning where to look for the pancreas. *MIDL*, 2018. [arXiv:1804.03999](https://arxiv.org/abs/1804.03999)
6. P. Zheng, D. Gao, D.-P. Fan, L. Liu, J. Laaksonen, W. Ouyang and N. Sebe. Bilateral reference for high-resolution dichotomous image segmentation. *CAAI Artificial Intelligence Research*, 2024. [arXiv:2401.03407](https://arxiv.org/abs/2401.03407)
7. J. Li, J. Zhang, S. J. Maybank and D. Tao. Bridging composite and real: towards end-to-end deep image matting. *International Journal of Computer Vision*, 2022. [arXiv:2010.16188](https://arxiv.org/abs/2010.16188)
8. S. Lin, A. Ryabtsev, S. Sengupta, B. Curless, S. Seitz and I. Kemelmacher-Shlizerman. Real-time high-resolution background matting. *CVPR*, 2021. [arXiv:2012.07810](https://arxiv.org/abs/2012.07810)
9. Q. Hou and F. Liu. Context-aware image matting for simultaneous foreground and alpha estimation. *ICCV*, 2019. [arXiv:1909.09725](https://arxiv.org/abs/1909.09725)
10. C. Rhemann, C. Rother, J. Wang, M. Gelautz, P. Kohli and P. Rott. A perceptually motivated online benchmark for image matting. *CVPR*, 2009.
11. S. Ma, J. Li, J. Zhang, H. Zhang and D. Tao. Rethinking portrait matting with privacy preserving. *International Journal of Computer Vision*, 2023. [arXiv:2203.16828](https://arxiv.org/abs/2203.16828)

## License

The code is distributed under the MIT License given in [`LICENSE`](LICENSE), except for [`u2net.py`](u2net.py), which comes from the official U²-Net repository and keeps its Apache License 2.0 ([`LICENSES/U2NET`](LICENSES/U2NET)). The matting metrics in [`metrics_full.py`](metrics_full.py) follow the official P3M code, which is also under the MIT License, and P3M-10k itself is not included but downloaded under its own release agreement.
