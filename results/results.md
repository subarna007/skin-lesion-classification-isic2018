| Model | Accuracy | Balanced accuracy | Macro-F1 | Macro-AUC | Melanoma sensitivity | DF sensitivity |
|---|---|---|---|---|---|---|
| ResNet-50 baseline (224 px) | 0.747 (0.720-0.773) | 0.713 (0.652-0.773) | 0.609 | 0.932 (0.915-0.946) | 0.622 (0.533-0.713) | 0.542 |
| ConvNeXt-Tiny (384 px) | 0.786 (0.759-0.809) | 0.767 (0.712-0.819) | 0.725 | 0.966 (0.956-0.974) | 0.821 (0.750-0.881) | 0.667 |

Test set: 1,508 images, a held-out split grouped by lesion. Brackets are 95% bootstrap intervals from 1,000 resamples of the 1,120 test lesions (all images of a drawn lesion kept together).

Melanoma screening view (flag when P(MEL) is above a threshold fixed on the validation set):

| Model | Threshold | Test sensitivity | Test specificity | Melanoma AUC |
|---|---|---|---|---|
| ResNet-50 baseline | 0.067 | 0.910 (0.859-0.959) | 0.636 | 0.869 |
| ConvNeXt-Tiny | 0.217 | 0.942 (0.907-0.975) | 0.755 | 0.933 |
