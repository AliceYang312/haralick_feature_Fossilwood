# Wood specimen damage classification

## Overview
Classifies wood cross-section images as damaged or undamaged, comparing a classical texture-feature pipeline against a deep learning approach, and stress-testing both against image blur and out-of-distribution data. Developed as part of GWU Physics Department research.

## Data
Wood specimen images cut at multiple sizes (1mm-9mm cuts), labeled damaged/undamaged. A separate "robot" test set, collected under different conditions, was used to evaluate generalization beyond the original data distribution.

## Approach

### 1. Classical pipeline: Haralick texture features
- Extracted Haralick texture features (13 features, averaged across 4 directions of adjacency) from grayscale wood images using `mahotas`
- Selected features via correlation analysis and logistic regression p-values, cross-checked with an exhaustive itertools subset search over feature combinations
- Compared 8 classifiers (logistic regression, decision tree, random forest, XGBoost, LightGBM, SVM, KNN, Gaussian Naive Bayes) via grid search with stratified 5-fold CV, optimizing for balanced accuracy
- Visualized feature distributions (damaged vs. undamaged) with KDE histograms, highlighting statistically significant features

### 2. Robustness: data augmentation and ensembling
- Applied Gaussian blur at increasing kernel sizes to simulate image-quality degradation, regenerating Haralick features on blurred images and adding them to training data
- Re-ran the full 8-classifier comparison on the augmented data; built a `VotingClassifier` ensemble combining all 8 tuned models
- Repeated each evaluation 5 times to compute mean accuracy and standard deviation (error bars) across a blur-size sweep from 1-31 pixels (~0-0.19mm)
- Applied the trained ensemble in a sliding-window scan across full-resolution wood images, producing a spatial damage-probability heatmap overlaid on the original image

### 3. Deep learning: ResNet50 from scratch
- Trained ResNet50 (no pretrained weights) end-to-end on raw wood images for binary damage classification, bypassing manual feature engineering
- Experimented across image resolution (224x224 vs. 900x900), batch size, learning rate, and regularization (dropout, batch normalization, L2, data augmentation via random rotation/zoom)
- Evaluated each configuration on both the standard held-out test set and the out-of-distribution "robot" test set to assess real-world generalization

## Results

**Classical pipeline:** Without augmentation, classifier accuracy peaked at minimal blur (~80-89% accuracy at blur size 1) and degraded sharply by blur size 5 across all 8 classifiers. Blur-based augmentation extended the range of blur sizes over which classifiers maintained strong accuracy (best classifiers held 75-85% accuracy through blur size ~0.10mm, vs. sharp degradation past blur size ~0.02mm without augmentation). The ensemble model showed the most stable accuracy (~80-85%) across the low-to-mid blur range before degrading past approximately 0.125mm blur.

**Deep learning:** The best ResNet50 configuration (384-unit dense head, light L2 regularization, batch normalization, dropout) reached **92.5-93.6% test accuracy**, exceeding the classical pipeline's peak performance. However, performance on the out-of-distribution "robot" test set was substantially lower (49-83% depending on configuration), revealing a real generalization gap between the training distribution and a different real-world image source — a result that's at least as informative as the headline accuracy number.

**Full-image segmentation:** The ensemble model, applied via sliding-window scanning, successfully produced spatially-resolved damage predictions across full wood images, demonstrating the pipeline's applicability beyond single pre-cropped specimen classification.

## How to run
Originally developed in Google Colab with data mounted from Google Drive.
1. Update data paths (currently Google Drive paths) to point to your local image directory
2. Install dependencies: `pip install opencv-python mahotas pandas numpy scikit-learn xgboost lightgbm seaborn matplotlib statsmodels tensorflow`
3. Run scripts in order: `Step1_train_test_split.py` through `Step6_Histograms.py` for the classical pipeline, then `augmentation.ipynb`, `Augmented_curve_error.ipynb`, `ensemble.ipynb`, `ensemble_curve_error.ipynb` for the robustness/ensemble extensions, then the ResNet50 notebook for the deep learning comparison
4. Use `curve_plot_acc.py` to regenerate the three-panel blur-robustness comparison chart

## Status
Completed as part of GWU Physics Department research. Exploratory in structure — reflects an iterative research process (multiple model configurations, regularization experiments) rather than a single polished pipeline.

## Tech stack
Python, OpenCV, mahotas, scikit-learn, XGBoost, LightGBM, TensorFlow/Keras (ResNet50), pandas, seaborn, matplotlib
