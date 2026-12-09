# AI/Vis | Hand Gesture Recognition

## Project overview

How do vision transformers distinguish hand gestures, and what happens when the same gesture appears in a different orientation? We explored these questions using 5,000 images from the HaGRID 30K sample, with 1,000 images each for `call`, `dislike`, `fist`, `four` and `like`.

In **Phase 1**, we examined which gestures DeiT-Tiny confused and how its predictions and confidence changed when we rotated or flipped an image. In **Phase 2**, we compared DeiT-Tiny, DeiT-Small and DeiT-Base to investigate how they represented each gesture internally. Our interactive dashboard brings together training curves, attention maps, gradients and neuron activations so we can compare the models and see how closely the regions they highlight align with the annotated hand.

## [AI interactions](ai-interactions/)

We organized our AI interaction logs by project phase. The [Phase 1 log](ai-interactions/Phase1-Jakub/) documents Jakub's interactions. The [Phase 2 log](ai-interactions/Phase2-Johannes/) collects the prompts most relevant to our experiments and dashboard development.

## Phase 1

### [Phase1-Ai](Phase1-Ai/)

We used **DeiT-Tiny** in Phase 1. The [model folder](Phase1-Ai/model/) contains its configuration and preprocessing settings. The [base results and setup folder](Phase1-Ai/base%20results%20and%20setup/) contains the image IDs for the training, validation and test sets, along with the test logits and embeddings.

- [Jakub's visualizations](Phase1-Ai/visualizations%20Jakub/) explore how rotations and other image transformations affected predictions. He also used clustering to identify patterns in model behavior.
- [Albin's visualizations](Phase1-Ai/visualizations%20Albin/) examine prediction confidence and use confusion matrices to show which gestures the model confused.

### [Phase1-NoAI](Phase1-NoAI/)

We used a local copy of the **HaGRID 30K** sample containing the same images as the AI-assisted workflow. The [Data folder](Phase1-NoAI/Data/) contains the collected annotations, image metadata and class labels in CSV format.

The file `hagrid-sample-30k-384p/annotations_df.parquet` was particularly important for our presentation. It contains the hand bounding boxes we used throughout our visualizations.

We prepared the data in a [Jupyter notebook](Phase1-NoAI/Data_handling.ipynb), tested [bounding-box estimators](Phase1-NoAI/Image_box_estiamator.ipynb) and wrote [helper functions](Phase1-NoAI/Image_handling.py) for image processing. We also explored whether [large language models could estimate missing ages](Phase1-NoAI/missing_age.ipynb) to supplement the image metadata.

Separate notebooks cover [training](Phase1-NoAI/Training.ipynb), [testing](Phase1-NoAI/Testing.ipynb) and [experiments with UMAP](Phase1-NoAI/UMAP.ipynb).

## Phase 2

### [Phase2-AI](Phase2-AI/)

We compared **DeiT-Tiny**, **DeiT-Small** and **DeiT-Base**. To keep the two workflows separate, we stored a dedicated copy of the CSV files used for training and testing in the [Data folder](Phase2-AI/Data/).

#### [Experiments](Phase2-AI/Experiments/)

We investigated learning dynamics, learned representations and neuron activation patterns. We also ran occlusion tests, revisited missing age estimates and continued training and evaluating the models.

We wrote most of the experimental code ourselves, using AI occasionally for coding support. As we worked through the results, we refined the notebooks and adjusted the experiments.

#### [Job inputs](Phase2-AI/job-input/) and [outputs](Phase2-AI/job-output/)

Our local hardware could not handle training DeiT-Base, so we created a Dockerfile and ran the training job on Hugging Face. The input folder contains the training scripts and CSV files. The output folder contains the recorded training and validation results.

#### [ViT dashboard](Phase2-AI/vit_dashboard/)

[Dash_app.py](Phase2-AI/Dash_app.py) sits at the top level of `Phase2-AI` and launches the dashboard shown in our presentation. We used generative AI to write most of the dashboard code.

The `vit_dashboard` folder contains the supporting scripts. Its local `images/` directory holds the images displayed in the dashboard.

| Script | Purpose |
| --- | --- |
| [attention.py](Phase2-AI/vit_dashboard/attention.py) | Extracts attention maps and computes spatial moments to describe the center and spread of attention. |
| [extract_neurons.py](Phase2-AI/vit_dashboard/extract_neurons.py) | Identifies the relevant network layers and extracts neuron activations. |
| [gradients.py](Phase2-AI/vit_dashboard/gradients.py) | Computes gradient and Grad-CAM++ maps. |
| [plot.py](Phase2-AI/vit_dashboard/plot.py) | Plots neuron activation patterns across the three models. |
| [prepare.py](Phase2-AI/vit_dashboard/prepare.py) | Prepares the images, training history and activation data for use on another computer. |
| [rebuild.py](Phase2-AI/vit_dashboard/rebuild.py) | Regenerates the dashboard data from the trained models and test images. |

### [Phase2-NoAI](Phase2-NoAI/)

This folder contains the [data tables](Phase2-NoAI/Data/) and [Jakub's Phase 2 visualizations](Phase2-NoAI/Jakub2Viz/). We kept the HaGRID 30K dataset, the team's best model, the other models we tested and their checkpoints locally. These files are excluded from the repository.

Phase 1 - AI-assisted (Jakub, Albin)

Jakub: Finetuned the model and got 87.1% accuracy on test set. Created color perturbations and image rotations sets and ran the model on them. Found that color perturbations lose over 10% in accuracy with class 'call' taking the biggest hit, and image rotation accuracy drops to between 25-30% and 'dislike' class becomes heavily overclassified. When comparing right hand to left hand attribute, in image rotations the class 'dislike' shows the highest imbalance in accuracy. In color perturbations the most overclassified class was "like".

Albin: Also found the "dislike" overclassification in image rotations. Furthermore, investigated the probability of predicted class between original and rotated images and found that for original images, the higher the probability of the predicted class, the higher the accuracy, but for rotated the accuracy stays mostly flat regardless of the probability and then suddenly starts dropping from 0.9 probability upwards.

Phase 2 - NoAI (Jakub, Albin)

Jakub: Constructed attention maps between original and rotated images to check if the regions of attention are similar even if the accuracy of rotated images tanked. Found that the mean overlap of the top15% of attention regions is roughly 0.6 for DICE coefficient and Overlap coefficient and slightly lower for IoU which is the harshest metric. So the model wasnt completely confused when the images were rotated, just its classification power dropped since it isnt naturally rotation invariant. Furhtermore compared the class embeddings between original and vertically rotated images and found that after rotation the class clusters in PCA space are lost and the embeddings converge in one region. The centroids of classes come closer together and specifically the classes 'call' and 'like' move the most in the PCA space and thus become less distinct which is seen on their respective accuracies which are the lowest between all classes and they also become the least predicted classes.