Task:

Our goal is to explore and understand model behavior through visual analysis of its inputs and outputs, identifying interesting patterns, common misclassifications, and potential biases. Building on these findings, we will examine the model's internal representations to better understand which visual features it has learned and how these relate to its classification behavior.


Model:

https://huggingface.co/facebook/deit-tiny-patch16-224


Dataset: 

Hand gesture images, 19 classes
original - https://huggingface.co/datasets/cj-mills/hagrid-sample-500k-384p
We decided to use only 5 classes with 1000 samples from each. Includes data: Race, Gender, Leading Hand

Project Structure:

Two workflows: Separated the project into Phase1-Ai (AI-assisted) and Phase1-NoAI.

Data preparation: Used Data_handling.ipynb and Image_handling.py to process and prepare the image dataset.

Missing age imputation: Used an API to estimate missing age values in the dataset (missing_age.ipynb).

Hand detection: Developed bounding box estimation to locate hand regions in images (Image_box_estimator.ipynb).

Model development: Implemented model architecture and training pipelines using model.py and Training.ipynb, with trained models stored separately.

Model evaluation: Used Testing.ipynb to assess classification performance.

Occlusion experiments: Implemented hand and background occlusion tests in occlusion_test.ipynb to investigate which image regions influence predictions.

AI-assisted workflow: Organized model development, preprocessing, training, and team visualizations into dedicated folders under Phase1-Ai.

Documentation: Maintained project documentation, team information, and an AI reflection file (ai-reflection-midpoint.md).

Phase 1 - AI-assisted (Jakub, Albin)

Jakub: Finetuned the model and got 87.1% accuracy on test set. Created color perturbations and image rotations sets and ran the model on them. Found that color perturbations lose over 10% in accuracy with class 'call' taking the biggest hit, and image rotation accuracy drops to between 25-30% and 'dislike' class becomes heavily overclassified. When comparing right hand to left hand attribute, in image rotations the class 'dislike' shows the highest imbalance in accuracy. In color perturbations the most overclassified class was "like".

Albin: Also found the "dislike" overclassification in image rotations. Furthermore, investigated the probability of predicted class between original and rotated images and found that for original images, the higher the probability of the predicted class, the higher the accuracy, but for rotated the accuracy stays mostly flat regardless of the probability and then suddenly starts dropping from 0.9 probability upwards.

Phase 2 - NoAI (Jakub, Albin)

Jakub: Constructed attention maps between original and rotated images to check if the regions of attention are similar even if the accuracy of rotated images tanked. Found that the mean overlap of the top15% of attention regions is roughly 0.6 for DICE coefficient and Overlap coefficient and slightly lower for IoU which is the harshest metric. So the model wasnt completely confused when the images were rotated, just its classification power dropped since it isnt naturally rotation invariant. Furhtermore compared the class embeddings between original and vertically rotated images and found that after rotation the class clusters in PCA space are lost and the embeddings converge in one region. The centroids of classes come closer together and specifically the classes 'call' and 'like' move the most in the PCA space and thus become less distinct which is seen on their respective accuracies which are the lowest between all classes and they also become the least predicted classes.