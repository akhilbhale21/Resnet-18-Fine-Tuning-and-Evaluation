## Resnet-18-Fine-Tuning-and-Evaluation

# General
For my DAEN 429 final, I was tasked with loading in with applying 3 different fine-tuning policies to a pre-trained Resnet 18 network, and training one with scratch. This model was trained with ASL alphabet images for the purpose of classifying letters of the alphabet based on the hand image.

# Information about files
I made seperate .py files for each stage of the model training and inference pipeline. This included files to load the data, initialize the various model architectures, train the models, evaluate teh models on val/test sets, plot curves and confusion matrices, and a main.py to run all scripts. I also created a executable shell script (run_experiments.sh) to be able to train and validate each model sequentially and store metrics. This was useful for overnight training. 

