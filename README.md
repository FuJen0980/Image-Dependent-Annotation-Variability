# Topic: Image Dependent Annotation Variability (IDAV)
Project explores various medical experts manual annotation on fundus images. Using deep learning to predict how much experts disagree on segmenting fundus images using a regression model given an input retinal image. 

## Important Links

| [Timesheet](https://1sfu-my.sharepoint.com/:x:/r/personal/hamarneh_sfu_ca/_layouts/15/Doc.aspx?sourcedoc=%7BBFB169E3-24D6-433B-BBFA-38FD0729CE23%7D&file=Group%2005%20-%20Student%20Project%20Time%20Sheet.xlsx&action=default&mobileredirect=true) | [Slack channel](https://app.slack.com/client/T08645XD55G) | [Project report](https://www.overleaf.com/project/677238b49fc46a9cde3b81f1) |
|-----------|---------------|-------------------------|


- Timesheet: Link your timesheet (pinned in your project's Slack channel) where you track per student the time and tasks completed/participated for this project/
- Slack channel: Link your private Slack project channel.
- Project report: Link your Overleaf project report document.


## Video/demo/GIF
Record a short video (1:40 - 2 minutes maximum) or gif or a simple screen recording or even using PowerPoint with audio or with text, showcasing your work.


## Table of Contents
1. [Directory](#directory)

2. [Installation](#installation)

3. [Reproducing this project](#repro)

4. [Guidance](#guide)


<a name="demo"></a>

### What to find where

```bash
repository
├── src                                     # All source code
    ├── regression_model.py                 # Model training & evaluation script
    ├── RIGA_BinRushed_Disagreement.py      # Disagreement score computation script
    └── RIGA_BinRushed2_Disagreement.csv    # Output file with image names and disagreement scores
├── results                                 # predicted score and corresponding image
├── RIGA_Dataset/                           # Folder containing BinRushed train data fundus image data
├── final_model.pth                         # Saved PyTorch model weights
├── README.md                               # You are here
├── requirements.yml                        # Conda environment setup file
```

<a name="installation"></a>

## 2. Installation

Provide sufficient instructions to reproduce and install your project. 
Provide _exact_ versions, test on CSIL or reference workstations.

```bash
git clone $THISREPO
cd $THISREPO
conda env create -f requirements.yml
conda activate amazing
```

<a name="repro"></a>
## 3. Reproduction
Demonstrate how your work can be reproduced, e.g. the results in your report.
```bash
# Step 1: Generate disagreement labels from segmentations
python src/RIGA_BinRushed_Disagreement.py

# Step 2: Train the regression model on the image-disagreement dataset
python src/regression_model.py
```
Data can be found at src/RIGA_Dataset
Output will be saved in results

<a name="guide"></a>
## 4. Guidance

- Use [git](https://git-scm.com/book/en/v2)
    - Do NOT use history re-editing (rebase)
    - Commit messages should be informative:
        - No: 'this should fix it', 'bump' commit messages
        - Yes: 'Resolve invalid API call in updating X'
    - Do NOT include IDE folders (.idea), or hidden files. Update your .gitignore where needed.
    - Do NOT use the repository to upload data
- Use [VSCode](https://code.visualstudio.com/) or a similarly powerful IDE
- Use [Copilot for free](https://dev.to/twizelissa/how-to-enable-github-copilot-for-free-as-student-4kal)
- Sign up for [GitHub Education](https://education.github.com/) 
