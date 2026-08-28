#from sklearn.model_selection import train_test_split
import cv2
import numpy as np
import os
from scipy.spatial import distance
import pandas as pd

def calculate_disagreement(dataset_path):
    # for testing purposes, this uses the first 3 (18) images in the dataset
    # put in the total number of images in the dataset for actual use
    #image_names = [f"image{i}prime.jpg" for i in range(1, 48)]
    image_names = [f for f in os.listdir(dataset_path) if "prime" in f] # Get all prime images
    fundus_annotations = {}

    for img_name in image_names:
        print('Processing:', img_name)
        #prime_img = os.path.join(dataset_path, img_name)
        annotations = []

        for i in range(1, 7):  # 6 annotations per image
            # adapted part of the following code from Ethan's CHASE code
            annotated_img = os.path.join(dataset_path, f"{img_name[:-9]}-{i}.jpg")
            annotated_img = cv2.imread(annotated_img, cv2.IMREAD_GRAYSCALE)
            mask = (annotated_img > 127).astype(np.uint8)
            annotations.append(mask)

            # calculate average of pairwise disagreement
            average = 0
            for i in range(len(annotations)):
                for j in range(i + 1, len(annotations)):
                    disagreement = distance.dice(annotations[i].flatten(), annotations[j].flatten())
                    average += disagreement
            average /= 15
            
        fundus_annotations[img_name] = average
    return(fundus_annotations)  # Dictionary of image-to-disagreement value

# disagreement for train/val set
train_data = calculate_disagreement("./src/RIGA_Dataset/BinRushed_Data/train_data/")
# save to csv
train_data = pd.DataFrame(train_data.items(), columns=['Image', 'Disagreement'])
train_data.to_csv('./src/RIGA_BinRushed_Disagreement.csv', index=False)

# disagreement for test set
test_data = calculate_disagreement("./src/RIGA_Dataset/BinRushed_Data/test_data/")
# save to csv
test_data = pd.DataFrame(test_data.items(), columns=['Image', 'Disagreement'])
test_data.to_csv('./src/RIGA_BinRushed_Disagreement_test.csv', index=False)


