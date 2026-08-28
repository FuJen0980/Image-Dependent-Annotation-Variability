import os
import cv2
import numpy as np
import scipy
import pandas as pd

#this code works for the CHASE_DB1_Dataset

def load_image_and_masks(data_folder, participant_eye):
    image_path = os.path.join(data_folder, f"Image_{participant_eye}.jpg")
    mask1_path = os.path.join(data_folder, f"Image_{participant_eye}_1stHO.png")
    mask2_path = os.path.join(data_folder, f"Image_{participant_eye}_2ndHO.png")

    image = cv2.imread(image_path)
    mask1 = cv2.imread(mask1_path, cv2.IMREAD_GRAYSCALE)
    mask2 = cv2.imread(mask2_path, cv2.IMREAD_GRAYSCALE)

    mask1 = (mask1 > 127).astype(np.uint8) #in order to convert to binary
    mask2 = (mask2 > 127).astype(np.uint8)

    # return image, mask1, mask2
    return f"Image_{participant_eye}.jpg", mask1, mask2

def create_dataset(data_folder, output_csv="./src/CHASE_DB1_Disagreement.csv"):
    dataset = []
    # for participant in range(1, 15):  # bc we have 14 participants total
    min = -1
    max = -1
    if (output_csv == "./src/CHASE_DB1_Disagreement.csv"): 
        min = 1
        max = 8
    else:
        min = 8
        max = 15
    for participant in range(min, max):
        for eye in ['L', 'R']: # for left and right eye
            participant_eye = f"{participant:02d}{eye}"
            try:
                # image, mask1, mask2 = load_image_and_masks(data_folder, participant_eye)
                image_name, mask1, mask2 = load_image_and_masks(data_folder, participant_eye)
                disagreement_score = scipy.spatial.distance.dice(mask1.flatten(), mask2.flatten())
                # dataset.append((image, disagreement_score))
                dataset.append((image_name, disagreement_score))
                print("Loaded Image_", participant_eye, ": Disagreement = ", disagreement_score)
            except Exception as e:
                print("exception for Image_", participant_eye, ": ", e)

    df = pd.DataFrame(dataset, columns=["Image", "Disagreement"])
    df.to_csv(output_csv, index=False)
    print(f"Dataset saved to {output_csv}")
    
    return dataset

dataset = create_dataset('./src/CHASE_DB1_Dataset/train_data')
print("Total Samples: ", len(dataset))
dataset = create_dataset('./src/CHASE_DB1_Dataset/test_data', "./src/CHASE_DB1_Disagreement_test.csv")
print("Total Samples: ", len(dataset))