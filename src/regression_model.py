import pandas as pd
import numpy as np
import os
import torch
import torchvision
from sklearn.model_selection import train_test_split

import deepml
from deepml.datasets import ImageDataFrameDataset
from deepml import constants
from deepml.visualize import show_images_from_loader
from deepml.transforms import ImageNetInverseTransform
from deepml.tasks import ImageRegression
from deepml.train import Learner
from deepml.losses import RMSELoss
import matplotlib.pyplot as plt

# Below code adapted from https://colab.research.google.com/github/sagar-rathod/PytorchDeepML/blob/master/examples/Image_Regression_Example.ipynb#scrollTo=-OYBe00Sn4Ui
seed = 7
np.random.seed(seed)
torch.random.manual_seed(seed)

numAnnotators = { #add more here if going to use different datasets. Use the findKeyInString function to find the # annotators needed for the image
    'RIGA_Dataset': 6,
    'CHASE_DB1': 2
}

def findKeyInString(d, s):
    for key, value in d.items():
        if key in s:
            return value
    return None

train_dir = 'src/RIGA_Dataset/BinRushed_Data/train_data'
train_labels_file = 'src/RIGA_BinRushed_Disagreement.csv'
test_dir = 'src/RIGA_Dataset/BinRushed_Data/test_data'
test_labels_file = 'src/RIGA_BinRushed_Disagreement_test.csv'
results_output_folder = 'results/RIGA_BinRushed/'

# train_dir = 'src/CHASE_DB1_Dataset/train_data'
# train_labels_file = 'src/CHASE_DB1_Disagreement.csv'
# test_dir = 'src/CHASE_DB1_Dataset/test_data'
# test_labels_file = 'src/CHASE_DB1_Disagreement_test.csv'
# results_output_folder = 'results/CHASE_DB1/'

# Read contents of csv data file
labels_df = pd.read_csv(train_labels_file)
labels_df['Disagreement'] = (labels_df['Disagreement']*100).astype(np.float32) # I scaled by 100 so that the model wouldn't produce negative numbers
#print(labels_df.head())
test_df = pd.read_csv(test_labels_file)
test_df['Disagreement'] = (test_df['Disagreement']).astype(np.float32)
#print(test_df.head())
train, val = train_test_split(labels_df, random_state=seed)
#print(train.shape, val.shape)


# Use ImageNet pretrained resnet18
# Set transformations to prepare data (can add data augmentation if needed)
transforms = torchvision.transforms.Compose([
    torchvision.transforms.Resize(224),
    torchvision.transforms.CenterCrop(224),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=constants.IMAGENET_MEAN,std=constants.IMAGENET_STD, inplace=True)
])

train_dataset = ImageDataFrameDataset(train, image_file_name_column='Image', target_columns='Disagreement', image_dir=train_dir, transforms=transforms)
val_dataset = ImageDataFrameDataset(val, image_file_name_column='Image', target_columns='Disagreement', image_dir=train_dir, transforms=transforms)
test_dataset = ImageDataFrameDataset(test_df, image_file_name_column='Image', target_columns='Disagreement', image_dir=test_dir, transforms=transforms)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=2, shuffle=False)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=2)

# Visualize validation set
# inverse_transform = ImageNetInverseTransform()
# show_images_from_loader(train_loader, inverse_transform)
# plt.show()

def train(num_epochs=15):
    #model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    model = torchvision.models.resnet18(pretrained=True)
    for param in model.parameters():
        param.requires_grad = True

    # Change Final layer to produce singular floating point output
    # model.fc = torch.nn.Linear(in_features=512, out_features=1, bias=True)
    model.fc = torch.nn.Sequential(
        torch.nn.Linear(512, 256),
        torch.nn.ReLU(),
        torch.nn.Linear(256, 128),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 1)
    )


    # Loss function and optimizer

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001) # Can play around with learning rate (lr)
    criterion = torch.nn.HuberLoss()

    # Below Code adapted from https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        # Train phase
        for inputs, labels in train_loader:
            
            optimizer.zero_grad()
            labels = labels.view(-1, 1)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                labels = labels.view(-1, 1)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

        # Print loss at the end of each epoch
        print(f"Epoch {epoch+1}/{num_epochs}, Training Loss: {running_loss/len(train_loader)}, Validation Loss: {val_loss/len(val_loader)}")


    torch.save(model.state_dict(), f'final_model.pth')

def validate():
    #model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    os.makedirs("results", exist_ok=True)
    model = torchvision.models.resnet18(pretrained=True)
    # model.fc = torch.nn.Linear(in_features=512, out_features=1, bias=True)
    model.fc = torch.nn.Sequential(
        torch.nn.Linear(512, 256),
        torch.nn.ReLU(),
        torch.nn.Linear(256, 128),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 1)
    )
    model.load_state_dict(torch.load('final_model.pth'))
    model.eval()
    inverse_transform = ImageNetInverseTransform()
    
    # Collect all predictions and labels
    all_outputs = []
    all_labels = []
    all_inputs = []
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            all_outputs.extend(outputs.numpy().flatten())
            all_labels.extend(labels.numpy())
            all_inputs.extend(inputs)
    
    # save images for all samples
    for i in range(len(all_outputs)):
        image = (inverse_transform(all_inputs[i]).numpy().transpose(1, 2, 0))
        fig, ax = plt.subplots(figsize=(6, 6))
        
        ax.imshow(image)
        ax.axis('off')

        nAnnotators = findKeyInString(numAnnotators, test_dir)

        ax.text(0.5, -0.1, 
                f"Prediction: {all_outputs[i]/100:.5f}\nGround Truth: {all_labels[i]/100:.5f}\nNumber of Annotators: {nAnnotators}",
                ha='center', va='top', transform=ax.transAxes, fontsize=12, color='black')

        # Show the plot
        plt.tight_layout()
        plt.savefig(results_output_folder + f"val_pred_{i}.png")
        plt.close()

def test():
    model = torchvision.models.resnet18(pretrained=True)
    # model.fc = torch.nn.Linear(in_features=512, out_features=1, bias=True)
    model.fc = torch.nn.Sequential(
        torch.nn.Linear(512, 256),
        torch.nn.ReLU(),
        torch.nn.Linear(256, 128),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 1)
    )
    model.load_state_dict(torch.load('final_model.pth'))
    model.eval()

    ground_truths = []
    predictions = []
    inverse_transform = ImageNetInverseTransform()
    fig, ax = plt.subplots(1,3,figsize=(18, 6))
    with torch.no_grad():
        for i, (inputs, labels) in enumerate(test_loader):
            outputs = model(inputs)
            outputs = outputs.numpy().flatten()
            labels = labels.numpy()
            if i < 3:
                image = (inverse_transform(inputs[0]).numpy().transpose(1, 2, 0))
                
                ax[i].imshow(image)
                ax[i].axis('off')
                ax[i].text(0.5, -0.1, 
                    f"Prediction: {outputs[0]/100:.5f}\nGround Truth: {labels[0]:.5f}\n",
                    ha='center', va='top', transform=ax[i].transAxes, fontsize=12, color='black')

            for j in range(len(outputs)):
                ground_truths.append(labels[j])
                predictions.append(outputs[j]/100)
                print("label:", labels[j],"Output: ",outputs[j]/100)
    
    # Plot 3 sample test predictions
    plt.suptitle("3 Sample Test Predictions")
    plt.savefig(results_output_folder + "3_test_preds.png")
    plt.close()
    
    # Plot ground truths vs predictions of test data
    max_val = max(max(ground_truths), max(predictions))

    plt.figure(figsize=(6, 6))
    plt.plot([0, max_val], [0, max_val], 'k--', linewidth=1)
    plt.scatter(ground_truths, predictions)
    plt.title("Predictions vs Ground Truths on Test Data. MAE: {:.4f}".format(np.mean(np.abs(np.array(ground_truths) - np.array(predictions)))))
    plt.xlabel("Ground Truths")
    plt.ylabel("Predictions")

    plt.xlim(0, max_val)
    plt.ylim(0, max_val)
    plt.savefig(results_output_folder + "test_gt_vs_pred.png")
    plt.close()

    # create dataframe of predictions and ground truths
    predictions_df = pd.DataFrame({
        'Image': [f"image{i + 1}" for i in range(len(predictions))],
        'Ground Truth': ground_truths,
        'Predictions': predictions
    })

    # save predictions to csv
    predictions_df.to_csv(results_output_folder + 'csv/predictions.csv', index=False)

def quantitative_performance_measures():
    """
    This function calculates the quantitative performance measures for the model.

    Parameters:
        None.

    Returns:
        None.
        Saves the performance measures to a CSV file.
    """
    # Load predictions and ground truths
    predictions_df = pd.read_csv(results_output_folder + 'csv/predictions.csv')

    # Calculate performance measures and add to predictions_df
    predictions_df['Correlation Coefficient'] = np.corrcoef(predictions_df['Ground Truth'], predictions_df['Predictions'])[0, 1]
    predictions_df['Absolute Error'] = np.abs(predictions_df['Ground Truth'] - predictions_df['Predictions'])

    # this is the mean absoulte error of all predictions
    predictions_df['Mean Absolute Error'] = np.mean(predictions_df['Absolute Error'])
    predictions_df['Mean Squared Error'] = np.mean((predictions_df['Ground Truth'] - predictions_df['Predictions'])**2)

    # get the 5 smallest absolute error images then save to csv
    smallest_absolute_errors = predictions_df.nsmallest(5, 'Absolute Error')
    smallest_absolute_errors.to_csv(results_output_folder + 'csv/5_smallest_absolute_errors.csv', index=False)

    # get the 5 largest absolute error images then save to csv
    largest_absolute_errors = predictions_df.nlargest(5, 'Absolute Error')
    largest_absolute_errors.to_csv(results_output_folder + 'csv/5_largest_absolute_errors.csv', index=False)

    # Save the performance measures to a CSV file
    predictions_df.to_csv(results_output_folder + 'csv/performance_measures.csv', index=False)

def plot_best_worst_predictions():
    """
    This function plots the best and worst predictions of the model.

    Parameters:
        None.

    Returns:
        None.
        Saves the plots to a file.
    """
    # Load predictions and ground truths
    smallest_absolute_errors = pd.read_csv(results_output_folder + 'csv/5_smallest_absolute_errors.csv')
    largest_absolute_errors = pd.read_csv(results_output_folder + 'csv/5_largest_absolute_errors.csv')

    # Get the image paths
    smallest_absolute_errors['Image_path'] = smallest_absolute_errors['Image'].apply(lambda x: test_dir + "/" + x + "prime.jpg")
    largest_absolute_errors['Image_path'] = largest_absolute_errors['Image'].apply(lambda x: test_dir + "/" + x + "prime.jpg")

    # Plot the best predictions
    fig, ax = plt.subplots(1, 5, figsize=(20, 4))
    for i, row in enumerate(smallest_absolute_errors.iterrows()):
        image = plt.imread(row[1]['Image_path'])
        ax[i].imshow(image)
        ax[i].axis('off')
        ax[i].set_title(f"Prediction: {row[1]['Predictions']:.4f}\nGround Truth: {row[1]['Ground Truth']:.4f}\nAbsolute Error: {row[1]['Absolute Error']:.4f}\nImage: {row[1]['Image']}")

    plt.suptitle("Best Predictions")
    plt.savefig(results_output_folder + "best_predictions.png")
    plt.close()

    # Plot the worst predictions
    fig, ax = plt.subplots(1, 5, figsize=(20, 4))
    for i, row in enumerate(largest_absolute_errors.iterrows()):
        image = plt.imread(row[1]['Image_path'])
        ax[i].imshow(image)
        ax[i].axis('off')
        ax[i].set_title(f"Prediction: {row[1]['Predictions']:.4f}\nGround Truth: {row[1]['Ground Truth']:.4f}\nAbsolute Error: {row[1]['Absolute Error']:.4f}\nImage: {row[1]['Image']}")

    plt.suptitle("Worst Predictions")
    plt.savefig(results_output_folder + "worst_predictions.png")
    plt.close()

if __name__ == "__main__":
    print("Training...")
    train(num_epochs=25)
    print("Validating...")
    validate()
    print("Testing...")
    test()
    print("Calculating Quantitative Performance Measures...")
    quantitative_performance_measures()
    print("Plotting the top 5 best and worst predictions...")
    plot_best_worst_predictions()