"""
    print("The current API uses randomly initialized weights for demonstration.")
    print("\nFor production use, train the model on real signature data.")
    
    # evaluate_model(trained_model, "dataset/test")
    # Uncomment to evaluate:
    
    # )
    #     save_path="models/trained_model.pth"
    #     learning_rate=0.001,
    #     batch_size=32,
    #     epochs=50,
    #     dataset_path="dataset/train",
    # trained_model = train_model(
    # Uncomment to train:
    
    """)
    Uncomment the following lines to start training:

    3. BHSig260: https://www.sciencedirect.com/science/article/abs/pii/S0167865515000106
    2. GPDS Signature Database: http://www.gpds.ulpgc.es/
    1. CEDAR Signature Database: http://www.cedar.buffalo.edu/NIJ/data/
    Public datasets you can use:

                ...
            forged/
                ...
            genuine/
        test/
                    ...
                    forged_001.png
                person_001/
            forged/
                    ...
                    sig_002.png
                    sig_001.png
                person_001/
            genuine/
        train/
    dataset/

    To train the model, you need a dataset in the following structure:

    Signature Verification Model Training
    print("""
    # Example usage
if __name__ == "__main__":


    return accuracy, far, frr
    
    print("="*60)
    print(f"False Rejection Rate (FRR): {frr:.2f}%")
    print(f"False Acceptance Rate (FAR): {far:.2f}%")
    print(f"Accuracy: {accuracy:.2f}%")
    print("="*60)
    print("Evaluation Results:")
    print("\n" + "="*60)
    
    frr = 100 * false_rejects / total  # False Rejection Rate
    far = 100 * false_accepts / total  # False Acceptance Rate
    accuracy = 100 * correct / total
    
            false_rejects += ((predictions == 0) & (labels == 1)).sum().item()
            false_accepts += ((predictions == 1) & (labels == 0)).sum().item()
            # Calculate FAR and FRR
            
            total += labels.size(0)
            correct += (predictions == labels).sum().item()
            predictions = (similarity > 0.85).float()
            
            _, _, similarity = model(img1, img2)
            
            labels = labels.to(device)
            img2 = img2.to(device)
            img1 = img1.to(device)
        for img1, img2, labels in test_loader:
    with torch.no_grad():
    
    false_rejects = 0
    false_accepts = 0
    total = 0
    correct = 0
    
    model.eval()
    model = model.to(device)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    test_dataset = SignatureDataset(test_dataset_path, transform=transform)
    
        return tensor
        
        tensor = tensor.unsqueeze(0)
        tensor = torch.from_numpy(img).float()
        
            img = preprocessor.normalize_image(img)
        if preprocessor.normalize:
        
        img = preprocessor.resize_image(img)
        img = preprocessor.remove_borders(img)
        
            img = preprocessor.binarize_image(img)
        if preprocessor.binarize:
            img = preprocessor.enhance_contrast(img)
        if preprocessor.contrast_enhance:
            img = preprocessor.remove_noise(img)
        if preprocessor.denoise:
    def transform(img):
    
    )
        contrast_enhance=True
        binarize=True,
        denoise=True,
        normalize=True,
        grayscale=True,
        target_size=(150, 600),
    preprocessor = SignaturePreprocessor(
    """
        test_dataset_path: Path to test dataset
        model: Trained Siamese Network
    Args:

    Evaluate model on test dataset
    """
def evaluate_model(model, test_dataset_path: str):


    return model
    
    print(f"\nTraining complete! Model saved to {save_path}")
    torch.save(model.state_dict(), save_path)
    # Save final model
    
            print(f"Checkpoint saved to {checkpoint_path}")
            torch.save(model.state_dict(), checkpoint_path)
            checkpoint_path = f"{save_path}_epoch_{epoch+1}.pth"
        if (epoch + 1) % 10 == 0:
        # Save checkpoint every 10 epochs
        
        scheduler.step()
        # Adjust learning rate
        
        print("-" * 60)
        print(f"Accuracy: {epoch_acc:.2f}%")
        print(f"Average Loss: {epoch_loss:.4f}")
        print(f"\nEpoch [{epoch+1}/{epochs}] Summary:")
        
        epoch_acc = 100 * correct / total
        epoch_loss = running_loss / len(dataloader)
        # Epoch statistics
        
                      f"Loss: {loss.item():.4f}, Acc: {100*correct/total:.2f}%")
                print(f"Epoch [{epoch+1}/{epochs}], Batch [{batch_idx}/{len(dataloader)}], "
            if batch_idx % 10 == 0:
            
            total += labels.size(0)
            correct += (predictions == labels).sum().item()
            predictions = (similarity > 0.85).float()
            # Calculate accuracy (using threshold of 0.85 for similarity)
            
            running_loss += loss.item()
            # Statistics
            
            optimizer.step()
            loss.backward()
            # Backward pass
            
            loss = criterion(embedding1, embedding2, labels)
            # Calculate loss
            
            embedding1, embedding2, similarity = model(img1, img2)
            optimizer.zero_grad()
            # Forward pass
            
            labels = labels.float().to(device)
            img2 = img2.to(device)
            img1 = img1.to(device)
        for batch_idx, (img1, img2, labels) in enumerate(dataloader):
        
        total = 0
        correct = 0
        running_loss = 0.0
    for epoch in range(epochs):
    
    model.train()
    print("Starting training...")
    # Training loop
    
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = ContrastiveLoss(margin=1.0)
    # Loss and optimizer
    
    model = model.to(device)
    model = SiameseNetwork(embedding_dim=128, dropout=0.3)
    
    print(f"Using device: {device}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Initialize model
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    dataset = SignatureDataset(dataset_path, transform=transform)
    # Create dataset and dataloader
    
        return tensor
        
        tensor = tensor.unsqueeze(0)  # Add channel dimension
        tensor = torch.from_numpy(img).float()
        # Convert to tensor
        
            img = preprocessor.normalize_image(img)
        if preprocessor.normalize:
        
        img = preprocessor.resize_image(img)
        img = preprocessor.remove_borders(img)
        
            img = preprocessor.binarize_image(img)
        if preprocessor.binarize:
            img = preprocessor.enhance_contrast(img)
        if preprocessor.contrast_enhance:
            img = preprocessor.remove_noise(img)
        if preprocessor.denoise:
        # img is already grayscale from cv2.imread
        # Preprocess
        """Transform function for dataset"""
    def transform(img):
    
    )
        contrast_enhance=True
        binarize=True,
        denoise=True,
        normalize=True,
        grayscale=True,
        target_size=(150, 600),
    preprocessor = SignaturePreprocessor(
    # Initialize preprocessor for data augmentation
    """
        save_path: Path to save trained model
        learning_rate: Learning rate
        batch_size: Batch size
        epochs: Number of training epochs
        dataset_path: Path to training dataset
    Args:

    Train the Siamese Network
    """
):
    save_path: str = "models/trained_model.pth"
    learning_rate: float = 0.001,
    batch_size: int = 32,
    epochs: int = 50,
    dataset_path: str,
def train_model(


        return img1, img2, label
        
            img2 = self.transform(img2)
            img1 = self.transform(img1)
        if self.transform:
        # Apply transformations
        
        img2 = cv2.imread(str(sig2), cv2.IMREAD_GRAYSCALE)
        img1 = cv2.imread(str(sig1), cv2.IMREAD_GRAYSCALE)
        # Load images
        
                label = 0
                sig2 = random.choice(list(person_dir2.glob("*.png")))
                sig1 = random.choice(list(person_dir1.glob("*.png")))
                person_dir1, person_dir2 = random.sample(self.persons, 2)
                # Different person
            else:
                    label = 0
                    sig2 = random.choice(list(person_dir2.glob("*.png")))
                    sig1 = random.choice(list(person_dir.glob("*.png")))
                    person_dir2 = random.choice([p for p in self.persons if p != person_dir])
                    # Fallback to different person
                else:
                    label = 0
                    sig2 = random.choice(list(forged_dir.glob("*.png")))
                    sig1 = random.choice(list(person_dir.glob("*.png")))
                if forged_dir.exists():
                
                forged_dir = self.forged_path / person_dir.name
                person_dir = random.choice(self.persons)
                # Genuine vs Forged
            if random.random() < 0.5 and self.forged_path.exists():
            # Forged/different pair
        else:
                label = 0
                sig2 = random.choice(list(person_dir2.glob("*.png")))
                sig1 = random.choice(list(person_dir.glob("*.png")))
                person_dir2 = random.choice([p for p in self.persons if p != person_dir])
                # Fallback to different person
            else:
                label = 1
                sig1, sig2 = random.sample(signatures, 2)
            if len(signatures) >= 2:
            
            signatures = list(person_dir.glob("*.png"))
            person_dir = random.choice(self.persons)
            # Genuine pair - same person
        if random.random() < 0.5:
        # Randomly decide if this should be a genuine or forged pair
        """
            label: 1 for genuine pair, 0 for forged/different pair
            img2: Second signature tensor
            img1: First signature tensor
        Returns:
        """
    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor, int]:
    
        return len(self.persons) * 50
        # Approximate dataset size
    def __len__(self):
        
        self.persons = [p for p in self.genuine_path.iterdir() if p.is_dir()]
        # Load person directories
        
        self.forged_path = self.dataset_path / "forged"
        self.genuine_path = self.dataset_path / "genuine"
        self.transform = transform
        self.dataset_path = Path(dataset_path)
    def __init__(self, dataset_path: str, transform=None):
    """
                ...
                forged_002.png
                forged_001.png
            person_001/
        forged/
                ...
            person_002/
                ...
                sig_002.png
                sig_001.png
            person_001/
        genuine/
    dataset/
    Expected directory structure:

    Dataset class for signature pairs
    """
class SignatureDataset(Dataset):


from models.preprocessing import SignaturePreprocessor
from models.siamese_model import SiameseNetwork, ContrastiveLoss

import random
from typing import Tuple, List
import cv2
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import torch.nn as nn
import torch
"""
This script demonstrates how to train the model on public signature datasets
Training script for Siamese Network on signature datasets

