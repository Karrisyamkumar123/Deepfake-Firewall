import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import os
import numpy as np
from tqdm import tqdm
from detector.model import DeepfakeDetector
from detector.utils import extract_faces
import cv2
from facenet_pytorch import MTCNN
from sklearn.model_selection import train_test_split

class DeepfakeDataset(Dataset):
    def __init__(self, real_videos, fake_videos, transform=None, max_frames=10):
        self.real_videos = real_videos
        self.fake_videos = fake_videos
        self.transform = transform
        self.max_frames = max_frames
        self.mtcnn = MTCNN(keep_all=True)
        
        # Create labels: 0 for real, 1 for fake
        self.videos = [(video, 0) for video in real_videos] + [(video, 1) for video in fake_videos]
        
    def __len__(self):
        return len(self.videos)
    
    def __getitem__(self, idx):
        video_path, label = self.videos[idx]
        faces = self.extract_faces_from_video(video_path)
        return faces, label
    
    def extract_faces_from_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        while len(frames) < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
                
            boxes, _ = self.mtcnn.detect(frame)
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box)
                    face = frame[y1:y2, x1:x2]
                    if self.transform:
                        face = self.transform(face)
                    frames.append(face)
                    if len(frames) >= self.max_frames:
                        break
        cap.release()
        
        # Pad with zeros if not enough faces found
        while len(frames) < self.max_frames:
            frames.append(torch.zeros(3, 224, 224))
            
        return torch.stack(frames[:self.max_frames])

def train_model(real_data_dir, fake_data_dir, epochs=50, batch_size=8, learning_rate=0.001):
    """
    Train the deepfake detection model
    
    Args:
        real_data_dir: Directory containing real video files
        fake_data_dir: Directory containing fake video files
        epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
    """
    
    # Data preprocessing
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Get video file paths
    real_videos = [os.path.join(real_data_dir, f) for f in os.listdir(real_data_dir) 
                   if f.endswith(('.mp4', '.avi', '.mov', '.mkv'))]
    fake_videos = [os.path.join(fake_data_dir, f) for f in os.listdir(fake_data_dir) 
                   if f.endswith(('.mp4', '.avi', '.mov', '.mkv'))]
    
    print(f"Found {len(real_videos)} real videos and {len(fake_videos)} fake videos")
    
    # Split data
    real_train, real_val = train_test_split(real_videos, test_size=0.2, random_state=42)
    fake_train, fake_val = train_test_split(fake_videos, test_size=0.2, random_state=42)
    
    # Create datasets
    train_dataset = DeepfakeDataset(real_train, fake_train, transform=transform)
    val_dataset = DeepfakeDataset(real_val, fake_val, transform=transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DeepfakeDetector().to(device)
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for batch_idx, (faces, labels) in enumerate(pbar):
            faces = faces.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(faces.view(-1, 3, 224, 224))
            loss = criterion(outputs, labels.repeat_interleave(faces.size(1)))
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels.repeat_interleave(faces.size(1))).sum().item()
            
            pbar.set_postfix({'Loss': f'{loss.item():.4f}', 'Acc': f'{100.*train_correct/train_total:.2f}%'})
        
        scheduler.step()
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for faces, labels in val_loader:
                faces = faces.to(device)
                labels = labels.to(device)
                
                outputs = model(faces.view(-1, 3, 224, 224))
                loss = criterion(outputs, labels.repeat_interleave(faces.size(1)))
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels.repeat_interleave(faces.size(1))).sum().item()
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        print(f'Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_acc:.2f}%')
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'detector.pth')
            print(f'Model saved with validation loss: {val_loss:.4f}')
    
    print("Training completed!")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Deepfake Detection Model')
    parser.add_argument('--real_data', type=str, required=True, help='Directory containing real videos')
    parser.add_argument('--fake_data', type=str, required=True, help='Directory containing fake videos')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    
    args = parser.parse_args()
    
    train_model(args.real_data, args.fake_data, args.epochs, args.batch_size, args.lr) 