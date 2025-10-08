#!/usr/bin/env python3
"""
Script 1: Baseline Training

Train a tiny 784-8-4-10 network on Fashion-MNIST to ~80% accuracy.
Save initial and trained states, analyze weight distributions.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from safetensors.torch import save_file
from pathlib import Path

# Set random seed for reproducibility
torch.manual_seed(42)

class TinyNet(nn.Module):
    """Tiny 2-layer perceptron: 784 -> 8 -> 4 -> 10"""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 8)
        self.fc2 = nn.Linear(8, 4)
        self.fc3 = nn.Linear(4, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def download_fashion_mnist():
    """Download and prepare Fashion-MNIST dataset"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = datasets.FashionMNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.FashionMNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    return train_loader, test_loader

def evaluate(model, test_loader, device):
    """Evaluate model accuracy"""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

    return 100 * correct / total

def train_to_target(model, train_loader, test_loader, device, target_accuracy=80.0, max_epochs=10):
    """Train model until target accuracy is reached or max epochs"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(max_epochs):
        model.train()
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

        accuracy = evaluate(model, test_loader, device)
        print(f"Epoch {epoch + 1}/{max_epochs}, Accuracy: {accuracy:.2f}%")

        if accuracy >= target_accuracy:
            print(f"Reached target accuracy of {target_accuracy}% in {epoch + 1} epochs")
            return True

    print(f"Did not reach target accuracy. Final: {accuracy:.2f}%") # pyright: ignore[reportPossiblyUnboundVariable]
    return False

def analyze_weights(model):
    """Perform statistical analysis on weight matrices"""
    all_weights = []

    for name, param in model.named_parameters():
        if 'weight' in name:
            all_weights.append(param.data.cpu().numpy().flatten())

    all_weights = np.concatenate(all_weights)

    print("\n=== Weight Statistics ===")
    print(f"Total weights: {len(all_weights)}")
    print(f"Mean: {np.mean(all_weights):.6f}")
    print(f"Std Dev: {np.std(all_weights):.6f}")
    print(f"Min: {np.min(all_weights):.6f}")
    print(f"Max: {np.max(all_weights):.6f}")

    # Percentage analysis
    thresholds = [0.001, 0.01, 0.05, 0.1]
    print("\n=== Percentage of weights by absolute value ===")
    for threshold in thresholds:
        pct = 100 * np.sum(np.abs(all_weights) < threshold) / len(all_weights)
        print(f"|w| < {threshold}: {pct:.2f}%")

    return all_weights

def plot_weight_distributions(weights, output_dir='./plots', prefix=''):
    """Generate histogram and magnitude histogram"""
    Path(output_dir).mkdir(exist_ok=True)

    filename_prefix = f'{prefix}_' if prefix else ''

    # Histogram of raw weights
    plt.figure(figsize=(10, 5))
    plt.hist(weights, bins=100, edgecolor='black', alpha=0.7)
    plt.xlabel('Weight Value')
    plt.ylabel('Frequency')
    plt.title(f'Distribution of Weights{" - " + prefix if prefix else ""}')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_dir}/{filename_prefix}weight_histogram.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved weight histogram to {output_dir}/{filename_prefix}weight_histogram.png")

    # Histogram of weight magnitudes
    plt.figure(figsize=(10, 5))
    plt.hist(np.abs(weights), bins=100, edgecolor='black', alpha=0.7)
    plt.xlabel('|Weight Value|')
    plt.ylabel('Frequency')
    plt.title(f'Distribution of Weight Magnitudes{" - " + prefix if prefix else ""}')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_dir}/{filename_prefix}weight_magnitude_histogram.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved magnitude histogram to {output_dir}/{filename_prefix}weight_magnitude_histogram.png")

def main():
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}\n")

    # Download and prepare data
    print("Downloading Fashion-MNIST...")
    train_loader, test_loader = download_fashion_mnist()

    # Create model
    print("\nInitializing model...")
    model = TinyNet().to(device)

    # Save initial state
    print("Saving initial model state...")
    save_file(model.state_dict(), 'model_initial.safetensors')

    # Analyze and plot initial weights
    print("\nAnalyzing initial weights (θ₀)...")
    initial_weights = analyze_weights(model)
    print("\nGenerating initial weight plots...")
    plot_weight_distributions(initial_weights, prefix='initial')

    # Train model
    print("\nTraining model...")
    train_to_target(model, train_loader, test_loader, device, target_accuracy=85.0, max_epochs=10)

    # Save trained state
    print("\nSaving trained model state...")
    save_file(model.state_dict(), 'model_trained.safetensors')

    # Analyze and plot trained weights
    print("\nAnalyzing trained weights...")
    trained_weights = analyze_weights(model)
    print("\nGenerating trained weight plots...")
    plot_weight_distributions(trained_weights, prefix='trained')

    print("\nDone!")

if __name__ == '__main__':
    main()
