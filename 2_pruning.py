#!/usr/bin/env python3
"""
Script 2: Pruning Experiment

Load trained model and incrementally prune smallest weights by percentile bands.
Test accuracy after each pruning level to find how sparse we can go without losing performance.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from safetensors.torch import load_file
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

def load_fashion_mnist():
    """Load Fashion-MNIST test dataset"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    test_dataset = datasets.FashionMNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    return test_loader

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

def get_all_weights(model):
    """Extract all weights from model into a flat array"""
    weights = []
    for name, param in model.named_parameters():
        if 'weight' in name:
            weights.append(param.data.cpu().numpy().flatten())
    return np.concatenate(weights)

def apply_magnitude_mask(model, percentile):
    """
    Zero out the smallest weights up to the given percentile.
    Returns the number of parameters remaining (sparsity info) and the threshold value.
    """
    all_weights = get_all_weights(model)
    threshold = np.percentile(np.abs(all_weights), percentile)

    total_params = 0
    remaining_params = 0

    for name, param in model.named_parameters():
        if 'weight' in name:
            mask = (torch.abs(param.data) >= threshold).float()
            param.data *= mask

            total_params += param.data.numel()
            remaining_params += int(mask.sum().item())

    return remaining_params, total_params, threshold

def plot_accuracy_vs_sparsity(results, output_dir='./plots'):
    """Plot accuracy as a function of sparsity"""
    Path(output_dir).mkdir(exist_ok=True)

    sparsities = [r['sparsity'] for r in results]
    accuracies = [r['accuracy'] for r in results]

    plt.figure(figsize=(10, 6))
    plt.plot(sparsities, accuracies, 'b-o', linewidth=2, markersize=4)
    plt.xlabel('Sparsity (%)', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Accuracy vs. Sparsity (Magnitude Pruning)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 100)
    plt.ylim(0, 100)

    # Add horizontal line at 80% accuracy
    plt.axhline(y=80, color='r', linestyle='--', alpha=0.5, label='80% target')
    plt.legend()

    plt.savefig(f'{output_dir}/accuracy_vs_sparsity.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved plot to {output_dir}/accuracy_vs_sparsity.png")

def main():
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}\n")

    # Load test data
    print("Loading Fashion-MNIST test data...")
    test_loader = load_fashion_mnist()

    # Load trained model
    print("Loading trained model...")
    model = TinyNet().to(device)
    state_dict = load_file('model_trained.safetensors')
    model.load_state_dict(state_dict)

    # Test baseline accuracy
    baseline_accuracy = evaluate(model, test_loader, device)
    print(f"Baseline accuracy: {baseline_accuracy:.2f}%\n")

    # Prune by percentile bands (0%, 10%, 20%, ..., 90%)
    print("Pruning experiment:")
    print("=" * 60)

    results = []

    for percentile in range(0, 100, 10):
        # Reload model for each test
        model = TinyNet().to(device)
        model.load_state_dict(load_file('model_trained.safetensors'))

        # Apply pruning
        remaining, total, threshold = apply_magnitude_mask(model, percentile)
        sparsity = 100 * (1 - remaining / total)

        # Test accuracy
        accuracy = evaluate(model, test_loader, device)

        results.append({
            'percentile': percentile,
            'sparsity': sparsity,
            'remaining': remaining,
            'total': total,
            'accuracy': accuracy,
            'threshold': threshold
        })

        print(f"Pruned {percentile:3d}th percentile | "
              f"|w| < {threshold:6.4f} | "
              f"Sparsity: {sparsity:5.1f}% | "
              f"Params: {remaining:4d}/{total} | "
              f"Accuracy: {accuracy:5.2f}%")

    # Generate plot
    print("\nGenerating plot...")
    plot_accuracy_vs_sparsity(results)

    # Summary
    print("\n" + "=" * 60)
    print("Summary:")
    max_sparsity = 0.0
    for r in results:
        if r['accuracy'] >= 80:
            max_sparsity = r['sparsity']
    print(f"  Max sparsity at 80% accuracy: {max_sparsity:.1f}%")

    print("\nDone!")

if __name__ == '__main__':
    main()
