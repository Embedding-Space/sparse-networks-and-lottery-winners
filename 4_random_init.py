#!/usr/bin/env python3
"""
Script 4: Random Initialization Test

The killer demo: Take the winning topology from Script 3 and apply it to a
FRESH random initialization (not θ₀). Try to train it to 80% accuracy.

Hypothesis: It will fail, demonstrating that topology alone isn't enough.
You need the (topology, θ₀) pair - that's what makes it a lottery ticket.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from safetensors.torch import load_file
import matplotlib.pyplot as plt
from pathlib import Path

# Different seed from Script 1 to ensure different initialization
torch.manual_seed(12345)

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
    """Load Fashion-MNIST dataset"""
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

def train_with_mask(model, train_loader, test_loader, device, mask, max_epochs=10):
    """Train model with mask applied, returning accuracy history"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("\nTraining progress:")
    print("-" * 50)

    accuracies = []

    for epoch in range(max_epochs):
        model.train()
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            # Apply mask after optimizer step to keep masked weights at zero
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if 'weight' in name and name in mask:
                        param.data *= mask[name].to(device)

        accuracy = evaluate(model, test_loader, device)
        accuracies.append(accuracy)
        print(f"Epoch {epoch + 1}/{max_epochs}: {accuracy:.2f}%")

    return accuracies

def main():
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}\n")

    # Load data
    print("Loading Fashion-MNIST...")
    train_loader, test_loader = load_fashion_mnist()

    # Load winning topology from Script 3
    print("Loading winning topology mask...")
    mask = load_file('model_pruned_topology.safetensors')

    # Count parameters in mask
    total_params = sum(m.numel() for m in mask.values())
    active_params = sum(int((m > 0).sum().item()) for m in mask.values())
    sparsity = 100 * (1 - active_params / total_params)

    print(f"Topology: {active_params}/{total_params} parameters ({sparsity:.1f}% sparse)")

    # Create model with FRESH random initialization (different seed!)
    print("\nCreating model with FRESH random initialization...")
    print("(Using seed 12345, NOT the original θ₀ from seed 42)")
    model = TinyNet().to(device)

    # Apply mask to initial weights
    print("\nApplying winning topology to fresh random weights...")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if 'weight' in name and name in mask:
                param.data *= mask[name].to(device)

    # Test initial accuracy
    initial_accuracy = evaluate(model, test_loader, device)
    print(f"Initial accuracy (before training): {initial_accuracy:.2f}%")

    # Train
    max_epochs = 36
    print(f"\nAttempting to train to 80% accuracy (max {max_epochs} epochs)...")
    accuracies = train_with_mask(model, train_loader, test_loader, device, mask, max_epochs=max_epochs)

    # Generate plot
    print("\nGenerating training curve plot...")
    Path('./plots').mkdir(exist_ok=True)

    plt.figure(figsize=(10, 6))
    epochs = list(range(1, len(accuracies) + 1))
    plt.plot(epochs, accuracies, 'b-o', linewidth=2, markersize=4)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Random Initialization Training Curve', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.axhline(y=80, color='r', linestyle='--', alpha=0.5, label='80% target')
    plt.legend()
    plt.savefig('./plots/random_init_training_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved plot to ./plots/random_init_training_curve.png")

    # Results
    final_accuracy = accuracies[-1]
    best_accuracy = max(accuracies)

    print("\n" + "=" * 70)
    print("RESULTS:")
    print("=" * 70)
    print(f"Topology: {active_params} parameters ({sparsity:.1f}% sparse)")
    print(f"Initial accuracy: {initial_accuracy:.2f}%")
    print(f"Best accuracy:    {best_accuracy:.2f}%")
    print(f"Final accuracy:   {final_accuracy:.2f}%")
    print(f"Target accuracy:  80.00%")
    print()

    if best_accuracy >= 80.0:
        print("❌ UNEXPECTED: The network reached 80% with random initialization!")
        print("   This would contradict the lottery ticket hypothesis.")
    else:
        print("✓ EXPECTED: The network failed to reach 80% accuracy.")
        print("  This demonstrates that topology alone is not enough.")
        print("  The winning ticket requires BOTH the topology AND the original θ₀.")
        gap = 80.0 - best_accuracy
        print(f"  (Fell short by {gap:.2f} percentage points)")

    print("\nDone!")

if __name__ == '__main__':
    main()
