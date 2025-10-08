#!/usr/bin/env python3
"""
Script 3: Lottery Ticket Hypothesis - Iterative Pruning

Implement the LTH iterative magnitude pruning algorithm:
1. Load θ₀ (initial weights)
2. Apply current mask
3. Train to 80% accuracy
4. Prune smallest 20% of remaining active weights
5. Reset to θ₀ and repeat

Stop when we can no longer reach 80% accuracy.
Save the winning mask and plot accuracy vs parameter count.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from safetensors.torch import load_file, save_file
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

def train_to_target(model, train_loader, test_loader, device, mask, target_accuracy=80.0, max_epochs=10):
    """Train model with mask until target accuracy is reached or max epochs"""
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

            # Apply mask after optimizer step to keep masked weights at zero
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if 'weight' in name and name in mask:
                        param.data *= mask[name].to(device)

        accuracy = evaluate(model, test_loader, device)
        print(f"  Epoch {epoch + 1}/{max_epochs}, Accuracy: {accuracy:.2f}%")

        if accuracy >= target_accuracy:
            return True, accuracy

    return False, accuracy # pyright: ignore[reportPossiblyUnboundVariable]

def create_pruning_mask(model, current_mask, prune_fraction=0.2):
    """
    Create new mask by pruning the smallest `prune_fraction` of currently active weights.
    Returns updated mask and the number of remaining parameters.
    """
    # Collect all currently active weights
    active_weights = []
    weight_info = []

    for name, param in model.named_parameters():
        if 'weight' in name:
            mask = current_mask.get(name, torch.ones_like(param.data))
            active_indices = mask > 0
            active_vals = param.data[active_indices].abs().cpu().numpy()

            for val in active_vals:
                active_weights.append(val)
                weight_info.append(name)

    # Find threshold for pruning
    if len(active_weights) == 0:
        return current_mask, 0

    active_weights = np.array(active_weights)
    threshold = np.percentile(active_weights, prune_fraction * 100)

    # Create new mask
    new_mask = {}
    total_params = 0
    remaining_params = 0

    device = next(model.parameters()).device

    for name, param in model.named_parameters():
        if 'weight' in name:
            old_mask = current_mask.get(name, torch.ones_like(param.data))
            # Keep weights that are either: (1) already masked, OR (2) active AND above threshold
            new_mask[name] = ((old_mask > 0) & (param.data.abs() >= threshold)).float().to(device)

            total_params += param.data.numel()
            remaining_params += int(new_mask[name].sum().item())

    return new_mask, remaining_params

def plot_results(results, output_dir='./plots'):
    """Plot accuracy vs sparsity"""
    Path(output_dir).mkdir(exist_ok=True)

    sparsities = [r['sparsity'] for r in results]
    accuracies = [r['accuracy'] for r in results]

    plt.figure(figsize=(10, 6))
    plt.plot(sparsities, accuracies, 'b-o', linewidth=2, markersize=4)
    plt.xlabel('Sparsity (%)', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Accuracy vs. Sparsity (Iterative Magnitude Pruning)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 100)
    plt.ylim(0, 100)

    # Add horizontal line at 80% accuracy
    plt.axhline(y=80, color='r', linestyle='--', alpha=0.5, label='80% target')
    plt.legend()

    plt.savefig(f'{output_dir}/lottery_ticket_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved plot to {output_dir}/lottery_ticket_results.png")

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

    # Load initial weights (θ₀)
    print("Loading initial weights (θ₀)...")
    initial_state = load_file('model_initial.safetensors')

    # Initialize mask (start with no pruning)
    current_mask = {}
    for name in initial_state.keys():
        if 'weight' in name:
            current_mask[name] = torch.ones_like(initial_state[name]).to(device)

    # Iterative pruning loop
    print("\nStarting iterative magnitude pruning (LTH)...")
    print("=" * 70)

    results = []
    round_num = 0
    last_successful_mask = None
    last_successful_params = 0

    while True:
        round_num += 1
        print(f"\nRound {round_num}:")

        # Reset to θ₀
        model = TinyNet().to(device)
        model.load_state_dict(initial_state)

        # Apply current mask
        with torch.no_grad():
            for name, param in model.named_parameters():
                if 'weight' in name and name in current_mask:
                    param.data *= current_mask[name].to(device)

        # Count active parameters
        total_params = sum(p.numel() for name, p in model.named_parameters() if 'weight' in name)
        active_params = sum(int((current_mask[name] > 0).sum().item())
                          for name in current_mask.keys())
        sparsity = 100 * (1 - active_params / total_params)

        print(f"  Parameters: {active_params}/{total_params} ({sparsity:.1f}% sparse)")
        print(f"  Training from θ₀...")

        # Train
        success, accuracy = train_to_target(model, train_loader, test_loader, device,
                                           current_mask, target_accuracy=80.0, max_epochs=10)

        results.append({
            'round': round_num,
            'params': active_params,
            'accuracy': accuracy,
            'sparsity': sparsity,
            'success': success
        })

        # Continue pruning regardless of success/failure until accuracy drops below 50%
        if accuracy < 60.0:
            print(f"  ✗ Accuracy dropped below 60% (final: {accuracy:.2f}%)")
            print(f"\nStopping. Accuracy has degraded significantly.")
            break

        if success:
            print(f"  ✓ Success! Reached {accuracy:.2f}%")
            last_successful_mask = {k: v.clone() for k, v in current_mask.items()}
            last_successful_params = active_params
        else:
            print(f"  ○ Failed to reach 80% but continuing (final: {accuracy:.2f}%)")

        # Prune 20% of remaining active weights
        print(f"  Pruning smallest 20% of active weights...")
        current_mask, new_param_count = create_pruning_mask(model, current_mask, prune_fraction=0.2)

        if new_param_count == 0:
            print(f"  No parameters remaining. Stopping.")
            break

        print(f"  Next round will have {new_param_count} parameters")

    # Save winning ticket
    if last_successful_mask:
        print("\nSaving winning ticket topology...")
        save_file(last_successful_mask, 'model_pruned_topology.safetensors')
        print("Saved to model_pruned_topology.safetensors")

    # Generate plot
    print("\nGenerating plot...")
    plot_results(results)

    # Summary
    print("\n" + "=" * 70)
    print("Summary:")
    for r in results:
        status = "✓" if r['success'] else "✗"
        print(f"  Round {r['round']}: {r['params']:4d} params, "
              f"{r['sparsity']:5.1f}% sparse, {r['accuracy']:5.2f}% accuracy {status}")

    print("\nDone!")

if __name__ == '__main__':
    main()
