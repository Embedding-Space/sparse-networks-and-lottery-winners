# Sparse Networks and Lottery Winners

Demonstration scripts for exploring the Lottery Ticket Hypothesis using Fashion-MNIST and a tiny neural network (784→8→4→10, ~6,300 parameters).

## Prerequisites

```bash
uv sync
```

## Scripts

Run these in order. Each script builds on artifacts from previous ones.

### 1_baseline.py

Trains the baseline network from scratch. Initializes a 784→8→4→10 fully-connected network, saves the initial random weights as θ₀, trains to 85% accuracy on Fashion-MNIST (typically <10 epochs), and analyzes the trained weight distribution.

**Outputs:**
- `model_initial.safetensors` - Initial random weights (θ₀)
- `model_trained.safetensors` - Trained model weights
- `plots/initial_weight_histogram.png` - Distribution of θ₀
- `plots/trained_weight_histogram.png` - Distribution after training

**Key insight:** Most trained weights cluster near zero, suggesting many connections contribute little.

### 2_pruning.py

Explores magnitude-based pruning on the trained network. Loads the trained model and progressively zeros out the smallest weights by percentile (0%, 10%, 20%, ..., 90%), measuring accuracy at each sparsity level.

**Outputs:**
- `plots/accuracy_vs_sparsity.png` - Accuracy degradation curve

**Key insight:** The network maintains 80%+ accuracy even when ~30% of weights are zeroed out, confirming that a sparse subnetwork is doing the real work.

### 3_lottery_ticket.py

Implements the Lottery Ticket Hypothesis iterative pruning algorithm. Starts from θ₀, trains to 80% accuracy, identifies and prunes the smallest 20% of active weights, resets to θ₀ with the new mask, and repeats. Continues until accuracy falls below 60%.

**Outputs:**
- `model_pruned_topology.safetensors` - The winning ticket topology (mask)
- `plots/lottery_ticket_results.png` - Accuracy vs. sparsity across pruning rounds

**Key insight:** Through iterative pruning we can identify a sparse subnetwork (~91% sparse, ~544 parameters) that achieves 80%+ accuracy when initialized at θ₀.

### 4_random_init.py

The critical test: applies the winning topology to a *fresh* random initialization (seed 12345 instead of 42) and attempts to train to 80% accuracy. Trains for up to 36 epochs and plots the learning curve.

**Outputs:**
- `plots/random_init_training_curve.png` - Training progress over 36 epochs

**Key insight:** Random initialization with the same topology falls short of 80% accuracy, demonstrating that the "lottery ticket" is the combination of (topology, θ₀), not topology alone.

## The Lottery Ticket Hypothesis

The demonstration shows that:

1. Dense networks contain trainable sparse subnetworks
2. These winning tickets require both the right topology *and* the right initialization
3. Training a large network explores a vast combinatorial space of possible subnetworks (C(6344, 544) = 10¹⁰⁸⁹ possibilities)

The "lottery" metaphor: training doesn't find the one optimal network, it simultaneously tests countless sparse subnetworks in parallel until one wins.
