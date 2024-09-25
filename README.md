# Thesis Topic: Resource-Constrained AI on RISC-V

## Objective
The aim of this thesis is to optimize AI models for resource-constrained RISC-V hardware, focusing on reducing latency, computational load, and memory usage. Optimization can be applied to a pretrained model or during training, with the goal of achieving efficient performance under the hardware's constraints.

## Scope

### 1. Survey of State of the Art
A survey will review current state-of-the-art techniques for optimizing AI models under resource constraints, with a particular focus on methods addressing latency, computational, and memory limitations. The most recent and effective methods, especially for RISC-V, will be identified.

### 2. Optimization Techniques
Optimization strategies will be applied, either on pretrained models or during training, including:

- **Quantization**: Reducing precision to decrease memory and computational requirements.
- **Knowledge Distillation**: Training smaller models using the output of larger models as guidance.
- **Pruning**: Removing unnecessary parameters to reduce computational and memory load.
- **Neural Architecture Search (NAS)** (if time permits): Automating the discovery of efficient network architectures suited to RISC-V hardware.

### 3. Dataset Considerations
The datasets chosen should enable the examination of model performance in terms of computational efficiency, latency, and memory constraints. 
- **CIFAR10** and **CIFAR100** will serve as benchmarks for evaluating different architectures.
- The **position detection dataset** offered by Delta will be utilized to explore its applicability and performance in the context of resource-constrained AI.

### 4. Hardware Considerations
The **RISC-V architecture** will guide the optimization process, focusing on reducing latency, memory usage, and computational demands in alignment with the hardware's capabilities. If time permits, a **performance comparison between RISC-V and the C2000 platform** will be included to provide insights into optimization across different hardware architectures.

## Expected Outcomes
- An AI model optimized for **RISC-V hardware** with reduced latency, computational load, and memory usage.
- A performance comparison between **RISC-V and C2000 hardware** (if feasible).
- Exploration of the **position detection dataset** from Delta.
- A survey that provides an overview of the latest methods for optimizing AI on resource-constrained devices.
