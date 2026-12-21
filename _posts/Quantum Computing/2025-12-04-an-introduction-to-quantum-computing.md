---
title: An Introduction to Quantum Computing
date: 2025-12-04 21:40 +0530
categories: [Quantum Computing]
tags: [quantum_computing, introduction]     # TAG names should always be lowercase
math: true
toc: true
mermaid: true
description: An undergraduate introduction to quantum computing, from complex vector spaces to quantum algorithms and cryptography.
---

```import-definitions
from: glossary
terms:
  - density-operator
  - entanglement
  - measurement
  - phase-estimation
  - qft
  - quantum-computing
  - quantum-cryptography
  - quantum-gate
  - quantum-state
  - qubit
  - teleportation
  - tensor-product
```

## Notes

These are my undergraduate notes on quantum computing. We start with a single qubit and the linear algebra behind its quantum state. Tensor products let us describe several qubits together, and density operators let us describe what we know about a system even when its state is uncertain.

From there, we look at measurement, entanglement and quantum gates before building up to the quantum Fourier transform, phase estimation, quantum cryptography and teleportation.