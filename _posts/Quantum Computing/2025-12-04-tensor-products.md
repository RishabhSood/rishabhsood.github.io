---
title: "Tensor Products"
date: 2025-12-04 21:40 +0530
description: "Combining systems, bases and operators with the tensor product and its matrix representation."
categories: [Quantum Computing]
tags: [quantum_computing]
parent: an-introduction-to-quantum-computing
order: 3
---

```import-definitions
from: glossary
terms:
  - basis
  - column-vector
  - complex-conjugate
  - complex-number
  - hermitian-conjugate
  - hermitian-operator
  - hilbert-space
  - inner-product
  - matrix
  - operator
  - orthonormal-basis
  - quantum-system
  - qubit
  - scalar
  - scalar-multiplication
  - superposition
  - tensor-product
  - transpose
  - unitary-operator
  - vector
```

## Introduction

- A typical byte in a computer is represented as follows:

    $01010101$

- The very same byte can be represented in a quantum computer (called a ***Qubyte***) as follows:

    $\ket{0},\ket{1},\ket{0},\ket{1},\ket{0},\ket{1},\ket{0},\ket{1}$

    *or*

    $\left[\begin{array}{ll}1 \\ 0\end{array}\right] , \left[\begin{array}{ll}0 \\ 1\end{array}\right] , \left[\begin{array}{ll}1 \\ 0\end{array}\right] ,\left[\begin{array}{ll}0 \\ 1\end{array}\right] ,\left[\begin{array}{ll}1 \\ 0\end{array}\right] ,\left[\begin{array}{ll}0 \\ 1\end{array}\right] ,\left[\begin{array}{ll}1 \\ 0\end{array}\right] , \left[\begin{array}{ll}0 \\ 1\end{array}\right]$

- We now, need a way to combine these quantum systems together into one quantity.

<u>**VIA TENSOR PRODUCT**</u>

- For this purpose, we use the ***Tensor Product,*** which is denoted by $\otimes$.

    > Mathematically, the tensor product of matrices, is a function:
    >
    > $\otimes : \mathbb{C}^{m \times m^{'}} \times \mathbb{C}^{n \times n^{'}} \longrightarrow \mathbb{C}^{mn \times m^{'}n^{'}}$
    >
    > and it is defined as:
    >
    > $(A \otimes B)[j, k] = A[j/n,k/m]  \times B[j \% n, k \% m]$
    >
    > it is derived, that for vectors:
    >
    > $\otimes : \mathbb{C}^{m} \times \mathbb{C}^{n} \longrightarrow \mathbb{C}^{m\times n}$

    - <u>General Example (Matrix)</u>

        Consider two matrices:

        ![Introduction - figure 1](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-49.png)

        The tensor product of these two matrices, is then defined as:

        ![Introduction - figure 2](/assets/posts/quantum/qubits-quantum-states-complex-vector-spaces-50.png)

    - <u>General Example (Vector)</u>

        $\ket{0} \otimes \ket{1} = \left[\begin{matrix}1 \\ 0\end{matrix}\right] \otimes \left[\begin{matrix}0 \\ 1\end{matrix}\right] = \left[\begin{matrix}1 \times \left[\begin{matrix}0 \\ 1\end{matrix}\right] \\ 0 \times \left[\begin{matrix}0 \\ 1\end{matrix}\right]\end{matrix}\right] = \left[\begin{matrix}0 \\ 1 \\ 0 \\ 0\end{matrix}\right]$

    - <u>Bits as a vector</u>

        **Q. Represent 101 as a vector in $(\mathbb{C^2})^{\otimes 3} = \mathbb{C}^8$.**

        **Sol.**

        $101 = \ket{1} \otimes \ket{0} \otimes \ket{1}$

      $= \left[\begin{matrix}0 \\ 1\end{matrix}\right] \otimes \left[\begin{matrix}1 \\ 0\end{matrix}\right] \otimes \left[\begin{matrix}0 \\ 1\end{matrix}\right]$

      $= \left[\begin{matrix}0 \times \left[\begin{matrix}1 \\ 0\end{matrix}\right] \\ 1 \times \left[\begin{matrix}1 \\ 0\end{matrix}\right]\end{matrix}\right] \otimes \left[\begin{matrix}0 \\ 1\end{matrix}\right] = \left[\begin{matrix}0 \\ 0 \\ 1 \\ 0\end{matrix}\right]\otimes \left[\begin{matrix}0 \\ 1\end{matrix}\right]$

      $= \left[\begin{matrix}0 \times \left[\begin{matrix}0 \\ 1 \end{matrix}\right] \\ 0 \times \left[\begin{matrix}0 \\ 1 \end{matrix}\right] \\ 1 \times \left[\begin{matrix}0 \\ 1 \end{matrix}\right] \\ 0 \times \left[\begin{matrix}0 \\ 1 \end{matrix}\right]\end{matrix}\right] = \left[\begin{matrix}0 \\ 0 \\ 0 \\ 0 \\ 0 \\ 1 \\ 0 \\ 0 \end{matrix}\right]$

- Via the tensor product, we now write our byte $01010101$ as:

    $\ket{0}\otimes\ket{1}\otimes\ket{0}\otimes\ket{1}\otimes\ket{0}\otimes\ket{1}\otimes\ket{0}\otimes\ket{1}$

    *This representation is, then condensed and written as:*

    $\ket{01010101}$

- Similarly, any byte can now be represented as an element of:

    $\mathbb{C}^2 \otimes \mathbb{C}^2 \otimes \mathbb{C}^2 \otimes \mathbb{C}^2 \otimes \mathbb{C}^2 \otimes \mathbb{C}^2 \otimes\mathbb{C}^2 \otimes \mathbb{C}^2 = (\mathbb{C}^2)^{\otimes 8} \sim \mathbb{C}^{256}$

    $\begin{matrix}\ket{00000000}\\\ket{00000001}\\\ket{00000010}\\\vdots\\\ket{11111110}\\\ket{11111111}\end{matrix} \in (\mathbb{C^2})^{\otimes 8}$

<u>**COLUMN VECTOR REPRESENTATION**</u>

- A byte can also be represented by a column vector as follows:

    $\begin{matrix}00000000\\00000001\\00000010\\\vdots\\11111110\\11111111\end{matrix}\left[\begin{matrix}0\\0\\0\\\vdots\\1\\0\end{matrix}\right] = \ket{11111110}$

- Clearly, such a column vector (doesn’t permit superposition) is only applicable for classical computers, thus for a quantum computer the same column vector will be written as:

    $\begin{matrix}00000000\\00000001\\00000010\\\vdots\\11111110\\11111111\end{matrix}\left[\begin{matrix}\alpha_1\\\alpha_2\\\alpha_3\\\vdots\\\alpha_{255}\\\alpha_{256}\end{matrix}\right]$    where,   $\sum_{i=1}^{256} |\alpha_i|^2 = 1$

    This, implies that indicating the state of eight qubits requires 256 complex numbers.

    *Emulating a quantum computer, as small as that with a 64-qubit register, would require storing $2^{64}$ on a classical computer, which is way beyond the current storage capacity.*

<u>**PAIR OF QUBITS**</u>

- A pair of qubits can we written in the following different ways:

    $\begin{matrix}\ket{0} \otimes \ket{1} & \ket{0 \otimes  1} & \ket{0}\ket{1} & \ket{0,1} &\ket{01}\end{matrix}$

- Yet another way to represent this qubit pair is via column vector representation:

    $\begin{matrix}00\\01\\10\\11\end{matrix}\left[\begin{matrix}0\\1\\0\\0\end{matrix}\right]$

- A general state of a two-qubit system can be written as

    $\ket{\psi} = c_{0,0}\ket{00} + c_{0,1}\ket{01} + c_{1,0}\ket{10} + c_{1,1}\ket{11} = \begin{matrix}00\\01\\10\\11\end{matrix}\left[\begin{matrix}c_{0,0}\\c_{0,1}\\c_{1,0}\\c_{1,1}\end{matrix}\right]$

- The tensor product of two states is not commutative:

    $\ket{0 \otimes 1} \ne \ket{1 \otimes 0}$

## Formal Definition

Given, two ***Hilbert Spaces*** $H_1$ & $H_2$ of dimentions $N_1$ & $N_2$ respectively, we can put them together to construct a larger ***Hilbert Space*** $H = H_1 \otimes H_2$ of dimension $N_1.N_2$.

![Formal Definition - figure 3](/assets/posts/quantum/tensor-products-03.png)

## Properties

1. **LINEARITY**

    Tensor product of two vectors is linear wrt to:

    - *Addition*

        $\ket{\phi} \otimes [\ket{\chi_1} + \ket{\chi_2}] =  \ket{\phi}\otimes\ket{\chi_1} + \ket{\phi}\otimes\ket{\chi_2}$

        *and*

        $[\ket{\chi_1} + \ket{\chi_2}] \otimes  \ket{\phi} = \ket{\chi_1}\otimes\ket{\phi} + \ket{\chi_2}\otimes\ket{\phi}$

    - *Scalars*

        $\alpha(\ket{\phi} \otimes \ket{\chi}) = \ket{\phi} \otimes (\alpha\ket{\chi}) = (\alpha\ket{\phi}) \otimes \ket{\chi}$

2. **COMMUTATIVITY**

    Tensor product of two vectors may not be necessarily commutative:

    ![Properties - figure 4](/assets/posts/quantum/tensor-products-04.png)

3. **DISTRIBUTIVITY**

    Tensor product of two vectors is distributive wrt to:

    - *Adjoint*

        $({\ket{A}\otimes \ket{B}})^\dagger = \ket{A}^\dagger \otimes \ket{B}^\dagger$

    - *Transpose*

        $({\ket{A}\otimes \ket{B}})^T = \ket{A}^T \otimes \ket{B}^T$

    - *Conjugate*

        $({\ket{A}\otimes \ket{B}})^* = \ket{A}^* \otimes \ket{B}^*$

4. **Nth TENSOR PRODUCT**

    The following shorthand notation is used to denote the nth tensor product of a given vector:

    $(\mathbb{C}^k)^{\otimes n} = \mathbb{C}^k \otimes \mathbb{C}^k \dots \otimes \mathbb{C}^k$

## Orthonormal Basis

Given, a hilbert space $H$ (with an orthornormal basis $\ket{w_i}$ resulting from tensor product of hilbert space $H_1$ & $H_2$ with orthonormal basis $\ket{u_i}$ & $\ket{v_i}$ respectively, it is found that:

$\ket{w_i} = \ket{u_i} \otimes \ket{v_i}%$

- <u>*Illustration*</u>

    ![Orthonormal Basis - figure 5](/assets/posts/quantum/tensor-products-05.png)

    ![Orthonormal Basis - figure 6](/assets/posts/quantum/tensor-products-06.png)

<u>EXPANDED FORM</u>

As, learnt previously we can express any vector $\ket{\psi_1} \in H_1$ & $\ket{\psi_2} \in H_2$ wrt to their orthonormal basis as follows:

$\ket{\psi_1} = \alpha_1\ket{u_1} + \alpha_2\ket{u_2} \dots \alpha_n\ket{u_n}$

$\ket{\psi_2} = \beta_1\ket{v_1} + \beta_2\ket{v_2} \dots \beta_n\ket{v_n}$

Then, we can write (*by linearity over scalar multiplication*):

$\ket{\psi_1} \otimes \ket{\psi_2} = \sum_{i=1}^{n}\sum_{j=1}^{m}\alpha_i\beta_j(\ket{u_i}\otimes\ket{v_j})$

## Computing Inner Products

Consider, two vector $\ket{\psi_1}$ & $\ket{\psi_2}$ belonging to the hilbert space $H = H_1 \otimes H_2$:

$\ket{\psi_1} = \ket{\phi_1} \otimes \ket{\chi_1}$

$\ket{\psi_2} = \ket{\phi_2} \otimes \ket{\chi_2}$

*where,*

$\ket{\phi_i} \in H_1$   &    $\ket{\chi_i} \in H_2$

*Then,*

$\braket{\psi_1|\psi_2} = (\bra{\phi_1} \otimes \bra{\chi_1})(\ket{\phi_2} \otimes \ket{\chi_2}) = \braket{\phi_1|\phi_2}\braket{\chi_1|\chi_2}$

- <u>*Illustration*</u>

    ![Computing Inner Products - figure 7](/assets/posts/quantum/tensor-products-07.png)

## Operators & Tensor Products

- Consider, $\ket{\phi_i} \in H_1$ & $\ket{\chi_i} \in H_2$

    further, let $A$ & $B$ be two operators that act on vectors belonging to hilbert space $H_1$ & $H_2$ respectively.

- Then, for a vector $\ket{\psi_1} \in H =H_1 \otimes H_2$, we can define an operator $A \otimes B$, such that:

    $(A \otimes B)\ket{\psi_i} = (A \otimes B)(\ket{\phi_i} \otimes \ket{\chi_i}) = (A\ket{\phi})\otimes(B\ket{\chi})$

- <u>*Illustration*</u>

    ![Operators & Tensor Products - figure 8](/assets/posts/quantum/tensor-products-08.png)

<u>**PROPERTIES**</u>

1. <u>*Linearity*</u>

    $(A \otimes B)\sum_i(c_i\ket{\phi_i} \otimes \ket{\chi_i})$

    $=\sum_ic_i(A \otimes B)(\ket{\phi_i} \otimes \ket{\chi_i})$

    $=\sum_ic_i(A\ket{\phi_i} \otimes B\ket{\chi_i})$

2. Given two operators $A$ & $B$, $A \otimes B$ is:
    - *Hermitian*, if $A$ & $B$ are *hermitian*.
        - Proof

            ![Operators & Tensor Products - figure 9](/assets/posts/quantum/tensor-products-09.png)

            ![Operators & Tensor Products - figure 10](/assets/posts/quantum/tensor-products-10.png)

    - *Unitary*, if $A$ & $B$ are *unitary*.
    - *Positive*, if $A$ & $B$ are *positive*.

## Tensor/Kronecker Product of Matrices

Consider, the following two Operators in two-dimensional Hilbert Spaces:

$A = \begin{pmatrix}a_{11} & a_{12} \\ a_{21} & a_{22}\end{pmatrix}$,    $B =\begin{pmatrix}b_{11} & b_{12} \\ b_{21} & b_{22}\end{pmatrix}$

The matrix representation of the tensor product of these two operators is then given by:

$A \otimes B = \begin{pmatrix}a_{11} * \begin{pmatrix}b_{11} & b_{12} \\ b_{21} & b_{22}\end{pmatrix} & a_{12} * \begin{pmatrix}b_{11} & b_{12} \\ b_{21} & b_{22}\end{pmatrix} \\ a_{21} * \begin{pmatrix}b_{11} & b_{12} \\ b_{21} & b_{22}\end{pmatrix} & a_{22} * \begin{pmatrix}b_{11} & b_{12} \\ b_{21} & b_{22}\end{pmatrix}\end{pmatrix}$

$=\begin{pmatrix} \begin{matrix}a_{11}b_{11} & a_{11}b_{12} \\ a_{11}b_{21} & a_{11}b_{22}\end{matrix} &  \begin{matrix}a_{12}b_{11} & a_{12}b_{12} \\ a_{12}b_{21} & a_{12}b_{22}\end{matrix} \\  \begin{matrix}a_{21}b_{11} & a_{21}b_{12} \\ a_{21}b_{21} & a_{21}b_{22}\end{matrix} &  \begin{matrix}a_{22}b_{11} & a_{22}b_{12} \\ a_{22}b_{21} & a_{22}b_{22}\end{matrix}\end{pmatrix}$

- <u>*Illustration*</u>

    ![Tensor/Kronecker Product of Matrices - figure 11](/assets/posts/quantum/tensor-products-11.png)

```definition
term: Kronecker product
meaning: A block matrix constructed by multiplying every entry of the first matrix by the entire second matrix.
```

```definition
term: Qubyte
aliases:
  - quantum byte
meaning: A register of eight qubits with a state space of dimension 256.
```
