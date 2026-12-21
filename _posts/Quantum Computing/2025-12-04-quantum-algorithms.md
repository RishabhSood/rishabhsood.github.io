---
title: "Quantum Algorithms"
date: 2025-12-04 21:40 +0530
description: "Using interference and oracles in the Deutsch, Deutsch-Jozsa and Bernstein-Vazirani algorithms."
categories: [Quantum Computing]
tags: [quantum_computing]
parent: an-introduction-to-quantum-computing
order: 10
---

```import-definitions
from: glossary
terms:
  - amplitude
  - computational-basis
  - dot-product
  - hadamard-gate
  - interference
  - linear-combination
  - measurement
  - operator
  - phase-gate
  - quantum-computing
  - quantum-system
  - qubit
  - superposition
  - tensor-product
  - unitary-operator
```

## Characteristics of a Quantum System

> The 2 Characteristics of a Quantum System, which are helpful in designing better algorithms for Quantum Systems are:
>
> 1. <u>**Superposition:**</u>
>
>     Superposition or Linear Combination of states helps perform parallel computations in a Single Circuit (In short, it speeds up the Execution).
>
> 2. <u>**Interference:**</u>
>
>     Helps us to gain infromation about a function $f(x)$ wrt various input values of $x$.
>
>     $\therefore$ it deduces certain global properties of the given function.
>

### Importance of $H-Gate$

- Helps create a superposition of states in the form of COMPUTATIONAL BASIS.
- Further, $H(H\ket{\psi}) = \ket{\psi}$, for any state $\ket{\psi} = a\ket{0} + b\ket{1}$.
- Hadmard Transform : $n$ Hadamard gates acting in parallel on $n$ Qubits creating a Superposition Phenomenon.

    *here,* $x$ *is represented in binary (one can clearly notice that the superposition has generated all possible n-qubit states with equal probability):*

    $(H\ket{0})^{\otimes n} = \left (\large \frac{\ket{0} + \ket{1}}{\sqrt{2}}\normalsize \right )^{\otimes n} = \large \frac{1}{\sqrt{2^{n}}} \normalsize \sum_{x=0}^{2^n - 1}\ket{x}$

- *Let’s now see , the affect of applying the Hadamard gate to each qubit of a general register of n-qubits:*

    *Say,* $\ket{x} = \ket{011}$

    *Then, applying the Hadamard Gate, to each qubit, results in:*

    $H\ket{0} \otimes H\ket{1} \otimes H\ket{1} =$

    $\left(\large \frac{\ket{0} + \ket{1}}{\sqrt{2}}\right) \otimes \left(\large \frac{\ket{0} - \ket{1}}{\sqrt{2}}\right)\otimes \left(\large \frac{\ket{0} - \ket{1}}{\sqrt{2}}\right) =$

    $\large\frac{1}{2\sqrt{2}}\small(\ket{000} - \ket{001} - \ket{010} + \ket{011} +\ket{100} - \ket{101} - \ket{110} + \ket{111})$

    *notice, the states with “odd” number of **ones** matching with the orignal state are negative while the “even” ones are positive. Thus, we can (generalize and) rewrite the above Hadmard result as:*

    $\large\frac{1}{2\sqrt 2}\sum_{y=0}^{2^n - 1}\normalsize(-1)^{\textrm{number of matching ones in x,y}}\ket{y}$

    *The number of matching ones, can then simply be found by taking the bitwise dot product of* $x$ *&* $y$*, i.e.*

    $x.y = x_0y_0\oplus x_1y_1\oplus\dots\oplus x_{n-1}y_{n-1}$

    *Giving us the final result of appling Hadamard gate on each qubit of a* $n-qubit$ *register* $\ket{x}$*:*

    $\large\frac{1}{\sqrt{2^n}}\sum_{y=0}^{2^n - 1}\normalsize(-1)^{x.y}\ket{y}$

### Discrete Phase Gate

- Given by

    $R_k = \left[\begin{matrix}1 & 0\\0 & e^{2\pi i/2^k}\end{matrix}\right]$    where, $k = \{0, 1, 2, \dots\}$

- $R_3 = T$ (or $\pi/8$ gate)

### Serial & Parallel Operations

- Serial operations are given by product of operators:

    ![Serial & Parallel Operations - figure 1](/assets/posts/quantum/quantum-algorithms-01.png)

- Parallel operations are given by tensor product of operators to be applied in parallel:

    ![Serial & Parallel Operations - figure 2](/assets/posts/quantum/quantum-algorithms-02.png)

### Quantum Interference

> Addition of Probability Amplitudes.
>
- For example, consider the initial state:

    $\ket{\psi} = \large \frac{\ket{0} + \ket{1}}{\sqrt{2}}$

    it’s evident that the probability of measuring either $\ket{0}$ or $\ket{1}$ is (individually) = $\frac{1}{2}$.

- However, if we apply the Hadamard Gate to this state, the resulting state will become:

    $H(\ket{\psi}) = \large\frac{1}{\sqrt{2}}\left[ \frac{\ket{0} + \ket{1}}{\sqrt{2}} + \large \frac{\ket{0} - \ket{1}}{\sqrt{2}}\right]\normalsize = \ket{0}$

    We notice a:

    - Positive interference effect wrt $\ket{0}$, & a
    - Negative interference effect wrt $\ket{1}$.

## Deutsch-Jozsa Algorithm

> <u>*Problem Statement:*</u>
>
>
> To determine whether a given boolean function $f(x)$ is constant or balanced. A function is said to be:
>
> - **Constant**, if $f(x) = 0$ ***or*** $f(x) = 1$ for all inputs. *Example*:
>
>     $f(x_0) = 0$
>
> - **Balanced**, if $f(x) = 0$ for half of the inputs and $f(x) = 1$ for the other half. *Example:*
>
>     $f(x_0, x_1, x_2) = x_0 \oplus x_1 \oplus x_2$
>
>     ![Deutsch-Jozsa Algorithm - figure 3](/assets/posts/quantum/quantum-algorithms-03.png)
>

**THE CLASSICAL COMPUTING APPROACH**

- In order to determine the nature of the hidden Boolean function $f(x)$, which takes $n$ inputs, we’ll have to make $2^{n-1} + 1$ tries in the worst case scenario in-order to determine the true nature of the provided Boolean function.
- One can consider the example of the Boolean function $f(x_0 \oplus x_1)$, which takes two ($n$) inputs. Let’s consider the scenario, where we start taking inputs in the following order:
    - $(x_0, x_1) = (0, 0) \implies f(x_0, x_1) = 0$
    - $(x_0, x_1) = (1, 1) \implies f(x_0, x_1) = 0$
    - $(x_0, x_1) = (1, 0) \implies f(x_0, x_1) = 1$

    Thus, it took us $2^{n-1} + 1 = 3$ tries to determine the nature of the function $f(x)$.

- Clearly, this approach is not efficient, as it takes exponential time in the worst case scenario !. We can however, resolve the same problem via Quantum Computing in $O(1)$ time!

**QUANTUM SOLUTION**

1. We start by preparing an $n-qubit$ register initalized to $\ket{0}^{\otimes n}$. (Here, $n$ is the number of inputs taken by the hidden boolean function). An additional ***single qubit*** register is prepared and initialized to $\ket{1}$.

    $\begin{matrix}\ket{a} = \ket{0}^{\otimes n} =\ket{0...0} & \ket{b} = \ket{1}\end{matrix}$

    *The overall state can, then be represented by:*

    $\ket{\psi_0} = \ket{a}\ket{b}$

2. <u>**Superposition**</u>

    A Hadamard Gate is applied to each qubit (present in the overall state). Recall that:

    $\begin{matrix}H\ket{0} = \large \frac{\ket{0} + \ket{1}}{\sqrt{2}}&\normalsize H\ket{1} = \large \frac{\ket{0} - \ket{1}}{\sqrt{2}}\end{matrix}$

    *Thus, applying a Hadmard gate to each qubit in* $\ket{\psi_0}$*, we get:*

    $\ket{\psi_1} = (H\ket{0})^{\otimes n}H\ket{1} = \left (\large \frac{\ket{0} + \ket{1}}{\sqrt{2}}\normalsize \right )^{\otimes n}\left (\large \frac{\ket{0} - \ket{1}}{\sqrt{2}}\right )$

    $= \large \frac{1}{\sqrt{2^{n+1}}} \normalsize \sum_{x=0}^{2^n - 1}\ket{x}(\ket{0} - \ket{1})$

    *Here, note that x loops over all binary combinations of size n.*

3. Before we explain the next step, let’s first look at what a quantum oracle does:
    - In general, the quantum oracle $U_f$ implements a function $f$ by mapping the state $\ket{x}\ket{y}$ to $\ket{x}\ket{y \oplus f(x)}$.

        ![Deutsch-Jozsa Algorithm - figure 4](/assets/posts/quantum/quantum-algorithms-04.png)

        $\ket{x}\ket{y} \xrightarrow{U_f}\ket{x}\ket{y \oplus f(x)}$

    - Further, it can be seen that this function is indeed Unitary:

        $\ket{x}\ket{y} \xrightarrow{U_f}\ket{x}\ket{y \oplus f(x)} \xrightarrow{U_f}\ket{x}\ket{y \oplus f(x) \oplus f(x)}$

        $\ket{x}\ket{y \oplus f(x) \oplus f(x)} = \ket{x}\ket{y \oplus 0} = \ket{x}\ket{y}$

    We now, apply our next step by taking $x$ to be the first register and $y$ to be our second register as inputs to the quantum oracle. This results in the following state:

    $\ket{\psi_2} = \large \frac{1}{\sqrt{2^{n+1}}} \normalsize \sum_{x=0}^{2^n - 1}\ket{x}(\ket{0 \oplus f(x)} - \ket{1 \oplus f(x)})$

    *Now, by the definition of* $XOR$, we know that:

    - $\begin{matrix}\ket{0 \oplus f(x)} = \ket{f(x)}& \& & \ket{1 \oplus f(x)} = \ket{!f(x)}\end{matrix}$
    - *Thus,*

        $\ket{0 \oplus f(x)} - \ket{1 \oplus f(x)} = \left \{ \begin{matrix}\begin{matrix}\ket{0} - \ket{1} & \small \textrm{if, f(x) = 0}\end{matrix} \\ \begin{matrix}\ket{1} - \ket{0} & \small \textrm{if, f(x) = 1}\end{matrix}\end{matrix}\right .$

        $\implies \ket{0 \oplus f(x)} - \ket{1 \oplus f(x)} = (-1)^{f(x)}(\ket{0} - \ket{1})$

    *Hence, we can re-write our state as:*

    $\ket{\psi_2} = \large \frac{1}{\sqrt{2^{n+1}}} \normalsize \sum_{x=0}^{2^n - 1}(-1)^{f(x)}\ket{x}(\ket{0} - \ket{1})$

4. <u>**Apply Quantum Interference to Check Global Property**</u>

    We, will now again apply the Hadamard gate to each qubit of our first register. Ignoring the second register, our current state can be written as:

    $\ket{\psi_2} = \large \frac{1}{\sqrt{2^{n}}} \normalsize \sum_{x=0}^{2^n - 1}(-1)^{f(x)}\ket{x}$

    Applying Hadamard gate to each qubit of our first register, in the state $\ket{\psi_2}$, we get:

    $\ket{\psi_3} = \large \frac{1}{2^{n}} \normalsize \sum_{x=0}^{2^n - 1}(-1)^{f(x)}\sum_{y=0}^{2^n - 1}(-1)^{x.y}\ket{y}$

    $= \large \frac{1}{2^{n}} \normalsize \sum_{y=0}^{2^n - 1}\left[\sum_{x=0}^{2^n - 1}(-1)^{f(x)}(-1)^{x.y}\right]\ket{y}$

5. Now, notice that the probaility of measuring $\ket{y} = \ket{0}^{\otimes n}$, in the above state is:

    $|\large \frac{1}{2^{n}} \normalsize \sum_{x=0}^{2^n - 1}(-1)^{f(x)}|^2$

    The above expression evaluates to:

    - 1, if the given function is ***constant.***
    - 0, if the given function is ***balanced***.

    Thus, we conclude that upon taking a measurement of the first register post applying all the above mentioned steps, if we get $\ket{0}^{\otimes n}$, then the function is **constant**, else **balanced**.

6. Here, is the summary of the entire process:

    ![Deutsch-Jozsa Algorithm - figure 5](/assets/posts/quantum/quantum-algorithms-05.png)

<u>**DRAWBACKS**</u>

- Unknown Application
- The function $f(x)$ is being implemented differently with Classical & Quantum Algorithms & Hence, comparing both is unfair.
- If, Alice uses a Probabilistic Classical Algorithm, she may determine if the given function is constant or balanced with high probability for a few randomly chosen x.

### Deutsch Algorithm

![Deutsch Algorithm - figure 6](/assets/posts/quantum/quantum-algorithms-06.png)

Here,

$\ket{\psi_3} = (H \otimes I)U_f((H\otimes H)\ket{01})$

Let’s work step wise:

1. $\ket{\psi_1} =(H\otimes H)\ket{01} =\left(\large \frac{\ket{0} + \ket{1}}{\sqrt{2}}\right)\left(\large \frac{\ket{0} - \ket{1}}{\sqrt{2}}\right) = \large \frac{\ket{00} + \ket{10} - \ket{01} - \ket{11}}{2}$
2. $\ket{\psi_2} = U_f(\ket{\psi_1}) = \large \frac{\ket{0,0\oplus f(0)} + \ket{1,0\oplus f(1)} - \ket{0,1\oplus f(0)} - \ket{1,1\oplus f(1)}}{2}$

    $=\large \frac{\ket{0,f(0)} + \ket{1,f(1)} - \ket{0,\widetilde{f(0)}} - \ket{1,\widetilde{f(1)}}}{2}$

    $= \large\frac{1}{2}\left(\normalsize \ket{0}(-1)^{f(0)}(\ket{0}-\ket{1}) + \ket{1}(-1)^{f(1)}(\ket{0}-\ket{1})\right )$

    $=\large\frac{\left((-1)^{f(0)} \ket{0} + (-1)^{f(1)} \ket{1} \right)}{\sqrt{2}}\frac{\left(\ket{0} - \ket{1} \right)}{\sqrt{2}}$

    ![Deutsch Algorithm - figure 7](/assets/posts/quantum/quantum-algorithms-07.png)

3. $\ket{\psi_3} = H \otimes I(\ket{\psi_2})$

    ![Deutsch Algorithm - figure 8](/assets/posts/quantum/quantum-algorithms-08.png)

    ![Deutsch Algorithm - figure 9](/assets/posts/quantum/quantum-algorithms-09.png)

4. Finally, measure the first qubit, to get:
    - $0$ , if constant, and
    - $1$, if balanced.

## Bernstein-Vazirani Algorithm

> <u>*Problem Statement:*</u>
>
>
> Given a Binary black-box function $f$, which takes as input a string of bits ($x$), and outputs $f(x) = s.x$.
>
> - Here, $s$ is a hidden binary string.
> - $s.x = s_0x_0 \oplus s_1x_1 \oplus s_2x_2 \oplus \dots s_nx_n$

**THE CLASSICAL COMPUTING APPROACH**

- In order to determine the hidden string $s$, we query the oracle with $n$ strings ($n$ being the length of input). The $i^{th}$ string has a $1$ at the $i^{th}$ position and $0$s at rest.

    ![Bernstein-Vazirani Algorithm - figure 10](/assets/posts/quantum/quantum-algorithms-10.png)

- Result of $i^{th}$ input gives us the $i^{th}$ bit of the hidden string $s$.
- Thus, the classical computing approach takes $O(n)$ time to solve this problem. However, yet again we can solve this problem via Quantum Computing in $O(1)$ time !

**THE QUANTUM SOLUTION**

1. We start by preparing an $n-qubit$ register initalized to $\ket{0}^{\otimes n}$. (Here, $n$ is the number of inputs taken by the hidden boolean function). An additional ***single qubit*** register is prepared and initialized to $\ket{1}$.

    $\begin{matrix}\ket{a} = \ket{0}^{\otimes n} =\ket{0...0} & \ket{b} = \ket{1}\end{matrix}$

    *The overall state can, then be represented by:*

    $\ket{\psi_0} = \ket{a}\ket{b}$

2. Next, we apply a hadamard gate to each qubit present in our state, giving us:

    $\ket{\psi_1}  = \large\frac{1}{\sqrt{2^n}}\normalsize\sum_{x=0}^{2^n - 1}\ket{x}\left (\large \frac{\ket{0} - \ket{1}}{\sqrt{2}} \right)$

3. Applying our function $f(x, s) = s.x$ via the Quantum Oracle, we get:

    $\ket{\psi_2}  = \large\frac{1}{\sqrt{2^{n + 1}}}\normalsize\sum_{x=0}^{2^n - 1}(-1)^{f(x)}\ket{x}\left (\ket{0} - \ket{1} \right)$

    $= \large\frac{1}{\sqrt{2^{n + 1}}}\normalsize\sum_{x=0}^{2^n - 1}(-1)^{s.x}\ket{x}\left (\ket{0} - \ket{1} \right)$

4. We, will now again apply the Hadamard gate to each qubit of our first register. Ignoring the second register, our current state can be written as:

    $\ket{\psi_2} = \large \frac{1}{\sqrt{2^{n}}} \normalsize \sum_{x=0}^{2^n - 1}(-1)^{s.x}\ket{x}$

    *recalling our recent discussion, we defined that given an $n-qubit$ register $\ket{x}$, the effect of applying a hadamard gate to each qubit in the register is:*

    $\ket{x} \large \xrightarrow{H^{\otimes n}}\normalsize \large\frac{1}{\sqrt{2^n}}\sum_{y=0}^{2^n - 1}\normalsize(-1)^{x.y}\ket{y}$

    *now, we know for a fact that the inverse of a Hadamard gate is again a Hadamard gate, thus:*

    $\large\frac{1}{\sqrt{2^n}}\sum_{y=0}^{2^n - 1}\normalsize(-1)^{x.y}\ket{y} \large \xrightarrow{H^{\otimes n}} \normalsize  \ket{x}$

    Using this result, we can now our state resulting from applying Hadamard gate to each qubit of our first register:

    $\ket{\psi_3} = \ket{s}$

    Voila! We obtained our hidden string !

```definition
term: Quantum algorithm
aliases:
  - quantum algorithms
meaning: A procedure that manipulates quantum states and uses measurement statistics to obtain a computational result.
global: true
```

```definition
term: Oracle
aliases:
  - oracles
meaning: A black-box operation encoding a function for use by an algorithm.
```

```definition
term: Deutsch-Jozsa algorithm
aliases:
  - Deutsch-Jozsa
  - DJ
meaning: A quantum algorithm distinguishing a promised constant Boolean function from a balanced one with one oracle query.
global: true
```

```definition
term: Bernstein-Vazirani algorithm
aliases:
  - Bernstein-Vazirani
meaning: A quantum algorithm recovering the hidden bit string of a binary inner-product oracle in a single query.
```

```definition
term: Balanced function
aliases:
  - balanced
meaning: A Boolean function returning zero on half its inputs and one on the other half.
```
