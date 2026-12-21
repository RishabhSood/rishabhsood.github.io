---
title: "Quantum Gates & Circuits"
date: 2025-12-04 21:40 +0530
description: "Single-qubit rotations, controlled operations and what makes quantum circuits different from classical circuits."
categories: [Quantum Computing]
tags: [quantum_computing]
parent: an-introduction-to-quantum-computing
order: 9
---

```import-definitions
from: glossary
terms:
  - basis
  - complex-number
  - computational-basis
  - hadamard-gate
  - hermitian-conjugate
  - hermitian-operator
  - matrix
  - operator
  - pauli-matrices
  - quantum-state
  - qubit
  - unitary-operator
  - vector
```

### SINGLE-QUBIT GATES

> In a Quantum Computer, “gates” are unitary operations. The words gate and operator are used interchangebly in this context.
>
- Recall that a unitary operator $U$ is one where the adjoint is equal to the inverse, meaning $U^\dagger = U^{-1}$, giving us the defining relation for a unitary operator:

    $UU^\dagger = U^\dagger U = I$

- We also remember that, if $H$ is a hermitian opertator, then $U = e^{-iHt}$ is unitary.
- A ***quantum gate*** with $n$ inputs and outputs, can be represented by a matrix of degree $2^n$. Thus, for a single qubit, we require $2^1 = 2$ degree unitary matrices to reperesent our gates.

**THE NOT GATE (X Pauli Matrix)**

- Represented as $X$ or $U_{NOT}$:

    $X = U_{NOT} = \begin{pmatrix}0 & 1 \\ 1 & 0\end{pmatrix}$

- Further, recall the effect of this matrix on the standard computational basis:

    $\begin{matrix}U_{NOT}\ket{0} = \ket{1} & U_{NOT}\ket{1} = \ket{0}\end{matrix}$

- This action on an arbitray state $\ket{j}$ can be summarized as follows using $XOR$ operation:
$U_{NOT}\ket{j} = \ket{j \oplus 1}$

**THE HADAMARD MATRIX**

- Given by

    $H = \frac{1}{\sqrt2} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$

    This matrix, helps transform a given state from the $\ket{0}-\ket{1}$ basis to the $\ket{\pm}$ basis.

    $\begin{matrix}H\ket{0} = \ket{+} & H\ket{1} = \ket{-} \end{matrix}$

**APPLICABLE QUANTUM GATES:**

- Pauli Matrices:

    $\begin{matrix}X = \begin{pmatrix}0 & 1 \\ 1 & 0 \end{pmatrix} & Y = \begin{pmatrix}0 & -i \\ i & 0 \end{pmatrix}\end{matrix}$

    - The $Z$ Pauli Operator, is also referred to as the ***PHASE FLIP GATE***:

        $Z = \begin{pmatrix}1 & 0 \\ 0 & -1 \end{pmatrix}$

        *Its operation on a given state* $\ket{j}$*, is given by:*

        $\begin{matrix}Z\ket{j} = (-1)^j\ket{j} & j \in \{0, 1\}\end{matrix}$

- The Hadamard Gate ($H$), Phase Gate ($S$) & $\pi/8$ Gate ($T$):

    $\begin{matrix}H = \frac{1}{\sqrt2}\begin{pmatrix}1 & 1 \\ 1 & -1 \end{pmatrix} & S = \begin{pmatrix}1 & 0 \\ 0 & i \end{pmatrix}\end{matrix}$

    - $H = \Large \frac{X + Z}{\sqrt 2}$
    - $S = T^2$

    $T = \begin{pmatrix}1 & 0 \\ 0 & e^{\large\frac{i\pi}{4}} \end{pmatrix} = e^{\large\frac{i\pi}{8}}\begin{pmatrix}e^{\large\frac{-i\pi}{8}} & 0 \\ 0 & e^{\large\frac{i\pi}{8}} \end{pmatrix}$

- Square Root of NOT Gate ($\sqrt{NOT}$)

    $\sqrt{NOT} = \frac{1}{\sqrt2}\begin{pmatrix}1 & -1 \\ 1 & 1 \end{pmatrix}$

    *note that:*

    $\sqrt{NOT} \ne \sqrt{NOT}^\dagger$

**CIRCUIT IDENTITIES:**

- $Z = HXH$

    $Z = U^{H}_{NOT} = HXH = \frac{1}{2} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}\begin{pmatrix}0 & 1 \\ 1 & 0\end{pmatrix}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$

    $= \frac{1}{2} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}\begin{pmatrix}1 & -1 \\ 1 & 1\end{pmatrix}$

    $= \begin{pmatrix}1 & 0 \\ 0 & -1 \end{pmatrix}$

    Rest of the identities can be proved similarly.

- $X = HZH$
- $-Y = HYH$
- $-Y = XYX$

### BLOCH SPHERE & BLOCH VECTOR

- Derivation of the Canonical Representation
    - Consider a generic qubit of the form:

        $\ket{\psi} = c_0\ket{0} + c_1\ket{1}$

        - $c_0$ & $c_1$ being complex numbers.
        - Where, $|c_0|^2 + |c_1|^2 = 1$
    - Now, each complex number can be represented in the polar form, let:

        $\begin{matrix}c_0 = r_0e^{i\phi_0} & \& & c_1 = r_1e^{i\phi_1}\end{matrix}$

        *Where,* $e^{i\theta} = cos(\theta) + isin(\theta)$

        $\implies |e^{i\theta}|^2 = cos^2(\theta) + sin^2(\theta) = 1$            ——(1)

        Rewriting $\ket{\psi}$, we get:

        $\ket{\psi} = r_0e^{i\phi_0}\ket{0} + r_1e^{i\phi_1}\ket{1}$

        $\implies e^{-i\phi_0}\ket{\psi} = r_0\ket{0} + r_1e^{i(\phi_1 - \phi_0)}\ket{1}$

        *However, a quantum physical state does not change on multiplying it by an arbitrary complex number, thus the above statement is same as:*

        $\implies \ket{\psi} = r_0\ket{0} + r_1e^{i(\phi_1 - \phi_0)}\ket{1}$

        *replacing* $\phi_1 - \phi_0$ *with* $\phi$:

        $\implies \ket{\psi} = r_0\ket{0} + r_1e^{i\phi}\ket{1}$              ————(2)

    - *We have,*

        $|c_0|^2 + |c_1|^2 = 1$

        $\implies |r_0e^{i\phi_0} |^2 + |r_1e^{i\phi_1} |^2 = 1$

        $\implies r_0^2|e^{i\phi_0} |^2 + r_1^2|e^{i\phi_1} |^2 = 1$

        *Using (1),* $|e^{i\phi_0} |^2 = |e^{i\phi_1} |^2 = 1$*:*

        $\implies r_0^2 + r_1^2 = 1$

        *A satisfactory substitution for the above equation is:*

        $\begin{matrix}r_0 = cos(\large\frac{\theta}{2}) & \& & r_1 = sin(\large\frac{\theta}{2})\end{matrix}$                  ——(3)

    - Using (3), equation (2) reduces to:

        $\ket{\psi} = cos(\large\frac{\theta}{2})\ket{0} + e^{i\phi}sin(\large\frac{\theta}{2})\ket{1}$

- To Summarize, the Canonical Representation of a qubit is:

    $\ket{\psi} = cos(\large\frac{\theta}{2}\normalsize)\ket{0} + e^{i\phi}sin(\large\frac{\theta}{2}\normalsize)\ket{1}$

    *Here,*

    $\begin{matrix}\theta \in (0, \pi) & \phi \in (0, 2\pi)\end{matrix}$

- We also, note the following:
    - The $Z$ basis:

        $\theta = 0 \implies \ket{0}$

        $\theta = \pi \implies \ket{1}$

    - The $X$ basis:

        $\begin{matrix}\theta = \large \frac{\pi}{2} & \phi = 0 \end{matrix} \implies \ket{+}$

        $\begin{matrix}\theta = \large \frac{\pi}{2} & \phi = \large -\pi \end{matrix} \implies \ket{-}$

- This, can then be represented on a $3D$ unit sphere (called the ***Bloch Sphere***):

    ![BLOCH SPHERE & BLOCH VECTOR - figure 1](/assets/posts/quantum/quantum-gates-circuits-01.png)

    Here, The 3D coordinates are obtained from the parameters $\theta$ & $\phi$, as follows:

    $\begin{matrix} x = sin(\theta)cos(\phi) & y = sin(\theta)sin(\phi) & z = cos(\theta)\end{matrix}$

### CONSTRUCTION OF QUBIT GATES VIA EXPONENTIATION

- If a matrix $U$ is ***Unitary*** & ***Hermitian***, then:

    $\large e^{-i\theta U} \normalsize = cos(\theta)I - isin(\theta)U$

    - <u>**Proof**</u>

        As, $U$ is unitary, then:

        $UU^\dagger = U^\dagger U = I$

        *Further, as the operator is also Hermitian, then:*

        $U = U^\dagger$

        *Combining the above two results, we get:*

        $U^2 = I$

        *now, we remember that:*

        $\large e^{aA} = \small I +aA + \large \frac{a^2A^2}{2!} \small + \large \frac{a^3A^3}{3!}\small +\dots$

        *thus,*

         $\large e^{-i\theta U} \normalsize = \small I -i\theta U + (-i)^2\large \frac{\theta^2U^2}{2!} \small + (-i)^3\large \frac{\theta^3U^3}{3!}\small +\dots$

        *Since,* $U^2 = I$ *&* $i^2 = -1$*, this can be rewritten as:*

        $\large e^{-i\theta U} \normalsize = \left( \small1 - \large \frac{\theta^2}{2!}\normalsize  + \large \frac{\theta^4}{4!}\normalsize - \dots \right)I - i\left( \theta - \large \frac{\theta^3}{3!} + \large \frac{\theta^5}{5!}\right)U$

        $= cos(\theta)I - isin(\theta)U$

<u>**ROTATION OPERATORS**</u>

- About $X$ axis:

    $R_x(\theta) = e^{\large\frac{-i\theta X}{2}} = \begin{pmatrix}cos(\large\frac{\theta}{2}) & -isin(\large\frac{\theta}{2}) \\ -isin(\large\frac{\theta}{2}) & cos(\large\frac{\theta}{2}) \end{pmatrix}$

- About $Y$ axis:

    $R_y(\theta) = e^{\large\frac{-i\theta Y}{2}} = \begin{pmatrix}cos(\large\frac{\theta}{2}) & -sin(\large\frac{\theta}{2}) \\ sin(\large\frac{\theta}{2}) & cos(\large\frac{\theta}{2}) \end{pmatrix}$

    - Since, $XYX = -Y$, thus:

        $XR_y(\theta)X = R_y(-\theta)$

- About $Z$ axis:

    $R_z(\theta) = e^{\large\frac{-i\theta Z}{2}} = \begin{pmatrix}e^{\large \frac{-i\theta}{2}} & 0 \\ 0 & e^{\large \frac{i\theta}{2}} \end{pmatrix}$

    - *Notice, that* $T = e^{\large\frac{i\pi}{8}}\normalsize R_z(\large\frac{\pi}{4})$ *(45 degree rotation around Z-axis).*
    - $HTH = R_x(\large \frac{\pi}{4})$
- About an arbitrary $3D$ vector $D = (D_x, D_y, D_z)$ in the Bloch Sphere:

    $R_D(\theta) = cos(\large\frac{\theta}{2} \normalsize)I -  isin(\large\frac{\theta}{2}\normalsize)(D_xX + D_yY + D_zZ)$

    ![CONSTRUCTION OF QUBIT GATES VIA EXPONENTIATION - figure 2](/assets/posts/quantum/quantum-gates-circuits-02.png)

- ILLUSTRATION

    ![CONSTRUCTION OF QUBIT GATES VIA EXPONENTIATION - figure 3](/assets/posts/quantum/quantum-gates-circuits-03.png)

    ![CONSTRUCTION OF QUBIT GATES VIA EXPONENTIATION - figure 4](/assets/posts/quantum/quantum-gates-circuits-04.png)

<u>**PHASE SHIFT GATE**</u>

This gate, is given by *(denoted by $P$ or $R(\gamma)$)*:

$P = R(\gamma) =\begin{pmatrix}1 & 0 \\ 0 & e^{i\gamma} \end{pmatrix} = \ket{0}\bra{0} + e^{i\gamma}\ket{1}\bra{1}$

*Its operations on a given state* $\ket{\psi} = \alpha\ket{0} + \beta\ket{1}$*:*

$P\ket{\psi} = \begin{pmatrix}1 & 0 \\ 0 & e^{i\gamma} \end{pmatrix}\begin{pmatrix}\alpha \\ \beta\end{pmatrix} = \begin{pmatrix}\alpha \\ e^{i\gamma}\beta\end{pmatrix}$

*using canonical representation, let* $\ket{\psi} = cos(\large\frac{\theta}{2}\normalsize)\ket{0} + e^{i\phi}sin(\large\frac{\theta}{2}\normalsize)\ket{1}$*, then:*

$P\ket{\psi} = \left(\ket{0}\bra{0} + e^{i\gamma}\ket{1}\bra{1}\right)(cos(\large\frac{\theta}{2}\normalsize)\ket{0} + e^{i\phi}sin(\large\frac{\theta}{2}\normalsize)\ket{1})$

$= cos(\large\frac{\theta}{2}\normalsize)\ket{0} + e^{i(\phi + \gamma)}sin(\large\frac{\theta}{2}\normalsize)\ket{1}$

*We, thus notice that* $\gamma = \pi$*, is the special case of the Phase Shift Gate, giving us the* $Z$ ***Gate***.

![CONSTRUCTION OF QUBIT GATES VIA EXPONENTIATION - figure 5](/assets/posts/quantum/quantum-gates-circuits-05.png)

<u>**GENERAL EXAMPLE (applying gates on Bloch Sphere)**</u>

![CONSTRUCTION OF QUBIT GATES VIA EXPONENTIATION - figure 6](/assets/posts/quantum/quantum-gates-circuits-06.png)

**HADAMARD GATE AS A PRODUCT OF $R_x$ & $R_z$ ROTATIONS**

$H = \large e^{\frac{i\pi}{2}}\normalsize R_x(\pi)R_y(\large \frac{\pi}{2})$

- <u>Proof</u>

    $\large e^{\frac{i\pi}{2}} = \normalsize cos(\large \frac{\pi}{2}\normalsize) + isin(\large \frac{\pi}{2}\normalsize) = i$

    $R_x(\pi) = \begin{pmatrix}0 & -i \\ -i & 0 \end{pmatrix}$

    $R_y(\large\frac{\pi}{2}\normalsize) =\large\frac{1}{\sqrt2}\normalsize\begin{pmatrix}1 & -1 \\ 1& 1 \end{pmatrix}$

    $\large e^{\frac{i\pi}{2}}\normalsize R_x(\pi)R_y(\large \frac{\pi}{2}\normalsize) = \large\frac{1}{\sqrt2}\normalsize i\begin{pmatrix}0 & -i \\ -i & 0 \end{pmatrix}\normalsize\begin{pmatrix}1 & -1 \\ 1& 1 \end{pmatrix}$

    $= \frac{1}{\sqrt2}\begin{pmatrix}1 & 1 \\ 1 & -1 \end{pmatrix} = H$

    *Hence, Proved*

### THE Z-Y DECOMPOSITION

Given a single-qubit operator $U$, we can find real numbers $\alpha, \beta, \gamma, \delta \in \R$ such that

$U = e^{i\alpha}R_z(\beta)R_y(\gamma)R_z(\delta)$

- Proof

    $\begin{matrix}R_z(\beta) = \begin{pmatrix}e^{\large \frac{-i\beta}{2}} & 0 \\ 0 & e^{\large \frac{i\beta}{2}} \end{pmatrix} & R_z(\delta) = \begin{pmatrix}e^{\large \frac{-i\delta}{2}} & 0 \\ 0 & e^{\large \frac{i\delta}{2}} \end{pmatrix}\end{matrix}$

    $R_y(\gamma) = \begin{pmatrix}cos(\large\frac{\gamma}{2}) & -sin(\large\frac{\gamma}{2}) \\ sin(\large\frac{\gamma}{2}) & cos(\large\frac{\gamma}{2}) \end{pmatrix}$

    *Then,*

    $e^{i\alpha}R_z(\beta)R_y(\gamma)R_z(\delta) =$

    $e^{i\alpha}\begin{pmatrix}e^{\large \frac{-i\beta}{2}} & 0 \\ 0 & e^{\large \frac{i\beta}{2}} \end{pmatrix}\begin{pmatrix}cos(\large\frac{\gamma}{2}) & -sin(\large\frac{\gamma}{2}) \\ sin(\large\frac{\gamma}{2}) & cos(\large\frac{\gamma}{2}) \end{pmatrix}\begin{pmatrix}e^{\large \frac{-i\delta}{2}} & 0 \\ 0 & e^{\large \frac{i\delta}{2}} \end{pmatrix}$

    $= \begin{pmatrix}e^{\large \frac{i(2\alpha - \beta - \delta)}{2}}\normalsize cos(\large\frac{\gamma}{2}) & -e^{\large \frac{i(2\alpha-\beta + \delta)}{2}}\normalsize sin(\large\frac{\gamma}{2}) \\ e^{\large \frac{i(2\alpha + \beta - \delta)}{2}}\normalsize sin(\large\frac{\gamma}{2}) & e^{\large \frac{i(2\alpha + \beta + \delta)}{2}}\normalsize cos(\large\frac{\gamma}{2}) \end{pmatrix}$

    *Further,*

    $(e^{i\alpha}R_z(\beta)R_y(\gamma)R_z(\delta))^\dagger =$

    $\begin{pmatrix}e^{\large \frac{i(2\alpha - \beta - \delta)}{2}}\normalsize cos(\large\frac{\gamma}{2}) & -e^{\large \frac{i(2\alpha-\beta + \delta)}{2}}\normalsize sin(\large\frac{\gamma}{2}) \\ e^{\large \frac{i(2\alpha + \beta - \delta)}{2}}\normalsize sin(\large\frac{\gamma}{2}) & e^{\large \frac{i(2\alpha + \beta + \delta)}{2}}\normalsize cos(\large\frac{\gamma}{2}) \end{pmatrix}^{\dagger}$

    $= \begin{pmatrix}e^{\large \frac{-i(2\alpha - \beta - \delta)}{2}}\normalsize cos(\large\frac{\gamma}{2}) & e^{\large \frac{-i(2\alpha + \beta - \delta)}{2}}\normalsize sin(\large\frac{\gamma}{2}) \\ -e^{\large \frac{-i(2\alpha-\beta + \delta)}{2}}\normalsize sin(\large\frac{\gamma}{2})  & e^{\large \frac{-i(2\alpha + \beta + \delta)}{2}}\normalsize cos(\large\frac{\gamma}{2}) \end{pmatrix}$

    Now, let  $A =e^{i\alpha}R_z(\beta)R_y(\gamma)R_z(\delta))$. *Then, we have:*

    $AA^\dagger =$

    $\begin{pmatrix}e^{\large \frac{i(2\alpha - \beta - \delta)}{2}}\normalsize cos(\large\frac{\gamma}{2}) & -e^{\large \frac{i(2\alpha-\beta + \delta)}{2}}\normalsize sin(\large\frac{\gamma}{2}) \\ e^{\large \frac{i(2\alpha + \beta - \delta)}{2}}\normalsize sin(\large\frac{\gamma}{2}) & e^{\large \frac{i(2\alpha + \beta + \delta)}{2}}\normalsize cos(\large\frac{\gamma}{2}) \end{pmatrix}\begin{pmatrix}e^{\large \frac{-i(2\alpha - \beta - \delta)}{2}}\normalsize cos(\large\frac{\gamma}{2}) & e^{\large \frac{-i(2\alpha + \beta - \delta)}{2}}\normalsize sin(\large\frac{\gamma}{2}) \\ -e^{\large \frac{-i(2\alpha-\beta + \delta)}{2}}\normalsize sin(\large\frac{\gamma}{2})  & e^{\large \frac{-i(2\alpha + \beta + \delta)}{2}}\normalsize cos(\large\frac{\gamma}{2}) \end{pmatrix}$

    $= \begin{pmatrix}e^{0}\normalsize (cos^2(\large\frac{\gamma}{2}) \normalsize + sin^2(\large\frac{\gamma}{2})) & e^{-i\beta}\normalsize (cos(\large\frac{\gamma}{2}\normalsize)sin(\large\frac{\gamma}{2}\normalsize) - sin(\large\frac{\gamma}{2}\normalsize)cos(\large\frac{\gamma}{2})) \\ \\ e^{i\beta}\normalsize ( sin(\large\frac{\gamma}{2}\normalsize)cos(\large\frac{\gamma}{2} \normalsize) - cos(\large\frac{\gamma}{2}\normalsize)sin(\large\frac{\gamma}{2}\normalsize)) & e^{0}\normalsize (cos^2(\large\frac{\gamma}{2}) \normalsize + sin^2(\large\frac{\gamma}{2})) \end{pmatrix}$

    $= \begin{pmatrix}1 & 0 \\ 0 & 1\end{pmatrix} = I$

    *Similarly,*

    $A^\dagger A =$

    $\begin{pmatrix}e^{\large \frac{-i(\alpha - \beta - \delta)}{2}}\normalsize cos(\large\frac{\gamma}{2}) & e^{\large \frac{-i(\alpha + \beta - \delta)}{2}}\normalsize sin(\large\frac{\gamma}{2}) \\ -e^{\large \frac{-i(\alpha-\beta + \delta)}{2}}\normalsize sin(\large\frac{\gamma}{2})  & e^{\large \frac{-i(\alpha + \beta + \delta)}{2}}\normalsize cos(\large\frac{\gamma}{2}) \end{pmatrix}\begin{pmatrix}e^{\large \frac{i(\alpha - \beta - \delta)}{2}}\normalsize cos(\large\frac{\gamma}{2}) & -e^{\large \frac{i(\alpha-\beta + \delta)}{2}}\normalsize sin(\large\frac{\gamma}{2}) \\ e^{\large \frac{i(\alpha + \beta - \delta)}{2}}\normalsize sin(\large\frac{\gamma}{2}) & e^{\large \frac{i(\alpha + \beta + \delta)}{2}}\normalsize cos(\large\frac{\gamma}{2}) \end{pmatrix}$

    $= \begin{pmatrix}e^{0}\normalsize (cos^2(\large\frac{\gamma}{2}) \normalsize + sin^2(\large\frac{\gamma}{2})) & e^{i\delta}\normalsize( sin(\large\frac{\gamma}{2}\normalsize)cos(\large\frac{\gamma}{2} \normalsize) - cos(\large\frac{\gamma}{2}\normalsize)sin(\large\frac{\gamma}{2}\normalsize))  \\ \\ e^{-i\delta}\normalsize(cos(\large\frac{\gamma}{2}\normalsize)sin(\large\frac{\gamma}{2}\normalsize) - sin(\large\frac{\gamma}{2}\normalsize)cos(\large\frac{\gamma}{2}))  & e^{0}\normalsize (cos^2(\large\frac{\gamma}{2}) \normalsize + sin^2(\large\frac{\gamma}{2})) \end{pmatrix}$

    $= \begin{pmatrix}1 & 0 \\ 0 & 1\end{pmatrix} = I$

    *Hence,*

    $AA^\dagger = A^\dagger A = I$

    *Giving us, by definition that **$A$ is Unitary.***

**REPRESNTING COMMON QUBIT GATES VIA Z-Y DECOMPOSITION**

- For the $Hadmard$ Gate:

    $H = \frac{1}{\sqrt2}\begin{pmatrix}1 & 1 \\ 1 & -1 \end{pmatrix} = e^{\large \frac{i\pi}{2}}\normalsize R_z(0)R_y(\large\frac{\pi}{2}\normalsize)R_z(0)$

- For the $\pi/8$ Gate ($T$):

    $T = \begin{pmatrix}1 & 0 \\ 0 & e^{\large\frac{i\pi}{4}} \end{pmatrix}$

    $\alpha = \large\frac{\pi}{8}$ & $\beta + \delta = \large \frac{\pi}{4}$

### THE X-Y DECOMPOSITION

Given a single-qubit operator $U$, we can find real numbers $\alpha, \beta, \gamma, \delta \in \R$ such that

$U = e^{i\alpha}R_x(\beta)R_y(\gamma)R_x(\delta)$

### CONTROLLED OPERATIONS OR CONTROLLED GATES

> Quantum controlled gates work in a fashion similar to classical controlled gates. They use a ***control qubit*** to determine whether or not a specified ***unitary action*** is ***applied*** to a ***target qubit***.
>
- A general two-qubit gate is written as follows:

    ![CONTROLLED OPERATIONS OR CONTROLLED GATES - figure 7](/assets/posts/quantum/quantum-gates-circuits-07.png)

$C_{NOT}$ <u>**(Controlled Not Gate)**</u>

- Here, the first qubit is used to decide whether or not to apply the “NOT” operator to the second qubit. In other words:

    $\ket{a, b} \rarr \ket{a, b \oplus a}$

    - If the control qubit $\ket{a} = \ket{0}$, nothing happens to the target qubit $\ket{b}$. However, if $\ket{a} = \ket{1}$, then the $NOT$ or $X$ matrix is applied to the target qubit:

        $\footnotesize \ket{00} \mapsto \ket{00}$

        $\footnotesize \ket{01} \mapsto \ket{01}$

        $\footnotesize\ket{10} \mapsto \ket{11}$

        $\footnotesize\ket{11} \mapsto \ket{10}$

    - This, can then be used to represent the gate in the form of a matrix:

        $\small C_{NOT} = \scriptsize  \begin{pmatrix}1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 1 & 0\end{pmatrix} = \ket{00}\bra{00} + \ket{01}\bra{01} + \ket{10}\bra{11} + \ket{11}\bra{10}$

- The circuit diagram of this Gate is:

    ![CONTROLLED OPERATIONS OR CONTROLLED GATES - figure 8](/assets/posts/quantum/quantum-gates-circuits-08.png)

- Hence, $C_{NOT}$ gate can be regarded as a Generalized $XOR$ gate.
- ***Q. Classical “Not” Gate is similar to “Quantum Not” Gate. Is Classical NAND Gate & XOR Gate similar to some Quantum Gate or as a Unitary Matrix ?***

    Ans.

    No, because $XOR$ & $NAND$ gates are “Irreversible / Non-reversible”. A clear example for this is shown by the loss of information post application of $XOR$ gate:

    $XOR : A, B \mapsto A \oplus B$

    It’s evident that from the output, it’s impossible to determine the orignal values of $A$ & $B$ (i.e. the effect can’t be reversed).

    Further, we clearly remember from the definition of a Unitary Matrix  $U$, that $U^\dagger$ is also Unitary & hence both can be represented as some Quantum Gate.

    Thus, ***Classical NAND Gate & XOR Gates*** are not similar to any Quantum Gate / Unitary Matrix. ******

**CONTROLLED GATE (For any Single-Qubit Gate)**

- For any

    $U = \begin{pmatrix}a & b \\ c & d\end{pmatrix}$

- The ***Controlled-U*** operation is given by:

    $C_U = \begin{pmatrix}1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & a & b \\ 0 & 0 & c & d\end{pmatrix}$

- If $U$ is Unitary, so is its ***Controlled Version***.

### UNIVERSAL QUANTUM GATES

$H=\frac{1}{\sqrt2}\begin{pmatrix}1 & 1 \\ 1 & -1 \end{pmatrix}$

$C_{NOT}=\begin{pmatrix}1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 1 & 0\end{pmatrix}$

$R(cos^{-1}(\frac{3}{5})) = \begin{pmatrix}1 & 0 \\ 0 & e^{icos^{-1}(\frac{3}{5})} \end{pmatrix}$

alternateively, the following list can also be considered as a set of Universal quantum gates:

$\{$ Hadamard, Phase, $C_{NOT}$, $\large \frac{\pi}{8}$Gate $\}$

*note, that althought the Phase Gate can be generated from 2* $\large \frac{\pi}{8}$Gates*, we still include it in the list due to its usefulness in Generating Fault Tolerant constructions.*

### Generalized Representation of Single Qubit Gates

- The Single Qubit Gates like $X, Y, Z, H, R_x(\theta), R_y(\theta), R_z(\theta)$ etc can be represented with a $2 \times 2$ unitary matrix $U$ in the form:

    $U = \begin{pmatrix}a & b \\ c & d\end{pmatrix}$,   where $a, b, c, d, \in \mathbb{C}$

### COROLLARY OF THE Z-Y DECOMPOSITION

> <u>***Corollary :***</u> Suppose $U$ is a unitary gate on a single qubit, then there exist unitary operators $A, B, C$ such that:
>
>
> $ABC = I$     &     $U = e^{i\alpha}AXBXC$
>
> *here,*
>
> $\alpha$ is the overall ***PHASE Factor***, and
>
> $X$ is the ***Pauli-X Operator***
>
- This Corollary helps in the construction of Controlled Multi-Qubit Unitary operations.
- An arbitrary controlled-U operation can be represented as:

    ![COROLLARY OF THE Z-Y DECOMPOSITION - figure 9](/assets/posts/quantum/quantum-gates-circuits-09.png)

- Now, using the corollary, let’s implement this controlled qubit gate:
- <u>**Step 1:**</u>
    - We apply the phase-shift $e^{i\alpha}$ on the target qubit, controlled by the control qubit. Function wise, this can be represented as:

        $\ket{00} \rarr \ket{00}, \ket{01} \rarr \ket{01}, \ket{10} \rarr e^{i\alpha}\ket{10}, \ket{11}\rarr e^{i\alpha}\ket{11}$

    - Thus, the controlled qubit gate, can be then directly written as a straightforward single qubit gate, as follows:

        ![COROLLARY OF THE Z-Y DECOMPOSITION - figure 10](/assets/posts/quantum/quantum-gates-circuits-10.png)

        $\begin{pmatrix}1 & 0 \\ 0 & e^{i\alpha}\end{pmatrix}\ket{0} = \ket{0}$     &     $\begin{pmatrix}1 & 0 \\ 0 & e^{i\alpha}\end{pmatrix}\ket{1} = e^{i\alpha}\ket{1}$

- <u>**Step 2:**</u>
    - Recall the condition from the Corollary, that $ABC = I$.
        - Suppose that the control qubit is set.
            - Then the operation $e^{i\alpha}A\times B\times C = U$ is applied to the second qubit.
        - If, on the other hand, the control qubit is not set,
            - Then the operation $ABC = I$ is applied to the second qubit; i.e., no change is made.
            - That is, this circuit implements the controlled-U operation
    - Thus, we can now simply present our completed circuit implementing a controlled $U$ gate, where $e^{i\alpha}A\times B\times C = U$.

        ![COROLLARY OF THE Z-Y DECOMPOSITION - figure 11](/assets/posts/quantum/quantum-gates-circuits-11.png)

## Quantum VS Classical Circuits

| **Quantum Circuit** | **Classical Circuit** |
| --- | --- |
| Acyclic, i.e. loops aren’t allowed. In other feedback from part of the circuit to the other is not allowed | Cycles / feedbacks are allowed. |
| As, we saw earlier, OR is not a reversible operation, and hence not unitary. Thus, this cannot be applied in a Quantum Circuit. | Classical circuit allow bitwise ORing by allowing wires to join together (FANIN). |
| It is impossible to copy Qubits, as we shall see in the upcoming ***No Cloning Theorem***. | Production of several copies of a bit (FANOUT) is allowed. |

## No Cloning Theorem

> It is impossible to clone an exact quantum state.
>
>
> ***or***
>
> It is impossible to copy an arbitrary Quantum State without destroying the signal. (i.e. Cut & Paste is allowed, but COPY & Paste isn’t).
>
- Let’ start by taking two qubits, one in the arbitrary state $\ket{\psi}$, and the other in the state $\ket{0}$. The cloning operation (if it exists), will then be represented as follows:

    $C(\ket{x}\otimes\ket{0}) = (\ket{x}\otimes\ket{x})$

- The above operation seems quite harmless ! But is it ? Let’s define this operation’s output for the basis states:

    $C(\ket{0}\otimes\ket{0}) = (\ket{0}\otimes\ket{0})$                 $C(\ket{1}\otimes\ket{0}) = (\ket{1}\otimes\ket{1})$

- Because, $C$ is a defined operation on a set of qubits, then it surely must be:
    - linear:
        1. $C(\ket{\phi} + \ket{\psi}) = C(\ket{\phi}) + C(\ket{\psi})$
        2. and, $C(c\ket{\phi}) = cC(\ket{\phi})$     *// for some constant* $c$
    - In other words, if $\ket{x} = c_0\ket{0} + c_1\ket{1}$, then:

        $C((c_0\ket{0} + c_1\ket{1})\otimes\ket{0}) = c_0\ket{0}\otimes\ket{0} + c_1\ket{1}\otimes\ket{1}$

- Taking an example, and applying our defined operation linearly, we obtain:

    ![No Cloning Theorem - figure 12](/assets/posts/quantum/quantum-gates-circuits-12.png)

    **Anomally !** We expected to copy our first qubit state into second, and that would have led to the output:

    ![No Cloning Theorem - figure 13](/assets/posts/quantum/quantum-gates-circuits-13.png)

    This, leads to **contradiction** on our belief that the given operation was **linear**. *Hence the above defined operation is invalid, clearly indicating the fact that it is impossible to clone an exact quantum state.*

[[universal-quantum-gates|Universal Quantum Gates]]

```definition
term: Control qubit
aliases:
  - control qubits
meaning: The qubit whose basis value selects whether a controlled operation acts on the target.
global: true
```

```definition
term: Target qubit
aliases:
  - target qubits
meaning: The qubit on which a controlled operation acts, conditioned on the control register.
```

```definition
term: Reversible
aliases:
  - reversible operation
  - reversible operations
meaning: An operation whose inputs can be recovered uniquely from its outputs.
global: true
```

```definition
term: Quantum gate
aliases:
  - quantum gates
  - qubit gate
  - qubit gates
meaning: An elementary unitary operation acting on one or more qubits.
global: true
```

```definition
term: Quantum circuit
aliases:
  - quantum circuits
meaning: An ordered arrangement of gates on qubit wires, often ending with measurements.
global: true
```

```definition
term: NOT gate
aliases:
  - X gate
  - bit flip gate
meaning: The Pauli X operation that exchanges the zero and one basis states.
```

```definition
term: Phase flip gate
aliases:
  - Z gate
meaning: The Pauli Z operation that negates the amplitude of the one basis state and leaves the other unchanged.
```

```definition
term: Phase gate
aliases:
  - phase shift gate
  - discrete phase gate
meaning: A gate changing the relative phase of basis amplitudes without changing their magnitudes.
global: true
```

```definition
term: Bloch sphere
meaning: A geometric representation of pure qubit states as points on a unit sphere, ignoring global phase.
```

```definition
term: Bloch vector
meaning: The three real coordinates characterizing a qubit density operator, with length at most one.
```

```definition
term: Controlled gate
aliases:
  - controlled gates
  - controlled operation
  - controlled operations
meaning: A gate applying a target operation conditionally on the state of one or more control qubits.
global: true
```

```definition
term: CNOT
full: Controlled NOT
aliases:
  - controlled-NOT
  - CNOT gate
meaning: A two-qubit gate flipping the target exactly when the control is in the one basis state.
global: true
```

```definition
term: Universal gate set
aliases:
  - universal quantum gates
meaning: A collection of gates from which arbitrary unitary operations can be constructed or approximated to any required accuracy.
```

```definition
term: No-cloning theorem
aliases:
  - no cloning theorem
meaning: No single physical operation can make perfect copies of every unknown quantum state.
```
