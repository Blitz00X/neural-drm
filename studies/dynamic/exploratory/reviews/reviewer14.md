Let \(\bar A=(A_2+A_3+A_4)/3\). Logs below are natural.

### Arbitrary joint law

The marginal constraints do **not** determine a sharp time-varying value. For example, take \(m=2\), \(e=0\), \(q=0.4\), \(D_t=Y_t\), and \(Y_1\) uniform. Conditional flip probabilities \((0.4,0.4)\) give \(A_2=0.6\). Flip probabilities \((0.8,0)\), according as \(Y_1=0,1\), give the same marginal \(q=0.4\), but
\[
A_2=\tfrac12(0.8)+\tfrac12(1)=0.9 .
\]

Valid general bounds are nevertheless available. For \(t\ge2\),
\[
A_t\ge \max\{1/m,\;1-2e-q\},
\]
because guessing \(D_{t-1}\) can fail only through a display error at \(t-1\), a display error at \(t\), or a state change.

If the quoted fixed-state theorem applies to every fixed-state law and \(e+2q\le0.2\), freeze \(Z=Y_2\). Then \(P(D_t\ne Z)\le e+2q\) for \(t=1,\ldots,4\), so
\[
\bar A\ge 1-\frac53(e+2q).
\]
This is a checkable extension, but is **not claimed sharp**.

### Symmetric HMM: exact prediction formula

Define
\[
\lambda=1-\frac{mq}{m-1},\qquad
\mu=1-\frac{me}{m-1},\qquad
\delta=\lambda\mu .
\]
Let \(H_t=(D_1,\ldots,D_{t-1})\), \(\pi_{t-1}(y)=P(Y_{t-1}=y\mid H_t)\), and
\[
B_{t-1}=E\!\left[\max_y\pi_{t-1}(y)\right].
\]
With \(J\) the all-ones matrix, the transition and emission matrices satisfy
\[
T=\lambda I+\frac{q}{m-1}J,\qquad
E=\mu I+\frac{e}{m-1}J,\qquad
TE=\delta I+\frac{1-\delta}{m}J .
\]
Consequently, exactly,
\[
P(D_t=d\mid H_t)=\frac{1-\delta}{m}+\delta\,\pi_{t-1}(d).
\]
If \(\delta\ge0\), therefore,
\[
\boxed{\;A_t=\frac{1-\delta}{m}+\delta B_{t-1}\; } .
\]
The finite-history posterior is computable by
\[
\widetilde\pi_t(y)=\frac{q}{m-1}+\lambda\pi_{t-1}(y),\qquad
\pi_t(y)\propto
\left[\frac{e}{m-1}+\mu\mathbf 1_{\{y=D_t\}}\right]\widetilde\pi_t(y).
\]

### Side information and information–accuracy tradeoff

Suppose \(S\) concerns \(Y_{t-1}\) and, conditionally on \(H_t\),
\[
S\;\longrightarrow\;Y_{t-1}\;\longrightarrow\;(Y_t,D_t).
\]
Writing \(B^S_{t-1}\) for the expected maximum posterior after also observing \(S\),
\[
A_t^S=\frac{1-\delta}{m}+\delta B^S_{t-1},
\qquad
A_t^S-A_t=\delta(B^S_{t-1}-B_{t-1}).
\]

For a uniform \(m\)-ary label, define
\[
f_m(\varepsilon)=h(\varepsilon)+\varepsilon\log(m-1),
\]
where \(h\) is binary entropy. If \(I(Y;S)\le C\), the **sharp** maximum MAP accuracy is
\[
\boxed{\;a_m(C)=1-f_m^{-1}(\log m-C),\qquad 0\le C\le\log m.\;}
\]
Fano’s inequality gives optimality; an \(m\)-ary symmetric context channel with error \(\varepsilon=f_m^{-1}(\log m-C)\) achieves it.

For a nonuniform history posterior \(\pi_h\), with \(c_h=I(Y;S\mid H=h)\), Fano gives the valid bound
\[
B_h^S\le 1-f_m^{-1}\!\big(H(\pi_h)-c_h\big),
\]
but this need not be attainable. Thus total CMI alone does not determine a universal sharp accuracy when display histories induce nonuniform posteriors.

### Old-label context

For context only about \(Y_s\), where \(s=t-1-L\), define
\[
\delta_L=\lambda^{L+1}\mu=\lambda^L\delta .
\]
If \(Y_s\) is uniform, \(I(Y_s;S)\le C\), \(\delta_L\ge0\), and no intervening display information is used, the sharp maximum display accuracy is
\[
\boxed{\;A^{\max}_{t|s}(L,C)
=\frac1m+\delta_L\big(a_m(C)-\frac1m\big).\;}
\]
Relative to full knowledge of the last state, the loss decomposes as
\[
\underbrace{\delta(1-a_m(C))}_{\text{information loss}}
+\underbrace{\delta(1-\lambda^L)(a_m(C)-1/m)}_{\text{staleness loss}} .
\]
For full old-label knowledge, \(a_m(C)=1\), giving staleness cost
\(\delta(1-\lambda^L)(1-1/m)\).

These old-label formulas require the stated uniform/context-only assumptions. Intervening displays require the filter or a joint posterior; symmetric transitions alone do not imply a uniform initial posterior.
