No geometric decay follows from the two marginal assumptions alone.

Let \(h\) be binary entropy, and for \(e\le 1-1/m\) define
\[
\phi_m(e)=h(e)+e\log(m-1)
\]
(otherwise take \(\phi_m(e)=\log m\)). For any old variable \(O\) and \(L=D_{t-1}\),
\[
\boxed{\;I(O;D_t\mid L)\le I(O;Y_t\mid L)+\phi_m(e).\;}
\tag{1}
\]
Indeed, conditioning on the error indicator \(1\{D_t\ne Y_t\}\) and using concavity of \(h\) gives \(H(D_t\mid Y_t,L)\le\phi_m(e)\); the chain rule then yields (1). Thus display errors contribute at most \(\phi_m(e)\), but the state term need not decay: \(q\) is only an **upper** bound on changes, and \(q=0\) permits \(Y_t=Y_0\) for all \(t\).

### Independent fresh resets

Suppose additionally that each step independently resets with probability at least \(r\), the reset state is fresh and independent of the past, and otherwise \(Y_t=Y_{t-1}\). The probability \(p_{s,t}\) of no reset during \((s,t]\) satisfies \(p_{s,t}\le(1-r)^{t-s}\), and
\[
I(Y_s;Y_t)\le p_{s,t}\log m .
\]
Consequently, even with arbitrarily dependent display errors,
\[
\boxed{\;I(Y_s;D_t)\le (1-r)^{t-s}\log m+\phi_m(e).\;}
\tag{2}
\]
Only the state-carried term decays geometrically; arbitrary display errors can leave the information floor \(\phi_m(e)\). A lower bound on the fresh-reset probability, independence, and fresh randomization are essential—none follows from \(P(Y_t\ne Y_{t-1})\le q\).

### When conditioning on the latest display preserves decay

Assume the usual HMM condition that \(D_t\) is generated from \(Y_t\) using noise independent of all earlier variables. Then geometric decay **does** survive conditioning:
\[
\boxed{\;I(Y_s;D_t\mid D_{t-1})\le(1-r)^{t-s}\log m.\;}
\tag{3}
\]
To see this, channel independence gives
\[
I(Y_s;Y_u\mid D_u)\le I(Y_s;Y_u),
\]
while independence of the reset at time \(t\) gives
\[
I(Y_s;Y_t\mid D_{t-1})
\le(1-r)\,I(Y_s;Y_{t-1}\mid D_{t-1}).
\]
Combining these with the unconditional reset bound and conditional data processing proves (3).

Without that observation-independence assumption, unconditional decay does not imply conditional decay. For a counterexample with arbitrarily small \(q,e>0\), choose \(\alpha>0\) so that \(2\alpha(1-\alpha)\le q\) and \(\alpha/2\le e\). Let \(O=Y_0\sim\mathrm{Bernoulli}(\alpha)\), and independently let \(R_t\sim\mathrm{Bernoulli}(\alpha)\) and \(E_t\sim\mathrm{Bernoulli}(1/2)\) be iid. For \(t\ge1\), set
\[
Y_t=R_t,\qquad D_t=R_t\oplus OE_t .
\]
Then
\[
P(Y_t\ne Y_{t-1})=2\alpha(1-\alpha)\le q,\qquad
P(D_t\ne Y_t)=\alpha/2\le e.
\]
Although \(Y_t\) is independent of \(O\) for every \(t\ge1\), conditional on \(O=0\) the displays are iid \(\mathrm{Bernoulli}(\alpha)\), whereas conditional on \(O=1\) they are iid \(\mathrm{Bernoulli}(1/2)\). Hence
\[
I(O;D_t\mid D_{t-1})=c_\alpha>0\qquad(t\ge2),
\]
with the same \(c_\alpha\) for every \(t\): \(D_{t-1}\) updates the posterior of \(O\), and the two conditional laws for \(D_t\) remain different. This rules out geometric decay.

### Information versus prediction accuracy

Using the predictor \(\widehat D_t=D_{t-1}\) and the union bound gives
\[
\boxed{\;A_t\ge 1-2e-q.\;}
\]
For \(q=0\), this is weaker than the quoted sharp four-time value \(1-5e/3\), which exploits several past displays.

Finally, old-display information beyond the latest display is
\[
C_t=I(D_t;D_1,\ldots,D_{t-2}\mid D_{t-1})
=H(D_t\mid D_{t-1})-H(D_t\mid D_1,\ldots,D_{t-1}).
\]
It measures the **incremental** value of old evidence, not residual predictability. Accuracy is governed by the latter entropy; Fano gives
\[
H(D_t\mid D_1,\ldots,D_{t-1})
\le h(1-A_t)+(1-A_t)\log(m-1).
\]
Thus \(C_t\to0\) geometrically does not imply \(A_t\to1\): independent uniform displays have \(C_t=0\) but \(A_t=1/m\). Conversely, a fixed state with iid display flips has persistent positive \(I(Y_0;D_t\mid D_{t-1})\), while majority voting over past displays gives \(A_t\to1-e\).
