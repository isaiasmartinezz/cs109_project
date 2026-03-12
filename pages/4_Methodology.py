"""Methodology — CS109 concepts behind the game."""
import streamlit as st

st.markdown("""<style>
.foot{text-align:center;color:#555;font-size:.68rem;margin-top:1.5rem;padding-top:.5rem;border-top:1px solid rgba(255,255,255,.05)}
</style>""", unsafe_allow_html=True)

st.markdown("## Methodology")
st.caption("The probability concepts powering this game.")

st.markdown("---")

st.markdown("### 1. Conditional Probability & Signal Reliability")
st.markdown(r"""
Each evidence source has two key properties:

$$P(\text{signal positive} \mid \text{outbreak}) \quad \text{and} \quad P(\text{signal positive} \mid \text{no outbreak})$$

For example, hospital admissions are **reliable**: high $P(+|O)$, low $P(+|\neg O)$.
Social media chatter is **noisy**: moderate $P(+|O)$, but also high $P(+|\neg O)$.

The **likelihood ratio** measures how informative a signal is:

$$LR = \frac{P(\text{signal} \mid \text{outbreak})}{P(\text{signal} \mid \text{no outbreak})}$$

$LR > 1$ means evidence *for* outbreak. $LR < 1$ means evidence *against*.
""")

st.markdown("### 2. Bayesian Updating")
st.markdown(r"""
After each piece of evidence, we update belief using Bayes' rule:

$$\text{posterior odds} = \text{prior odds} \times LR$$

$$P(\text{outbreak} \mid \text{evidence}) = \frac{\text{posterior odds}}{1 + \text{posterior odds}}$$

Multiple signals are fused by multiplying likelihood ratios (assuming
conditional independence given the outbreak state):

$$LR_{\text{total}} = \prod_i LR_i$$

This is why converging signals from independent sources are much more
convincing than one strong signal alone.
""")

st.markdown("### 3. Calibration")
st.markdown(r"""
A well-calibrated player's predictions match reality:
when they say "70% chance of outbreak," outbreaks should occur ~70% of the time.

The game tracks this using the **Brier score**:

$$\text{Brier} = (f - o)^2$$

where $f$ is your stated probability and $o$ is the outcome (1 if outbreak, 0 if not).
Brier score ranges from 0 (perfect) to 1 (worst). It is a **proper scoring rule**:
the optimal strategy is to report your true belief honestly.
""")

st.markdown("### 4. Proper Scoring Rules")
st.markdown(r"""
A scoring rule is **proper** if the player maximizes their expected score
by reporting their true belief — there is no incentive to exaggerate or hedge.

The Brier score has this property. If you truly believe $P = 0.7$,
reporting 0.7 gives you the highest expected score. Reporting 0.9 or 0.5
would be worse *on average*, even though it might occasionally score higher.

This is why calibration is rewarded: the game penalizes overconfidence
and underconfidence equally.
""")

st.markdown("### 5. False Positives & Noisy Signals")
st.markdown("""
Not all positive signals indicate a real outbreak. Some scenarios are
designed to produce **misleading evidence**:

- Social media panic with no actual cases
- Seasonal pharmacy spikes
- Data entry errors
- Allergy surges mimicking respiratory illness

The player must learn that **one noisy signal is not proof** and that
the strength of evidence depends on the reliability profile of each source.
""")

st.markdown("### 6. Information Value & Decision Theory")
st.markdown(r"""
Each follow-up question has a cost. The strategic question is:

*Is the expected value of information worth the cost?*

Asking a cheap, noisy signal (like social media) gives a small belief update.
Asking an expensive, reliable signal (like a field investigation) gives a
large update. The optimal strategy depends on your current belief:

- Very uncertain → cheap signals are worth it
- Moderately confident → expensive confirmation may be worth the cost
- Very confident → stop asking and submit
""")

st.markdown("### 7. Limitations")
st.markdown("""
- Signals are modeled as conditionally independent given outbreak state — a simplification.
- Scenarios are hand-designed, not drawn from real epidemiological data.
- The prior is set per scenario rather than learned.
- This is an educational game, not a real surveillance decision tool.
""")

st.markdown('<div class="foot">Educational simulation only — not a real public health system. · Stanford CS109</div>', unsafe_allow_html=True)
