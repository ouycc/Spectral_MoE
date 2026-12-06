# Spectral Mixture-of-Experts for Continual Learning

![Spectral MoE architecture with image and text encoders, spectral experts, and dynamic consistency projection](fig/framework.png)

Spectral MoE equips the image and text encoders of CLIP with experts that learn updates on disjoint frequency sets, keeping their weight updates orthogonal. An online router selects experts for each input, and dynamic consistency projection uses statistics from earlier tasks to guide gradient updates on later tasks.

The model implementations are available in [cil/](cil/) and [mtil/](mtil/).
