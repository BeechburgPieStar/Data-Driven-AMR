# Data-Driven-AMR

Recently, I used Astra to review all my published papers and discovered a mistake I made seven years ago.

This was one of my early works, *Data-Driven Deep Learning for Automatic Modulation Recognition in Cognitive Radios*, published in IEEE TVT in 2019.

At the time, I did not carefully double-check the code and overlooked power normalization when generating the constellation diagrams. As a result, 16QAM and 64QAM could be easily distinguished based on their power differences, even at low SNRs, leading to an overestimation of the classification accuracy reported in Fig. 6.

The missing line was:

```python
y = y / np.sqrt(np.mean(np.abs(y)**2, axis=1, keepdims=True))
```

I wrote two simple scripts to demonstrate the impact of this issue using a nearest-centroid classifier, with and without power normalization.

<img width="3240" height="2060" alt="image" src="https://github.com/user-attachments/assets/aa014831-c50c-46ca-8197-480a0c3a271f" />
