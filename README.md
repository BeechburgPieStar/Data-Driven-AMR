# Data-Driven-AMR
最近用 Astra 把自己发表过的论文全部扫描了一遍，发现了一个七年前的错误。

这是我 2019 年发表在 IEEE TVT 上的一篇早期工作（Data-Driven Deep Learning for Automatic Modulation Recognition in Cognitive Radios）。

当时写完论文后没有仔细复查代码，导致生成星座图时遗漏了功率归一化，使得 16QAM 和 64QAM 在低信噪比下也能通过功率差异轻松区分，从而高估了分类准确率。

``
y = y / np.sqrt(np.mean(np.abs(y)**2, axis=1, keepdims=True))
``

简单写了两个脚本，用最近均值分类器验证了一下这个问题。

<img width="3240" height="2060" alt="image" src="https://github.com/user-attachments/assets/aa014831-c50c-46ca-8197-480a0c3a271f" />

没想到七年前漏写的一行代码，七年后被大模型给揪出来了。没训练过的碳基小模型确实不太行。
