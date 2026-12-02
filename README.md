<p align="center">
  <img src="assets/jevwam_logo.png" height="100" alt="JEV-WAM">
</p>

<h2 align="center">JEV-WAM: In-Context Learning from Human Ego Demonstrations</h2>

<p align="center">
  Wenzhen Li<sup>1,2,*</sup> · Weitao Ma<sup>3,*</sup> · Chenxu Zhang<sup>4,*</sup> · Xiaofang Wu<sup>5,*</sup> · Haojian Huang<sup>6,*</sup> · Yunlong Jia<sup>7,*</sup> ·
  Qiang Huang<sup>8</sup> · Qichao Zhao<sup>9</sup> · Yixing Song<sup>6</sup> · Lei Zhang<sup>10,†</sup> · Heng Cao<sup>11,†</sup> · Qunyou Liu<sup>12,†</sup> ·
  Dongfu Yin<sup>13</sup> · Haoye Dong<sup>14</sup> · Shengran Guo<sup>15</sup> · Wei Zhai<sup>8</sup> · Chenpeng Wang<sup>16</sup> · Yuhu Shan<sup>2,†</sup>
</p>

<p align="center">
  <sup>1</sup>University of Macau · <sup>2</sup>BYBOT Robotics · <sup>3</sup>City University of Hong Kong (Dongguan) · <sup>4</sup>Imperial College London ·
  <sup>5</sup>Hunan University · <sup>6</sup>The University of Hong Kong · <sup>7</sup>University of Southern California · <sup>8</sup>Fudan University ·
  <sup>9</sup>Tsinghua University · <sup>10</sup>X Star Technology · <sup>11</sup>Microsoft · <sup>12</sup>Veloxis AI ·
  <sup>13</sup>Guangdong Laboratory of Artificial Intelligence and Digital Economy (SZ) · <sup>14</sup>Sun Yat-sen University ·
  <sup>15</sup>North Carolina State University · <sup>16</sup>Yixin
  <br>
  <sup>*</sup>Equal contribution · <sup>†</sup>Corresponding author · Project lead: Yuhu Shan
</p>

<p align="center">
  <a href="https://primorlee.github.io/JEV-WAM/"><b>Project Page</b></a> ·
  <b>arXiv</b> (coming soon) ·
  <a href="https://huggingface.co/wenqqqq/JEV-WAM"><b>Weights</b></a> ·
  <a href="https://huggingface.co/datasets/wenqqqq/JEV-WAM"><b>Data</b></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="Overview of JEV-WAM">
</p>

From one bare-hand video, a robot with fixed weights performs the demonstrated task in its own scene.
**JEV-WAM** encodes hand and robot demonstrations in one action space, **EGO** (an event-adaptive sequence of
virtual-gripper poses and openings), so in-context imitation is learned from robot trajectory pairs alone.
**JEV**, a vision-language model aligned with EGO, selects the segment to imitate next, and a **world action model**
executes it. On RoboTwin 2.0, JEV-WAM reaches 63.1% success in unseen scenes and 36.4% on held-out tasks; on a real
robot it follows bare-hand videos zero-shot, retaining 90% of its robot-demonstration success.

## Release plan

- [x] Project page
- [ ] arXiv paper
- [ ] Training and inference code
- [ ] Model weights
- [ ] Data

## Citation

```bibtex
@article{li2026jevwam,
  title   = {JEV-WAM: In-Context Learning from Human Ego Demonstrations},
  author  = {Li, Wenzhen and Ma, Weitao and Zhang, Chenxu and Wu, Xiaofang
             and Huang, Haojian and Jia, Yunlong and Huang, Qiang and Zhao, Qichao
             and Song, Yixing and Zhang, Lei and Cao, Heng and Liu, Qunyou
             and Yin, Dongfu and Dong, Haoye and Guo, Shengran and Zhai, Wei
             and Wang, Chenpeng and Shan, Yuhu},
  journal = {arXiv preprint},
  year    = {2026}
}
```
