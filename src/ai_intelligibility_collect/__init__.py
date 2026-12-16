"""ai-intelligibility-collect: the data collection harness of Clark, Martin & Mahowald
(2026), "Why is AI-generated language so hard to understand?" (arXiv:2610.29162).

It has models hold conversations with a simulated human (chat), work as coding agents in
real repositories (code), and write essays to fixed assignments (essay), under one
harness, one agent and fixed prompts, so that what differs between runs is the model.

Start with the README, or `aic --help`. docs/study_design.md shows every prompt, seed and
stopping rule.
"""
__version__ = "0.1.0"
