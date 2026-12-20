Explorations into training LLMs with GRPO / S-GRPO to use clinical calculators from patient history and labs, using open-sourced models.

## Install

```bash
$ pip install -e ".[train]"
```

## Usage

```python
from clinical_calculator_tooluse import wells_criteria_pe, fena, fib4

pe = wells_criteria_pe(clinical_signs_dvt = True, heart_rate_over_100 = True)
fe = fena(serum_sodium = 142, serum_creatinine = 3.2, urine_sodium = 8, urine_creatinine = 200)
liver = fib4(age = 43, ast = 1111, alt = 1020, platelets = 217000, platelets_unit = '/uL')
```

## GRPO / S-GRPO Training

Reproduce the best run on `ncbi/MedCalc-Bench-v1.2`:

```bash
$ uv run train_grpo.py \
    --model_id Qwen/Qwen3-4B \
    --total_steps 70 \
    --enable_thinking True \
    --early_exit_think_budget 384 \
    --hard_calc_weight 2.0
```

Held-out `ncbi/MedCalc-Bench-v1.2` test (`n = 160`):

| Model | Valid Calls | Tool Selection | Tool Score | Final Score | Final + Risk Labels |
|---|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-4B` (zero-shot) | 100.0% | 100.0% | 75.0% | 70.0% | 63.7% |
| `Qwen/Qwen3-4B` + GRPO / S-GRPO | **100.0%** | **100.0%** | **80.0%** | **75.0%** | **73.8%** |

## Evolution Strategies / CMA-ES

Experimental gradient-free fine-tuning with [`x-evolution`](https://github.com/lucidrains/x-evolution) (`CMAEvoStrategy` / `EvoStrategy`) and Anchored Weight Decay:

```bash
$ uv run train_es.py --algorithm cma
$ uv run train_es.py --algorithm es
$ uv run torchrun --nproc_per_node=4 train_es.py --algorithm es
```

## Citations

```bibtex
@inproceedings{Singhal2022LargeLM,
    title   = {Large Language Models Encode Clinical Knowledge},
    author  = {Karan Singhal and Shekoofeh Azizi and Tao Tu and Said Mahdavi and Jason Lee Kai Wei and Hyung Won Chung and Nathan Scales and Ajay Kumar Tanwani and Heather J. Cole-Lewis and Stephen J. Pfohl and P A Payne and Martin G. Seneviratne and Paul Gamble and Chris Kelly and Nathaneal Scharli and Aakanksha Chowdhery and P. D. Mansfield and Blaise Ag{\"u}era y Arcas and Dale R. Webster and Greg S. Corrado and Y. Matias and Katherine Hui-Ling Chou and Juraj Gottweis and Nenad Toma{\vs}ev and Yun Liu and Alvin Rajkomar and Jo{\"e}lle K. Barral and Christopher Semturs and Alan Karthikesalingam and Vivek Natarajan},
    year    = {2022}
}
```

```bibtex
@article {Kung2022.12.19.22283643,
    author  = {Kung, Tiffany H. and Cheatham, Morgan and , and Medenilla, Arielle and Sillos, Czarina and De Leon, Lorie and Elepa{\~n}o, Camille and Madriaga, Maria and Aggabao, Rimel and Diaz-Candido, Giezel and Maningo, James and Tseng, Victor},
    title   = {Performance of ChatGPT on USMLE: Potential for AI-Assisted Medical Education Using Large Language Models},
    elocation-id = {2022.12.19.22283643},
    year    = {2022},
    doi     = {10.1101/2022.12.19.22283643},
    publisher = {Cold Spring Harbor Laboratory Press},
    URL     = {https://www.medrxiv.org/content/early/2022/12/21/2022.12.19.22283643},
    eprint  = {https://www.medrxiv.org/content/early/2022/12/21/2022.12.19.22283643.full.pdf},
    journal = {medRxiv}
}
```

```bibtex
@misc{https://doi.org/10.48550/arxiv.2301.10035,
    doi     = {10.48550/ARXIV.2301.10035},
    url     = {https://arxiv.org/abs/2301.10035},
    author  = {Nov, Oded and Singh, Nina and Mann, Devin},
    keywords = {Human-Computer Interaction (cs.HC), FOS: Computer and information sciences, FOS: Computer and information sciences},
    title   = {Putting ChatGPT's Medical Advice to the (Turing) Test},
    publisher = {arXiv},
    year    = {2023},
    copyright = {Creative Commons Attribution Share Alike 4.0 International}
}
```

```bibtex
@inproceedings{Schick2023ToolformerLM,
    title   = {Toolformer: Language Models Can Teach Themselves to Use Tools},
    author  = {Timo Schick and Jane Dwivedi-Yu and Roberto Dessi and Roberta Raileanu and Maria Lomeli and Luke Zettlemoyer and Nicola Cancedda and Thomas Scialom},
    year    = {2023}
}
```

```bibtex
@inproceedings{Peng2023CheckYF,
    title     = {Check Your Facts and Try Again: Improving Large Language Models with External Knowledge and Automated Feedback},
    author    = {Baolin Peng and Michel Galley and Pengcheng He and Hao Cheng and Yujia Xie and Yu Hu and Qiuyuan Huang and Lars Lid{\'e}n and Zhou Yu and Weizhu Chen and Jianfeng Gao},
    year      = {2023}
}
```

```bibtex
@inproceedings{Nori2023CapabilitiesOG,
    title   = {Capabilities of GPT-4 on Medical Challenge Problems},
    author  = {Harsha Nori and Nicholas King and Scott Mayer McKinney and Dean Carignan and Eric Horvitz},
    year    = {2023}
}
```

```bibtex
@misc{dai2025sgrpoearlyexitreinforcement,
    title   = {S-GRPO: Early Exit via Reinforcement Learning in Reasoning Models},
    author  = {Muzhi Dai and Chenxu Yang and Qingyi Si},
    year    = {2025},
    eprint  = {2505.07686},
    archivePrefix = {arXiv},
    primaryClass = {cs.AI},
    url     = {https://arxiv.org/abs/2505.07686},
}
```

```bibtex
@misc{tensorlabbet_medqaswe_2026,
    title   = {MedQASWE Post-Training},
    author  = {Taro Langner},
    year    = {2026},
    url     = {https://tensorlabbet.com/2026/07/19/medqaswe_post_training/}
}
```

```bibtex
@misc{khandekar2024medcalcbenchevaluatinglargelanguage,
    title   = {MedCalc-Bench: Evaluating Large Language Models for Medical Calculations},
    author  = {Nikhil Khandekar and Qiao Jin and Guangzhi Xiong and Soren Dunn and Serina S Applebaum and Zain Anwar and Maame Sarfo-Gyamfi and Conrad W Safranek and Abid A Anwar and Andrew Zhang and Aidan Gilson and Maxwell B Singer and Amisha Dave and Andrew Taylor and Aidong Zhang and Qingyu Chen and Zhiyong Lu},
    year    = {2024},
    eprint  = {2406.12036},
    archivePrefix = {arXiv},
    primaryClass = {cs.CL},
    url     = {https://arxiv.org/abs/2406.12036},
}
```

```bibtex
@article{goodell2025openmedcalc,
    title   = {Large language model agents can use tools to perform clinical calculations},
    author  = {Alex J. Goodell and Simon N. Chu and Dara Rouholiman and Larry F. Chu},
    journal = {npj Digital Medicine},
    volume  = {8},
    number  = {1},
    pages   = {163},
    year    = {2025},
    doi     = {10.1038/s41746-025-01475-8},
    url     = {https://doi.org/10.1038/s41746-025-01475-8}
}
```

```bibtex
@inproceedings{pmlr-v306-qiu26f,
    title     = {Evolution Strategies at Scale: {LLM} Fine-Tuning Beyond Reinforcement Learning},
    author    = {Xin Qiu and Yulu Gan and Conor F. Hayes and Qiyao Liang and Jingwen Xu and Roberto Dailey and Elliot Meyerson and Babak Hodjat and Risto Miikkulainen},
    booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
    year      = {2026},
    eprint    = {2509.24372},
    archivePrefix = {arXiv},
    url       = {https://arxiv.org/abs/2509.24372}
}
```

```bibtex
@inproceedings{abdi-etal-2026-evolutionary,
    title     = {Evolutionary Strategies at Scale lead to Catastrophic Forgetting},
    author    = {Imane Abdi and Raghav Gupta and Nicholas Mok and Yijie Lu and Sanghyuk Lee and Gopala Anumanchipalli},
    booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)},
    year      = {2026},
    eprint    = {2601.20861},
    archivePrefix = {arXiv},
    url       = {https://arxiv.org/abs/2601.20861}
}
```

```bibtex
@misc{schweighofer2026overcoming,
    title   = {Overcoming Forgetting in {LLM} Fine-Tuning with Evolution Strategies},
    author  = {Kajetan Schweighofer and Conor F. Hayes and Roberto Dailey and Risto Miikkulainen and Xin Qiu},
    year    = {2026},
    eprint  = {2605.30148},
    archivePrefix = {arXiv},
    url     = {https://arxiv.org/abs/2605.30148}
}
```

```bibtex
@misc{gan2026neuralthicketsdiversetaskexperts,
    title   = {Neural Thickets: Diverse Task Experts Are Dense Around Pretrained Weights},
    author  = {Yulu Gan and Phillip Isola},
    year    = {2026},
    eprint  = {2603.12228},
    archivePrefix = {arXiv},
    url     = {https://arxiv.org/abs/2603.12228}
}
```
