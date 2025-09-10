# Multi-angle outline for studying and reproducing open-source foundational LLMs

## A) Starting with **specific models** (end-to-end “recipes”)

### OLMo 2 / OLMo / OLMoE (AI2)
- **Technical reports**: [OLMo 2](https://arxiv.org/abs/2501.00656) · [OLMo (original)](https://arxiv.org/abs/2402.00838) · [OLMoE (MoE)](https://arxiv.org/abs/2409.02060)  
- **Code & assets**: [OLMo repo](https://github.com/allenai/OLMo) · [OLMo-core (building blocks)](https://github.com/allenai/OLMo-core) · [OLMoE repo](https://github.com/allenai/OLMoE) · [OLMo-Eval](https://github.com/allenai/OLMo-Eval)  
- **Model pages / blog**: [OLMo 2 family](https://allenai.org/olmo) · [OLMo 2 blog](https://allenai.org/blog/olmo2) · [OLMo 2 32B blog](https://allenai.org/blog/olmo2-32b)

### Llama 3.1 / 3.2 (Meta)
- **Model cards**: [Llama 3.1](https://www.llama.com/docs/model-cards-and-prompt-formats/llama3_1/) · [Llama 3.2](https://www.llama.com/docs/model-cards-and-prompt-formats/llama3_2/)  
- **Release posts / hubs**: [Meta blog](https://ai.meta.com/blog/meta-llama-3-1/) · [HF 3.1 write-up](https://huggingface.co/blog/llama31) · [HF model hub 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B) · [HF model hub 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B)

### Mistral + Mixtral (Mistral AI)
- **Papers**: [Mistral 7B](https://arxiv.org/abs/2310.06825) · [Mixtral 8×7B](https://arxiv.org/abs/2401.04088)  
- **Official posts / docs**: [Mixtral announcement](https://mistral.ai/news/mixtral-of-experts) · [Mistral 7B post](https://mistral.ai/news/announcing-mistral-7b) · [Org GitHub](https://github.com/mistralai)

### Qwen 2 / 2.5 (Alibaba)
- **Papers**: [Qwen2](https://arxiv.org/abs/2407.10671) · [Qwen 2.5](https://arxiv.org/abs/2412.15115) · [Qwen 2.5-1M (1M ctx)](https://arxiv.org/abs/2501.15383)  
- **Hubs / repos**: [Qwen collection (HF)](https://huggingface.co/collections/Qwen/qwen2-6659360b33528ced941e557f) · [Qwen GitHub org](https://github.com/QwenLM) · [Qwen2.5-VL GitHub](https://github.com/QwenLM/Qwen2.5-VL)

### DeepSeek-V2 (MoE + MLA)
- **Papers**: [DeepSeek-V2](https://arxiv.org/abs/2405.04434) · [DeepSeekMoE](https://arxiv.org/abs/2401.06066)  
- **Repos / notes**: [DeepSeek-V2 GitHub](https://github.com/deepseek-ai/DeepSeek-V2) · [DeepSeek-Coder-V2](https://github.com/deepseek-ai/DeepSeek-Coder-V2)

### Gemma 2 (Google)
- **Papers**: [Gemma 2 tech report](https://arxiv.org/abs/2408.00118) · [PDF](https://arxiv.org/pdf/2408.00118)  
- **Model info**: [Gemma blog](https://blog.google/technology/developers/google-gemma-2/) · [Gemma GitHub (JAX)](https://github.com/google-deepmind/gemma) · [Gemma PyTorch](https://github.com/google/gemma_pytorch)

### Pythia (EleutherAI)
- **Paper**: [Pythia suite](https://arxiv.org/abs/2304.01373) · [PDF](https://arxiv.org/pdf/2304.01373)  
- **Code / hubs**: [Pythia repo](https://github.com/EleutherAI/pythia) · [HF collection](https://huggingface.co/collections/EleutherAI/pythia-scaling-suite-64fb5dfa8c21ebb3db7ad2e1)

### Falcon + RefinedWeb (TII)
- **Models / pages**: [Falcon 180B (HF)](https://huggingface.co/tiiuae/falcon-180B) · [Falcon models page](https://falconllm.tii.ae/falcon-models.html)  
- **Dataset**: [RefinedWeb paper](https://arxiv.org/abs/2306.01116) · [RefinedWeb dataset (HF)](https://huggingface.co/datasets/tiiuae/falcon-refinedweb)

## B) Starting with **core concepts** (architecture, scaling, efficiency)

### Transformer and scaling
- **Transformer**: [Vaswani et al. 2017](https://arxiv.org/abs/1706.03762) · [NIPS page](https://papers.nips.cc/paper/7181-attention-is-all-you-need)  
- **Scaling laws**: [Kaplan et al. 2020](https://arxiv.org/abs/2001.08361) · [PDF](https://arxiv.org/pdf/2001.08361)  
- **Compute-optimal (Chinchilla)**: [Hoffmann et al. 2022](https://arxiv.org/abs/2203.15556) · [NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2022/file/c1e2faff6f588870935f114ebe04a3e5-Paper-Conference.pdf)

### Positional schemes and long-context
- **RoPE**: [RoFormer (Su et al. 2021)](https://arxiv.org/abs/2104.09864) · [PDF](https://arxiv.org/pdf/2104.09864)  
- **ALiBi**: [Press et al. 2021](https://arxiv.org/abs/2108.12409) · [OpenReview](https://openreview.net/forum?id=R8sQPpGCv0)

### KV-cache reduction
- **MQA/GQA**: [Multi-Query Attention (Shazeer 2019)](https://arxiv.org/abs/1911.02150) · [GQA (Ainslie et al. 2023)](https://arxiv.org/abs/2305.13245) · [GQA PDF](https://arxiv.org/pdf/2305.13245)

### Attention efficiency
- **FlashAttention**: [FA-1](https://arxiv.org/abs/2205.14135) · [FA-2](https://arxiv.org/abs/2307.08691) · [FA-3](https://arxiv.org/abs/2407.08608)

### Sparse **Mixture-of-Experts**
- **Foundations**: [Sparsely-Gated MoE (Shazeer 2017)](https://arxiv.org/abs/1701.06538) · [PDF](https://www.cs.toronto.edu/~hinton/absps/Outrageously.pdf)  
- **Switch Transformer**: [arXiv](https://arxiv.org/abs/2101.03961) · [JMLR PDF](https://jmlr.org/papers/volume23/21-0998/21-0998.pdf)  
- **Modern MoE case studies**: [Mixtral 8×7B](https://arxiv.org/abs/2401.04088) · [DeepSeekMoE](https://arxiv.org/abs/2401.06066)

### Tokenization
- **SentencePiece (BPE/Unigram)**: [arXiv](https://arxiv.org/abs/1808.06226) · [ACL PDF](https://aclanthology.org/D18-2012.pdf)

## C) Starting with **historical milestones** (impactful advances)
- **2017**: Transformer introduced — [paper](https://arxiv.org/abs/1706.03762)  
- **2020**: Neural scaling laws — [paper](https://arxiv.org/abs/2001.08361)  
- **2022**: Compute-optimal training (Chinchilla) — [paper](https://arxiv.org/abs/2203.15556)  
- **2023**: Mistral 7B — [paper](https://arxiv.org/abs/2310.06825); Falcon + RefinedWeb — [dataset](https://arxiv.org/abs/2306.01116)  
- **2023**: Pythia scaling suite — [paper](https://arxiv.org/abs/2304.01373)  
- **2024–2025**: Llama 3.1/3.2 — [site](https://www.llama.com/docs/model-cards-and-prompt-formats/llama3_1/) · [HF write-up](https://huggingface.co/blog/llama31)  
- **2024–2025**: Qwen 2 / 2.5 — [Qwen2](https://arxiv.org/abs/2407.10671) · [Qwen 2.5](https://arxiv.org/abs/2412.15115)  
- **2024–2025**: DeepSeek-V2 (MLA, MoE) — [paper](https://arxiv.org/abs/2405.04434)  
- **2024–2025**: Gemma 2 — [paper](https://arxiv.org/abs/2408.00118)  
- **2024–2025**: OLMo → OLMo 2 / OLMoE — [OLMo 2](https://arxiv.org/abs/2501.00656) · [OLMoE](https://arxiv.org/abs/2409.02060)

## D) Starting with **data pipelines and datasets** (collection, filtering, mixing)
- **Dolma (3T tokens)**: [paper](https://arxiv.org/abs/2402.00159) · [repo](https://github.com/allenai/dolma) · [site](https://allenai.org/dolma)  
- **FineWeb / FineWeb-Edu**: [paper](https://arxiv.org/abs/2406.17557) · [dataset (HF)](https://huggingface.co/datasets/HuggingFaceFW/fineweb)  
- **RedPajama-v2**: [overview](https://www.together.ai/blog/redpajama-data-v2) · [dataset (HF)](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-V2) · [GitHub](https://github.com/togethercomputer/RedPajama-Data)  
- **RefinedWeb (Falcon)**: [paper](https://arxiv.org/abs/2306.01116) · [dataset (HF)](https://huggingface.co/datasets/tiiuae/falcon-refinedweb)  
- **DataComp-LM (curation testbed)**: [paper](https://arxiv.org/abs/2406.11794) · [OpenReview](https://openreview.net/forum?id=CNWdWn47IE) · [GitHub](https://github.com/mlfoundations/dclm)

## E) Starting with **training infrastructure** (distributed systems)
- **Megatron-LM / Megatron-Core**: [GitHub](https://github.com/NVIDIA/Megatron-LM) · [User guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/index.html)  
- **DeepSpeed ZeRO**: [ZeRO paper](https://arxiv.org/abs/1910.02054) · [ZeRO-Infinity](https://arxiv.org/abs/2104.07857) · [ZeRO tutorial](https://www.deepspeed.ai/tutorials/zero/)  
- **PyTorch FSDP**: [Docs](https://docs.pytorch.org/docs/stable/fsdp.html) · [Tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)  
- **Transformer Engine / FP8**: [GitHub](https://github.com/NVIDIA/TransformerEngine) · [Docs](https://docs.nvidia.com/deeplearning/transformer-engine/index.html)

## F) Starting with **serving and evaluation**
- **vLLM + PagedAttention**: [paper](https://arxiv.org/abs/2309.06180) · [GitHub](https://github.com/vllm-project/vllm) · [docs](https://docs.vllm.ai/)  
- **Text Generation Inference (TGI)**: [GitHub](https://github.com/huggingface/text-generation-inference) · [Docs](https://huggingface.co/docs/text-generation-inference/en/index)  
- **Evaluation harness**: [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) · [releases](https://github.com/EleutherAI/lm-evaluation-harness/releases)

## G) Starting with **post-training and safety**
- **Instruction/SFT and RL**: [Tülu 3](https://arxiv.org/abs/2411.15124) · [Tülu 3 HTML](https://arxiv.org/html/2411.15124v3) · [Open-Instruct repo](https://github.com/allenai/open-instruct)  
- **Prompting and cards**: [Llama model cards](https://www.llama.com/docs/model-cards-and-prompt-formats/llama3_1/) · [HELM Instruct eval](https://crfm.stanford.edu/2024/02/18/helm-instruct.html)

## H) Starting with **hands-on minimal builds** (small-scale pretraining)
- **nanoGPT / minGPT**: [nanoGPT](https://github.com/karpathy/nanoGPT) · [minGPT](https://github.com/karpathy/minGPT)  
- **Lit-GPT**: [GitHub](https://github.com/Lightning-AI/litgpt) · [Quick start](https://lightning.ai/lightning-ai/studios/litgpt-quick-start)  
- **TinyLlama**: [GitHub](https://github.com/jzhang38/TinyLlama) · [Paper](https://arxiv.org/abs/2401.02385) · [HF model](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)

## I) Starting with **data-first practice** (build your own corpus)
- **Pipelines to copy**: [Dolma toolkit](https://github.com/allenai/dolma) · [FineWeb (HF)](https://huggingface.co/datasets/HuggingFaceFW/fineweb) · [RedPajama-v2](https://github.com/togethercomputer/RedPajama-Data)  
- **Quality control**: [DataComp-LM](https://arxiv.org/abs/2406.11794) · [OpenReview](https://openreview.net/forum?id=CNWdWn47IE)

# Stories and narratives about building foundational LLMs

## Model-focused stories

### OLMo / OLMo 2 / OLMoE (AI2)
- Interview + discussion with OLMo 2 leads (Dirk Groeneveld, Kyle Lo, Luca Soldaini): https://www.interconnects.ai/p/olmo-2-pod
- “OLMo leads on the secrets of training language models” (YouTube): https://www.youtube.com/watch?v=dS7QI99uJVc
- Talk: “OLMo: Findings of Training an Open LM” (Hanna Hajishirzi): https://www.youtube.com/@srush_nlp/videos
- AI2 blog: “OLMo: Open Language Model”: https://allenai.org/blog/olmo-open-language-model-87ccfc95f580
- AI2 blog: “OLMo 2: The best fully open language model to date”: https://allenai.org/blog/olmo2
- AI2 Medium: “OLMoE: an open, small, state-of-the-art MoE”: https://medium.com/ai2-blog/olmoe-an-open-small-and-state-of-the-art-mixture-of-experts-model-c258432d0514

### Llama 3 / 3.1 / 3.2 (Meta)
- Meta Engineering: “Bringing Llama 3 to life”: https://engineering.fb.com/2024/08/21/production-engineering/bringing-llama-3-to-life/
- AI Infra @Scale 2024 playlist (includes Llama 3 sessions): https://www.youtube.com/playlist?list=PLBnLThDtSXOx3k9z3MGx9YZFCOMVuTrUW
- @Scale talk: “Bringing Llama 3 to Life | Llama Training at Scale”: https://atscaleconference.com/videos/bringing-llama-3-to-life-llama-training-at-scale/
- Meta AI blog: “Introducing Llama 3.1”: https://ai.meta.com/blog/meta-llama-3-1/

### Mistral + Mixtral (MoE)
- Interconnects essay: “Mixtral: the best open model, MoE trade-offs”: https://www.interconnects.ai/p/mixtral
- AWS ML Blog: “Accelerate Mixtral 8×7B pre-training with expert parallelism”: https://aws.amazon.com/blogs/machine-learning/accelerate-mixtral-8x7b-pre-training-with-expert-parallelism-on-amazon-sagemaker/
- Friendli.ai serving analysis for Mixtral: https://friendli.ai/blog/serving-mixtral-moe-model
- Paper: “Mixtral of Experts”: https://arxiv.org/abs/2401.04088

### Qwen 2 / 2.5 (Alibaba)
- Practitioner take: “Understanding Qwen-v2: My personal take”: https://medium.com/data-science-collective/understanding-qwen-v2-my-personal-take-ed5e8ac5f630
- Guide: “How to fine-tune Qwen2.5-VL with a custom dataset”: https://blog.roboflow.com/fine-tune-qwen-2-5/
- Repo: “Fine-tuning Qwen2-VL series”: https://github.com/2U1/Qwen2-VL-Finetune
- Qwen blog hub: “Qwen2.5: A Party of Foundation Models!”: https://qwenlm.github.io/blog/qwen2.5/

### DeepSeek (V2/V3/R1)
- Stratechery: “DeepSeek FAQ”: https://stratechery.com/2025/deepseek-faq/
- Reuters overview of claimed costs and impact: https://www.reuters.com/technology/artificial-intelligence/big-tech-faces-heat-chinas-deepseek-sows-doubts-billion-dollar-spending-2025-01-27/
- HF blog: “The Formula Behind DeepSeek’s Phenomenal Success”: https://huggingface.co/blog/Kseniase/fod85
- Reading-group / explainer videos (GRPO/R1/MLA):
  - DeepSeek-R1 theory tutorial: https://www.youtube.com/watch?v=K34gBCjzni8
  - GRPO/PPO breakdown: https://www.youtube.com/watch?v=mXWiDU9-fOk
  - HF Journal Club on R1: https://www.youtube.com/watch?v=1xDVbu-WaFo
  - MLOps community discussion: https://home.mlops.community/public/videos/deepseek-that-deepseek-this-mlops-reading-group

### Gemma 2 (Google)
- Kaggle/Medium notebook: “Gemma 2 2B learns how to tutor in AI/ML”: https://www.kaggle.com/code/lucamassaron/gemma-2-2b-learns-how-to-tutor-in-ai-ml
- Medium: “Gemma 2 2B learns how to tutor in AI/ML”: https://medium.com/@lucamassaron/gemma-2-2b-learns-how-to-tutor-in-ai-ml-0b149a6e48ae
- Step-by-step finetunes:
  - Medical QA: https://medium.com/@anicomanesh/fine-tuning-gemma-2-for-medical-question-answering-a-step-by-step-guide-1c6c4ec4c107
  - DataCamp guide (local/finetune): https://www.datacamp.com/tutorial/fine-tuning-gemma-2
  - Medical VQA (Gemma/PaliGemma family): https://pyimagesearch.com/2025/05/26/ai-for-healthcare-fine-tuning-googles-paligemma-2-for-brain-tumor-detection/

### Pythia (EleutherAI)
- GitHub project (suite + checkpoints + analysis tools): https://github.com/EleutherAI/pythia
- Paper (arXiv): https://arxiv.org/abs/2304.01373
- HF collection: https://huggingface.co/collections/EleutherAI/pythia-scaling-suite-64fb5dfa8c21ebb3db7ad2e1
- Overview article: https://www.kdnuggets.com/2023/08/pythia-suite-16-llms-indepth-research.html

### Falcon + RefinedWeb (TII)
- HF blog: “Spread Your Wings: Falcon 180B is here”: https://huggingface.co/blog/falcon-180b
- TII Falcon page: https://falconllm.tii.ae/
- AWS ML Blog: Falcon 180B on SageMaker JumpStart: https://aws.amazon.com/blogs/machine-learning/falcon-180b-foundation-model-from-tii-is-now-available-via-amazon-sagemaker-jumpstart/
- RefinedWeb dataset card: https://huggingface.co/datasets/tiiuae/falcon-refinedweb
- RefinedWeb paper (PDF): https://arxiv.org/pdf/2306.01116

## Data pipeline stories

- **Dolma**  
  - Launch post (3T tokens, open downloads): https://allenai.org/blog/dolma-3-trillion-tokens-open-llm-corpus-9a0ff4b8da64  
  - Dataset site: https://allenai.org/dolma  
  - License change to ODC-BY: https://allenai.org/blog/making-a-switch-dolma-moves-to-odc-by-8f0e73852f44

- **FineWeb / FineWeb-Edu / FineWeb-C**  
  - FineWeb announcement/write-up: https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1  
  - Community “FineWeb-C”: https://huggingface.co/blog/davanstrien/fineweb-c

- **RedPajama-v2**  
  - Overview: https://www.together.ai/blog/redpajama-data-v2  
  - FAQ: https://www.together.ai/blog/redpajama-v2-faq  
  - GitHub: https://github.com/togethercomputer/RedPajama-Data

- **RefinedWeb (Falcon)**  
  - Dataset card: https://huggingface.co/datasets/tiiuae/falcon-refinedweb  
  - Paper (PDF): https://arxiv.org/pdf/2306.01116

- **Feature context**  
  - Le Monde feature on dataset engineering (FineWeb): https://www.lemonde.fr/en/science/article/2024/07/09/inside-the-secrets-of-generative-ai_6678442_10.html

## Training-from-scratch diaries and retros

- Raschka book repo: https://github.com/rasbt/LLMs-from-scratch
- Blog series: “Writing an LLM from scratch” (parts):  
  - Part 1: https://www.gilesthomas.com/2024/12/llm-from-scratch-1  
  - Part 3: https://www.gilesthomas.com/2024/12/llm-from-scratch-3
- “50 Days of Building a Small Language Model from Scratch”:  
  - Series intro: https://devopslearning.medium.com/50-days-of-building-a-small-language-model-from-scratch-aaf675d445a4  
  - Day 1 (Dev.to): https://dev.to/lakhera2015/day-1-of-50-days-of-building-a-small-language-model-from-scratch-43ln  
  - Day 1 (site): https://www.ideaweaver.ai/blog/day1.html  
  - Day 11 example: https://devopslearning.medium.com/day-11-50-building-a-small-language-from-scratch-introduction-to-the-attention-mechanism-in-large-38da2a727e9a  
  - Reddit thread: https://www.reddit.com/r/LocalLLaMA/comments/1lhed49/50_days_building_a_tiny_language_model_from/
- “Training a code-generating LLM from scratch”: https://medium.com/@wasiullah01/training-a-code-generating-llm-from-scratch-aff11c135733
- Hugo Bowne-Anderson: “Developing and Training LLMs From Scratch”: https://hugobowne.github.io/hugo-blog/posts/building-llms/

## Serving and eval stories

- vLLM origin post: https://blog.vllm.ai/2023/06/20/vllm.html
- vLLM GitHub: https://github.com/vllm-project/vllm
- vLLM joins PyTorch ecosystem: https://pytorch.org/blog/vllm-joins-pytorch/
- PagedAttention explainers:  
  - Overview: https://medium.com/@abonia/vllm-and-pagedattention-a-comprehensive-overview-20046d8d0c61  
  - Red Hat explainer: https://developers.redhat.com/articles/2025/07/24/how-pagedattention-resolves-memory-waste-llm-systems  
  - Zilliz blog: https://zilliz.com/learn/efficient-memory-management-for-llm-serving-pagedattention
- FlexAttention (PyTorch):  
  - Intro: https://pytorch.org/blog/flexattention/  
  - Inference backend update: https://pytorch.org/blog/flexattention-for-inference/  
  - Lightning talk: https://www.youtube.com/watch?v=ju-KlcuWlbk

## Industry cost and strategy commentary

- Bret Taylor (OpenAI chair): “Training your own AI model is a good way to destroy your capital” (BI): https://www.businessinsider.com/openai-chairman-bret-taylor-ai-model-costs-destroy-capital-2025-7
- Sequoia podcast (pricing, verticalization): https://www.sequoiacap.com/podcast/training-data-bret-taylor/
- Reuters DeepSeek cost narratives:
  - Cost claim coverage: https://www.reuters.com/technology/artificial-intelligence/big-tech-faces-heat-chinas-deepseek-sows-doubts-billion-dollar-spending-2025-01-27/
  - Context and skepticism: https://www.reuters.com/technology/artificial-intelligence/what-is-deepseek-why-is-it-disrupting-ai-sector-2025-01-27/
  - Follow-ups on impact: https://www.reuters.com/technology/artificial-intelligence/deepseek-gives-chinas-chipmakers-leg-up-race-cheaper-ai-2025-02-13/
  - “Four ways DeepSeek could change everything”: https://www.reuters.com/technology/artificial-intelligence/four-ways-deepseek-could-change-everything-2025-02-12/
- AP News on DeepSeek cost and energy implications: https://apnews.com/article/00c594310b22afbf150559d08b43d3a5
- Analysis papers on true costs and data economics:
  - “The rising costs of training frontier AI models” (2024): https://arxiv.org/abs/2405.21015  
  - “Position: The Most Expensive Part of an LLM should be its Training Data” (2025): https://arxiv.org/abs/2504.12427  
  - “Fairshare Data Pricing for LLMs” (2025): https://arxiv.org/abs/2502.00198

## Narratives focused on building a foundational LLM

### Community threads
- Hacker News — “Hello OLMo: A truly open LLM”: https://news.ycombinator.com/item?id=39974374  
  *Takeaways:* “Open” = code + data + training logs + weights. Licensing and provenance drive reproducibility.
- Reddit r/MachineLearning — “How do I go from novice to building …”: https://www.reddit.com/r/MachineLearning/comments/18ghvax/discussion_how_do_i_go_from_being_a_novice_to/  
  *Takeaways:* Master the full loop: data → tokenization → small-scale pretraining → eval. Start small and reproducible.

### Build diaries and walkthroughs
- DEV.to — “Building a Homegrown LLM with Python: Training on Hacker News Data”: https://dev.to/daviducolo/building-a-homegrown-llm-with-python-training-on-hacker-news-data-10ai  
  *Takeaways:* Crawl/clean → tokenize → pretrain a small Transformer → deploy API. Highlights overfitting checks and hardware limits.

### Training pitfalls to avoid
- Reddit — “Evidence that training models on AI-created data degrades performance (model collapse)”: https://www.reddit.com/r/singularity/comments/1eb7yru/evidence_that_training_models_on_aicreated_data/  
  *Takeaways:* Track provenance; filter synthetic outputs; refresh with high-quality human text to avoid degradation.
