# Toktam Khatibi

**Health data scientist and clinical AI researcher.** I build and evaluate machine learning for health data — national registries, clinical records, medical images and clinical text — with a focus on whether a model is safe, fair and useful where it will be used, not only accurate on a benchmark.

Working on clinical prediction and clinical retrieval systems taught me that benchmark scores are not enough. In practice, what decides whether a model can be trusted is how it behaves at each site and for each patient group, how well its risks are calibrated, whether its answers are backed by evidence, how it fails when it is unsure, and whether someone else can reproduce the result. Most of my recent work is about those questions.

## What I work on

**Health data science and privacy**
- Federated learning across sites that share model updates, never patient records
- Differential privacy, membership-inference testing and synthetic health data
- Fairness and calibration audits at site and subgroup level

**Clinical AI and language models**
- Clinical retrieval-augmented generation (RAG) with citation grounding and abstention
- Evaluation-aware and uncertainty-aware AI systems
- Local and offline deployment, and parameter-efficient fine-tuning of language models

**Medical imaging**
- Multimodal healthcare AI and representation learning
- Image registration and anatomical shape modelling (current research)

**Engineering practice**
- Reproducible workflows: fixed seeds, manifests, tests, containers and documented results

## Selected projects

### [Federated learning across a national birth registry](https://github.com/toktamk/federated-registry-lhs)

Can hospitals and regions learn a shared model without pooling patient records, and does every site benefit? This study treats 55 regional sites of a de-identified national birth registry (1,428,525 births) as a simulated federation for preterm-birth prediction, and evaluates it site by site.

- Federated averaging matched a centrally trained model (AUPRC 0.264 vs 0.266)
- Every small site gained compared with training alone; worst-site AUPRC rose from 0.090 to 0.144
- Federation plus local fine-tuning gave the best result (AUPRC 0.287)
- Also tested: differential privacy (ε = 1–8), membership-inference attacks and onboarding of new sites
- No patient-level data in the repository; aggregate results only

`Python` `PyTorch` `Federated learning` `Opacus` `XGBoost`

### [Offline clinical RAG with evaluation](https://github.com/toktamk/clinical-qa-rag-llm-evaluation-offline-first)

A clinical question-answering system for privacy-sensitive, offline settings. The problem it addresses is not only hallucination but answers that sound convincing while the retrieved evidence is weak. The system retrieves, cites its evidence, and abstains when the evidence does not support an answer.

- Hybrid retrieval: Recall@5 0.691, nDCG@10 0.603
- Citation precision 0.960 and abstention accuracy 0.950

`Python` `RAG` `FAISS` `SentenceTransformers` `FastAPI` `Docker`

### [Evidence-aware clinical AI agents](https://github.com/toktamk/eval-driven-offline-multi-agent-rag)

A local, offline multi-agent design that separates retrieval, evidence verification, uncertainty-aware routing, evaluation and reporting into auditable steps. The aim is transparent, checkable AI support, not autonomous diagnosis.

`Python` `Multi-agent systems` `RAG`

### [Multimodal survival modelling](https://github.com/toktamk/BreastCancerStudy)

Five-year breast cancer risk from clinical and omics data (METABRIC), with calibration, robustness and subgroup fairness checks, because high discrimination alone does not show that risk estimates are reliable for every group. Implementation of [arXiv:2602.21648](https://arxiv.org/abs/2602.21648).

- AUROC 0.967 (95% CI 0.949–0.981), Brier score 0.064
- Subgroup audit by age, oestrogen-receptor status, molecular subtype and menopausal state

`PyTorch` `Survival analysis` `XGBoost` `SHAP` `scikit-learn`

### [Brain MRI representation learning](https://github.com/toktamk/BrainMRIAnalysis)

Patient-level brain tumour type and grade classification, comparing contrastive self-supervised learning, attention-based multiple-instance learning, graph neural networks and ensembles.

`PyTorch` `MONAI` `CNNs` `Transformers` `GNNs`

### [Parameter-efficient fine-tuning for clinical QA](https://github.com/toktamk/clinical-kaggle-peft)

LoRA adaptation of a small instruction-tuned language model (Qwen2.5-0.5B-Instruct) on PubMedQA, compared with a zero-shot baseline, with seed control and checksums.

`Transformers` `PEFT` `LoRA`

## Beyond healthcare

The same evaluation habits — calibration, significance testing, explainability, honest baselines and reproducibility — carry over to other domains:

- [**TerraSight**](https://github.com/toktamk/Terrasight-Eurosat-RGB-vs-Multispectral) — RGB vs multispectral land-cover classification on Sentinel-2 (EuroSAT): band ablation, Grad-CAM, calibration and McNemar tests. Best RGB 97.46% accuracy; best multispectral 95.67%.
- [**Real-world ML system**](https://github.com/toktamk/Real-World-ML-System-End-to-End) — end-to-end prediction of trip demand, duration and price with data validation, leakage-proof temporal splits and a Dockerised FastAPI service. Demand R² 0.925; price R² 0.869.
- [**Evidential reasoning for life-insurance underwriting**](https://github.com/toktamk/PrudentialLifeInsuranceAssessment) — an interpretable evidential reasoning (ER) rule on the Prudential Life Insurance Assessment data, where each risk factor carries a learned weight and reliability, so an underwriter can see what drove each decision. Tests confirm that it reduces to Dempster's rule and to Bayes' rule in the cases where it should. In the reported run, ER reached QWK 0.583 against 0.605 for XGBoost and 0.564 for logistic regression, with every learned weight open to inspection. Also covers robustness to missing data and a referral trade-off for cases sent to a human underwriter.
- [**Spatial water-consumption modelling and anomaly screening**](https://github.com/toktamk/water_consumption_analysis) — a data-readiness case study on neighbourhood-level (LSOA) domestic water use. A leakage-controlled gradient-boosting model did not beat a simple mean baseline (R² −0.12), and the repository reports that negative result instead of tuning it away. Three unsupervised methods (IQR, Local Outlier Factor, Isolation Forest) with consensus voting produced a shortlist of unusual records for investigation, and nothing is claimed beyond what unlabelled, single-period data can support.
- [**Research dashboard**](https://github.com/toktamk/research-dashboard) — interactive dashboard of my projects and publications, live at [toktamkhatibi-publicationsdashboard.streamlit.app](https://toktamkhatibi-publicationsdashboard.streamlit.app/)

## How I work

- Evaluate per site and per subgroup, not only on the pooled average
- Report calibration and uncertainty alongside accuracy
- Prefer systems that abstain or flag uncertainty over systems that guess
- Compare against simple baselines, and report negative results rather than tuning them away
- Keep pipelines deterministic and reproducible: fixed seeds, manifests, tests and containers
- Publish code and aggregate results, never patient-level data

## Links

[Google Scholar](https://scholar.google.com/citations?user=qmy_4oEAAAAJ) · [LinkedIn](https://www.linkedin.com/in/toktamkhatibi77271683/) · [ORCID](https://orcid.org/0000-0001-5824-9798) · [Research dashboard](https://toktamkhatibi-publicationsdashboard.streamlit.app/)
