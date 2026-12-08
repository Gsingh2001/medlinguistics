# MedLinguistics

**AI that turns hernia patients' own words into a clinically useful quality-of-life report.**

MedLinguistics is a research prototype for **Abdominal Wall Hernia (AWH)** care. Patients describe, in free text, how
their hernia affects their body, mind, relationships and work. An NLP pipeline turns those narratives into a structured
**Quality of Life (QoL) report** for the surgical team: which life domains are affected, the patient's own key sentences
as evidence, emotional tone, possible mental-health signals, reported surgical risk factors and what the patient wants
from treatment.

> **Status:** working prototype for demonstration and research. Not a medical device and not medical advice.
> The models were trained and evaluated on **synthetic** narratives. This repository holds the project description
> only; the source code is kept private.

**Live demo (analysis pipeline):** https://huggingface.co/spaces/gsingh07/medlinguist
· **Model:** https://huggingface.co/gsingh07/medlinguist-pubmedbert-qol
· **Synthetic dataset:** https://huggingface.co/datasets/gsingh07/medlinguist-synthetic-qol

---

## Contents
1. [The problem](#1-the-problem)
2. [What MedLinguistics does](#2-what-medlinguistics-does)
3. [System architecture](#3-system-architecture)
4. [The patient questionnaire](#4-the-patient-questionnaire)
5. [The analysis pipeline](#5-the-analysis-pipeline)
6. [The QoL report](#6-the-qol-report)
7. [Web application](#7-web-application)
8. [Models and data](#8-models-and-data)
9. [Evaluation](#9-evaluation)
10. [Safety, privacy and limitations](#10-safety-privacy-and-limitations)
11. [Tech stack](#11-tech-stack)
12. [Roadmap](#12-roadmap)

---

## 1. The problem

Abdominal wall hernias are common, often recur after repair, and can badly affect quality of life. Qualitative
research on AWH (the *York model*) groups the impact into connected **superordinate themes**:

| Superordinate theme | Subordinate themes |
|---|---|
| Symptoms and function | management of pain, freedom of movement, restriction and adaptation |
| Body image | changes to perceptions of self, fears about how others see them |
| Mental health | emotional responses, disruption to previous identity, coping strategies |
| Interpersonal relationships | difficulty connecting socially, changes in sexual relations |
| Employment | return-to-work issues, financial pressure, costs to family |

Standard QoL questionnaires use fixed tick-box scales. They miss much of this, especially the psychological
distress around body image and identity. Patients describe it far better in their own words, but reading and coding
free-text narratives by hand is slow, subjective and does not scale to a busy clinic.

## 2. What MedLinguistics does

1. **Patients** fill in a guided online questionnaire: background, hernia and medical history, medications, then
   open questions about their experience in their own words, and finally their questions and hopes for treatment.
2. On submission, the **analysis pipeline** reads the answers and produces a QoL report in about 20 seconds on a
   laptop GPU.
3. **Doctors** open the report in a portal before the consultation. They see at a glance what matters to this
   patient, backed by the patient's own quotes, which supports shared decision-making.

For demonstration, the patient also sees the report right after submitting. In clinical use it would go only to the
care team.

## 3. System architecture

```mermaid
flowchart TD
    P[Patient] -->|questionnaire| W[Next.js web app]
    W -->|save answers| DB[(Database)]
    W -->|POST /analyze| A[Analysis API - FastAPI]
    subgraph A2[Analysis pipeline]
        C[Clean and organise<br/>sentences tagged by question] --> R[Smart Information Finder<br/>hybrid RAG: bge-small + BM25]
        C --> T[Theme classifier<br/>fine-tuned PubMedBERT]
        C --> S[Sentiment and emotions<br/>RoBERTa]
        C --> Z[Mental-health signals<br/>zero-shot DeBERTa-v3 NLI]
        R --> L[Grounded summary<br/>Qwen2.5-1.5B + support check]
        T & S & Z & L --> B[Build report JSON]
    end
    A --- A2
    B -->|report| W
    W -->|save report| DB
    D[Doctor] -->|portal| W
```

| Layer | What it is |
|---|---|
| Web app | Next.js 15 / React 19 with Material UI: patient questionnaire, "My report" page, doctor portal with a patient list and report viewer, JWT sessions |
| Analysis API | Python FastAPI service, `POST /analyze`: questionnaire JSON in, report JSON out. Every model loads once at start-up, and reports run one at a time on a shared GPU or CPU |
| Hugging Face Space | The same pipeline in a Gradio demo (Ask, Classify, Agent report, Patient report, Evaluation tabs) with the `/analyze` endpoint |

## 4. The patient questionnaire

A six-step form, designed to be friendly to patients:

1. **About you:** age, gender, ethnicity, marital status, occupation, current, lowest and highest weight, weight trend.
2. **Hernia history:** each previous repair (year, hospital, type, mesh, wound breakdown, healing time) and other major operations.
3. **Health and medications:** 17 yes / no / don't-know items (diabetes, smoking, previous wound infection, stoma,
   immunosuppression, …) with optional details, plus a list of regular medications.
4. **Your experience:** which life areas are affected (tick boxes), then 14 open questions in five groups:
   symptoms and daily life, body image, mental health, relationships, work and finances.
5. **Your questions:** what the patient wants to ask the surgeon, what they hope treatment achieves, what matters most.
6. **Review:** a summary of every answer with edit links, then submit.

The answers are sent as one JSON document (`Metadata` and `Narratives`), which is the pipeline's input contract.

## 5. The analysis pipeline

| Step | Method | Output |
|---|---|---|
| 1. Clean and organise | Strip artefacts such as citation markers, split each answer into sentences and tag each with its question and theme | Clean sentences with provenance |
| 2. Theme classification | **PubMedBERT fine-tuned** for 5-label multi-label QoL classification, run on each answer; a theme's confidence is its maximum over answers | Confidence per theme, plus the detected themes (≥ 0.5) |
| 3. Smart Information Finder (RAG) | For each theme, a hybrid ranking of the patient's own sentences: `bge-small-en-v1.5` dense similarity (0.6) + BM25 (0.25) + a prior for sentences answering that theme's questions | The 3 most relevant patient quotes per theme |
| 4. Sentiment and emotion | `twitter-roberta-base-sentiment-latest` and `twitter-roberta-base-emotion`, averaged over sentences | Overall sentiment, sentiment mix, anger/sadness/optimism/joy, the most negative statements |
| 5. Mental-health signals | Zero-shot NLI (`deberta-v3-base-zeroshot-v2.0`) over every sentence against 10 hypotheses: low mood, anxiety, hopelessness, frustration, embarrassment, social withdrawal, feeling overwhelmed, loss of identity, fear of surgery or recurrence, financial stress | Signals ≥ 0.5, each with the exact sentence that triggered it |
| 6. Grounded summary | **Qwen2.5-1.5B-Instruct** (GGUF, llama.cpp) writes 1–3 sentences per theme from the *full answers* that contain the retrieved quotes, with the patient's pronouns. A lexical support check (stemmed content-word overlap ≥ 0.6) **removes any generated sentence the patient's words do not support**, and the section falls back to direct quotes if nothing passes | A five-section QoL summary |
| 7. Risk factors and priorities | Rule-based restatement of answers: smoking, diabetes, previous wound infection or breakdown, number of repairs (recurrence), large weight change, immunosuppression, stoma | A list of reported surgical risk factors; the patient's questions, hopes and priorities |

Design choices:
- **Evidence over assertion.** Every theme and every mental-health signal shows the patient's own sentence, so
  clinicians can check the model rather than trust it.
- **Grounding over fluency.** A small local LLM can hallucinate, so its output is filtered against the source text.
  During development this caught real errors, for example a summary claiming a patient had "reduced her feelings",
  when the sentence was about her fitness.
- **Disagreement is information.** The report flags when the patient ticked an area the narrative barely mentions, or
  described an area they did not tick.
- **Runs locally.** Every model is open and runs on a laptop (RTX 3050: about 20–25 s per report, most of it the
  LLM). No patient text is sent to a third-party AI API.

## 6. The QoL report

One report view, shared by the patient page and the doctor portal, with a print / save-as-PDF layout:

- **Header:** patient, age, gender, occupation, generation time.
- **At a glance:** themes detected, overall sentiment, strongest emotion, number of mental-health signals.
- **Clinical snapshot:** reported surgical risk factors, and *what matters to the patient* (questions, hopes, priorities).
- **QoL themes:** a confidence bar per theme, "detected" and "patient ticked" chips, mismatch warnings, and the
  patient's top quotes with the question each one answered.
- **Mental-health signals:** score and evidence sentence for each; signals below the threshold are listed as well.
- **Sentiment and emotions:** an emotion donut chart, the sentiment mix and the most negative statements.
- **QoL summary:** the grounded five-section summary.
- **Word cloud** of the patient's own vocabulary.
- **Medical background:** areas affected, a previous-repairs table, medical history (yes answers highlighted), medications.
- **Full answers** (expandable), the models used, analysis time and a disclaimer.

Example (synthetic patient, abridged):

```text
Themes:    Mental health 99% · Employment & financial 98% · Symptoms & function 97% · Body image 96%
           Relationships 40% (patient ticked it, but the answers say little about it)
Signals:   Financial stress 100%  "I simply cannot afford not earning money."
           Low mood 98%           "I have feelings of low mood but have never been diagnosed..."
           Embarrassment 98%      "I cringe that I have to do so and feel 'Here we go again...'"
Emotions:  anger 34% · sadness 27% · optimism 23% · joy 16%   (overall: neutral)
Risk:      current smoker · previous wound infection · 2 previous repairs (recurrent) · wound breakdown
Matters:   "To have this monstrosity gone!"
```

## 7. Web application

| Area | Features |
|---|---|
| Landing page | Problem statement, the York model, pipeline diagram, capabilities, team, testimonials |
| Patient | Six-step questionnaire with a sample-answers button for demos, a progress screen during analysis, the "My report" page |
| Doctor | Patient list showing who has a report, report viewer, aggregate dashboard (average theme confidence, emotions and words across patients) |
| Assistant | An AI research chatbot for exploring patient data |
| API routes | Form submit (save, analyse, store the report), the patient's own report, report by patient ID (doctors only, or the patient), patient list (doctors only, without credentials), dashboard aggregates |

Hardening done during development:
- The patient list no longer sends passwords to the browser, and needs a doctor token.
- The report-by-ID endpoint checks the role (a doctor, or the patient themselves).
- Tokens and full health answers are no longer written to server logs.
- Report text is rendered as React nodes rather than raw HTML, which prevents script injection through patient text.
- Analysis-service errors reach the user clearly: no retries on bad input, and a 5-minute timeout.

The current prototype runs in a **testing mode** (log in with a name only, local JSON storage) so it is easy to demo.
Production would restore password + OTP login and a managed database.

## 8. Models and data

| Model | Role | Source |
|---|---|---|
| PubMedBERT (`BiomedNLP-PubMedBERT-base-uncased-abstract`), fine-tuned | 5-theme multi-label QoL classifier | [gsingh07/medlinguist-pubmedbert-qol](https://huggingface.co/gsingh07/medlinguist-pubmedbert-qol) |
| `BAAI/bge-small-en-v1.5` | Dense retrieval embeddings | Hugging Face |
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | Sentiment | Hugging Face |
| `cardiffnlp/twitter-roberta-base-emotion` | Emotions | Hugging Face |
| `MoritzLaurer/deberta-v3-base-zeroshot-v2.0` | Zero-shot mental-health signals | Hugging Face |
| `Qwen2.5-1.5B-Instruct` (Q4_K_M GGUF) | Grounded summaries, agent | Hugging Face, run with llama.cpp |

**Data.** The classifier and retrieval components were built on **750 synthetic hernia QoL narratives** (729 kept
after persona-consistency checks, length checks and de-duplication), generated from seeded persona specs across the five
themes, plus gold question/answer pairs for retrieval evaluation. No real patient data is used for training or published.
See the [dataset card](https://huggingface.co/datasets/gsingh07/medlinguist-synthetic-qol).

## 9. Evaluation

Measured by the project's evaluation harness on held-out **synthetic** data (CPU unless stated):

**Theme classification** (multi-label, 149 held-out narratives)

| Model | Macro-F1 | Micro-F1 |
|---|---|---|
| TF-IDF + logistic regression (baseline) | 0.911 | 0.914 |
| **PubMedBERT, fine-tuned** | **0.963** | **0.963** |

**Retrieval** (60 test questions, corpus of 580 narratives)

| Retriever | Recall@1 | Recall@5 | MRR@10 | p50 latency |
|---|---|---|---|---|
| BM25 | 0.300 | 0.517 | 0.402 | 4.5 ms |
| **bge-small + FAISS** | **0.467** | **0.700** | **0.566** | 17.8 ms |

**Grounded question answering** (Qwen2.5-1.5B, 60 in-scope + 30 out-of-scope questions)

| Metric | Value |
|---|---|
| Answer rate, in-scope | 91.7% |
| Refusal rate, out-of-scope | 90.0% |
| Faithfulness, LLM judge (Qwen2.5-7B) | 71.5% |
| Faithfulness, lexical | 48.6% |
| End-to-end latency p50 / p95 | 4.0 s / 6.3 s |

**Tool-calling agent** (15 tasks): 100% valid JSON actions, 100% correct first tool, 93.3% task completion.

**Per-patient report** (one questionnaire): about 20–25 s on an RTX 3050 laptop GPU (themes 0.7 s, retrieval 0.2 s,
sentiment 0.3 s, zero-shot 2.6 s, LLM summary about 20 s); 1–3 min on the free 2-vCPU Hugging Face Space.

## 10. Safety, privacy and limitations

- **Not a diagnostic tool.** Mental-health signals are prompts for a conversation, not diagnoses; risk factors are
  restated from the patient's answers, not a validated risk score.
- **Synthetic training data.** The scores above come from synthetic narratives. Before any clinical use, the models
  need validation on real, consented, ethically approved data, and the thresholds need calibration.
- **Small-LLM summaries** can still paraphrase loosely; the support filter removes unsupported sentences but can't
  judge nuance. The source quotes are always shown next to them.
- **Privacy.** Every model runs locally or on infrastructure you control; no third-party AI API sees patient text.
  The public demo Space must only be used with synthetic or anonymised text.
- **Prototype security.** The demo build uses a no-password testing login and local file storage. These must be
  replaced (authentication with OTP, role-based access, an encrypted managed database, audit logging) before
  real patients use the system.
- **Language and domain.** English only; tuned to abdominal wall hernia.

## 11. Tech stack

**Frontend / app:** Next.js 15, React 19, Material UI 7, Recharts, wordcloud2, JWT
**Analysis:** Python 3.10, FastAPI, PyTorch, Hugging Face Transformers, sentence-transformers, FAISS, rank-bm25,
llama-cpp-python, scikit-learn
**Demo hosting:** Hugging Face Spaces (Gradio + FastAPI)

## 12. Roadmap

- [ ] Asynchronous report jobs, so slow CPU hosting does not hit request timeouts
- [ ] Restore production authentication (password + OTP), role-based access and a managed database
- [ ] Validate on real, consented AWH narratives with clinical co-design; calibrate thresholds
- [ ] Track a patient's QoL over time (before and after surgery)
- [ ] Clinician feedback on themes and signals, used for active learning
- [ ] Map outputs to validated instruments (for example the Hernia-Related Quality of Life Survey)
- [ ] Multilingual questionnaires

---

*MedLinguistics: listening to patients at scale.* This repository documents the project; the implementation is
maintained privately.
