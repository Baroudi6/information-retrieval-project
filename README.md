# Information Retrieval System for arXiv Research Papers

## Overview

This project implements an Information Retrieval (IR) system for searching research papers from arXiv.

The system combines sparse and dense retrieval techniques to retrieve relevant papers and applies ranking methods to improve search results.

It also includes a machine-learning-based ranking approach and a graphical user interface for interacting with the system.

## Features

- **BM25 Retrieval:** Keyword-based document retrieval.
- **Dense Retrieval:** Semantic search using sentence embeddings.
- **Hybrid Retrieval:** Combines BM25 and dense retrieval.
- **Ranking and Reranking:** Improves the ordering of retrieved documents.
- **Learned Ranking:** Uses machine learning, including Naive Bayes, to rank retrieved documents.
- **Evaluation:** Compares ranking approaches using information retrieval metrics.
- **GUI:** Provides a user-friendly search interface.
- **Docker Support:** Allows the application to run in a containerized environment.

## Project Structure

```text
information-retrieval/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── evaluation/
│
├── models/
│
├── src/
│   ├── corpus/
│   ├── retrieval/
│   ├── ranking/
│   ├── evaluation/
│   └── gui/
│
├── tests/
│
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
└── requirements.txt
```

## Technologies

- Python
- BM25
- Sentence Transformers
- Scikit-learn
- NumPy and Pandas
- Gradio
- Docker and Docker Compose

## Installation

Clone the repository:

```bash
git clone https://github.com/Baroudi6/information-retrieval.git
cd information-retrieval
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running with Docker

Make sure Docker Desktop is running.

Build and start the application:

```bash
docker compose up --build
```

Open the application in your browser:

```text
http://localhost:7860
```

To stop the application:

```bash
docker compose down
```

## Evaluation

The project evaluates retrieval and ranking performance using information retrieval metrics, including nDCG@10.

The Phase 2 evaluation compares the original hybrid fusion ranking with a learned Naive Bayes ranking approach.

| Ranking Method | nDCG@10 |
|---|---:|
| Original Fusion | 0.9163 |
| Naive Bayes | 0.9033 |

The results show that the learned ranking approach performs competitively, although the original fusion method achieves a higher overall nDCG@10.

## Team

**Information Retrieval Project**

Prince Sumaya University for Technology (PSUT)


## AI assistance

AI assistance used during development is documented in [`ai-logs/`](ai-logs/).


## Authors
- Omar Baroudi
- Abdelrahman Alqurneh
