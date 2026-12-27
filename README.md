# pos-tech-challenge-fase2

Pipeline MLOps reproduzível para predição de propensão de compra em e-commerce com **Scikit-Learn**, **DVC**, **MLflow** (Tracking e Model Registry), **Poetry** e **Docker**.

---

## Contexto e Objetivo

Uma empresa de e-commerce precisa identificar, em tempo hábil, quais sessões de navegação têm maior probabilidade de resultar em compra (`Revenue`). O foco deste projeto é a **Engenharia de Machine Learning** — garantindo reprodutibilidade, rastreabilidade de dados e experimentos, código limpo e portabilidade via containers.

* **Dataset:** [Online Shoppers Purchasing Intention Dataset (UCI)](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) — 12.330 sessões de usuários com métricas de navegação, origem de tráfego e sazonalidade.
* **Problema:** Classificação binária supervisionada (`Revenue`: `0` = sem compra, `1` = compra realizada).

---

## Arquitetura do Pipeline

```text
[data/raw/*.csv (.dvc)] 
        │
        ▼  (Stage 1: preprocess)
[src/propensity/data/preprocess.py] ──► data/processed/{train,test}.csv
        │
        ▼  (Stage 2: train)
[src/propensity/models/train.py]    ──► MLflow Tracking (Métricas & Parâmetros)
        │
        ▼  (Condicional: F1 >= threshold)
[MLflow Model Registry]             ──► Alias: @champion
```

## 🚀 Como Configurar (Setup)

## Pré-requisitos

- Python 3.11 ou 3.12 para executar a aplicação e os testes localmente.
- Docker composer.

## 1. Obter o projeto

```bash
git clone https://github.com/GreyCosSil/pos-tech-challenge-fase2.git
cd pos-tech-challenge-fase2
```

## 2. Configurar as variáveis de ambiente

Crie o arquivo local `.env` a partir do exemplo:

```bash
cp .env.example .env
```

No PowerShell:

```powershell
Copy-Item .env.example .env
```