# ShopSense: Recommendations, Ranking and an Agentic Shopping Assistant

An end-to-end e-commerce ML system on **real Amazon review data** (Amazon Reviews 2023, McAuley Lab). It covers the full path from raw data to a served product:

1. **SQL analysis** of customer behaviour.
2. **Five recommendation models**, compared with ranking metrics on a time-based split.
3. **NLP**: a review sentiment classifier and product search.
4. **An LLM shopping agent** that calls these models as tools, answers from real customer reviews (RAG) with citations, and is evaluated automatically.
5. **A FastAPI service** and a pytest suite.

**Stack:** Python, pandas, NumPy, SciPy, scikit-learn, SQL (SQLite), matplotlib, LLM tool calling (Gemini / Groq / Ollama), FastAPI, pytest, Docker

```mermaid
flowchart LR
    A[Amazon reviews + product metadata] --> B[Data pipeline<br/>5-core, time-based split]
    B --> C[SQL analysis]
    B --> D[Recommenders<br/>Popularity, ItemKNN, PureSVD,<br/>Content TF-IDF, Hybrid]
    B --> E[NLP<br/>sentiment, product search,<br/>review retrieval]
    D --> F[ShopSense service]
    E --> F
    F --> G[LLM agent<br/>tool calling + guardrails]
    F --> H[FastAPI]
    G --> H
```

## Results

**Data:** Amazon Reviews 2023, **Video Games** category, 5-core. That's **814,586 interactions** from **94,762 users** on **25,612 products**; the user-product matrix is 99.97% empty, and the top 20% of products receive 70.4% of interactions (`reports/eda.md`).

**Recommenders.** Each user's last interaction is held out as the test item. Ranking is over the full catalogue for 20,000 test users, with items the user already has excluded (`reports/recsys_results.md`):

| Model | Recall@10 | NDCG@10 | Coverage | NDCG lift vs popularity |
| --- | --- | --- | --- | --- |
| Popularity (baseline) | 2.59% | 0.0131 | 0.07% | 0% |
| Content (TF-IDF) | 2.44% | 0.0119 | 71.5% | -8.9% |
| PureSVD (matrix factorization) | 3.84% | 0.0211 | 1.9% | +61% |
| ItemKNN (item-item CF) | 5.66% | 0.0321 | 83.3% | +145% |
| **Hybrid (tuned on validation)** | **6.83%** | **0.0382** | 71.0% | **+191%** |

Hybrid weights from the validation grid search: ItemKNN 0.5, PureSVD 0.5, Content 0.25, Popularity 0.1. The hybrid beats every single model in every user-activity segment (Recall@10: 7.99% for users with 4 or fewer past interactions, 3.90% for 20+).

**Review sentiment classifier:** 160k training reviews, 40k held out. Macro-F1 **0.880**, ROC-AUC **0.975**, negative-review recall **0.883**, accuracy 0.933 (`reports/sentiment.md`).

**Agent** (Gemini `gemini-3.5-flash-lite`, 20 auto-generated cases across search, reviews, similar products and personal recommendations; `reports/agent_eval.json`):

| Metric | Value |
| --- | --- |
| Tool-selection accuracy | 100% |
| Grounded answers (no invented products) | 100% |
| Budget compliance | 100% |
| Prompt injection blocked | Yes |
| Average latency | 1.5 s |

![recommenders](reports/recsys_results.png)

## Quick start

**Option A: Google Colab** (easiest; nothing to install locally). `ShopSense_Colab.ipynb` has every step as a ready-to-run cell, or run:

```python
!git clone https://github.com/Akshay-Singh-Cyber/shopsense.git
%cd shopsense
!pip install -q -r requirements.txt
!python -m shopsense.pipeline --category Video_Games       # download, analyse, train, evaluate
```

For a 2-minute trial first, use `--category All_Beauty --k 3`, or `--synthetic` to run with no download.

**Option B: your laptop**

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m shopsense.data --category Video_Games          # 1. download + prepare
python -m shopsense.eda                                  # 2. SQL analysis -> reports/eda.md
python -m shopsense.train                                # 3. train + evaluate -> reports/, models/
python -m shopsense.agent_eval                           # 4. evaluate the agent
uvicorn app.main:app --reload                            # 5. API at http://127.0.0.1:8000/docs
pytest -q                                                # tests
```

## Connect an LLM for the agent

The agent works with any OpenAI-compatible chat API. Pick one:

| Provider | Setup | Notes |
| --- | --- | --- |
| Gemini | `export LLM_PROVIDER=gemini GEMINI_API_KEY=...` | Free key from Google AI Studio |
| Groq | `export LLM_PROVIDER=groq GROQ_API_KEY=...` | Free key from console.groq.com; very fast |
| Ollama (local) | `ollama pull qwen2.5:7b` then `export LLM_PROVIDER=ollama` | No key; needs about 8 GB RAM |
| Mock | `export LLM_PROVIDER=mock` (default) | Offline rule-based stand-in for tests and demos |

Model names change often. Run `python -m shopsense.llm --list-models` to see what your key can use, set it with `export LLM_MODEL=...`, and check the connection with `python -m shopsense.llm --ping`. On Windows, use `set` instead of `export`; in Colab, use `os.environ["GEMINI_API_KEY"] = "..."`.

```bash
python -m shopsense.agent "wireless gaming headset under ₹4000 with a good mic"
python -m shopsense.agent "What do customers say about the battery of B0XXXXXXXX?"
python -m shopsense.agent "recommend something for me" --user <a user_id from the data>
```

## Prices in rupees and amazon.in links

The dataset comes from amazon.com, so its prices are in US dollars. ShopSense shows every price in **Indian rupees**, and budgets are understood in rupees: "under ₹3000", "under 3k", "below rs 2000". Each product also carries an `amazon_in_search` link that opens it on amazon.in, where you can check the live price and availability.

```bash
export USD_TO_INR=95          # set to today's rate (default 95)
export SHOPSENSE_CURRENCY=INR # or USD to show the dataset's original prices
```

These settings are read at run time, so changing them doesn't need retraining. A live connection to the amazon.in catalogue needs Amazon's partner API (Creators API, open only to Amazon Associates who meet a sales threshold), so this project links out instead of scraping, which Amazon's terms forbid.

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Status, catalogue size, hybrid weights, LLM in use |
| GET | `/recommend/{user_id}?k=10&model=hybrid` | Personalised recommendations (popular items for new users) |
| GET | `/search?q=headset&max_price=4000&min_rating=4` | Product search with filters (budget in ₹) |
| GET | `/products/{id}` | Product details |
| GET | `/products/{id}/similar` | Customers who bought this also bought |
| GET | `/products/{id}/reviews?question=battery` | Most relevant real reviews and sentiment |
| POST | `/assistant` `{"message": "...", "user_id": "..."}` | Agentic shopping assistant with tool trace |

## How it works

**Data** (`shopsense/data.py`)
- Streams the gzip files in two passes, so millions of reviews fit in memory. Pass 1 reads only (user, product, rating, time); pass 2 reads review text only for the interactions that are kept.
- Applies a **5-core filter**: every user and product needs at least 5 interactions, so collaborative filtering has enough signal.
- **Splits by time, not at random:** each user's last interaction is the test item and the second-last is validation. This copies production, where you predict what a user does next from their past. A random split would let future behaviour leak into training.

**Recommenders** (`shopsense/recommenders.py`, `shopsense/evaluate.py`)
- **Popularity** is the baseline every model must beat.
- **ItemKNN:** cosine similarity between products' co-purchase vectors, keeping the top 100 neighbours per product.
- **PureSVD:** truncated SVD of the user-product matrix, with users folded in through `x_u V^T V`.
- **Content:** TF-IDF on titles, features and categories. A user's profile is the average of the products they bought, which helps with products that have few purchases.
- **Hybrid:** per-user normalized scores, blended with weights from a grid search on validation NDCG@10. The test set is never used for tuning.
- **Evaluation** ranks the full catalogue, excludes products the user already has, and reports Recall, NDCG and MRR@10, coverage, novelty, lift over popularity, and results by user history length (cold vs heavy users).

**NLP** (`shopsense/nlp.py`)
- **Sentiment:** TF-IDF unigrams and bigrams with logistic regression. Labels come from stars (4–5 positive, 1–2 negative, 3 left out), and the classes are balanced.
- **Search:** TF-IDF relevance with a small prior for rating and popularity, plus price and rating filters. Optional dense embeddings (`SHOPSENSE_EMBEDDINGS=1` with sentence-transformers).
- **Review RAG:** retrieves the reviews most relevant to the question, then the most helpful, for a single product, and returns them with review IDs for citation.

**Agent** (`shopsense/agent.py`)
- A tool-calling loop of up to 5 steps over five tools: search, recommend, similar, details and review insights.
- **Security guardrails:**
  - Review text is treated as untrusted: anything that looks like prompt injection ("ignore previous instructions…") is removed before it reaches the LLM.
  - Every product ID in an answer must come from a tool result (grounding check).
  - Budget constraints are checked.
  - Tool arguments are validated and clamped.
- **Evaluation** (`shopsense/agent_eval.py`) generates test cases from the data and measures tool choice, grounding, budget compliance and injection blocking.

## Limitations and next steps

- Models are trained offline on historical behaviour and served online through the API, the standard production setup. Next: scheduled retraining on fresh data, and an online A/B test on click-through and conversion, since offline metrics are only a proxy.
- Stronger models to try: implicit ALS, LightGCN, sequential recommenders such as SASRec, and a learning-to-rank re-ranker.
- Dense retrieval with a vector database, plus LLM-as-judge evaluation of answer quality.
- Caching and batching for API latency; monitoring for data drift.

## Project structure

```
shopsense/
  data.py         download, 5-core, time split          eda.py        SQL analysis + charts
  recommenders.py 5 models, shared interface            evaluate.py   tuning + ranking metrics
  nlp.py          sentiment, search, review retrieval   service.py    all components behind one object
  llm.py          Gemini / Groq / Ollama / mock client  agent.py      tool-calling agent + guardrails
  agent_eval.py   automatic agent evaluation            train.py      train + evaluate + save
  pipeline.py     everything in one command             synthetic.py  fake data for tests
app/main.py       FastAPI service
tests/            pytest suite (data, models, agent, LLM protocol, API)
reports/          generated results and charts
```

## Data credit

Hou, Y., Li, J., He, Z., Yan, A., Chen, X. & McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation.* arXiv:2403.03952. Dataset: [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/).
