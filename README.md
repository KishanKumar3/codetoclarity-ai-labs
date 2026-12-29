# CodeToClarity AI Labs

Runnable companion repositories, vector/RAG labs, and evaluation suites for CodeToClarity Artificial Intelligence articles (`https://www.codetoclarity.in`).

## Labs Index

| ID | Topic | Subfolder | Live Article |
| :--- | :--- | :--- | :--- |
| 081 | Hybrid Search in Production RAG: `pgvector`, BM25 & RRF Fusion | [`081-hybrid-search-pgvector-bm25`](./081-hybrid-search-pgvector-bm25) | [Read Guide](https://www.codetoclarity.in/read/hybrid-search-pgvector-bm25-reciprocal-rank-fusion) |

## Running Locally

```bash
cd <subfolder>
docker compose up -d --wait
dotnet test -c Release
```
