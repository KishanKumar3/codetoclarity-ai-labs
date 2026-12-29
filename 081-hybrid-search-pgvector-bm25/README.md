# Companion Code: Hybrid Search in Production RAG (pgvector, BM25 & RRF)

Runnable PostgreSQL 17 (`pgvector` + `GIN tsvector`) and ASP.NET Core 9 (`Npgsql`) implementation for [Hybrid Search in Production RAG: pgvector, BM25 & RRF Fusion](https://www.codetoclarity.in/read/hybrid-search-pgvector-bm25-reciprocal-rank-fusion).

## Concept-to-File Map

| Article Section | Implementation | Verification |
| :--- | :--- | :--- |
| Schema, HNSW (`m=16, ef=128`) & GIN `tsvector` | [`01-schema-and-indexes.sql`](sql/init/01-schema-and-indexes.sql) | `Schema_CreatesPgvectorExtension_HnswAndGinIndexes` |
| Linear Min-Max Failure vs RRF (`k=60`) | [`FusionAlgorithms.cs`](src/CodeToClarity.EnterpriseRAG/Domain/FusionAlgorithms.cs) | `ReciprocalRankFusion_MatchesWalkthroughMathematics` |
| Single-Query CTE (`FULL OUTER JOIN` + `websearch_to_tsquery`) | [`02-hybrid-rrf-query.sql`](sql/02-hybrid-rrf-query.sql) & [`CodeToClarityHybridSearchService.cs`](src/CodeToClarity.EnterpriseRAG/Infrastructure/CodeToClarityHybridSearchService.cs) | Integration tests + `--explain` |
| ASP.NET Core 9 DI (`UseVector()`) & Minimal API | [`Program.cs`](src/CodeToClarity.EnterpriseRAG.Api/Program.cs) | Builds cleanly (`net9.0`) |
| Retrieval Archetype Eval (Conceptual, Alphanumeric, Mixed) | [`Program.cs`](src/CodeToClarity.EnterpriseRAG.Cli/Program.cs) | `--eval` CLI runner |

## Prerequisites

- .NET 9.0 SDK or later
- Docker & Docker Compose (`pgvector/pgvector:pg17`)

## Verify & Run

```bash
docker compose up -d --wait
dotnet build -c Release
dotnet test -c Release
dotnet run --project src/CodeToClarity.EnterpriseRAG.Cli -c Release -- --explain
dotnet run --project src/CodeToClarity.EnterpriseRAG.Cli -c Release -- --eval
```
