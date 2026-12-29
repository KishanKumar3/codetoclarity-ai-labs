-- Parameter $1: Target dense embedding vector (vector(1536))
-- Parameter $2: Natural-language / syntax query sanitized via websearch_to_tsquery
-- Parameter $3: Candidate depth per branch (e.g. 50)
-- Parameter $4: Final Top-K context chunks returned to LLM (e.g. 5)

WITH dense_candidates AS (
    SELECT
        id,
        ROW_NUMBER() OVER (ORDER BY embedding <=> $1) AS rank_dense
    FROM codetoclarity_document_chunks
    ORDER BY embedding <=> $1
    LIMIT $3
),
sparse_candidates AS (
    SELECT
        id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(
                tsv_content,
                CASE
                    WHEN plainto_tsquery('english', $2)::text = '' THEN ''::tsquery
                    ELSE replace(plainto_tsquery('english', $2)::text, ' & ', ' | ')::tsquery
                END
            ) DESC
        ) AS rank_sparse
    FROM codetoclarity_document_chunks
    WHERE tsv_content @@ (
        CASE
            WHEN plainto_tsquery('english', $2)::text = '' THEN ''::tsquery
            ELSE replace(plainto_tsquery('english', $2)::text, ' & ', ' | ')::tsquery
        END
    )
    ORDER BY ts_rank_cd(
        tsv_content,
        CASE
            WHEN plainto_tsquery('english', $2)::text = '' THEN ''::tsquery
            ELSE replace(plainto_tsquery('english', $2)::text, ' & ', ' | ')::tsquery
        END
    ) DESC
    LIMIT $3
),
fused_rankings AS (
    SELECT
        coalesce(d.id, s.id) AS id,
        coalesce(1.0 / (60.0 + d.rank_dense), 0.0) +
        coalesce(1.0 / (60.0 + s.rank_sparse), 0.0) AS rrf_score,
        d.rank_dense,
        s.rank_sparse
    FROM dense_candidates d
    FULL OUTER JOIN sparse_candidates s ON d.id = s.id
)
SELECT
    c.id,
    c.document_id,
    c.title,
    c.content,
    c.metadata,
    f.rrf_score,
    f.rank_dense,
    f.rank_sparse
FROM fused_rankings f
JOIN codetoclarity_document_chunks c ON f.id = c.id
ORDER BY f.rrf_score DESC
LIMIT $4;
