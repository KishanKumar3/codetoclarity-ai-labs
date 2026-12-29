using System.Data;
using System.Text.Json;
using CodeToClarity.EnterpriseRAG.Domain;
using Npgsql;
using NpgsqlTypes;
using Pgvector;

namespace CodeToClarity.EnterpriseRAG.Infrastructure;

public interface ICodeToClarityHybridSearchService
{
    Task<IReadOnlyList<DocumentChunkResult>> SearchAsync(
        HybridSearchQuery query,
        CancellationToken cancellationToken = default);

    Task<IReadOnlyList<DocumentChunkResult>> SearchDenseOnlyAsync(
        float[] embedding,
        int topK = 5,
        CancellationToken cancellationToken = default);

    Task<IReadOnlyList<DocumentChunkResult>> SearchSparseOnlyAsync(
        string rawText,
        int topK = 5,
        CancellationToken cancellationToken = default);

    Task<ExplainPlanSummary> ExplainHybridQueryAsync(
        HybridSearchQuery query,
        bool disableSeqScan = false,
        CancellationToken cancellationToken = default);
}

public sealed class CodeToClarityHybridSearchService : ICodeToClarityHybridSearchService
{
    public const int ExpectedDimensions = 1536;

    private readonly NpgsqlDataSource _dataSource;

    private const string HybridSearchSql = """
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
            f.rrf_score::double precision,
            f.rank_dense::integer,
            f.rank_sparse::integer
        FROM fused_rankings f
        JOIN codetoclarity_document_chunks c ON f.id = c.id
        ORDER BY f.rrf_score DESC
        LIMIT $4;
        """;

    private const string DenseOnlySql = """
        SELECT
            id,
            document_id,
            title,
            content,
            metadata,
            (1.0 - (embedding <=> $1))::double precision AS score,
            ROW_NUMBER() OVER (ORDER BY embedding <=> $1)::integer AS rank_dense,
            NULL::integer AS rank_sparse
        FROM codetoclarity_document_chunks
        ORDER BY embedding <=> $1
        LIMIT $2;
        """;

    private const string SparseOnlySql = """
        SELECT
            id,
            document_id,
            title,
            content,
            metadata,
            ts_rank_cd(
                tsv_content,
                CASE
                    WHEN plainto_tsquery('english', $1)::text = '' THEN ''::tsquery
                    ELSE replace(plainto_tsquery('english', $1)::text, ' & ', ' | ')::tsquery
                END
            )::double precision AS score,
            NULL::integer AS rank_dense,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(
                    tsv_content,
                    CASE
                        WHEN plainto_tsquery('english', $1)::text = '' THEN ''::tsquery
                        ELSE replace(plainto_tsquery('english', $1)::text, ' & ', ' | ')::tsquery
                    END
                ) DESC
            )::integer AS rank_sparse
        FROM codetoclarity_document_chunks
        WHERE tsv_content @@ (
            CASE
                WHEN plainto_tsquery('english', $1)::text = '' THEN ''::tsquery
                ELSE replace(plainto_tsquery('english', $1)::text, ' & ', ' | ')::tsquery
            END
        )
        ORDER BY score DESC
        LIMIT $2;
        """;

    public CodeToClarityHybridSearchService(NpgsqlDataSource dataSource)
    {
        _dataSource = dataSource ?? throw new ArgumentNullException(nameof(dataSource));
    }

    public async Task<IReadOnlyList<DocumentChunkResult>> SearchAsync(
        HybridSearchQuery query,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        ValidateEmbedding(query.Embedding);

        await using var connection = await _dataSource.OpenConnectionAsync(cancellationToken);
        await using var tx = await connection.BeginTransactionAsync(IsolationLevel.ReadCommitted, cancellationToken);

        // Scope ef_search and statement_timeout locally so pooled connections reset cleanly on commit
        await ApplyRuntimeSettingsAsync(connection, tx, query.HnswEfSearch, query.StatementTimeoutMs, false, cancellationToken);

        await using var command = new NpgsqlCommand(HybridSearchSql, connection, tx);
        command.Parameters.Add(CreateVectorParameter(query.Embedding));
        command.Parameters.Add(new NpgsqlParameter { NpgsqlDbType = NpgsqlDbType.Text, Value = query.RawText });
        command.Parameters.Add(new NpgsqlParameter { NpgsqlDbType = NpgsqlDbType.Integer, Value = query.CandidateDepth });
        command.Parameters.Add(new NpgsqlParameter { NpgsqlDbType = NpgsqlDbType.Integer, Value = query.TopK });

        List<DocumentChunkResult> results = await ReadResultsAsync(command, query.TopK, cancellationToken);
        await tx.CommitAsync(cancellationToken);
        return results;
    }

    public async Task<IReadOnlyList<DocumentChunkResult>> SearchDenseOnlyAsync(
        float[] embedding,
        int topK = 5,
        CancellationToken cancellationToken = default)
    {
        ValidateEmbedding(embedding);

        await using var connection = await _dataSource.OpenConnectionAsync(cancellationToken);
        await using var command = new NpgsqlCommand(DenseOnlySql, connection);
        command.Parameters.Add(CreateVectorParameter(embedding));
        command.Parameters.Add(new NpgsqlParameter { NpgsqlDbType = NpgsqlDbType.Integer, Value = topK });

        return await ReadResultsAsync(command, topK, cancellationToken);
    }

    public async Task<IReadOnlyList<DocumentChunkResult>> SearchSparseOnlyAsync(
        string rawText,
        int topK = 5,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(rawText);

        await using var connection = await _dataSource.OpenConnectionAsync(cancellationToken);
        await using var command = new NpgsqlCommand(SparseOnlySql, connection);
        command.Parameters.Add(new NpgsqlParameter { NpgsqlDbType = NpgsqlDbType.Text, Value = rawText });
        command.Parameters.Add(new NpgsqlParameter { NpgsqlDbType = NpgsqlDbType.Integer, Value = topK });

        return await ReadResultsAsync(command, topK, cancellationToken);
    }

    public async Task<ExplainPlanSummary> ExplainHybridQueryAsync(
        HybridSearchQuery query,
        bool disableSeqScan = false,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        ValidateEmbedding(query.Embedding);

        await using var connection = await _dataSource.OpenConnectionAsync(cancellationToken);
        await using var tx = await connection.BeginTransactionAsync(IsolationLevel.ReadCommitted, cancellationToken);

        await ApplyRuntimeSettingsAsync(
            connection,
            tx,
            query.HnswEfSearch,
            query.StatementTimeoutMs,
            disableSeqScan,
            cancellationToken);

        var lines = new List<string>();
        await using (var cmd = new NpgsqlCommand($"EXPLAIN (ANALYZE, BUFFERS)\n{HybridSearchSql}", connection, tx))
        {
            cmd.Parameters.Add(CreateVectorParameter(query.Embedding));
            cmd.Parameters.Add(new NpgsqlParameter { NpgsqlDbType = NpgsqlDbType.Text, Value = query.RawText });
            cmd.Parameters.Add(new NpgsqlParameter { NpgsqlDbType = NpgsqlDbType.Integer, Value = query.CandidateDepth });
            cmd.Parameters.Add(new NpgsqlParameter { NpgsqlDbType = NpgsqlDbType.Integer, Value = query.TopK });

            await using var reader = await cmd.ExecuteReaderAsync(cancellationToken);
            while (await reader.ReadAsync(cancellationToken))
            {
                lines.Add(reader.GetString(0));
            }
        }

        await tx.RollbackAsync(cancellationToken);

        double planningMs = ParsePlanMetric(lines, "Planning Time:");
        double executionMs = ParsePlanMetric(lines, "Execution Time:");
        return new ExplainPlanSummary(query.RawText, planningMs, executionMs, lines);
    }

    private static async Task ApplyRuntimeSettingsAsync(
        NpgsqlConnection connection,
        NpgsqlTransaction tx,
        int hnswEfSearch,
        int statementTimeoutMs,
        bool disableSeqScan,
        CancellationToken ct)
    {
        int clampedEf = Math.Clamp(hnswEfSearch, 10, 1000);
        int clampedTimeout = Math.Clamp(statementTimeoutMs, 100, 60_000);

        var sql = disableSeqScan
            ? $"SET LOCAL hnsw.ef_search = {clampedEf}; SET LOCAL statement_timeout = '{clampedTimeout}ms'; SET LOCAL enable_seqscan = off;"
            : $"SET LOCAL hnsw.ef_search = {clampedEf}; SET LOCAL statement_timeout = '{clampedTimeout}ms';";

        await using var cmd = new NpgsqlCommand(sql, connection, tx);
        await cmd.ExecuteNonQueryAsync(ct);
    }

    private static async Task<List<DocumentChunkResult>> ReadResultsAsync(
        NpgsqlCommand command,
        int capacity,
        CancellationToken cancellationToken)
    {
        var results = new List<DocumentChunkResult>(capacity);

        await using var reader = await command.ExecuteReaderAsync(
            CommandBehavior.SequentialAccess,
            cancellationToken);

        while (await reader.ReadAsync(cancellationToken))
        {
            Guid id = reader.GetGuid(0);
            Guid documentId = reader.GetGuid(1);
            string title = reader.GetString(2);
            string content = reader.GetString(3);
            string rawMetadataJson = reader.GetString(4);
            double score = reader.GetDouble(5);
            int? rankDense = reader.IsDBNull(6) ? null : reader.GetInt32(6);
            int? rankSparse = reader.IsDBNull(7) ? null : reader.GetInt32(7);

            var metadata = JsonSerializer.Deserialize<Dictionary<string, object>>(rawMetadataJson)
                ?? new Dictionary<string, object>();

            results.Add(new DocumentChunkResult(
                id,
                documentId,
                title,
                content,
                metadata,
                score,
                rankDense,
                rankSparse));
        }

        return results;
    }

    private static NpgsqlParameter CreateVectorParameter(float[] embedding) =>
        new()
        {
            Value = new Vector(embedding)
        };

    private static void ValidateEmbedding(float[] embedding)
    {
        if (embedding is null || embedding.Length != ExpectedDimensions)
        {
            throw new ArgumentException(
                $"Embedding vector must contain exactly {ExpectedDimensions} dimensions.",
                nameof(embedding));
        }
    }

    private static double ParsePlanMetric(IEnumerable<string> lines, string prefix)
    {
        foreach (string line in lines)
        {
            int idx = line.IndexOf(prefix, StringComparison.OrdinalIgnoreCase);
            if (idx >= 0)
            {
                string tail = line[(idx + prefix.Length)..].Replace("ms", "", StringComparison.OrdinalIgnoreCase).Trim();
                if (double.TryParse(tail, System.Globalization.CultureInfo.InvariantCulture, out double value))
                {
                    return value;
                }
            }
        }

        return 0.0;
    }
}
