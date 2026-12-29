using System.Text.Json;
using Npgsql;
using NpgsqlTypes;
using Pgvector;

namespace CodeToClarity.EnterpriseRAG.Corpus;

public sealed record SeedArticleChunk(string Key, string Title, string Content, string Category);

public static class TechnicalCorpusSeeder
{
    public static IReadOnlyList<SeedArticleChunk> CuratedAnchors { get; } =
    [
        new(
            "doc-109",
            "Resolving EF Core Custom Extension Methods and Filter Exceptions",
            "Troubleshooting Entity Framework Core query filter timeouts, CS1061 extension method resolution failures on IQueryable, and expression tree translation latency in .NET 9.",
            "dotNET"),
        new(
            "doc-804",
            "C# Compiler Error CS1061 Reference Guide",
            "Error CS1061 occurs when a type does not contain a definition for an extension method or missing using directive in LINQ queries.",
            "CSharp"),
        new(
            "doc-412",
            "Understanding Database Connection Starvation and PgBouncer",
            "Diagnosing PostgreSQL socket depletion, async connection pool queue buildup, and transaction pooling starvation under sustained concurrency.",
            "Databases"),
        new(
            "doc-650",
            "Configuring CommandTimeout and Retry Policies in DbContext",
            "Tuning Entity Framework DbContext query timeouts, Npgsql execution limits, and slow database filter queries.",
            "dotNET"),
        new(
            "doc-28p01",
            "Diagnosing Npgsql.PostgresException 28P01 Role Credentials",
            "PostgreSQL SQLSTATE 28P01 indicates password authentication failed for user during SSL or SCRAM-SHA-256 database handshakes.",
            "Databases"),
        new(
            "doc-137",
            "Debugging Kubernetes Pod Terminations with Exit Code 137",
            "Container killed by Linux kernel OOM killer reporting SIGKILL Exit Code 137 when memory limits are breached.",
            "DevOps"),
        new(
            "doc-08006",
            "Handling NpgsqlException 08006 Transient Connection Failure",
            "Recovering from SQLSTATE 08006 unexpected EOF on PostgreSQL server network drops and connection reset faults.",
            "Databases"),
        new(
            "doc-sqlnull",
            "Preventing EF Core 9 SqlNullValueException in Background Workers",
            "Materializing nullable schema columns safely inside Worker Service background jobs running EF Core 9 queries.",
            "dotNET"),
        new(
            "doc-cb",
            "Adaptive Circuit Breaker Patterns for Downstream APIs",
            "Implementing sliding-window resilience, Polly circuit breakers, and fallback throttling strategies against failing dependencies.",
            "DesignPatterns"),
        new(
            "doc-span",
            "Eliminating Gen 0 GC Pauses with Span<T> and ArrayPool",
            "Slicing network buffers with ReadOnlySpan and renting pooled arrays to prevent garbage collector latency spikes.",
            "CSharp")
    ];

    public static async Task EnsureSchemaAndSeedAsync(
        NpgsqlDataSource dataSource,
        int backgroundDocsCount = 240,
        CancellationToken cancellationToken = default)
    {
        await using var conn = await dataSource.OpenConnectionAsync(cancellationToken);

        const string ddl = """
            CREATE EXTENSION IF NOT EXISTS vector;

            CREATE TABLE IF NOT EXISTS codetoclarity_document_chunks (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                document_id UUID NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                embedding vector(1536) NOT NULL,
                tsv_content tsvector GENERATED ALWAYS AS (
                    setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
                    setweight(to_tsvector('english', coalesce(content, '')), 'B')
                ) STORED,
                created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
            );

            CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
            ON codetoclarity_document_chunks
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 128);

            CREATE INDEX IF NOT EXISTS idx_document_chunks_tsv
            ON codetoclarity_document_chunks
            USING gin (tsv_content);
            """;

        await using (var cmd = new NpgsqlCommand(ddl, conn))
        {
            await cmd.ExecuteNonQueryAsync(cancellationToken);
        }

        await using (var trunc = new NpgsqlCommand("TRUNCATE TABLE codetoclarity_document_chunks;", conn))
        {
            await trunc.ExecuteNonQueryAsync(cancellationToken);
        }

        var chunks = BuildFullCorpus(backgroundDocsCount);

        await using var tx = await conn.BeginTransactionAsync(cancellationToken);
        const string insertSql = """
            INSERT INTO codetoclarity_document_chunks (document_id, title, content, metadata, embedding)
            VALUES ($1, $2, $3, $4::jsonb, $5);
            """;

        await using var insertCmd = new NpgsqlCommand(insertSql, conn, tx);
        var pDocId = insertCmd.Parameters.Add(new NpgsqlParameter { NpgsqlDbType = NpgsqlDbType.Uuid });
        var pTitle = insertCmd.Parameters.Add(new NpgsqlParameter { NpgsqlDbType = NpgsqlDbType.Text });
        var pContent = insertCmd.Parameters.Add(new NpgsqlParameter { NpgsqlDbType = NpgsqlDbType.Text });
        var pMeta = insertCmd.Parameters.Add(new NpgsqlParameter { NpgsqlDbType = NpgsqlDbType.Text });
        var pVec = insertCmd.Parameters.Add(new NpgsqlParameter { NpgsqlDbType = NpgsqlDbType.Unknown, DataTypeName = "vector" });

        foreach (SeedArticleChunk chunk in chunks)
        {
            float[] embedding = DeterministicConceptEmbedder.Embed($"{chunk.Title} {chunk.Content}");
            pDocId.Value = DeterministicGuid(chunk.Key);
            pTitle.Value = chunk.Title;
            pContent.Value = chunk.Content;
            pMeta.Value = JsonSerializer.Serialize(new { chunk.Key, chunk.Category });
            pVec.Value = new Vector(embedding);
            await insertCmd.ExecuteNonQueryAsync(cancellationToken);
        }

        await tx.CommitAsync(cancellationToken);

        await using var analyzeCmd = new NpgsqlCommand("ANALYZE codetoclarity_document_chunks;", conn);
        await analyzeCmd.ExecuteNonQueryAsync(cancellationToken);
    }

    private static List<SeedArticleChunk> BuildFullCorpus(int backgroundDocsCount)
    {
        var list = new List<SeedArticleChunk>(CuratedAnchors.Count + backgroundDocsCount);
        list.AddRange(CuratedAnchors);

        string[] templates =
        [
            "Tuning Npgsql connection pooling and PostgreSQL vacuum maintenance partition #{0}",
            "Scaling Kubernetes deployment pod memory limits and readiness probes module #{0}",
            "Optimizing EF Core LINQ query compilation and DbContext tracking guide #{0}",
            "Designing HNSW vector indexes and GIN inverted indexes in PostgreSQL unit #{0}",
            "Reducing GC allocations in .NET Span parsing and socket loops chapter #{0}",
            "Resilient circuit breaker policies and outbox event delivery spec #{0}"
        ];

        for (int i = 0; i < backgroundDocsCount; i++)
        {
            string title = string.Format(templates[i % templates.Length], i + 1);
            string content = $"Architecture reference note #{i + 1} covering PostgreSQL queries, C# service reliability, latency SLAs, and index telemetry.";
            list.Add(new SeedArticleChunk($"bg-{i:D4}", title, content, "Reference"));
        }

        return list;
    }

    public static Guid DeterministicGuid(string key)
    {
        byte[] bytes = new byte[16];
        byte[] utf8 = System.Text.Encoding.UTF8.GetBytes(key);
        for (int i = 0; i < utf8.Length; i++)
        {
            bytes[i % 16] ^= utf8[i];
        }
        return new Guid(bytes);
    }
}
