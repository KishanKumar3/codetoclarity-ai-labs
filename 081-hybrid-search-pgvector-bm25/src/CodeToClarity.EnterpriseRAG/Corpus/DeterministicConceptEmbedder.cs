using CodeToClarity.EnterpriseRAG.Infrastructure;

namespace CodeToClarity.EnterpriseRAG.Corpus;

public static class DeterministicConceptEmbedder
{
    private static readonly (string[] Keywords, int AxisStart)[] SemanticAxes =
    [
        (["connection", "pool", "starvation", "exhaustion", "pgbouncer", "idle", "wait", "socket"], 0),
        (["ef", "core", "entity", "framework", "dbcontext", "query", "filter", "extension"], 64),
        (["timeout", "commandtimeout", "deadline", "latency", "slow", "blocked"], 128),
        (["span", "memory", "allocation", "gc", "stackalloc", "arraypool", "zero-alloc"], 192),
        (["kubernetes", "pod", "oomkilled", "sigterm", "graceful", "eviction", "probe"], 256),
        (["postgres", "postgresql", "npgsql", "authentication", "password", "ssl", "database"], 320),
        (["vector", "pgvector", "hnsw", "embedding", "cosine", "hybrid", "rrf", "gin"], 384),
        (["index", "btree", "bloat", "autovacuum", "mvcc", "sequential", "bitmap"], 448),
        (["outbox", "event", "kafka", "rabbitmq", "idempotent", "transaction", "cdc"], 512),
        (["circuit", "breaker", "retry", "ratelimit", "resilience", "throttling"], 576),
        (["jwt", "oauth", "security", "tls", "token", "signature", "webhook"], 640),
        (["linq", "compile", "compiler", "syntax", "method", "expression", "type"], 704)
    ];

    public static float[] Embed(string text)
    {
        var vector = new float[CodeToClarityHybridSearchService.ExpectedDimensions];
        string[] tokens = text.Split(
            [' ', ',', '.', ':', ';', '"', '\'', '(', ')', '/', '-', '_', '\n', '\r'],
            StringSplitOptions.RemoveEmptyEntries);

        foreach (string rawToken in tokens)
        {
            string token = rawToken.ToLowerInvariant();
            bool matchedSemanticAxis = false;

            foreach ((string[] keywords, int axisStart) in SemanticAxes)
            {
                if (keywords.Contains(token, StringComparer.Ordinal))
                {
                    // Project semantic families across a dedicated 64-dim subspace so synonyms align
                    for (int i = 0; i < 64; i++)
                    {
                        vector[axisStart + i] += 1.0f;
                    }
                    matchedSemanticAxis = true;
                }
            }

            if (!matchedSemanticAxis)
            {
                // Non-semantic/alphanumeric tokens smear across shared trailing dims (modeling subword blur)
                uint hash = Fnv1a(token);
                for (int k = 0; k < 4; k++)
                {
                    int slot = 1024 + (int)((hash + (uint)(k * 97)) % 512);
                    vector[slot] += 0.25f;
                }
            }
        }

        NormalizeInPlace(vector);
        return vector;
    }

    private static uint Fnv1a(string input)
    {
        uint hash = 2166136261u;
        foreach (char c in input)
        {
            hash ^= c;
            hash *= 16777619u;
        }
        return hash;
    }

    private static void NormalizeInPlace(float[] vector)
    {
        double sumSquares = 0.0;
        for (int i = 0; i < vector.Length; i++)
        {
            sumSquares += vector[i] * (double)vector[i];
        }

        if (sumSquares <= 1e-12)
        {
            vector[0] = 1.0f;
            return;
        }

        float invNorm = (float)(1.0 / Math.Sqrt(sumSquares));
        for (int i = 0; i < vector.Length; i++)
        {
            vector[i] *= invNorm;
        }
    }
}
