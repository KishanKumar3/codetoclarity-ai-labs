using System.Diagnostics;
using CodeToClarity.EnterpriseRAG.Corpus;
using CodeToClarity.EnterpriseRAG.Domain;
using CodeToClarity.EnterpriseRAG.Infrastructure;
using Npgsql;
using Pgvector;

string connectionString = Environment.GetEnvironmentVariable("POSTGRES_CONNECTION")
    ?? "Host=localhost;Port=5432;Database=codetoclarity_rag;Username=postgres;Password=postgres";

var dataSourceBuilder = new NpgsqlDataSourceBuilder(connectionString);
dataSourceBuilder.UseVector();
await using NpgsqlDataSource dataSource = dataSourceBuilder.Build();

await TechnicalCorpusSeeder.EnsureSchemaAndSeedAsync(dataSource, backgroundDocsCount: 240);
var searchService = new CodeToClarityHybridSearchService(dataSource);

if (args.Contains("--explain"))
{
    await RunExplainDemoAsync(searchService);
    return;
}

await RunEvaluationBenchmarkAsync(searchService);

static async Task RunExplainDemoAsync(ICodeToClarityHybridSearchService searchService)
{
    const string queryText = "Fix EF Core CS1061 query filter timeout";
    float[] embedding = DeterministicConceptEmbedder.Embed(queryText);

    // Warm up query cache once, then capture index plan (disable seqscan on small 250-row seed)
    _ = await searchService.SearchAsync(new HybridSearchQuery(queryText, embedding, 50, 5));
    ExplainPlanSummary plan = await searchService.ExplainHybridQueryAsync(
        new HybridSearchQuery(queryText, embedding, 50, 5),
        disableSeqScan: true);

    Console.WriteLine($"POSTGRESQL 17 EXPLAIN (ANALYZE, BUFFERS) :: \"{plan.QueryText}\"");
    Console.WriteLine(new string('-', 92));
    foreach (string line in plan.PlanLines)
    {
        if (line.Contains("Index Scan", StringComparison.OrdinalIgnoreCase) ||
            line.Contains("Bitmap Index Scan", StringComparison.OrdinalIgnoreCase) ||
            line.Contains("Hash Full Join", StringComparison.OrdinalIgnoreCase) ||
            line.Contains("Planning Time", StringComparison.OrdinalIgnoreCase) ||
            line.Contains("Execution Time", StringComparison.OrdinalIgnoreCase) ||
            line.StartsWith("Limit", StringComparison.Ordinal))
        {
            Console.WriteLine(line);
        }
    }
}

static async Task RunEvaluationBenchmarkAsync(ICodeToClarityHybridSearchService searchService)
{
    var benchmarks = new (string Archetype, string Query, string ExpectedKey)[]
    {
        ("Conceptual Synonym", "prevent connection pool exhaustion in async workers", "doc-412"),
        ("Conceptual Synonym", "how to add adaptive resilience and retry circuit breakers", "doc-cb"),
        ("Exact Error Code", "NpgsqlException 28P01 password authentication failed", "doc-28p01"),
        ("Exact Error Code", "why does C# fail with CS1061 on method call", "doc-804"),
        ("Exact Error Code", "container killed Exit Code 137", "doc-137"),
        ("Mixed Developer Syntax", "Fix EF Core CS1061 query filter timeout", "doc-109"),
        ("Mixed Developer Syntax", "Fixing EF Core 9 SqlNullValueException in background worker", "doc-sqlnull")
    };

    // Warm up connection pool and query plans
    float[] warmupVec = DeterministicConceptEmbedder.Embed("connection pool");
    _ = await searchService.SearchAsync(new HybridSearchQuery("connection pool", warmupVec, 50, 5));

    Console.WriteLine("HYBRID RAG RETRIEVAL EVALUATION (pgvector HNSW + GIN tsvector + RRF k=60)");
    Console.WriteLine(new string('-', 92));
    Console.WriteLine($"{"Strategy",-26} {"Avg MRR@5",-12} {"Top-3 Hit%",-13} {"Mean Latency",-14} {"Alphanumeric Hits"}");
    Console.WriteLine(new string('-', 92));

    await EvaluateStrategyAsync("Pure Dense (pgvector)", benchmarks, async (q, vec) =>
        await searchService.SearchDenseOnlyAsync(vec, 5));

    await EvaluateStrategyAsync("Pure Sparse (GIN tsvector)", benchmarks, async (q, vec) =>
        await searchService.SearchSparseOnlyAsync(q, 5));

    await EvaluateStrategyAsync("Hybrid RRF (k=60)", benchmarks, async (q, vec) =>
        await searchService.SearchAsync(new HybridSearchQuery(q, vec, 50, 5)));

    Console.WriteLine();
    Console.WriteLine("TOP-3 FUSED RESULTS FOR: \"Fix EF Core CS1061 query filter timeout\"");
    Console.WriteLine(new string('-', 92));
    float[] mixedVec = DeterministicConceptEmbedder.Embed("Fix EF Core CS1061 query filter timeout");
    IReadOnlyList<DocumentChunkResult> mixedHits = await searchService.SearchAsync(
        new HybridSearchQuery("Fix EF Core CS1061 query filter timeout", mixedVec, 50, 3));

    int pos = 1;
    foreach (DocumentChunkResult hit in mixedHits)
    {
        string denseStr = hit.DenseRank?.ToString() ?? "-";
        string sparseStr = hit.SparseRank?.ToString() ?? "-";
        Console.WriteLine($"#{pos++} | RRF={hit.RrfScore:F6} | Dense={denseStr,-2} Sparse={sparseStr,-2} | {hit.Title}");
    }
}

static async Task EvaluateStrategyAsync(
    string label,
    (string Archetype, string Query, string ExpectedKey)[] suite,
    Func<string, float[], Task<IReadOnlyList<DocumentChunkResult>>> execute)
{
    double mrrTotal = 0.0;
    int top3Hits = 0;
    int codeTotal = 0;
    int codeHits = 0;
    var sw = Stopwatch.StartNew();

    foreach ((string archetype, string query, string expectedKey) in suite)
    {
        Guid expectedDocId = TechnicalCorpusSeeder.DeterministicGuid(expectedKey);
        float[] vec = DeterministicConceptEmbedder.Embed(query);
        IReadOnlyList<DocumentChunkResult> results = await execute(query, vec);

        int rank = -1;
        for (int i = 0; i < results.Count; i++)
        {
            if (results[i].DocumentId == expectedDocId)
            {
                rank = i + 1;
                break;
            }
        }

        if (rank > 0)
        {
            mrrTotal += 1.0 / rank;
            if (rank <= 3) top3Hits++;
        }

        if (archetype.Contains("Code", StringComparison.Ordinal) || archetype.Contains("Mixed", StringComparison.Ordinal))
        {
            codeTotal++;
            if (rank is > 0 and <= 3) codeHits++;
        }
    }

    sw.Stop();
    double avgMrr = mrrTotal / suite.Length;
    double hitPct = (100.0 * top3Hits) / suite.Length;
    double avgMs = sw.Elapsed.TotalMilliseconds / suite.Length;

    Console.WriteLine($"{label,-26} {avgMrr,6:F2}       {hitPct,6:F1}%       {avgMs,6:F2} ms      {codeHits}/{codeTotal}");
}
