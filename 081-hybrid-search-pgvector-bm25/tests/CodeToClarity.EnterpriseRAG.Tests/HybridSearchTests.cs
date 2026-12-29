using CodeToClarity.EnterpriseRAG.Corpus;
using CodeToClarity.EnterpriseRAG.Domain;
using CodeToClarity.EnterpriseRAG.Infrastructure;
using Npgsql;
using Pgvector;
using Xunit;

namespace CodeToClarity.EnterpriseRAG.Tests;

public sealed class HybridSearchIntegrationTests : IAsyncLifetime
{
    private NpgsqlDataSource _dataSource = null!;
    private CodeToClarityHybridSearchService _searchService = null!;

    public async Task InitializeAsync()
    {
        string connStr = Environment.GetEnvironmentVariable("POSTGRES_CONNECTION")
            ?? "Host=localhost;Port=5432;Database=codetoclarity_rag;Username=postgres;Password=postgres";

        var builder = new NpgsqlDataSourceBuilder(connStr);
        builder.UseVector();
        _dataSource = builder.Build();

        await TechnicalCorpusSeeder.EnsureSchemaAndSeedAsync(_dataSource, backgroundDocsCount: 150);
        _searchService = new CodeToClarityHybridSearchService(_dataSource);
    }

    public async Task DisposeAsync()
    {
        await _dataSource.DisposeAsync();
    }

    [Fact]
    public async Task Schema_CreatesPgvectorExtension_HnswAndGinIndexes()
    {
        await using var conn = await _dataSource.OpenConnectionAsync();

        await using var extCmd = new NpgsqlCommand(
            "SELECT COUNT(*) FROM pg_extension WHERE extname = 'vector';", conn);
        long extCount = (long)(await extCmd.ExecuteScalarAsync())!;
        Assert.Equal(1L, extCount);

        await using var idxCmd = new NpgsqlCommand("""
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE tablename = 'codetoclarity_document_chunks';
            """, conn);

        var defs = new Dictionary<string, string>(StringComparer.Ordinal);
        await using var reader = await idxCmd.ExecuteReaderAsync();
        while (await reader.ReadAsync())
        {
            defs[reader.GetString(0)] = reader.GetString(1);
        }

        Assert.Contains("hnsw", defs["idx_document_chunks_embedding_hnsw"], StringComparison.OrdinalIgnoreCase);
        Assert.Contains("gin", defs["idx_document_chunks_tsv"], StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ReciprocalRankFusion_MatchesWalkthroughMathematics()
    {
        Guid doc412 = TechnicalCorpusSeeder.DeterministicGuid("doc-412");
        Guid doc109 = TechnicalCorpusSeeder.DeterministicGuid("doc-109");
        Guid doc650 = TechnicalCorpusSeeder.DeterministicGuid("doc-650");
        Guid doc804 = TechnicalCorpusSeeder.DeterministicGuid("doc-804");

        var candidates = new FusionCandidate[]
        {
            new(doc412, "Understanding Database Connection Starvation", 0.78, 0.0, DenseRank: 1, SparseRank: null),
            new(doc109, "Resolving EF Core Custom Extension Methods", 0.75, 1.4, DenseRank: 2, SparseRank: 2),
            new(doc650, "Configuring CommandTimeout", 0.71, 0.0, DenseRank: 3, SparseRank: null),
            new(doc804, "C# Compiler Error CS1061", 0.25, 42.0, DenseRank: null, SparseRank: 1)
        };

        IReadOnlyList<(FusionCandidate Candidate, double Score)> ranked = ReciprocalRankFusion.Fuse(candidates);

        Assert.Equal(doc109, ranked[0].Candidate.DocumentId);
        Assert.Equal(2.0 / 62.0, ranked[0].Score, precision: 6);
        Assert.Equal(1.0 / 61.0, ranked[1].Score, precision: 6);
        Assert.Equal(doc650, ranked[3].Candidate.DocumentId);
        Assert.Equal(1.0 / 63.0, ranked[3].Score, precision: 6);
    }

    [Fact]
    public void LinearMinMaxNormalization_CollapsesUnderLexicalOutlier_WhileRrfStaysStable()
    {
        Guid strongSemanticWeakLex = Guid.NewGuid();
        Guid moderateSemanticModerateLex = Guid.NewGuid();
        Guid rareTokenOutlier = Guid.NewGuid();

        var skewedCandidates = new FusionCandidate[]
        {
            new(strongSemanticWeakLex, "Strong Semantic", 0.74, 0.1, DenseRank: 1, SparseRank: 4),
            new(moderateSemanticModerateLex, "Dual Match", 0.72, 2.0, DenseRank: 2, SparseRank: 2),
            new(rareTokenOutlier, "Rare Token Only", 0.20, 85.0, DenseRank: 15, SparseRank: 1)
        };

        IReadOnlyList<(FusionCandidate Candidate, double Score)> linear = LinearNormalizationFusion.Combine(skewedCandidates, alpha: 0.5);
        IReadOnlyList<(FusionCandidate Candidate, double Score)> rrf = ReciprocalRankFusion.Fuse(skewedCandidates);

        // Outlier compresses linear sparse range so single-branch noisy hit reaches the top ahead of Dual Match
        Assert.NotEqual(moderateSemanticModerateLex, linear[0].Candidate.DocumentId);
        Assert.Equal(moderateSemanticModerateLex, rrf[0].Candidate.DocumentId);

        // Identical scores yield 0 range in Min-Max without throwing DivideByZeroException
        var flatCandidates = new FusionCandidate[]
        {
            new(strongSemanticWeakLex, "Flat A", 0.5, 1.0, 1, 1),
            new(moderateSemanticModerateLex, "Flat B", 0.5, 1.0, 2, 2)
        };
        IReadOnlyList<(FusionCandidate Candidate, double Score)> flatLinear = LinearNormalizationFusion.Combine(flatCandidates);
        Assert.All(flatLinear, item => Assert.Equal(0.0, item.Score));
    }

    [Fact]
    public async Task HybridSearch_RetrievesExactAlphanumericCode_WhereDenseAloneMayMiss()
    {
        const string queryText = "NpgsqlException 28P01 password authentication failed";
        float[] embedding = DeterministicConceptEmbedder.Embed(queryText);

        IReadOnlyList<DocumentChunkResult> hybrid = await _searchService.SearchAsync(
            new HybridSearchQuery(queryText, embedding, 50, 5));

        Guid expectedDoc = TechnicalCorpusSeeder.DeterministicGuid("doc-28p01");
        Assert.Contains(hybrid.Take(3), r => r.DocumentId == expectedDoc);
    }

    [Fact]
    public async Task HybridSearch_RetrievesConceptualSynonym_AndPromotesDualMatches()
    {
        const string synonymQuery = "prevent connection pool exhaustion in async workers";
        IReadOnlyList<DocumentChunkResult> conceptual = await _searchService.SearchAsync(
            new HybridSearchQuery(synonymQuery, DeterministicConceptEmbedder.Embed(synonymQuery), 50, 5));

        Guid doc412 = TechnicalCorpusSeeder.DeterministicGuid("doc-412");
        Assert.Equal(doc412, conceptual[0].DocumentId);

        const string mixedQuery = "Fix EF Core CS1061 query filter timeout";
        IReadOnlyList<DocumentChunkResult> mixed = await _searchService.SearchAsync(
            new HybridSearchQuery(mixedQuery, DeterministicConceptEmbedder.Embed(mixedQuery), 50, 5));

        Guid doc109 = TechnicalCorpusSeeder.DeterministicGuid("doc-109");
        Assert.Equal(doc109, mixed[0].DocumentId);
        Assert.NotNull(mixed[0].DenseRank);
        Assert.NotNull(mixed[0].SparseRank);
    }

    [Fact]
    public async Task WebsearchTsQuery_HandlesMalformedPunctuation_AndValidatesDimensions()
    {
        string malformedQuery = "Fix \"EF Core (CS1061 & timeout";
        float[] embedding = DeterministicConceptEmbedder.Embed(malformedQuery);

        IReadOnlyList<DocumentChunkResult> results = await _searchService.SearchAsync(
            new HybridSearchQuery(malformedQuery, embedding, 50, 3));
        Assert.NotEmpty(results);

        await Assert.ThrowsAsync<ArgumentException>(() =>
            _searchService.SearchAsync(new HybridSearchQuery("test", new float[128])));
    }
}
