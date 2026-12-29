using CodeToClarity.EnterpriseRAG.Corpus;
using CodeToClarity.EnterpriseRAG.Domain;
using CodeToClarity.EnterpriseRAG.Infrastructure;
using Npgsql;
using Pgvector;

var builder = WebApplication.CreateBuilder(args);

string connectionString = builder.Configuration.GetConnectionString("PostgresDatabase")
    ?? Environment.GetEnvironmentVariable("POSTGRES_CONNECTION")
    ?? "Host=localhost;Port=5432;Database=codetoclarity_rag;Username=postgres;Password=postgres";

var dataSourceBuilder = new NpgsqlDataSourceBuilder(connectionString);
dataSourceBuilder.UseVector();

NpgsqlDataSource dataSource = dataSourceBuilder.Build();
builder.Services.AddSingleton(dataSource);
builder.Services.AddScoped<ICodeToClarityHybridSearchService, CodeToClarityHybridSearchService>();

WebApplication app = builder.Build();

app.MapGet("/health", () => Results.Ok(new { status = "healthy" }));

app.MapPost("/api/search/hybrid", async (
    HybridSearchRequest request,
    ICodeToClarityHybridSearchService searchService,
    CancellationToken ct) =>
{
    float[] embedding = request.Embedding is { Length: 1536 }
        ? request.Embedding
        : DeterministicConceptEmbedder.Embed(request.Query);

    IReadOnlyList<DocumentChunkResult> results = await searchService.SearchAsync(
        new HybridSearchQuery(request.Query, embedding, request.CandidateDepth, request.TopK),
        ct);

    return Results.Ok(results);
});

app.Run();

public sealed record HybridSearchRequest(
    string Query,
    float[]? Embedding = null,
    int CandidateDepth = 50,
    int TopK = 5);
