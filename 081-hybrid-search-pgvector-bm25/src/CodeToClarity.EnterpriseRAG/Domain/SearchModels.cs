namespace CodeToClarity.EnterpriseRAG.Domain;

public sealed record HybridSearchQuery(
    string RawText,
    float[] Embedding,
    int CandidateDepth = 50,
    int TopK = 5,
    int HnswEfSearch = 64,
    int StatementTimeoutMs = 2000
);

public sealed record DocumentChunkResult(
    Guid Id,
    Guid DocumentId,
    string Title,
    string Content,
    IReadOnlyDictionary<string, object> Metadata,
    double RrfScore,
    int? DenseRank,
    int? SparseRank
);

public sealed record FusionCandidate(
    Guid DocumentId,
    string Title,
    double DenseSimilarity,
    double SparseScore,
    int? DenseRank,
    int? SparseRank
);

public sealed record ExplainPlanSummary(
    string QueryText,
    double PlanningTimeMs,
    double ExecutionTimeMs,
    IReadOnlyList<string> PlanLines
);
