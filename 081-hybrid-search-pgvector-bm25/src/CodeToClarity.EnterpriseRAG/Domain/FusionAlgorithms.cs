namespace CodeToClarity.EnterpriseRAG.Domain;

public static class ReciprocalRankFusion
{
    public const int DefaultSmoothingK = 60;

    public static double Score(int? denseRank, int? sparseRank, int k = DefaultSmoothingK)
    {
        if (k < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(k), "Smoothing constant k must be non-negative.");
        }

        double total = 0.0;
        if (denseRank is > 0)
        {
            total += 1.0 / (k + denseRank.Value);
        }

        if (sparseRank is > 0)
        {
            total += 1.0 / (k + sparseRank.Value);
        }

        return total;
    }

    public static IReadOnlyList<(FusionCandidate Candidate, double Score)> Fuse(
        IEnumerable<FusionCandidate> candidates,
        int k = DefaultSmoothingK)
    {
        return candidates
            .Select(c => (Candidate: c, Score: Score(c.DenseRank, c.SparseRank, k)))
            .OrderByDescending(x => x.Score)
            .ToList();
    }
}

public static class LinearNormalizationFusion
{
    public static IReadOnlyList<(FusionCandidate Candidate, double Score)> Combine(
        IReadOnlyList<FusionCandidate> candidates,
        double alpha = 0.6)
    {
        if (candidates.Count == 0)
        {
            return [];
        }

        double minDense = candidates.Min(c => c.DenseSimilarity);
        double maxDense = candidates.Max(c => c.DenseSimilarity);
        double minSparse = candidates.Min(c => c.SparseScore);
        double maxSparse = candidates.Max(c => c.SparseScore);

        double denseRange = maxDense - minDense;
        double sparseRange = maxSparse - minSparse;

        return candidates
            .Select(c =>
            {
                double normDense = denseRange > 1e-12 ? (c.DenseSimilarity - minDense) / denseRange : 0.0;
                double normSparse = sparseRange > 1e-12 ? (c.SparseScore - minSparse) / sparseRange : 0.0;
                double blended = (alpha * normDense) + ((1.0 - alpha) * normSparse);
                return (Candidate: c, Score: blended);
            })
            .OrderByDescending(x => x.Score)
            .ToList();
    }
}
