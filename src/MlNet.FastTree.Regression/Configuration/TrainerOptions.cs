namespace MlNet.FastTree.Regression.Configuration;

/// <summary>
/// Strongly typed configuration for the training run. Centralising these values
/// keeps hyper-parameters out of the trainer code and makes experiments
/// reproducible (see <see cref="Seed"/>).
/// </summary>
public sealed class TrainerOptions
{
    /// <summary>Fixed random seed so every run is deterministic and repeatable.</summary>
    public int Seed { get; init; } = 42;

    /// <summary>Number of synthetic rows to generate when no CSV is supplied.</summary>
    public int SampleSize { get; init; } = 2_000;

    /// <summary>Fraction of the data held out for evaluation (0.0 - 1.0).</summary>
    public double TestFraction { get; init; } = 0.2;

    /// <summary>Optional path to a CSV file to train on instead of generated data.</summary>
    public string? DataPath { get; init; }

    /// <summary>Whether the CSV (when supplied) has a header row.</summary>
    public bool HasHeader { get; init; } = true;

    /// <summary>Column separator used when loading a CSV file.</summary>
    public char SeparatorChar { get; init; } = ',';

    // --- FastTree hyper-parameters ---

    /// <summary>Maximum number of leaves per regression tree.</summary>
    public int NumberOfLeaves { get; init; } = 32;

    /// <summary>Total number of boosting trees to build.</summary>
    public int NumberOfTrees { get; init; } = 200;

    /// <summary>Minimum training rows required to form a leaf (guards against over-fitting).</summary>
    public int MinimumExampleCountPerLeaf { get; init; } = 10;

    /// <summary>Shrinkage applied to each tree's contribution.</summary>
    public double LearningRate { get; init; } = 0.2;
}
