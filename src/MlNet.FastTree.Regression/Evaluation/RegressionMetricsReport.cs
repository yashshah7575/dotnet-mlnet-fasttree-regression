using System.Globalization;
using System.Text;

namespace MlNet.FastTree.Regression.Evaluation;

/// <summary>
/// Immutable snapshot of the regression metrics produced during evaluation.
/// </summary>
public sealed record RegressionMetricsReport(
    double RSquared,
    double MeanAbsoluteError,
    double RootMeanSquaredError,
    double LossFunction)
{
    /// <summary>Human-readable, multi-line summary suitable for console output.</summary>
    public string ToReadableString()
    {
        var builder = new StringBuilder();
        builder.AppendLine("Regression evaluation metrics");
        builder.AppendLine("-----------------------------");
        builder.AppendLine(Format("R^2 (coeff. of determination)", RSquared));
        builder.AppendLine(Format("Mean Absolute Error (MAE)", MeanAbsoluteError));
        builder.AppendLine(Format("Root Mean Squared Error (RMSE)", RootMeanSquaredError));
        builder.AppendLine(Format("Loss function", LossFunction));
        return builder.ToString();
    }

    private static string Format(string label, double value) =>
        $"  {label,-32}: {value.ToString("F4", CultureInfo.InvariantCulture)}";
}
