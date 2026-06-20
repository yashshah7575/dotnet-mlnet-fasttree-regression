using Microsoft.Extensions.DependencyInjection;
using Microsoft.ML;
using MlNet.FastTree.Regression.Configuration;
using MlNet.FastTree.Regression.Data;
using MlNet.FastTree.Regression.Evaluation;
using MlNet.FastTree.Regression.Pipeline;
using MlNet.FastTree.Regression.Prediction;
using MlNet.FastTree.Regression.Training;

namespace MlNet.FastTree.Regression.DependencyInjection;

/// <summary>
/// Registers every component of the regression pipeline with the DI container.
/// Keeping wiring here means <c>Program.cs</c> stays a one-liner.
/// </summary>
public static class ServiceCollectionExtensions
{
    public static IServiceCollection AddRegressionPipeline(
        this IServiceCollection services,
        TrainerOptions options)
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentNullException.ThrowIfNull(options);

        services.AddSingleton(options);

        // A single MLContext with a fixed seed keeps every run deterministic.
        services.AddSingleton(_ => new MLContext(seed: options.Seed));

        // Choose the data source: a CSV file when configured, otherwise synthetic data.
        services.AddSingleton<IHousingDataSource>(sp =>
            string.IsNullOrWhiteSpace(options.DataPath)
                ? new SyntheticHousingDataSource(options)
                : new CsvHousingDataSource(options));

        services.AddSingleton<IRegressionModelTrainer, FastTreeRegressionModelTrainer>();
        services.AddSingleton<IModelEvaluator, RegressionModelEvaluator>();
        services.AddSingleton<IHousePricePredictor, HousePricePredictor>();
        services.AddSingleton<RegressionWorkflow>();

        return services;
    }
}
