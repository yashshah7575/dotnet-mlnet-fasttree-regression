using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using MlNet.FastTree.Regression.Configuration;
using MlNet.FastTree.Regression.DependencyInjection;
using MlNet.FastTree.Regression.Pipeline;

// Thin composition root: build configuration, wire up DI, run the workflow.
// All ML logic lives in the pipeline classes (see the Pipeline/ folder).

var options = new TrainerOptions
{
    // Override the data source from the command line, e.g.:
    //   dotnet run -- ./my-data.csv
    DataPath = args.Length > 0 ? args[0] : null,
};

using ServiceProvider provider = new ServiceCollection()
    .AddLogging(builder => builder
        .AddSimpleConsole(o => o.SingleLine = true)
        .SetMinimumLevel(LogLevel.Information))
    .AddRegressionPipeline(options)
    .BuildServiceProvider();

var logger = provider.GetRequiredService<ILoggerFactory>().CreateLogger("Main");

try
{
    var workflow = provider.GetRequiredService<RegressionWorkflow>();
    workflow.Run();
    return 0;
}
catch (Exception ex)
{
    logger.LogError(ex, "The regression workflow failed.");
    return 1;
}
