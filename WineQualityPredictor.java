package com.winequalitypredictor;

import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.types.DataTypes;

/**
 * WineQualityPredictor
 *
 * Single-machine prediction application for CS643 PA2.
 * Loads a pre-trained PipelineModel and scores a test CSV file,
 * printing the F1 score to stdout.
 *
 * Usage (without Docker):
 *   spark-submit --class com.winequalitypredictor.WineQualityPredictor \
 *     wine-quality-predictor-1.0-SNAPSHOT.jar \
 *     <testDataPath> \
 *     <savedModelPath>
 *
 * Usage (inside Docker):
 *   docker run -v /local/test:/data winepredictor:latest \
 *     /data/TestDataset.csv \
 *     /opt/winemodel
 *
 * Both testDataPath and savedModelPath can be S3 URIs, HDFS paths,
 * or local filesystem paths.
 */
public class WineQualityPredictor {

    public static void main(String[] args) {

        if (args.length < 2) {
            System.err.println("Usage: WineQualityPredictor <testDataPath> <modelPath>");
            System.exit(1);
        }

        String testDataPath = args[0];
        String modelPath    = args[1];

        // ----------------------------------------------------------------
        // 1. Initialise SparkSession (single machine — local mode)
        // ----------------------------------------------------------------
        SparkSession spark = SparkSession.builder()
                .appName("WineQualityPredictor")
                .master("local[*]")    // use all cores on the single EC2 instance
                .config("spark.driver.memory", "4g")
                .getOrCreate();

        spark.sparkContext().setLogLevel("WARN");

        System.out.println("=== Wine Quality Prediction ===");
        System.out.println("Test data : " + testDataPath);
        System.out.println("Model path: " + modelPath);

        // ----------------------------------------------------------------
        // 2. Load test data
        // ----------------------------------------------------------------
        Dataset<Row> testRaw = WineQualityTrainer.loadWineData(spark, testDataPath);
        Dataset<Row> testDF  = WineQualityTrainer.engineerFeatures(testRaw);

        // If 'quality' column is present (ground truth available) use it as label
        boolean hasLabel = hasColumn(testDF, "quality");

        if (hasLabel) {
            testDF = testDF.withColumn("label",
                    testDF.col("quality").cast(DataTypes.DoubleType))
                    .drop("quality");
        }

        // ----------------------------------------------------------------
        // 3. Load the saved PipelineModel
        // ----------------------------------------------------------------
        PipelineModel model;
        try {
            model = PipelineModel.load(modelPath);
            System.out.println("Model loaded successfully.");
        } catch (Exception e) {
            System.err.println("ERROR: Could not load model from: " + modelPath);
            System.err.println(e.getMessage());
            spark.stop();
            System.exit(1);
            return;
        }

        // ----------------------------------------------------------------
        // 4. Run predictions
        // ----------------------------------------------------------------
        Dataset<Row> predictions = model.transform(testDF);

        // Show a sample of predictions
        System.out.println("\n--- Sample Predictions (first 20 rows) ---");
        if (hasLabel) {
            predictions.select("label", "prediction", "probability").show(20);
        } else {
            predictions.select("prediction", "probability").show(20);
        }

        // ----------------------------------------------------------------
        // 5. Compute and print F1 Score (only if ground truth is available)
        // ----------------------------------------------------------------
        if (hasLabel) {
            MulticlassClassificationEvaluator evaluator =
                    new MulticlassClassificationEvaluator()
                            .setLabelCol("label")
                            .setPredictionCol("prediction")
                            .setMetricName("f1");

            double f1 = evaluator.evaluate(predictions);

            // Also compute accuracy for extra insight
            evaluator.setMetricName("accuracy");
            double accuracy = evaluator.evaluate(predictions);

            System.out.println("\n==========================================");
            System.out.printf("  F1 Score : %.4f%n", f1);
            System.out.printf("  Accuracy : %.4f%n", accuracy);
            System.out.println("==========================================");
        } else {
            System.out.println("\nNo 'quality' column found — skipping F1 evaluation.");
            System.out.println("Prediction column written to output above.");
        }

        spark.stop();
        System.out.println("Prediction complete.");
    }

    // ----------------------------------------------------------------
    // Helper: check whether a column exists in the dataset
    // ----------------------------------------------------------------
    private static boolean hasColumn(Dataset<Row> df, String colName) {
        for (String c : df.columns()) {
            if (c.equalsIgnoreCase(colName)) return true;
        }
        return false;
    }
}
