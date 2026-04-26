package com.winequalitypredictor;

import org.apache.spark.ml.Pipeline;
import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.PipelineStage;
import org.apache.spark.ml.classification.RandomForestClassifier;
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;
import org.apache.spark.ml.feature.*;
import org.apache.spark.ml.param.ParamMap;
import org.apache.spark.ml.tuning.CrossValidator;
import org.apache.spark.ml.tuning.CrossValidatorModel;
import org.apache.spark.ml.tuning.ParamGridBuilder;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.functions;
import org.apache.spark.sql.types.DataTypes;

/**
 * WineQualityTrainer
 *
 * Parallel model training application for CS643 PA2.
 * Uses Apache Spark MLlib with a Random Forest Classifier
 * and cross-validation tuning. Designed to run on 4 EC2 instances.
 *
 * Features engineered:
 *   - alcohol_acidity_ratio: interaction between alcohol and volatile acidity
 *   - sulfur_ratio:          ratio of free to total sulfur dioxide
 *   - acidity_index:         fixed acidity × citric acid synergy
 *
 * Usage:
 *   spark-submit --class com.winequalitypredictor.WineQualityTrainer \
 *     wine-quality-predictor-1.0-SNAPSHOT.jar \
 *     s3://your-bucket/TrainingDataset.csv \
 *     s3://your-bucket/ValidationDataset.csv \
 *     s3://your-bucket/model-output/
 */
public class WineQualityTrainer {

    private static final String[] FEATURE_COLS = {
        "fixed acidity", "volatile acidity", "citric acid",
        "residual sugar", "chlorides", "free sulfur dioxide",
        "total sulfur dioxide", "density", "pH", "sulphates", "alcohol",
        "alcohol_acidity_ratio", "sulfur_ratio", "acidity_index"
    };

    public static void main(String[] args) {

        if (args.length < 3) {
            System.err.println("Usage: WineQualityTrainer <trainPath> <validPath> <modelOutputPath>");
            System.exit(1);
        }

        String trainPath       = args[0];
        String validPath       = args[1];
        String modelOutputPath = args[2];

        // ----------------------------------------------------------------
        // 1. Initialise SparkSession
        //    Master is set externally via spark-submit; local[] is a fallback
        //    for running in isolation during development.
        // ----------------------------------------------------------------
        SparkSession spark = SparkSession.builder()
                .appName("WineQualityTrainer")
                .getOrCreate();

        spark.sparkContext().setLogLevel("WARN");

        System.out.println("=== Wine Quality Model Training ===");
        System.out.println("Spark version : " + spark.version());
        System.out.println("Training path : " + trainPath);
        System.out.println("Validation path: " + validPath);

        // ----------------------------------------------------------------
        // 2. Load and clean data
        // ----------------------------------------------------------------
        Dataset<Row> trainRaw = loadWineData(spark, trainPath);
        Dataset<Row> validRaw = loadWineData(spark, validPath);

        // ----------------------------------------------------------------
        // 3. Feature engineering
        // ----------------------------------------------------------------
        Dataset<Row> trainDF = engineerFeatures(trainRaw);
        Dataset<Row> validDF = engineerFeatures(validRaw);

        // Cast 'quality' to Double for MLlib label column
        trainDF = trainDF.withColumn("label",
                trainDF.col("quality").cast(DataTypes.DoubleType))
                .drop("quality");

        validDF = validDF.withColumn("label",
                validDF.col("quality").cast(DataTypes.DoubleType))
                .drop("quality");

        // Cache since we iterate over these during CV
        trainDF.cache();
        validDF.cache();

        System.out.println("Training rows  : " + trainDF.count());
        System.out.println("Validation rows: " + validDF.count());

        // ----------------------------------------------------------------
        // 4. Build ML Pipeline
        //    VectorAssembler → StandardScaler → RandomForestClassifier
        // ----------------------------------------------------------------
        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(FEATURE_COLS)
                .setOutputCol("raw_features")
                .setHandleInvalid("skip");

        StandardScaler scaler = new StandardScaler()
                .setInputCol("raw_features")
                .setOutputCol("features")
                .setWithMean(true)
                .setWithStd(true);

        RandomForestClassifier rf = new RandomForestClassifier()
                .setLabelCol("label")
                .setFeaturesCol("features")
                .setSeed(42L);

        Pipeline pipeline = new Pipeline()
                .setStages(new PipelineStage[]{assembler, scaler, rf});

        // ----------------------------------------------------------------
        // 5. Hyper-parameter grid + cross-validation
        // ----------------------------------------------------------------
        ParamMap[] paramGrid = new ParamGridBuilder()
                .addGrid(rf.numTrees(),       new int[]{100, 200, 300})
                .addGrid(rf.maxDepth(),       new int[]{8, 12, 16})
                .addGrid(rf.minInstancesPerNode(), new int[]{1, 2})
                .build();

        MulticlassClassificationEvaluator evaluator = new MulticlassClassificationEvaluator()
                .setLabelCol("label")
                .setPredictionCol("prediction")
                .setMetricName("f1");

        CrossValidator cv = new CrossValidator()
                .setEstimator(pipeline)
                .setEvaluator(evaluator)
                .setEstimatorParamMaps(paramGrid)
                .setNumFolds(3)          // 3-fold to keep training time manageable on 4 nodes
                .setParallelism(4);      // run folds in parallel across the cluster

        // ----------------------------------------------------------------
        // 6. Fit best model
        // ----------------------------------------------------------------
        System.out.println("Starting cross-validation training...");
        CrossValidatorModel cvModel = cv.fit(trainDF);
        PipelineModel bestModel = (PipelineModel) cvModel.bestModel();

        // ----------------------------------------------------------------
        // 7. Evaluate on validation set
        // ----------------------------------------------------------------
        Dataset<Row> validPredictions = bestModel.transform(validDF);
        double f1Score = evaluator.evaluate(validPredictions);
        System.out.printf("Validation F1 Score: %.4f%n", f1Score);

        // Print confusion-style summary
        System.out.println("\n--- Prediction Distribution on Validation Set ---");
        validPredictions.groupBy("label", "prediction")
                .count()
                .orderBy("label", "prediction")
                .show(50);

        // ----------------------------------------------------------------
        // 8. Save best model to S3 / HDFS / local path
        // ----------------------------------------------------------------
        try {
            bestModel.write().overwrite().save(modelOutputPath);
            System.out.println("Model saved to: " + modelOutputPath);
        } catch (Exception e) {
            System.err.println("Failed to save model: " + e.getMessage());
            e.printStackTrace();
        }

        spark.stop();
        System.out.println("Training complete.");
    }

    // ----------------------------------------------------------------
    // Helper: load wine CSV with semicolon delimiter, clean column names
    // ----------------------------------------------------------------
    static Dataset<Row> loadWineData(SparkSession spark, String path) {
        Dataset<Row> df = spark.read()
                .option("header", "true")
                .option("sep", ";")
                .option("inferSchema", "true")
                .option("quote", "\"")
                .option("escape", "\"")
                .csv(path);

        // Strip any stray quotes from column names (data quirk)
        for (String col : df.columns()) {
            String clean = col.replaceAll("\"", "").trim();
            if (!clean.equals(col)) {
                df = df.withColumnRenamed(col, clean);
            }
        }
        return df;
    }

    // ----------------------------------------------------------------
    // Helper: add interaction features to boost model accuracy
    // ----------------------------------------------------------------
    static Dataset<Row> engineerFeatures(Dataset<Row> df) {
        // alcohol / volatile acidity: higher alcohol + lower acidity → better quality
        df = df.withColumn("alcohol_acidity_ratio",
                df.col("alcohol").divide(df.col("volatile acidity").plus(0.001)));

        // free SO2 / total SO2: preservation efficiency
        df = df.withColumn("sulfur_ratio",
                df.col("free sulfur dioxide").divide(
                        df.col("total sulfur dioxide").plus(0.001)));

        // fixed acidity × citric acid: combined acidity index
        df = df.withColumn("acidity_index",
                df.col("fixed acidity").multiply(df.col("citric acid")));

        return df;
    }
}
