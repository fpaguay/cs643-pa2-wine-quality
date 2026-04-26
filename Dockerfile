# ============================================================
# Dockerfile — Wine Quality Predictor (CS643 PA2)
# Base: OpenJDK 11 slim on Debian Bullseye
# ============================================================

FROM openjdk:11-jre-slim

# Metadata
LABEL maintainer="your-netid@njit.edu"
LABEL description="CS643 PA2 — Wine Quality Prediction with Apache Spark MLlib"
LABEL version="1.0"

# ── Environment Variables ──────────────────────────────────
ENV SPARK_VERSION=3.4.1
ENV HADOOP_VERSION=3
ENV SPARK_HOME=/opt/spark
ENV PATH="${PATH}:${SPARK_HOME}/bin"
ENV JAVA_OPTS="-Xmx4g -Xms1g"

# ── Install dependencies ───────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        wget \
        procps \
    && rm -rf /var/lib/apt/lists/*

# ── Download and install Apache Spark ─────────────────────
RUN wget -q "https://archive.apache.org/dist/spark/spark-${SPARK_VERSION}/spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz" \
    -O /tmp/spark.tgz \
    && tar -xzf /tmp/spark.tgz -C /opt/ \
    && mv /opt/spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION} ${SPARK_HOME} \
    && rm /tmp/spark.tgz

# ── Application layout ─────────────────────────────────────
WORKDIR /app

# Copy fat JAR (produced by: mvn clean package)
COPY target/wine-quality-predictor-1.0-SNAPSHOT.jar /app/wine-quality-predictor.jar

# Copy the trained model directory
# The model is saved by WineQualityTrainer; copy it into the image
# so the container is fully self-contained.
COPY model/ /opt/winemodel/

# Create a directory for test data mount
RUN mkdir -p /data

# ── Entry point ────────────────────────────────────────────
# Default: predict on /data/TestDataset.csv using the bundled model.
# Override by passing different paths as CMD args:
#   docker run winepredictor:latest /data/MyTest.csv /opt/winemodel
ENTRYPOINT ["/opt/spark/bin/spark-submit", \
            "--class", "com.winequalitypredictor.WineQualityPredictor", \
            "--master", "local[*]", \
            "--driver-memory", "4g", \
            "/app/wine-quality-predictor.jar"]

CMD ["/data/TestDataset.csv", "/opt/winemodel"]
