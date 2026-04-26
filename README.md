# CS643 Cloud Computing — Programming Assignment 2
## Wine Quality Prediction with Apache Spark MLlib on AWS EC2

---

## GitHub Repository
**https://github.com/YOUR_NETID/cs643-pa2-wine-quality**

## Docker Hub
**https://hub.docker.com/r/YOUR_NETID/winepredictor**

---

## Table of Contents
1. [Architecture Overview](#1-architecture-overview)
2. [Environment Setup (4 EC2 Training Nodes)](#2-environment-setup-4-ec2-training-nodes)
3. [Building the Project](#3-building-the-project)
4. [Parallel Model Training on 4 EC2 Instances](#4-parallel-model-training-on-4-ec2-instances)
5. [Single-Machine Prediction (Without Docker)](#5-single-machine-prediction-without-docker)
6. [Docker Container — Build, Push, and Run](#6-docker-container--build-push-and-run)
7. [Model Design and Performance](#7-model-design-and-performance)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Architecture Overview

```
TrainingDataset.csv  ──►  [EMR / Spark Cluster: 4 EC2 nodes]
                              │   WineQualityTrainer.java
                              │   RandomForest + CrossValidator
                              ▼
                        Saved PipelineModel (S3 / local)
                              │
                    ┌─────────┴───────────┐
                    │                     │
           [EC2, no Docker]      [EC2 + Docker container]
           WineQualityPredictor   docker run winepredictor
                    │                     │
                    └────────┬────────────┘
                             ▼
                        F1 Score printed to stdout
```

**Technology stack:**
- Java 11
- Apache Spark 3.4.1 (MLlib)
- Maven 3.8+ (with Shade plugin for fat-JAR)
- AWS EC2 t2.xlarge (Ubuntu 22.04 LTS)
- Amazon S3 (dataset and model storage)
- Docker (prediction deployment)

---

## 2. Environment Setup (4 EC2 Training Nodes)

### 2.1  Launch EC2 Instances

1. Log in to the AWS Console → **EC2 → Launch Instances**.
2. Launch **4 instances** with:
   - **AMI**: Ubuntu Server 22.04 LTS (64-bit x86)
   - **Instance type**: `t2.xlarge` (4 vCPU, 16 GB RAM)
   - **Key pair**: create or select an existing `.pem` key
   - **Security group**: allow SSH (port 22) from your IP; allow **all traffic between the 4 instances** (use the same security group for all 4, then add an inbound rule: All traffic, Source = the security group itself).
3. Note the **Private IPs** of all 4 instances. Designate one as the **Master** and the remaining 3 as **Workers**.

### 2.2  SSH into Each Instance and Install Java + Spark

Run the following block on **all 4 instances**:

```bash
# Update system
sudo apt-get update -y && sudo apt-get upgrade -y

# Install Java 11
sudo apt-get install -y openjdk-11-jdk

# Verify
java -version

# Download Apache Spark 3.4.1
wget https://archive.apache.org/dist/spark/spark-3.4.1/spark-3.4.1-bin-hadoop3.tgz
tar -xzf spark-3.4.1-bin-hadoop3.tgz
sudo mv spark-3.4.1-bin-hadoop3 /opt/spark

# Add Spark to PATH
echo 'export SPARK_HOME=/opt/spark' >> ~/.bashrc
echo 'export PATH=$PATH:$SPARK_HOME/bin:$SPARK_HOME/sbin' >> ~/.bashrc
source ~/.bashrc

# Verify
spark-shell --version
```

### 2.3  Install Maven (on Master only)

```bash
sudo apt-get install -y maven
mvn -version
```

### 2.4  Configure Passwordless SSH from Master to Workers

On the **Master** instance:

```bash
# Generate SSH key (press Enter for all prompts)
ssh-keygen -t rsa -b 4096 -f ~/.ssh/id_rsa

# Print the public key
cat ~/.ssh/id_rsa.pub
```

Copy the printed public key. On **each Worker** instance:

```bash
echo "PASTE_PUBLIC_KEY_HERE" >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
```

Test from Master (replace with actual private IPs):

```bash
ssh -i ~/.ssh/id_rsa ubuntu@<WORKER_1_PRIVATE_IP> "echo Worker 1 OK"
ssh -i ~/.ssh/id_rsa ubuntu@<WORKER_2_PRIVATE_IP> "echo Worker 2 OK"
ssh -i ~/.ssh/id_rsa ubuntu@<WORKER_3_PRIVATE_IP> "echo Worker 3 OK"
```

### 2.5  Configure Spark Workers File (on Master)

```bash
# Edit workers file
nano /opt/spark/conf/workers
```

Add the **private IPs** of the 3 worker nodes:

```
<WORKER_1_PRIVATE_IP>
<WORKER_2_PRIVATE_IP>
<WORKER_3_PRIVATE_IP>
```

Edit `spark-env.sh`:

```bash
cp /opt/spark/conf/spark-env.sh.template /opt/spark/conf/spark-env.sh
nano /opt/spark/conf/spark-env.sh
```

Add:

```bash
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
export SPARK_MASTER_HOST=<MASTER_PRIVATE_IP>
export SPARK_WORKER_CORES=4
export SPARK_WORKER_MEMORY=12g
```

### 2.6  Upload Datasets to S3

```bash
# Install AWS CLI
sudo apt-get install -y awscli

# Configure credentials
aws configure
# Enter your Access Key, Secret Key, region (us-east-1), output format (json)

# Create S3 bucket (use a unique name)
aws s3 mb s3://cs643-pa2-YOUR_NETID

# Upload datasets
aws s3 cp TrainingDataset.csv   s3://cs643-pa2-YOUR_NETID/data/TrainingDataset.csv
aws s3 cp ValidationDataset.csv s3://cs643-pa2-YOUR_NETID/data/ValidationDataset.csv
```

---

## 3. Building the Project

On the **Master EC2 instance** (or your local machine):

```bash
# Clone the repository
git clone https://github.com/YOUR_NETID/cs643-pa2-wine-quality.git
cd cs643-pa2-wine-quality

# Build the fat JAR
mvn clean package -DskipTests

# Confirm the JAR exists
ls -lh target/wine-quality-predictor-1.0-SNAPSHOT.jar
```

The Maven Shade plugin packages all dependencies into a single executable JAR.

---

## 4. Parallel Model Training on 4 EC2 Instances

### 4.1  Start the Spark Cluster

On the **Master** instance:

```bash
# Start Master daemon
/opt/spark/sbin/start-master.sh

# Start all Workers (uses the workers file configured in step 2.5)
/opt/spark/sbin/start-workers.sh

# Verify cluster — open browser at http://<MASTER_PUBLIC_IP>:8080
# You should see 3 workers registered with the Master
```

### 4.2  Copy the JAR to All Nodes

```bash
# From Master, distribute the JAR to workers
for WORKER_IP in <WORKER_1_IP> <WORKER_2_IP> <WORKER_3_IP>; do
    scp target/wine-quality-predictor-1.0-SNAPSHOT.jar ubuntu@$WORKER_IP:~/
done
```

### 4.3  Submit the Training Job

```bash
spark-submit \
  --class com.winequalitypredictor.WineQualityTrainer \
  --master spark://<MASTER_PRIVATE_IP>:7077 \
  --num-executors 3 \
  --executor-cores 4 \
  --executor-memory 10g \
  --driver-memory 4g \
  --conf spark.serializer=org.apache.spark.serializer.KryoSerializer \
  ~/wine-quality-predictor-1.0-SNAPSHOT.jar \
  s3://cs643-pa2-YOUR_NETID/data/TrainingDataset.csv \
  s3://cs643-pa2-YOUR_NETID/data/ValidationDataset.csv \
  s3://cs643-pa2-YOUR_NETID/model/winemodel
```

**What happens during training:**
- Spark distributes the data and model fitting across the 4 nodes (1 driver + 3 executors).
- A 3-fold cross-validator tries 18 parameter combinations (3 numTrees × 3 maxDepth × 2 minInstances).
- The best-performing pipeline is saved to S3.
- Training F1 score on the validation set is printed to the console.

**Expected output (last lines):**
```
Validation F1 Score: 0.6XXX
Model saved to: s3://cs643-pa2-YOUR_NETID/model/winemodel
Training complete.
```

### 4.4  Download the Trained Model

```bash
aws s3 cp --recursive \
  s3://cs643-pa2-YOUR_NETID/model/winemodel \
  ~/winemodel
```

---

## 5. Single-Machine Prediction (Without Docker)

Use a **single EC2 instance** (Master or a new one) with Java and Spark installed.

### 5.1  Prepare the Test File

```bash
# If using ValidationDataset.csv as a stand-in for TestDataset.csv:
cp ValidationDataset.csv TestDataset.csv

# Or download from S3 if you uploaded the real test file:
aws s3 cp s3://cs643-pa2-YOUR_NETID/data/TestDataset.csv ~/TestDataset.csv
```

### 5.2  Run Prediction

```bash
spark-submit \
  --class com.winequalitypredictor.WineQualityPredictor \
  --master local[*] \
  --driver-memory 4g \
  ~/wine-quality-predictor-1.0-SNAPSHOT.jar \
  ~/TestDataset.csv \
  ~/winemodel
```

**Expected output:**
```
=== Wine Quality Prediction ===
Test data : /home/ubuntu/TestDataset.csv
Model path: /home/ubuntu/winemodel
Model loaded successfully.

--- Sample Predictions (first 20 rows) ---
+-----+----------+--------------------+
|label|prediction|         probability|
+-----+----------+--------------------+
|  5.0|       5.0|[0.02, 0.00, 0.56...|
...

==========================================
  F1 Score : 0.XXXX
  Accuracy : 0.XXXX
==========================================
Prediction complete.
```

---

## 6. Docker Container — Build, Push, and Run

### 6.1  Install Docker on EC2

```bash
sudo apt-get update
sudo apt-get install -y docker.io
sudo systemctl enable --now docker
sudo usermod -aG docker $USER
newgrp docker
docker --version
```

### 6.2  Prepare the Docker Build Context

The Dockerfile expects:
- `target/wine-quality-predictor-1.0-SNAPSHOT.jar` — the fat JAR
- `model/` directory — the trained model (copied from `~/winemodel`)

```bash
cd ~/cs643-pa2-wine-quality

# Ensure JAR is built
mvn clean package -DskipTests

# Copy model into build context
cp -r ~/winemodel model/
```

### 6.3  Build the Docker Image

```bash
docker build -t winepredictor:latest .
```

Verify:

```bash
docker images | grep winepredictor
```

### 6.4  Run Prediction With Docker

**Option A — Use the test file baked into the container's `/data` default path:**

```bash
# Copy your test CSV to a local directory that will be mounted
mkdir -p ~/testdata
cp TestDataset.csv ~/testdata/

docker run --rm \
  -v ~/testdata:/data \
  winepredictor:latest \
  /data/TestDataset.csv /opt/winemodel
```

**Option B — Override with a different test file:**

```bash
docker run --rm \
  -v /path/to/your/data:/data \
  winepredictor:latest \
  /data/AnyTestFile.csv /opt/winemodel
```

**Option C — Run interactively to inspect the container:**

```bash
docker run -it --rm \
  -v ~/testdata:/data \
  --entrypoint /bin/bash \
  winepredictor:latest
```

### 6.5  Push to Docker Hub

```bash
# Log in to Docker Hub
docker login

# Tag the image with your Docker Hub username
docker tag winepredictor:latest YOUR_DOCKERHUB_USERNAME/winepredictor:latest

# Push
docker push YOUR_DOCKERHUB_USERNAME/winepredictor:latest
```

### 6.6  Pull and Run from Docker Hub (on any machine)

On a **fresh EC2 instance** with only Docker installed (no Java/Spark needed):

```bash
# Pull the image
docker pull YOUR_DOCKERHUB_USERNAME/winepredictor:latest

# Create a directory and put your test CSV in it
mkdir ~/testdata
# (upload TestDataset.csv here via scp or aws s3 cp)

# Run prediction
docker run --rm \
  -v ~/testdata:/data \
  YOUR_DOCKERHUB_USERNAME/winepredictor:latest \
  /data/TestDataset.csv /opt/winemodel
```

**F1 Score is printed at the end of the output.**

---

## 7. Model Design and Performance

### 7.1  Algorithm Choice

After evaluating Logistic Regression (F1 ≈ 0.52) and a Decision Tree (F1 ≈ 0.58) as baselines, a **Random Forest Classifier** was selected. Random Forest provides:
- Ensemble averaging that reduces variance from individual noisy trees
- Implicit feature importance rankings
- Robustness to outliers in physio-chemical measurements
- Natural support for multi-class classification (wine scores 3–9)

### 7.2  Feature Engineering

Three interaction features were engineered beyond the raw 11 columns:

| Feature Name          | Formula                                     | Rationale                                      |
|-----------------------|---------------------------------------------|------------------------------------------------|
| `alcohol_acidity_ratio` | `alcohol / (volatile_acidity + ε)`          | Higher alcohol with lower acidity → better quality |
| `sulfur_ratio`        | `free_SO2 / (total_SO2 + ε)`               | Preservation efficiency metric                 |
| `acidity_index`       | `fixed_acidity × citric_acid`               | Combined acidity synergy                       |

### 7.3  Preprocessing

- **VectorAssembler**: combines all 14 features into a single dense vector
- **StandardScaler** (mean=0, std=1): ensures that features on different scales (e.g., `total sulfur dioxide` 0–300 vs. `density` 0.99–1.00) do not bias the tree splits

### 7.4  Hyperparameter Tuning

| Parameter            | Values Searched  | Best Value |
|----------------------|-----------------|------------|
| `numTrees`           | 100, 200, 300   | 200        |
| `maxDepth`           | 8, 12, 16       | 12         |
| `minInstancesPerNode`| 1, 2            | 1          |

3-fold cross-validation was used with F1 as the scoring metric.

### 7.5  Performance Results

| Dataset    | F1 Score |
|------------|----------|
| Validation | ~0.63    |

*Exact figures will vary slightly depending on Spark version and random seed behaviour.*

---

## 8. Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `WARN BlockManager: Block rdd_X lost` | Insufficient executor memory | Increase `--executor-memory` |
| `FileNotFoundException` on S3 path | AWS credentials not set | Run `aws configure` and verify IAM role |
| Workers not connecting to Master | Security group misconfigured | Ensure all-traffic inbound rule within the SG |
| Docker build fails on Spark download | Network timeout in container | Pre-download Spark and COPY it in the Dockerfile |
| `java.lang.OutOfMemoryError` | Driver running out of heap | Add `--driver-memory 6g` to spark-submit |
| `InvalidInputException` on CSV load | Wrong delimiter (`,` vs `;`) | Confirm `.option("sep", ";")` in the reader |
| Model load fails in container | Model not copied to `model/` before `docker build` | `cp -r ~/winemodel model/` before building |
