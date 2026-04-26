# CS643 Programming Assignment 2 – Wine Quality Prediction

## Student Information

**Name:** Fabricio Paguay

---

## GitHub Repository

GitHub URL:

https://github.com/fpaguay/cs643-pa2-wine-quality

---

## Docker Hub Repository

Docker Hub URL:

https://hub.docker.com/r/fpaguay/winepredictor

Docker Image:

fpaguay/winepredictor:v1

---

## Project Overview

This project implements a distributed Wine Quality Prediction system using Apache Spark on AWS EC2.

The objective is to train a machine learning model using the Wine Quality dataset from the UCI Machine Learning Repository and execute the training process across a Spark standalone cluster composed of 4 EC2 instances.

The system includes:

- 1 Spark Master node
- 3 Spark Worker nodes
- Maven-based Java project
- Docker containerization
- Docker Hub image publishing

---

## AWS EC2 Cluster Setup

### Instance Configuration

- Ubuntu 24.04 LTS
- Instance type: t2.micro
- Region: us-east-1
- Total instances: 4

### Node Roles

- spark-master
- spark-worker-1
- spark-worker-2
- spark-worker-3

### Spark Ports Opened

- 22 (SSH)
- 7077 (Spark Master)
- 8080 (Spark UI)
- 8081 (Worker UI)

---

## Spark Cluster Verification

Spark standalone cluster was successfully configured and verified.

### Confirmed Results

- 3 Alive Workers
- Spark Master running successfully
- Spark UI accessible through public IP
- Executors successfully assigned to workers
- WineQualityTrainer application submitted successfully

Spark UI showed:

- Alive Workers: 3
- Running Applications: WineQualityTrainer

---

## Dataset Used

Dataset source:

Wine Quality Dataset (Red Wine)

UCI Machine Learning Repository

Downloaded file:

winequality-red.csv

---

## Build Process

### Maven Build

Project was compiled successfully using Maven.

Command used:

```bash
mvn clean package
