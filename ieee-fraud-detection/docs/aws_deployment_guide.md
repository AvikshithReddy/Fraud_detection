# AWS Deployment Guide (Free-Tier Friendly)

This guide deploys the FastAPI fraud scoring API to **ECS Fargate** and runs **scheduled monitoring jobs** on **Lambda**, with logs in **CloudWatch**.

## Prereqs
- AWS account + AWS CLI configured (`aws configure`)
- Docker installed and running locally
- ECR, ECS, Lambda permissions (use an admin role for setup)

## Variables
Set these in your shell:
```bash
export AWS_REGION=us-east-1
export AWS_ACCOUNT_ID=<your-account-id>
export ECR_REPO=fraud-api
export IMAGE_TAG=latest
```

## 1) Build and Push Docker Image to ECR
```bash
# Create ECR repo (one-time)
aws ecr create-repository --repository-name $ECR_REPO --region $AWS_REGION

# Login to ECR
aws ecr get-login-password --region $AWS_REGION | \
  docker login --username AWS --password-stdin \
  ${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com

# Build and tag
docker build -t ${ECR_REPO}:${IMAGE_TAG} .

docker tag ${ECR_REPO}:${IMAGE_TAG} \
  ${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}:${IMAGE_TAG}

# Push
docker push ${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}:${IMAGE_TAG}
```

## 2) ECS Fargate Deployment (Real-Time API)

### 2.1 Create ECS Cluster
```bash
aws ecs create-cluster --cluster-name fraud-cluster --region $AWS_REGION
```

### 2.2 Task Definition
Use template: `infra/ecs_task_def.json`
```bash
aws ecs register-task-definition \
  --cli-input-json file://infra/ecs_task_def.json \
  --region $AWS_REGION
```

### 2.3 Create Service
```bash
aws ecs create-service \
  --cluster fraud-cluster \
  --service-name fraud-api \
  --task-definition fraud-api-task \
  --desired-count 1 \
  --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[<subnet-id>],securityGroups=[<sg-id>],assignPublicIp=ENABLED}" \
  --region $AWS_REGION
```

### 2.4 Public Endpoint (ALB)
To expose the API publicly, attach an **Application Load Balancer** to the ECS service.
- Create an ALB + target group (port 8000)
- Update the ECS service to use the ALB target group
- Security group: allow inbound `80/443` to ALB, and ALB -> ECS on `8000`

Minimal flow:
```bash
aws elbv2 create-load-balancer --name fraud-alb --subnets <subnet-1> <subnet-2> --security-groups <sg-alb>
aws elbv2 create-target-group --name fraud-tg --protocol HTTP --port 8000 --vpc-id <vpc-id>
aws elbv2 create-listener --load-balancer-arn <alb-arn> --protocol HTTP --port 80 --default-actions Type=forward,TargetGroupArn=<tg-arn>
```

## 3) Lambda for Scheduled Monitoring Jobs

### 3.1 Package Drift Job
Create a zip with `infra/lambda_handler.py` and its dependencies, or build a Lambda container image.
Using a **Lambda container** is easier when you need `pandas` + `numpy`.

### 3.2 Create Lambda Function
Use template: `infra/lambda_drift.json`
```bash
aws lambda create-function \
  --function-name fraud-drift \
  --runtime python3.11 \
  --handler lambda_handler.lambda_handler \
  --zip-file fileb://dist/drift.zip \
  --role <lambda-role-arn> \
  --region $AWS_REGION
```

### 3.3 Schedule with EventBridge
```bash
aws events put-rule \
  --name fraud-drift-hourly \
  --schedule-expression "rate(1 hour)" \
  --region $AWS_REGION
```

## 4) CloudWatch Logs + Metrics
- ECS tasks stream logs to CloudWatch by default (see task definition).
- Lambda logs are automatic in CloudWatch.
- Add custom metrics for latency, PSI counts, etc.

## Notes
- ECS Fargate + ECR + Lambda all have free-tier usage limits (check AWS Free Tier dashboard).
- Use 1 task to stay within free limits.
