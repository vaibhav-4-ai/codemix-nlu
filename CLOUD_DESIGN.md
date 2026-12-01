# Cloud design note (a design, not a deployment)

**Nothing here has been built or run on AWS.** The model runs on Render's free plan, inside the deferral-curve
container. This note says how it would move to AWS, what it would cost, and what would have to be tested first.

## The pieces

| Now | On AWS | Why |
|---|---|---|
| Docker container on Render (512 MB, 0.1 CPU) | Lambda with a container image | Traffic is small and uneven, so pay per request |
| Model file downloaded from Hugging Face when the image is built | Model file baked into the image, image in ECR | 178 MB fits easily; the image limit is 10 GB |
| `/stats` | CloudWatch logs, metrics and alarms | p95 latency, errors, share of low-confidence answers |
| Daily live check (GitHub Actions) | The same check, plus a CloudWatch alarm | It asks known questions on the machine that serves, which is what the VNNI bug needed |
| GitHub Actions deploys through Render | GitHub Actions pushes to ECR and updates the Lambda | Deploy only after CI passes |

## Cost estimate

Assumptions: 1 GB of memory and 0.1 s per request (the live p50 is about 0.1 s on 0.1 CPU; Lambda's time is **not
measured**). Prices: $0.0000166667 per GB-second (x86) and $0.20 per million requests
([AWS Lambda pricing](https://aws.amazon.com/lambda/pricing/), checked 2026-12-02; prices differ by region).

| Requests per month | Compute (GB-seconds) | Compute cost | Request cost | Total, before the free tier |
|---|---|---|---|---|
| 100,000 | 10,000 | $0.17 | $0.02 | **$0.19** |
| 1,000,000 | 100,000 | $1.67 | $0.20 | **$1.87** |
| 10,000,000 | 1,000,000 | $16.67 | $2.00 | **$18.67** |

The free tier (1 million requests and 400,000 GB-seconds a month) would cover the first two rows. Not included: image
storage, logs, data transfer, and an API gateway if one is used.

## What could go wrong

1. **The CPU.** int8 models can give wrong answers on CPUs without VNNI
   ([postmortem](https://github.com/vaibhav-4-ai/deferral-curve/blob/main/POSTMORTEM-01.md)). Before any switch, run
   `scripts/check_serving.py` on Lambda itself.
2. **Cold starts.** Loading a 178 MB model takes time, and Lambda starts from zero when idle. Not measured. If it's too
   slow: keep one instance warm (provisioned concurrency), or use a small always-on container (Fargate) instead.
3. **Bad answers look like good ones.** The model answers everything. Use the calibrated cut-off to ask instead of
   acting, which the live page doesn't do yet.
4. **Privacy.** Requests are people's words. Don't log the text without consent, and set a retention limit.

## When this would be the wrong choice

With steady traffic all day, an always-on container is simpler and has no cold starts. With today's traffic, the
current free container costs nothing, so there's no reason to move.
