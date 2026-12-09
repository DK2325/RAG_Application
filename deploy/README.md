# Deploying to AWS EC2

This runs the app in Docker on an EC2 instance, behind Nginx with a free HTTPS certificate from Let's Encrypt. The NVIDIA API key lives in AWS Secrets Manager and is read at startup through the instance's IAM role, so no key is stored on the server, in the image or in the code.

```
Browser ──HTTPS──► Nginx :443 (Let's Encrypt certificate)
                     │  HTTP → HTTPS redirect on :80
                     ▼
                   Docker container, 127.0.0.1:8501 (Streamlit app)
                     │                         │
                     │ IAM role credentials    │ API calls
                     ▼                         ▼
             AWS Secrets Manager          NVIDIA API
             (NVIDIA_API_KEY)
```

| File | Purpose |
|------|---------|
| `Dockerfile`, `docker-compose.yml` | The container. It listens only on localhost, so the public can reach it only through Nginx. |
| `deploy/nginx/rag-application.conf` | Reverse proxy, including the WebSocket headers Streamlit needs |
| `deploy/iam-policy.json` | Least-privilege policy: read this one secret and nothing else |
| `deploy/setup-ec2.sh` | One-command server setup |

The steps below use the Mumbai region (`ap-south-1`). Any region works if you use it everywhere.

## 1. Store the API key in Secrets Manager

1. Open **Secrets Manager → Store a new secret**.
2. Secret type: **Other type of secret**. Under key/value pairs, enter key `NVIDIA_API_KEY` and your NVIDIA API key as the value.
3. Secret name: `rag-application/nvidia-api-key`. Leave rotation off and store it.
4. Open the secret and copy its **Secret ARN**.

## 2. Create an IAM role for the instance

1. **IAM → Policies → Create policy → JSON.** Paste `deploy/iam-policy.json` and replace the `Resource` value with the ARN you copied. Name the policy `RagAppReadSecret`.
2. **IAM → Roles → Create role.** Trusted entity: **AWS service → EC2**. Attach `RagAppReadSecret` and name the role `rag-application-ec2`.

## 3. Launch the instance

**EC2 → Launch instance**, with these settings:

- **AMI:** Ubuntu Server 24.04 LTS
- **Instance type:** `t3.micro` works because the setup adds swap. `t3.small` is more comfortable.
- **Key pair:** create one and keep the `.pem` file safe.
- **Security group:** allow SSH (22) from **My IP** only, and HTTP (80) and HTTPS (443) from anywhere.
- **Storage:** 16 GB gp3
- **Advanced details:**
  - **IAM instance profile:** `rag-application-ec2`
  - **Metadata version:** V2 only (token required)
  - **Metadata response hop limit:** `2`. The container is one network hop further away than the instance, so with the default of 1 it can't reach the role's credentials.

Then **Elastic IPs → Allocate**, and associate the address with the instance so it doesn't change when the instance restarts.

## 4. Point a domain at it

Let's Encrypt certificates need a domain name. If you don't have one, a free subdomain from [DuckDNS](https://www.duckdns.org) works: create one (for example `rag-dk.duckdns.org`) and set its IP to your Elastic IP. If you have your own domain, add an `A` record pointing at the Elastic IP instead.

Check that it resolves before continuing: `nslookup rag-dk.duckdns.org` should print the Elastic IP.

## 5. Install and start everything

```bash
ssh -i your-key.pem ubuntu@YOUR_ELASTIC_IP
git clone https://github.com/DK2325/RAG_Application.git
cd RAG_Application
sudo bash deploy/setup-ec2.sh rag-dk.duckdns.org you@example.com rag-application/nvidia-api-key ap-south-1
```

The script installs Docker, Nginx and Certbot. It then builds the image and checks that the container can read the secret through the IAM role, stopping with a hint if it can't. Finally it starts the app, configures Nginx, and gets the certificate with an automatic HTTP-to-HTTPS redirect. Running it takes a few minutes.

## 6. Check it

- `https://YOUR_DOMAIN` loads with a padlock, and asking a question works.
- `curl -I http://YOUR_DOMAIN` returns `301` with a `Location: https://...` header.
- `sudo docker compose ps` shows the container as `healthy`.
- `sudo certbot renew --dry-run` succeeds, which means automatic renewal will work.

## Everyday tasks

| Task | Command (in `~/RAG_Application`) |
|------|---------|
| Deploy the latest code | `git pull && sudo docker compose up -d --build` |
| App logs | `sudo docker compose logs -f` |
| Nginx logs | `sudo tail -f /var/log/nginx/error.log` |
| Restart the app | `sudo docker compose restart` |
| Change the API key | Update the secret in Secrets Manager, then `sudo docker compose restart` |

## Troubleshooting

| Symptom | Cause and fix |
|---------|---------------|
| Setup stops at "Could not read the API key" | The role isn't attached, the policy ARN doesn't match the secret, the region is wrong, or the metadata hop limit is still 1. The script prints these checks. |
| Page stays on "Connecting..." | WebSocket headers aren't reaching the app. Make sure the Nginx config from this repo is the one in `sites-enabled`. |
| `502 Bad Gateway` | The container isn't running. Check `sudo docker compose ps` and the logs. |
| Certbot fails | The domain doesn't point at this instance yet, or port 80 is closed in the security group. |
| Upload fails with `413` | The file is over 200 MB, which is the limit in both Streamlit and Nginx. |

## Cost and clean-up

You pay for the instance, its public IPv4 address and the secret. Secrets Manager charges per secret per month. Check current prices on the AWS pricing pages and set a billing alert in **Billing → Budgets**.

To stop all charges:

1. Terminate the instance.
2. Release the Elastic IP. An unattached Elastic IP is still billed.
3. Delete the secret, which has a waiting period of at least 7 days.
4. Optionally delete the role and policy, which are free.
