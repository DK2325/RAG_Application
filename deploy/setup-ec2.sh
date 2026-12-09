#!/usr/bin/env bash
# One-time setup of an Ubuntu 24.04 EC2 instance: Docker, the app, Nginx and HTTPS.
#
#   sudo bash deploy/setup-ec2.sh <domain> <email> <aws-secret-id> <aws-region>
#   sudo bash deploy/setup-ec2.sh rag-dk.duckdns.org you@example.com rag-application/nvidia-api-key ap-south-1
#
# The email is only used by Let's Encrypt for certificate expiry notices.
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "Run this with sudo." >&2
    exit 1
fi
if [[ $# -ne 4 ]]; then
    echo "Usage: sudo $0 <domain> <email> <aws-secret-id> <aws-region>" >&2
    exit 1
fi

DOMAIN=$1
EMAIL=$2
SECRET_ID=$3
REGION=$4
APP_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$APP_DIR"

step() { printf '\n==> %s\n' "$1"; }

step "Installing Docker, Nginx and Certbot"
apt-get update -y
apt-get install -y docker.io docker-compose-v2 nginx certbot python3-certbot-nginx curl
systemctl enable --now docker nginx

step "Adding 1 GB of swap so small instances don't run out of memory"
if ! swapon --show | grep -q /swapfile; then
    fallocate -l 1G /swapfile
    chmod 600 /swapfile
    mkswap /swapfile
    swapon /swapfile
    grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

step "Saving the secret's name and region for Docker Compose (the API key itself is not stored here)"
cat > .env <<EOF
AWS_SECRET_ID=$SECRET_ID
AWS_REGION=$REGION
EOF
chmod 600 .env

step "Building the image"
docker compose build

step "Checking the instance can read the API key from Secrets Manager"
if ! docker compose run --rm --no-deps app python -c \
    "from rag.config import Settings; Settings.from_env(); print('API key loaded from Secrets Manager')"; then
    cat >&2 <<'EOF'

Could not read the API key. Check that:
  - the instance has the IAM role attached (EC2 > Actions > Security > Modify IAM role)
  - the role's policy allows secretsmanager:GetSecretValue on this secret
  - the secret name and region are right
  - the metadata hop limit is 2 (EC2 > Actions > Instance settings > Modify instance metadata options),
    which containers need to reach the instance role
EOF
    exit 1
fi

step "Starting the app"
docker compose up -d
for _ in $(seq 1 30); do
    if curl -fs http://127.0.0.1:8501/_stcore/health > /dev/null; then
        echo "App is up on 127.0.0.1:8501"
        break
    fi
    sleep 2
done
curl -fs http://127.0.0.1:8501/_stcore/health > /dev/null || { echo "App did not start; see: docker compose logs" >&2; exit 1; }

step "Configuring Nginx as a reverse proxy for $DOMAIN"
sed "s/__DOMAIN__/$DOMAIN/" deploy/nginx/rag-application.conf > /etc/nginx/sites-available/rag-application
ln -sf /etc/nginx/sites-available/rag-application /etc/nginx/sites-enabled/rag-application
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl reload nginx

step "Getting a Let's Encrypt certificate and redirecting HTTP to HTTPS"
certbot --nginx -d "$DOMAIN" -m "$EMAIL" --agree-tos --no-eff-email --redirect --non-interactive

step "Done"
echo "Open https://$DOMAIN"
echo "Certificates renew automatically (systemctl list-timers | grep certbot)."
