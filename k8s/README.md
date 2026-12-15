# Deploying to k3s

[kustomization.yaml](kustomization.yaml) deploys the crawler to the `ai` namespace of Skill Wanderer's production
cluster, next to the Pathfinder chatbot that reads what it stores:

- the `ai-crawler` Deployment: one replica, running as a non-root user on a read-only file system, with a 1 GiB `/tmp`
  and a 512 MiB `/dev/shm` for Chromium;
- a ClusterIP Service on port 80.

[environment.yaml](environment.yaml) is the template for its ConfigMap and Secret. Qdrant and Keycloak run outside the
Deployment. People open the crawler at `https://ai-crawler.skill-wanderer.com` through the cluster's Cloudflare tunnel
and sign in through the staff realm ([sign-in](../README.md#sign-in)).

There is one replica on purpose. Crawl jobs and their progress live in the pod's memory, and the Recreate strategy
stops the old pod before the new one starts, so two pods never crawl at once. A restart or rollout cancels running
crawls. What they stored stays, and crawling the domain again adds only what is missing. Sign-ins survive restarts:
they live in an encrypted cookie, not in the pod.

## Configure

Run commands from the repository root, with the k3s cluster as the current kubectl context.

1. Set up Keycloak: the `AI-CRAWLER` realm role and the `ai-crawler` client
   ([Keycloak setup](../README.md#keycloak-setup)).
2. Copy the template: `cp k8s/environment.yaml k8s/environment.local.yaml` (PowerShell:
   `Copy-Item k8s/environment.yaml k8s/environment.local.yaml`). The copy is git-ignored.
3. Fill in the copy:
   - `QDRANT_HOST`: the address the Pathfinder chatbot's pod reaches Qdrant at, from
     `kubectl -n ai get deployment pathfinder-chatbot -o yaml | grep -A1 'name: QDRANT_HOST'`. Never use a public
     address: Qdrant has no API key, so the network is its only protection.
   - `GEMINI_API_KEY`: a Gemini API key. Embeddings must come from the same model as the chatbot's
     (`EMBEDDING_MODEL`, `EMBEDDING_DIMENSION`).
   - `KEYCLOAK_CLIENT_SECRET`: from the `ai-crawler` client's *Credentials* tab.
   - `SESSION_SECRET`: `python -c "import secrets; print(secrets.token_urlsafe(48))"`. Changing it later signs
     everyone out.
   - `APP_URL`, only if the public hostname isn't `ai-crawler.skill-wanderer.com`. The client's redirect URI must
     match it.
4. In Cloudflare Zero Trust, give the cluster's tunnel a public hostname (*published application route*):
   `ai-crawler.skill-wanderer.com` to the service `http://ai-crawler.ai.svc.cluster.local:80`. Don't put a Cloudflare
   Access policy in front of it. The app signs people in itself, and a policy would block agents' access tokens.
5. Images are published to `ghcr.io/skill-wanderer/crawl-data-for-ai` when you push a `v*.*.*` tag. The run's
   summary lists the digest: pin it in `kustomization.yaml` with `digest: sha256:...` in place of `newTag`.
6. The pod pulls with the `github-pull` Secret, which the `ai` namespace already uses for its private images. If the
   pod shows `ErrImagePull`, that token can't read this package. In that case, make the package public in its GitHub
   settings, as `pathfinder-chatbot` is. The repository is public, and the image holds no secrets.

## Deploy

```bash
kubectl apply -f k8s/environment.local.yaml
kubectl apply -k k8s
kubectl -n ai rollout status deployment/ai-crawler --timeout=300s
kubectl -n ai logs deployment/ai-crawler
```

At start the app logs one line with its realm, client, public address and the role it requires. A missing or invalid
sign-in setting stops it, and the log lists every problem at once.

For a quick check from your machine:

```bash
kubectl -n ai port-forward service/ai-crawler 8080:80
curl http://localhost:8080/health/ready                 # Healthy: Qdrant answers
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:8080/api/domains   # 401: sign-in is on
```

Then open `https://ai-crawler.skill-wanderer.com`, sign in with an account that has `AI-CRAWLER`, and check that the
domain list shows what the chatbot already knows.

## Change settings

Edit and apply `environment.local.yaml`, then restart with `kubectl -n ai rollout restart deployment/ai-crawler`. The
restart cancels running crawls, so wait until the page shows none.

## Upgrade

Push a `v*.*.*` tag. The workflow runs the tests, builds the image, and checks that it starts, refuses requests
without sign-in and runs Chromium. Only then does it publish the image. Pin the new digest in `kustomization.yaml`
and apply the overlay. As with a restart, the rollout cancels running crawls.
